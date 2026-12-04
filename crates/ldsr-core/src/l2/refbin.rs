//! Precompiled zero-copy mmap binary formats for 1000G reference panels (`.ldscref`)
//! and annotations (`.bannot`).
//!
//! Design goals:
//! - 100% zero-copy mmap access directly into AVX-512 aligned slices (`tern`, stats, masks, flips).
//! - 100.000000% exact bit-for-bit f64 parity with PLINK `.bed/.bim/.fam` + `.annot[.gz]`.
//! - Supports arbitrary sample sizes `n`, missing genotypes, MAF-filtered subsets, baked default
//!   `--print-snps` masks (e.g. HapMap3), arbitrary binary annotation counts (`n_annot > 64` via
//!   multi-word `u64` bitmasks), and dense `f64` continuous annotations.

use crate::l2::annot::{AnnotData, BinaryAnnotPlan};
use crate::l2::plink::{AlignedBuf, BimData, GenotypeMatrix, MappedFile, RoSlice};
use anyhow::{bail, Context, Result};
use rayon::prelude::*;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::Arc;

const REF_MAGIC: [u8; 8] = *b"LDSCREF\0";
const REF_VERSION: u32 = 1;
const REF_FLAG_IDENTITY_KEPT: u32 = 1 << 0;
const REF_FLAG_HAS_MISS: u32 = 1 << 1;
const REF_FLAG_HAS_PRINT_MASK: u32 = 1 << 2;

const BAN_MAGIC: [u8; 8] = *b"LDSCBAN\0";
const BAN_VERSION: u32 = 1;
const BAN_KIND_BINARY: u32 = 0;
const BAN_KIND_DENSE: u32 = 1;

#[inline]
fn align_up(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
}

#[inline]
fn hash_bytes_step(mut h: u64, bytes: &[u8]) -> u64 {
    h ^= (bytes.len() as u64).wrapping_mul(0x9e3779b97f4a7c15);
    let mut i = 0usize;
    while i + 8 <= bytes.len() {
        let w = u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap());
        h = (h ^ w).wrapping_mul(0x517cc1b727220a95);
        i += 8;
    }
    while i < bytes.len() {
        h = (h ^ (bytes[i] as u64)).wrapping_mul(0x100000001b3);
        i += 1;
    }
    h ^ (h >> 33)
}

/// Deterministic 64-bit hash over `(m_raw, m, ordered kept SNP IDs)` for O(1) `.bannot` validation.
pub fn compute_snp_hash(bim: &BimData, kept_snps: &[usize]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    h = (h ^ (bim.len() as u64)).wrapping_mul(0x517cc1b727220a95);
    h = (h ^ (kept_snps.len() as u64)).wrapping_mul(0x517cc1b727220a95);
    for &orig in kept_snps {
        h = hash_bytes_step(h, bim.snp_bytes(orig));
    }
    if h == 0 {
        1
    } else {
        h
    }
}

/// Zero-copy `mmap`-backed SNP metadata from `.ldscref`.
pub struct RefBim {
    file: Arc<MappedFile>,
    m_raw: usize,
    all_kept: bool,
    /// CSR byte offsets into `row_prefix_blob` (length `m + 1`). Each row is `CHR\tSNP\tBP`.
    row_prefix_offs: RoSlice<u32>,
    row_prefix_blob_off: usize,
    /// Per kept SNP: `(snp_rel_off_in_row, snp_len)` as `(u16, u16)` packed in `u32`.
    kept_snp_rel: RoSlice<u32>,
    /// Only populated when `!all_kept`: CSR offsets + blob of all `m_raw` SNP IDs for text `.annot`.
    raw_snp_offs: RoSlice<u32>,
    raw_snp_blob_off: usize,
    /// Per kept SNP genetic & physical positions (zero-copy `mmap`).
    pub cm_kept: RoSlice<f64>,
    pub bp_kept: RoSlice<f64>,
}

impl RefBim {
    #[inline]
    pub fn len_raw(&self) -> usize {
        self.m_raw
    }

    #[inline]
    pub fn row_prefix_bytes_kept(&self, kept_idx: usize) -> &[u8] {
        let s = self.row_prefix_offs[kept_idx] as usize;
        let e = self.row_prefix_offs[kept_idx + 1] as usize;
        &self.file.as_slice()[self.row_prefix_blob_off + s..self.row_prefix_blob_off + e]
    }

    #[inline]
    pub fn snp_bytes_kept(&self, kept_idx: usize) -> &[u8] {
        let row = self.row_prefix_bytes_kept(kept_idx);
        let packed = self.kept_snp_rel[kept_idx];
        let rel = (packed & 0xFFFF) as usize;
        let len = (packed >> 16) as usize;
        &row[rel..rel + len]
    }

    #[inline]
    pub fn snp_bytes_raw(&self, orig_idx: usize) -> &[u8] {
        if self.all_kept {
            self.snp_bytes_kept(orig_idx)
        } else {
            let s = self.raw_snp_offs[orig_idx] as usize;
            let e = self.raw_snp_offs[orig_idx + 1] as usize;
            &self.file.as_slice()[self.raw_snp_blob_off + s..self.raw_snp_blob_off + e]
        }
    }

    #[inline]
    pub fn chr_bytes_kept(&self, kept_idx: usize) -> &[u8] {
        let row = self.row_prefix_bytes_kept(kept_idx);
        let packed = self.kept_snp_rel[kept_idx];
        let rel = (packed & 0xFFFF) as usize;
        &row[..rel.saturating_sub(1)]
    }

    #[inline]
    pub fn bp_raw_bytes_kept(&self, kept_idx: usize) -> &[u8] {
        let row = self.row_prefix_bytes_kept(kept_idx);
        let packed = self.kept_snp_rel[kept_idx];
        let rel = (packed & 0xFFFF) as usize;
        let len = (packed >> 16) as usize;
        &row[rel + len + 1..]
    }
}

pub struct LoadedRef {
    pub bim: BimData,
    pub geno: GenotypeMatrix,
    pub snp_hash: u64,
    /// Optional pre-baked sorted kept-SNP indices for `--use-ref-print-snps` (zero-copy `mmap`).
    pub default_print_indices: Option<RoSlice<u32>>,
}

#[inline]
fn write_pad(w: &mut BufWriter<File>, pos: &mut usize, align: usize) -> Result<()> {
    let target = align_up(*pos, align);
    if target > *pos {
        let zeros = [0u8; 4096];
        let mut rem = target - *pos;
        while rem > 0 {
            let n = rem.min(zeros.len());
            w.write_all(&zeros[..n])?;
            rem -= n;
        }
        *pos = target;
    }
    Ok(())
}

#[inline]
fn write_slice_bytes<T>(w: &mut BufWriter<File>, pos: &mut usize, data: &[T]) -> Result<u64> {
    let off = *pos as u64;
    let byte_len = std::mem::size_of_val(data);
    if byte_len > 0 {
        let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, byte_len) };
        w.write_all(bytes)?;
        *pos += byte_len;
    }
    Ok(off)
}

#[inline]
fn read_u32(buf: &[u8], off: usize) -> Result<u32> {
    let s = buf.get(off..off + 4).context("Truncated binary header")?;
    Ok(u32::from_le_bytes(s.try_into().unwrap()))
}

#[inline]
fn read_u64(buf: &[u8], off: usize) -> Result<u64> {
    let s = buf.get(off..off + 8).context("Truncated binary header")?;
    Ok(u64::from_le_bytes(s.try_into().unwrap()))
}

#[inline]
fn read_f64(buf: &[u8], off: usize) -> Result<f64> {
    let s = buf.get(off..off + 8).context("Truncated binary header")?;
    Ok(f64::from_le_bytes(s.try_into().unwrap()))
}

fn mapped_slice<T: Copy>(file: &Arc<MappedFile>, off: u64, len: usize) -> Result<RoSlice<T>> {
    if len == 0 {
        return Ok(RoSlice::empty());
    }
    let off = off as usize;
    let align = std::mem::align_of::<T>();
    let byte_len = len
        .checked_mul(std::mem::size_of::<T>())
        .context("Section size overflow")?;
    let end = off.checked_add(byte_len).context("Section offset overflow")?;
    let raw = file.as_slice();
    if end > raw.len() {
        bail!("Binary file truncated (need {} bytes, file has {})", end, raw.len());
    }
    let ptr = unsafe { raw.as_ptr().add(off) };
    if (ptr as usize) % align != 0 {
        bail!("Misaligned section at offset {} (need align {})", off, align);
    }
    Ok(unsafe { RoSlice::from_mapped(file.clone(), ptr as *const T, len) })
}

/// Fixed 256-byte `.ldscref` header layout (all little-endian).
const REF_HDR_SIZE: usize = 256;

/// Pack a loaded PLINK dataset (`bim` + `geno`, plus optional `print_mask`) into `.ldscref`.
pub fn pack_ref(
    out_path: &Path,
    bim: &BimData,
    geno: &GenotypeMatrix,
    maf_min: f64,
    print_mask: Option<&[bool]>,
) -> Result<u64> {
    let m_raw = bim.len();
    let m = geno.m;
    let n = geno.n;
    let tern_w = geno.tern_w;
    if !geno.use_tern || geno.tern.len() != m * tern_w * 128 {
        bail!("pack_ref requires balanced-ternary bitplanes (len={} != {})", geno.tern.len(), m * tern_w * 128);
    }
    let kept_snps_usize: Vec<usize> = (0..m).map(|j| geno.kept_snp(j)).collect();
    let all_kept = m == m_raw && kept_snps_usize.iter().enumerate().all(|(j, &o)| j == o);
    let snp_hash = compute_snp_hash(bim, &kept_snps_usize);

    // Build compact row_prefix_blob ("CHR\tSNP\tBP") + offsets + kept_snp_rel.
    let mut row_prefix_offs = Vec::with_capacity(m + 1);
    let mut kept_snp_rel = Vec::with_capacity(m);
    let mut row_prefix_blob = Vec::with_capacity(m * 22);
    row_prefix_offs.push(0u32);
    for &orig in &kept_snps_usize {
        let c = bim.chr_bytes(orig);
        let sn = bim.snp_bytes(orig);
        let bp = bim.bp_raw_bytes(orig);
        if c.len() + 1 > u16::MAX as usize || sn.len() > u16::MAX as usize {
            bail!("CHR or SNP string exceeds 65535 bytes");
        }
        let rel = (c.len() + 1) as u32;
        let slen = sn.len() as u32;
        kept_snp_rel.push(rel | (slen << 16));
        row_prefix_blob.extend_from_slice(c);
        row_prefix_blob.push(b'\t');
        row_prefix_blob.extend_from_slice(sn);
        row_prefix_blob.push(b'\t');
        row_prefix_blob.extend_from_slice(bp);
        if row_prefix_blob.len() > u32::MAX as usize {
            bail!("Row prefix table exceeds 4 GiB limit");
        }
        row_prefix_offs.push(row_prefix_blob.len() as u32);
    }

    let (raw_snp_offs, raw_snp_blob) = if all_kept {
        (Vec::new(), Vec::new())
    } else {
        let mut offs = Vec::with_capacity(m_raw + 1);
        let mut blob = Vec::with_capacity(m_raw * 12);
        offs.push(0u32);
        for i in 0..m_raw {
            blob.extend_from_slice(bim.snp_bytes(i));
            if blob.len() > u32::MAX as usize {
                bail!("Raw SNP table exceeds 4 GiB limit");
            }
            offs.push(blob.len() as u32);
        }
        (offs, blob)
    };

    let cm_kept: Vec<f64> = kept_snps_usize.iter().map(|&orig| bim.cm_raw(orig)).collect();
    let bp_kept: Vec<f64> = kept_snps_usize.iter().map(|&orig| bim.bp_raw(orig)).collect();
    let kept_snps_u32: Vec<u32> = if all_kept {
        Vec::new()
    } else {
        kept_snps_usize.iter().map(|&orig| orig as u32).collect()
    };

    let (print_bits, print_indices): (Vec<u8>, Vec<u32>) = match print_mask {
        Some(mask) => {
            if mask.len() != m {
                bail!("print_mask length {} != m {}", mask.len(), m);
            }
            let mut bits = vec![0u8; (m + 7) / 8];
            let mut idxs = Vec::new();
            for (j, &keep) in mask.iter().enumerate() {
                if keep {
                    bits[j >> 3] |= 1u8 << (j & 7);
                    idxs.push(j as u32);
                }
            }
            (bits, idxs)
        }
        None => (Vec::new(), Vec::new()),
    };

    let mut flags = 0u32;
    if all_kept {
        flags |= REF_FLAG_IDENTITY_KEPT;
    }
    if geno.has_any_miss {
        flags |= REF_FLAG_HAS_MISS;
    }
    if print_mask.is_some() {
        flags |= REF_FLAG_HAS_PRINT_MASK;
    }

    let file = File::create(out_path)
        .with_context(|| format!("Failed to create {}", out_path.display()))?;
    let mut w = BufWriter::with_capacity(4 * 1024 * 1024, file);
    // Reserve header space (rewritten at end once all offsets are known).
    w.write_all(&[0u8; REF_HDR_SIZE])?;
    let mut pos = REF_HDR_SIZE;

    // 4096-byte align ternary bitplanes for clean page + 64B AVX-512 alignment.
    write_pad(&mut w, &mut pos, 4096)?;
    let off_tern = write_slice_bytes(&mut w, &mut pos, &geno.tern[..])?;

    write_pad(&mut w, &mut pos, 64)?;
    let off_gsum = write_slice_bytes(&mut w, &mut pos, &geno.gsum[..])?;
    write_pad(&mut w, &mut pos, 64)?;
    let off_sadj = write_slice_bytes(&mut w, &mut pos, &geno.sadj[..])?;
    write_pad(&mut w, &mut pos, 64)?;
    let off_avg = write_slice_bytes(&mut w, &mut pos, &geno.avg[..])?;
    write_pad(&mut w, &mut pos, 64)?;
    let off_inv_std = write_slice_bytes(&mut w, &mut pos, &geno.inv_std[..])?;
    write_pad(&mut w, &mut pos, 64)?;
    let off_inv_n_std = write_slice_bytes(&mut w, &mut pos, &geno.inv_n_std[..])?;
    write_pad(&mut w, &mut pos, 64)?;
    let off_c_shift = write_slice_bytes(&mut w, &mut pos, &geno.c_shift[..])?;
    write_pad(&mut w, &mut pos, 64)?;
    let off_maf = write_slice_bytes(&mut w, &mut pos, &geno.maf[..])?;
    write_pad(&mut w, &mut pos, 64)?;
    let off_cm = write_slice_bytes(&mut w, &mut pos, &cm_kept)?;
    write_pad(&mut w, &mut pos, 64)?;
    let off_bp = write_slice_bytes(&mut w, &mut pos, &bp_kept)?;

    write_pad(&mut w, &mut pos, 64)?;
    let off_row_prefix_offs = write_slice_bytes(&mut w, &mut pos, &row_prefix_offs)?;
    write_pad(&mut w, &mut pos, 64)?;
    let off_kept_snp_rel = write_slice_bytes(&mut w, &mut pos, &kept_snp_rel)?;
    write_pad(&mut w, &mut pos, 64)?;
    let off_row_prefix_blob = write_slice_bytes(&mut w, &mut pos, &row_prefix_blob)?;
    let row_prefix_blob_len = row_prefix_blob.len() as u64;

    let (off_kept_snps, off_raw_snp_offs, off_raw_snp_blob, raw_snp_blob_len) = if all_kept {
        (0u64, 0u64, 0u64, 0u64)
    } else {
        write_pad(&mut w, &mut pos, 64)?;
        let ok = write_slice_bytes(&mut w, &mut pos, &kept_snps_u32)?;
        write_pad(&mut w, &mut pos, 64)?;
        let oro = write_slice_bytes(&mut w, &mut pos, &raw_snp_offs)?;
        write_pad(&mut w, &mut pos, 64)?;
        let orb = write_slice_bytes(&mut w, &mut pos, &raw_snp_blob)?;
        (ok, oro, orb, raw_snp_blob.len() as u64)
    };

    let (off_print_bits, off_print_indices, n_print_snps) = if print_mask.is_some() {
        write_pad(&mut w, &mut pos, 64)?;
        let ob = write_slice_bytes(&mut w, &mut pos, &print_bits)?;
        write_pad(&mut w, &mut pos, 64)?;
        let oi = write_slice_bytes(&mut w, &mut pos, &print_indices)?;
        (ob, oi, print_indices.len() as u64)
    } else {
        (0u64, 0u64, 0u64)
    };

    let (off_miss_prefix, off_miss_offs, off_miss_idx, off_miss_snp_id, off_miss_bits, n_miss_snps, n_miss_entries) =
        if geno.has_any_miss {
            let n_ms = if geno.miss_n_words > 0 {
                geno.miss_bitsets.len() / geno.miss_n_words
            } else {
                0
            };
            write_pad(&mut w, &mut pos, 64)?;
            let o1 = write_slice_bytes(&mut w, &mut pos, &geno.miss_prefix_count[..])?;
            write_pad(&mut w, &mut pos, 64)?;
            let o2 = write_slice_bytes(&mut w, &mut pos, &geno.miss_offsets[..])?;
            write_pad(&mut w, &mut pos, 64)?;
            let o3 = write_slice_bytes(&mut w, &mut pos, &geno.miss_indices[..])?;
            write_pad(&mut w, &mut pos, 64)?;
            let o4 = write_slice_bytes(&mut w, &mut pos, &geno.miss_snp_id[..])?;
            write_pad(&mut w, &mut pos, 64)?;
            let o5 = write_slice_bytes(&mut w, &mut pos, &geno.miss_bitsets[..])?;
            (o1, o2, o3, o4, o5, n_ms as u64, geno.miss_indices.len() as u64)
        } else {
            (0, 0, 0, 0, 0, 0, 0)
        };

    w.flush()?;
    let mut file = w.into_inner()?;
    use std::io::Seek;
    file.seek(std::io::SeekFrom::Start(0))?;

    let mut hdr = [0u8; REF_HDR_SIZE];
    hdr[0..8].copy_from_slice(&REF_MAGIC);
    hdr[8..12].copy_from_slice(&REF_VERSION.to_le_bytes());
    hdr[12..16].copy_from_slice(&flags.to_le_bytes());
    hdr[16..24].copy_from_slice(&(m_raw as u64).to_le_bytes());
    hdr[24..32].copy_from_slice(&(m as u64).to_le_bytes());
    hdr[32..40].copy_from_slice(&(n as u64).to_le_bytes());
    hdr[40..48].copy_from_slice(&(tern_w as u64).to_le_bytes());
    hdr[48..56].copy_from_slice(&maf_min.to_le_bytes());
    hdr[56..64].copy_from_slice(&snp_hash.to_le_bytes());
    hdr[64..72].copy_from_slice(&off_tern.to_le_bytes());
    hdr[72..80].copy_from_slice(&off_gsum.to_le_bytes());
    hdr[80..88].copy_from_slice(&off_sadj.to_le_bytes());
    hdr[88..96].copy_from_slice(&off_avg.to_le_bytes());
    hdr[96..104].copy_from_slice(&off_inv_std.to_le_bytes());
    hdr[104..112].copy_from_slice(&off_inv_n_std.to_le_bytes());
    hdr[112..120].copy_from_slice(&off_c_shift.to_le_bytes());
    hdr[120..128].copy_from_slice(&off_maf.to_le_bytes());
    hdr[128..136].copy_from_slice(&off_cm.to_le_bytes());
    hdr[136..144].copy_from_slice(&off_bp.to_le_bytes());
    hdr[144..152].copy_from_slice(&off_row_prefix_offs.to_le_bytes());
    hdr[152..160].copy_from_slice(&off_kept_snp_rel.to_le_bytes());
    hdr[160..168].copy_from_slice(&off_row_prefix_blob.to_le_bytes());
    hdr[168..176].copy_from_slice(&row_prefix_blob_len.to_le_bytes());
    hdr[176..184].copy_from_slice(&off_kept_snps.to_le_bytes());
    hdr[184..192].copy_from_slice(&off_raw_snp_offs.to_le_bytes());
    hdr[192..200].copy_from_slice(&off_raw_snp_blob.to_le_bytes());
    hdr[200..208].copy_from_slice(&raw_snp_blob_len.to_le_bytes());
    hdr[208..216].copy_from_slice(&off_print_bits.to_le_bytes());
    hdr[216..224].copy_from_slice(&off_print_indices.to_le_bytes());
    hdr[224..232].copy_from_slice(&n_print_snps.to_le_bytes());
    // Missingness footer stored in bytes 232..256 via a small missingness subheader or inline?
    // Wait: we need 5 offsets + 3 counts for missingness when has_any_miss -> store a 64B miss_hdr at off_miss_hdr!
    // Let's write a 64B miss_hdr at the end if has_any_miss!
    let off_miss_hdr = if geno.has_any_miss {
        file.seek(std::io::SeekFrom::End(0))?;
        let mut cur = pos;
        let pad = align_up(cur, 64) - cur;
        if pad > 0 {
            file.write_all(&vec![0u8; pad])?;
            cur += pad;
        }
        let mut mh = [0u8; 64];
        mh[0..8].copy_from_slice(&off_miss_prefix.to_le_bytes());
        mh[8..16].copy_from_slice(&off_miss_offs.to_le_bytes());
        mh[16..24].copy_from_slice(&off_miss_idx.to_le_bytes());
        mh[24..32].copy_from_slice(&off_miss_snp_id.to_le_bytes());
        mh[32..40].copy_from_slice(&off_miss_bits.to_le_bytes());
        mh[40..48].copy_from_slice(&n_miss_snps.to_le_bytes());
        mh[48..56].copy_from_slice(&n_miss_entries.to_le_bytes());
        mh[56..64].copy_from_slice(&(geno.miss_n_words as u64).to_le_bytes());
        file.write_all(&mh)?;
        pos = cur + 64;
        cur as u64
    } else {
        0u64
    };
    hdr[232..240].copy_from_slice(&off_miss_hdr.to_le_bytes());
    file.seek(std::io::SeekFrom::Start(0))?;
    file.write_all(&hdr)?;
    file.flush()?;
    Ok(pos as u64)
}

/// Zero-copy `mmap` loader for `.ldscref`.
pub fn load_ref(path: &Path) -> Result<LoadedRef> {
    let file = Arc::new(MappedFile::open_lazy(path)?);
    let raw = file.as_slice();
    if raw.len() < REF_HDR_SIZE {
        bail!("{} is too small to be a .ldscref file", path.display());
    }
    if raw[0..8] != REF_MAGIC {
        bail!("{} has invalid .ldscref magic", path.display());
    }
    let version = read_u32(raw, 8)?;
    if version != REF_VERSION {
        bail!("Unsupported .ldscref version {} (expected {})", version, REF_VERSION);
    }
    let flags = read_u32(raw, 12)?;
    let all_kept = (flags & REF_FLAG_IDENTITY_KEPT) != 0;
    let has_any_miss = (flags & REF_FLAG_HAS_MISS) != 0;
    let has_print_mask = (flags & REF_FLAG_HAS_PRINT_MASK) != 0;

    let m_raw = read_u64(raw, 16)? as usize;
    let m = read_u64(raw, 24)? as usize;
    let n = read_u64(raw, 32)? as usize;
    let tern_w = read_u64(raw, 40)? as usize;
    let _maf_min = read_f64(raw, 48)?;
    let snp_hash = read_u64(raw, 56)?;

    let off_tern = read_u64(raw, 64)? as usize;
    let off_gsum = read_u64(raw, 72)?;
    let off_sadj = read_u64(raw, 80)?;
    let off_avg = read_u64(raw, 88)?;
    let off_inv_std = read_u64(raw, 96)?;
    let off_inv_n_std = read_u64(raw, 104)?;
    let off_c_shift = read_u64(raw, 112)?;
    let off_maf = read_u64(raw, 120)?;
    let off_cm = read_u64(raw, 128)?;
    let off_bp = read_u64(raw, 136)?;
    let off_row_prefix_offs = read_u64(raw, 144)?;
    let off_kept_snp_rel = read_u64(raw, 152)?;
    let off_row_prefix_blob = read_u64(raw, 160)? as usize;
    let row_prefix_blob_len = read_u64(raw, 168)? as usize;
    let off_kept_snps = read_u64(raw, 176)?;
    let off_raw_snp_offs = read_u64(raw, 184)?;
    let off_raw_snp_blob = read_u64(raw, 192)? as usize;
    let raw_snp_blob_len = read_u64(raw, 200)? as usize;
    let off_print_bits = read_u64(raw, 208)? as usize;
    let off_print_indices = read_u64(raw, 216)?;
    let n_print_snps = read_u64(raw, 224)? as usize;
    let off_miss_hdr = read_u64(raw, 232)? as usize;

    let tern_bytes = m
        .checked_mul(tern_w)
        .and_then(|v| v.checked_mul(128))
        .context("tern size overflow")?;
    if off_tern + tern_bytes > raw.len() || off_tern % 64 != 0 {
        bail!("Invalid tern section in {}", path.display());
    }
    if off_row_prefix_blob + row_prefix_blob_len > raw.len() {
        bail!("Invalid row_prefix_blob section in {}", path.display());
    }
    if !all_kept && off_raw_snp_blob + raw_snp_blob_len > raw.len() {
        bail!("Invalid raw_snp_blob section in {}", path.display());
    }

    // Advise kernel for hot ternary planes + stats (hugepages when large).
    file.advise_willneed(off_tern, tern_bytes);

    let tern = AlignedBuf::from_mapped(file.clone(), off_tern, tern_bytes);
    let gsum = mapped_slice::<i64>(&file, off_gsum, m)?;
    let sadj = mapped_slice::<i64>(&file, off_sadj, m)?;
    let avg = mapped_slice::<f64>(&file, off_avg, m)?;
    let inv_std = mapped_slice::<f64>(&file, off_inv_std, m)?;
    let inv_n_std = mapped_slice::<f64>(&file, off_inv_n_std, m)?;
    let c_shift = mapped_slice::<f64>(&file, off_c_shift, m)?;
    let maf = mapped_slice::<f64>(&file, off_maf, m)?;
    let cm_kept = mapped_slice::<f64>(&file, off_cm, m)?;
    let bp_kept = mapped_slice::<f64>(&file, off_bp, m)?;

    let row_prefix_offs = mapped_slice::<u32>(&file, off_row_prefix_offs, m + 1)?;
    let kept_snp_rel = mapped_slice::<u32>(&file, off_kept_snp_rel, m)?;
    let kept_snps_u32 = if all_kept {
        RoSlice::empty()
    } else {
        mapped_slice::<u32>(&file, off_kept_snps, m)?
    };
    let raw_snp_offs = if all_kept {
        RoSlice::empty()
    } else {
        mapped_slice::<u32>(&file, off_raw_snp_offs, m_raw + 1)?
    };

    let (miss_prefix_count, miss_offsets, miss_indices, miss_snp_id, miss_bitsets, miss_n_words) =
        if has_any_miss {
            if off_miss_hdr + 64 > raw.len() {
                bail!("Truncated missingness header in {}", path.display());
            }
            let o1 = read_u64(raw, off_miss_hdr)?;
            let o2 = read_u64(raw, off_miss_hdr + 8)?;
            let o3 = read_u64(raw, off_miss_hdr + 16)?;
            let o4 = read_u64(raw, off_miss_hdr + 24)?;
            let o5 = read_u64(raw, off_miss_hdr + 32)?;
            let n_ms = read_u64(raw, off_miss_hdr + 40)? as usize;
            let n_me = read_u64(raw, off_miss_hdr + 48)? as usize;
            let nw = read_u64(raw, off_miss_hdr + 56)? as usize;
            (
                mapped_slice::<u32>(&file, o1, m + 1)?,
                mapped_slice::<u32>(&file, o2, m + 1)?,
                mapped_slice::<u32>(&file, o3, n_me)?,
                mapped_slice::<u32>(&file, o4, m)?,
                mapped_slice::<u64>(&file, o5, n_ms * nw)?,
                nw,
            )
        } else {
            (
                RoSlice::empty(),
                RoSlice::empty(),
                RoSlice::empty(),
                RoSlice::empty(),
                RoSlice::empty(),
                (n + 63) / 64,
            )
        };

    let default_print_indices = if has_print_mask {
        let bits_len = (m + 7) / 8;
        if off_print_bits + bits_len > raw.len() {
            bail!("Truncated print mask in {}", path.display());
        }
        let indices = mapped_slice::<u32>(&file, off_print_indices, n_print_snps)?;
        Some(indices)
    } else {
        None
    };

    let use_tern = crate::l2::tern::available()
        && std::env::var("LDSC_ENGINE").map(|v| v != "vnni").unwrap_or(true)
        && std::env::var_os("LDSC_NO_FLIP").is_none();
    let stride_bytes = (n + 63) & !63;
    let k4 = (n + 3) / 4;
    // If CPU lacks AVX-512 VPOPCNTDQ or user forced LDSC_ENGINE=vnni, reconstruct u8 dosages from planes!
    let dosages = if use_tern {
        AlignedBuf::new_uninit(0)
    } else {
        let mut dos = AlignedBuf::new_uninit(m * stride_bytes);
        let tern_u64 = unsafe { std::slice::from_raw_parts(tern.as_ptr() as *const u64, m * tern_w * 16) };
        let words = tern_w * 16;
        dos.par_chunks_mut(stride_bytes)
            .enumerate()
            .for_each(|(i, row)| {
                let p = &tern_u64[i * words..(i + 1) * words];
                for k in 0..n {
                    let blk = k >> 9;
                    let w = (k >> 6) & 7;
                    let bit = 1u64 << (k & 63);
                    let nz = (p[blk * 16 + w] & bit) != 0;
                    let neg = (p[blk * 16 + 8 + w] & bit) != 0;
                    row[k] = if !nz { 1 } else if neg { 0 } else { 2 };
                }
                row[n..].fill(0);
            });
        dos
    };

    let ref_bim = RefBim {
        file: file.clone(),
        m_raw,
        all_kept,
        row_prefix_offs,
        row_prefix_blob_off: off_row_prefix_blob,
        kept_snp_rel,
        raw_snp_offs,
        raw_snp_blob_off: off_raw_snp_blob,
        cm_kept,
        bp_kept,
    };

    let geno = GenotypeMatrix {
        m,
        n,
        stride_bytes,
        k4,
        dosages,
        tern,
        tern_w,
        gsum,
        sadj,
        use_tern,
        avg,
        inv_std,
        inv_n_std,
        c_shift,
        kept_snps_u32,
        all_kept,
        freq: RoSlice::empty(),
        maf,
        has_any_miss,
        miss_prefix_count,
        miss_offsets,
        miss_indices,
        miss_snp_id,
        miss_bitsets,
        miss_n_words,
    };

    Ok(LoadedRef {
        bim: BimData::Ref(ref_bim),
        geno,
        snp_hash,
        default_print_indices,
    })
}

// =================================================================================================
// `.bannot` binary annotation format (v1)
// =================================================================================================

const BAN_HDR_SIZE: usize = 128;

/// Pack a parsed `AnnotData` into zero-copy `.bannot` format.
pub fn pack_annot(out_path: &Path, annot: &AnnotData, m: usize, ref_snp_hash: u64) -> Result<u64> {
    let file = File::create(out_path)
        .with_context(|| format!("Failed to create {}", out_path.display()))?;
    let mut w = BufWriter::with_capacity(4 * 1024 * 1024, file);
    w.write_all(&[0u8; BAN_HDR_SIZE])?;
    let mut pos = BAN_HDR_SIZE;

    // Serialize column names: u32 count, then (u32 len, utf8 bytes) each.
    let mut col_buf = Vec::new();
    col_buf.extend_from_slice(&(annot.colnames.len() as u32).to_le_bytes());
    for name in &annot.colnames {
        col_buf.extend_from_slice(&(name.len() as u32).to_le_bytes());
        col_buf.extend_from_slice(name.as_bytes());
    }
    write_pad(&mut w, &mut pos, 64)?;
    let off_colnames = write_slice_bytes(&mut w, &mut pos, &col_buf)?;
    let colnames_len = col_buf.len() as u64;

    let (kind, n_words, off_primary, off_secondary) = if let Some(ref bin) = annot.binary {
        write_pad(&mut w, &mut pos, 64)?;
        let o1 = write_slice_bytes(&mut w, &mut pos, &bin.raw_masks[..])?;
        write_pad(&mut w, &mut pos, 64)?;
        let o2 = write_slice_bytes(&mut w, &mut pos, &bin.xor_next[..])?;
        (BAN_KIND_BINARY, bin.n_words as u64, o1, o2)
    } else {
        write_pad(&mut w, &mut pos, 64)?;
        let o1 = write_slice_bytes(&mut w, &mut pos, &annot.data[..])?;
        (BAN_KIND_DENSE, 0u64, o1, 0u64)
    };

    w.flush()?;
    let mut file = w.into_inner()?;
    use std::io::Seek;
    file.seek(std::io::SeekFrom::Start(0))?;

    let mut hdr = [0u8; BAN_HDR_SIZE];
    hdr[0..8].copy_from_slice(&BAN_MAGIC);
    hdr[8..12].copy_from_slice(&BAN_VERSION.to_le_bytes());
    hdr[12..16].copy_from_slice(&kind.to_le_bytes());
    hdr[16..24].copy_from_slice(&(m as u64).to_le_bytes());
    hdr[24..32].copy_from_slice(&(annot.n_annot as u64).to_le_bytes());
    hdr[32..40].copy_from_slice(&n_words.to_le_bytes());
    hdr[40..44].copy_from_slice(&(u32::from(annot.is_all_int)).to_le_bytes());
    hdr[48..56].copy_from_slice(&ref_snp_hash.to_le_bytes());
    hdr[56..64].copy_from_slice(&off_colnames.to_le_bytes());
    hdr[64..72].copy_from_slice(&colnames_len.to_le_bytes());
    hdr[72..80].copy_from_slice(&off_primary.to_le_bytes());
    hdr[80..88].copy_from_slice(&off_secondary.to_le_bytes());
    file.write_all(&hdr)?;
    file.flush()?;
    Ok(pos as u64)
}

/// Zero-copy `mmap` loader for a single `.bannot` file.
pub fn load_bannot(
    path: &Path,
    expected_m: usize,
    expected_snp_hash: Option<u64>,
    need_reduction: bool,
) -> Result<AnnotData> {
    let file = Arc::new(MappedFile::open_lazy(path)?);
    let raw = file.as_slice();
    if raw.len() < BAN_HDR_SIZE {
        bail!("{} is too small to be a .bannot file", path.display());
    }
    if raw[0..8] != BAN_MAGIC {
        bail!("{} has invalid .bannot magic", path.display());
    }
    let version = read_u32(raw, 8)?;
    if version != BAN_VERSION {
        bail!("Unsupported .bannot version {} (expected {})", version, BAN_VERSION);
    }
    let kind = read_u32(raw, 12)?;
    let m = read_u64(raw, 16)? as usize;
    let n_annot = read_u64(raw, 24)? as usize;
    let n_words = read_u64(raw, 32)? as usize;
    let is_all_int = read_u32(raw, 40)? != 0;
    let ref_snp_hash = read_u64(raw, 48)?;
    let off_colnames = read_u64(raw, 56)? as usize;
    let colnames_len = read_u64(raw, 64)? as usize;
    let off_primary = read_u64(raw, 72)?;
    let off_secondary = read_u64(raw, 80)?;

    if m != expected_m {
        bail!(
            ".bannot {} has {} SNPs, expected {} (matching reference panel)",
            path.display(),
            m,
            expected_m
        );
    }
    if let Some(eh) = expected_snp_hash {
        if ref_snp_hash != 0 && eh != 0 && ref_snp_hash != eh {
            bail!(
                ".bannot {} SNP hash {:#x} does not match reference panel {:#x}",
                path.display(),
                ref_snp_hash,
                eh
            );
        }
    }
    if off_colnames + colnames_len > raw.len() || colnames_len < 4 {
        bail!("Corrupt colnames section in {}", path.display());
    }
    let cslice = &raw[off_colnames..off_colnames + colnames_len];
    let n_cols = u32::from_le_bytes(cslice[0..4].try_into().unwrap()) as usize;
    if n_cols != n_annot {
        bail!("Colnames count {} != n_annot {} in {}", n_cols, n_annot, path.display());
    }
    let mut colnames = Vec::with_capacity(n_cols);
    let mut cp = 4usize;
    for _ in 0..n_cols {
        if cp + 4 > cslice.len() {
            bail!("Truncated colname length in {}", path.display());
        }
        let l = u32::from_le_bytes(cslice[cp..cp + 4].try_into().unwrap()) as usize;
        cp += 4;
        if cp + l > cslice.len() {
            bail!("Truncated colname bytes in {}", path.display());
        }
        colnames.push(std::str::from_utf8(&cslice[cp..cp + l])?.to_owned());
        cp += l;
    }

    match kind {
        BAN_KIND_BINARY => {
            let expected_words = (n_annot + 63) / 64;
            if n_words != expected_words {
                bail!("Invalid n_words {} for n_annot {}", n_words, n_annot);
            }
            let raw_masks = mapped_slice::<u64>(&file, off_primary, n_words * m)?;
            let xor_next = mapped_slice::<u64>(&file, off_secondary, n_words * m)?;
            let plan = if need_reduction && n_words == 1 {
                BinaryAnnotPlan::build(raw_masks.to_vec(), n_annot)
            } else {
                BinaryAnnotPlan::from_mapped_words(raw_masks, xor_next, n_annot, n_words, m)
            };
            Ok(AnnotData {
                colnames,
                n_annot,
                data: RoSlice::empty(),
                binary: Some(plan),
                is_all_int: true,
            })
        }
        BAN_KIND_DENSE => {
            let data = mapped_slice::<f64>(&file, off_primary, m * n_annot)?;
            Ok(AnnotData {
                colnames,
                n_annot,
                data,
                binary: None,
                is_all_int,
            })
        }
        _ => bail!("Unknown .bannot kind {} in {}", kind, path.display()),
    }
}

/// Load one or more comma-separated `.bannot` files.
/// Single file: 100% zero-copy `mmap`.
/// Multiple files: concatenates all binary columns into multi-word `u64` masks so all annotation
/// sets are scored in ONE single pass over the genotype panel!
pub fn load_bannot_list(
    paths: &[std::path::PathBuf],
    expected_m: usize,
    expected_snp_hash: Option<u64>,
    need_reduction: bool,
) -> Result<AnnotData> {
    if paths.is_empty() {
        bail!("Empty --bannot list");
    }
    if paths.len() == 1 {
        return load_bannot(&paths[0], expected_m, expected_snp_hash, need_reduction);
    }
    let mut loaded: Vec<AnnotData> = Vec::with_capacity(paths.len());
    for p in paths {
        loaded.push(load_bannot(p, expected_m, expected_snp_hash, false)?);
    }
    let total_annot: usize = loaded.iter().map(|a| a.n_annot).sum();
    let mut colnames = Vec::with_capacity(total_annot);
    for a in &loaded {
        colnames.extend(a.colnames.iter().cloned());
    }
    let all_binary = loaded.iter().all(|a| a.binary.is_some());
    if all_binary {
        let m = expected_m;
        let n_words = (total_annot + 63) / 64;
        let mut raw_masks = vec![0u64; n_words * m];
        // Pack bit-streams from each source binary annot into contiguous bit offsets.
        let mut bit_off = 0usize;
        for a in &loaded {
            let plan = a.binary.as_ref().unwrap();
            let src_n = plan.n_annot;
            let src_w = plan.n_words;
            for sw in 0..src_w {
                let bits_in_sw = (src_n - sw * 64).min(64);
                let src_mask = if bits_in_sw == 64 { u64::MAX } else { (1u64 << bits_in_sw) - 1 };
                let dst_bit = bit_off + sw * 64;
                let dw = dst_bit / 64;
                let shift = dst_bit % 64;
                let src_slice = &plan.raw_masks[sw * m..(sw + 1) * m];
                if shift == 0 {
                    let dst_slice = &mut raw_masks[dw * m..(dw + 1) * m];
                    dst_slice
                        .par_iter_mut()
                        .zip(src_slice.par_iter())
                        .for_each(|(d, &s)| *d |= s & src_mask);
                } else {
                    let (left, right) = raw_masks.split_at_mut((dw + 1) * m);
                    let dst_lo = &mut left[dw * m..(dw + 1) * m];
                    dst_lo
                        .par_iter_mut()
                        .zip(src_slice.par_iter())
                        .for_each(|(d, &s)| *d |= (s & src_mask) << shift);
                    if shift + bits_in_sw > 64 {
                        let dst_hi = &mut right[0..m];
                        let rshift = 64 - shift;
                        dst_hi
                            .par_iter_mut()
                            .zip(src_slice.par_iter())
                            .for_each(|(d, &s)| *d |= (s & src_mask) >> rshift);
                    }
                }
            }
            bit_off += src_n;
        }
        let plan = if need_reduction && n_words == 1 {
            BinaryAnnotPlan::build(raw_masks, total_annot)
        } else {
            BinaryAnnotPlan::from_words(raw_masks, total_annot, m)
        };
        Ok(AnnotData {
            colnames,
            n_annot: total_annot,
            data: RoSlice::empty(),
            binary: Some(plan),
            is_all_int: true,
        })
    } else {
        // Mixed binary + dense: materialize dense f64.
        let m = expected_m;
        let is_all_int = loaded.iter().all(|a| a.is_all_int);
        for a in &mut loaded {
            a.ensure_dense();
        }
        let mut data = vec![0.0f64; m * total_annot];
        data.par_chunks_mut(total_annot).enumerate().for_each(|(i, row)| {
            let mut off = 0usize;
            for a in &loaded {
                let na = a.n_annot;
                row[off..off + na].copy_from_slice(&a.data[i * na..(i + 1) * na]);
                off += na;
            }
        });
        Ok(AnnotData {
            colnames,
            n_annot: total_annot,
            data: RoSlice::from_vec(data),
            binary: None,
            is_all_int,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::l2::plink::{read_and_normalize_bed_ex, read_bim, read_fam};
    use std::path::PathBuf;

    fn plink_fixture_base() -> PathBuf {
        crate::l2::plink::synthetic_plink_fixture("refbin")
    }

    #[test]
    fn test_ldscref_roundtrip_with_missing_and_dropped_snps() {
        let base = plink_fixture_base();
        let bim = read_bim(&base.with_extension("bim")).unwrap();
        let fam = read_fam(&base.with_extension("fam")).unwrap();
        let geno = read_and_normalize_bed_ex(
            &base.with_extension("bed"),
            bim.len(),
            fam.iids.len(),
            None,
            None,
            0.0,
            None,
            true,
        )
        .unwrap();
        // Fixture has 8 raw SNPs, 4 kept SNPs (dropped monomorphic), and missing genotypes!
        assert_eq!(bim.len(), 8);
        assert_eq!(geno.m, 4);
        assert!(geno.has_any_miss);

        let print_mask = vec![true, false, true, false];
        let tmp_ref = std::env::temp_dir().join(format!("test_roundtrip_{}.ldscref", std::process::id()));
        pack_ref(&tmp_ref, &bim, &geno, 0.0, Some(&print_mask)).unwrap();

        let loaded = load_ref(&tmp_ref).unwrap();
        let _ = std::fs::remove_file(&tmp_ref);

        assert_eq!(loaded.geno.m, geno.m);
        assert_eq!(loaded.geno.n, geno.n);
        assert_eq!(loaded.geno.has_any_miss, geno.has_any_miss);
        assert_eq!(&loaded.geno.tern[..], &geno.tern[..]);
        assert_eq!(&loaded.geno.gsum[..], &geno.gsum[..]);
        assert_eq!(&loaded.geno.sadj[..], &geno.sadj[..]);
        assert_eq!(&loaded.geno.avg[..], &geno.avg[..]);
        assert_eq!(&loaded.geno.inv_std[..], &geno.inv_std[..]);
        assert_eq!(&loaded.geno.inv_n_std[..], &geno.inv_n_std[..]);
        assert_eq!(&loaded.geno.c_shift[..], &geno.c_shift[..]);
        assert_eq!(&loaded.geno.maf[..], &geno.maf[..]);
        assert_eq!(&loaded.geno.miss_prefix_count[..], &geno.miss_prefix_count[..]);
        assert_eq!(&loaded.geno.miss_offsets[..], &geno.miss_offsets[..]);
        assert_eq!(&loaded.geno.miss_indices[..], &geno.miss_indices[..]);
        assert_eq!(&loaded.geno.miss_snp_id[..], &geno.miss_snp_id[..]);
        assert_eq!(&loaded.geno.miss_bitsets[..], &geno.miss_bitsets[..]);

        let pids: Vec<u32> = loaded.default_print_indices.unwrap().to_vec();
        assert_eq!(pids, vec![0u32, 2u32]);
        for j in 0..geno.m {
            let orig = geno.kept_snp(j);
            assert_eq!(loaded.geno.kept_snp(j), orig);
            let expected_prefix = format!(
                "{}\t{}\t{}",
                std::str::from_utf8(bim.chr_bytes(orig)).unwrap(),
                std::str::from_utf8(bim.snp_bytes(orig)).unwrap(),
                std::str::from_utf8(bim.bp_raw_bytes(orig)).unwrap()
            );
            assert_eq!(
                loaded.bim.row_prefix_bytes_kept(j).unwrap(),
                expected_prefix.as_bytes()
            );
        }
    }

    #[test]
    fn test_bannot_roundtrip_multiword_and_concat() {
        let m = 16usize;
        let n1 = 70usize; // > 64 -> 2 words!
        let n2 = 5usize;
        let w1 = (n1 + 63) / 64;
        let mut raw1 = vec![0u64; w1 * m];
        for i in 0..m {
            raw1[i] = 1u64 | (1u64 << (i % 64));
            raw1[m + i] = if i % 2 == 0 { 0b101011 } else { 0b010101 };
        }
        let a1 = AnnotData {
            colnames: (0..n1).map(|c| format!("A{}", c)).collect(),
            n_annot: n1,
            data: RoSlice::empty(),
            binary: Some(BinaryAnnotPlan::from_words(raw1.clone(), n1, m)),
            is_all_int: true,
        };
        let mut raw2 = vec![0u64; m];
        for i in 0..m {
            raw2[i] = ((i as u64) & 31) | 1;
        }
        let a2 = AnnotData {
            colnames: (0..n2).map(|c| format!("B{}", c)).collect(),
            n_annot: n2,
            data: RoSlice::empty(),
            binary: Some(BinaryAnnotPlan::from_words(raw2.clone(), n2, m)),
            is_all_int: true,
        };

        let p1 = std::env::temp_dir().join(format!("test_ban1_{}.bannot", std::process::id()));
        let p2 = std::env::temp_dir().join(format!("test_ban2_{}.bannot", std::process::id()));
        pack_annot(&p1, &a1, m, 0x12345678).unwrap();
        pack_annot(&p2, &a2, m, 0x12345678).unwrap();

        let l1 = load_bannot(&p1, m, Some(0x12345678), false).unwrap();
        assert_eq!(l1.n_annot, n1);
        assert_eq!(&l1.binary.as_ref().unwrap().raw_masks[..], &raw1[..]);

        // Mismatched hash must fail cleanly
        assert!(load_bannot(&p1, m, Some(0x99999999), false).is_err());

        // Concatenating p1 (70 cols) + p2 (5 cols) -> 75 cols (2 words)
        let comb = load_bannot_list(&[p1.clone(), p2.clone()], m, Some(0x12345678), false).unwrap();
        assert_eq!(comb.n_annot, n1 + n2);
        let plan = comb.binary.as_ref().unwrap();
        assert_eq!(plan.n_words, 2);
        for i in 0..m {
            for c in 0..n1 {
                let b_got = (plan.raw_masks[(c / 64) * m + i] >> (c % 64)) & 1;
                let b_exp = (raw1[(c / 64) * m + i] >> (c % 64)) & 1;
                assert_eq!(b_got, b_exp);
            }
            for c in 0..n2 {
                let tc = n1 + c;
                let b_got = (plan.raw_masks[(tc / 64) * m + i] >> (tc % 64)) & 1;
                let b_exp = (raw2[i] >> c) & 1;
                assert_eq!(b_got, b_exp);
            }
        }

        let _ = std::fs::remove_file(&p1);
        let _ = std::fs::remove_file(&p2);
    }
}
