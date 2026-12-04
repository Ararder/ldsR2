use crate::l2::annot::AnnotData;
use crate::l2::plink::{BimData, GenotypeMatrix};
use anyhow::{bail, Context, Result};
use flate2::write::GzEncoder;
use flate2::Compression;
use rayon::prelude::*;
use std::fs::File;
use std::io::{BufWriter, Write};

const DIGITS2: &[u8; 200] = b"\
00010203040506070809\
10111213141516171819\
20212223242526272829\
30313233343536373839\
40414243444546474849\
50515253545556575859\
60616263646566676869\
70717273747576777879\
80818283848586878889\
90919293949596979899";

/// Fast formatting of f64 with 3 decimal places matching C/Python printf `%.3f`
/// (exact round-half-to-even; falls back to `write!("{:.3}")` near half-way ties or for huge/non-finite).
#[inline]
fn write_f64_3(out: &mut Vec<u8>, val: f64) {
    if !val.is_finite() || val.abs() > 1e9 {
        let _ = write!(out, "{:.3}", val);
        return;
    }
    let abs_scaled = val.abs() * 1000.0;
    // If within 1e-4 of a half-integer, fall back to exact decimal formatting so double rounding
    // in `val * 1000.0` can never disagree with C/Python `%.3f` (e.g. 0.1455 -> "0.145").
    if ((abs_scaled - abs_scaled.floor()) - 0.5).abs() < 1e-4 {
        let _ = write!(out, "{:.3}", val);
        return;
    }
    if val.is_sign_negative() {
        out.push(b'-');
    }
    let abs_int = abs_scaled.round_ties_even() as u64;
    let whole = abs_int / 1000;
    let frac = (abs_int % 1000) as usize;
    write_u64(out, whole);
    let hi = frac / 100;
    let lo = (frac % 100) * 2;
    let suffix = [b'.', b'0' + hi as u8, DIGITS2[lo], DIGITS2[lo + 1]];
    out.extend_from_slice(&suffix);
}

/// Fast `%.3f` formatting straight into a raw buffer with at least 32 free bytes (writes at most
/// 15 bytes for `|val| <= 1e9`). Returns `None` if the value needs the exact `Vec`-growing path.
#[inline]
unsafe fn write_f64_3_fast(dst: *mut u8, val: f64) -> Option<usize> {
    if !val.is_finite() || val.abs() > 1e9 {
        return None;
    }
    let abs_scaled = val.abs() * 1000.0;
    if ((abs_scaled - abs_scaled.floor()) - 0.5).abs() < 1e-4 {
        return None;
    }
    let mut p = 0usize;
    if val.is_sign_negative() {
        *dst = b'-';
        p = 1;
    }
    let abs_int = abs_scaled.round_ties_even() as u64;
    let mut whole = abs_int / 1000;
    let frac = (abs_int % 1000) as usize;
    // integer part
    let mut buf = [0u8; 20];
    let mut i = 20usize;
    loop {
        if whole >= 100 {
            let r = ((whole % 100) as usize) * 2;
            whole /= 100;
            i -= 2;
            buf[i] = DIGITS2[r];
            buf[i + 1] = DIGITS2[r + 1];
        } else if whole >= 10 {
            let r = (whole as usize) * 2;
            i -= 2;
            buf[i] = DIGITS2[r];
            buf[i + 1] = DIGITS2[r + 1];
            break;
        } else {
            i -= 1;
            buf[i] = b'0' + whole as u8;
            break;
        }
    }
    let n_int = 20 - i;
    std::ptr::copy_nonoverlapping(buf.as_ptr().add(i), dst.add(p), n_int);
    p += n_int;
    let hi = frac / 100;
    let lo = (frac % 100) * 2;
    *dst.add(p) = b'.';
    *dst.add(p + 1) = b'0' + hi as u8;
    *dst.add(p + 2) = DIGITS2[lo];
    *dst.add(p + 3) = DIGITS2[lo + 1];
    Some(p + 4)
}

#[inline]
fn write_u64(out: &mut Vec<u8>, mut v: u64) {
    if v < 10 {
        out.push(b'0' + v as u8);
        return;
    }
    if v < 100 {
        let idx = (v as usize) * 2;
        out.extend_from_slice(&DIGITS2[idx..idx + 2]);
        return;
    }
    let mut buf = [0u8; 20];
    let mut i = 20usize;
    while v >= 100 {
        let rem = ((v % 100) as usize) * 2;
        v /= 100;
        i -= 2;
        buf[i] = DIGITS2[rem];
        buf[i + 1] = DIGITS2[rem + 1];
    }
    if v < 10 {
        i -= 1;
        buf[i] = b'0' + v as u8;
    } else {
        let rem = (v as usize) * 2;
        i -= 2;
        buf[i] = DIGITS2[rem];
        buf[i + 1] = DIGITS2[rem + 1];
    }
    out.extend_from_slice(&buf[i..]);
}

/// Copy gzip members into a shared writable mapping of the output file in parallel (page-cache
/// pages are populated concurrently instead of serially under the inode lock of write(2)).
fn write_members_mmap(file: &File, total: usize, members: &[Vec<u8>], offsets: &[u64]) -> bool {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        extern "C" {
            fn mmap(addr: *mut std::ffi::c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut std::ffi::c_void;
            fn munmap(addr: *mut std::ffi::c_void, len: usize) -> i32;
        }
        if total == 0 || std::env::var_os("LDSC_NO_MMAP_OUT").is_some() {
            return false;
        }
        const PROT_RW: i32 = 1 | 2;
        const MAP_SHARED: i32 = 1;
        let p = unsafe { mmap(std::ptr::null_mut(), total, PROT_RW, MAP_SHARED, file.as_raw_fd(), 0) };
        if p as isize == -1 || p.is_null() {
            return false;
        }
        struct Ptr(*mut u8);
        unsafe impl Send for Ptr {}
        unsafe impl Sync for Ptr {}
        let base = Ptr(p as *mut u8);
        let base = &base;
        members.par_iter().zip(offsets.par_iter()).for_each(|(m, &off)| unsafe {
            std::ptr::copy_nonoverlapping(m.as_ptr(), base.0.add(off as usize), m.len());
        });
        unsafe {
            munmap(p, total);
        }
        true
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (file, total, members, offsets);
        false
    }
}

pub fn write_outputs(
    out_prefix: &str,
    bim: &BimData,
    geno: &GenotypeMatrix,
    annot: Option<&AnnotData>,
    ld_scores: &[f64],
    compact_scores: bool,
    scale_suffix: &str,
    print_indices: Option<&[usize]>,
) -> Result<usize> {
    let n_annot = annot.map(|a| a.n_annot).unwrap_or(1);
    let ldscore_colnames: Vec<String> = if n_annot == 1 {
        vec![format!("L2{}", scale_suffix)]
    } else {
        annot
            .unwrap()
            .colnames
            .iter()
            .map(|c| format!("{}L2{}", c, scale_suffix))
            .collect()
    };

    // Collect rows to print: (score_row_idx, kept_idx, orig_bim_idx)
    let rows_to_print: Vec<(usize, usize, usize)> = match print_indices {
        Some(pids) => pids
            .iter()
            .enumerate()
            .map(|(p_idx, &j)| {
                let s_row = if compact_scores { p_idx } else { j };
                (s_row, j, geno.kept_snp(j))
            })
            .collect(),
        None => (0..geno.m).map(|j| (j, j, geno.kept_snp(j))).collect(),
    };
    let printed_count = rows_to_print.len();
    if print_indices.is_some() && printed_count == 0 {
        bail!("After merging with --print-snps, no SNPs remain.");
    }

    // Build header bytes once
    let mut header = Vec::with_capacity(256);
    header.extend_from_slice(b"CHR\tSNP\tBP");
    for col in &ldscore_colnames {
        header.push(b'\t');
        header.extend_from_slice(col.as_bytes());
    }
    header.push(b'\n');

    // 1. Write <out>.l2.ldscore.gz using parallel RFC 1952 multi-member gzip blocks
    let ldscore_path = format!("{}.l2.ldscore.gz", out_prefix);
    let num_threads = rayon::current_num_threads().max(1);
    let chunk_rows = if num_threads == 1 {
        printed_count.max(1)
    } else {
        (printed_count / (num_threads * 4)).clamp(128, 4096)
    };

    // Default: fast Huffman-only gzip members (same size as zlib level 1 here); LDSC_GZ_LEVEL=n uses zlib-rs.
    let level: Option<u32> = std::env::var("LDSC_GZ_LEVEL").ok().and_then(|v| v.parse().ok());
    let row_max = 3 * 32 + n_annot * 24 + 8;
    let t_fmt0 = std::time::Instant::now();
    let compressed_chunks: Vec<Vec<u8>> = rows_to_print
        .par_chunks(chunk_rows)
        .enumerate()
        .map_init(Vec::<u8>::new, |raw, (chunk_idx, chunk)| -> Result<Vec<u8>> {
            raw.clear();
            raw.reserve(chunk.len() * (24 + n_annot * 7) + header.len());
            if chunk_idx == 0 {
                raw.extend_from_slice(&header);
            }
            for &(s_row, kept_idx, orig_idx) in chunk {
                if let Some(prefix) = bim.row_prefix_bytes_kept(kept_idx) {
                    raw.reserve(row_max + prefix.len());
                    raw.extend_from_slice(prefix);
                } else {
                    let c = bim.chr_bytes(orig_idx);
                    let sn = bim.snp_bytes(orig_idx);
                    let bpr = bim.bp_raw_bytes(orig_idx);
                    raw.reserve(row_max + c.len() + sn.len() + bpr.len());
                    raw.extend_from_slice(c);
                    raw.push(b'\t');
                    raw.extend_from_slice(sn);
                    raw.push(b'\t');
                    raw.extend_from_slice(bpr);
                }
                let row = &ld_scores[s_row * n_annot..(s_row + 1) * n_annot];
                unsafe {
                    let mut len = raw.len();
                    let mut cap = raw.capacity();
                    let mut base = raw.as_mut_ptr();
                    for (col_idx, &val) in row.iter().enumerate() {
                        if cap - len >= 32 {
                            if let Some(n) = write_f64_3_fast(base.add(len + 1), val) {
                                *base.add(len) = b'\t';
                                len += 1 + n;
                                continue;
                            }
                        }
                        raw.set_len(len);
                        raw.push(b'\t');
                        write_f64_3(raw, val);
                        raw.reserve((row.len() - col_idx) * 24 + 8);
                        len = raw.len();
                        cap = raw.capacity();
                        base = raw.as_mut_ptr();
                    }
                    if len < cap {
                        *base.add(len) = b'\n';
                        raw.set_len(len + 1);
                    } else {
                        raw.set_len(len);
                        raw.push(b'\n');
                    }
                }
            }
            let tf = std::time::Instant::now();
            let r = match level {
                None => crate::l2::fastgz::gzip_member(raw),
                Some(lv) => {
                    let mut enc = GzEncoder::new(Vec::with_capacity(raw.len() / 2 + 64), Compression::new(lv));
                    enc.write_all(raw)?;
                    enc.finish()?
                }
            };
            if chunk_idx == 0 && std::env::var_os("LDSC_TIMING").is_some() {
                eprintln!("  [out] chunk0 rows={} raw={}B compress {:.4}s", chunk.len(), raw.len(), tf.elapsed().as_secs_f64());
            }
            Ok(r)
        })
        .collect::<Result<Vec<_>>>()?;

    let t_comp_done = std::time::Instant::now();
    if std::env::var_os("LDSC_TIMING").is_some() {
        eprintln!("  [out] format+compress {:.4}s", t_fmt0.elapsed().as_secs_f64());
    }
    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(&ldscore_path)
        .with_context(|| format!("Failed to create {}", ldscore_path))?;
    if compressed_chunks.is_empty() {
        let mut enc = GzEncoder::new(Vec::new(), Compression::fast());
        enc.write_all(&header)?;
        let mut writer = BufWriter::new(file);
        writer.write_all(&enc.finish()?)?;
        writer.flush()?;
    } else {
        // Parallel positional writes of the gzip members (page-cache population scales across cores).
        use std::os::unix::fs::FileExt;
        let mut offsets = Vec::with_capacity(compressed_chunks.len());
        let mut total = 0u64;
        for c in &compressed_chunks {
            offsets.push(total);
            total += c.len() as u64;
        }
        file.set_len(total)?;
        if !write_members_mmap(&file, total as usize, &compressed_chunks, &offsets) {
            compressed_chunks
                .par_iter()
                .zip(offsets.par_iter())
                .try_for_each(|(c, &off)| file.write_all_at(c, off))?;
        }
    }
    if std::env::var_os("LDSC_TIMING").is_some() {
        eprintln!("  [out] write {:.4}s ({} members)", t_comp_done.elapsed().as_secs_f64(), compressed_chunks.len());
    }

    // 2. Write <out>.l2.M and <out>.l2.M_5_50
    let (m_vals, m5_vals, is_int) = compute_m_and_m5(geno, annot);

    write_m_file(&format!("{}.l2.M", out_prefix), &m_vals, is_int)?;
    write_m_file(&format!("{}.l2.M_5_50", out_prefix), &m5_vals, is_int)?;

    Ok(printed_count)
}

/// Compute per-annotation `(M, M_5_50, is_all_int)` across all kept SNPs on a chromosome.
pub fn compute_m_and_m5(geno: &GenotypeMatrix, annot: Option<&AnnotData>) -> (Vec<f64>, Vec<f64>, bool) {
    let num_threads = rayon::current_num_threads().max(1);
    match annot {
        Some(a) => {
            if let Some(ref bin) = a.binary {
                let m = geno.m;
                let n_words = bin.n_words;
                let na = a.n_annot;
                let (m_cnt, m5_cnt) = if m >= 65536 && num_threads > 1 {
                    let ch = (m / (num_threads * 2)).max(4096);
                    let n_ch = (m + ch - 1) / ch;
                    (0..n_ch)
                        .into_par_iter()
                        .map(|ci| {
                            let s = ci * ch;
                            let e = (s + ch).min(m);
                            let mut mc = vec![0u64; na];
                            let mut m5c = vec![0u64; na];
                            for j in s..e {
                                let is_common = geno.maf[j] > 0.05;
                                for wd in 0..n_words {
                                    let mut bits = bin.raw_masks[wd * m + j];
                                    let bc = wd * 64;
                                    while bits != 0 {
                                        let c = bc + bits.trailing_zeros() as usize;
                                        mc[c] += 1;
                                        if is_common {
                                            m5c[c] += 1;
                                        }
                                        bits &= bits - 1;
                                    }
                                }
                            }
                            (mc, m5c)
                        })
                        .reduce(
                            || (vec![0u64; na], vec![0u64; na]),
                            |(mut a1, mut b1), (a2, b2)| {
                                for c in 0..na {
                                    a1[c] += a2[c];
                                    b1[c] += b2[c];
                                }
                                (a1, b1)
                            },
                        )
                } else {
                    let mut m_cnt = vec![0u64; na];
                    let mut m5_cnt = vec![0u64; na];
                    for j in 0..m {
                        let is_common = geno.maf[j] > 0.05;
                        for wd in 0..n_words {
                            let mut bits = bin.raw_masks[wd * m + j];
                            let bc = wd * 64;
                            while bits != 0 {
                                let c = bc + bits.trailing_zeros() as usize;
                                m_cnt[c] += 1;
                                if is_common {
                                    m5_cnt[c] += 1;
                                }
                                bits &= bits - 1;
                            }
                        }
                    }
                    (m_cnt, m5_cnt)
                };
                (
                    m_cnt.into_iter().map(|v| v as f64).collect(),
                    m5_cnt.into_iter().map(|v| v as f64).collect(),
                    a.is_all_int,
                )
            } else {
                let mut m_sum = vec![0.0f64; a.n_annot];
                let mut m5_sum = vec![0.0f64; a.n_annot];
                for j in 0..geno.m {
                    let is_common = geno.maf[j] > 0.05;
                    let row = &a.data[j * a.n_annot..(j + 1) * a.n_annot];
                    for c in 0..a.n_annot {
                        m_sum[c] += row[c];
                        if is_common {
                            m5_sum[c] += row[c];
                        }
                    }
                }
                (m_sum, m5_sum, a.is_all_int)
            }
        }
        None => {
            let m_tot = geno.m as f64;
            let m_common = geno.maf.iter().filter(|&&p| p > 0.05).count() as f64;
            (vec![m_tot], vec![m_common], true)
        }
    }
}

pub fn write_m_file(path: &str, vals: &[f64], is_int: bool) -> Result<()> {
    let mut f = BufWriter::new(
        File::create(path).with_context(|| format!("Failed to create {}", path))?,
    );
    for (idx, &v) in vals.iter().enumerate() {
        if idx > 0 {
            f.write_all(b"\t")?;
        }
        if is_int {
            write!(f, "{}", v.round() as i64)?;
        } else if v.fract() == 0.0 && v.abs() < 1e15 {
            write!(f, "{:.1}", v)?;
        } else {
            write!(f, "{}", v)?;
        }
    }
    f.write_all(b"\n")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fmt_row_via_fast_path(vals: &[f64]) -> String {
        let mut raw = Vec::<u8>::with_capacity(vals.len() * 8);
        unsafe {
            let mut len = raw.len();
            let mut cap = raw.capacity();
            let mut base = raw.as_mut_ptr();
            for (col_idx, &val) in vals.iter().enumerate() {
                if cap - len >= 32 {
                    if let Some(n) = write_f64_3_fast(base.add(len + 1), val) {
                        *base.add(len) = b'\t';
                        len += 1 + n;
                        continue;
                    }
                }
                raw.set_len(len);
                raw.push(b'\t');
                write_f64_3(&mut raw, val);
                raw.reserve((vals.len() - col_idx) * 24 + 8);
                len = raw.len();
                cap = raw.capacity();
                base = raw.as_mut_ptr();
            }
            raw.set_len(len);
        }
        String::from_utf8(raw).unwrap()
    }

    #[test]
    fn test_write_f64_3_exact_and_huge_no_overflow() {
        let vals = [
            0.0,
            -0.0,
            -0.0001,
            -0.0005,
            0.0005,
            0.1455,
            1.005,
            2.675,
            123.456,
            -987654.321,
            1e9,
            1e15,
            1e60,
            -1e200,
            1e308,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        for &v in &vals {
            let expected = format!("{:.3}", v);
            let mut buf = Vec::new();
            write_f64_3(&mut buf, v);
            assert_eq!(String::from_utf8(buf).unwrap(), expected, "write_f64_3 mismatch for {:?}", v);
        }
        let fast_row = fmt_row_via_fast_path(&vals);
        let expected_row: String = vals.iter().map(|v| format!("\t{:.3}", v)).collect();
        assert_eq!(fast_row, expected_row);
    }
}
