use crate::l2::plink::{open_maybe_gz, split_ascii_ws, trim_ascii_whitespace, BimData, GenotypeMatrix, RoSlice};
use anyhow::{bail, Context, Result};
use rayon::prelude::*;
use std::cell::UnsafeCell;
use std::io::Read;
use std::path::Path;
use std::sync::Arc;

/// Shared `u64` buffer backed by `Arc<Box<[UnsafeCell<u64>]>>` so a single producer thread
/// (`progannot`) can write indices `[watermark..m)` while readers access `[0..watermark)`
/// behind an Acquire/Release watermark without Rust aliasing UB or UAF on unwind.
#[derive(Clone)]
pub struct SyncU64Buf(Arc<Box<[UnsafeCell<u64>]>>);

unsafe impl Send for SyncU64Buf {}
unsafe impl Sync for SyncU64Buf {}

impl SyncU64Buf {
    pub fn zeroed(len: usize) -> Self {
        Self::from_vec(vec![0u64; len])
    }

    pub fn from_vec(v: Vec<u64>) -> Self {
        let boxed: Box<[u64]> = v.into_boxed_slice();
        let raw = Box::into_raw(boxed) as *mut [UnsafeCell<u64>];
        // SAFETY: UnsafeCell<u64> is #[repr(transparent)] over u64 with identical layout.
        let cell_box: Box<[UnsafeCell<u64>]> = unsafe { Box::from_raw(raw) };
        Self(Arc::new(cell_box))
    }

    #[inline]
    pub fn as_ptr(&self) -> *const u64 {
        self.0.as_ptr() as *const u64
    }

    /// Read element `i` through `UnsafeCell` (caller ensures `i < len` and no concurrent write to `i`).
    #[inline]
    pub unsafe fn read_unchecked(&self, i: usize) -> u64 {
        *self.0.get_unchecked(i).get()
    }

    /// Write element `i` through `UnsafeCell` (caller ensures `i < len` and exclusive write access to `i`).
    #[inline]
    pub unsafe fn write_unchecked(&self, i: usize, val: u64) {
        *self.0.get_unchecked(i).get() = val;
    }

    /// Borrow as an immutable slice (caller ensures no writer is concurrently mutating any element).
    #[allow(dead_code)]
    #[inline]
    pub fn as_slice(&self) -> &[u64] {
        unsafe { std::slice::from_raw_parts(self.as_ptr(), self.0.len()) }
    }

    /// Convert into a `RoSlice<u64>` backed by the same `UnsafeCell` allocation (sound under aliasing).
    pub fn into_ro_slice(self) -> RoSlice<u64> {
        RoSlice::from_sync_cell(self.0)
    }

    /// Length in `u64` elements.
    #[inline]
    pub fn len(&self) -> usize {
        self.0.len()
    }
}

/// Compact binary annotation plan (for binary `{0,1}` annotations with arbitrary `n_annot`,
/// stored word-major in `n_words = ceil(n_annot / 64)` `u64` words per SNP).
/// When `n_words == 1`, also supports automatic single-parent subset reduction for non-flip kernels.
pub struct BinaryAnnotPlan {
    pub n_annot: usize,
    /// Number of 64-bit mask words per SNP: `ceil(n_annot / 64)`.
    pub n_words: usize,
    /// Number of kept SNPs `m`.
    pub m: usize,
    /// Original binary bitmasks, word-major (`raw_masks[w * m + i]`, bit `c` = col `w*64 + c`).
    pub raw_masks: RoSlice<u64>,
    /// Reduced binary bitmask per kept SNP (only populated when `n_words == 1` & reduction built).
    pub reduced_masks: Vec<u64>,
    /// Number of active reduced columns (`<= n_annot <= 64`).
    pub n_red: usize,
    /// Maps reduced column index `r` -> original column index `c`.
    pub red_to_orig: Vec<usize>,
    /// Original columns that are `1` for every kept SNP.
    pub all_ones_cols: Vec<usize>,
    /// Whether there is at least one all-ones column.
    pub has_all_ones: bool,
    /// Subset parent `a` for each original column `b` (where `A[:, a] <= A[:, b]`).
    pub parent_orig: Vec<Option<usize>>,
    /// Topological reconstruction order over original columns (children after parents).
    pub topo_order: Vec<usize>,
    /// Word-major `xor_next[w * m + i] = raw_masks[w * m + i] ^ raw_masks[w * m + i + 1]` (0 for last SNP).
    pub xor_next: RoSlice<u64>,
}

impl BinaryAnnotPlan {
    /// Plan for the bit-flip kernels only (single-word `SyncU64Buf` `raw_masks` + `xor_next`; no subset reduction).
    pub fn flip_only(raw_masks: SyncU64Buf, xor_next: SyncU64Buf, n_annot: usize) -> Self {
        let m = raw_masks.len();
        BinaryAnnotPlan {
            n_annot,
            n_words: 1,
            m,
            raw_masks: raw_masks.into_ro_slice(),
            reduced_masks: Vec::new(),
            n_red: 0,
            red_to_orig: Vec::new(),
            all_ones_cols: Vec::new(),
            has_all_ones: false,
            parent_orig: vec![None; n_annot],
            topo_order: Vec::new(),
            xor_next: xor_next.into_ro_slice(),
        }
    }

    /// Zero-copy plan backed by `mmap`'d word-major `raw_masks` and `xor_next`.
    pub fn from_mapped_words(
        raw_masks: RoSlice<u64>,
        xor_next: RoSlice<u64>,
        n_annot: usize,
        n_words: usize,
        m: usize,
    ) -> Self {
        debug_assert_eq!(raw_masks.len(), n_words * m);
        debug_assert_eq!(xor_next.len(), n_words * m);
        BinaryAnnotPlan {
            n_annot,
            n_words,
            m,
            raw_masks,
            reduced_masks: Vec::new(),
            n_red: 0,
            red_to_orig: Vec::new(),
            all_ones_cols: Vec::new(),
            has_all_ones: false,
            parent_orig: Vec::new(),
            topo_order: Vec::new(),
            xor_next,
        }
    }

    /// Build a multi-word flip-only plan from word-major `raw_masks` (length `n_words * m`).
    pub fn from_words(raw_masks: Vec<u64>, n_annot: usize, m: usize) -> Self {
        let n_words = (n_annot + 63) / 64;
        debug_assert_eq!(raw_masks.len(), n_words * m);
        let mut xor_next = vec![0u64; n_words * m];
        if m > 1 {
            for w in 0..n_words {
                let src = &raw_masks[w * m..(w + 1) * m];
                let dst = &mut xor_next[w * m..w * m + m - 1];
                dst.par_iter_mut()
                    .enumerate()
                    .for_each(|(i, x)| *x = src[i] ^ src[i + 1]);
            }
        }
        Self::from_mapped_words(
            RoSlice::from_vec(raw_masks),
            RoSlice::from_vec(xor_next),
            n_annot,
            n_words,
            m,
        )
    }

    pub fn build(raw_masks: Vec<u64>, n_annot: usize) -> Self {
        let m = raw_masks.len();
        debug_assert!(n_annot <= 64);

        let full_mask = if n_annot == 64 {
            u64::MAX
        } else {
            (1u64 << n_annot) - 1
        };

        // Parallel reduction for counts + exact superset bitmask!
        let (counts, superset_mask) = raw_masks
            .par_chunks(4096)
            .map(|chunk| {
                let mut cnt = [0usize; 64];
                let mut sup = [full_mask; 64];
                for &mask in chunk {
                    let mut bits = mask;
                    while bits != 0 {
                        let a = bits.trailing_zeros() as usize;
                        cnt[a] += 1;
                        sup[a] &= mask;
                        bits &= bits - 1;
                    }
                }
                (cnt, sup)
            })
            .reduce(
                || ([0usize; 64], [full_mask; 64]),
                |(mut c1, mut s1), (c2, s2)| {
                    for i in 0..n_annot {
                        c1[i] += c2[i];
                        s1[i] &= s2[i];
                    }
                    (c1, s1)
                },
            );

        let mut all_ones_cols = Vec::new();
        let mut active_cols = Vec::new();
        for c in 0..n_annot {
            if counts[c] == m && m > 0 {
                all_ones_cols.push(c);
            } else if counts[c] > 0 {
                active_cols.push(c);
            }
        }

        active_cols.sort_by_key(|&c| (counts[c], c));

        let mut parent_orig = vec![None; n_annot];
        let mut red_to_orig = Vec::with_capacity(active_cols.len());
        let mut red_parent_orig = Vec::with_capacity(active_cols.len());

        for (pos_b, &b) in active_cols.iter().enumerate() {
            let mut best_a: Option<usize> = None;
            let mut best_cnt = 0usize;
            for &a in &active_cols[..pos_b] {
                if ((superset_mask[a] >> b) & 1) != 0 && counts[a] >= best_cnt {
                    best_cnt = counts[a];
                    best_a = Some(a);
                }
            }
            parent_orig[b] = best_a;
            if best_a.map_or(true, |a| counts[a] < counts[b]) {
                red_to_orig.push(b);
                red_parent_orig.push(best_a);
            }
        }

        let n_red = red_to_orig.len();
        let mut reduced_masks = vec![0u64; m];
        if n_red > 0 {
            reduced_masks
                .par_iter_mut()
                .zip(raw_masks.par_iter())
                .for_each(|(dst, &raw_m)| {
                    let mut out = 0u64;
                    for r in 0..n_red {
                        let b = red_to_orig[r];
                        if ((raw_m >> b) & 1) != 0 {
                            let in_parent = match red_parent_orig[r] {
                                Some(a) => ((raw_m >> a) & 1) != 0,
                                None => false,
                            };
                            if !in_parent {
                                out |= 1u64 << r;
                            }
                        }
                    }
                    *dst = out;
                });
        }

        let has_all_ones = !all_ones_cols.is_empty();
        let mut xor_next = vec![0u64; m];
        if m > 1 {
            xor_next[..m - 1]
                .par_iter_mut()
                .enumerate()
                .for_each(|(i, x)| *x = raw_masks[i] ^ raw_masks[i + 1]);
        }
        BinaryAnnotPlan {
            xor_next: RoSlice::from_vec(xor_next),
            n_annot,
            n_words: 1,
            m,
            raw_masks: RoSlice::from_vec(raw_masks),
            reduced_masks,
            n_red,
            red_to_orig,
            all_ones_cols,
            has_all_ones,
            parent_orig,
            topo_order: active_cols,
        }
    }
}

pub struct AnnotData {
    pub colnames: Vec<String>,
    pub n_annot: usize,
    pub data: RoSlice<f64>,
    pub binary: Option<BinaryAnnotPlan>,
    pub is_all_int: bool,
}

impl AnnotData {
    pub fn ensure_dense(&mut self) {
        if !self.data.is_empty() {
            return;
        }
        if let Some(ref bin) = self.binary {
            let m = bin.m;
            let n_annot = self.n_annot;
            let n_words = bin.n_words;
            let mut data = vec![0.0f64; m * n_annot];
            data.par_chunks_mut(n_annot)
                .enumerate()
                .for_each(|(i, row)| {
                    for w in 0..n_words {
                        let mut bits = bin.raw_masks[w * m + i];
                        let base_c = w * 64;
                        while bits != 0 {
                            let c = base_c + bits.trailing_zeros() as usize;
                            row[c] = 1.0;
                            bits &= bits - 1;
                        }
                    }
                });
            self.data = RoSlice::from_vec(data);
        }
    }
}

pub fn read_annot_raw(path: &Path) -> Result<Vec<u8>> {
    let is_gz = path.to_str().map(|s| s.ends_with(".gz")).unwrap_or(false);
    if !is_gz {
        return std::fs::read(path).with_context(|| format!("Failed to read {}", path.display()));
    }
    let mut reader = open_maybe_gz(path)?;
    let mut buf = Vec::with_capacity(16 * 1024 * 1024);
    reader
        .read_to_end(&mut buf)
        .with_context(|| format!("Failed to decompress {}", path.display()))?;
    Ok(buf)
}

#[inline]
fn parse_annot_token(tok: &[u8], is_all_int: &mut bool) -> Result<f64> {
    if tok == b"0" {
        return Ok(0.0);
    }
    if tok == b"1" {
        return Ok(1.0);
    }
    let s = std::str::from_utf8(tok)?;
    if *is_all_int && s.parse::<i64>().is_err() {
        *is_all_int = false;
    }
    let v: f64 = s
        .parse()
        .with_context(|| format!("Failed to parse annotation value '{}'", s))?;
    Ok(v)
}

enum ChunkParsed {
    Binary {
        dst_indices: Vec<usize>,
        /// Row-major `n_words` per kept row in this chunk.
        masks: Vec<u64>,
    },
    Dense {
        dst_indices: Vec<usize>,
        vals: Vec<f64>,
        is_all_int: bool,
    },
}

pub fn parse_annot_raw(
    raw: &[u8],
    path: &Path,
    thin_annot: bool,
    bim: &BimData,
    geno: &GenotypeMatrix,
    force_dense: bool,
) -> Result<AnnotData> {
    if raw.is_empty() {
        bail!("Empty annotation file {}", path.display());
    }
    let hdr_end = raw.iter().position(|&b| b == b'\n').unwrap_or(raw.len());
    let header_line = trim_ascii_whitespace(&raw[..hdr_end]);
    let header_tokens: Vec<String> = split_ascii_ws(header_line)
        .map(|b| Ok(std::str::from_utf8(b)?.to_owned()))
        .collect::<Result<Vec<_>>>()?;

    let (skip_cols, snp_col_idx) = if thin_annot {
        (0usize, None)
    } else {
        if header_tokens.len() < 5 {
            bail!(
                "Annotation file {} has fewer than 5 columns (use --thin-annot if no CHR/BP/SNP/CM)",
                path.display()
            );
        }
        let snp_idx = header_tokens[..4]
            .iter()
            .position(|c| c == "SNP")
            .unwrap_or(2);
        (4usize, Some(snp_idx))
    };

    let colnames: Vec<String> = header_tokens[skip_cols..].to_vec();
    let n_annot = colnames.len();
    if n_annot == 0 {
        bail!("No annotation columns found in {}", path.display());
    }

    let m_raw = bim.len();
    let m_kept = geno.m;
    let keep_map = geno.build_keep_map(m_raw);

    let body = if hdr_end < raw.len() {
        &raw[hdr_end + 1..]
    } else {
        &[]
    };

    // Split `body` into byte chunks along '\n' boundaries (O(num_threads), ~0.01ms!)
    let num_threads = rayon::current_num_threads().max(1);
    let byte_ranges: Vec<(usize, usize)> = if body.len() < 128 * 1024 || num_threads == 1 {
        vec![(0, body.len())]
    } else {
        let target_chunks = (num_threads * 2).min(64);
        let step = (body.len() + target_chunks - 1) / target_chunks;
        let mut ranges = Vec::with_capacity(target_chunks);
        let mut pos = 0usize;
        while pos < body.len() {
            let mut end = (pos + step).min(body.len());
            while end < body.len() && body[end - 1] != b'\n' {
                end += 1;
            }
            ranges.push((pos, end));
            pos = end;
        }
        ranges
    };

    // Count non-empty lines per byte chunk in parallel (~0.3ms!)
    let chunk_line_counts: Vec<usize> = byte_ranges
        .par_iter()
        .map(|&(s, e)| {
            body[s..e]
                .split(|&b| b == b'\n')
                .filter(|line| !trim_ascii_whitespace(line).is_empty())
                .count()
        })
        .collect();

    let mut chunk_row_offsets = Vec::with_capacity(byte_ranges.len());
    let mut total_rows = 0usize;
    for &cnt in &chunk_line_counts {
        chunk_row_offsets.push(total_rows);
        total_rows += cnt;
    }
    if total_rows != m_raw {
        bail!(
            "Annotation file {} has {} rows, expected {} (matching .bim)",
            path.display(),
            total_rows,
            m_raw
        );
    }

    let can_binary = !force_dense && n_annot <= 4096;
    let n_words = (n_annot + 63) / 64;

    let chunk_results: Vec<ChunkParsed> = byte_ranges
        .into_par_iter()
        .zip(chunk_row_offsets.into_par_iter())
        .zip(chunk_line_counts.into_par_iter())
        .map(|(((bs, be), base_row), est_rows)| -> Result<ChunkParsed> {
            let mut is_binary_chunk = can_binary;
            let mut is_all_int = true;
            let mut bin_dst: Vec<usize> = if can_binary {
                Vec::with_capacity(est_rows)
            } else {
                Vec::new()
            };
            let mut bin_masks: Vec<u64> = if can_binary {
                Vec::with_capacity(est_rows * n_words)
            } else {
                Vec::new()
            };
            let mut dense_dst: Vec<usize> = Vec::new();
            let mut dense_vals: Vec<f64> = Vec::new();
            let mut cur_words = vec![0u64; n_words];

            let mut row_idx = base_row;
            for raw_line in body[bs..be].split(|&b| b == b'\n') {
                let line = trim_ascii_whitespace(raw_line);
                if line.is_empty() {
                    continue;
                }
                let mut fields = split_ascii_ws(line);

                if let Some(s_idx) = snp_col_idx {
                    for col in 0..4 {
                        let tok = fields.next().with_context(|| {
                            format!(
                                "Missing metadata column {} on annot line {}",
                                col,
                                row_idx + 2
                            )
                        })?;
                        if col == s_idx && tok != bim.snp_bytes(row_idx) {
                            bail!(
                                "The .annot file must contain the same SNPs in the same order as the .bim file (mismatch at row {}: '{}' vs '{}')",
                                row_idx + 1,
                                String::from_utf8_lossy(tok),
                                String::from_utf8_lossy(bim.snp_bytes(row_idx))
                            );
                        }
                    }
                }

                let dst_u32 = keep_map[row_idx];
                row_idx += 1;
                if dst_u32 == u32::MAX {
                    continue;
                }
                let dst_idx = dst_u32 as usize;

                if is_binary_chunk {
                    cur_words.fill(0);
                    let mut col = 0usize;
                    let mut switched_to_dense = false;
                    let mut cur_row: Vec<f64> = Vec::new();

                    while col < n_annot {
                        let tok = fields.next().with_context(|| {
                            format!(
                                "Missing annotation column {} on annot line {}",
                                col,
                                row_idx + 1
                            )
                        })?;
                        if tok.len() == 1 && tok[0] == b'0' {
                            // 0 bit
                        } else if tok.len() == 1 && tok[0] == b'1' {
                            cur_words[col >> 6] |= 1u64 << (col & 63);
                        } else {
                            switched_to_dense = true;
                            is_binary_chunk = false;
                            dense_dst.reserve(est_rows);
                            dense_vals.reserve(est_rows * n_annot);
                            for (ri, &prev_dst) in bin_dst.iter().enumerate() {
                                dense_dst.push(prev_dst);
                                let base = dense_vals.len();
                                dense_vals.resize(base + n_annot, 0.0);
                                for w in 0..n_words {
                                    let mut bits = bin_masks[ri * n_words + w];
                                    let bc = w * 64;
                                    while bits != 0 {
                                        let c = bc + bits.trailing_zeros() as usize;
                                        dense_vals[base + c] = 1.0;
                                        bits &= bits - 1;
                                    }
                                }
                            }
                            bin_dst.clear();
                            bin_masks.clear();

                            cur_row = vec![0.0f64; n_annot];
                            for w in 0..n_words {
                                let mut bits = cur_words[w];
                                let bc = w * 64;
                                while bits != 0 {
                                    let c = bc + bits.trailing_zeros() as usize;
                                    cur_row[c] = 1.0;
                                    bits &= bits - 1;
                                }
                            }
                            cur_row[col] = parse_annot_token(tok, &mut is_all_int)?;
                            col += 1;
                            while col < n_annot {
                                let tok2 = fields.next().with_context(|| {
                                    format!(
                                        "Missing annotation column {} on annot line {}",
                                        col,
                                        row_idx + 1
                                    )
                                })?;
                                cur_row[col] = parse_annot_token(tok2, &mut is_all_int)?;
                                col += 1;
                            }
                            break;
                        }
                        col += 1;
                    }

                    if switched_to_dense {
                        dense_dst.push(dst_idx);
                        dense_vals.extend_from_slice(&cur_row);
                    } else {
                        bin_dst.push(dst_idx);
                        bin_masks.extend_from_slice(&cur_words);
                    }
                } else {
                    dense_dst.push(dst_idx);
                    let base = dense_vals.len();
                    dense_vals.resize(base + n_annot, 0.0);
                    for col in 0..n_annot {
                        let tok = fields.next().with_context(|| {
                            format!(
                                "Missing annotation column {} on annot line {}",
                                col,
                                row_idx + 1
                            )
                        })?;
                        dense_vals[base + col] = parse_annot_token(tok, &mut is_all_int)?;
                    }
                }
            }

            if is_binary_chunk {
                Ok(ChunkParsed::Binary {
                    dst_indices: bin_dst,
                    masks: bin_masks,
                })
            } else {
                Ok(ChunkParsed::Dense {
                    dst_indices: dense_dst,
                    vals: dense_vals,
                    is_all_int,
                })
            }
        })
        .collect::<Result<Vec<_>>>()?;

    let all_binary = can_binary
        && chunk_results
            .iter()
            .all(|c| matches!(c, ChunkParsed::Binary { .. }));

    if all_binary {
        let mut raw_masks = vec![0u64; n_words * m_kept];
        for chunk in chunk_results {
            if let ChunkParsed::Binary { dst_indices, masks } = chunk {
                for (ri, dst_idx) in dst_indices.into_iter().enumerate() {
                    for w in 0..n_words {
                        raw_masks[w * m_kept + dst_idx] = masks[ri * n_words + w];
                    }
                }
            }
        }
        let plan = if n_words == 1 {
            BinaryAnnotPlan::build(raw_masks, n_annot)
        } else {
            BinaryAnnotPlan::from_words(raw_masks, n_annot, m_kept)
        };
        return Ok(AnnotData {
            colnames,
            n_annot,
            data: RoSlice::empty(),
            binary: Some(plan),
            is_all_int: true,
        });
    }

    let mut data = vec![0.0f64; m_kept * n_annot];
    let mut is_all_int = true;
    for chunk in chunk_results {
        match chunk {
            ChunkParsed::Binary { dst_indices, masks } => {
                for (ri, dst_idx) in dst_indices.into_iter().enumerate() {
                    let row = &mut data[dst_idx * n_annot..(dst_idx + 1) * n_annot];
                    for w in 0..n_words {
                        let mut bits = masks[ri * n_words + w];
                        let bc = w * 64;
                        while bits != 0 {
                            let c = bc + bits.trailing_zeros() as usize;
                            row[c] = 1.0;
                            bits &= bits - 1;
                        }
                    }
                }
            }
            ChunkParsed::Dense {
                dst_indices,
                vals,
                is_all_int: chunk_int,
            } => {
                if !chunk_int {
                    is_all_int = false;
                }
                for (k, &dst_idx) in dst_indices.iter().enumerate() {
                    let src = &vals[k * n_annot..(k + 1) * n_annot];
                    data[dst_idx * n_annot..(dst_idx + 1) * n_annot].copy_from_slice(src);
                }
            }
        }
    }

    Ok(AnnotData {
        colnames,
        n_annot,
        data: RoSlice::from_vec(data),
        binary: None,
        is_all_int,
    })
}

pub fn apply_pq_exp(annot: &mut Option<AnnotData>, maf: &[f64], pq_exp: f64) {
    match annot {
        Some(a) => {
            a.ensure_dense();
            a.binary = None;
            a.is_all_int = false;
            let mut dense = std::mem::replace(&mut a.data, RoSlice::empty()).into_vec();
            dense
                .par_chunks_mut(a.n_annot)
                .enumerate()
                .for_each(|(i, row)| {
                    let scale = (maf[i] * (1.0 - maf[i])).powf(pq_exp);
                    for v in row.iter_mut() {
                        *v *= scale;
                    }
                });
            a.data = RoSlice::from_vec(dense);
        }
        None => {
            let data: Vec<f64> = maf
                .iter()
                .map(|&p| (p * (1.0 - p)).powf(pq_exp))
                .collect();
            *annot = Some(AnnotData {
                colnames: vec!["L2".to_owned()],
                n_annot: 1,
                data: RoSlice::from_vec(data),
                binary: None,
                is_all_int: false,
            });
        }
    }
}
