//! Native BED / multi-BED / manifest / label-column / gene-set parser and fast SNP interval overlap.
//!
//! Coordinate conventions (matching UCSC BED and `bulik/ldsc/make_annot.py`):
//! - BED intervals are 0-based half-open `[start, end)`.
//! - PLINK `.bim` / `.ldscref` SNP positions `BP` are 1-based coordinates representing `[BP - 1, BP)`.
//! - A SNP at `BP` overlaps `[start, end)` iff `start < BP && BP <= end`.
//! - By default overlapping/adjacent BED intervals are sorted and merged to produce binary `{0, 1}`
//!   annotations directly in `ldsc-rs`'s word-major bitmask layout (`BinaryAnnotPlan`).
//! - With `--nomerge`, overlapping intervals are NOT merged and each SNP receives the integer count
//!   of overlapping intervals (matching `make_annot.py --nomerge`).

use crate::l2::annot::{AnnotData, BinaryAnnotPlan};
use crate::l2::liftover::{normalize_ucsc_chr, ChainMap, LiftStats};
use crate::l2::plink::{open_maybe_gz, split_ascii_ws, BimData, GenotypeMatrix, RoSlice};
use anyhow::{bail, Context, Result};
use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::Read;
use std::path::{Path, PathBuf};

/// Normalize a chromosome name to canonical PLINK/1000G style (`"1"`..`"22"`, `"X"`, `"Y"`, `"MT"`).
pub fn normalize_canon_chr(raw: &str) -> String {
    let s = raw.trim();
    let rest = if s.len() >= 3 && s[..3].eq_ignore_ascii_case("chr") {
        &s[3..]
    } else {
        s
    };
    if rest.eq_ignore_ascii_case("m") || rest.eq_ignore_ascii_case("mt") {
        "MT".to_string()
    } else if rest.eq_ignore_ascii_case("x") {
        "X".to_string()
    } else if rest.eq_ignore_ascii_case("y") {
        "Y".to_string()
    } else {
        rest.to_string()
    }
}

/// Derive a clean annotation name from a BED file path (stripping `.gz` and `.bed`).
pub fn annot_name_from_path(path: &Path) -> String {
    let mut name = path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "ANNOT".to_string());
    if let Some(stripped) = name.strip_suffix(".gz") {
        name = stripped.to_string();
    }
    if let Some(stripped) = name.strip_suffix(".bed") {
        name = stripped.to_string();
    } else if let Some(stripped) = name.strip_suffix(".BED") {
        name = stripped.to_string();
    }
    if name.is_empty() {
        "ANNOT".to_string()
    } else {
        name
    }
}

/// A parsed, optionally lifted, padded, and sorted/merged set of genomic intervals for one annotation.
#[derive(Debug, Clone)]
pub struct BedTrack {
    pub name: String,
    /// Per canonical chromosome (`"1"`..`"22"`, etc.): sorted `(start, end)` 0-based half-open intervals.
    pub by_chr: HashMap<String, Vec<(u64, u64)>>,
    /// Only populated when `nomerge == true`: prefix max `end` per chromosome for O(log K + hits) count queries.
    pub max_end_by_chr: HashMap<String, Vec<u64>>,
    pub n_raw_intervals: usize,
    pub n_final_intervals: usize,
    pub lift_stats: Option<LiftStats>,
}

/// Collection of 1 or more BED-derived annotations ready to overlap with any chromosome's SNPs.
#[derive(Debug, Clone)]
pub struct BedCollection {
    pub tracks: Vec<BedTrack>,
    pub nomerge: bool,
}

impl BedCollection {
    pub fn n_annot(&self) -> usize {
        self.tracks.len()
    }

    pub fn colnames(&self) -> Vec<String> {
        self.tracks.iter().map(|t| t.name.clone()).collect()
    }

    /// Summarize liftover statistics across all tracks (if liftover was performed).
    pub fn aggregate_lift_stats(&self) -> Option<LiftStats> {
        let mut any = false;
        let mut tot = LiftStats::default();
        for t in &self.tracks {
            if let Some(st) = t.lift_stats {
                any = true;
                tot.input += st.input;
                tot.lifted += st.lifted;
                tot.unmapped_chr += st.unmapped_chr;
                tot.unmapped_deleted += st.unmapped_deleted;
                tot.unmapped_partial += st.unmapped_partial;
                tot.unmapped_split += st.unmapped_split;
            }
        }
        if any {
            Some(tot)
        } else {
            None
        }
    }

    /// Overlap all tracks against a single chromosome's kept SNPs, returning an in-memory `AnnotData`
    /// (`BinaryAnnotPlan` bitmasks when binary, or dense integer `f64` counts when `--nomerge` has overlaps > 1).
    pub fn build_chr_annot(&self, bim: &BimData, geno: &GenotypeMatrix) -> Result<AnnotData> {
        let m = geno.m;
        let n_annot = self.tracks.len();
        let colnames = self.colnames();
        if m == 0 {
            return Ok(AnnotData {
                colnames,
                n_annot,
                data: RoSlice::empty(),
                is_all_int: true,
                binary: Some(BinaryAnnotPlan::from_words(
                    Vec::new(),
                    n_annot,
                    0,
                )),
            });
        }

        // Extract kept SNP (chr, bp) once for this chromosome
        let mut bp_u64 = Vec::with_capacity(m);
        let first_chr = normalize_canon_chr(
            std::str::from_utf8(bim.chr_bytes_kept_or_orig(0, geno.kept_snp(0)))
                .context("Non-UTF8 chromosome in BIM/ref")?,
        );
        let mut single_chr = true;
        let mut sorted_bp = true;
        let mut prev_bp = 0u64;
        let first_chr_raw = bim.chr_bytes_kept_or_orig(0, geno.kept_snp(0));

        for j in 0..m {
            let orig = geno.kept_snp(j);
            let bp = bim.bp_kept_or_orig(j, orig).round() as u64;
            if j > 0 && bp < prev_bp {
                sorted_bp = false;
            }
            prev_bp = bp;
            bp_u64.push(bp);
            if single_chr && bim.chr_bytes_kept_or_orig(j, orig) != first_chr_raw {
                single_chr = false;
            }
        }

        let per_snp_chr: Option<Vec<String>> = if single_chr {
            None
        } else {
            let mut v = Vec::with_capacity(m);
            for j in 0..m {
                let orig = geno.kept_snp(j);
                let c = normalize_canon_chr(
                    std::str::from_utf8(bim.chr_bytes_kept_or_orig(j, orig))
                        .context("Non-UTF8 chromosome in BIM/ref")?,
                );
                v.push(c);
            }
            Some(v)
        };

        if !self.nomerge {
            // Fast binary word-major bitmask path!
            let n_words = (n_annot + 63) / 64;
            let mut raw_masks = vec![0u64; n_words * m];

            raw_masks
                .par_chunks_mut(m)
                .enumerate()
                .for_each(|(w, word_slice)| {
                    let c_start = w * 64;
                    let c_end = (c_start + 64).min(n_annot);
                    for c in c_start..c_end {
                        let bit = 1u64 << (c - c_start);
                        let track = &self.tracks[c];
                        if single_chr {
                            if let Some(ivs) = track.by_chr.get(&first_chr) {
                                mark_binary_slice(word_slice, &bp_u64, ivs, sorted_bp, bit);
                            }
                        } else if let Some(ref chrs) = per_snp_chr {
                            for j in 0..m {
                                if let Some(ivs) = track.by_chr.get(&chrs[j]) {
                                    if contains_bp(ivs, bp_u64[j]) {
                                        word_slice[j] |= bit;
                                    }
                                }
                            }
                        }
                    }
                });

            let plan = if n_annot <= 64 {
                BinaryAnnotPlan::build(raw_masks, n_annot)
            } else {
                BinaryAnnotPlan::from_words(raw_masks, n_annot, m)
            };

            Ok(AnnotData {
                colnames,
                n_annot,
                data: RoSlice::empty(),
                is_all_int: true,
                binary: Some(plan),
            })
        } else {
            // --nomerge: compute exact overlap counts per SNP & track; promote to binary if max <= 1
            let col_counts: Vec<(Vec<u32>, u32)> = self
                .tracks
                .par_iter()
                .map(|track| {
                    let mut counts = vec![0u32; m];
                    let mut max_c = 0u32;
                    if single_chr {
                        if let (Some(ivs), Some(max_e)) = (
                            track.by_chr.get(&first_chr),
                            track.max_end_by_chr.get(&first_chr),
                        ) {
                            for j in 0..m {
                                let cnt = count_overlaps(ivs, max_e, bp_u64[j]);
                                counts[j] = cnt;
                                if cnt > max_c {
                                    max_c = cnt;
                                }
                            }
                        }
                    } else if let Some(ref chrs) = per_snp_chr {
                        for j in 0..m {
                            if let (Some(ivs), Some(max_e)) = (
                                track.by_chr.get(&chrs[j]),
                                track.max_end_by_chr.get(&chrs[j]),
                            ) {
                                let cnt = count_overlaps(ivs, max_e, bp_u64[j]);
                                counts[j] = cnt;
                                if cnt > max_c {
                                    max_c = cnt;
                                }
                            }
                        }
                    }
                    (counts, max_c)
                })
                .collect();

            let all_binary = col_counts.iter().all(|(_, mc)| *mc <= 1);
            if all_binary {
                let n_words = (n_annot + 63) / 64;
                let mut raw_masks = vec![0u64; n_words * m];
                for (c, (counts, _)) in col_counts.iter().enumerate() {
                    let w = c / 64;
                    let bit = 1u64 << (c % 64);
                    let ws = &mut raw_masks[w * m..(w + 1) * m];
                    for j in 0..m {
                        if counts[j] != 0 {
                            ws[j] |= bit;
                        }
                    }
                }
                let plan = if n_annot <= 64 {
                    BinaryAnnotPlan::build(raw_masks, n_annot)
                } else {
                    BinaryAnnotPlan::from_words(raw_masks, n_annot, m)
                };
                Ok(AnnotData {
                    colnames,
                    n_annot,
                    data: RoSlice::empty(),
                    is_all_int: true,
                    binary: Some(plan),
                })
            } else {
                let mut data = vec![0.0f64; m * n_annot];
                for (c, (counts, _)) in col_counts.iter().enumerate() {
                    for j in 0..m {
                        data[j * n_annot + c] = counts[j] as f64;
                    }
                }
                Ok(AnnotData {
                    colnames,
                    n_annot,
                    data: RoSlice::from_vec(data),
                    is_all_int: true,
                    binary: None,
                })
            }
        }
    }
}

#[inline]
fn contains_bp(sorted_disjoint: &[(u64, u64)], bp: u64) -> bool {
    let idx = sorted_disjoint.partition_point(|&(_, e)| e < bp);
    idx < sorted_disjoint.len() && sorted_disjoint[idx].0 < bp && bp <= sorted_disjoint[idx].1
}

#[inline]
fn mark_binary_slice(
    word_slice: &mut [u64],
    bp_u64: &[u64],
    sorted_disjoint: &[(u64, u64)],
    sorted_bp: bool,
    bit: u64,
) {
    if sorted_disjoint.is_empty() {
        return;
    }
    if sorted_bp {
        // O(m + K) two-pointer sweep
        let mut idx = 0usize;
        let k = sorted_disjoint.len();
        for (j, &bp) in bp_u64.iter().enumerate() {
            while idx < k && sorted_disjoint[idx].1 < bp {
                idx += 1;
            }
            if idx == k {
                break;
            }
            if sorted_disjoint[idx].0 < bp {
                word_slice[j] |= bit;
            }
        }
    } else {
        for (j, &bp) in bp_u64.iter().enumerate() {
            if contains_bp(sorted_disjoint, bp) {
                word_slice[j] |= bit;
            }
        }
    }
}

#[inline]
fn count_overlaps(sorted_ivs: &[(u64, u64)], max_end: &[u64], bp: u64) -> u32 {
    let upper = sorted_ivs.partition_point(|&(s, _)| s < bp);
    let mut cnt = 0u32;
    let mut i = upper;
    while i > 0 {
        i -= 1;
        if max_end[i] < bp {
            break;
        }
        if sorted_ivs[i].1 >= bp {
            cnt += 1;
        }
    }
    cnt
}

fn finalize_track(
    name: String,
    raw_intervals: Vec<(String, u64, u64)>,
    chain: Option<&ChainMap>,
    min_match: f64,
    windowsize: u64,
    nomerge: bool,
) -> BedTrack {
    let n_raw_intervals = raw_intervals.len();
    let (intervals_ucsc, lift_stats) = if let Some(cm) = chain {
        let (lifted, st) = cm.lift_intervals_par(&raw_intervals, min_match);
        (lifted, Some(st))
    } else {
        (raw_intervals, None)
    };

    let mut by_chr: HashMap<String, Vec<(u64, u64)>> = HashMap::new();
    for (chr_raw, s, e) in intervals_ucsc {
        let s_pad = s.saturating_sub(windowsize);
        let e_pad = e.saturating_add(windowsize);
        if e_pad <= s_pad {
            continue;
        }
        let canon = normalize_canon_chr(&chr_raw);
        by_chr.entry(canon).or_default().push((s_pad, e_pad));
    }

    let mut max_end_by_chr: HashMap<String, Vec<u64>> = HashMap::new();
    let mut n_final_intervals = 0usize;

    for (chr, ivs) in by_chr.iter_mut() {
        ivs.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
        if !nomerge {
            let mut merged: Vec<(u64, u64)> = Vec::with_capacity(ivs.len());
            for &(s, e) in ivs.iter() {
                if let Some(last) = merged.last_mut() {
                    if s <= last.1 {
                        if e > last.1 {
                            last.1 = e;
                        }
                        continue;
                    }
                }
                merged.push((s, e));
            }
            *ivs = merged;
        } else {
            let mut me = Vec::with_capacity(ivs.len());
            let mut cur = 0u64;
            for &(_, e) in ivs.iter() {
                if e > cur {
                    cur = e;
                }
                me.push(cur);
            }
            max_end_by_chr.insert(chr.clone(), me);
        }
        n_final_intervals += ivs.len();
    }

    BedTrack {
        name,
        by_chr,
        max_end_by_chr,
        n_raw_intervals,
        n_final_intervals,
        lift_stats,
    }
}

fn is_header_or_meta(tok0: &[u8]) -> bool {
    tok0.starts_with(b"#")
        || tok0.eq_ignore_ascii_case(b"track")
        || tok0.eq_ignore_ascii_case(b"browser")
}

/// Parse a single `.bed` or `.bed.gz` file into raw `(ucsc_chr, start, end)` intervals.
fn parse_bed_file_raw(path: &Path) -> Result<Vec<(String, u64, u64)>> {
    let mut reader = open_maybe_gz(path)?;
    let mut raw = Vec::new();
    reader
        .read_to_end(&mut raw)
        .with_context(|| format!("Failed to read BED file {}", path.display()))?;

    let mut out = Vec::new();
    let mut toks: Vec<&[u8]> = Vec::with_capacity(12);
    let mut first_data_line = true;

    for (line_no, line) in raw.split(|&b| b == b'\n').enumerate() {
        let line = if line.ends_with(b"\r") {
            &line[..line.len() - 1]
        } else {
            line
        };
        toks.clear();
        toks.extend(split_ascii_ws(line));
        if toks.is_empty() || is_header_or_meta(toks[0]) {
            continue;
        }
        if toks.len() < 3 {
            bail!(
                "BED file {} line {}: expected at least 3 columns (chr start end), got {}",
                path.display(),
                line_no + 1,
                toks.len()
            );
        }
        let s_str = std::str::from_utf8(toks[1]).context("Non-UTF8 start in BED")?;
        let e_str = std::str::from_utf8(toks[2]).context("Non-UTF8 end in BED")?;
        let start: u64 = match s_str.parse() {
            Ok(v) => v,
            Err(_) if first_data_line => {
                // Skip optional header row like `chr\tstart\tend`
                first_data_line = false;
                continue;
            }
            Err(err) => bail!(
                "BED file {} line {}: invalid start '{}': {}",
                path.display(),
                line_no + 1,
                s_str,
                err
            ),
        };
        let end: u64 = e_str.parse().with_context(|| {
            format!(
                "BED file {} line {}: invalid end '{}'",
                path.display(),
                line_no + 1,
                e_str
            )
        })?;
        first_data_line = false;
        if end < start {
            bail!(
                "BED file {} line {}: end ({}) < start ({})",
                path.display(),
                line_no + 1,
                end,
                start
            );
        }
        if end == start {
            continue;
        }
        let chr = normalize_ucsc_chr(
            std::str::from_utf8(toks[0]).context("Non-UTF8 chromosome in BED")?,
        );
        out.push((chr, start, end));
    }

    Ok(out)
}

/// Parse a single multi-category BED file grouping intervals by a 1-based label column (e.g. col 4).
fn parse_labeled_bed_raw(
    path: &Path,
    label_col_1based: usize,
) -> Result<BTreeMap<String, Vec<(String, u64, u64)>>> {
    if label_col_1based < 4 {
        bail!("--bed-label-col must be >= 4 (1-based column index)");
    }
    let col_idx = label_col_1based - 1;
    let mut reader = open_maybe_gz(path)?;
    let mut raw = Vec::new();
    reader
        .read_to_end(&mut raw)
        .with_context(|| format!("Failed to read BED file {}", path.display()))?;

    let mut groups: BTreeMap<String, Vec<(String, u64, u64)>> = BTreeMap::new();
    let mut toks: Vec<&[u8]> = Vec::with_capacity(12);
    let mut first_data_line = true;

    for (line_no, line) in raw.split(|&b| b == b'\n').enumerate() {
        let line = if line.ends_with(b"\r") {
            &line[..line.len() - 1]
        } else {
            line
        };
        toks.clear();
        toks.extend(split_ascii_ws(line));
        if toks.is_empty() || is_header_or_meta(toks[0]) {
            continue;
        }
        if toks.len() <= col_idx {
            bail!(
                "BED file {} line {}: expected at least {} columns for --bed-label-col {}, got {}",
                path.display(),
                line_no + 1,
                label_col_1based,
                label_col_1based,
                toks.len()
            );
        }
        let s_str = std::str::from_utf8(toks[1]).context("Non-UTF8 start in BED")?;
        let e_str = std::str::from_utf8(toks[2]).context("Non-UTF8 end in BED")?;
        let start: u64 = match s_str.parse() {
            Ok(v) => v,
            Err(_) if first_data_line => {
                first_data_line = false;
                continue;
            }
            Err(err) => bail!(
                "BED file {} line {}: invalid start '{}': {}",
                path.display(),
                line_no + 1,
                s_str,
                err
            ),
        };
        let end: u64 = e_str.parse().with_context(|| {
            format!(
                "BED file {} line {}: invalid end '{}'",
                path.display(),
                line_no + 1,
                e_str
            )
        })?;
        first_data_line = false;
        if end <= start {
            continue;
        }
        let chr = normalize_ucsc_chr(
            std::str::from_utf8(toks[0]).context("Non-UTF8 chromosome in BED")?,
        );
        let label = std::str::from_utf8(toks[col_idx])
            .context("Non-UTF8 label in BED")?
            .to_string();
        groups.entry(label).or_default().push((chr, start, end));
    }

    if groups.is_empty() {
        bail!("No valid labeled intervals found in {}", path.display());
    }
    Ok(groups)
}

/// Expand BED CLI specs (paths, comma-separated paths, or directories) into `(name, PathBuf)` pairs.
pub fn resolve_bed_specs(
    bed_args: &[String],
    manifest_path: Option<&Path>,
    single_annot_name: Option<&str>,
) -> Result<Vec<(String, PathBuf)>> {
    let mut entries: Vec<(String, PathBuf)> = Vec::new();

    for spec in bed_args {
        for part in spec.split(',') {
            let p_str = part.trim();
            if p_str.is_empty() {
                continue;
            }
            let p = PathBuf::from(p_str);
            if p.is_dir() {
                let mut dir_beds: Vec<PathBuf> = std::fs::read_dir(&p)
                    .with_context(|| format!("Failed to read BED directory {}", p.display()))?
                    .filter_map(|e| e.ok().map(|x| x.path()))
                    .filter(|fp| {
                        fp.is_file()
                            && fp.file_name().and_then(|s| s.to_str()).map_or(false, |n| {
                                n.ends_with(".bed")
                                    || n.ends_with(".bed.gz")
                                    || n.ends_with(".BED")
                                    || n.ends_with(".BED.gz")
                            })
                    })
                    .collect();
                dir_beds.sort();
                if dir_beds.is_empty() {
                    bail!("No .bed / .bed.gz files found in directory {}", p.display());
                }
                for fp in dir_beds {
                    entries.push((annot_name_from_path(&fp), fp));
                }
            } else {
                entries.push((annot_name_from_path(&p), p));
            }
        }
    }

    if let Some(mp) = manifest_path {
        let text = std::fs::read_to_string(mp)
            .with_context(|| format!("Failed to read BED manifest {}", mp.display()))?;
        let base_dir = mp.parent().unwrap_or_else(|| Path::new("."));
        for (idx, line) in text.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let cols: Vec<&str> = trimmed.split_whitespace().collect();
            if cols.len() < 2 {
                bail!(
                    "BED manifest {} line {}: expected 2 columns (<name> <path>)",
                    mp.display(),
                    idx + 1
                );
            }
            if idx == 0
                && cols[0].eq_ignore_ascii_case("name")
                && (cols[1].eq_ignore_ascii_case("path") || cols[1].eq_ignore_ascii_case("bed"))
            {
                continue;
            }
            let raw_p = PathBuf::from(cols[1]);
            let resolved = if raw_p.is_absolute() || raw_p.exists() {
                raw_p
            } else {
                base_dir.join(raw_p)
            };
            entries.push((cols[0].to_string(), resolved));
        }
    }

    if let Some(name) = single_annot_name {
        if entries.len() != 1 {
            bail!(
                "--annot-name can only be used with a single BED/gene-set input (got {})",
                entries.len()
            );
        }
        entries[0].0 = name.to_string();
    }

    if entries.is_empty() {
        bail!("No BED files resolved from --bed / --bed-manifest");
    }

    // Ensure annotation names are unique
    let mut seen = HashSet::with_capacity(entries.len());
    for (name, _) in &entries {
        if !seen.insert(name.clone()) {
            bail!(
                "Duplicate annotation name '{}'; use --bed-manifest to assign distinct names",
                name
            );
        }
    }

    Ok(entries)
}

/// Load a `BedCollection` from resolved `(name, path)` entries.
pub fn load_bed_collection(
    entries: &[(String, PathBuf)],
    label_col: Option<usize>,
    chain: Option<&ChainMap>,
    min_match: f64,
    windowsize: u64,
    nomerge: bool,
) -> Result<BedCollection> {
    if let Some(lcol) = label_col {
        if entries.len() != 1 {
            bail!("--bed-label-col requires a single BED file (got {})", entries.len());
        }
        let groups = parse_labeled_bed_raw(&entries[0].1, lcol)?;
        let vec_groups: Vec<(String, Vec<(String, u64, u64)>)> = groups.into_iter().collect();
        let tracks: Vec<BedTrack> = vec_groups
            .into_par_iter()
            .map(|(name, ivs)| finalize_track(name, ivs, chain, min_match, windowsize, nomerge))
            .collect();
        return Ok(BedCollection { tracks, nomerge });
    }

    let tracks: Vec<BedTrack> = entries
        .par_iter()
        .map(|(name, path)| -> Result<BedTrack> {
            let raw = parse_bed_file_raw(path)?;
            Ok(finalize_track(
                name.clone(),
                raw,
                chain,
                min_match,
                windowsize,
                nomerge,
            ))
        })
        .collect::<Result<Vec<_>>>()?;

    Ok(BedCollection { tracks, nomerge })
}

/// Load a `BedCollection` from `--gene-set-file` + `--gene-coord-file` (matching `make_annot.py`).
pub fn load_gene_set_collection(
    gene_set_file: &Path,
    gene_coord_file: &Path,
    annot_name: Option<&str>,
    chain: Option<&ChainMap>,
    min_match: f64,
    windowsize: u64,
    nomerge: bool,
) -> Result<BedCollection> {
    let gs_text = std::fs::read_to_string(gene_set_file)
        .with_context(|| format!("Failed to read gene set file {}", gene_set_file.display()))?;
    let genes: HashSet<String> = gs_text
        .lines()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(|l| l.split_whitespace().next().unwrap_or("").to_string())
        .filter(|s| !s.is_empty())
        .collect();
    if genes.is_empty() {
        bail!("Gene set file {} is empty", gene_set_file.display());
    }

    let mut reader = open_maybe_gz(gene_coord_file)?;
    let mut raw = String::new();
    reader.read_to_string(&mut raw).with_context(|| {
        format!(
            "Failed to read gene coord file {}",
            gene_coord_file.display()
        )
    })?;
    let mut lines = raw.lines().filter(|l| !l.trim().is_empty());
    let header_line = lines
        .next()
        .context("Empty gene coordinate file")?;
    let hcols: Vec<&str> = header_line.split_whitespace().collect();
    let find_col = |target: &str| -> Result<usize> {
        hcols
            .iter()
            .position(|c| c.eq_ignore_ascii_case(target))
            .with_context(|| {
                format!(
                    "Gene coord file {} missing required column '{}'",
                    gene_coord_file.display(),
                    target
                )
            })
    };
    let i_gene = find_col("GENE")?;
    let i_chr = find_col("CHR")?;
    let i_start = find_col("START")?;
    let i_end = find_col("END")?;

    let mut raw_ivs = Vec::new();
    for (idx, line) in lines.enumerate() {
        let cols: Vec<&str> = line.split_whitespace().collect();
        let need = i_gene.max(i_chr).max(i_start).max(i_end) + 1;
        if cols.len() < need {
            continue;
        }
        if !genes.contains(cols[i_gene]) {
            continue;
        }
        let s_1based: u64 = cols[i_start].parse().with_context(|| {
            format!("Invalid START '{}' at line {}", cols[i_start], idx + 2)
        })?;
        let e_1based: u64 = cols[i_end].parse().with_context(|| {
            format!("Invalid END '{}' at line {}", cols[i_end], idx + 2)
        })?;
        // Match make_annot.py: 1-based closed [START, END] -> 0-based half-open [max(1, START)-1, END)
        let s0 = s_1based.saturating_sub(1);
        let e0 = e_1based;
        if e0 > s0 {
            raw_ivs.push((normalize_ucsc_chr(cols[i_chr]), s0, e0));
        }
    }

    let name = annot_name
        .map(|s| s.to_string())
        .unwrap_or_else(|| annot_name_from_path(gene_set_file));
    let track = finalize_track(name, raw_ivs, chain, min_match, windowsize, nomerge);

    Ok(BedCollection {
        tracks: vec![track],
        nomerge,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bed_overlap_coordinates_match_make_annot() {
        // BED [100, 200) in 0-based half-open covers 1-based BPs 101..=200 (NOT 100, NOT 201)
        let track = finalize_track(
            "t1".to_string(),
            vec![
                ("chr1".to_string(), 100, 150),
                ("1".to_string(), 140, 200), // overlaps & merges to [100, 200)
                ("chr1".to_string(), 300, 301), // single base at 1-based BP=301
            ],
            None,
            0.95,
            0,
            false,
        );
        let ivs = &track.by_chr["1"];
        assert_eq!(ivs, &vec![(100, 200), (300, 301)]);
        let bps = [99u64, 100, 101, 150, 200, 201, 300, 301, 302];
        let mut mask = vec![0u64; bps.len()];
        mark_binary_slice(&mut mask, &bps, ivs, true, 1);
        assert_eq!(mask, vec![0, 0, 1, 1, 1, 0, 0, 1, 0]);
    }

    #[test]
    fn test_bed_nomerge_counts() {
        let track = finalize_track(
            "t_nm".to_string(),
            vec![
                ("chr1".to_string(), 100, 200),
                ("chr1".to_string(), 120, 180),
                ("chr1".to_string(), 150, 250),
            ],
            None,
            0.95,
            0,
            true,
        );
        let ivs = &track.by_chr["1"];
        let me = &track.max_end_by_chr["1"];
        assert_eq!(count_overlaps(ivs, me, 100), 0);
        assert_eq!(count_overlaps(ivs, me, 101), 1);
        assert_eq!(count_overlaps(ivs, me, 130), 2);
        assert_eq!(count_overlaps(ivs, me, 160), 3);
        assert_eq!(count_overlaps(ivs, me, 200), 2); // [100,200) and [150,250)
        assert_eq!(count_overlaps(ivs, me, 201), 1); // only [150,250)
        assert_eq!(count_overlaps(ivs, me, 251), 0);
    }
}
