//! Drivers for `ldsc_h2`, `ldsc_rg`, `partition_h2` and `celltype_analysis` on top of
//! `ldsr_core::reg::{io, math}`: alignment to the canonical weights order, overlap-matrix
//! assembly, parallel fan-out and result tables.

use crate::cache;
use crate::handle::SsHandle;
use crate::table::{Cell, Table};
use anyhow::{bail, Context, Result};
use ldsr_core::reg::io::{
    compute_cross_overlap, compute_overlap_matrix, CommonAnnotCol, LdDirData, WeightsPanel,
};
use ldsr_core::reg::math::{
    celltype_analysis_core_cols, ldsc_h2_core, ldsc_h2_diff_core, ldsc_rg_diff_core,
    ldsc_rg_many_core, partition_h2_core_cols, H2DiffResult, H2Result, LdCol, LdData, PartitionRow,
    RgDiffResult, RgPair, RgResult,
};
use rayon::prelude::*;
use std::path::{Path, PathBuf};
use std::sync::Arc;

// =============================================================================================
// h2
// =============================================================================================

#[derive(Debug, Clone)]
pub struct H2Opts {
    pub m: f64,
    pub pop_prev: Option<f64>,
    pub sample_prev: f64,
    pub n_blocks: usize,
    pub twostep: f64,
}

impl Default for H2Opts {
    fn default() -> Self {
        Self { m: crate::refs::EUR_M, pop_prev: None, sample_prev: 0.5, n_blocks: 200, twostep: 30.0 }
    }
}

/// `ldsc_h2` for each handle (traits are processed in parallel).
pub fn run_h2(handles: &[Arc<SsHandle>], wp_path: &Path, opts: &H2Opts) -> Result<Vec<H2Result>> {
    let wp = cache::get_weights(wp_path)?;
    cache::with_pool(|| {
        handles
            .par_iter()
            .map(|h| h2_one(h, wp_path, &wp, opts))
            .collect::<Result<Vec<_>>>()
    })
}

fn h2_one(h: &SsHandle, wp_path: &Path, wp: &WeightsPanel, o: &H2Opts) -> Result<H2Result> {
    let slot = h.slots_for(wp_path, wp);
    let n_w = wp.keys.len();
    let cap = h.len().min(n_w);
    let (mut z, mut n, mut ld) = (Vec::with_capacity(cap), Vec::with_capacity(cap), Vec::with_capacity(cap));
    for wi in 0..n_w {
        let si = slot[wi];
        if si != u32::MAX {
            z.push(h.ss.z[si as usize]);
            n.push(h.ss.n[si as usize]);
            ld.push(wp.l2[wi]);
        }
    }
    ldsc_h2_core(&z, &ld, &ld, &n, o.m, o.n_blocks, o.pop_prev, o.sample_prev, o.twostep)
        .with_context(|| format!("ldsc_h2 failed for '{}' ({} SNPs after merge)", h.ss.name, z.len()))
}

pub fn h2_table(names: &[String], res: &[H2Result], with_liability: bool) -> Table {
    let mut cols = vec!["trait"];
    if with_liability {
        cols.extend(["lia_h2", "lia_se"]);
    }
    cols.extend(["h2", "h2_se", "int", "int_se", "mean_chi2", "lambda_gc", "n_snps"]);
    let mut t = Table::new(&cols);
    for (n, r) in names.iter().zip(res) {
        let mut row = vec![Cell::S(n.clone())];
        if with_liability {
            row.push(Cell::F(r.lia_h2.unwrap_or(f64::NAN)));
            row.push(Cell::F(r.lia_se.unwrap_or(f64::NAN)));
        }
        row.extend([
            Cell::F(r.h2),
            Cell::F(r.h2_se),
            Cell::F(r.int),
            Cell::F(r.int_se),
            Cell::F(r.mean_chi2),
            Cell::F(r.lambda_gc),
            Cell::I(r.n_snps as i64),
        ]);
        t.push(row);
    }
    t
}

// =============================================================================================
// rg
// =============================================================================================

#[derive(Debug, Clone)]
pub struct RgOpts {
    pub m: f64,
    pub n_blocks: usize,
    pub twostep: f64,
}

impl Default for RgOpts {
    fn default() -> Self {
        Self { m: crate::refs::EUR_M, n_blocks: 200, twostep: 30.0 }
    }
}

/// Pairwise `ldsc_rg`: `pairs[i] = (index_a, index_b)` into `handles`.
///
/// Pairs sharing the same first trait are batched into one `ldsc_rg_many_core` call (trait-1 arrays
/// are built once and pairs run in parallel); different first traits run concurrently.
pub fn run_rg_pairs(
    handles: &[Arc<SsHandle>],
    pairs: &[(usize, usize)],
    wp_path: &Path,
    opts: &RgOpts,
) -> Result<Vec<RgResult>> {
    for h in handles {
        if !h.has_alleles() {
            bail!("ldsc_rg requires A1/A2 alleles (trait '{}' has none)", h.ss.name);
        }
    }
    let wp = cache::get_weights(wp_path)?;
    let n_w = wp.keys.len();
    cache::with_pool(|| -> Result<Vec<RgResult>> {
        let slots: Vec<Arc<Vec<u32>>> = handles.par_iter().map(|h| h.slots_for(wp_path, &wp)).collect();
        // group pair positions by first trait
        let mut groups: Vec<(usize, Vec<usize>)> = Vec::new();
        for (pi, &(i, _)) in pairs.iter().enumerate() {
            match groups.iter_mut().find(|(gi, _)| *gi == i) {
                Some((_, v)) => v.push(pi),
                None => groups.push((i, vec![pi])),
            }
        }
        let per_group: Vec<Vec<(usize, Result<RgResult>)>> = groups
            .par_iter()
            .map(|(i, pis)| {
                let s1 = &handles[*i];
                let sl1 = &slots[*i];
                // trait-1 arrays in canonical weights order
                let cap = s1.len().min(n_w);
                let (mut rows1, mut z1, mut n1, mut ld) = (
                    Vec::with_capacity(cap),
                    Vec::with_capacity(cap),
                    Vec::with_capacity(cap),
                    Vec::with_capacity(cap),
                );
                for wi in 0..n_w {
                    let si = sl1[wi];
                    if si != u32::MAX {
                        rows1.push(wi as u32);
                        z1.push(s1.ss.z[si as usize]);
                        n1.push(s1.ss.n[si as usize]);
                        ld.push(wp.l2[wi]);
                    }
                }
                // per-pair merged views
                struct Merged {
                    idx1: Vec<u32>,
                    z2: Vec<f64>,
                    n2: Vec<f64>,
                }
                let merged: Vec<Merged> = pis
                    .iter()
                    .map(|&pi| {
                        let j = pairs[pi].1;
                        let s2 = &handles[j];
                        let sl2 = &slots[j];
                        let mut m = Merged { idx1: Vec::new(), z2: Vec::new(), n2: Vec::new() };
                        for (k, &wi) in rows1.iter().enumerate() {
                            let b = sl2[wi as usize];
                            if b == u32::MAX {
                                continue;
                            }
                            let ia = sl1[wi as usize] as usize;
                            let ib = b as usize;
                            let same = s1.ss.a1[ia] == s2.ss.a1[ib] && s1.ss.a2[ia] == s2.ss.a2[ib];
                            let flip = s1.ss.a1[ia] == s2.ss.a2[ib] && s1.ss.a2[ia] == s2.ss.a1[ib];
                            if !same && !flip {
                                continue;
                            }
                            m.idx1.push(k as u32);
                            m.z2.push(if same { s2.ss.z[ib] } else { -s2.ss.z[ib] });
                            m.n2.push(s2.ss.n[ib]);
                        }
                        m
                    })
                    .collect();
                let views: Vec<RgPair> = merged
                    .iter()
                    .map(|m| RgPair { idx1: &m.idx1, z2: &m.z2, n2: &m.n2 })
                    .collect();
                let res = ldsc_rg_many_core(&z1, &n1, &ld, &ld, &views, opts.m, opts.n_blocks, opts.twostep);
                pis.iter()
                    .zip(res)
                    .zip(&merged)
                    .map(|((&pi, r), m)| {
                        let j = pairs[pi].1;
                        let r = r.with_context(|| {
                            format!(
                                "ldsc_rg failed for '{}' x '{}' ({} SNPs after merge)",
                                handles[*i].ss.name,
                                handles[j].ss.name,
                                m.idx1.len()
                            )
                        });
                        (pi, r)
                    })
                    .collect()
            })
            .collect();
        let mut out: Vec<Option<RgResult>> = vec![None; pairs.len()];
        for g in per_group {
            for (pi, r) in g {
                out[pi] = Some(r?);
            }
        }
        Ok(out.into_iter().map(|o| o.expect("every pair computed")).collect())
    })
}

/// 1-vs-K genetic correlation (`ldsc_rg(sumstats1, list(...))`).
pub fn run_rg_one_vs_many(
    s1: &Arc<SsHandle>,
    others: &[Arc<SsHandle>],
    wp_path: &Path,
    opts: &RgOpts,
) -> Result<Vec<RgResult>> {
    let mut all = vec![s1.clone()];
    all.extend(others.iter().cloned());
    let pairs: Vec<(usize, usize)> = (1..all.len()).map(|j| (0, j)).collect();
    run_rg_pairs(&all, &pairs, wp_path, opts)
}

pub fn rg_table(rows: &[(String, String, RgResult)], ldsr_names: bool) -> Table {
    // `ldsr_names = true` reproduces the `ldsR::ldsc_rg` column names (incl. `h2_trait_se`).
    let h1se = if ldsr_names { "h2_trait_se" } else { "h2_trait1_se" };
    let mut t = Table::new(&[
        "trait1", "trait2", "rg", "rg_se", "h2_trait1", h1se, "h2_trait2", "h2_trait2_se", "gcov",
        "gcov_se", "gcov_int", "gcov_int_se", "mean_z1z2", "z", "p", "n_snps",
    ]);
    for (a, b, r) in rows {
        t.push(vec![
            Cell::S(a.clone()),
            Cell::S(b.clone()),
            Cell::F(r.rg),
            Cell::F(r.rg_se),
            Cell::F(r.h2_trait1),
            Cell::F(r.h2_trait1_se),
            Cell::F(r.h2_trait2),
            Cell::F(r.h2_trait2_se),
            Cell::F(r.gcov),
            Cell::F(r.gcov_se),
            Cell::F(r.gcov_int),
            Cell::F(r.gcov_int_se),
            Cell::F(r.mean_z1z2),
            Cell::F(r.z),
            Cell::F(r.p),
            Cell::I(r.n_snps as i64),
        ]);
    }
    t
}

// =============================================================================================
// h2_diff / rg_diff
// =============================================================================================

#[derive(Debug, Clone)]
pub struct H2DiffOpts {
    pub m: f64,
    pub pop_prev1: Option<f64>,
    pub sample_prev1: f64,
    pub pop_prev2: Option<f64>,
    pub sample_prev2: f64,
    pub n_blocks: usize,
    pub twostep: f64,
}

impl Default for H2DiffOpts {
    fn default() -> Self {
        Self {
            m: crate::refs::EUR_M,
            pop_prev1: None,
            sample_prev1: 0.5,
            pop_prev2: None,
            sample_prev2: 0.5,
            n_blocks: 200,
            twostep: 30.0,
        }
    }
}

/// Block jackknife test of `h2(s1) - h2(s2)` on their common SNP set (`ldsR::ldsc_h2_diff`).
pub fn run_h2_diff(
    s1: &Arc<SsHandle>,
    s2: &Arc<SsHandle>,
    wp_path: &Path,
    opts: &H2DiffOpts,
) -> Result<H2DiffResult> {
    let wp = cache::get_weights(wp_path)?;
    let n_w = wp.keys.len();
    cache::with_pool(|| {
        let (sl1, sl2) = rayon::join(
            || s1.slots_for(wp_path, &wp),
            || s2.slots_for(wp_path, &wp),
        );
        let cap = s1.len().min(s2.len()).min(n_w);
        let (mut z1, mut n1, mut z2, mut n2, mut ld) = (
            Vec::with_capacity(cap),
            Vec::with_capacity(cap),
            Vec::with_capacity(cap),
            Vec::with_capacity(cap),
            Vec::with_capacity(cap),
        );
        for wi in 0..n_w {
            let i1 = sl1[wi];
            let i2 = sl2[wi];
            if i1 != u32::MAX && i2 != u32::MAX {
                z1.push(s1.ss.z[i1 as usize]);
                n1.push(s1.ss.n[i1 as usize]);
                z2.push(s2.ss.z[i2 as usize]);
                n2.push(s2.ss.n[i2 as usize]);
                ld.push(wp.l2[wi]);
            }
        }
        ldsc_h2_diff_core(
            &z1,
            &n1,
            &z2,
            &n2,
            &ld,
            &ld,
            opts.m,
            opts.n_blocks,
            opts.pop_prev1,
            opts.sample_prev1,
            opts.pop_prev2,
            opts.sample_prev2,
            opts.twostep,
        )
        .with_context(|| {
            format!(
                "ldsc_h2_diff failed for '{}' vs '{}' ({} SNPs after merge)",
                s1.ss.name,
                s2.ss.name,
                z1.len()
            )
        })
    })
}

pub fn h2_diff_table(r: &H2DiffResult) -> Table {
    let mut t = Table::new(&[
        "h2_1", "h2_2", "diff", "diff_jackknife", "diff_se", "z", "p", "n_snps",
    ]);
    t.push(vec![
        Cell::F(r.h2_1),
        Cell::F(r.h2_2),
        Cell::F(r.diff),
        Cell::F(r.diff_jackknife),
        Cell::F(r.diff_se),
        Cell::F(r.z),
        Cell::F(r.p),
        Cell::I(r.n_snps as i64),
    ]);
    t
}

/// Block jackknife test of `rG(a, b) - rG(c, d)` on the 4-way common SNP set (`ldsR::ldsc_rg_diff`).
pub fn run_rg_diff(
    a: &Arc<SsHandle>,
    b: &Arc<SsHandle>,
    c: &Arc<SsHandle>,
    d: &Arc<SsHandle>,
    wp_path: &Path,
    opts: &RgOpts,
) -> Result<RgDiffResult> {
    for h in [a, b, c, d] {
        if !h.has_alleles() {
            bail!("ldsc_rg_diff requires A1/A2 alleles (trait '{}' has none)", h.ss.name);
        }
    }
    let wp = cache::get_weights(wp_path)?;
    let n_w = wp.keys.len();
    cache::with_pool(|| {
        let handles = [a, b, c, d];
        let slots: Vec<Arc<Vec<u32>>> = handles.par_iter().map(|h| h.slots_for(wp_path, &wp)).collect();
        let (sla, slb, slc, sld) = (&slots[0], &slots[1], &slots[2], &slots[3]);
        let cap = a.len().min(b.len()).min(c.len()).min(d.len()).min(n_w);
        let (mut za, mut na, mut zb, mut nb, mut zc, mut nc, mut zd, mut nd, mut ld) = (
            Vec::with_capacity(cap),
            Vec::with_capacity(cap),
            Vec::with_capacity(cap),
            Vec::with_capacity(cap),
            Vec::with_capacity(cap),
            Vec::with_capacity(cap),
            Vec::with_capacity(cap),
            Vec::with_capacity(cap),
            Vec::with_capacity(cap),
        );
        #[inline]
        fn align(a1_ref: u64, a2_ref: u64, a1: u64, a2: u64, z: f64) -> Option<f64> {
            if a1_ref == a1 && a2_ref == a2 {
                Some(z)
            } else if a1_ref == a2 && a2_ref == a1 {
                Some(-z)
            } else {
                None
            }
        }
        for wi in 0..n_w {
            let (ia, ib, ic, id) = (sla[wi], slb[wi], slc[wi], sld[wi]);
            if ia == u32::MAX || ib == u32::MAX || ic == u32::MAX || id == u32::MAX {
                continue;
            }
            let (ia, ib, ic, id) = (ia as usize, ib as usize, ic as usize, id as usize);
            let (a1, a2) = (a.ss.a1[ia], a.ss.a2[ia]);
            let Some(zb_v) = align(a1, a2, b.ss.a1[ib], b.ss.a2[ib], b.ss.z[ib]) else { continue };
            let Some(zc_v) = align(a1, a2, c.ss.a1[ic], c.ss.a2[ic], c.ss.z[ic]) else { continue };
            let Some(zd_v) = align(a1, a2, d.ss.a1[id], d.ss.a2[id], d.ss.z[id]) else { continue };
            za.push(a.ss.z[ia]);
            na.push(a.ss.n[ia]);
            zb.push(zb_v);
            nb.push(b.ss.n[ib]);
            zc.push(zc_v);
            nc.push(c.ss.n[ic]);
            zd.push(zd_v);
            nd.push(d.ss.n[id]);
            ld.push(wp.l2[wi]);
        }
        ldsc_rg_diff_core(
            &za, &na, &zb, &nb, &zc, &nc, &zd, &nd, &ld, &ld, opts.m, opts.n_blocks, opts.twostep,
        )
        .with_context(|| {
            format!(
                "ldsc_rg_diff failed for ('{}','{}') vs ('{}','{}') ({} SNPs after merge)",
                a.ss.name, b.ss.name, c.ss.name, d.ss.name, za.len()
            )
        })
    })
}

pub fn rg_diff_table(r: &RgDiffResult) -> Table {
    let mut t = Table::new(&[
        "rg1", "rg2", "diff", "diff_jackknife", "diff_se", "z", "p", "n_snps",
    ]);
    t.push(vec![
        Cell::F(r.rg1),
        Cell::F(r.rg2),
        Cell::F(r.diff),
        Cell::F(r.diff_jackknife),
        Cell::F(r.diff_se),
        Cell::F(r.z),
        Cell::F(r.p),
        Cell::I(r.n_snps as i64),
    ]);
    t
}

// =============================================================================================
// partition_h2 / celltype_analysis
// =============================================================================================

#[derive(Debug, Clone)]
pub struct PartitionParams {
    pub weights: PathBuf,
    /// Required only when `overlapping` and some dir carries a v1 `annot_ref.parquet`.
    pub common_snps: Option<PathBuf>,
    pub ld_dirs: Vec<PathBuf>,
    pub subset_annots: Option<Vec<String>>,
    pub overlapping: bool,
    pub chisq_max: Option<f64>,
    pub n_blocks: usize,
}

#[derive(Debug, Clone)]
pub struct CelltypeParams {
    pub weights: PathBuf,
    pub common_snps: Option<PathBuf>,
    pub covariate_dir: PathBuf,
    pub ld_dir: PathBuf,
    pub overlapping: bool,
    pub chisq_max: Option<f64>,
    pub n_blocks: usize,
}

fn needs_common_mask(overlapping: bool, dirs: &[&Path]) -> bool {
    overlapping && dirs.iter().any(|p| p.is_dir() && p.join("annot_ref.parquet").exists())
}

fn load_common_if_needed(
    overlapping: bool,
    dirs: &[&Path],
    cm_path: Option<&Path>,
) -> Result<Option<Arc<(Vec<bool>, usize)>>> {
    if !needs_common_mask(overlapping, dirs) {
        return Ok(None);
    }
    // Without a mask, v1 dirs fail inside `load_ld_dir` with a precise message; v2 dirs with
    // `annot_ref.parquet` (non-binary) do not need it at all.
    match cm_path {
        Some(p) => Ok(Some(cache::get_common(p)?)),
        None => Ok(None),
    }
}

/// Align sumstats + LD dirs to canonical `weights` order.
///
/// Returns `(y, w_ld, n, rows)` where `rows[di][i]` is the row of directory `di`'s LD columns that
/// belongs to regression row `i` — the regression streams straight from the (mmap'd) panels via
/// `LdCol { rows }`, so no gathered copies of the LD matrix are ever materialised.
#[allow(clippy::type_complexity)]
pub fn align_partition_inputs(
    h: &SsHandle,
    wp_path: &Path,
    weights: &WeightsPanel,
    ld_dirs: &[&LdDirData],
    chisq_max: Option<f64>,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<Vec<u32>>)> {
    let n_w = weights.keys.len();
    let ss_slot = h.slots_for(wp_path, weights);
    let ss = &h.ss;

    let dir_slots: Vec<Option<Vec<u32>>> = ld_dirs
        .par_iter()
        .map(|d| {
            if d.aligned_to_hm3 {
                if d.ld_cols.first().map(|c| c.len()).unwrap_or(n_w) != n_w {
                    bail!("packed LD dir is not aligned to the supplied weights panel (rows != {n_w})");
                }
                Ok(None)
            } else {
                let keys = d.snp_keys.as_ref().context("LD dir has neither aligned rows nor SNP keys")?;
                let mut slot = vec![u32::MAX; n_w];
                for (ri, &k) in keys.iter().enumerate() {
                    if let Some(wi) = weights.lookup(k) {
                        if slot[wi as usize] == u32::MAX {
                            slot[wi as usize] = ri as u32;
                        }
                    }
                }
                Ok(Some(slot))
            }
        })
        .collect::<Result<Vec<_>>>()?;

    let cap = ss.keys.len().min(n_w);
    let mut matched: Vec<u32> = Vec::with_capacity(cap);
    let mut y = Vec::with_capacity(cap);
    let mut w_vec = Vec::with_capacity(cap);
    let mut n_vec = Vec::with_capacity(cap);
    'outer: for wi in 0..n_w {
        let si = ss_slot[wi];
        if si == u32::MAX {
            continue;
        }
        for (di, d) in ld_dirs.iter().enumerate() {
            if d.ld_cols.is_empty() {
                continue;
            }
            match &dir_slots[di] {
                None => {
                    if d.ld_cols[0][wi].is_nan() {
                        continue 'outer;
                    }
                }
                Some(s) => {
                    if s[wi] == u32::MAX {
                        continue 'outer;
                    }
                }
            }
        }
        let zi = ss.z[si as usize];
        let chi2 = zi * zi;
        if let Some(cmax) = chisq_max {
            if !(chi2 < cmax) {
                continue;
            }
        }
        matched.push(wi as u32);
        y.push(chi2);
        w_vec.push(weights.l2[wi]);
        n_vec.push(ss.n[si as usize]);
    }
    if matched.is_empty() {
        bail!("No SNPs remain after merging sumstats with weights and LD scores");
    }
    let rows: Vec<Vec<u32>> = dir_slots
        .iter()
        .map(|ds| match ds {
            None => matched.clone(),
            Some(slot) => matched.iter().map(|&wi| slot[wi as usize]).collect(),
        })
        .collect();
    Ok((y, w_vec, n_vec, rows))
}

/// LD-column views over `dirs[range]` using the per-directory row maps from [`align_partition_inputs`].
fn ld_views<'a>(dirs: &[&'a LdDirData], rows: &'a [Vec<u32>]) -> Vec<LdCol<'a>> {
    let mut v = Vec::new();
    for (d, r) in dirs.iter().zip(rows) {
        for c in &d.ld_cols {
            v.push(LdCol { data: LdData::F64(c.as_slice()), rows: Some(r.as_slice()) });
        }
    }
    v
}

/// Full `K x K` overlap matrix across several dirs (reuses precomputed intra-dir blocks).
pub fn build_combined_overlap(dirs: &[&LdDirData]) -> Result<(Vec<f64>, f64)> {
    let mut offsets = Vec::with_capacity(dirs.len());
    let mut total_k = 0usize;
    let mut n_common = 0usize;
    for d in dirs {
        offsets.push(total_k);
        total_k += d.annot_names.len();
        if d.n_common_snps > 0 {
            n_common = d.n_common_snps;
        }
    }
    let mut mat = vec![0.0f64; total_k * total_k];
    for (di, d) in dirs.iter().enumerate() {
        let k = d.annot_names.len();
        if k == 0 {
            continue;
        }
        let off = offsets[di];
        let sub: Vec<f64> = if let Some(ref iov) = d.intra_overlap {
            iov.to_vec()
        } else {
            let cols = d.common_annots.as_ref().context("Missing common_annots for overlap matrix")?;
            let refs: Vec<&CommonAnnotCol> = cols.iter().collect();
            compute_overlap_matrix(&refs, n_common)
        };
        for r in 0..k {
            for c in 0..k {
                mat[(off + r) * total_k + (off + c)] = sub[r * k + c];
            }
        }
    }
    for di in 0..dirs.len() {
        let ki = dirs[di].annot_names.len();
        if ki == 0 {
            continue;
        }
        let cols_i: Vec<&CommonAnnotCol> =
            dirs[di].common_annots.as_ref().context("Missing common_annots")?.iter().collect();
        for dj in (di + 1)..dirs.len() {
            let kj = dirs[dj].annot_names.len();
            if kj == 0 {
                continue;
            }
            let cols_j: Vec<&CommonAnnotCol> =
                dirs[dj].common_annots.as_ref().context("Missing common_annots")?.iter().collect();
            let cross = compute_cross_overlap(&cols_i, &cols_j, n_common);
            let (oi, oj) = (offsets[di], offsets[dj]);
            for r in 0..ki {
                for c in 0..kj {
                    let v = cross[r * kj + c];
                    mat[(oi + r) * total_k + (oj + c)] = v;
                    mat[(oj + c) * total_k + (oi + r)] = v;
                }
            }
        }
    }
    Ok((mat, n_common as f64))
}

/// `partition_h2`: returns rows sorted by descending `z` plus the number of regression SNPs.
pub fn run_partition_h2(h: &SsHandle, p: &PartitionParams) -> Result<(Vec<PartitionRow>, usize)> {
    cache::with_pool(|| -> Result<(Vec<PartitionRow>, usize)> {
        let dir_refs: Vec<&Path> = p.ld_dirs.iter().map(|x| x.as_path()).collect();
        let cm = load_common_if_needed(p.overlapping, &dir_refs, p.common_snps.as_deref())?;
        let cm_ref = cm.as_deref();
        let subset = p.subset_annots.as_deref();

        let (wp, dirs) = rayon::join(
            || cache::get_weights(&p.weights),
            || {
                p.ld_dirs
                    .par_iter()
                    .map(|d| cache::get_ld_dir(d, subset, p.overlapping, cm_ref))
                    .collect::<Result<Vec<_>>>()
            },
        );
        let wp = wp?;
        let dirs = dirs?;
        let dref: Vec<&LdDirData> = dirs.iter().map(|d| d.as_ref()).collect();

        let mut names = Vec::new();
        let mut m50 = Vec::new();
        for d in &dref {
            names.extend_from_slice(&d.annot_names);
            m50.extend_from_slice(&d.m50);
        }
        if names.is_empty() {
            bail!("No matching annotations found across ld_dirs");
        }
        let (aligned, ov) = rayon::join(
            || align_partition_inputs(h, &p.weights, &wp, &dref, p.chisq_max),
            || -> Result<Option<(Vec<f64>, f64)>> {
                if p.overlapping {
                    Ok(Some(build_combined_overlap(&dref)?))
                } else {
                    Ok(None)
                }
            },
        );
        let (y, w_vec, n_vec, dir_rows) = aligned?;
        let ov = ov?;
        let cols = ld_views(&dref, &dir_rows);
        let mut rows = partition_h2_core_cols(
            &names,
            &cols,
            &m50,
            &y,
            &w_vec,
            &n_vec,
            p.n_blocks,
            ov.as_ref().map(|(m, _)| m.as_slice()),
            ov.as_ref().map(|(_, t)| *t),
            true,
        )?;
        rows.sort_by(|a, b| b.z.total_cmp(&a.z));
        Ok((rows, y.len()))
    })
}

/// `celltype_analysis`: each cell-type annotation conditioned on the covariate (baseline) dir.
pub fn run_celltype(h: &SsHandle, p: &CelltypeParams) -> Result<(Vec<PartitionRow>, usize)> {
    cache::with_pool(|| -> Result<(Vec<PartitionRow>, usize)> {
        let dir_refs = [p.covariate_dir.as_path(), p.ld_dir.as_path()];
        let cm = load_common_if_needed(p.overlapping, &dir_refs, p.common_snps.as_deref())?;
        let cm_ref = cm.as_deref();
        let (wp, dirs) = rayon::join(
            || cache::get_weights(&p.weights),
            || {
                let (a, b) = rayon::join(
                    || cache::get_ld_dir(&p.covariate_dir, None, p.overlapping, cm_ref),
                    || cache::get_ld_dir(&p.ld_dir, None, p.overlapping, cm_ref),
                );
                Ok::<_, anyhow::Error>((a?, b?))
            },
        );
        let wp = wp?;
        let (cov, ct) = dirs?;
        let n_cov = cov.annot_names.len();
        let dref = [cov.as_ref(), ct.as_ref()];
        let (y, w_vec, n_vec, dir_rows) = align_partition_inputs(h, &p.weights, &wp, &dref, p.chisq_max)?;
        let all_cols = ld_views(&dref, &dir_rows);
        let (cov_cols, ct_cols) = all_cols.split_at(n_cov);

        let (ov_base, ov_cross, ct_diag, m_tot) = if p.overlapping {
            let nc = cov.n_common_snps;
            let b_refs: Vec<&CommonAnnotCol> =
                cov.common_annots.as_ref().context("missing common_annots (covariate dir)")?.iter().collect();
            let c_refs: Vec<&CommonAnnotCol> =
                ct.common_annots.as_ref().context("missing common_annots (cell-type dir)")?.iter().collect();
            let base: Vec<f64> = match cov.intra_overlap {
                Some(ref iov) => iov.to_vec(),
                None => compute_overlap_matrix(&b_refs, nc),
            };
            let cross = compute_cross_overlap(&b_refs, &c_refs, nc);
            let diag: Vec<f64> = c_refs
                .par_iter()
                .map(|col| match col {
                    CommonAnnotCol::Bitset(bs) => bs.iter().map(|w| w.count_ones() as u64).sum::<u64>() as f64,
                    CommonAnnotCol::Dense(ds) => ds.iter().map(|&v| v * v).sum::<f64>(),
                })
                .collect();
            (Some(base), Some(cross), Some(diag), Some(nc as f64))
        } else {
            (None, None, None, None)
        };
        let rows = celltype_analysis_core_cols(
            &cov.annot_names,
            cov_cols,
            &cov.m50,
            &ct.annot_names,
            ct_cols,
            &ct.m50,
            &y,
            &w_vec,
            &n_vec,
            p.n_blocks,
            ov_base.as_deref(),
            ov_cross.as_deref(),
            ct_diag.as_deref(),
            m_tot,
        )?;
        Ok((rows, y.len()))
    })
}

/// Output table for `partition_h2` (`celltype_style = false`) or `celltype_analysis` (`true`),
/// matching the column layout of the corresponding `ldsR` function.
pub fn partition_table(rows: &[PartitionRow], overlapping: bool, celltype_style: bool) -> Table {
    if celltype_style && !overlapping {
        let mut t = Table::new(&["annot", "coef", "coef_se", "enrich", "prop", "z", "tot", "tot_se"]);
        for r in rows {
            t.push(vec![
                Cell::S(r.annot.clone()),
                Cell::F(r.coef),
                Cell::F(r.coef_se),
                Cell::F(r.simple_enrich),
                Cell::F(r.simple_m_prop),
                Cell::F(r.z),
                Cell::F(r.tot),
                Cell::F(r.tot_se),
            ]);
        }
        return t;
    }
    let mut cols = vec!["annot", "coef", "coef_se", "z", "tot", "tot_se", "n_snps"];
    if overlapping {
        cols.extend(["prop_snps", "prop_h2", "prop_h2_std_error", "enrich", "enrich_se"]);
    }
    let mut t = Table::new(&cols);
    for r in rows {
        let mut row = vec![
            Cell::S(r.annot.clone()),
            Cell::F(r.coef),
            Cell::F(r.coef_se),
            Cell::F(r.z),
            Cell::F(r.tot),
            Cell::F(r.tot_se),
            Cell::F(r.n_snps),
        ];
        if overlapping {
            row.extend([
                Cell::F(r.prop_snps.unwrap_or(f64::NAN)),
                Cell::F(r.prop_h2.unwrap_or(f64::NAN)),
                Cell::F(r.prop_h2_std_error.unwrap_or(f64::NAN)),
                Cell::F(r.enrich.unwrap_or(f64::NAN)),
                Cell::F(r.enrich_se.unwrap_or(f64::NAN)),
            ]);
        }
        t.push(row);
    }
    t
}
