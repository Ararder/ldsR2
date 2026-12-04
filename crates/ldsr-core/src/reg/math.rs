//! Core statistical algorithms for LD Score Regression:
//! - `ldsc_h2` (two-step IRWLS + 200-block jackknife + liability scale)
//! - `ldsc_rg` / `ldsc_rg_many` (two-step genetic covariance + ratio jackknife)
//! - `partition_h2` (multi-annotation WLS + symmetric AVX-512 block Gram + ratio jackknife + overlap)
//! - `celltype_analysis` (fused single-sweep multi-cell-type conditional S-LDSC)
//! - overlap matrices (bitset `popcnt` / mixed dense)
//!
//! Designed for `f64` parity (< 1e-10 relative) with `Ararder/ldsR` and `bulik/ldsc`.
//!
//! Implementation notes:
//! - All regressions are invariant to a global rescaling of the weights, so the R normalisation
//!   `w / sum(w)` is skipped (it only changes rounding at the 1e-16 level).
//! - Streaming passes are parallelised over a FIXED chunk partition and reduced in a fixed order,
//!   so results are deterministic regardless of the thread count.
//! - The block Gram matrices use a register-blocked 16x12 AVX-512 FMA micro-kernel
//!   (`out[k][j] += sum_r a[r][j] * b[r][k]`) with a portable scalar fallback.

use anyhow::{bail, Result};
use rayon::prelude::*;
use std::f64::consts::FRAC_1_SQRT_2;
use std::sync::OnceLock;

// =============================================================================
// Special functions (exact f64 qnorm, dnorm, erfc for pchisq df=1)
// =============================================================================

/// Standard normal PDF.
#[inline]
pub fn dnorm(x: f64) -> f64 {
    const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_677_939_946_059_934_38;
    INV_SQRT_2PI * (-0.5 * x * x).exp()
}

/// Inverse standard normal CDF (`qnorm`), Peter Acklam's rational approximation + 1 Halley/Newton
/// refinement step (accurate to ~1e-16 across `(0, 1)`).
pub fn qnorm(p: f64) -> f64 {
    if p <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }
    if p == 0.5 {
        return 0.0;
    }
    const A: [f64; 6] = [
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.383577518672690e+02,
        -3.066479806614716e+01,
        2.506628277459239e+00,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
    ];
    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    let mut x = if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };

    // One Halley refinement step using libm erfc for full 53-bit IEEE-754 accuracy
    let e = 0.5 * erfc_c(-x * FRAC_1_SQRT_2) - p;
    let u = e / dnorm(x);
    x -= u / (1.0 + 0.5 * x * u);
    x
}

extern "C" {
    fn erfc(x: f64) -> f64;
}

#[inline]
pub fn erfc_c(x: f64) -> f64 {
    unsafe { erfc(x) }
}

/// Exact two-sided p-value from normal z-score (`stats::pchisq(z^2, df = 1, lower.tail = FALSE)`).
#[inline]
pub fn p_from_z(z: f64) -> f64 {
    if z.is_nan() {
        return f64::NAN;
    }
    if !z.is_finite() {
        return 0.0;
    }
    erfc_c(z.abs() * FRAC_1_SQRT_2)
}

/// Convert observed-scale heritability to liability scale (Lee et al. 2011, matching `ldsR::liability_h2`).
#[inline]
pub fn liability_h2(obs_h2: f64, pop_prev: f64, sample_prev: f64) -> f64 {
    let k = pop_prev;
    let p = sample_prev;
    let zv = dnorm(qnorm(k));
    obs_h2 * k * k * (1.0 - k) * (1.0 - k) / p / (1.0 - p) / (zv * zv)
}

/// Exact sample median of a slice (O(n); parallel sampled-bracket selection for large inputs).
pub fn median_f64(vals: &[f64]) -> f64 {
    median_by(vals.len(), |i| vals[i])
}

/// Exact serial median (select_nth) of an owned buffer.
fn median_select(mut v: Vec<f64>) -> f64 {
    let n = v.len();
    if n == 0 {
        return f64::NAN;
    }
    let mid = n / 2;
    let (_, hi_ref, _) = v.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    let hi = *hi_ref;
    if n % 2 == 1 {
        hi
    } else {
        let lo = v[..mid].iter().copied().fold(f64::NEG_INFINITY, f64::max);
        0.5 * (lo + hi)
    }
}

/// Exact median of `f(0..n)`: a strided sample brackets the median, one parallel pass counts the
/// values below the bracket and collects the (few %) values inside it, then a small `select_nth`
/// finishes. Falls back to a full serial selection if the bracket misses (never wrong, only slower).
fn median_by<F: Fn(usize) -> f64 + Sync>(n: usize, f: F) -> f64 {
    if n == 0 {
        return f64::NAN;
    }
    if n < (1 << 16) {
        return median_select((0..n).map(&f).collect());
    }
    const NS: usize = 8192;
    const HALF_WIN: usize = 256; // ~5.6 sigma of the sample median rank
    let stride = n / NS;
    let mut sample: Vec<f64> = (0..NS).map(|s| f(s * stride + stride / 2)).collect();
    if sample.iter().any(|v| v.is_nan()) {
        return median_select((0..n).map(&f).collect());
    }
    sample.sort_unstable_by(|a, b| a.total_cmp(b));
    let lo = sample[NS / 2 - HALF_WIN];
    let hi = sample[NS / 2 + HALF_WIN];
    let seps = chunk_seps(n);
    let parts: Vec<(usize, Vec<f64>)> = (0..seps.len() - 1)
        .into_par_iter()
        .map(|c| {
            let mut below = 0usize;
            let mut cand = Vec::new();
            for i in seps[c]..seps[c + 1] {
                let v = f(i);
                if v < lo {
                    below += 1;
                } else if v <= hi {
                    cand.push(v);
                }
            }
            (below, cand)
        })
        .collect();
    let below: usize = parts.iter().map(|p| p.0).sum();
    let ncand: usize = parts.iter().map(|p| p.1.len()).sum();
    let r_hi = n / 2;
    let r_lo = if n % 2 == 1 { r_hi } else { r_hi - 1 };
    if below > r_lo || r_hi >= below + ncand {
        return median_select((0..n).map(&f).collect());
    }
    let mut cand = Vec::with_capacity(ncand);
    for (_, c) in parts {
        cand.extend_from_slice(&c);
    }
    let k_hi = r_hi - below;
    let (_, h, _) = cand.select_nth_unstable_by(k_hi, |a, b| a.total_cmp(b));
    let hv = *h;
    if n % 2 == 1 {
        hv
    } else {
        let k_lo = r_lo - below;
        let lv = cand[..=k_lo.min(k_hi)]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let lv = if k_lo == k_hi { hv } else { lv };
        0.5 * (lv + hv)
    }
}

// =============================================================================
// Linear algebra solvers for small/medium dense P x P systems (P <= ~500)
// =============================================================================

/// Solve symmetric positive-definite `A x = b` via Cholesky `L L^T` (in-place on copy),
/// automatically falling back to Gaussian elimination with partial pivoting (`PA = LU`)
/// if `A` is indefinite or nearly singular (matching R's `solve()`).
pub fn solve_linear(a_in: &[f64], b_in: &[f64], p: usize) -> Result<Vec<f64>> {
    if p == 1 {
        let d = a_in[0];
        if d == 0.0 || !d.is_finite() {
            bail!("Singular 1x1 system");
        }
        return Ok(vec![b_in[0] / d]);
    }
    if p == 2 {
        let a00 = a_in[0];
        let a01 = a_in[1];
        let a10 = a_in[2];
        let a11 = a_in[3];
        let det = a00 * a11 - a01 * a10;
        if det.abs() > 1e-30 * (a00.abs() * a11.abs()).max(1e-300) {
            return Ok(vec![
                (a11 * b_in[0] - a01 * b_in[1]) / det,
                (-a10 * b_in[0] + a00 * b_in[1]) / det,
            ]);
        }
    }

    // Fast path: Cholesky L L^T (exploits symmetry of X^T X, ~2x faster than LU)
    if let Some(x) = solve_cholesky(a_in, b_in, p) {
        return Ok(x);
    }
    // Fallback: partial-pivoting LU (exact parity with LAPACK dgesv / R solve)
    solve_lu(a_in, b_in, p)
}

/// Cholesky solve in the vectorisable "outer product" (right-looking `U^T U`) form: every inner
/// loop is a contiguous axpy, so it runs at SIMD throughput instead of being bound by the latency
/// of a dot-product reduction chain (~5-10x faster for p = 50..300).
#[inline]
fn solve_cholesky(a_in: &[f64], b_in: &[f64], p: usize) -> Option<Vec<f64>> {
    // Same arithmetic (no FMA contraction) on every path; AVX-512 only widens the axpy loops.
    #[cfg(target_arch = "x86_64")]
    {
        if p >= 16 && detect_isa() != Isa::Scalar {
            return unsafe { solve_cholesky_avx512(a_in, b_in, p) };
        }
    }
    solve_cholesky_body(a_in, b_in, p)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn solve_cholesky_avx512(a_in: &[f64], b_in: &[f64], p: usize) -> Option<Vec<f64>> {
    solve_cholesky_body(a_in, b_in, p)
}

#[inline(always)]
fn solve_cholesky_body(a_in: &[f64], b_in: &[f64], p: usize) -> Option<Vec<f64>> {
    let mut a = a_in[..p * p].to_vec();
    for k in 0..p {
        let (head, tail) = a.split_at_mut((k + 1) * p);
        let rowk = &mut head[k * p..];
        let d = rowk[k];
        if d <= 0.0 || !d.is_finite() {
            return None;
        }
        let s = d.sqrt();
        rowk[k] = s;
        for v in &mut rowk[k + 1..] {
            *v /= s;
        }
        let rowk = &head[k * p..];
        for i in (k + 1)..p {
            let f = rowk[i];
            if f != 0.0 {
                let off = (i - k - 1) * p;
                let ri = &mut tail[off + i..off + p];
                for (x, &u) in ri.iter_mut().zip(&rowk[i..]) {
                    *x -= f * u;
                }
            }
        }
    }
    // U^T y = b (forward, row-oriented axpy), then U x = y (backward dot products)
    let mut x = b_in[..p].to_vec();
    for k in 0..p {
        let rowk = &a[k * p..(k + 1) * p];
        let yk = x[k] / rowk[k];
        x[k] = yk;
        if yk != 0.0 {
            for (xi, &u) in x[k + 1..].iter_mut().zip(&rowk[k + 1..]) {
                *xi -= u * yk;
            }
        }
    }
    for k in (0..p).rev() {
        let rowk = &a[k * p..(k + 1) * p];
        let mut sum = x[k];
        for (u, xv) in rowk[k + 1..].iter().zip(&x[k + 1..]) {
            sum -= u * xv;
        }
        x[k] = sum / rowk[k];
    }
    if x.iter().all(|v| v.is_finite()) {
        Some(x)
    } else {
        None
    }
}

fn solve_lu(a_in: &[f64], b_in: &[f64], p: usize) -> Result<Vec<f64>> {
    let mut a = a_in.to_vec();
    let mut b = b_in.to_vec();
    // Relative singularity threshold (R's solve() uses rcond < .Machine$double.eps).
    let scale = a.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let tiny = scale * (p as f64) * f64::EPSILON * 1e-3;
    for k in 0..p {
        // Partial pivoting
        let mut piv_row = k;
        let mut max_val = a[k * p + k].abs();
        for r in (k + 1)..p {
            let v = a[r * p + k].abs();
            if v > max_val {
                max_val = v;
                piv_row = r;
            }
        }
        if max_val <= tiny || !max_val.is_finite() {
            bail!("Singular {}x{} Gram matrix (pivot {} = 0)", p, p, k);
        }
        if piv_row != k {
            for c in k..p {
                a.swap(k * p + c, piv_row * p + c);
            }
            b.swap(k, piv_row);
        }
        let diag = a[k * p + k];
        for r in (k + 1)..p {
            let factor = a[r * p + k] / diag;
            a[r * p + k] = 0.0;
            for c in (k + 1)..p {
                a[r * p + c] -= factor * a[k * p + c];
            }
            b[r] -= factor * b[k];
        }
    }
    let mut x = vec![0.0f64; p];
    for r in (0..p).rev() {
        let mut sum = b[r];
        for c in (r + 1)..p {
            sum -= a[r * p + c] * x[c];
        }
        x[r] = sum / a[r * p + r];
    }
    Ok(x)
}

// =============================================================================
// Jackknife helpers
// =============================================================================

/// Compute evenly-spaced 0-based separators matching `floor(seq(0, n, length.out = n_blocks + 1))`.
pub fn get_separators(n: usize, n_blocks: usize) -> Vec<usize> {
    let mut s = Vec::with_capacity(n_blocks + 1);
    for k in 0..=n_blocks {
        let v = ((k as f64) * (n as f64) / (n_blocks as f64)).floor() as usize;
        s.push(v.min(n));
    }
    s[0] = 0;
    s[n_blocks] = n;
    s
}

/// Map masked step-1 separators back to full-data separators, matching `ldsR::update_separators`.
pub fn update_separators(step1_sep: &[usize], mask: &[bool]) -> Vec<usize> {
    // 1-based indices of TRUE positions, matching R `maplist <- seq(1:length(ii))[ii]`
    let mut maplist_1based = Vec::new();
    for (idx, &keep) in mask.iter().enumerate() {
        if keep {
            maplist_1based.push(idx + 1);
        }
    }
    let n_blocks = step1_sep.len() - 1;
    let mut out = Vec::with_capacity(step1_sep.len());
    out.push(0);
    for k in 1..n_blocks {
        let s_k = step1_sep[k];
        if s_k == 0 {
            out.push(0);
        } else {
            out.push(maplist_1based[s_k - 1]);
        }
    }
    out.push(mask.len());
    out
}

/// Compute `cov(pseudovalues) / n_blocks` (row-major `p x p`), matching R's `cov(pseudo) / n_blocks`.
pub fn jackknife_cov_from_pseudo(pseudo: &[f64], n_blocks: usize, p: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let nb_f = n_blocks as f64;
    let mut mean = vec![0.0f64; p];
    for b in 0..n_blocks {
        let row = &pseudo[b * p..(b + 1) * p];
        for j in 0..p {
            mean[j] += row[j];
        }
    }
    for j in 0..p {
        mean[j] /= nb_f;
    }

    let denom = ((n_blocks - 1) as f64) * nb_f;
    let mut cov = vec![0.0f64; p * p];
    let mut d = vec![0.0f64; p];
    for b in 0..n_blocks {
        let row = &pseudo[b * p..(b + 1) * p];
        for j in 0..p {
            d[j] = row[j] - mean[j];
        }
        for i in 0..p {
            let di = d[i];
            let ci = &mut cov[i * p + i..(i + 1) * p];
            for (c, &dj) in ci.iter_mut().zip(&d[i..]) {
                *c += di * dj;
            }
        }
    }
    let mut se = vec![0.0f64; p];
    for i in 0..p {
        for j in i..p {
            let v = cov[i * p + j] / denom;
            cov[i * p + j] = v;
            cov[j * p + i] = v;
        }
        se[i] = cov[i * p + i].max(0.0).sqrt();
    }
    (mean, cov, se)
}

#[inline]
pub fn delete_to_pseudo(delete_values: &[f64], est: &[f64], n_blocks: usize, p: usize) -> Vec<f64> {
    let nb = n_blocks as f64;
    let nb1 = (n_blocks - 1) as f64;
    let mut pseudo = vec![0.0f64; n_blocks * p];
    for b in 0..n_blocks {
        for j in 0..p {
            pseudo[b * p + j] = nb * est[j] - nb1 * delete_values[b * p + j];
        }
    }
    pseudo
}

// =============================================================================
// Weights
// =============================================================================

#[inline]
pub fn h2_weight_scalar(ld: f64, w_ld: f64, n: f64, m: f64, hsq: f64, intercept: f64) -> f64 {
    let hsq = hsq.clamp(0.0, 1.0);
    let ld = ld.max(1.0);
    let w_ld = w_ld.max(1.0);
    let c = hsq * n / m;
    let d = intercept + c * ld;
    1.0 / (2.0 * d * d * w_ld)
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn rg_weight_scalar(
    ld: f64,
    w_ld: f64,
    n1: f64,
    n2: f64,
    m: f64,
    h1: f64,
    h2: f64,
    rho_g: f64,
    int_gc: f64,
    int_h1: f64,
    int_h2: f64,
) -> f64 {
    let h1 = h1.clamp(0.0, 1.0);
    let h2 = h2.clamp(0.0, 1.0);
    let rho_g = rho_g.clamp(-1.0, 1.0);
    let ld = ld.max(1.0);
    let w_ld = w_ld.max(1.0);
    let a = (n1 * h1 * ld) / m + int_h1;
    let b = (n2 * h2 * ld) / m + int_h2;
    let c = ((n1 * n2).sqrt() * rho_g * ld) / m + int_gc;
    1.0 / ((a * b + c * c) * w_ld)
}

// =============================================================================
// Parallel helpers
// =============================================================================

/// Fixed (thread-count independent) chunk partition for streaming reductions.
#[inline]
fn chunk_seps(n: usize) -> Vec<usize> {
    let nch = (n / 4096).clamp(1, 256);
    get_separators(n, nch)
}

/// Map `f(start, end)` over the chunks of `seps` in parallel, returning per-chunk results in order.
#[inline]
fn par_ranges<T: Send, F: Fn(usize, usize) -> T + Sync + Send>(seps: &[usize], f: F) -> Vec<T> {
    (0..seps.len() - 1)
        .into_par_iter()
        .map(|c| f(seps[c], seps[c + 1]))
        .collect()
}

#[inline]
fn sum_arrays<const K: usize>(parts: &[[f64; K]]) -> [f64; K] {
    let mut t = [0.0f64; K];
    for p in parts {
        for k in 0..K {
            t[k] += p[k];
        }
    }
    t
}

#[derive(Clone, Copy)]
struct SyncPtr(*mut f64);
unsafe impl Send for SyncPtr {}
unsafe impl Sync for SyncPtr {}
impl SyncPtr {
    #[inline]
    fn get(self) -> *mut f64 {
        self.0
    }
}

#[inline]
fn round_up(x: usize, m: usize) -> usize {
    x.div_ceil(m) * m
}

// =============================================================================
// Register-blocked FMA micro-kernel: out[k*ldo + j] += sum_r a[r*lda + j] * b[r*ldb + k]
// for j in 0..16 and k in 0..NR (NR in {4, 8, 12}).
// =============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Isa {
    Scalar,
    #[cfg(target_arch = "x86_64")]
    Avx512,
}

fn detect_isa() -> Isa {
    static ISA: OnceLock<Isa> = OnceLock::new();
    *ISA.get_or_init(|| {
        if std::env::var_os("LDSR_NO_SIMD").is_some() {
            return Isa::Scalar;
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx512f") {
                return Isa::Avx512;
            }
        }
        Isa::Scalar
    })
}

#[cfg(target_arch = "x86_64")]
mod avx512 {
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx512f")]
    pub unsafe fn kern16<const NR: usize>(
        rows: usize,
        a: *const f64,
        lda: usize,
        b: *const f64,
        ldb: usize,
        out: *mut f64,
        ldo: usize,
    ) {
        let mut acc0 = [_mm512_setzero_pd(); NR];
        let mut acc1 = [_mm512_setzero_pd(); NR];
        let mut ar = a;
        let mut br = b;
        for _ in 0..rows {
            let a0 = _mm512_loadu_pd(ar);
            let a1 = _mm512_loadu_pd(ar.add(8));
            for k in 0..NR {
                let bk = _mm512_set1_pd(*br.add(k));
                acc0[k] = _mm512_fmadd_pd(a0, bk, acc0[k]);
                acc1[k] = _mm512_fmadd_pd(a1, bk, acc1[k]);
            }
            ar = ar.add(lda);
            br = br.add(ldb);
        }
        for k in 0..NR {
            let o = out.add(k * ldo);
            _mm512_storeu_pd(o, _mm512_add_pd(_mm512_loadu_pd(o), acc0[k]));
            _mm512_storeu_pd(o.add(8), _mm512_add_pd(_mm512_loadu_pd(o.add(8)), acc1[k]));
        }
    }
}

#[inline(always)]
unsafe fn kern16_scalar<const NR: usize>(
    rows: usize,
    a: *const f64,
    lda: usize,
    b: *const f64,
    ldb: usize,
    out: *mut f64,
    ldo: usize,
) {
    let mut acc = [[0.0f64; 16]; NR];
    for r in 0..rows {
        let ar = std::slice::from_raw_parts(a.add(r * lda), 16);
        let br = std::slice::from_raw_parts(b.add(r * ldb), NR);
        for k in 0..NR {
            let bk = br[k];
            for j in 0..16 {
                acc[k][j] += ar[j] * bk;
            }
        }
    }
    for k in 0..NR {
        let o = std::slice::from_raw_parts_mut(out.add(k * ldo), 16);
        for j in 0..16 {
            o[j] += acc[k][j];
        }
    }
}

/// Dispatch one 16 x `nr` output tile (`nr` in {4, 8, 12}).
///
/// # Safety
/// `a` must be readable for `rows` rows of 16 values (stride `lda`), `b` for `rows` rows of `nr`
/// values (stride `ldb`), and `out` writable for `nr` rows of 16 values (stride `ldo`).
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn kern16(isa: Isa, nr: usize, rows: usize, a: *const f64, lda: usize, b: *const f64, ldb: usize, out: *mut f64, ldo: usize) {
    match isa {
        #[cfg(target_arch = "x86_64")]
        Isa::Avx512 => match nr {
            12 => avx512::kern16::<12>(rows, a, lda, b, ldb, out, ldo),
            8 => avx512::kern16::<8>(rows, a, lda, b, ldb, out, ldo),
            4 => avx512::kern16::<4>(rows, a, lda, b, ldb, out, ldo),
            _ => unreachable!(),
        },
        Isa::Scalar => match nr {
            12 => kern16_scalar::<12>(rows, a, lda, b, ldb, out, ldo),
            8 => kern16_scalar::<8>(rows, a, lda, b, ldb, out, ldo),
            4 => kern16_scalar::<4>(rows, a, lda, b, ldb, out, ldo),
            _ => unreachable!(),
        },
    }
}

/// `out[k*ldo + j] += sum_r a[r*lda + j] * b[r*ldb + k]` for `j < m16` (multiple of 16) and
/// `k < n4` (multiple of 4), tiled into 16x12 / 16x8 / 16x4 micro-kernels.
///
/// # Safety
/// Same contract as [`kern16`] over the full `m16 x n4` extents.
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_tn(isa: Isa, rows: usize, m16: usize, n4: usize, a: *const f64, lda: usize, b: *const f64, ldb: usize, out: *mut f64, ldo: usize) {
    let mut j0 = 0;
    while j0 < m16 {
        let mut k0 = 0;
        while k0 < n4 {
            let nr = (n4 - k0).min(12);
            let nr = if nr >= 12 { 12 } else if nr >= 8 { 8 } else { 4 };
            kern16(isa, nr, rows, a.add(j0), lda, b.add(k0), ldb, out.add(k0 * ldo + j0), ldo);
            k0 += nr;
        }
        j0 += 16;
    }
}

/// Symmetric rank-`rows` update of the lower triangle (in `out[k][j]`, `k <= j` addressing):
/// `out[k*ldo + j] += sum_r u[r*ldu + j] * u[r*ldu + k]` for every `k <= j < pz`, computed with
/// 16x12 tiles that touch the triangle (`ldu >= max(round_up(pz,16), round_up(pz,12))`).
///
/// # Safety
/// `u` readable for `rows x ldu`, `out` writable for `ldu x ldu` (stride `ldo >= ldu`).
unsafe fn syrk_lower(isa: Isa, rows: usize, pz: usize, u: *const f64, ldu: usize, out: *mut f64, ldo: usize) {
    let mut j0 = 0;
    while j0 < pz {
        let mut k0 = 0;
        while k0 < pz && k0 <= j0 + 15 {
            kern16(isa, 12, rows, u.add(j0), ldu, u.add(k0), ldu, out.add(k0 * ldo + j0), ldo);
            k0 += 12;
        }
        j0 += 16;
    }
}

// =============================================================================
// Univariate LDSC (`ldsc_h2`) and Genetic Covariance (`gencov` / `ldsc_rg`)
// =============================================================================

#[derive(Debug, Clone)]
pub struct H2Result {
    pub h2: f64,
    pub h2_se: f64,
    pub int: f64,
    pub int_se: f64,
    pub mean_chi2: f64,
    pub lambda_gc: f64,
    #[allow(dead_code)]
    pub ratio: f64,
    #[allow(dead_code)]
    pub ratio_se: f64,
    pub lia_h2: Option<f64>,
    pub lia_se: Option<f64>,
    pub n_snps: usize,
    pub nbar: f64,
    /// `[n_blocks * 2]` row-major delete values `[int_del, slope_del]`.
    pub delete_values: Vec<f64>,
}

#[derive(Debug, Clone)]
pub struct RgResult {
    pub rg: f64,
    pub rg_se: f64,
    pub h2_trait1: f64,
    pub h2_trait1_se: f64,
    pub h2_trait2: f64,
    pub h2_trait2_se: f64,
    pub gcov: f64,
    pub gcov_se: f64,
    pub gcov_int: f64,
    pub gcov_int_se: f64,
    pub mean_z1z2: f64,
    pub z: f64,
    pub p: f64,
    pub n_snps: usize,
    /// Per-block rG delete values (`n_blocks`).
    pub rg_delete: Vec<f64>,
}

#[derive(Debug, Clone)]
pub struct H2DiffResult {
    pub h2_1: f64,
    pub h2_2: f64,
    pub diff: f64,
    pub diff_jackknife: f64,
    pub diff_se: f64,
    pub z: f64,
    pub p: f64,
    pub n_snps: usize,
    pub h1_blocks: Vec<f64>,
    pub h2_blocks: Vec<f64>,
}

#[derive(Debug, Clone)]
pub struct RgDiffResult {
    pub rg1: f64,
    pub rg2: f64,
    pub diff: f64,
    pub diff_jackknife: f64,
    pub diff_se: f64,
    pub z: f64,
    pub p: f64,
    pub n_snps: usize,
}

/// Output of the fused two-step univariate engine (shared by `ldsc_h2`, `gencov`, and
/// single-annotation `partition_h2`).
struct TwoStep {
    int: f64,
    int_se: f64,
    /// Step-2 slope on the `N / Nbar`-scaled regressor.
    slope: f64,
    /// `[n_blocks * 2]` combined delete values `[int_del, slope_del]`.
    delete_values: Vec<f64>,
    /// 2x2 jackknife covariance of `[int, slope]`.
    cov: Vec<f64>,
}

#[inline]
fn solve2(t: &[f64; 5]) -> Option<[f64; 2]> {
    let det = t[0] * t[2] - t[1] * t[1];
    if det == 0.0 || !det.is_finite() {
        return None;
    }
    Some([(t[2] * t[3] - t[1] * t[4]) / det, (-t[1] * t[3] + t[0] * t[4]) / det])
}

/// Fused, allocation-light two-step IRWLS + block jackknife, exactly following
/// `ldsR::univariate_ldsc` / `ldsR::gencov`:
/// - step 1 (SNPs with `keep(i)`): 2 IRWLS rounds of `[1, x]` WLS, weights re-evaluated at the
///   scaled regressor `x` (R quirk `ld_tot[, 2]`), then a 2-parameter block jackknife;
/// - step 2 (all SNPs, intercept fixed): 2 IRWLS rounds of the 1-parameter WLS with weights at the
///   raw LD score, then a 1-parameter jackknife on the mapped separators;
/// - combine the two jackknives (`combine_twostep_jknives`).
///
/// Every pass streams the inputs once in parallel (6 passes total), evaluating the weights on the
/// fly, so no per-SNP vectors are allocated.
#[allow(clippy::too_many_arguments)]
fn two_step_engine<FY, FX, FL, FK, FW>(
    n: usize,
    n_blocks: usize,
    m: f64,
    nbar: f64,
    y: FY,
    x: FX,
    raw_ld: FL,
    keep: FK,
    wfn: FW,
    init_param: f64,
    init_int: f64,
    label: &str,
) -> Result<TwoStep>
where
    FY: Fn(usize) -> f64 + Sync + Send,
    FX: Fn(usize) -> f64 + Sync + Send,
    FL: Fn(usize) -> f64 + Sync + Send,
    FK: Fn(usize) -> bool + Sync + Send,
    FW: Fn(usize, f64, f64, f64) -> f64 + Sync + Send,
{
    let seps = chunk_seps(n);
    // P1: initial weights; step-1 sums (masked) + step-2 round-0 sums (all) + mask counts.
    let p1: Vec<([f64; 5], [f64; 3], usize)> = par_ranges(&seps, |s, e| {
        let mut a = [0.0f64; 5];
        let mut b = [0.0f64; 3];
        let mut cnt = 0usize;
        for i in s..e {
            let iw = wfn(i, raw_ld(i), init_param, init_int);
            let xi = x(i);
            let yi = y(i);
            let iwx = iw * xi;
            b[0] += iwx * yi;
            b[1] += iwx;
            b[2] += iwx * xi;
            if keep(i) {
                cnt += 1;
                a[0] += iw;
                a[1] += iwx;
                a[2] += iwx * xi;
                a[3] += iw * yi;
                a[4] += iwx * yi;
            }
        }
        (a, b, cnt)
    });
    let counts: Vec<usize> = p1.iter().map(|t| t.2).collect();
    let n1: usize = counts.iter().sum();
    if n1 < n_blocks {
        bail!("Too few SNPs ({}) passing the two-step filter in {}", n1, label);
    }
    let s1: Vec<[f64; 5]> = p1.iter().map(|t| t.0).collect();
    let s2: Vec<[f64; 3]> = p1.iter().map(|t| t.1).collect();
    let tot1 = sum_arrays(&s1);
    let tot2 = sum_arrays(&s2);
    let sing = || anyhow::anyhow!("Singular 2x2 WLS system in {}", label);
    let est0 = solve2(&tot1).ok_or_else(sing)?;

    // P2: step-1 IRWLS round 1 (weights at scaled x).
    let (pa, ia) = (m * est0[1] / nbar, est0[0]);
    let p2: Vec<[f64; 5]> = par_ranges(&seps, |s, e| {
        let mut a = [0.0f64; 5];
        for i in s..e {
            if keep(i) {
                let xi = x(i);
                let yi = y(i);
                let w = wfn(i, xi, pa, ia);
                let wx = w * xi;
                a[0] += w;
                a[1] += wx;
                a[2] += wx * xi;
                a[3] += w * yi;
                a[4] += wx * yi;
            }
        }
        a
    });
    let est1 = solve2(&sum_arrays(&p2)).ok_or_else(sing)?;

    // Separators: step-1 blocks in masked coordinates map to original-index ranges sep2.
    let sep1 = get_separators(n1, n_blocks);
    let mut sep2 = vec![0usize; n_blocks + 1];
    sep2[n_blocks] = n;
    {
        // locate the original index of the r-th kept SNP (1-based r) via chunk prefix counts
        let mut chunk = 0usize;
        let mut before = 0usize;
        for k in 1..n_blocks {
            let r = sep1[k];
            if r == 0 {
                sep2[k] = 0;
                continue;
            }
            while before + counts[chunk] < r {
                before += counts[chunk];
                chunk += 1;
            }
            let mut need = r - before;
            let mut pos = seps[chunk];
            loop {
                if keep(pos) {
                    need -= 1;
                    if need == 0 {
                        break;
                    }
                }
                pos += 1;
            }
            sep2[k] = pos + 1;
        }
    }

    // P3: step-1 block jackknife (weights from est1, masked SNPs within sep2 ranges).
    let (pb, ib) = (m * est1[1] / nbar, est1[0]);
    let blk1: Vec<[f64; 5]> = par_ranges(&sep2, |s, e| {
        let mut a = [0.0f64; 5];
        for i in s..e {
            if keep(i) {
                let xi = x(i);
                let yi = y(i);
                let w = wfn(i, xi, pb, ib);
                let wx = w * xi;
                a[0] += w;
                a[1] += wx;
                a[2] += wx * xi;
                a[3] += w * yi;
                a[4] += wx * yi;
            }
        }
        a
    });
    let tot_b1 = sum_arrays(&blk1);
    let step1_est = solve2(&tot_b1).ok_or_else(sing)?;
    let mut del1 = vec![0.0f64; n_blocks * 2];
    for b in 0..n_blocks {
        let mut sub = [0.0f64; 5];
        for k in 0..5 {
            sub[k] = tot_b1[k] - blk1[b][k];
        }
        let d = solve2(&sub).ok_or_else(sing)?;
        del1[b * 2] = d[0];
        del1[b * 2 + 1] = d[1];
    }
    let pseudo1 = delete_to_pseudo(&del1, &step1_est, n_blocks, 2);
    let (_, _, se1) = jackknife_cov_from_pseudo(&pseudo1, n_blocks, 2);
    let step1_int = step1_est[0];
    let step1_int_se = se1[0];

    // Step 2, round 0 (initial weights): slope0 = sum iw x (y - int) / sum iw x^2.
    if tot2[2] == 0.0 || !tot2[2].is_finite() {
        bail!("Zero denominator in 1D LDSC step 2 ({})", label);
    }
    let c_val = tot2[1] / tot2[2];
    let slope0 = (tot2[0] - step1_int * tot2[1]) / tot2[2];

    // P4: step-2 round 1 (weights at raw ld with fixed intercept).
    let pc = m * slope0 / nbar;
    let p4: Vec<[f64; 2]> = par_ranges(&seps, |s, e| {
        let mut a = [0.0f64; 2];
        for i in s..e {
            let xi = x(i);
            let w = wfn(i, raw_ld(i), pc, step1_int);
            let wx = w * xi;
            a[0] += wx * xi;
            a[1] += wx * (y(i) - step1_int);
        }
        a
    });
    let t4 = sum_arrays(&p4);
    if t4[0] == 0.0 || !t4[0].is_finite() {
        bail!("Zero denominator in 1D LDSC step 2 ({})", label);
    }
    let slope1 = t4[1] / t4[0];

    // P5: step-2 block jackknife on sep2 (weights from slope1).
    let pd = m * slope1 / nbar;
    let blk2: Vec<[f64; 2]> = par_ranges(&sep2, |s, e| {
        let mut a = [0.0f64; 2];
        for i in s..e {
            let xi = x(i);
            let w = wfn(i, raw_ld(i), pd, step1_int);
            let wx = w * xi;
            a[0] += wx * xi;
            a[1] += wx * (y(i) - step1_int);
        }
        a
    });
    let t5 = sum_arrays(&blk2);
    if t5[0] == 0.0 || !t5[0].is_finite() {
        bail!("Zero denominator in 1D LDSC step 2 ({})", label);
    }
    let step2_est = t5[1] / t5[0];

    let est = [step1_int, step2_est];
    let mut delete_values = vec![0.0f64; n_blocks * 2];
    for b in 0..n_blocks {
        let d_int = del1[b * 2];
        let d_slope = (t5[1] - blk2[b][1]) / (t5[0] - blk2[b][0]);
        delete_values[b * 2] = d_int;
        delete_values[b * 2 + 1] = d_slope - c_val * (d_int - step1_int);
    }
    let pseudo = delete_to_pseudo(&delete_values, &est, n_blocks, 2);
    let (_, cov, _) = jackknife_cov_from_pseudo(&pseudo, n_blocks, 2);
    Ok(TwoStep {
        int: step1_int,
        int_se: step1_int_se,
        slope: step2_est,
        delete_values,
        cov,
    })
}

/// Univariate two-step LDSC on a precomputed response `y` (chi^2) — shared by `ldsc_h2_core`
/// (`y = z^2`) and single-annotation `partition_h2` (R's `ldscore()` with `n_annot == 1`).
#[allow(clippy::too_many_arguments)]
fn univariate_core<FY: Fn(usize) -> f64 + Sync + Send>(
    n_snp: usize,
    y: FY,
    ld: &[f64],
    w_ld: &[f64],
    n: &[f64],
    m: f64,
    n_blocks: usize,
    twostep: f64,
) -> Result<(TwoStep, f64, f64)> {
    if n_snp < n_blocks || n_blocks < 2 {
        bail!("Number of SNPs ({}) < n_blocks ({})", n_snp, n_blocks);
    }
    let seps = chunk_seps(n_snp);
    let p0: Vec<[f64; 3]> = par_ranges(&seps, |s, e| {
        let mut a = [0.0f64; 3];
        for i in s..e {
            a[0] += y(i);
            a[1] += ld[i] * n[i];
            a[2] += n[i];
        }
        a
    });
    let t0 = sum_arrays(&p0);
    let nf = n_snp as f64;
    let mean_y = t0[0] / nf;
    let mean_xn = t0[1] / nf;
    let nbar = t0[2] / nf;
    let hsq0 = m * (mean_y - 1.0) / mean_xn;
    let ts = two_step_engine(
        n_snp,
        n_blocks,
        m,
        nbar,
        &y,
        |i| n[i] * ld[i] / nbar,
        |i| ld[i],
        |i| y(i) < twostep,
        |i, l, hsq, int| h2_weight_scalar(l, w_ld[i], n[i], m, hsq, int),
        hsq0,
        1.0,
        "univariate LDSC",
    )?;
    Ok((ts, mean_y, nbar))
}

/// Core two-step univariate LD score regression (`ldsR::ldsc_h2`).
#[allow(clippy::too_many_arguments)]
pub fn ldsc_h2_core(
    z: &[f64],
    ld: &[f64],
    w_ld: &[f64],
    n: &[f64],
    m: f64,
    n_blocks: usize,
    pop_prev: Option<f64>,
    sample_prev: f64,
    twostep: f64,
) -> Result<H2Result> {
    let n_snp = z.len();
    if n_snp < n_blocks {
        bail!("Number of SNPs ({}) < n_blocks ({})", n_snp, n_blocks);
    }
    if ld.len() != n_snp || w_ld.len() != n_snp || n.len() != n_snp {
        bail!("ldsc_h2: input length mismatch");
    }
    let ychi = |i: usize| z[i] * z[i];
    let (core, median_y) = rayon::join(
        || univariate_core(n_snp, ychi, ld, w_ld, n, m, n_blocks, twostep),
        || median_by(n_snp, ychi),
    );
    let (ts, mean_y, nbar) = core?;

    let coef = ts.slope / nbar;
    let coef_var = ts.cov[3] / (nbar * nbar);
    let h2 = m * coef;
    let h2_se = (m * m * coef_var).max(0.0).sqrt();

    let lambda_gc = median_y / 0.4549;
    let (ratio, ratio_se) = if mean_y > 1.0 {
        ((ts.int - 1.0) / (mean_y - 1.0), ts.int_se / (mean_y - 1.0))
    } else {
        (f64::NAN, f64::NAN)
    };
    let (lia_h2, lia_se) = match pop_prev {
        Some(kp) => (
            Some(liability_h2(h2, kp, sample_prev)),
            Some(liability_h2(h2_se, kp, sample_prev)),
        ),
        None => (None, None),
    };

    Ok(H2Result {
        h2,
        h2_se,
        int: ts.int,
        int_se: ts.int_se,
        mean_chi2: mean_y,
        lambda_gc,
        ratio,
        ratio_se,
        lia_h2,
        lia_se,
        n_snps: n_snp,
        nbar,
        delete_values: ts.delete_values,
    })
}

/// Genetic covariance (`ldsR::gencov`) + rg ratio jackknife, given both univariate results.
#[allow(clippy::too_many_arguments)]
fn rg_from_h2(
    z1: &[f64],
    n1: &[f64],
    z2: &[f64],
    n2: &[f64],
    ld: &[f64],
    w_ld: &[f64],
    m: f64,
    n_blocks: usize,
    twostep: f64,
    res1: &H2Result,
    res2: &H2Result,
) -> Result<RgResult> {
    let n_snp = z1.len();
    let seps = chunk_seps(n_snp);
    let p0: Vec<[f64; 3]> = par_ranges(&seps, |s, e| {
        let mut a = [0.0f64; 3];
        for i in s..e {
            let ng = (n1[i] * n2[i]).sqrt();
            a[0] += z1[i] * z2[i];
            a[1] += ld[i] * ng;
            a[2] += ng;
        }
        a
    });
    let t0 = sum_arrays(&p0);
    let nf = n_snp as f64;
    let mean_z1z2 = t0[0] / nf;
    let mean_xn = t0[1] / nf;
    let nbar = t0[2] / nf;
    let rho_g0 = m * mean_z1z2 / mean_xn;
    let (h1, h2, i1, i2) = (res1.h2, res2.h2, res1.int, res2.int);

    let ts = two_step_engine(
        n_snp,
        n_blocks,
        m,
        nbar,
        |i| z1[i] * z2[i],
        |i| (n1[i] * n2[i]).sqrt() * ld[i] / nbar,
        |i| ld[i],
        |i| z1[i] * z1[i] < twostep && z2[i] * z2[i] < twostep,
        |i, l, rho, int| rg_weight_scalar(l, w_ld[i], n1[i], n2[i], m, h1, h2, rho, int, i1, i2),
        rho_g0,
        0.0,
        "gencov",
    )?;

    let gcov = m * ts.slope / nbar;
    let gcov_se = (m * m * ts.cov[3] / (nbar * nbar)).max(0.0).sqrt();

    let rg_ratio = gcov / (res1.h2 * res2.h2).sqrt();
    let nb = n_blocks as f64;
    let nb1 = (n_blocks - 1) as f64;
    let mut rg_delete = Vec::with_capacity(n_blocks);
    let mut pseudo_rg = Vec::with_capacity(n_blocks);
    for b in 0..n_blocks {
        let numer = ts.delete_values[b * 2 + 1] * m / nbar;
        let d1 = res1.delete_values[b * 2 + 1] * m / res1.nbar;
        let d2 = res2.delete_values[b * 2 + 1] * m / res2.nbar;
        let denom = (d1 * d2).sqrt();
        let del = numer / denom;
        rg_delete.push(del);
        pseudo_rg.push(nb * rg_ratio - nb1 * del);
    }
    let (_, _, se_rg) = jackknife_cov_from_pseudo(&pseudo_rg, n_blocks, 1);
    let rg_se = se_rg[0];
    let z = rg_ratio / rg_se;
    let p = p_from_z(z);

    Ok(RgResult {
        rg: rg_ratio,
        rg_se,
        h2_trait1: res1.h2,
        h2_trait1_se: res1.h2_se,
        h2_trait2: res2.h2,
        h2_trait2_se: res2.h2_se,
        gcov,
        gcov_se,
        gcov_int: ts.int,
        gcov_int_se: ts.int_se,
        mean_z1z2,
        z,
        p,
        n_snps: n_snp,
        rg_delete,
    })
}

/// Block jackknife test of `h2(trait 1) - h2(trait 2)` on a common SNP set (`ldsR::ldsc_h2_diff`).
#[allow(clippy::too_many_arguments)]
pub fn ldsc_h2_diff_core(
    z1: &[f64],
    n1: &[f64],
    z2: &[f64],
    n2: &[f64],
    ld: &[f64],
    w_ld: &[f64],
    m: f64,
    n_blocks: usize,
    pop_prev1: Option<f64>,
    sample_prev1: f64,
    pop_prev2: Option<f64>,
    sample_prev2: f64,
    twostep: f64,
) -> Result<H2DiffResult> {
    let n_snp = z1.len();
    if n_snp < n_blocks {
        bail!("Number of overlapping SNPs ({}) < n_blocks ({})", n_snp, n_blocks);
    }
    let (r1, r2) = rayon::join(
        || ldsc_h2_core(z1, ld, w_ld, n1, m, n_blocks, None, 0.5, twostep),
        || ldsc_h2_core(z2, ld, w_ld, n2, m, n_blocks, None, 0.5, twostep),
    );
    let res1 = r1?;
    let res2 = r2?;

    let mut h1_blocks: Vec<f64> = (0..n_blocks)
        .map(|b| res1.delete_values[b * 2 + 1] * m / res1.nbar)
        .collect();
    let mut h2_blocks: Vec<f64> = (0..n_blocks)
        .map(|b| res2.delete_values[b * 2 + 1] * m / res2.nbar)
        .collect();
    let mut h2_1 = res1.h2;
    let mut h2_2 = res2.h2;

    if let Some(k1) = pop_prev1 {
        for v in &mut h1_blocks {
            *v = liability_h2(*v, k1, sample_prev1);
        }
        h2_1 = liability_h2(h2_1, k1, sample_prev1);
    }
    if let Some(k2) = pop_prev2 {
        for v in &mut h2_blocks {
            *v = liability_h2(*v, k2, sample_prev2);
        }
        h2_2 = liability_h2(h2_2, k2, sample_prev2);
    }

    let diff = h2_1 - h2_2;
    let nb = n_blocks as f64;
    let nb1 = (n_blocks - 1) as f64;
    let pseudo: Vec<f64> = (0..n_blocks)
        .map(|b| nb * diff - nb1 * (h1_blocks[b] - h2_blocks[b]))
        .collect();
    let (mean_p, _, se_p) = jackknife_cov_from_pseudo(&pseudo, n_blocks, 1);
    let diff_jackknife = mean_p[0];
    let diff_se = se_p[0];
    let z = diff_jackknife / diff_se;
    let p = p_from_z(z);

    Ok(H2DiffResult {
        h2_1,
        h2_2,
        diff,
        diff_jackknife,
        diff_se,
        z,
        p,
        n_snps: n_snp,
        h1_blocks,
        h2_blocks,
    })
}

/// Block jackknife test of `rG(A, B) - rG(C, D)` on a common SNP set (`ldsR::ldsc_rg_diff`).
#[allow(clippy::too_many_arguments)]
pub fn ldsc_rg_diff_core(
    z_a: &[f64],
    n_a: &[f64],
    z_b: &[f64],
    n_b: &[f64],
    z_c: &[f64],
    n_c: &[f64],
    z_d: &[f64],
    n_d: &[f64],
    ld: &[f64],
    w_ld: &[f64],
    m: f64,
    n_blocks: usize,
    twostep: f64,
) -> Result<RgDiffResult> {
    let n_snp = z_a.len();
    if n_snp < n_blocks {
        bail!("Number of overlapping SNPs ({}) < n_blocks ({})", n_snp, n_blocks);
    }
    let (ab, cd) = rayon::join(
        || ldsc_rg_core(z_a, n_a, z_b, n_b, ld, w_ld, m, n_blocks, twostep),
        || ldsc_rg_core(z_c, n_c, z_d, n_d, ld, w_ld, m, n_blocks, twostep),
    );
    let ab = ab?;
    let cd = cd?;

    let diff = ab.rg - cd.rg;
    let nb = n_blocks as f64;
    let nb1 = (n_blocks - 1) as f64;
    let pseudo: Vec<f64> = (0..n_blocks)
        .map(|b| nb * diff - nb1 * (ab.rg_delete[b] - cd.rg_delete[b]))
        .collect();
    let (mean_p, _, se_p) = jackknife_cov_from_pseudo(&pseudo, n_blocks, 1);
    let diff_jackknife = mean_p[0];
    let diff_se = se_p[0];
    let z = diff_jackknife / diff_se;
    let p = p_from_z(z);

    Ok(RgDiffResult {
        rg1: ab.rg,
        rg2: cd.rg,
        diff,
        diff_jackknife,
        diff_se,
        z,
        p,
        n_snps: n_snp,
    })
}

/// Core genetic correlation (`ldsR::ldsc_rg`) on aligned traits `(z1, n1)` and `(z2, n2)`.
#[allow(clippy::too_many_arguments)]
pub fn ldsc_rg_core(
    z1: &[f64],
    n1: &[f64],
    z2: &[f64],
    n2: &[f64],
    ld: &[f64],
    w_ld: &[f64],
    m: f64,
    n_blocks: usize,
    twostep: f64,
) -> Result<RgResult> {
    let n_snp = z1.len();
    if n_snp < n_blocks {
        bail!("Number of overlapping SNPs ({}) < n_blocks ({})", n_snp, n_blocks);
    }
    if n1.len() != n_snp || z2.len() != n_snp || n2.len() != n_snp || ld.len() != n_snp || w_ld.len() != n_snp {
        bail!("ldsc_rg: input length mismatch");
    }
    let (r1, r2) = rayon::join(
        || ldsc_h2_core(z1, ld, w_ld, n1, m, n_blocks, None, 0.5, twostep),
        || ldsc_h2_core(z2, ld, w_ld, n2, m, n_blocks, None, 0.5, twostep),
    );
    let res1 = r1?;
    let res2 = r2?;
    rg_from_h2(z1, n1, z2, n2, ld, w_ld, m, n_blocks, twostep, &res1, &res2)
}

/// One trait-2 input for [`ldsc_rg_many_core`].
///
/// `idx1[i]` is the row of trait 1 (and of the trait-1-aligned `ld` / `w_ld`) that matches row `i`
/// of `z2` / `n2` in the merged order; `z2` must already be allele-aligned (sign-flipped) to trait 1.
#[derive(Debug, Clone, Copy)]
pub struct RgPair<'a> {
    pub idx1: &'a [u32],
    pub z2: &'a [f64],
    pub n2: &'a [f64],
}

/// Batched `ldsc_rg(trait1, c(t2, t3, ...))`: all pairs run in parallel against trait 1's arrays.
///
/// Matches calling [`ldsc_rg_core`] on each merged pair. Like R, trait 1's univariate h2 is
/// re-estimated on each pair's merged SNP set; it is computed only once for pairs whose `idx1`
/// are identical.
#[allow(clippy::too_many_arguments)]
pub fn ldsc_rg_many_core(
    z1: &[f64],
    n1: &[f64],
    ld: &[f64],
    w_ld: &[f64],
    pairs: &[RgPair],
    m: f64,
    n_blocks: usize,
    twostep: f64,
) -> Vec<Result<RgResult>> {
    // group pairs with identical trait-1 index sets
    let mut group_of = vec![usize::MAX; pairs.len()];
    let mut reps: Vec<usize> = Vec::new();
    for i in 0..pairs.len() {
        for (g, &r) in reps.iter().enumerate() {
            if pairs[r].idx1 == pairs[i].idx1 {
                group_of[i] = g;
                break;
            }
        }
        if group_of[i] == usize::MAX {
            group_of[i] = reps.len();
            reps.push(i);
        }
    }
    let gather = |idx: &[u32], src: &[f64]| -> Result<Vec<f64>> {
        let mut out = Vec::with_capacity(idx.len());
        for &j in idx {
            match src.get(j as usize) {
                Some(&v) => out.push(v),
                None => bail!("ldsc_rg_many: idx1 out of bounds ({} >= {})", j, src.len()),
            }
        }
        Ok(out)
    };
    // trait-1 gathers + h2 per group
    type G = Result<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, H2Result)>;
    let groups: Vec<G> = reps
        .par_iter()
        .map(|&r| -> G {
            let idx = pairs[r].idx1;
            if idx.len() < n_blocks {
                bail!("Number of overlapping SNPs ({}) < n_blocks ({})", idx.len(), n_blocks);
            }
            let z1g = gather(idx, z1)?;
            let n1g = gather(idx, n1)?;
            let ldg = gather(idx, ld)?;
            let wg = gather(idx, w_ld)?;
            let h = ldsc_h2_core(&z1g, &ldg, &wg, &n1g, m, n_blocks, None, 0.5, twostep)?;
            Ok((z1g, n1g, ldg, wg, h))
        })
        .collect();
    (0..pairs.len())
        .into_par_iter()
        .map(|i| -> Result<RgResult> {
            let pr = &pairs[i];
            let (z1g, n1g, ldg, wg, h1) = match &groups[group_of[i]] {
                Ok(g) => g,
                Err(e) => bail!("{e:#}"),
            };
            if pr.z2.len() != z1g.len() || pr.n2.len() != z1g.len() {
                bail!("ldsc_rg_many: pair {} length mismatch", i);
            }
            let h2 = ldsc_h2_core(pr.z2, ldg, wg, pr.n2, m, n_blocks, None, 0.5, twostep)?;
            rg_from_h2(z1g, n1g, pr.z2, pr.n2, ldg, wg, m, n_blocks, twostep, h1, &h2)
        })
        .collect()
}

// =============================================================================
// Partitioned Heritability (`partition_h2`) and `celltype_analysis`
// =============================================================================

#[derive(Debug, Clone)]
pub struct PartitionRow {
    pub annot: String,
    pub coef: f64,
    pub coef_se: f64,
    pub z: f64,
    pub tot: f64,
    pub tot_se: f64,
    pub n_snps: f64,
    /// Non-overlapping enrichment / M_prop (used in celltype_analysis)
    pub simple_enrich: f64,
    pub simple_m_prop: f64,
    /// Overlapping-annotation adjusted metrics (when `overlapping_annotations = true`)
    pub prop_snps: Option<f64>,
    pub prop_h2: Option<f64>,
    pub prop_h2_std_error: Option<f64>,
    pub enrich: Option<f64>,
    pub enrich_se: Option<f64>,
}

/// Storage of one LD-score column: `f64`, or `f32` (e.g. ldsR v2 `Float32` shards, read without
/// widening the whole column first).
#[derive(Debug, Clone, Copy)]
pub enum LdData<'a> {
    F64(&'a [f64]),
    F32(&'a [f32]),
}

/// One LD-score column as seen by the regression: row `i` of the regression is
/// `data[rows[i]]` (or `data[i]` when `rows` is `None`). Using `rows` lets callers skip
/// materialising gathered copies of every column — the regression streams straight from the
/// (mmap'd) reference panel.
#[derive(Debug, Clone, Copy)]
pub struct LdCol<'a> {
    pub data: LdData<'a>,
    pub rows: Option<&'a [u32]>,
}

impl<'a> LdCol<'a> {
    /// Plain contiguous `f64` column (row `i` = `data[i]`).
    #[inline]
    pub fn f64(data: &'a [f64]) -> Self {
        LdCol { data: LdData::F64(data), rows: None }
    }

    /// Number of regression rows.
    #[inline]
    pub fn len(&self) -> usize {
        match (self.rows, self.data) {
            (Some(r), _) => r.len(),
            (None, LdData::F64(d)) => d.len(),
            (None, LdData::F32(d)) => d.len(),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn check(&self) -> Result<()> {
        if let Some(r) = self.rows {
            let n = match self.data {
                LdData::F64(d) => d.len(),
                LdData::F32(d) => d.len(),
            };
            if r.iter().any(|&i| i as usize >= n) {
                bail!("LdCol row index out of bounds (data length {n})");
            }
        }
        Ok(())
    }

    /// Rows `[t0, t0 + tmp.len())` as a contiguous slice: borrowed directly for contiguous `f64`
    /// columns, otherwise gathered / widened into `tmp`.
    #[inline]
    fn tile<'s>(&'s self, t0: usize, tmp: &'s mut [f64]) -> &'s [f64] {
        let len = tmp.len();
        match (self.data, self.rows) {
            (LdData::F64(d), None) => &d[t0..t0 + len],
            (LdData::F64(d), Some(r)) => {
                for (o, &i) in tmp.iter_mut().zip(&r[t0..t0 + len]) {
                    *o = d[i as usize];
                }
                tmp
            }
            (LdData::F32(d), None) => {
                for (o, &v) in tmp.iter_mut().zip(&d[t0..t0 + len]) {
                    *o = v as f64;
                }
                tmp
            }
            (LdData::F32(d), Some(r)) => {
                for (o, &i) in tmp.iter_mut().zip(&r[t0..t0 + len]) {
                    *o = d[i as usize] as f64;
                }
                tmp
            }
        }
    }
}

/// Rows per streaming tile (keeps every per-thread tile resident in the private L2).
const TILE_ROWS: usize = 64;

/// Sum `x_tot[r] = sum_k cols[k][t0 + r]` (sequential over `k`, matching `rowSums` order).
#[inline]
fn tile_row_sums(cols: &[LdCol], t0: usize, xt: &mut [f64], tmp: &mut [f64]) {
    xt.fill(0.0);
    let tmp = &mut tmp[..xt.len()];
    for col in cols {
        let src = col.tile(t0, tmp);
        for (d, &s) in xt.iter_mut().zip(src) {
            *d += s;
        }
    }
}

/// Sub-blocks per jackknife block (fixed, so results do not depend on the thread count):
/// splitting the 200 blocks into ~800 work units keeps all cores busy until the end.
#[inline]
fn sub_blocks(n_blocks: usize) -> usize {
    (800 / n_blocks.max(1)).clamp(1, 8)
}

/// Run `work(scratch, row_start, row_end, acc)` over every (block, sub-block) unit in parallel,
/// each accumulating into a zeroed `len`-length buffer, and merge the sub-block partials of each
/// block deterministically (in sub-block order) into `out[b * len..(b + 1) * len]`.
fn blocked_accumulate<T, I, W>(sep: &[usize], n_sub: usize, len: usize, parallel: bool, init: I, work: W) -> Vec<f64>
where
    I: Fn() -> T + Sync + Send,
    W: Fn(&mut T, usize, usize, &mut [f64]) + Sync + Send,
{
    use std::sync::Mutex;
    let n_blocks = sep.len() - 1;
    let n_sub = n_sub.max(1);
    let mut out = vec![0.0f64; n_blocks * len];
    if !parallel {
        let mut sc = init();
        for b in 0..n_blocks {
            let acc = &mut out[b * len..(b + 1) * len];
            let (s, e) = (sep[b], sep[b + 1]);
            for k in 0..n_sub {
                let (r0, r1) = (s + (e - s) * k / n_sub, s + (e - s) * (k + 1) / n_sub);
                if n_sub == 1 {
                    work(&mut sc, r0, r1, acc);
                } else {
                    let mut part = vec![0.0f64; len];
                    work(&mut sc, r0, r1, &mut part);
                    for (a, p) in acc.iter_mut().zip(&part) {
                        *a += p;
                    }
                }
            }
        }
        return out;
    }
    let out_ptr = SyncPtr(out.as_mut_ptr());
    let pool: Mutex<Vec<Vec<f64>>> = Mutex::new(Vec::new());
    let pending: Vec<Mutex<Vec<(usize, Vec<f64>)>>> = (0..n_blocks).map(|_| Mutex::new(Vec::new())).collect();
    (0..n_blocks * n_sub).into_par_iter().for_each_init(init, |sc, unit| {
        let b = unit / n_sub;
        let k = unit % n_sub;
        let (s, e) = (sep[b], sep[b + 1]);
        let (r0, r1) = (s + (e - s) * k / n_sub, s + (e - s) * (k + 1) / n_sub);
        // SAFETY: block regions are disjoint; each block region is written exactly once (below).
        let dst = unsafe { std::slice::from_raw_parts_mut(out_ptr.get().add(b * len), len) };
        if n_sub == 1 {
            work(sc, r0, r1, dst);
            return;
        }
        let mut buf = pool.lock().unwrap().pop().unwrap_or_default();
        buf.clear();
        buf.resize(len, 0.0);
        work(sc, r0, r1, &mut buf);
        let ready = {
            let mut pend = pending[b].lock().unwrap();
            pend.push((k, buf));
            if pend.len() == n_sub {
                Some(std::mem::take(&mut *pend))
            } else {
                None
            }
        };
        if let Some(mut parts) = ready {
            parts.sort_by_key(|p| p.0);
            dst.copy_from_slice(&parts[0].1);
            for (_, p) in &parts[1..] {
                for (a, v) in dst.iter_mut().zip(p) {
                    *a += v;
                }
            }
            let mut pl = pool.lock().unwrap();
            for (_, p) in parts {
                pl.push(p);
            }
        }
    });
    out
}

/// Shared post-processing of a multi-annotation jackknife (`extract_jackknife` + `prop` +
/// `overlapping_annotations`). `full_est` / `delete_values` include the intercept at column 0.
#[allow(clippy::too_many_arguments)]
fn finish_partition(
    annot_names: &[String],
    m_vals: &[f64],
    m_tot: f64,
    nbar: f64,
    full_est: &[f64],
    delete_values: &[f64],
    n_blocks: usize,
    overlap_matrix: Option<&[f64]>,
    m_tot_overlap: Option<f64>,
) -> Vec<PartitionRow> {
    let n_annot = m_vals.len();
    let p = n_annot + 1;
    let inv_nbar = 1.0 / nbar;
    let pseudo = delete_to_pseudo(delete_values, full_est, n_blocks, p);
    let (_, jcov, _) = jackknife_cov_from_pseudo(&pseudo, n_blocks, p);

    let mut coef = vec![0.0f64; n_annot];
    let mut coef_se = vec![0.0f64; n_annot];
    let mut cat = vec![0.0f64; n_annot];
    let inv_nbar2 = inv_nbar * inv_nbar;
    for k in 0..n_annot {
        coef[k] = full_est[k + 1] * inv_nbar;
        let cv = jcov[(k + 1) * p + (k + 1)] * inv_nbar2;
        coef_se[k] = cv.max(0.0).sqrt();
        cat[k] = m_vals[k] * coef[k];
    }
    let tot: f64 = cat.iter().sum();
    let mut tot_cov = 0.0;
    for i in 0..n_annot {
        for j in 0..n_annot {
            tot_cov += jcov[(i + 1) * p + (j + 1)] * inv_nbar2 * m_vals[i] * m_vals[j];
        }
    }
    let tot_se = tot_cov.max(0.0).sqrt();

    let overlap_cols: Option<Vec<(f64, f64, f64, f64, f64)>> =
        if let (Some(ov), Some(m_tot_ov)) = (overlap_matrix, m_tot_overlap) {
            let ratio: Vec<f64> = cat.iter().map(|&c| c / tot).collect();
            let nb = n_blocks as f64;
            let nb1 = (n_blocks - 1) as f64;
            let mut pseudo_prop = vec![0.0f64; n_blocks * n_annot];
            let mut numers = vec![0.0f64; n_annot];
            for b in 0..n_blocks {
                let mut denom = 0.0;
                for k in 0..n_annot {
                    let v = delete_values[b * p + (k + 1)] * m_vals[k] * inv_nbar;
                    numers[k] = v;
                    denom += v;
                }
                for k in 0..n_annot {
                    pseudo_prop[b * n_annot + k] = nb * ratio[k] - nb1 * numers[k] / denom;
                }
            }
            let (_, prop_cov, _) = jackknife_cov_from_pseudo(&pseudo_prop, n_blocks, n_annot);

            let mut out_ov = Vec::with_capacity(n_annot);
            let mut row_i = vec![0.0f64; n_annot];
            let mut step1 = vec![0.0f64; n_annot];
            for i in 0..n_annot {
                for j in 0..n_annot {
                    row_i[j] = ov[i * n_annot + j] / m_vals[j];
                }
                let mut ph2 = 0.0;
                for j in 0..n_annot {
                    ph2 += row_i[j] * ratio[j];
                }
                step1.fill(0.0);
                for j in 0..n_annot {
                    let rj = row_i[j];
                    if rj != 0.0 {
                        for (s, &pc) in step1.iter_mut().zip(&prop_cov[j * n_annot..(j + 1) * n_annot]) {
                            *s += rj * pc;
                        }
                    }
                }
                let mut var_i = 0.0;
                for c in 0..n_annot {
                    var_i += step1[c] * row_i[c];
                }
                let ph2_se = var_i.max(0.0).sqrt();
                let prop_m = m_vals[i] / m_tot_ov;
                out_ov.push((prop_m, ph2, ph2_se, ph2 / prop_m, ph2_se / prop_m));
            }
            Some(out_ov)
        } else {
            None
        };

    let mut rows = Vec::with_capacity(n_annot);
    for k in 0..n_annot {
        let m_prop = m_vals[k] / m_tot;
        let simple_enrich = (cat[k] / m_vals[k]) / (tot / m_tot);
        let (prop_snps, prop_h2, prop_h2_std_error, enrich, enrich_se) = match &overlap_cols {
            Some(ov) => (Some(ov[k].0), Some(ov[k].1), Some(ov[k].2), Some(ov[k].3), Some(ov[k].4)),
            None => (None, None, None, None, None),
        };
        rows.push(PartitionRow {
            annot: annot_names[k].clone(),
            coef: coef[k],
            coef_se: coef_se[k],
            z: coef[k] / coef_se[k],
            tot,
            tot_se,
            n_snps: m_vals[k],
            simple_enrich,
            simple_m_prop: m_prop,
            prop_snps,
            prop_h2,
            prop_h2_std_error,
            enrich,
            enrich_se,
        });
    }
    rows
}

/// Core multi-annotation S-LDSC regression on column-major LD columns (`cols[k].len() == n_snp`).
///
/// Two streaming passes over the LD matrix (row sums for the initial `hsq`, then fused
/// gather + weight + scale + symmetric AVX-512 rank-k update into the 200 block Gram matrices),
/// then 201 Cholesky solves. With a single annotation, R's `ldscore()` switches to the two-step
/// univariate estimator, which is reproduced here.
#[allow(clippy::too_many_arguments)]
pub fn partition_h2_core(
    annot_names: &[String],
    ld_cols: &[&[f64]],
    m_vals: &[f64],
    y: &[f64],
    w_ld: &[f64],
    n: &[f64],
    n_blocks: usize,
    overlap_matrix: Option<&[f64]>,
    m_tot_overlap: Option<f64>,
    parallel_blocks: bool,
) -> Result<Vec<PartitionRow>> {
    let cols: Vec<LdCol> = ld_cols.iter().map(|c| LdCol::f64(c)).collect();
    partition_h2_impl(
        detect_isa(),
        annot_names,
        &cols,
        m_vals,
        y,
        w_ld,
        n,
        n_blocks,
        overlap_matrix,
        m_tot_overlap,
        parallel_blocks,
    )
}

/// [`partition_h2_core`] reading the LD columns through [`LdCol`] views (row-index maps and/or
/// `f32` storage), so callers can stream straight from the reference panel without gathering.
#[allow(clippy::too_many_arguments)]
pub fn partition_h2_core_cols(
    annot_names: &[String],
    ld_cols: &[LdCol],
    m_vals: &[f64],
    y: &[f64],
    w_ld: &[f64],
    n: &[f64],
    n_blocks: usize,
    overlap_matrix: Option<&[f64]>,
    m_tot_overlap: Option<f64>,
    parallel_blocks: bool,
) -> Result<Vec<PartitionRow>> {
    for c in ld_cols {
        c.check()?;
    }
    partition_h2_impl(
        detect_isa(),
        annot_names,
        ld_cols,
        m_vals,
        y,
        w_ld,
        n,
        n_blocks,
        overlap_matrix,
        m_tot_overlap,
        parallel_blocks,
    )
}

#[allow(clippy::too_many_arguments)]
fn partition_h2_impl(
    isa: Isa,
    annot_names: &[String],
    ld_cols: &[LdCol],
    m_vals: &[f64],
    y: &[f64],
    w_ld: &[f64],
    n: &[f64],
    n_blocks: usize,
    overlap_matrix: Option<&[f64]>,
    m_tot_overlap: Option<f64>,
    parallel_blocks: bool,
) -> Result<Vec<PartitionRow>> {
    let n_annot = ld_cols.len();
    if n_annot == 0 {
        bail!("partition_h2 requires at least 1 annotation");
    }
    let n_snp = y.len();
    if n_snp < n_blocks || n_blocks < 2 {
        bail!("Number of SNPs ({}) < n_blocks ({})", n_snp, n_blocks);
    }
    if m_vals.len() != n_annot || annot_names.len() != n_annot {
        bail!("partition_h2: {} annotations but {} M values / {} names", n_annot, m_vals.len(), annot_names.len());
    }
    if w_ld.len() != n_snp || n.len() != n_snp || ld_cols.iter().any(|c| c.len() != n_snp) {
        bail!("partition_h2: input length mismatch");
    }
    if let Some(ov) = overlap_matrix {
        if ov.len() != n_annot * n_annot {
            bail!("partition_h2: overlap matrix must be {}x{}", n_annot, n_annot);
        }
    }
    let m_tot: f64 = m_vals.iter().sum();

    if n_annot == 1 {
        // R: ldscore() -> univariate_ldsc() (two-step, twostep = 30) when n_annot == 1
        let owned: Vec<f64>;
        let col: &[f64] = match (ld_cols[0].data, ld_cols[0].rows) {
            (LdData::F64(d), None) => d,
            _ => {
                let mut v = vec![0.0f64; n_snp];
                let mut tmp = vec![0.0f64; n_snp];
                v.copy_from_slice(ld_cols[0].tile(0, &mut tmp));
                owned = v;
                &owned
            }
        };
        let (ts, _mean_y, nbar) = univariate_core(n_snp, |i| y[i], col, w_ld, n, m_tot, n_blocks, 30.0)?;
        let est = [ts.int, ts.slope];
        return Ok(finish_partition(
            annot_names,
            m_vals,
            m_tot,
            nbar,
            &est,
            &ts.delete_values,
            n_blocks,
            overlap_matrix,
            m_tot_overlap,
        ));
    }

    let sep = get_separators(n_snp, n_blocks);

    // Pass A: per-block sum(y), sum(x_tot * N), sum(N)
    let pass_a = |b: usize| -> [f64; 3] {
        let mut xt = [0.0f64; 256];
        let mut tmp = [0.0f64; 256];
        let mut acc = [0.0f64; 3];
        let mut t0 = sep[b];
        let e = sep[b + 1];
        while t0 < e {
            let tl = (e - t0).min(256);
            tile_row_sums(ld_cols, t0, &mut xt[..tl], &mut tmp);
            for r in 0..tl {
                let i = t0 + r;
                acc[0] += y[i];
                acc[1] += xt[r] * n[i];
                acc[2] += n[i];
            }
            t0 += tl;
        }
        acc
    };
    let pa: Vec<[f64; 3]> = if parallel_blocks {
        (0..n_blocks).into_par_iter().map(pass_a).collect()
    } else {
        (0..n_blocks).map(pass_a).collect()
    };
    let ta = sum_arrays(&pa);
    let nf = n_snp as f64;
    let mean_y = ta[0] / nf;
    let mean_xn = ta[1] / nf;
    let nbar = ta[2] / nf;
    let inv_nbar = 1.0 / nbar;
    let hsq0 = m_tot * (mean_y - 1.0) / mean_xn;

    // Pass B: fused gather + weights + scaling + symmetric rank-k update per (sub-)block.
    // U = sqrt(w) * [1, (N/Nbar) * ld_1..K, y]  (y as the last column yields X^T W y).
    let p = n_annot + 1;
    let pz = p + 1;
    let ldu = round_up(pz, 16).max(round_up(pz, 12));
    struct Scratch {
        u: Vec<f64>,
        xt: Vec<f64>,
        s: Vec<f64>,
        tmp: Vec<f64>,
    }
    // small p is DRAM-bound (whole blocks stream best); large p is FMA-bound (balance 800 units)
    let n_sub = if pz >= 96 { sub_blocks(n_blocks) } else { 1 };
    let blocks = blocked_accumulate(
        &sep,
        n_sub,
        ldu * ldu,
        parallel_blocks,
        || Scratch {
            u: vec![0.0f64; TILE_ROWS * ldu],
            xt: vec![0.0f64; TILE_ROWS],
            s: vec![0.0f64; TILE_ROWS],
            tmp: vec![0.0f64; TILE_ROWS],
        },
        |sc, r0, r1, g| {
            let mut t0 = r0;
            while t0 < r1 {
                let tl = (r1 - t0).min(TILE_ROWS);
                tile_row_sums(ld_cols, t0, &mut sc.xt[..tl], &mut sc.tmp);
                for r in 0..tl {
                    let i = t0 + r;
                    let sw = h2_weight_scalar(sc.xt[r], w_ld[i], n[i], m_tot, hsq0, 1.0).sqrt();
                    sc.s[r] = sw * n[i] * inv_nbar;
                    let row = &mut sc.u[r * ldu..r * ldu + ldu];
                    row[0] = sw;
                    row[p] = sw * y[i];
                }
                for (k, col) in ld_cols.iter().enumerate() {
                    let src = col.tile(t0, &mut sc.tmp[..tl]);
                    for r in 0..tl {
                        sc.u[r * ldu + 1 + k] = sc.s[r] * src[r];
                    }
                }
                unsafe { syrk_lower(isa, tl, pz, sc.u.as_ptr(), ldu, g.as_mut_ptr(), ldu) };
                t0 += tl;
            }
        },
    );

    // Lower-triangle store g[k*ldu + j] (k <= j) -> full p x p system.
    let gl = ldu * ldu;
    let mut full = vec![0.0f64; gl];
    for g in blocks.chunks_exact(gl) {
        for (f, &v) in full.iter_mut().zip(g) {
            *f += v;
        }
    }
    let assemble = |sub: &dyn Fn(usize) -> f64| -> (Vec<f64>, Vec<f64>) {
        let mut xtx = vec![0.0f64; p * p];
        let mut xy = vec![0.0f64; p];
        for k in 0..p {
            for j in k..p {
                let v = sub(k * ldu + j);
                xtx[k * p + j] = v;
                xtx[j * p + k] = v;
            }
            xy[k] = sub(k * ldu + p);
        }
        (xtx, xy)
    };
    let (fx, fy) = assemble(&|idx| full[idx]);
    let full_est = solve_linear(&fx, &fy, p)?;
    let solve_del = |b: usize| -> Result<Vec<f64>> {
        let g = &blocks[b * gl..(b + 1) * gl];
        let (sx, sy) = assemble(&|idx| full[idx] - g[idx]);
        solve_linear(&sx, &sy, p)
    };
    let del_rows: Vec<Vec<f64>> = if parallel_blocks {
        (0..n_blocks).into_par_iter().map(solve_del).collect::<Result<Vec<_>>>()?
    } else {
        (0..n_blocks).map(solve_del).collect::<Result<Vec<_>>>()?
    };
    let mut delete_values = vec![0.0f64; n_blocks * p];
    for b in 0..n_blocks {
        delete_values[b * p..(b + 1) * p].copy_from_slice(&del_rows[b]);
    }
    Ok(finish_partition(
        annot_names,
        m_vals,
        m_tot,
        nbar,
        &full_est,
        &delete_values,
        n_blocks,
        overlap_matrix,
        m_tot_overlap,
    ))
}

/// Fused single-sweep `celltype_analysis` (exact per-cell-type `ldsR::celltype_analysis` math).
///
/// For every cell type `c`, R fits `y ~ [1, base_1..K, ct_c]` with its own weights
/// `w_c = h2_weight(x_tot_base + x_c, ...)`. Because the weights differ per cell type nothing can
/// be shared at the solve level, but the expensive part — `B^T W_c B` over the baseline — is linear
/// in `w_c`. We therefore form, once per SNP, the upper-triangular product features
/// `F[r] = { z_j z_k : j <= k }` of `z = [1, (N/Nbar) base_1..K, y]` and compute, per jackknife block,
/// `Out[c, f] = sum_r w_c(r) F[r, f]` for ALL cell types with one register-blocked GEMM
/// (`F^T W`, n x C), plus a small GEMM `z^T (W o t)` for the cell-type column. The baseline matrix
/// is streamed from DRAM once per chunk of <= 72 cell types instead of once per cell type.
#[allow(clippy::too_many_arguments)]
pub fn celltype_analysis_core(
    covar_names: &[String],
    covar_cols: &[&[f64]],
    covar_m: &[f64],
    ct_names: &[String],
    ct_cols: &[&[f64]],
    ct_m: &[f64],
    y: &[f64],
    w_ld: &[f64],
    n: &[f64],
    n_blocks: usize,
    overlap_base: Option<&[f64]>,
    overlap_base_ct: Option<&[f64]>,
    ct_diag_overlap: Option<&[f64]>,
    m_tot_overlap: Option<f64>,
) -> Result<Vec<PartitionRow>> {
    let bc: Vec<LdCol> = covar_cols.iter().map(|c| LdCol::f64(c)).collect();
    let cc: Vec<LdCol> = ct_cols.iter().map(|c| LdCol::f64(c)).collect();
    celltype_impl(
        detect_isa(),
        covar_names,
        &bc,
        covar_m,
        ct_names,
        &cc,
        ct_m,
        y,
        w_ld,
        n,
        n_blocks,
        overlap_base,
        overlap_base_ct,
        ct_diag_overlap,
        m_tot_overlap,
        CT_CHUNK,
    )
}

/// [`celltype_analysis_core`] reading LD columns through [`LdCol`] views (row-index maps and/or
/// `f32` storage) instead of gathered `f64` copies.
#[allow(clippy::too_many_arguments)]
pub fn celltype_analysis_core_cols(
    covar_names: &[String],
    covar_cols: &[LdCol],
    covar_m: &[f64],
    ct_names: &[String],
    ct_cols: &[LdCol],
    ct_m: &[f64],
    y: &[f64],
    w_ld: &[f64],
    n: &[f64],
    n_blocks: usize,
    overlap_base: Option<&[f64]>,
    overlap_base_ct: Option<&[f64]>,
    ct_diag_overlap: Option<&[f64]>,
    m_tot_overlap: Option<f64>,
) -> Result<Vec<PartitionRow>> {
    for c in covar_cols.iter().chain(ct_cols) {
        c.check()?;
    }
    celltype_impl(
        detect_isa(),
        covar_names,
        covar_cols,
        covar_m,
        ct_names,
        ct_cols,
        ct_m,
        y,
        w_ld,
        n,
        n_blocks,
        overlap_base,
        overlap_base_ct,
        ct_diag_overlap,
        m_tot_overlap,
        CT_CHUNK,
    )
}

/// Max cell types per fused sweep (bounds the per-block accumulator memory to ~200 MB at K = 53).
const CT_CHUNK: usize = 72;

#[allow(clippy::too_many_arguments)]
fn celltype_impl(
    isa: Isa,
    covar_names: &[String],
    covar_cols: &[LdCol],
    covar_m: &[f64],
    ct_names: &[String],
    ct_cols: &[LdCol],
    ct_m: &[f64],
    y: &[f64],
    w_ld: &[f64],
    n: &[f64],
    n_blocks: usize,
    overlap_base: Option<&[f64]>,
    overlap_base_ct: Option<&[f64]>,
    ct_diag_overlap: Option<&[f64]>,
    m_tot_overlap: Option<f64>,
    ct_chunk: usize,
) -> Result<Vec<PartitionRow>> {
    let kb = covar_cols.len();
    let n_ct = ct_cols.len();
    let n_snp = y.len();
    if ct_names.len() != n_ct || ct_m.len() != n_ct || covar_m.len() != kb || covar_names.len() != kb {
        bail!("celltype_analysis: names / M lengths do not match the LD columns");
    }
    if n_ct == 0 {
        return Ok(Vec::new());
    }
    if n_snp < n_blocks || n_blocks < 2 {
        bail!("Number of SNPs ({}) < n_blocks ({})", n_snp, n_blocks);
    }
    if w_ld.len() != n_snp
        || n.len() != n_snp
        || covar_cols.iter().any(|c| c.len() != n_snp)
        || ct_cols.iter().any(|c| c.len() != n_snp)
    {
        bail!("celltype_analysis: input length mismatch");
    }
    let ov_parts = match (overlap_base, overlap_base_ct, ct_diag_overlap) {
        (Some(ob), Some(obc), Some(cd)) => {
            if ob.len() != kb * kb || obc.len() != kb * n_ct || cd.len() != n_ct {
                bail!("celltype_analysis: overlap matrix dimensions do not match");
            }
            Some((obc, cd))
        }
        _ => None,
    };

    if kb == 0 {
        // Each model has a single annotation -> R's univariate two-step path.
        return (0..n_ct)
            .map(|c| {
                let ov = ov_parts.map(|(_, cd)| vec![cd[c]]);
                let mut r = partition_h2_impl(
                    isa,
                    std::slice::from_ref(&ct_names[c]),
                    &ct_cols[c..c + 1],
                    &ct_m[c..c + 1],
                    y,
                    w_ld,
                    n,
                    n_blocks,
                    ov.as_deref(),
                    m_tot_overlap,
                    true,
                )?;
                Ok(r.pop().unwrap())
            })
            .collect();
    }

    let sep = get_separators(n_snp, n_blocks);

    // ---- Pre-pass (one sweep): x_tot_base, sum(y), sum(N), sum((x_tot_base + x_c) * N) per block
    let mut xb_tot = vec![0.0f64; n_snp];
    let pre: Vec<(f64, f64, Vec<f64>)> = {
        let mut slices: Vec<&mut [f64]> = Vec::with_capacity(n_blocks);
        let mut rest: &mut [f64] = &mut xb_tot;
        for b in 0..n_blocks {
            let (head, tail) = rest.split_at_mut(sep[b + 1] - sep[b]);
            slices.push(head);
            rest = tail;
        }
        slices
            .into_par_iter()
            .enumerate()
            .map(|(b, dst)| {
                let s = sep[b];
                let mut tmp = [0.0f64; 512];
                let mut sy = 0.0;
                let mut sn = 0.0;
                let mut sxn = vec![0.0f64; n_ct];
                let mut t = 0;
                while t < dst.len() {
                    let tl = (dst.len() - t).min(512);
                    let xt = &mut dst[t..t + tl];
                    tile_row_sums(covar_cols, s + t, xt, &mut tmp);
                    for r in 0..tl {
                        sy += y[s + t + r];
                        sn += n[s + t + r];
                    }
                    for (c, col) in ct_cols.iter().enumerate() {
                        let src = col.tile(s + t, &mut tmp[..tl]);
                        let mut a = 0.0;
                        for r in 0..tl {
                            a += (xt[r] + src[r]) * n[s + t + r];
                        }
                        sxn[c] += a;
                    }
                    t += tl;
                }
                (sy, sn, sxn)
            })
            .collect()
    };
    let nf = n_snp as f64;
    let mut sum_y = 0.0;
    let mut sum_n = 0.0;
    let mut sum_xn = vec![0.0f64; n_ct];
    for (sy, sn, sxn) in &pre {
        sum_y += sy;
        sum_n += sn;
        for c in 0..n_ct {
            sum_xn[c] += sxn[c];
        }
    }
    let mean_y = sum_y / nf;
    let nbar = sum_n / nf;
    let inv_nbar = 1.0 / nbar;
    let m_base_tot: f64 = covar_m.iter().sum();
    let mtot_c: Vec<f64> = ct_m.iter().map(|&mc| m_base_tot + mc).collect();
    let hsq_c: Vec<f64> = (0..n_ct)
        .map(|c| mtot_c[c] * (mean_y - 1.0) / (sum_xn[c] / nf))
        .collect();

    // ---- Feature layout: z = [1, a*base_1..K, y] (q entries); pairs j <= k in row-major
    // upper-triangle order, padded to a multiple of 16.
    let q = kb + 2;
    let qp = round_up(q, 16);
    let n_feat = q * (q + 1) / 2;
    let fp = round_up(n_feat, 16);
    let mut pos = vec![0usize; q * q];
    {
        let mut loc = 0;
        for j in 0..q {
            for k in j..q {
                pos[j * q + k] = loc;
                loc += 1;
            }
        }
    }
    let ll = fp + qp + 8; // per-cell-type accumulator: [F features | z^T(w t) | t^T w t | pad]
    let tt_idx = fp + qp;
    let p = kb + 2; // regression width [1, base_1..K, ct]

    let mut rows_out: Vec<PartitionRow> = Vec::with_capacity(n_ct);
    let ct_chunk = ct_chunk.max(4);
    let mut c_lo = 0;
    while c_lo < n_ct {
        let c_hi = (c_lo + ct_chunk).min(n_ct);
        let cc = c_hi - c_lo;
        let ccp = round_up(cc, 4);
        let blk_len = ccp * ll;

        struct Scratch {
            z: Vec<f64>,
            w: Vec<f64>,
            wt: Vec<f64>,
            f: Vec<f64>,
            a: Vec<f64>,
            col: Vec<f64>,
            tmp: Vec<f64>,
            xt: Vec<f64>,
        }
        let out = blocked_accumulate(
            &sep,
            sub_blocks(n_blocks),
            blk_len,
            true,
            || Scratch {
                z: vec![0.0f64; TILE_ROWS * qp],
                w: vec![0.0f64; TILE_ROWS * ccp],
                wt: vec![0.0f64; TILE_ROWS * ccp],
                f: vec![0.0f64; TILE_ROWS * fp],
                a: vec![0.0f64; TILE_ROWS],
                col: vec![0.0f64; TILE_ROWS],
                tmp: vec![0.0f64; TILE_ROWS],
                xt: vec![0.0f64; TILE_ROWS],
            },
            |sc, r0, r1, ob| {
                let mut tt = [0.0f64; 128];
                let mut tt_big;
                let tt: &mut [f64] = if ccp <= 128 {
                    &mut tt[..ccp]
                } else {
                    tt_big = vec![0.0f64; ccp];
                    &mut tt_big
                };
                let mut t0 = r0;
                while t0 < r1 {
                    let tl = (r1 - t0).min(TILE_ROWS);
                    // z tile (row-major, stride qp)
                    for r in 0..tl {
                        let i = t0 + r;
                        sc.a[r] = n[i] * inv_nbar;
                        sc.xt[r] = xb_tot[i];
                        sc.z[r * qp] = 1.0;
                        sc.z[r * qp + q - 1] = y[i];
                    }
                    for (k, col) in covar_cols.iter().enumerate() {
                        let src = col.tile(t0, &mut sc.tmp[..tl]);
                        for r in 0..tl {
                            sc.z[r * qp + 1 + k] = sc.a[r] * src[r];
                        }
                    }
                    // per-cell-type weights (exact R weights), w tile row-major (stride ccp)
                    for cl in 0..cc {
                        let c = c_lo + cl;
                        let src = ct_cols[c].tile(t0, &mut sc.tmp[..tl]);
                        let (mt, hs) = (mtot_c[c], hsq_c[c]);
                        for r in 0..tl {
                            let i = t0 + r;
                            sc.col[r] = h2_weight_scalar(sc.xt[r] + src[r], w_ld[i], n[i], mt, hs, 1.0);
                        }
                        let mut acc_tt = 0.0;
                        for r in 0..tl {
                            let wv = sc.col[r];
                            let t = sc.a[r] * src[r];
                            let wt = wv * t;
                            sc.w[r * ccp + cl] = wv;
                            sc.wt[r * ccp + cl] = wt;
                            acc_tt += wt * t;
                        }
                        tt[cl] += acc_tt;
                    }
                    // feature tile F[r][f] = z_j z_k (upper triangle, row-major runs)
                    for r in 0..tl {
                        let zr = &sc.z[r * qp..r * qp + q];
                        let fr_row = &mut sc.f[r * fp..r * fp + fp];
                        let mut loc = 0;
                        for j in 0..q {
                            let zj = zr[j];
                            let len = q - j;
                            for (d, &zk) in fr_row[loc..loc + len].iter_mut().zip(&zr[j..q]) {
                                *d = zj * zk;
                            }
                            loc += len;
                        }
                    }
                    unsafe {
                        gemm_tn(isa, tl, fp, ccp, sc.f.as_ptr(), fp, sc.w.as_ptr(), ccp, ob.as_mut_ptr(), ll);
                        gemm_tn(isa, tl, qp, ccp, sc.z.as_ptr(), qp, sc.wt.as_ptr(), ccp, ob.as_mut_ptr().add(fp), ll);
                    }
                    t0 += tl;
                }
                for cl in 0..cc {
                    ob[cl * ll + tt_idx] += tt[cl];
                }
            },
        );

        // ---- Solve: per cell type totals, full + leave-one-block-out systems
        let totals: Vec<Vec<f64>> = (0..cc)
            .into_par_iter()
            .map(|cl| {
                let mut t = vec![0.0f64; ll];
                for b in 0..n_blocks {
                    let src = &out[b * blk_len + cl * ll..b * blk_len + (cl + 1) * ll];
                    for (d, &s) in t.iter_mut().zip(src) {
                        *d += s;
                    }
                }
                t
            })
            .collect();
        let assemble = |v: &dyn Fn(usize) -> f64| -> (Vec<f64>, Vec<f64>) {
            let mut xtx = vec![0.0f64; p * p];
            let mut xy = vec![0.0f64; p];
            for j in 0..=kb {
                for k in j..=kb {
                    let val = v(pos[j * q + k]);
                    xtx[j * p + k] = val;
                    xtx[k * p + j] = val;
                }
                let val = v(fp + j);
                xtx[j * p + kb + 1] = val;
                xtx[(kb + 1) * p + j] = val;
                xy[j] = v(pos[j * q + q - 1]);
            }
            xtx[(kb + 1) * p + kb + 1] = v(tt_idx);
            xy[kb + 1] = v(fp + kb + 1);
            (xtx, xy)
        };
        let n_sys = cc * (n_blocks + 1);
        let sols: Vec<Vec<f64>> = (0..n_sys)
            .into_par_iter()
            .map(|sid| -> Result<Vec<f64>> {
                let cl = sid / (n_blocks + 1);
                let b = sid % (n_blocks + 1);
                let tot = &totals[cl];
                let (xtx, xy) = if b == 0 {
                    assemble(&|i| tot[i])
                } else {
                    let blk = &out[(b - 1) * blk_len + cl * ll..];
                    assemble(&|i| tot[i] - blk[i])
                };
                solve_linear(&xtx, &xy, p).map_err(|e| anyhow::anyhow!("cell type '{}': {e:#}", ct_names[c_lo + cl]))
            })
            .collect::<Result<Vec<_>>>()?;
        drop(out);

        // ---- Per cell type jackknife (only the cell-type row is reported, as in R)
        let chunk_rows: Vec<PartitionRow> = (0..cc)
            .into_par_iter()
            .map(|cl| {
                let c = c_lo + cl;
                let base = cl * (n_blocks + 1);
                let full_est = &sols[base];
                let mut del = vec![0.0f64; n_blocks * p];
                for b in 0..n_blocks {
                    del[b * p..(b + 1) * p].copy_from_slice(&sols[base + 1 + b]);
                }
                let n_annot = kb + 1;
                let mut mv = Vec::with_capacity(n_annot);
                mv.extend_from_slice(covar_m);
                mv.push(ct_m[c]);
                let m_tot = mtot_c[c];
                let pseudo = delete_to_pseudo(&del, full_est, n_blocks, p);
                let (_, jcov, _) = jackknife_cov_from_pseudo(&pseudo, n_blocks, p);
                let inv_nbar2 = inv_nbar * inv_nbar;
                let coef = full_est[p - 1] * inv_nbar;
                let coef_se = (jcov[(p - 1) * p + (p - 1)] * inv_nbar2).max(0.0).sqrt();
                let cat: Vec<f64> = (0..n_annot).map(|k| mv[k] * (full_est[k + 1] * inv_nbar)).collect();
                let tot: f64 = cat.iter().sum();
                let mut tot_cov = 0.0;
                for i in 0..n_annot {
                    for j in 0..n_annot {
                        tot_cov += jcov[(i + 1) * p + (j + 1)] * inv_nbar2 * mv[i] * mv[j];
                    }
                }
                let tot_se = tot_cov.max(0.0).sqrt();
                let simple_enrich = (cat[kb] / mv[kb]) / (tot / m_tot);
                let simple_m_prop = mv[kb] / m_tot;
                let ov = match (ov_parts, m_tot_overlap) {
                    (Some((obc, cd)), Some(m_tot_ov)) => {
                        let nb = n_blocks as f64;
                        let nb1 = (n_blocks - 1) as f64;
                        let ratio: Vec<f64> = cat.iter().map(|&v| v / tot).collect();
                        let row: Vec<f64> = (0..n_annot)
                            .map(|j| if j < kb { obc[j * n_ct + c] / mv[j] } else { cd[c] / mv[kb] })
                            .collect();
                        let ph2: f64 = row.iter().zip(&ratio).map(|(a, b)| a * b).sum();
                        // var(row . prop) via the projected pseudo-values (== row^T cov(prop) row)
                        let mut proj = vec![0.0f64; n_blocks];
                        let mut numers = vec![0.0f64; n_annot];
                        for b in 0..n_blocks {
                            let mut denom = 0.0;
                            for k in 0..n_annot {
                                let v = del[b * p + k + 1] * mv[k] * inv_nbar;
                                numers[k] = v;
                                denom += v;
                            }
                            let mut s = 0.0;
                            for k in 0..n_annot {
                                s += row[k] * (nb * ratio[k] - nb1 * numers[k] / denom);
                            }
                            proj[b] = s;
                        }
                        let (_, _, se) = jackknife_cov_from_pseudo(&proj, n_blocks, 1);
                        let ph2_se = se[0];
                        let prop_m = mv[kb] / m_tot_ov;
                        Some((prop_m, ph2, ph2_se, ph2 / prop_m, ph2_se / prop_m))
                    }
                    _ => None,
                };
                PartitionRow {
                    annot: ct_names[c].clone(),
                    coef,
                    coef_se,
                    z: coef / coef_se,
                    tot,
                    tot_se,
                    n_snps: ct_m[c],
                    simple_enrich,
                    simple_m_prop,
                    prop_snps: ov.map(|o| o.0),
                    prop_h2: ov.map(|o| o.1),
                    prop_h2_std_error: ov.map(|o| o.2),
                    enrich: ov.map(|o| o.3),
                    enrich_se: ov.map(|o| o.4),
                }
            })
            .collect();
        rows_out.extend(chunk_rows);
        c_lo = c_hi;
    }
    Ok(rows_out)
}

// =============================================================================
// Overlap matrices (binary bitsets via popcnt; mixed binary / dense non-binary columns)
// =============================================================================

/// Words per parallel chunk (1024 words = 65,536 SNPs; 53 annotations x 8 KiB stay L2-resident).
const OV_CHUNK_WORDS: usize = 1024;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vpopcntdq")]
unsafe fn popcnt_and_avx512(a: &[u64], b: &[u64]) -> u64 {
    use std::arch::x86_64::*;
    let n = a.len().min(b.len());
    let mut acc0 = _mm512_setzero_si512();
    let mut acc1 = _mm512_setzero_si512();
    let mut i = 0;
    while i + 16 <= n {
        let a0 = _mm512_loadu_si512(a.as_ptr().add(i) as *const _);
        let b0 = _mm512_loadu_si512(b.as_ptr().add(i) as *const _);
        let a1 = _mm512_loadu_si512(a.as_ptr().add(i + 8) as *const _);
        let b1 = _mm512_loadu_si512(b.as_ptr().add(i + 8) as *const _);
        acc0 = _mm512_add_epi64(acc0, _mm512_popcnt_epi64(_mm512_and_si512(a0, b0)));
        acc1 = _mm512_add_epi64(acc1, _mm512_popcnt_epi64(_mm512_and_si512(a1, b1)));
        i += 16;
    }
    let mut s = _mm512_reduce_add_epi64(_mm512_add_epi64(acc0, acc1)) as u64;
    while i < n {
        s += (a[i] & b[i]).count_ones() as u64;
        i += 1;
    }
    s
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "popcnt")]
unsafe fn popcnt_and_hw(a: &[u64], b: &[u64]) -> u64 {
    a.iter().zip(b).map(|(&x, &y)| (x & y).count_ones() as u64).sum()
}

fn popcnt_and_portable(a: &[u64], b: &[u64]) -> u64 {
    a.iter().zip(b).map(|(&x, &y)| (x & y).count_ones() as u64).sum()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PopIsa {
    Portable,
    #[cfg(target_arch = "x86_64")]
    Hw,
    #[cfg(target_arch = "x86_64")]
    Avx512,
}

fn detect_pop_isa() -> PopIsa {
    static P: OnceLock<PopIsa> = OnceLock::new();
    *P.get_or_init(|| {
        if std::env::var_os("LDSR_NO_SIMD").is_some() {
            return PopIsa::Portable;
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx512vpopcntdq") && std::arch::is_x86_feature_detected!("avx512f") {
                return PopIsa::Avx512;
            }
            if std::arch::is_x86_feature_detected!("popcnt") {
                return PopIsa::Hw;
            }
        }
        PopIsa::Portable
    })
}

#[inline]
fn popcnt_and(isa: PopIsa, a: &[u64], b: &[u64]) -> u64 {
    match isa {
        #[cfg(target_arch = "x86_64")]
        PopIsa::Avx512 => unsafe { popcnt_and_avx512(a, b) },
        #[cfg(target_arch = "x86_64")]
        PopIsa::Hw => unsafe { popcnt_and_hw(a, b) },
        PopIsa::Portable => popcnt_and_portable(a, b),
    }
}

/// Fast parallel bitset overlap matrix `A^T A` (`n_annots x n_annots`, row-major) using hardware
/// `popcnt` (each annotation is stored as `n_words` `u64` words over the common SNPs).
///
/// Word-chunked (L2-resident) so each bitset is streamed once; pairs are reduced in a fixed order.
pub fn overlap_matrix_from_bitsets(bitsets: &[&[u64]]) -> Vec<f64> {
    let k = bitsets.len();
    if k == 0 {
        return Vec::new();
    }
    let isa = detect_pop_isa();
    let n_words = bitsets.iter().map(|b| b.len()).max().unwrap_or(0);
    let n_pairs = k * (k + 1) / 2;
    let n_chunks = n_words.div_ceil(OV_CHUNK_WORDS).max(1);
    let parts: Vec<Vec<u64>> = (0..n_chunks)
        .into_par_iter()
        .map(|ch| {
            let w0 = ch * OV_CHUNK_WORDS;
            let w1 = (w0 + OV_CHUNK_WORDS).min(n_words);
            let sl = |i: usize| -> &[u64] {
                let b = bitsets[i];
                &b[w0.min(b.len())..w1.min(b.len())]
            };
            let mut cnt = Vec::with_capacity(n_pairs);
            for i in 0..k {
                let a = sl(i);
                for j in i..k {
                    cnt.push(popcnt_and(isa, a, sl(j)));
                }
            }
            cnt
        })
        .collect();
    let mut tot = vec![0u64; n_pairs];
    for pv in &parts {
        for (t, &v) in tot.iter_mut().zip(pv) {
            *t += v;
        }
    }
    let mut mat = vec![0.0f64; k * k];
    let mut idx = 0;
    for i in 0..k {
        for j in i..k {
            let v = tot[idx] as f64;
            mat[i * k + j] = v;
            mat[j * k + i] = v;
            idx += 1;
        }
    }
    mat
}

/// One annotation column over the common SNPs: a binary bitset (`ceil(n_common / 64)` words,
/// trailing bits zero) or dense non-binary values (e.g. integer counts `0..88`).
#[derive(Debug, Clone, Copy)]
pub enum AnnotColRef<'a> {
    Bits(&'a [u64]),
    Dense(&'a [f64]),
}

/// Rows per parallel chunk for dense / mixed overlap products (multiple of 64).
const OV_DENSE_CHUNK_ROWS: usize = 32_768;
const OV_TILE_ROWS: usize = 256;

/// Expand rows `[r0, r0 + tl)` of `col` into column `j` of the row-major tile `t` (stride `ld`).
#[inline]
fn expand_col_into(col: &AnnotColRef, r0: usize, tl: usize, t: &mut [f64], ld: usize, j: usize) {
    match col {
        AnnotColRef::Dense(d) => {
            for (r, &v) in d[r0..r0 + tl].iter().enumerate() {
                t[r * ld + j] = v;
            }
        }
        AnnotColRef::Bits(b) => {
            // r0 is a multiple of 64 and tl a multiple of 64 except at the very end
            let w0 = r0 / 64;
            let nw = tl.div_ceil(64);
            for wl in 0..nw {
                let word = b.get(w0 + wl).copied().unwrap_or(0);
                let rmax = (tl - wl * 64).min(64);
                for bit in 0..rmax {
                    t[(wl * 64 + bit) * ld + j] = ((word >> bit) & 1) as f64;
                }
            }
        }
    }
}

/// `out[j * nd + d] = sum_i a_j(i) * dense_d(i)` for every column `a_j` (binary or dense) and every
/// dense column `dense_d`, as chunked register-blocked GEMMs over expanded 0/1 + value tiles.
/// Exact for integer-valued annotations (all partial sums are integers < 2^53).
fn mixed_dense_products(a: &[AnnotColRef], dense: &[&[f64]], n_common: usize) -> Vec<f64> {
    let (ka, nd) = (a.len(), dense.len());
    if ka == 0 || nd == 0 || n_common == 0 {
        return vec![0.0; ka * nd];
    }
    let isa = detect_isa();
    let lda = round_up(ka, 16);
    let ldb = round_up(nd, 4);
    let n_chunks = n_common.div_ceil(OV_DENSE_CHUNK_ROWS);
    let parts: Vec<Vec<f64>> = (0..n_chunks)
        .into_par_iter()
        .map(|ch| {
            let c0 = ch * OV_DENSE_CHUNK_ROWS;
            let c1 = (c0 + OV_DENSE_CHUNK_ROWS).min(n_common);
            let mut ta = vec![0.0f64; OV_TILE_ROWS * lda];
            let mut tb = vec![0.0f64; OV_TILE_ROWS * ldb];
            let mut acc = vec![0.0f64; ldb * lda];
            let mut r0 = c0;
            while r0 < c1 {
                let tl = (c1 - r0).min(OV_TILE_ROWS);
                for (j, col) in a.iter().enumerate() {
                    expand_col_into(col, r0, tl, &mut ta, lda, j);
                }
                for (d, col) in dense.iter().enumerate() {
                    for (r, &v) in col[r0..r0 + tl].iter().enumerate() {
                        tb[r * ldb + d] = v;
                    }
                }
                unsafe { gemm_tn(isa, tl, lda, ldb, ta.as_ptr(), lda, tb.as_ptr(), ldb, acc.as_mut_ptr(), lda) };
                r0 += tl;
            }
            acc
        })
        .collect();
    let mut tot = vec![0.0f64; ldb * lda];
    for pv in &parts {
        for (t, &v) in tot.iter_mut().zip(pv) {
            *t += v;
        }
    }
    let mut out = vec![0.0f64; ka * nd];
    for j in 0..ka {
        for d in 0..nd {
            out[j * nd + d] = tot[d * lda + j];
        }
    }
    out
}

/// Popcount overlaps for all `(i, j)` bit-column pairs (chunked over words, fixed reduction order).
fn bit_pair_counts(a: &[&[u64]], b: &[&[u64]], pairs: &[(usize, usize)]) -> Vec<f64> {
    let isa = detect_pop_isa();
    let n_words = a.iter().chain(b).map(|s| s.len()).max().unwrap_or(0);
    let n_chunks = n_words.div_ceil(OV_CHUNK_WORDS).max(1);
    let parts: Vec<Vec<u64>> = (0..n_chunks)
        .into_par_iter()
        .map(|ch| {
            let w0 = ch * OV_CHUNK_WORDS;
            let w1 = (w0 + OV_CHUNK_WORDS).min(n_words);
            let sl = |s: &'_ [u64]| -> std::ops::Range<usize> { w0.min(s.len())..w1.min(s.len()) };
            pairs
                .iter()
                .map(|&(i, j)| popcnt_and(isa, &a[i][sl(a[i])], &b[j][sl(b[j])]))
                .collect()
        })
        .collect();
    let mut tot = vec![0u64; pairs.len()];
    for pv in &parts {
        for (t, &v) in tot.iter_mut().zip(pv) {
            *t += v;
        }
    }
    tot.into_iter().map(|v| v as f64).collect()
}

/// Overlap matrix `A^T A` (`k x k`, row-major) for any mix of binary bitsets and dense non-binary
/// columns over `n_common` SNPs (exact for integer-valued annotations, e.g. counts `0..88`).
pub fn overlap_matrix_mixed(cols: &[AnnotColRef], n_common: usize) -> Vec<f64> {
    let k = cols.len();
    if k == 0 {
        return Vec::new();
    }
    let bit_idx: Vec<usize> = (0..k).filter(|&i| matches!(cols[i], AnnotColRef::Bits(_))).collect();
    let dense_idx: Vec<usize> = (0..k).filter(|&i| matches!(cols[i], AnnotColRef::Dense(_))).collect();
    let bits: Vec<&[u64]> = bit_idx
        .iter()
        .map(|&i| match cols[i] {
            AnnotColRef::Bits(b) => b,
            AnnotColRef::Dense(_) => unreachable!(),
        })
        .collect();
    let mut mat = vec![0.0f64; k * k];
    if !bits.is_empty() {
        let sub = overlap_matrix_from_bitsets(&bits);
        let kb = bits.len();
        for (a, &i) in bit_idx.iter().enumerate() {
            for (b, &j) in bit_idx.iter().enumerate() {
                mat[i * k + j] = sub[a * kb + b];
            }
        }
    }
    if !dense_idx.is_empty() {
        let dense: Vec<&[f64]> = dense_idx
            .iter()
            .map(|&i| match cols[i] {
                AnnotColRef::Dense(d) => &d[..n_common],
                AnnotColRef::Bits(_) => unreachable!(),
            })
            .collect();
        let nd = dense.len();
        let prod = mixed_dense_products(cols, &dense, n_common);
        for j in 0..k {
            for (d, &dj) in dense_idx.iter().enumerate() {
                let v = prod[j * nd + d];
                mat[j * k + dj] = v;
                mat[dj * k + j] = v;
            }
        }
    }
    mat
}

/// Cross overlap `A^T B` (`|a| x |b|`, row-major) for mixed binary / dense columns.
pub fn cross_overlap_mixed(a: &[AnnotColRef], b: &[AnnotColRef], n_common: usize) -> Vec<f64> {
    let (ka, kb) = (a.len(), b.len());
    if ka == 0 || kb == 0 {
        return Vec::new();
    }
    let mut out = vec![0.0f64; ka * kb];
    let split = |cols: &[AnnotColRef]| -> (Vec<usize>, Vec<usize>) {
        (
            (0..cols.len()).filter(|&i| matches!(cols[i], AnnotColRef::Bits(_))).collect(),
            (0..cols.len()).filter(|&i| matches!(cols[i], AnnotColRef::Dense(_))).collect(),
        )
    };
    fn bits_of<'c>(cols: &[AnnotColRef<'c>], idx: &[usize]) -> Vec<&'c [u64]> {
        idx.iter()
            .map(|&i| match cols[i] {
                AnnotColRef::Bits(s) => s,
                AnnotColRef::Dense(_) => unreachable!(),
            })
            .collect()
    }
    fn dense_of<'c>(cols: &[AnnotColRef<'c>], idx: &[usize], n_common: usize) -> Vec<&'c [f64]> {
        idx.iter()
            .map(|&i| match cols[i] {
                AnnotColRef::Dense(d) => &d[..n_common],
                AnnotColRef::Bits(_) => unreachable!(),
            })
            .collect()
    }
    let (ab, ad) = split(a);
    let (bb, bd) = split(b);
    if !ab.is_empty() && !bb.is_empty() {
        let (xa, xb) = (bits_of(a, &ab), bits_of(b, &bb));
        let pairs: Vec<(usize, usize)> = (0..xa.len()).flat_map(|i| (0..xb.len()).map(move |j| (i, j))).collect();
        let vals = bit_pair_counts(&xa, &xb, &pairs);
        for (&(i, j), &v) in pairs.iter().zip(&vals) {
            out[ab[i] * kb + bb[j]] = v;
        }
    }
    if !bd.is_empty() {
        // every a column x dense b columns
        let dense_b = dense_of(b, &bd, n_common);
        let prod = mixed_dense_products(a, &dense_b, n_common);
        let nd = bd.len();
        for i in 0..ka {
            for (d, &jb) in bd.iter().enumerate() {
                out[i * kb + jb] = prod[i * nd + d];
            }
        }
    }
    if !ad.is_empty() && !bb.is_empty() {
        // dense a columns x binary b columns
        let dense_a = dense_of(a, &ad, n_common);
        let bcols: Vec<AnnotColRef> = bb.iter().map(|&j| b[j]).collect();
        let prod = mixed_dense_products(&bcols, &dense_a, n_common);
        let nd = ad.len();
        for (jj, &jb) in bb.iter().enumerate() {
            for (d, &ia) in ad.iter().enumerate() {
                out[ia * kb + jb] = prod[jj * nd + d];
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    // ---------------------------------------------------------------- helpers
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn unif(&mut self) -> f64 {
            (self.next() >> 11) as f64 / (1u64 << 53) as f64
        }
        fn norm(&mut self) -> f64 {
            let u1 = self.unif().max(1e-300);
            let u2 = self.unif();
            (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
        }
    }

    fn rel(a: f64, b: f64) -> f64 {
        if a == b {
            0.0
        } else {
            (a - b).abs() / a.abs().max(b.abs()).max(1e-300)
        }
    }

    fn isas() -> Vec<Isa> {
        let mut v = vec![Isa::Scalar];
        if detect_isa() != Isa::Scalar {
            v.push(detect_isa());
        }
        v
    }

    struct Synth {
        y: Vec<f64>,
        z: Vec<f64>,
        z2: Vec<f64>,
        w: Vec<f64>,
        n: Vec<f64>,
        base: Vec<Vec<f64>>,
        cts: Vec<Vec<f64>>,
        m_base: Vec<f64>,
        m_ct: Vec<f64>,
    }

    fn synth(n_snp: usize, kb: usize, nct: usize, seed: u64) -> Synth {
        let mut r = Rng(seed);
        let w: Vec<f64> = (0..n_snp).map(|_| 0.5 + 120.0 * r.unif().powi(2)).collect();
        let n: Vec<f64> = (0..n_snp).map(|_| 50000.0 + 30000.0 * r.unif()).collect();
        let mut base = Vec::new();
        for j in 0..kb {
            let frac = 0.05 + 0.6 * ((j * 37) % 11) as f64 / 11.0;
            base.push(
                (0..n_snp)
                    .map(|i| {
                        // shared LD component + annotation-specific component (realistic, not collinear)
                        let v = w[i] * frac * (0.4 + 1.2 * r.unif()) + 4.0 * (1 + j % 5) as f64 * r.unif();
                        if j % 4 == 3 { v - 0.2 * w[i] * frac } else { v }
                    })
                    .collect::<Vec<f64>>(),
            );
        }
        let cts: Vec<Vec<f64>> = (0..nct)
            .map(|j| {
                let frac = 0.02 + 0.1 * ((j * 13) % 7) as f64 / 7.0;
                (0..n_snp).map(|i| w[i] * frac * (0.2 + 1.6 * r.unif()) + 2.0 * r.unif()).collect()
            })
            .collect();
        let z: Vec<f64> = (0..n_snp)
            .map(|i| (1.03 + n[i] * 0.4 / 1.0e6 * w[i]).sqrt() * r.norm())
            .collect();
        let z2: Vec<f64> = (0..n_snp)
            .map(|i| 0.4 * z[i] + 0.9 * (1.01 + n[i] * 0.2 / 1.0e6 * w[i]).sqrt() * r.norm())
            .collect();
        let y = z.iter().map(|v| v * v).collect();
        let m_base = (0..kb).map(|j| 1.0e6 * (0.05 + 0.6 * ((j * 37) % 11) as f64 / 11.0)).collect();
        let m_ct = (0..nct).map(|j| 1.0e6 * (0.02 + 0.1 * ((j * 13) % 7) as f64 / 7.0)).collect();
        Synth { y, z, z2, w, n, base, cts, m_base, m_ct }
    }

    /// Literal (serial, naive) translation of R `ldscore()` for `n_annot > 1`:
    /// returns `(full_est, delete_values, Nbar)`.
    fn ref_ldscore_multi(y: &[f64], cols: &[&[f64]], w: &[f64], nv: &[f64], m: &[f64], n_blocks: usize) -> (Vec<f64>, Vec<f64>, f64) {
        let n = y.len();
        let k = cols.len();
        let p = k + 1;
        let m_tot: f64 = m.iter().sum();
        let x_tot: Vec<f64> = (0..n).map(|i| cols.iter().map(|c| c[i]).sum()).collect();
        let mean_y = y.iter().sum::<f64>() / n as f64;
        let mean_xn = (0..n).map(|i| x_tot[i] * nv[i]).sum::<f64>() / n as f64;
        let hsq = m_tot * (mean_y - 1.0) / mean_xn;
        let iw: Vec<f64> = (0..n).map(|i| h2_weight_scalar(x_tot[i], w[i], nv[i], m_tot, hsq, 1.0).sqrt()).collect();
        let s: f64 = iw.iter().sum();
        let nbar = nv.iter().sum::<f64>() / n as f64;
        let sep = get_separators(n, n_blocks);
        let mut blocks = Vec::new();
        for b in 0..n_blocks {
            let mut xtx = vec![0.0; p * p];
            let mut xy = vec![0.0; p];
            for i in sep[b]..sep[b + 1] {
                let wn = iw[i] / s;
                let mut xr = vec![wn];
                for c in cols {
                    xr.push(wn * (nv[i] * c[i] / nbar));
                }
                for a in 0..p {
                    for bb in 0..p {
                        xtx[a * p + bb] += xr[a] * xr[bb];
                    }
                    xy[a] += xr[a] * (wn * y[i]);
                }
            }
            blocks.push((xtx, xy));
        }
        let mut fx = vec![0.0; p * p];
        let mut fy = vec![0.0; p];
        for (x, yv) in &blocks {
            for i in 0..p * p {
                fx[i] += x[i];
            }
            for i in 0..p {
                fy[i] += yv[i];
            }
        }
        let est = solve_lu(&fx, &fy, p).unwrap();
        let mut del = Vec::new();
        for (x, yv) in &blocks {
            let sx: Vec<f64> = (0..p * p).map(|i| fx[i] - x[i]).collect();
            let sy: Vec<f64> = (0..p).map(|i| fy[i] - yv[i]).collect();
            del.extend(solve_lu(&sx, &sy, p).unwrap());
        }
        (est, del, nbar)
    }

    /// Serial reference of R `univariate_ldsc` (vector based, normalised weights, as the original
    /// implementation). Returns `(int, int_se, h2, h2_se, delete_values)`.
    #[allow(clippy::too_many_arguments)]
    fn ref_h2(z: &[f64], ld: &[f64], wld: &[f64], nv: &[f64], m: f64, n_blocks: usize, twostep: f64) -> (f64, f64, f64, f64, Vec<f64>) {
        let n = z.len();
        let y: Vec<f64> = z.iter().map(|v| v * v).collect();
        let mean_y = y.iter().sum::<f64>() / n as f64;
        let mean_xn = (0..n).map(|i| ld[i] * nv[i]).sum::<f64>() / n as f64;
        let hsq0 = m * (mean_y - 1.0) / mean_xn;
        let nbar = nv.iter().sum::<f64>() / n as f64;
        let iw: Vec<f64> = (0..n).map(|i| h2_weight_scalar(ld[i], wld[i], nv[i], m, hsq0, 1.0)).collect();
        let x: Vec<f64> = (0..n).map(|i| nv[i] * ld[i] / nbar).collect();
        let wls2 = |idx: &[usize], sw: &[f64]| -> [f64; 2] {
            let s: f64 = sw.iter().sum();
            let mut t = [0.0; 5];
            for (q, &i) in idx.iter().enumerate() {
                let wn = sw[q] / s;
                let w2 = wn * wn;
                t[0] += w2;
                t[1] += w2 * x[i];
                t[2] += w2 * x[i] * x[i];
                t[3] += w2 * y[i];
                t[4] += w2 * x[i] * y[i];
            }
            solve2(&t).unwrap()
        };
        let mask: Vec<bool> = y.iter().map(|&v| v < twostep).collect();
        let idx1: Vec<usize> = (0..n).filter(|&i| mask[i]).collect();
        let mut sw1: Vec<f64> = idx1.iter().map(|&i| iw[i].sqrt()).collect();
        for _ in 0..2 {
            let e = wls2(&idx1, &sw1);
            for (q, &i) in idx1.iter().enumerate() {
                sw1[q] = h2_weight_scalar(x[i], wld[i], nv[i], m, m * e[1] / nbar, e[0]).sqrt();
            }
        }
        let s1: f64 = sw1.iter().sum();
        let sep1 = get_separators(idx1.len(), n_blocks);
        let mut blk = Vec::new();
        for b in 0..n_blocks {
            let mut t = [0.0; 5];
            for q in sep1[b]..sep1[b + 1] {
                let i = idx1[q];
                let w2 = (sw1[q] / s1).powi(2);
                t[0] += w2;
                t[1] += w2 * x[i];
                t[2] += w2 * x[i] * x[i];
                t[3] += w2 * y[i];
                t[4] += w2 * x[i] * y[i];
            }
            blk.push(t);
        }
        let tot = sum_arrays(&blk);
        let e1 = solve2(&tot).unwrap();
        let mut del1 = vec![0.0; 2 * n_blocks];
        for b in 0..n_blocks {
            let mut sub = [0.0; 5];
            for k in 0..5 {
                sub[k] = tot[k] - blk[b][k];
            }
            let d = solve2(&sub).unwrap();
            del1[2 * b] = d[0];
            del1[2 * b + 1] = d[1];
        }
        let (_, _, se1) = jackknife_cov_from_pseudo(&delete_to_pseudo(&del1, &e1, n_blocks, 2), n_blocks, 2);
        let int = e1[0];
        let sep2 = update_separators(&sep1, &mask);
        let y2: Vec<f64> = y.iter().map(|v| v - int).collect();
        let c = (0..n).map(|i| iw[i] * x[i]).sum::<f64>() / (0..n).map(|i| iw[i] * x[i] * x[i]).sum::<f64>();
        let mut sw2: Vec<f64> = iw.iter().map(|v| v.sqrt()).collect();
        for _ in 0..2 {
            let s: f64 = sw2.iter().sum();
            let (mut a, mut bb) = (0.0, 0.0);
            for i in 0..n {
                let w2 = (sw2[i] / s).powi(2);
                a += w2 * x[i] * x[i];
                bb += w2 * x[i] * y2[i];
            }
            let slope = bb / a;
            for i in 0..n {
                sw2[i] = h2_weight_scalar(ld[i], wld[i], nv[i], m, m * slope / nbar, int).sqrt();
            }
        }
        let s2: f64 = sw2.iter().sum();
        let mut b2 = vec![[0.0f64; 2]; n_blocks];
        for b in 0..n_blocks {
            for i in sep2[b]..sep2[b + 1] {
                let w2 = (sw2[i] / s2).powi(2);
                b2[b][0] += w2 * x[i] * x[i];
                b2[b][1] += w2 * x[i] * y2[i];
            }
        }
        let t2 = sum_arrays(&b2);
        let est2 = t2[1] / t2[0];
        let mut del = vec![0.0; 2 * n_blocks];
        for b in 0..n_blocks {
            del[2 * b] = del1[2 * b];
            del[2 * b + 1] = (t2[1] - b2[b][1]) / (t2[0] - b2[b][0]) - c * (del1[2 * b] - int);
        }
        let (_, cov, _) = jackknife_cov_from_pseudo(&delete_to_pseudo(&del, &[int, est2], n_blocks, 2), n_blocks, 2);
        let h2 = m * est2 / nbar;
        let h2_se = (m * m * cov[3] / (nbar * nbar)).sqrt();
        (int, se1[0], h2, h2_se, del)
    }

    fn lc<'a>(v: &[&'a [f64]]) -> Vec<LdCol<'a>> {
        v.iter().map(|c| LdCol::f64(c)).collect()
    }

    fn rows_maxrel(a: &[PartitionRow], b: &[PartitionRow]) -> f64 {
        assert_eq!(a.len(), b.len());
        let mut d: f64 = 0.0;
        for (x, y) in a.iter().zip(b) {
            assert_eq!(x.annot, y.annot);
            for (u, v) in [
                (x.coef, y.coef),
                (x.coef_se, y.coef_se),
                (x.z, y.z),
                (x.tot, y.tot),
                (x.tot_se, y.tot_se),
                (x.simple_enrich, y.simple_enrich),
                (x.simple_m_prop, y.simple_m_prop),
                (x.n_snps, y.n_snps),
            ] {
                d = d.max(rel(u, v));
            }
            for (u, v) in [
                (x.prop_snps, y.prop_snps),
                (x.prop_h2, y.prop_h2),
                (x.prop_h2_std_error, y.prop_h2_std_error),
                (x.enrich, y.enrich),
                (x.enrich_se, y.enrich_se),
            ] {
                assert_eq!(u.is_some(), v.is_some());
                if let (Some(u), Some(v)) = (u, v) {
                    d = d.max(rel(u, v));
                }
            }
        }
        d
    }

    // ---------------------------------------------------------------- basic
    #[test]
    fn test_special_functions_and_liability() {
        let q = qnorm(0.01);
        assert!((q - (-2.3263478740408408)).abs() < 1e-13, "qnorm(0.01) = {}", q);
        assert!((p_from_z(1.959963984540054) - 0.05).abs() < 1e-12);
        let l = liability_h2(0.25, 0.01, 0.5);
        assert!((l - 0.137976824515793).abs() < 1e-12, "lia_h2 = {}", l);
    }

    #[test]
    fn test_cholesky_and_lu_solve() {
        let a = vec![4.0, 1.0, 2.0, 1.0, 5.0, 3.0, 2.0, 3.0, 6.0];
        let x_true = vec![1.5, -2.0, 3.25];
        let mut b = vec![0.0; 3];
        for i in 0..3 {
            for j in 0..3 {
                b[i] += a[i * 3 + j] * x_true[j];
            }
        }
        let x = solve_linear(&a, &b, 3).unwrap();
        let x2 = solve_lu(&a, &b, 3).unwrap();
        for i in 0..3 {
            assert!((x[i] - x_true[i]).abs() < 1e-12);
            assert!((x2[i] - x_true[i]).abs() < 1e-12);
        }
        // exactly singular -> error
        assert!(solve_linear(&[1.0, 2.0, 3.0, 2.0, 4.0, 6.0, 3.0, 6.0, 9.0], &[1.0, 2.0, 3.0], 3).is_err());
    }

    #[test]
    fn test_update_separators_matches_r() {
        let mask = [true, false, true, true, false, true];
        let s1 = get_separators(4, 2);
        let s2 = update_separators(&s1, &mask);
        assert_eq!(s2, vec![0, 3, 6]);
    }

    #[test]
    fn test_median_exact() {
        let mut r = Rng(7);
        for &n in &[1usize, 2, 5, 1000, 70_001, 200_000, 200_001] {
            // heavy ties + chi2-like values
            let v: Vec<f64> = (0..n).map(|_| ((r.norm().powi(2) * 64.0).floor()) / 64.0).collect();
            let mut s = v.clone();
            s.sort_by(|a, b| a.total_cmp(b));
            let expect = if n % 2 == 1 { s[n / 2] } else { 0.5 * (s[n / 2 - 1] + s[n / 2]) };
            assert_eq!(median_f64(&v), expect, "n = {n}");
        }
        // adversarial: sorted input with a huge constant block (bracket miss -> exact fallback)
        let mut v: Vec<f64> = vec![1.0; 150_000];
        v.extend((0..50_000).map(|i| i as f64));
        assert_eq!(median_f64(&v), 1.0);
        assert!(median_f64(&[]).is_nan());
    }

    #[test]
    fn test_kernels_match_naive() {
        let mut r = Rng(11);
        let rows = 37;
        let (lda, ldb, ldo) = (40, 29, 33);
        let a: Vec<f64> = (0..rows * lda).map(|_| r.norm()).collect();
        let b: Vec<f64> = (0..rows * ldb).map(|_| r.norm()).collect();
        for isa in isas() {
            for nr in [4usize, 8, 12] {
                let mut out = vec![0.5f64; nr * ldo];
                unsafe { kern16(isa, nr, rows, a.as_ptr(), lda, b.as_ptr(), ldb, out.as_mut_ptr(), ldo) };
                for k in 0..nr {
                    for j in 0..16 {
                        let e: f64 = 0.5 + (0..rows).map(|q| a[q * lda + j] * b[q * ldb + k]).sum::<f64>();
                        assert!((out[k * ldo + j] - e).abs() < 1e-12, "{isa:?} nr={nr}");
                    }
                }
            }
        }
    }

    // ---------------------------------------------------------------- h2 / rg
    #[test]
    fn test_ldsc_h2_matches_serial_reference() {
        let s = synth(30_000, 1, 0, 3);
        let ld = &s.base[0];
        let m = 1.0e6;
        let r = ldsc_h2_core(&s.z, ld, &s.w, &s.n, m, 200, Some(0.01), 0.5, 30.0).unwrap();
        let (int, int_se, h2, h2_se, del) = ref_h2(&s.z, ld, &s.w, &s.n, m, 200, 30.0);
        assert!(rel(r.int, int) < 1e-12, "{} {}", r.int, int);
        assert!(rel(r.int_se, int_se) < 1e-11);
        assert!(rel(r.h2, h2) < 1e-11, "{} {}", r.h2, h2);
        assert!(rel(r.h2_se, h2_se) < 1e-11);
        for (a, b) in r.delete_values.iter().zip(&del) {
            assert!(rel(*a, *b) < 1e-11);
        }
        assert!(r.lia_h2.is_some());
        let ys: Vec<f64> = s.z.iter().map(|v| v * v).collect();
        assert_eq!(r.lambda_gc, median_select(ys) / 0.4549);
    }

    #[test]
    fn test_ldsc_h2_chisq_filter_and_errors() {
        let s = synth(5_000, 1, 0, 5);
        let ld = &s.base[0];
        // very low two-step cutoff: few SNPs pass step 1 -> error, not panic
        assert!(ldsc_h2_core(&s.z, ld, &s.w, &s.n, 1e6, 200, None, 0.5, 1e-6).is_err());
        // n < n_blocks -> error
        assert!(ldsc_h2_core(&s.z[..100], &ld[..100], &s.w[..100], &s.n[..100], 1e6, 200, None, 0.5, 30.0).is_err());
        // a different block count still matches the reference
        let r = ldsc_h2_core(&s.z, ld, &s.w, &s.n, 1e6, 50, None, 0.5, 9.0).unwrap();
        let (_, _, h2, h2_se, _) = ref_h2(&s.z, ld, &s.w, &s.n, 1e6, 50, 9.0);
        assert!(rel(r.h2, h2) < 1e-11 && rel(r.h2_se, h2_se) < 1e-11);
    }

    #[test]
    fn test_ldsc_rg_many_matches_pairwise() {
        let s = synth(20_000, 1, 0, 9);
        let ld = &s.base[0];
        let m = 1.0e6;
        // pair A: all SNPs; pair B: every 3rd SNP dropped (different merged set); pair C = A's idx
        let idx_all: Vec<u32> = (0..s.z.len() as u32).collect();
        let idx_sub: Vec<u32> = (0..s.z.len() as u32).filter(|i| i % 3 != 0).collect();
        let z2_all = s.z2.clone();
        let z2_sub: Vec<f64> = idx_sub.iter().map(|&i| -s.z2[i as usize]).collect();
        let n2_sub: Vec<f64> = idx_sub.iter().map(|&i| s.n[i as usize] * 0.7).collect();
        let n2_all: Vec<f64> = s.n.iter().map(|v| v * 1.3).collect();
        let pairs = [
            RgPair { idx1: &idx_all, z2: &z2_all, n2: &n2_all },
            RgPair { idx1: &idx_sub, z2: &z2_sub, n2: &n2_sub },
            RgPair { idx1: &idx_all, z2: &s.z, n2: &s.n },
        ];
        let many = ldsc_rg_many_core(&s.z, &s.n, ld, &s.w, &pairs, m, 200, 30.0);
        for (pi, pr) in pairs.iter().enumerate() {
            let g = |v: &[f64]| -> Vec<f64> { pr.idx1.iter().map(|&i| v[i as usize]).collect() };
            let single = ldsc_rg_core(&g(&s.z), &g(&s.n), pr.z2, pr.n2, &g(ld), &g(&s.w), m, 200, 30.0).unwrap();
            let r = many[pi].as_ref().unwrap();
            for (a, b) in [
                (r.rg, single.rg),
                (r.rg_se, single.rg_se),
                (r.gcov, single.gcov),
                (r.gcov_se, single.gcov_se),
                (r.gcov_int, single.gcov_int),
                (r.h2_trait1, single.h2_trait1),
                (r.h2_trait2_se, single.h2_trait2_se),
            ] {
                assert_eq!(a, b, "pair {pi}");
            }
        }
        // pair 2 is trait 1 with itself: rg ~ 1 (gencov weights differ slightly from h2 weights)
        assert!((many[2].as_ref().unwrap().rg - 1.0).abs() < 0.02, "{}", many[2].as_ref().unwrap().rg);
        // bad index -> per-pair error
        let bad = [7u32, 1_000_000];
        let res = ldsc_rg_many_core(&s.z, &s.n, ld, &s.w, &[RgPair { idx1: &bad, z2: &s.z[..2], n2: &s.n[..2] }], m, 200, 30.0);
        assert!(res[0].is_err());
    }

    // ---------------------------------------------------------------- partition
    #[test]
    fn test_partition_h2_gemm_smoke() {
        let n = 200usize;
        let c1: Vec<f64> = (0..n).map(|i| 1.0 + (i % 7) as f64).collect();
        let c2: Vec<f64> = (0..n).map(|i| 0.5 + ((i * 3) % 11) as f64).collect();
        let w: Vec<f64> = vec![1.0; n];
        let nvec: Vec<f64> = vec![10000.0; n];
        let y: Vec<f64> = (0..n)
            .map(|i| 1.0 + 0.05 * c1[i] + 0.02 * c2[i] + ((i % 5) as f64 - 2.0) * 0.01)
            .collect();
        let names = vec!["a1".to_string(), "a2".to_string()];
        let cols: Vec<&[f64]> = vec![&c1, &c2];
        let m_vals = [1000.0, 500.0];
        let res = partition_h2_core(&names, &cols, &m_vals, &y, &w, &nvec, 20, None, None, true).unwrap();
        assert_eq!(res.len(), 2);
        assert!((res[0].coef * 10000.0 - 0.05).abs() < 1e-3);
        assert!((res[1].coef * 10000.0 - 0.02).abs() < 1e-3);
    }

    #[test]
    fn test_partition_h2_matches_naive_r_translation() {
        for &(kb, nb) in &[(2usize, 20usize), (13, 50), (30, 200)] {
            let s = synth(12_000, kb, 0, 100 + kb as u64);
            let cols: Vec<&[f64]> = s.base.iter().map(|v| v.as_slice()).collect();
            let names: Vec<String> = (0..kb).map(|j| format!("a{j}")).collect();
            let mut ov = vec![0.0; kb * kb];
            for i in 0..kb {
                for j in 0..kb {
                    ov[i * kb + j] = if i == j { s.m_base[i] } else { 0.3 * s.m_base[i].min(s.m_base[j]) };
                }
            }
            let (est, del, nbar) = ref_ldscore_multi(&s.y, &cols, &s.w, &s.n, &s.m_base, nb);
            let m_tot: f64 = s.m_base.iter().sum();
            let expect = finish_partition(&names, &s.m_base, m_tot, nbar, &est, &del, nb, Some(&ov), Some(2.0e6));
            for isa in isas() {
                for par in [true, false] {
                    let got = partition_h2_impl(isa, &names, &lc(&cols), &s.m_base, &s.y, &s.w, &s.n, nb, Some(&ov), Some(2.0e6), par).unwrap();
                    let d = rows_maxrel(&got, &expect);
                    assert!(d < 1e-10, "kb={kb} {isa:?} par={par}: maxrel {d:e}");
                }
            }
        }
    }

    #[test]
    fn test_partition_single_annotation_is_univariate() {
        let s = synth(10_000, 1, 0, 21);
        let names = vec!["L2".to_string()];
        let col: &[f64] = &s.base[0];
        let m = 1.0e6;
        let rows = partition_h2_core(&names, &[col], &[m], &s.y, &s.w, &s.n, 200, Some(&[m]), Some(2.0e6), true).unwrap();
        let z: Vec<f64> = s.y.iter().map(|v| v.sqrt()).collect();
        let h = ldsc_h2_core(&z, col, &s.w, &s.n, m, 200, None, 0.5, 30.0).unwrap();
        assert!(rel(rows[0].tot, h.h2) < 1e-12, "{} vs {}", rows[0].tot, h.h2);
        assert!(rel(rows[0].tot_se, h.h2_se) < 1e-10);
        assert!(rel(rows[0].prop_h2.unwrap(), 1.0) < 1e-14);
    }

    #[test]
    fn test_partition_degenerate_columns_error() {
        let s = synth(6_000, 3, 0, 31);
        let zero = vec![0.0f64; 6_000];
        let names: Vec<String> = (0..4).map(|j| format!("a{j}")).collect();
        let cols: Vec<&[f64]> = vec![&s.base[0], &s.base[1], &zero, &s.base[2]];
        let m = [1e6, 2e5, 1e5, 3e5];
        assert!(partition_h2_core(&names, &cols, &m, &s.y, &s.w, &s.n, 50, None, None, true).is_err());
        // exact duplicate column -> collinear -> error (or finite garbage is NOT acceptable)
        let cols: Vec<&[f64]> = vec![&s.base[0], &s.base[1], &s.base[1], &s.base[2]];
        if let Ok(r) = partition_h2_core(&names, &cols, &m, &s.y, &s.w, &s.n, 50, None, None, true) {
            // duplicated columns: only the sum of their coefficients is identified; tot stays sane
            assert!(r[0].tot.is_finite());
        }
        // mismatched lengths / names -> error
        assert!(partition_h2_core(&names[..3], &cols, &m, &s.y, &s.w, &s.n, 50, None, None, true).is_err());
    }

    // ---------------------------------------------------------------- celltype
    fn celltype_naive(s: &Synth, nb: usize, ov: Option<(&[f64], &[f64], &[f64])>, isa: Isa) -> Vec<PartitionRow> {
        let kb = s.base.len();
        let nct = s.cts.len();
        (0..nct)
            .map(|c| {
                let mut names: Vec<String> = (0..kb).map(|j| format!("b{j}")).collect();
                names.push(format!("ct{c}"));
                let mut cols: Vec<&[f64]> = s.base.iter().map(|v| v.as_slice()).collect();
                cols.push(&s.cts[c]);
                let mut ms = s.m_base.clone();
                ms.push(s.m_ct[c]);
                let ovm = ov.map(|(ob, obc, cd)| {
                    let p = kb + 1;
                    let mut m = vec![0.0; p * p];
                    for i in 0..kb {
                        for j in 0..kb {
                            m[i * p + j] = ob[i * kb + j];
                        }
                        m[i * p + kb] = obc[i * nct + c];
                        m[kb * p + i] = obc[i * nct + c];
                    }
                    m[kb * p + kb] = cd[c];
                    m
                });
                partition_h2_impl(isa, &names, &lc(&cols), &ms, &s.y, &s.w, &s.n, nb, ovm.as_deref(), ov.map(|_| 3.0e6), true)
                    .unwrap()
                    .pop()
                    .unwrap()
            })
            .collect()
    }

    #[test]
    fn test_celltype_fused_matches_naive_partition_loop() {
        for &(kb, nct, nb, chunk) in &[(5usize, 7usize, 40usize, 72usize), (12, 13, 200, 4), (1, 3, 20, 72)] {
            let s = synth(15_000, kb, nct, 1000 + kb as u64);
            let base: Vec<&[f64]> = s.base.iter().map(|v| v.as_slice()).collect();
            let cts: Vec<&[f64]> = s.cts.iter().map(|v| v.as_slice()).collect();
            let bn: Vec<String> = (0..kb).map(|j| format!("b{j}")).collect();
            let cn: Vec<String> = (0..nct).map(|j| format!("ct{j}")).collect();
            let ob: Vec<f64> = (0..kb * kb).map(|i| if i % (kb + 1) == 0 { s.m_base[i / kb] } else { 1.0e5 }).collect();
            let obc: Vec<f64> = (0..kb * nct).map(|i| 1.0e4 + (i % 9) as f64 * 1.0e3).collect();
            let cd = s.m_ct.clone();
            for isa in isas() {
                let naive = celltype_naive(&s, nb, Some((&ob, &obc, &cd)), isa);
                let fused = celltype_impl(isa, &bn, &lc(&base), &s.m_base, &cn, &lc(&cts), &s.m_ct, &s.y, &s.w, &s.n, nb, Some(&ob), Some(&obc), Some(&cd), Some(3.0e6), chunk).unwrap();
                let d = rows_maxrel(&fused, &naive);
                assert!(d < 1e-11, "kb={kb} nct={nct} chunk={chunk} {isa:?}: maxrel {d:e}");
                // without overlap
                let naive = celltype_naive(&s, nb, None, isa);
                let fused = celltype_impl(isa, &bn, &lc(&base), &s.m_base, &cn, &lc(&cts), &s.m_ct, &s.y, &s.w, &s.n, nb, None, None, None, None, chunk).unwrap();
                let d = rows_maxrel(&fused, &naive);
                assert!(d < 1e-11, "kb={kb} nct={nct} {isa:?} (no overlap): maxrel {d:e}");
            }
        }
    }

    #[test]
    fn test_celltype_edge_cases() {
        let s = synth(8_000, 4, 3, 77);
        let base: Vec<&[f64]> = s.base.iter().map(|v| v.as_slice()).collect();
        let bn: Vec<String> = (0..4).map(|j| format!("b{j}")).collect();
        // zero cell-type column -> error naming the cell type
        let zero = vec![0.0f64; 8_000];
        let cts: Vec<&[f64]> = vec![&s.cts[0], &zero];
        let cn = vec!["ok".to_string(), "allzero".to_string()];
        let err = celltype_analysis_core(&bn, &base, &s.m_base, &cn, &cts, &s.m_ct[..2], &s.y, &s.w, &s.n, 50, None, None, None, None).unwrap_err();
        assert!(format!("{err:#}").contains("allzero"), "{err:#}");
        // no cell types -> empty
        assert!(celltype_analysis_core(&bn, &base, &s.m_base, &[], &[], &[], &s.y, &s.w, &s.n, 50, None, None, None, None).unwrap().is_empty());
        // no covariates -> univariate per cell type (matches single-annotation partition_h2)
        let cts: Vec<&[f64]> = s.cts.iter().map(|v| v.as_slice()).collect();
        let cn: Vec<String> = (0..3).map(|j| format!("ct{j}")).collect();
        let r = celltype_analysis_core(&[], &[], &[], &cn, &cts, &s.m_ct, &s.y, &s.w, &s.n, 50, None, None, None, None).unwrap();
        let p = partition_h2_core(&cn[1..2], &cts[1..2], &s.m_ct[1..2], &s.y, &s.w, &s.n, 50, None, None, true).unwrap();
        assert_eq!(r[1].coef, p[0].coef);
        // n < n_blocks
        assert!(celltype_analysis_core(&bn, &base, &s.m_base, &cn, &cts, &s.m_ct, &s.y, &s.w, &s.n, 9_000, None, None, None, None).is_err());
    }

    #[test]
    fn test_ldcol_views_match_gathered() {
        // regression rows = a shuffled-free subset of a larger panel, via row maps and f32 storage
        let s = synth(9_000, 6, 4, 55);
        let rows: Vec<u32> = (0..9_000u32).filter(|i| i % 5 != 2).collect();
        let g = |v: &[f64]| -> Vec<f64> { rows.iter().map(|&i| v[i as usize]).collect() };
        let (y, w, nn) = (g(&s.y), g(&s.w), g(&s.n));
        let base_g: Vec<Vec<f64>> = s.base.iter().map(|c| g(c)).collect();
        let cts_g: Vec<Vec<f64>> = s.cts.iter().map(|c| g(c)).collect();
        let bn: Vec<String> = (0..6).map(|j| format!("b{j}")).collect();
        let cn: Vec<String> = (0..4).map(|j| format!("ct{j}")).collect();
        let bref: Vec<&[f64]> = base_g.iter().map(|v| v.as_slice()).collect();
        let cref: Vec<&[f64]> = cts_g.iter().map(|v| v.as_slice()).collect();
        let expect = partition_h2_core(&bn, &bref, &s.m_base, &y, &w, &nn, 100, None, None, true).unwrap();
        let views: Vec<LdCol> = s.base.iter().map(|c| LdCol { data: LdData::F64(c), rows: Some(&rows) }).collect();
        let got = partition_h2_core_cols(&bn, &views, &s.m_base, &y, &w, &nn, 100, None, None, true).unwrap();
        assert_eq!(rows_maxrel(&got, &expect), 0.0);
        let ct_exp = celltype_analysis_core(&bn, &bref, &s.m_base, &cn, &cref, &s.m_ct, &y, &w, &nn, 100, None, None, None, None).unwrap();
        let ct_views: Vec<LdCol> = s.cts.iter().map(|c| LdCol { data: LdData::F64(c), rows: Some(&rows) }).collect();
        let ct_got = celltype_analysis_core_cols(&bn, &views, &s.m_base, &cn, &ct_views, &s.m_ct, &y, &w, &nn, 100, None, None, None, None).unwrap();
        assert_eq!(rows_maxrel(&ct_got, &ct_exp), 0.0);
        // f32 storage == f64 storage of the f32-rounded values
        let b32: Vec<Vec<f32>> = s.base.iter().map(|c| c.iter().map(|&v| v as f32).collect()).collect();
        let b32w: Vec<Vec<f64>> = b32.iter().map(|c| rows.iter().map(|&i| c[i as usize] as f64).collect()).collect();
        let b32r: Vec<&[f64]> = b32w.iter().map(|v| v.as_slice()).collect();
        let expect32 = partition_h2_core(&bn, &b32r, &s.m_base, &y, &w, &nn, 100, None, None, true).unwrap();
        let v32: Vec<LdCol> = b32.iter().map(|c| LdCol { data: LdData::F32(c), rows: Some(&rows) }).collect();
        let got32 = partition_h2_core_cols(&bn, &v32, &s.m_base, &y, &w, &nn, 100, None, None, true).unwrap();
        assert_eq!(rows_maxrel(&got32, &expect32), 0.0);
        // out-of-bounds row index -> error
        let bad = [0u32, 9_000];
        let vb = [LdCol { data: LdData::F64(&s.base[0]), rows: Some(&bad) }];
        assert!(partition_h2_core_cols(&bn[..1], &vb, &s.m_base[..1], &y[..2], &w[..2], &nn[..2], 2, None, None, true).is_err());
    }

    // ---------------------------------------------------------------- overlap
    #[test]
    fn test_overlap_bitsets_and_mixed_non_binary() {
        let mut r = Rng(5);
        let n_common = 200_003usize;
        let nw = n_common.div_ceil(64);
        let mk_bits = |r: &mut Rng, dens: f64| -> Vec<u64> {
            let mut b = vec![0u64; nw];
            for i in 0..n_common {
                if r.unif() < dens {
                    b[i >> 6] |= 1 << (i & 63);
                }
            }
            b
        };
        let bits: Vec<Vec<u64>> = (0..5).map(|j| mk_bits(&mut r, 0.05 + 0.1 * j as f64)).collect();
        // non-binary integer counts 0..88 (roadmap-like), mostly zero
        let dense: Vec<Vec<f64>> = (0..3)
            .map(|_| (0..n_common).map(|_| if r.unif() < 0.3 { (r.unif() * 89.0).floor() } else { 0.0 }).collect())
            .collect();
        let as_f = |b: &[u64]| -> Vec<f64> { (0..n_common).map(|i| ((b[i >> 6] >> (i & 63)) & 1) as f64).collect() };
        let mut all_f: Vec<Vec<f64>> = bits.iter().map(|b| as_f(b)).collect();
        all_f.extend(dense.iter().cloned());
        let naive = |a: &[f64], b: &[f64]| -> f64 { a.iter().zip(b).map(|(x, y)| x * y).sum() };

        let bref: Vec<&[u64]> = bits.iter().map(|b| b.as_slice()).collect();
        let ovb = overlap_matrix_from_bitsets(&bref);
        for i in 0..5 {
            for j in 0..5 {
                assert_eq!(ovb[i * 5 + j], naive(&all_f[i], &all_f[j]));
            }
        }
        let mut cols: Vec<AnnotColRef> = bits.iter().map(|b| AnnotColRef::Bits(b)).collect();
        cols.extend(dense.iter().map(|d| AnnotColRef::Dense(d)));
        let k = cols.len();
        let ov = overlap_matrix_mixed(&cols, n_common);
        for i in 0..k {
            for j in 0..k {
                assert_eq!(ov[i * k + j], naive(&all_f[i], &all_f[j]), "({i},{j})");
            }
        }
        let cross = cross_overlap_mixed(&cols[..5], &cols[5..], n_common);
        for i in 0..5 {
            for j in 0..3 {
                assert_eq!(cross[i * 3 + j], naive(&all_f[i], &all_f[5 + j]));
            }
        }
        // all-binary mixed path == bitset path
        assert_eq!(overlap_matrix_mixed(&cols[..5], n_common), ovb);
        assert!(overlap_matrix_from_bitsets(&[]).is_empty());
    }
}

#[cfg(test)]
mod kernel_bench {
    use super::*;
    #[test]
    #[ignore]
    fn bench_kernel_throughput() {
        let isa = detect_isa();
        let rows = 64;
        let m = 1552;
        let nc = 48;
        let a: Vec<f64> = (0..rows * m).map(|i| (i % 17) as f64 * 0.01).collect();
        let b: Vec<f64> = (0..rows * nc).map(|i| (i % 13) as f64 * 0.01).collect();
        let mut out = vec![0.0f64; nc * m];
        let reps = 400;
        let t = std::time::Instant::now();
        for _ in 0..reps {
            unsafe { gemm_tn(isa, rows, m, nc, a.as_ptr(), m, b.as_ptr(), nc, out.as_mut_ptr(), m) };
        }
        let el = t.elapsed().as_secs_f64();
        let flops = 2.0 * (rows * m * nc * reps) as f64;
        eprintln!("gemm_tn {:?}: {:.1} GFLOP/s single thread ({})", isa, flops / el / 1e9, out[7]);
        let t = std::time::Instant::now();
        (0..48).into_par_iter().for_each(|_| {
            let mut out = vec![0.0f64; nc * m];
            for _ in 0..reps {
                unsafe { gemm_tn(isa, rows, m, nc, a.as_ptr(), m, b.as_ptr(), nc, out.as_mut_ptr(), m) };
            }
            std::hint::black_box(&out);
        });
        let el = t.elapsed().as_secs_f64();
        eprintln!("gemm_tn {:?}: {:.1} GFLOP/s all threads", isa, 48.0 * flops / el / 1e9);
    }
}
