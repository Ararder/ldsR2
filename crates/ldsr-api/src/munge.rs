//! Exact port of `ldsR::munge()` on in-memory arrays (used by the R `munge()` / `from_tidyGWAS()`
//! for `data.frame` input).
//!
//! Filter order (identical to the R implementation):
//! 1. SNP present in the reference panel (`eur_w_ld`)
//! 2. SNP matches `^[rR][sS]?\d{1,10}$`
//! 3. `INFO > info_filter` (if an INFO column exists)
//! 4. `eaf_filter < EAF < 1 - eaf_filter` (if an EAF column exists)
//! 5. distinct SNP (first occurrence kept)
//! 6. strand-ambiguous (A/T, C/G) alleles removed
//! 7. `N > round(quantile(N, 0.9) / 1.5)`
//!
//! Additionally rows with non-finite `Z` or `N` are dropped at the end (the R pipeline would
//! otherwise propagate `NaN` into every regression estimate).

use ldsr_core::reg::io::{allele_key, is_strand_ambig, FastSet, WeightsPanel};

pub struct MungeInput<'a> {
    pub keys: &'a [u64],
    pub valid_rsid: &'a [bool],
    pub a1: &'a [u64],
    pub a2: &'a [u64],
    pub z: &'a [f64],
    pub n: &'a [f64],
    pub info: Option<&'a [f64]>,
    pub eaf: Option<&'a [f64]>,
}

/// R's default `quantile(x, p)` (type 7) on already sorted data.
pub fn quantile7_sorted(sorted: &[f64], p: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return f64::NAN;
    }
    let h = (n - 1) as f64 * p;
    let lo = h.floor() as usize;
    let hi = (lo + 1).min(n - 1);
    sorted[lo] + (h - lo as f64) * (sorted[hi] - sorted[lo])
}

/// Returns the 0-based indices of the rows that survive, in input order.
pub fn munge_keep(
    inp: &MungeInput,
    reference: &WeightsPanel,
    info_filter: f64,
    eaf_filter: f64,
) -> Vec<u32> {
    let len = inp.keys.len();
    let mut seen: FastSet<u64> = FastSet::default();
    let mut keep: Vec<u32> = Vec::with_capacity(len.min(reference.len()));
    for i in 0..len {
        let k = inp.keys[i];
        if reference.lookup(k).is_none() {
            continue;
        }
        if !inp.valid_rsid[i] {
            continue;
        }
        if let Some(info) = inp.info {
            if !(info[i] > info_filter) {
                continue;
            }
        }
        if let Some(eaf) = inp.eaf {
            let e = eaf[i];
            if !(e > eaf_filter && e < 1.0 - eaf_filter) {
                continue;
            }
        }
        if !seen.insert(k) {
            continue;
        }
        if inp.a1.len() == len && inp.a2.len() == len && is_strand_ambig(inp.a1[i], inp.a2[i]) {
            continue;
        }
        keep.push(i as u32);
    }
    // N filter on the remaining rows
    let mut ns: Vec<f64> = keep
        .iter()
        .map(|&i| inp.n[i as usize])
        .filter(|v| v.is_finite())
        .collect();
    ns.sort_by(|a, b| a.total_cmp(b));
    let n_filter = (quantile7_sorted(&ns, 0.9) / 1.5).round_ties_even();
    keep.retain(|&i| {
        let n = inp.n[i as usize];
        let z = inp.z[i as usize];
        n > n_filter && n.is_finite() && z.is_finite()
    });
    keep
}

/// Convenience: allele key for a single base (used by tests / callers).
pub fn base_key(b: &str) -> u64 {
    allele_key(b.as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ldsr_core::reg::io::{snp_key, RoSlice, WeightsPanel};

    #[test]
    fn q7_matches_r() {
        // quantile(1:10, 0.9) == 9.1
        let v: Vec<f64> = (1..=10).map(|x| x as f64).collect();
        assert!((quantile7_sorted(&v, 0.9) - 9.1).abs() < 1e-12);
    }

    #[test]
    fn munge_filters() {
        let names = ["rs1", "rs2", "rs2", "rs3", "rs4", "x5"];
        let keys: Vec<u64> = names.iter().map(|s| snp_key(s.as_bytes())).collect();
        let w = WeightsPanel::new(
            RoSlice::from_vec(keys.clone()),
            RoSlice::from_vec(vec![1.0; names.len()]),
        );
        let valid = [true, true, true, true, true, false];
        let a1: Vec<u64> = ["A", "A", "A", "A", "G", "A"].iter().map(|s| base_key(s)).collect();
        let a2: Vec<u64> = ["G", "C", "C", "T", "A", "G"].iter().map(|s| base_key(s)).collect();
        let z = vec![1.0; 6];
        let n = vec![1000.0; 6];
        let inp = MungeInput {
            keys: &keys, valid_rsid: &valid, a1: &a1, a2: &a2, z: &z, n: &n, info: None, eaf: None,
        };
        // rs2 dup dropped, rs3 (A/T) ambiguous, x5 invalid -> keep rs1, rs2(first), rs4
        let keep = munge_keep(&inp, &w, 0.9, 0.01);
        assert_eq!(keep, vec![0, 1, 4]);
    }
}
