//! [`SsHandle`]: an `Arc`-shareable, immutable `Sumstats` plus a per-weights-panel slot cache.
//!
//! The slot vector (`weights row -> sumstats row`, `u32::MAX` = absent) is computed once per
//! `(sumstats, weights file)` pair, so repeated `ldsc_h2` / `ldsc_rg` / `partition_h2` calls on the
//! same handle skip all hashing and run in a single O(n_weights) pass.

use crate::cache;
use anyhow::{bail, Result};
use ldsr_core::reg::io::{
    load_sumstats_with_weights, load_tidygwas, Sumstats, TidyGwasOpts, WeightsPanel,
};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

pub struct SsHandle {
    pub ss: Sumstats,
    slots: Mutex<Vec<((PathBuf, u128, u64), Arc<Vec<u32>>)>>,
}

/// Build a `Sumstats` from raw arrays (the single construction point for in-memory data).
pub fn make_sumstats(
    name: String,
    keys: Vec<u64>,
    z: Vec<f64>,
    n: Vec<f64>,
    a1: Vec<u64>,
    a2: Vec<u64>,
) -> Sumstats {
    Sumstats::from_arrays(name, keys, z, n, a1, a2)
}

impl SsHandle {
    pub fn new(ss: Sumstats) -> Arc<Self> {
        Arc::new(Self { ss, slots: Mutex::new(Vec::new()) })
    }

    /// Load from `.sspack`, `.parquet`, `tidyGWAS_hivestyle/`, `.tsv`, `.sumstats.gz`.
    /// `ref_filter` (weights index) is only needed when `do_munge` is set.
    pub fn load(
        path: &Path,
        n_col: &str,
        do_munge: bool,
        ref_filter: Option<&WeightsPanel>,
    ) -> Result<Arc<Self>> {
        let ss = load_sumstats_with_weights(path, n_col, do_munge, ref_filter)?;
        Ok(Self::new(ss))
    }

    /// Ingestion path (`from_tidyGWAS()`): native parallel tidyGWAS / Parquet reader with all munge
    /// QC filters, original RSID/allele strings and `B`/`SE`/`P`/`EAF` kept for returning a tibble.
    /// Non-Parquet inputs (`.tsv`, `.sumstats.gz`, `.sspack`) fall back to the generic loader.
    pub fn load_ingest(
        path: &Path,
        n_col: &str,
        weights: &WeightsPanel,
        keep_strings: bool,
        keep_extra: bool,
    ) -> Result<Arc<Self>> {
        let is_parquet = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.eq_ignore_ascii_case("parquet"))
            .unwrap_or(false);
        let ss = if path.is_dir() || is_parquet {
            let opts = TidyGwasOpts {
                n_col: n_col.to_string(),
                keep_strings,
                keep_extra_cols: keep_extra,
                ..Default::default()
            };
            load_tidygwas(path, weights, &opts)?
        } else {
            load_sumstats_with_weights(path, n_col, true, Some(weights))?
        };
        Ok(Self::new(ss))
    }

    pub fn len(&self) -> usize {
        self.ss.keys.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn has_alleles(&self) -> bool {
        self.ss.a1.len() == self.len() && self.ss.a2.len() == self.len() && self.len() > 0
    }

    /// `weights row -> sumstats row` map for `wp` (cached per weights file on this handle).
    pub fn slots_for(&self, wp_path: &Path, wp: &WeightsPanel) -> Arc<Vec<u32>> {
        let (t, l) = cache::file_sig(wp_path);
        let cp = std::fs::canonicalize(wp_path).unwrap_or_else(|_| wp_path.to_path_buf());
        let key = (cp, t, l);
        if let Some((_, s)) = self.slots.lock().unwrap().iter().find(|(k, _)| *k == key) {
            return s.clone();
        }
        let stem = wp_path.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        let pre: Option<&[u32]> = if stem.starts_with("eur_w_ld") {
            self.ss.eur_idx.as_deref()
        } else if stem.starts_with("1000G_Phase3_weights_hm3") {
            self.ss.hm3_idx.as_deref()
        } else {
            None
        };
        let s = Arc::new(map_to_weights(&self.ss, wp, pre));
        let mut g = self.slots.lock().unwrap();
        if g.len() >= 4 {
            g.remove(0);
        }
        g.push((key, s.clone()));
        s
    }

    /// `RSID` strings: the stored originals when kept, else reconstructed `rs<digits>`
    /// (`None` for hashed non-rs keys).
    pub fn rsid_strings(&self) -> Vec<Option<String>> {
        if let Some(v) = &self.ss.rsid_strings {
            return v.iter().map(|s| Some(s.clone())).collect();
        }
        self.ss
            .keys
            .iter()
            .map(|&k| if k >> 63 == 0 { Some(format!("rs{k}")) } else { None })
            .collect()
    }

    pub fn allele_strings(keys: &[u64]) -> Vec<Option<String>> {
        keys.iter().map(|&k| decode_allele(k)).collect()
    }

    pub fn a1_strings(&self) -> Vec<Option<String>> {
        match &self.ss.a1_strings {
            Some(v) => v.iter().map(|s| Some(s.clone())).collect(),
            None => Self::allele_strings(&self.ss.a1),
        }
    }

    pub fn a2_strings(&self) -> Vec<Option<String>> {
        match &self.ss.a2_strings {
            Some(v) => v.iter().map(|s| Some(s.clone())).collect(),
            None => Self::allele_strings(&self.ss.a2),
        }
    }

    /// Optional extra numeric columns carried by the loader (`B`, `SE`, `P`, `EAF`).
    pub fn extra_b(&self) -> Option<&[f64]> {
        self.ss.b.as_deref()
    }
    pub fn extra_se(&self) -> Option<&[f64]> {
        self.ss.se.as_deref()
    }
    pub fn extra_p(&self) -> Option<&[f64]> {
        self.ss.p.as_deref()
    }
    pub fn extra_eaf(&self) -> Option<&[f64]> {
        self.ss.eaf.as_deref()
    }
}

/// Inverse of `allele_key` for alleles up to 7 bytes (`None` for hashed long alleles).
pub fn decode_allele(k: u64) -> Option<String> {
    if k >> 63 != 0 {
        return None;
    }
    let len = (k >> 56) as usize;
    if len > 7 {
        return None;
    }
    let bytes: Vec<u8> = (0..len).map(|i| ((k >> (i * 8)) & 0xff) as u8).collect();
    String::from_utf8(bytes).ok()
}

/// Map a `Sumstats` onto a weights panel's canonical rows (first occurrence wins).
pub fn map_to_weights(ss: &Sumstats, weights: &WeightsPanel, precomputed: Option<&[u32]>) -> Vec<u32> {
    let n_w = weights.keys.len();
    let mut slot = vec![u32::MAX; n_w];
    match precomputed {
        Some(idxs) if idxs.len() == ss.keys.len() => {
            for (si, &wi) in idxs.iter().enumerate() {
                if wi != u32::MAX && (wi as usize) < n_w && slot[wi as usize] == u32::MAX {
                    slot[wi as usize] = si as u32;
                }
            }
        }
        _ => {
            for (si, &k) in ss.keys.iter().enumerate() {
                if let Some(wi) = weights.lookup(k) {
                    if slot[wi as usize] == u32::MAX {
                        slot[wi as usize] = si as u32;
                    }
                }
            }
        }
    }
    slot
}

/// Validate array lengths when building from foreign (R) memory.
pub fn check_lengths(len: usize, parts: &[(&str, usize)]) -> Result<()> {
    for (name, l) in parts {
        if *l != len {
            bail!("column {name} has length {l}, expected {len}");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ldsr_core::reg::io::{allele_key, snp_key, RoSlice};

    #[test]
    fn allele_roundtrip() {
        for a in ["A", "C", "GT", "AAAAAAA"] {
            assert_eq!(decode_allele(allele_key(a.as_bytes())).as_deref(), Some(a));
        }
        assert!(decode_allele(allele_key(b"AAAAAAAAAA")).is_none());
    }

    #[test]
    fn slots_first_occurrence_wins() {
        let w = WeightsPanel::new(
            RoSlice::from_vec(vec![snp_key(b"rs1"), snp_key(b"rs2"), snp_key(b"rs3")]),
            RoSlice::from_vec(vec![1.0, 2.0, 3.0]),
        );
        let ss = make_sumstats(
            "t".into(),
            vec![snp_key(b"rs3"), snp_key(b"rs1"), snp_key(b"rs3")],
            vec![0.0; 3],
            vec![1.0; 3],
            vec![],
            vec![],
        );
        let s = map_to_weights(&ss, &w, None);
        assert_eq!(s, vec![1, u32::MAX, 0]);
        let h = SsHandle::new(ss);
        assert_eq!(h.rsid_strings()[1].as_deref(), Some("rs1"));
    }
}
