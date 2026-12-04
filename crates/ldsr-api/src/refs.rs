//! Reference-file discovery.
//!
//! Search order for a bundled reference file (`eur_w_ld.*`, `1000G_Phase3_weights_hm3_no_MHC.*`,
//! `common_snps.*`):
//! 1. explicit path / `--weights-dir` argument
//! 2. `LDSR_EXTDATA` (alias `LDSR_REF_DIR`) environment variable
//! 3. `<exe_dir>/inst/extdata`, `<exe_dir>/../inst/extdata`, `<exe_dir>/../share/ldsr-rs/extdata`,
//!    and the same relative to `<exe_dir>/../..` (cargo `target/release/`)
//! 4. `./inst/extdata`

use anyhow::{bail, Result};
use std::path::{Path, PathBuf};

pub const EUR_WEIGHTS: &[&str] = &["eur_w_ld.wpack", "eur_w_ld.parquet"];
pub const HM3_WEIGHTS: &[&str] = &[
    "1000G_Phase3_weights_hm3_no_MHC.wpack",
    "1000G_Phase3_weights_hm3_no_MHC.parquet",
];
pub const COMMON_SNPS: &[&str] = &["common_snps.bitmask", "common_snps.parquet"];

/// Default reference size `M` for `eur_w_ld` (1,173,569 SNPs with MAF > 5%).
pub const EUR_M: f64 = 1_173_569.0;

/// All candidate extdata directories, in priority order.
pub fn extdata_dirs(explicit: Option<&Path>) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(d) = explicit {
        dirs.push(d.to_path_buf());
    }
    for var in ["LDSR_EXTDATA", "LDSR_REF_DIR"] {
        if let Ok(v) = std::env::var(var) {
            if !v.trim().is_empty() {
                dirs.push(PathBuf::from(v));
            }
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(bin) = exe.parent() {
            dirs.push(bin.join("inst/extdata"));
            dirs.push(bin.join("extdata"));
            dirs.push(bin.join("../inst/extdata"));
            dirs.push(bin.join("../share/ldsr-rs/extdata"));
            dirs.push(bin.join("../../inst/extdata"));
            dirs.push(bin.join("../../../inst/extdata"));
        }
    }
    dirs.push(PathBuf::from("inst/extdata"));
    dirs
}

/// Resolve one reference file: `explicit` wins (must exist), else search [`extdata_dirs`].
pub fn resolve_ref_file(
    extdata: Option<&Path>,
    explicit: Option<&Path>,
    candidates: &[&str],
) -> Result<PathBuf> {
    if let Some(p) = explicit {
        if !p.exists() {
            bail!("Reference file does not exist: {}", p.display());
        }
        return Ok(p.to_path_buf());
    }
    for d in extdata_dirs(extdata) {
        for cand in candidates {
            let p = d.join(cand);
            if p.exists() {
                return Ok(p);
            }
        }
    }
    bail!(
        "Could not locate reference file ({}). Pass an explicit path, --weights-dir <DIR>, or set LDSR_EXTDATA.",
        candidates.join(" | ")
    )
}

/// Like [`resolve_ref_file`] but returns `None` when nothing is found.
pub fn find_ref_file(
    extdata: Option<&Path>,
    explicit: Option<&Path>,
    candidates: &[&str],
) -> Option<PathBuf> {
    resolve_ref_file(extdata, explicit, candidates).ok()
}

/// Split comma-separated and repeated list arguments into trimmed non-empty parts.
pub fn expand_list(args: &[String]) -> Vec<String> {
    args.iter()
        .flat_map(|s| s.split(','))
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string())
        .collect()
}

/// `--subset-annots` spec: a file with one name per line (`#` comments allowed) or a comma list.
pub fn parse_subset_annots(spec: Option<&str>) -> Result<Option<Vec<String>>> {
    let s = match spec {
        Some(v) if !v.trim().is_empty() => v.trim(),
        _ => return Ok(None),
    };
    let p = Path::new(s);
    if p.is_file() {
        let txt = std::fs::read_to_string(p)?;
        Ok(Some(
            txt.lines()
                .map(|l| l.trim())
                .filter(|l| !l.is_empty() && !l.starts_with('#'))
                .map(|l| l.to_string())
                .collect(),
        ))
    } else {
        Ok(Some(
            s.split(',')
                .map(|x| x.trim().to_string())
                .filter(|x| !x.is_empty())
                .collect(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expand_and_subset() {
        let v = expand_list(&["a,b".to_string(), " c ".to_string(), ",".to_string()]);
        assert_eq!(v, vec!["a", "b", "c"]);
        let s = parse_subset_annots(Some("x, y,,z")).unwrap().unwrap();
        assert_eq!(s, vec!["x", "y", "z"]);
        assert!(parse_subset_annots(None).unwrap().is_none());
    }

    #[test]
    fn explicit_missing_is_error() {
        assert!(resolve_ref_file(None, Some(Path::new("/nonexistent/zzz")), EUR_WEIGHTS).is_err());
    }
}
