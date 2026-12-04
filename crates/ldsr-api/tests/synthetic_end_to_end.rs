//! Self-contained end-to-end test (no external data): synthetic weights Parquet -> handles ->
//! h2 / rg drivers, handle slot cache, process caches and table writers.

use arrow_array::{ArrayRef, Float64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use ldsr_api::handle::{make_sumstats, SsHandle};
use ldsr_api::run::{
    h2_table, rg_table, run_h2, run_h2_diff, run_rg_diff, run_rg_one_vs_many, run_rg_pairs,
    H2DiffOpts, H2Opts, RgOpts,
};
use ldsr_api::table::Format;
use ldsr_api::cache;
use ldsr_core::reg::io::{allele_key, snp_key};
use parquet::arrow::ArrowWriter;
use std::fs::File;
use std::path::PathBuf;
use std::sync::Arc;

const N_SNPS: usize = 6000;

fn lcg(state: &mut u64) -> f64 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*state >> 11) as f64) / ((1u64 << 53) as f64)
}

fn normal(state: &mut u64) -> f64 {
    let (u1, u2) = (lcg(state).max(1e-12), lcg(state));
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

fn write_weights(dir: &std::path::Path) -> PathBuf {
    let path = dir.join("synthetic_w_ld.parquet");
    let snps: Vec<String> = (1..=N_SNPS).map(|i| format!("rs{}", 1000 + i)).collect();
    let mut st = 7u64;
    let l2: Vec<f64> = (0..N_SNPS).map(|_| 1.0 + 20.0 * lcg(&mut st)).collect();
    let schema = Arc::new(Schema::new(vec![
        Field::new("SNP", DataType::Utf8, false),
        Field::new("L2", DataType::Float64, false),
    ]));
    let cols: Vec<ArrayRef> = vec![Arc::new(StringArray::from(snps)), Arc::new(Float64Array::from(l2))];
    let batch = RecordBatch::try_new(schema.clone(), cols).unwrap();
    let mut w = ArrowWriter::try_new(File::create(&path).unwrap(), schema, None).unwrap();
    w.write(&batch).unwrap();
    w.close().unwrap();
    path
}

fn trait_handle(name: &str, seed: u64, shared_signal: &[f64], flip_every: usize) -> Arc<SsHandle> {
    let mut st = seed;
    let keys: Vec<u64> = (1..=N_SNPS).map(|i| snp_key(format!("rs{}", 1000 + i).as_bytes())).collect();
    let z: Vec<f64> = (0..N_SNPS).map(|i| normal(&mut st) + 0.8 * shared_signal[i]).collect();
    let n = vec![50_000.0; N_SNPS];
    let (a1, a2): (Vec<u64>, Vec<u64>) = (0..N_SNPS)
        .map(|i| if flip_every > 0 && i % flip_every == 0 { (b"C", b"A") } else { (b"A", b"C") })
        .map(|(x, y)| (allele_key(x), allele_key(y)))
        .unzip();
    SsHandle::new(make_sumstats(name.to_string(), keys, z, n, a1, a2))
}

#[test]
fn h2_rg_on_synthetic_data() {
    let dir = std::env::temp_dir().join(format!("ldsr_api_e2e_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let wpath = write_weights(&dir);

    let mut st = 99u64;
    let shared: Vec<f64> = (0..N_SNPS).map(|_| normal(&mut st)).collect();
    let a = trait_handle("a", 1, &shared, 0);
    let b = trait_handle("b", 2, &shared, 0);
    // same data as `b` but with every 3rd SNP allele-flipped (Z unchanged => rg changes only via flip handling)
    let c = trait_handle("c", 3, &shared, 3);

    let opts = H2Opts { m: 5000.0, n_blocks: 20, ..H2Opts::default() };
    let res = run_h2(&[a.clone(), b.clone()], &wpath, &opts).unwrap();
    assert_eq!(res.len(), 2);
    for r in &res {
        assert!(r.h2.is_finite() && r.h2_se.is_finite() && r.int.is_finite());
        assert_eq!(r.n_snps, N_SNPS);
    }
    let t = h2_table(&["a".into(), "b".into()], &res, false);
    let mut buf = Vec::new();
    t.write(&mut buf, Format::Tsv).unwrap();
    let txt = String::from_utf8(buf).unwrap();
    assert!(txt.starts_with("trait\th2\th2_se\tint\tint_se\tmean_chi2\tlambda_gc\tn_snps\n"));
    assert_eq!(txt.lines().count(), 3);

    // process-lifetime cache: weights are loaded once and reused
    assert_eq!(cache::stats().0, 1);
    let again = run_h2(&[a.clone()], &wpath, &opts).unwrap();
    assert_eq!(again[0].h2, res[0].h2);
    assert_eq!(cache::stats().0, 1);

    let rg_opts = RgOpts { m: 5000.0, n_blocks: 20, ..RgOpts::default() };
    let rg = run_rg_one_vs_many(&a, &[b.clone(), c.clone()], &wpath, &rg_opts).unwrap();
    assert_eq!(rg.len(), 2);
    assert!(rg[0].rg.is_finite() && rg[0].n_snps == N_SNPS);
    // `c` has 1/3 of its alleles swapped: the flip path must keep all SNPs (A/C vs C/A are same SNP)
    assert_eq!(rg[1].n_snps, N_SNPS);

    let pairs = run_rg_pairs(&[a.clone(), b.clone()], &[(0, 1), (1, 0)], &wpath, &rg_opts).unwrap();
    assert!((pairs[0].rg - pairs[1].rg).abs() < 1e-6, "rg should be symmetric");
    let rows = vec![("a".to_string(), "b".to_string(), pairs[0].clone())];
    let mut buf = Vec::new();
    rg_table(&rows, true).write(&mut buf, Format::Json).unwrap();
    assert!(String::from_utf8(buf).unwrap().contains("\"h2_trait_se\""));

    // h2_diff: observed + liability scale, plus identical traits -> diff == 0, z/p == NaN
    let hd_opts = H2DiffOpts {
        m: 5000.0,
        pop_prev1: Some(0.01),
        sample_prev1: 0.35,
        pop_prev2: Some(0.02),
        sample_prev2: 0.5,
        n_blocks: 20,
        twostep: 30.0,
    };
    let hd = run_h2_diff(&a, &b, &wpath, &hd_opts).unwrap();
    assert_eq!(hd.n_snps, N_SNPS);
    assert_eq!(hd.h1_blocks.len(), 20);
    assert!((hd.diff - (hd.h2_1 - hd.h2_2)).abs() < 1e-12);
    assert!(hd.diff_se.is_finite() && hd.z.is_finite() && hd.p.is_finite());

    let hd_same = run_h2_diff(&a, &a, &wpath, &H2DiffOpts { m: 5000.0, n_blocks: 20, ..H2DiffOpts::default() }).unwrap();
    assert_eq!(hd_same.diff, 0.0);
    assert!(hd_same.z.is_nan() && hd_same.p.is_nan());

    // rg_diff: 4-way merge with allele flips + identical pairs
    let rd = run_rg_diff(&a, &b, &a, &c, &wpath, &rg_opts).unwrap();
    assert_eq!(rd.n_snps, N_SNPS);
    assert!((rd.diff - (rd.rg1 - rd.rg2)).abs() < 1e-12);
    assert!(rd.diff_se.is_finite() && rd.z.is_finite() && rd.p.is_finite());

    let rd_same = run_rg_diff(&a, &b, &a, &b, &wpath, &rg_opts).unwrap();
    assert_eq!(rd_same.diff, 0.0);
    assert!(rd_same.z.is_nan() && rd_same.p.is_nan());

    // handles without alleles must be rejected for rg
    let mut st2 = 5u64;
    let noal = SsHandle::new(make_sumstats(
        "noal".into(),
        (1..=N_SNPS).map(|i| snp_key(format!("rs{}", 1000 + i).as_bytes())).collect(),
        (0..N_SNPS).map(|_| normal(&mut st2)).collect(),
        vec![1e4; N_SNPS],
        vec![],
        vec![],
    ));
    assert!(run_rg_one_vs_many(&noal, &[a], &wpath, &rg_opts).is_err());

    cache::clear_all();
    assert_eq!(cache::stats(), (0, 0, 0));
    std::fs::remove_dir_all(&dir).ok();
}
