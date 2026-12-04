//! Self-contained end-to-end integration tests for `ldsr-core`.
//!
//! Zero external files required — runs cleanly in CI via `cargo test --workspace`.

use arrow_array::{
    ArrayRef, BooleanArray, Float64Array, Int32Array, RecordBatch, StringArray,
};
use arrow_schema::{DataType, Field, Schema};
use ldsr_core::l2::runner::{run_l2, L2Args};
use ldsr_core::reg::io::{
    allele_key, compute_cross_overlap, compute_overlap_matrix, convert_to_ldsr_v2_bitmask,
    load_common_snps_bitmask, load_common_snps_mask, load_ld_dir, load_ld_dir_with_bitmask,
    load_sspack, load_tidygwas, load_weights, pack_common_snps_bitmask, pack_ld_dir_with_bitmask,
    pack_sumstats, pack_weights_v2, snp_key, CommonAnnotCol, RoSlice, Sumstats, TidyGwasOpts,
    WeightsPanel,
};
use ldsr_core::reg::math::{
    celltype_analysis_core, ldsc_h2_core, ldsc_rg_core, liability_h2, partition_h2_core,
};
use parquet::arrow::ArrowWriter;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "ldsr_core_e2e_{}_{}_{}",
            tag,
            std::process::id(),
            id
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        Self(p)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Deterministic xorshift64 PRNG for reproducible synthetic data.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64)
    }
    fn next_normal(&mut self) -> f64 {
        let u1 = self.next_f64().clamp(1e-12, 1.0 - 1e-12);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

fn write_parquet_batch(path: &Path, schema: Arc<Schema>, cols: Vec<ArrayRef>) {
    if let Some(p) = path.parent() {
        fs::create_dir_all(p).unwrap();
    }
    let batch = RecordBatch::try_new(schema.clone(), cols).unwrap();
    let f = File::create(path).unwrap();
    let mut w = ArrowWriter::try_new(f, schema, None).unwrap();
    w.write(&batch).unwrap();
    w.close().unwrap();
}

/// Write a valid PLINK 1.9 SNP-major `.bed`/`.bim`/`.fam` with `m` SNPs and `n` individuals.
fn write_synthetic_plink(prefix: &Path, chr: u32, m: usize, n: usize, seed: u64) -> Vec<String> {
    let mut rng = Rng::new(seed);
    let fam_path = PathBuf::from(format!("{}.fam", prefix.display()));
    let bim_path = PathBuf::from(format!("{}.bim", prefix.display()));
    let bed_path = PathBuf::from(format!("{}.bed", prefix.display()));

    let mut fam = File::create(&fam_path).unwrap();
    for i in 0..n {
        writeln!(fam, "F{i}\tI{i}\t0\t0\t1\t-9").unwrap();
    }

    let mut snps = Vec::with_capacity(m);
    let mut bim = File::create(&bim_path).unwrap();
    for j in 0..m {
        let rs = format!("rs{}", 100000 + j);
        let cm = (j as f64) * 0.004;
        let bp = 1_000_000 + (j as u64) * 500;
        writeln!(bim, "{chr}\t{rs}\t{cm:.6}\t{bp}\tA\tG").unwrap();
        snps.push(rs);
    }

    let bytes_per_snp = (n + 3) / 4;
    let mut bed = File::create(&bed_path).unwrap();
    bed.write_all(&[0x6c, 0x1b, 0x01]).unwrap(); // PLINK SNP-major magic
    // Build correlated genotypes with MAF ~ 0.25-0.45 so all SNPs pass MAF > 0.05
    let mut prev_g = vec![0u8; n];
    for j in 0..m {
        let mut row_bytes = vec![0u8; bytes_per_snp];
        let mut cur_g = vec![0u8; n];
        for i in 0..n {
            let g = if j > 0 && rng.next_f64() < 0.65 {
                prev_g[i]
            } else {
                let r = rng.next_f64();
                if r < 0.35 {
                    0 // hom A1 -> PLINK code 0b00
                } else if r < 0.80 {
                    2 // het -> PLINK code 0b10
                } else {
                    3 // hom A2 -> PLINK code 0b11
                }
            };
            cur_g[i] = g;
            row_bytes[i / 4] |= (g & 0x03) << ((i % 4) * 2);
        }
        // Guarantee non-monomorphic and MAF > 0.05
        for i in 0..(n / 5).max(4) {
            let g = if i % 2 == 0 { 0u8 } else { 3u8 };
            cur_g[i] = g;
            let shift = (i % 4) * 2;
            row_bytes[i / 4] = (row_bytes[i / 4] & !(0x03 << shift)) | (g << shift);
        }
        prev_g = cur_g;
        bed.write_all(&row_bytes).unwrap();
    }
    snps
}

#[test]
fn test_wpack_v2_and_common_bitmask_roundtrip() {
    let tmp = TempDir::new("wpack_bitmask");
    let n = 4096usize;
    let snps: Vec<String> = (0..n).map(|i| format!("rs{}", 5000 + i * 3)).collect();
    let l2: Vec<f64> = (0..n).map(|i| 1.5 + (i % 37) as f64 * 0.25).collect();

    let w_pq = tmp.path().join("weights.parquet");
    write_parquet_batch(
        &w_pq,
        Arc::new(Schema::new(vec![
            Field::new("SNP", DataType::Utf8, false),
            Field::new("L2", DataType::Float64, false),
        ])),
        vec![
            Arc::new(StringArray::from(snps.clone())) as ArrayRef,
            Arc::new(Float64Array::from(l2.clone())) as ArrayRef,
        ],
    );

    let wp_pq = load_weights(&w_pq).unwrap();
    assert_eq!(wp_pq.len(), n);

    let w_pack = tmp.path().join("weights.wpack");
    pack_weights_v2(&wp_pq, &w_pack).unwrap();
    let wp_mm = load_weights(&w_pack).unwrap();
    assert_eq!(wp_mm.len(), n);

    for i in 0..n {
        let k = snp_key(snps[i].as_bytes());
        assert_eq!(wp_mm.lookup(k), Some(i as u32));
        assert!((wp_mm.l2[i] - l2[i]).abs() < 1e-15);
    }
    assert_eq!(wp_mm.lookup(snp_key(b"rs999999999")), None);

    // Common SNPs bitmask roundtrip
    let n_ref = 1000usize;
    let mask_bools: Vec<bool> = (0..n_ref).map(|i| i % 3 != 0).collect();
    let expected_common = mask_bools.iter().filter(|&&b| b).count();
    let cm_pq = tmp.path().join("common_snps.parquet");
    write_parquet_batch(
        &cm_pq,
        Arc::new(Schema::new(vec![Field::new(
            "common",
            DataType::Boolean,
            false,
        )])),
        vec![Arc::new(BooleanArray::from(mask_bools.clone())) as ArrayRef],
    );

    let cm_bm_path = tmp.path().join("common_snps.bitmask");
    let (tot, n_comm) = pack_common_snps_bitmask(&cm_pq, &cm_bm_path).unwrap();
    assert_eq!(tot, n_ref);
    assert_eq!(n_comm, expected_common);

    let bm = load_common_snps_bitmask(&cm_bm_path).unwrap();
    assert_eq!(bm.n_total, n_ref);
    assert_eq!(bm.n_common, expected_common);
    for (i, &want) in mask_bools.iter().enumerate() {
        assert_eq!(bm.is_common(i), want);
    }
    let (vec_b, vec_nc) = load_common_snps_mask(&cm_bm_path).unwrap();
    assert_eq!(vec_nc, expected_common);
    assert_eq!(vec_b, mask_bools);
}

#[test]
fn test_tidygwas_qc_and_h2_rg_pipeline() {
    let tmp = TempDir::new("tidygwas_h2_rg");
    let mut rng = Rng::new(42);
    let n_clean = 600usize;
    let mut w_snps = Vec::with_capacity(n_clean + 20);
    let mut w_l2 = Vec::with_capacity(n_clean + 20);
    for i in 0..(n_clean + 20) {
        w_snps.push(format!("rs{}", 10000 + i));
        w_l2.push(1.0 + 15.0 * rng.next_f64());
    }
    let w_keys: Vec<u64> = w_snps.iter().map(|s| snp_key(s.as_bytes())).collect();
    let wp = WeightsPanel::new(RoSlice::from_vec(w_keys), RoSlice::from_vec(w_l2.clone()));

    // Write hive partitions CHR=1..3 inside <root>/tidyGWAS_hivestyle/
    let tg_root = tmp.path().join("trait1");
    let hive = tg_root.join("tidyGWAS_hivestyle");
    let schema = Arc::new(Schema::new(vec![
        Field::new("RSID", DataType::Utf8, true),
        Field::new("EffectAllele", DataType::Utf8, true),
        Field::new("OtherAllele", DataType::Utf8, true),
        Field::new("Z", DataType::Float64, true),
        Field::new("B", DataType::Float64, true),
        Field::new("SE", DataType::Float64, true),
        Field::new("P", DataType::Float64, true),
        Field::new("N", DataType::Int32, true),
        Field::new("CaseN", DataType::Int32, true),
        Field::new("ControlN", DataType::Int32, true),
        Field::new("INFO", DataType::Float64, true),
        Field::new("EAF", DataType::Float64, true),
        Field::new("indel", DataType::Boolean, true),
        Field::new("multi_allelic", DataType::Boolean, true),
    ]));

    let mut expected_z = Vec::with_capacity(n_clean);
    for chr in 1..=3usize {
        let mut rsid: Vec<Option<String>> = Vec::new();
        let mut a1: Vec<Option<String>> = Vec::new();
        let mut a2: Vec<Option<String>> = Vec::new();
        let mut z: Vec<Option<f64>> = Vec::new();
        let mut b: Vec<Option<f64>> = Vec::new();
        let mut se: Vec<Option<f64>> = Vec::new();
        let mut p: Vec<Option<f64>> = Vec::new();
        let mut n_col: Vec<Option<i32>> = Vec::new();
        let mut cn: Vec<Option<i32>> = Vec::new();
        let mut kn: Vec<Option<i32>> = Vec::new();
        let mut info: Vec<Option<f64>> = Vec::new();
        let mut eaf: Vec<Option<f64>> = Vec::new();
        let mut indel: Vec<Option<bool>> = Vec::new();
        let mut ma: Vec<Option<bool>> = Vec::new();

        let lo = (chr - 1) * 200;
        let hi = chr * 200;
        for i in lo..hi {
            let l2i = w_l2[i];
            let sd = (1.0 + 0.30 * 50000.0 * l2i / 1000.0).sqrt();
            let zi = rng.next_normal() * sd;
            expected_z.push(zi);
            rsid.push(Some(w_snps[i].clone()));
            a1.push(Some("A".into()));
            a2.push(Some("G".into()));
            // Test B/SE fallback when Z is NULL on every 25th row
            if i % 25 == 0 {
                z.push(None);
                b.push(Some(zi * 0.01));
                se.push(Some(0.01));
            } else {
                z.push(Some(zi));
                b.push(Some(zi * 0.01));
                se.push(Some(0.01));
            }
            p.push(Some(0.05));
            n_col.push(Some(50000));
            cn.push(Some(20000));
            kn.push(Some(30000));
            info.push(Some(0.97));
            eaf.push(Some(0.30));
            indel.push(Some(false));
            ma.push(Some(false));
        }

        // Inject QC traps on CHR=1
        if chr == 1 {
            let mut push_trap = |rs: Option<&str>,
                                 ea: &str,
                                 oa: &str,
                                 zv: f64,
                                 nv: i32,
                                 iv: f64,
                                 ev: f64,
                                 ind: bool,
                                 m_a: bool| {
                rsid.push(rs.map(|s| s.to_string()));
                a1.push(Some(ea.into()));
                a2.push(Some(oa.into()));
                z.push(Some(zv));
                b.push(Some(zv * 0.01));
                se.push(Some(0.01));
                p.push(Some(0.5));
                n_col.push(Some(nv));
                cn.push(Some(nv / 2));
                kn.push(Some(nv / 2));
                info.push(Some(iv));
                eaf.push(Some(ev));
                indel.push(Some(ind));
                ma.push(Some(m_a));
            };
            // 1. NULL RSID
            push_trap(None, "A", "G", 1.0, 50000, 0.99, 0.3, false, false);
            // 2. Non-HM3 RSID
            push_trap(Some("rs888888888"), "A", "G", 1.0, 50000, 0.99, 0.3, false, false);
            // 3. INFO == 0.90 (strict > drops boundary!)
            push_trap(Some(&w_snps[n_clean]), "A", "G", 1.0, 50000, 0.90, 0.3, false, false);
            // 4. EAF == 0.01 (strict > drops boundary!)
            push_trap(Some(&w_snps[n_clean + 1]), "A", "G", 1.0, 50000, 0.99, 0.01, false, false);
            // 5. EAF == 0.99 (strict < drops boundary!)
            push_trap(Some(&w_snps[n_clean + 2]), "A", "G", 1.0, 50000, 0.99, 0.99, false, false);
            // 6. Strand-ambiguous A/T and C/G
            push_trap(Some(&w_snps[n_clean + 3]), "A", "T", 1.0, 50000, 0.99, 0.3, false, false);
            push_trap(Some(&w_snps[n_clean + 4]), "C", "G", 1.0, 50000, 0.99, 0.3, false, false);
            // 7. Indel & multi-allelic
            push_trap(Some(&w_snps[n_clean + 5]), "A", "G", 1.0, 50000, 0.99, 0.3, true, false);
            push_trap(Some(&w_snps[n_clean + 6]), "A", "G", 1.0, 50000, 0.99, 0.3, false, true);
            // 8. Low N (< round(50000 / 1.5) = 33333)
            push_trap(Some(&w_snps[n_clean + 7]), "A", "G", 1.0, 20000, 0.99, 0.3, false, false);
            // 9. Duplicate of rs10000 (first occurrence kept)
            push_trap(Some(&w_snps[0]), "A", "G", 99.0, 50000, 0.99, 0.3, false, false);
        }

        let part_path = hive.join(format!("CHR={chr}/part-0.parquet"));
        write_parquet_batch(
            &part_path,
            schema.clone(),
            vec![
                Arc::new(StringArray::from(rsid)) as ArrayRef,
                Arc::new(StringArray::from(a1)) as ArrayRef,
                Arc::new(StringArray::from(a2)) as ArrayRef,
                Arc::new(Float64Array::from(z)) as ArrayRef,
                Arc::new(Float64Array::from(b)) as ArrayRef,
                Arc::new(Float64Array::from(se)) as ArrayRef,
                Arc::new(Float64Array::from(p)) as ArrayRef,
                Arc::new(Int32Array::from(n_col)) as ArrayRef,
                Arc::new(Int32Array::from(cn)) as ArrayRef,
                Arc::new(Int32Array::from(kn)) as ArrayRef,
                Arc::new(Float64Array::from(info)) as ArrayRef,
                Arc::new(Float64Array::from(eaf)) as ArrayRef,
                Arc::new(BooleanArray::from(indel)) as ArrayRef,
                Arc::new(BooleanArray::from(ma)) as ArrayRef,
            ],
        );
    }

    // Auto-discovers <root>/tidyGWAS_hivestyle/
    let opts = TidyGwasOpts {
        keep_strings: true,
        keep_extra_cols: true,
        ..Default::default()
    };
    let ss1 = load_tidygwas(&tg_root, &wp, &opts).unwrap();
    assert_eq!(ss1.len(), n_clean, "All 11 QC traps must be dropped, keeping exact clean SNPs");
    assert_eq!(ss1.rsid_strings.as_ref().unwrap().len(), n_clean);
    assert!(ss1.b.is_some() && ss1.se.is_some() && ss1.p.is_some() && ss1.eaf.is_some());
    for i in 0..n_clean {
        assert!((ss1.z[i] - expected_z[i]).abs() < 1e-12);
    }

    // Verify CaseN + ControlN -> EffectiveN fallback: 4 / (1/20000 + 1/30000) = 48000
    let opts_eff = TidyGwasOpts {
        n_col: "EffectiveN".to_string(),
        ..Default::default()
    };
    let ss_eff = load_tidygwas(&tg_root, &wp, &opts_eff).unwrap();
    assert_eq!(ss_eff.len(), n_clean);
    assert!((ss_eff.n[0] - 48000.0).abs() < 1e-9);

    // Pack sumstats to .sspack and roundtrip
    let ssp_path = tmp.path().join("ss1.sspack");
    pack_sumstats(&ss1, &wp, &wp, &ssp_path).unwrap();
    let ss1_packed = load_sspack(&ssp_path).unwrap();
    assert_eq!(ss1_packed.len(), n_clean);
    assert!(ss1_packed.eur_idx.is_some());

    // Run univariate h2 + liability scale
    let ld_sub: Vec<f64> = w_l2[..n_clean].to_vec();
    let h2 = ldsc_h2_core(
        &ss1.z,
        &ld_sub,
        &ld_sub,
        &ss1.n,
        1000.0,
        20,
        Some(0.01),
        0.5,
        30.0,
    )
    .unwrap();
    assert!(h2.h2.is_finite() && h2.h2_se > 0.0 && h2.int.is_finite());
    let expected_lia = liability_h2(h2.h2, 0.01, 0.5);
    assert!((h2.lia_h2.unwrap() - expected_lia).abs() < 1e-14);

    // Run bivariate rg with trait2 correlated with trait1 (and verify exact allele-flip invariance)
    let z2: Vec<f64> = ss1
        .z
        .iter()
        .map(|&z1| 0.7 * z1 + 0.7 * rng.next_normal())
        .collect();
    let z2_neg: Vec<f64> = z2.iter().map(|&v| -v).collect();
    let rg_same =
        ldsc_rg_core(&ss1.z, &ss1.n, &z2, &ss1.n, &ld_sub, &ld_sub, 1000.0, 20, 30.0).unwrap();
    let rg_flip = ldsc_rg_core(
        &ss1.z, &ss1.n, &z2_neg, &ss1.n, &ld_sub, &ld_sub, 1000.0, 20, 30.0,
    )
    .unwrap();
    assert!(rg_same.rg > 0.2 && rg_same.rg.is_finite() && rg_same.rg_se > 0.0);
    assert!((rg_same.rg + rg_flip.rg).abs() < 1e-12);
    assert!((rg_same.rg_se - rg_flip.rg_se).abs() < 1e-12);
}

#[test]
fn test_v1_v2_packed_nonbinary_and_celltype_parity() {
    let tmp = TempDir::new("v1_v2_packed");
    let mut rng = Rng::new(12345);
    let n_snps = 500usize;
    let n_ref = 1000usize;
    let snps: Vec<String> = (0..n_snps).map(|i| format!("rs{}", 20000 + i)).collect();
    let ref_snps: Vec<String> = (0..n_ref).map(|i| format!("rs{}", 20000 + i)).collect();

    // Common mask: 700 of 1000 SNPs are common
    let common_mask: Vec<bool> = (0..n_ref).map(|i| i % 10 < 7).collect();
    let cm_pq = tmp.path().join("common.parquet");
    write_parquet_batch(
        &cm_pq,
        Arc::new(Schema::new(vec![Field::new(
            "common",
            DataType::Boolean,
            false,
        )])),
        vec![Arc::new(BooleanArray::from(common_mask.clone())) as ArrayRef],
    );
    let cm_bm_path = tmp.path().join("common.bitmask");
    pack_common_snps_bitmask(&cm_pq, &cm_bm_path).unwrap();
    let cm_bm = load_common_snps_bitmask(&cm_bm_path).unwrap();

    // Weights panel
    let w_l2: Vec<f64> = (0..n_snps).map(|_| 1.0 + 10.0 * rng.next_f64()).collect();
    let w_keys: Vec<u64> = snps.iter().map(|s| snp_key(s.as_bytes())).collect();
    let wp = WeightsPanel::new(RoSlice::from_vec(w_keys), RoSlice::from_vec(w_l2.clone()));

    // Build synthetic v1 dir with 4 annotations:
    // base (all 1s binary), binA (binary), countB (integer counts 0..25), binC (sparse binary)
    let ann_names = vec![
        "base".to_string(),
        "binA".to_string(),
        "countB".to_string(),
        "binC".to_string(),
    ];
    let mut ref_cols_i32: Vec<Vec<i32>> = vec![Vec::with_capacity(n_ref); 4];
    for r in 0..n_ref {
        ref_cols_i32[0].push(1);
        ref_cols_i32[1].push(if r % 3 == 0 { 1 } else { 0 });
        ref_cols_i32[2].push(((r * 7) % 26) as i32); // non-binary multi-integer counts 0..25!
        ref_cols_i32[3].push(if r % 11 == 0 { 1 } else { 0 });
    }
    let m50: Vec<f64> = (0..4)
        .map(|c| {
            ref_cols_i32[c]
                .iter()
                .enumerate()
                .filter(|&(r, _)| common_mask[r])
                .map(|(_, &v)| v as f64)
                .sum()
        })
        .collect();
    let m_all: Vec<f64> = (0..4)
        .map(|c| ref_cols_i32[c].iter().map(|&v| v as f64).sum())
        .collect();

    let mut ld_cols_f64: Vec<Vec<f64>> = vec![Vec::with_capacity(n_snps); 4];
    for _i in 0..n_snps {
        let base_l = 5.0 + 10.0 * rng.next_f64();
        ld_cols_f64[0].push(base_l);
        ld_cols_f64[1].push(base_l * (0.2 + 0.3 * rng.next_f64()));
        ld_cols_f64[2].push(base_l * (1.0 + 4.0 * rng.next_f64()));
        ld_cols_f64[3].push(base_l * (0.05 + 0.15 * rng.next_f64()));
    }

    let v1_dir = tmp.path().join("model_v1");
    write_parquet_batch(
        &v1_dir.join("annot.parquet"),
        Arc::new(Schema::new(vec![
            Field::new("annot", DataType::Utf8, false),
            Field::new("m50", DataType::Float64, false),
            Field::new("m", DataType::Float64, false),
        ])),
        vec![
            Arc::new(StringArray::from(ann_names.clone())) as ArrayRef,
            Arc::new(Float64Array::from(m50.clone())) as ArrayRef,
            Arc::new(Float64Array::from(m_all.clone())) as ArrayRef,
        ],
    );
    let mut ld_fields = vec![Field::new("SNP", DataType::Utf8, false)];
    let mut ld_arrs: Vec<ArrayRef> = vec![Arc::new(StringArray::from(snps.clone()))];
    let mut ar_fields = vec![Field::new("SNP", DataType::Utf8, false)];
    let mut ar_arrs: Vec<ArrayRef> = vec![Arc::new(StringArray::from(ref_snps.clone()))];
    for c in 0..4 {
        ld_fields.push(Field::new(&ann_names[c], DataType::Float64, false));
        ld_arrs.push(Arc::new(Float64Array::from(ld_cols_f64[c].clone())));
        ar_fields.push(Field::new(&ann_names[c], DataType::Int32, false));
        ar_arrs.push(Arc::new(Int32Array::from(ref_cols_i32[c].clone())));
    }
    write_parquet_batch(&v1_dir.join("ld.parquet"), Arc::new(Schema::new(ld_fields)), ld_arrs);
    write_parquet_batch(
        &v1_dir.join("annot_ref.parquet"),
        Arc::new(Schema::new(ar_fields)),
        ar_arrs,
    );

    // Convert v1 -> v2 (shard_size = 2 -> 2 shards, mixed binary + non-binary!) and -> .ldsrpack
    let v2_dir = tmp.path().join("model_v2");
    let (na, nsh) = convert_to_ldsr_v2_bitmask(&v1_dir, &v2_dir, Some(&cm_bm), 2).unwrap();
    assert_eq!(na, 4);
    assert_eq!(nsh, 2);
    assert!(v2_dir.join("annot_ref_bits.parquet").exists());
    assert!(v2_dir.join("annot_ref.parquet").exists());

    let packed_path = tmp.path().join("model.ldsrpack");
    pack_ld_dir_with_bitmask(&v1_dir, &wp, Some(&cm_bm), &packed_path).unwrap();

    // Load all 3 formats (note: v2 loads WITHOUT common_snps!)
    let d_v1 = load_ld_dir_with_bitmask(&v1_dir, None, true, Some(&cm_bm)).unwrap();
    let d_v2 = load_ld_dir(&v2_dir, None, true, None).unwrap();
    let d_pk = load_ld_dir(&packed_path, None, true, None).unwrap();

    // Verify exact overlap matrix across v1, v2, packed (including countB 0..25!)
    let ov_v1 = compute_overlap_matrix(
        &d_v1.common_annots.as_ref().unwrap().iter().collect::<Vec<_>>(),
        d_v1.n_common_snps,
    );
    let ov_v2 = compute_overlap_matrix(
        &d_v2.common_annots.as_ref().unwrap().iter().collect::<Vec<_>>(),
        d_v2.n_common_snps,
    );
    let ov_pk = d_pk.intra_overlap.as_ref().unwrap().as_slice();
    for k in 0..16 {
        assert!((ov_v1[k] - ov_v2[k]).abs() < 1e-12);
        assert!((ov_v1[k] - ov_pk[k]).abs() < 1e-12);
    }

    // Generate synthetic chi2 and run partition_h2_core on v1, v2, packed
    let n_vec = vec![100_000.0; n_snps];
    let y: Vec<f64> = (0..n_snps)
        .map(|i| {
            let mu = 1.0 + 0.02 * ld_cols_f64[0][i] + 0.05 * ld_cols_f64[1][i];
            let z = rng.next_normal() * mu.sqrt();
            z * z
        })
        .collect();

    let run_ph2 = |d: &ldsr_core::reg::io::LdDirData, ov: &[f64]| {
        let cols: Vec<&[f64]> = d.ld_cols.iter().map(|c| c.as_slice()).collect();
        partition_h2_core(
            &d.annot_names,
            &cols,
            &d.m50,
            &y,
            &w_l2,
            &n_vec,
            20,
            Some(ov),
            Some(d.n_common_snps as f64),
            true,
        )
        .unwrap()
    };
    let r_v1 = run_ph2(&d_v1, &ov_v1);
    let r_v2 = run_ph2(&d_v2, &ov_v2);
    let r_pk = run_ph2(&d_pk, ov_pk);

    for i in 0..4 {
        // v1 vs .ldsrpack: exact f64 (< 1e-12)
        assert!((r_v1[i].coef - r_pk[i].coef).abs() < 1e-12);
        assert!((r_v1[i].coef_se - r_pk[i].coef_se).abs() < 1e-12);
        assert!((r_v1[i].z - r_pk[i].z).abs() < 1e-12);
        assert!((r_v1[i].enrich.unwrap() - r_pk[i].enrich.unwrap()).abs() < 1e-12);
        // v1 vs f32 v2: tight f32 parity (< 1e-4 on Z)
        assert!((r_v1[i].z - r_v2[i].z).abs() < 1e-4);
    }

    // Verify celltype_analysis_core vs naive loop partition_h2_core (2 base + 2 celltypes)
    let base_cols: Vec<&[f64]> = d_v1.ld_cols[0..2].iter().map(|c| c.as_slice()).collect();
    let ct_cols: Vec<&[f64]> = d_v1.ld_cols[2..4].iter().map(|c| c.as_slice()).collect();
    let ct_res = celltype_analysis_core(
        &d_v1.annot_names[0..2],
        &base_cols,
        &d_v1.m50[0..2],
        &d_v1.annot_names[2..4],
        &ct_cols,
        &d_v1.m50[2..4],
        &y,
        &w_l2,
        &n_vec,
        20,
        None,
        None,
        None,
        None,
    )
    .unwrap();
    assert_eq!(ct_res.len(), 2);
    for (ci, ct_row) in ct_res.iter().enumerate() {
        let mut names_i = d_v1.annot_names[0..2].to_vec();
        names_i.push(d_v1.annot_names[2 + ci].clone());
        let mut cols_i = base_cols.clone();
        cols_i.push(ct_cols[ci]);
        let mut m_i = d_v1.m50[0..2].to_vec();
        m_i.push(d_v1.m50[2 + ci]);
        let naive = partition_h2_core(
            &names_i, &cols_i, &m_i, &y, &w_l2, &n_vec, 20, None, None, false,
        )
        .unwrap();
        let target = &naive[2];
        assert!((ct_row.coef - target.coef).abs() < 1e-12);
        assert!((ct_row.coef_se - target.coef_se).abs() < 1e-12);
        assert!((ct_row.z - target.z).abs() < 1e-11);
        assert!((ct_row.tot - target.tot).abs() < 1e-12);
    }

    // Cross-overlap check with mixed bitset/dense
    let a_refs: Vec<&CommonAnnotCol> = d_v1.common_annots.as_ref().unwrap()[0..2].iter().collect();
    let b_refs: Vec<&CommonAnnotCol> = d_v1.common_annots.as_ref().unwrap()[2..4].iter().collect();
    let cross = compute_cross_overlap(&a_refs, &b_refs, d_v1.n_common_snps);
    assert!((cross[0] - ov_v1[2]).abs() < 1e-12);
    assert!((cross[3] - ov_v1[7]).abs() < 1e-12);
}

#[test]
fn test_bed_to_ldsr_v2_to_partition_h2_end_to_end() {
    let tmp = TempDir::new("bed_v2_ph2");
    let bfile_prefix = tmp.path().join("synth_chr22");
    let m = 300usize;
    let snps = write_synthetic_plink(&bfile_prefix, 22, m, 64, 999);

    // Multi-category BED file (with overlapping intervals to also exercise --nomerge counts!)
    let bed_path = tmp.path().join("peaks.bed");
    {
        let mut f = File::create(&bed_path).unwrap();
        // base covers all SNPs
        writeln!(f, "chr22\t999000\t1200000\tbase").unwrap();
        // enhancer1 covers first half + overlapping sub-region
        writeln!(f, "chr22\t1000000\t1075000\tenhancer1").unwrap();
        writeln!(f, "chr22\t1010000\t1050000\tenhancer1").unwrap();
        // enhancer2 covers second half (zero overlap with enhancer1 except boundary)
        writeln!(f, "chr22\t1080000\t1145000\tenhancer2").unwrap();
    }

    // 1. Binary BED -> --out-format ldsr-v2
    let v2_bin = tmp.path().join("out_v2_bin");
    let mut args = L2Args::default();
    args.bfile = Some(bfile_prefix.to_string_lossy().into_owned());
    args.bed_files = vec![bed_path.to_string_lossy().into_owned()];
    args.bed_label_col = Some(4);
    args.ld_wind_snps = Some(20);
    args.out_format = Some("ldsr-v2".to_string());
    args.out = v2_bin.to_string_lossy().into_owned();
    args.all_snps = true;
    args.threads = Some(2);
    run_l2(args).unwrap();

    assert!(v2_bin.join("annot.parquet").exists());
    assert!(v2_bin.join("ld/shard_000.parquet").exists());
    assert!(v2_bin.join("annot_ref_bits.parquet").exists());

    // Load directly without common_snps and run partition_h2_core!
    let ld_bin = load_ld_dir(&v2_bin, None, true, None).unwrap();
    assert_eq!(ld_bin.annot_names.len(), 3);
    let ov_bin = compute_overlap_matrix(
        &ld_bin.common_annots.as_ref().unwrap().iter().collect::<Vec<_>>(),
        ld_bin.n_common_snps,
    );

    let mut rng = Rng::new(777);
    let y: Vec<f64> = (0..m).map(|_| { let z = rng.next_normal(); z * z }).collect();
    let w_ld: Vec<f64> = ld_bin.ld_cols[0].iter().map(|&v| v.max(1.0)).collect();
    let n_vec = vec![50_000.0; m];
    let cols: Vec<&[f64]> = ld_bin.ld_cols.iter().map(|c| c.as_slice()).collect();
    let rows = partition_h2_core(
        &ld_bin.annot_names,
        &cols,
        &ld_bin.m50,
        &y,
        &w_ld,
        &n_vec,
        15,
        Some(&ov_bin),
        Some(ld_bin.n_common_snps as f64),
        true,
    )
    .unwrap();
    assert_eq!(rows.len(), 3);
    for r in &rows {
        assert!(r.coef.is_finite() && r.coef_se.is_finite() && r.tot.is_finite());
        assert!(r.prop_snps.unwrap().is_finite() && r.enrich.unwrap().is_finite());
    }

    // 2. Non-binary (--nomerge) BED -> --out-format ldsr-v2 (writes both annot_ref_bits + annot_ref!)
    let v2_cnt = tmp.path().join("out_v2_nomerge");
    let mut args2 = L2Args::default();
    args2.bfile = Some(bfile_prefix.to_string_lossy().into_owned());
    args2.bed_files = vec![bed_path.to_string_lossy().into_owned()];
    args2.bed_label_col = Some(4);
    args2.nomerge = true;
    args2.ld_wind_snps = Some(20);
    args2.out_format = Some("ldsr-v2".to_string());
    args2.out = v2_cnt.to_string_lossy().into_owned();
    args2.all_snps = true;
    args2.threads = Some(2);
    run_l2(args2).unwrap();

    assert!(v2_cnt.join("annot_ref_bits.parquet").exists());
    assert!(v2_cnt.join("annot_ref.parquet").exists());
    let ld_cnt = load_ld_dir(&v2_cnt, None, true, None).unwrap();
    assert_eq!(ld_cnt.annot_names.len(), 3);
    assert!(ld_cnt
        .common_annots
        .as_ref()
        .unwrap()
        .iter()
        .any(|c| matches!(c, CommonAnnotCol::Dense(_))));
    let _ = snps;
    let _ = Sumstats::from_arrays("dummy".into(), vec![], vec![], vec![], vec![], vec![]);
    let _ = allele_key(b"A");
}

#[test]
fn test_edge_cases_missing_info_eaf_and_zero_overlap() {
    let tmp = TempDir::new("edge_cases");
    let mut rng = Rng::new(314159);
    let n = 300usize;
    let snps: Vec<String> = (0..n).map(|i| format!("rs{}", 70000 + i)).collect();
    let w_keys: Vec<u64> = snps.iter().map(|s| snp_key(s.as_bytes())).collect();
    let w_l2: Vec<f64> = (0..n).map(|_| 1.0 + 8.0 * rng.next_f64()).collect();
    let wp = WeightsPanel::new(RoSlice::from_vec(w_keys), RoSlice::from_vec(w_l2.clone()));

    // 1. tidyGWAS hive with NO INFO and NO EAF columns (like smoke_indels_qc!)
    let hive = tmp.path().join("no_info_eaf/CHR=1/part-0.parquet");
    let z_vals: Vec<f64> = (0..n).map(|_| rng.next_normal()).collect();
    write_parquet_batch(
        &hive,
        Arc::new(Schema::new(vec![
            Field::new("RSID", DataType::Utf8, false),
            Field::new("EffectAllele", DataType::Utf8, false),
            Field::new("OtherAllele", DataType::Utf8, false),
            Field::new("Z", DataType::Float64, false),
            Field::new("N", DataType::Int32, false),
        ])),
        vec![
            Arc::new(StringArray::from(snps.clone())) as ArrayRef,
            Arc::new(StringArray::from(vec!["C"; n])) as ArrayRef,
            Arc::new(StringArray::from(vec!["T"; n])) as ArrayRef,
            Arc::new(Float64Array::from(z_vals.clone())) as ArrayRef,
            Arc::new(Int32Array::from(vec![25_000; n])) as ArrayRef,
        ],
    );
    let ss = load_tidygwas(&tmp.path().join("no_info_eaf"), &wp, &TidyGwasOpts::default()).unwrap();
    assert_eq!(ss.len(), n);

    // 2. Single-annotation partition_h2 (k = 1) + zero-overlap two-annotation partition_h2
    let y: Vec<f64> = z_vals.iter().map(|&z| z * z).collect();
    let n_vec = vec![25_000.0; n];
    let c0: Vec<f64> = (0..n).map(|i| 1.0 + (i % 7) as f64).collect();
    let c1: Vec<f64> = (0..n).map(|i| if i % 2 == 0 { 1.0 } else { 0.0 }).collect();

    // k = 1 with overlap
    let r1 = partition_h2_core(
        &["only".to_string()],
        &[c0.as_slice()],
        &[300.0],
        &y,
        &w_l2,
        &n_vec,
        10,
        Some(&[300.0]),
        Some(300.0),
        true,
    )
    .unwrap();
    assert_eq!(r1.len(), 1);
    assert!(r1[0].coef.is_finite() && r1[0].enrich.unwrap().is_finite());

    // k = 2 with strictly disjoint (zero off-diagonal overlap) annotations
    let r2 = partition_h2_core(
        &["left".to_string(), "right".to_string()],
        &[c0.as_slice(), c1.as_slice()],
        &[150.0, 150.0],
        &y,
        &w_l2,
        &n_vec,
        10,
        Some(&[150.0, 0.0, 0.0, 150.0]),
        Some(300.0),
        true,
    )
    .unwrap();
    assert_eq!(r2.len(), 2);
    for r in &r2 {
        assert!(r.coef.is_finite() && r.enrich.unwrap().is_finite());
    }
}
