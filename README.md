# ldsR-rs

Unified, ultra-fast Rust rewrite of **Bulik-Sullivan LDSC / S-LDSC** (both `--l2` / BED LD-score computation with pure-Rust hg38→hg19 liftover **and** `ldsc_h2`, `ldsc_rg`, `partition_h2`, `celltype_analysis`, `from_tidyGWAS`, `munge`), shipped three ways from a single Rust engine (`crates/ldsr-core`):

| Interface | What | Where |
|---|---|---|
| **R package `ldsRrs`** | In-process, zero-copy C ABI (`EXTPTRSXP` cached `Arc<Sumstats>` handle); drop-in companion to `ldsR` (can be loaded side-by-side) | `R/`, `src/`, `DESCRIPTION` |
| **CLI `ldsr-rs`** | Standalone binary for agents & HPC: `l2`, `from-tidygwas`, `h2`, `rg`, `partition-h2`, `celltype`, `convert-v2`, `pack-*` | `crates/ldsr-cli` |
| **Docker** | Standalone multi-stage image (CLI by default, `--target r` adds `ldsRrs`) | `Dockerfile` |

Shared orchestration (reference discovery, process-lifetime caches, SNP alignment, TSV/CSV/JSON writers) lives in `crates/ldsr-api`; both the R bridge (`src/rust`) and `ldsr-cli` are thin wrappers over it.

---

## Verified Benchmarks & Numerical Parity

Measured on a 1.1M-SNP schizophrenia GWAS (`scz` + `mdd`, `bip`, `edu`, `iq`) across 4 diverse S-LDSC models (`baseline_model-v1.2`, `yangli2023_subclass`, `human_enhancer_atlas`, and non-binary integer-count `roadmap2018_controls` 0–88) vs. pure-R `Ararder/ldsR` (median of 3 runs):

| Workload | Pure-R `ldsR` | `ldsRrs` R (v2 cold / warm) | `ldsRrs` R (packed warm) | `ldsr-rs` CLI (packed / v2) | Best Speedup | Max Diff (f64 / f32-v2 `|ΔZ|`) |
|---|--:|--:|--:|--:|--:|--:|
| `from_tidyGWAS` (smoke, 14.8k) | 0.523s | 0.019s / **0.014s** | — | — | **37×** | `4.44e-16` |
| `from_tidyGWAS` (SCZ 1.1M hive) | 1.67s | 0.99s / **0.50–0.70s** | — | **0.249s** (`->sspack`) | **6.7×** (CLI) / **2.7×** (R) | `1.78e-15` |
| `ldsc_h2` (SCZ, `pop_prev=0.01`) | 4.46s | — | **0.020–0.035s** | **0.029s** | **154×** | `2.22e-15` |
| `ldsc_rg` (SCZ × 4 traits) | 16.10s | — | **0.244s** | **0.256s** | **66×** | `6.89e-13` |
| `partition_h2` (baseline 53, overlap) | 6.82s | 0.406s / 0.080s | **0.063s** | 0.091s / 0.544s | **108×** | `1.43e-11` / `5.56e-7` |
| `partition_h2` (bl + YangLi 96, ov) | 10.15s | 0.507s / 0.128s | **0.109s** | 0.152s / 0.668s | **93×** | `1.26e-11` / `5.93e-7` |
| `partition_h2` (bl + Roadmap 65, 0–88 counts) | 13.16s | 0.486s / 0.121s | **0.093s** | 0.137s / 0.626s | **141×** | `1.86e-11` / `4.47e-7` |
| `partition_h2` (bl + HEA 266, ov) | 42.62s | 1.376s / 0.359s | **0.335s** | 0.413s / 1.672s | **127×** | `1.58e-11` / `5.53e-7` |
| `celltype_analysis` (YangLi 43 \| 53 bl) | 55.9s | 0.547s / 0.224s | **0.208s** | 0.271s / 0.703s | **269×** | `8.49e-13` / `4.82e-8` |
| `celltype_analysis` (HEA 213 \| 53 bl) | ~425.4s | 1.650s / 0.953s | **0.899s** | 0.950s / 2.600s | **473×** | `4.99e-12` / `7.10e-8` |
| **E2E 22-chr hg38 BED → liftover → `ldsr-v2` → `ph2`** | — | **1.28s** (L2) + **0.36s** (`ph2`) | — | **1.32s** + **0.57s** | — | R vs CLI: `1.78e-15` |

Core compute kernels (1.1M SNPs, warm memory): `ldsc_h2` **2.0 ms**, `ldsc_rg` **7.0 ms**, `partition_h2` (53 annots) **31 ms**, `celltype_analysis` (43 cell types, single-sweep fused GEMM) **170 ms**, `celltype_analysis` (213 cell types) **805 ms**.

---

## Storage Formats

- **Sharing format (`ldsR` v2 — standard Apache Parquet)**: Designed to scale to 1k–10k+ annotations without column-explosion overhead:
  - `ld/shard_000.parquet`, … (~200 annotations per shard, full-precision `Float32` with `BYTE_STREAM_SPLIT` + `Zstd(3)`, ~3.7 MB/annotation, `max |ΔZ| < 6e-7` vs. `Float64`).
  - `annot.parquet` (`annot`, `m`, `m50`, `shard`, `is_binary`).
  - `annot_ref_bits.parquet` (1 row per binary annotation: `annot: Utf8`, `n_common: Int32`, `bits: Binary` with `Zstd(3)`, ~80–135 KB/annotation; non-binary/count annotations automatically use `annot_ref.parquet` with `ldsr_common_only=true`).
  - Readable directly in R (`arrow`), Python (`polars`/`pyarrow`/`duckdb`), and `ldsRrs`/`ldsr-rs`. Legacy `ldsR` v1 directories (`ld.parquet` + 10M-row `annot_ref.parquet`) remain 100% supported.
- **Bundled reference panels (`inst/extdata/`)**: Pre-indexed zero-copy `mmap` binaries (`eur_w_ld.wpack`, `1000G_Phase3_weights_hm3_no_MHC.wpack`, `common_snps.bitmask`) with embedded open-addressing hash tables (`0.02 ms` cold load, zero HashMap build overhead).
- **Local HPC caches (optional)**: `.ldsrpack`, `.sspack`, and `.ldscref` provide zero-copy `mmap` scratch acceleration for repeated runs on the same cluster.

---

## R Usage (`library(ldsRrs)`)

```r
# Install from checkout (requires Rust >= 1.75 + C compiler)
# Optional: LDSR_CARGO_OFFLINE=1 (offline crates), RUSTFLAGS="-C target-cpu=native"
R CMD INSTALL .

library(ldsRrs)

# 1. Native parallel tidyGWAS reader + munge QC (returns tibble with cached Rust EXTPTRSXP handle)
scz <- from_tidyGWAS("path/to/scz/tidyGWAS_hivestyle")
bip <- from_tidyGWAS("path/to/bip/tidyGWAS_hivestyle")
mdd <- from_tidyGWAS("path/to/mdd/tidyGWAS_hivestyle")

# 2. Heritability & genetic correlation (~0 ms R->Rust marshaling on unmodified tibbles)
ldsc_h2(scz, pop_prev = 0.01, sample_prev = 0.35)
ldsc_rg(scz, list(bip = bip, mdd = mdd))

# 3. Partitioned heritability & cell-type enrichment (reads v1, v2 Parquet, or .ldsrpack)
partition_h2(scz, c("baseline_v2", "yangli_v2"), overlapping_annotations = TRUE)
celltype_analysis(scz, baseline = "baseline_v2", celltypes = "yangli_v2")

# 4. Native BED -> liftover -> ldsR v2 LD scores directly from R
bed_to_ldscores(
  beds = c("enhancers_a.bed.gz", "enhancers_b.bed.gz"),
  ref_chr = "1000G.{chr}.ldscref",
  out = "out/enhancers_v2",
  genome_build = "hg38",
  chain = "hg38ToHg19.over.chain.gz",
  out_format = "ldsr-v2"
)

# 5. Format conversion & session cache controls
convert_to_ldsr_v2("legacy_v1_dir", "sharing_v2_dir")
ldsr_cache_info()
clear_ldsr_cache()
```

Unmodified tibbles from `from_tidyGWAS()` / `munge()` carry an external pointer to an `Arc<Sumstats>` validated by a fast integrity fingerprint (length, first/last/sum of `Z` and `N`, first/last `RSID`/`A1`/`A2`). Any mutation in R (filtering, editing, reloading from disk) is detected automatically and falls back transparently to C-pointer marshaling.

---

## CLI Usage (`ldsr-rs`)

```sh
cargo build --release -p ldsr-cli          # -> target/release/ldsr-rs

# Ingest tidyGWAS -> cached .sspack
ldsr-rs from-tidygwas --in scz/tidyGWAS_hivestyle --out scz.sspack

# Heritability, genetic correlation, partitioned h2, cell-type enrichment
ldsr-rs h2 --sumstats scz.sspack --pop-prev 0.01 --sample-prev 0.35 --format json
ldsr-rs rg --sumstats1 scz.sspack --sumstats2 bip.sspack,mdd.sspack
ldsr-rs partition-h2 --sumstats scz.sspack --ld-dirs baseline_v2,yangli_v2 --overlapping-annotations
ldsr-rs celltype --sumstats scz.sspack --baseline baseline_v2 --celltypes yangli_v2

# BED -> pure-Rust hg38->hg19 liftover -> ldsR v2 LD scores
ldsr-rs l2 --bed enhancers.bed.gz --genome-build hg38 --chain hg38ToHg19.over.chain.gz \
  --ref-chr "1000G.{chr}.ldscref" --out-format ldsr-v2 --out out/enhancers_v2

# Convert legacy ldsR v1 directory -> ldsR v2 sharded Float32 Parquet
ldsr-rs convert-v2 --in legacy_v1_dir --out sharing_v2_dir
```

Reference weights are discovered via `--weights-dir`, `$LDSR_EXTDATA`, `<binary>/inst/extdata`, `<binary>/../share/ldsr-rs/extdata`, or `./inst/extdata`.

---

## Docker

```sh
docker build -t ldsr-rs .                 # Standalone slim CLI image (default)
docker build --target r -t ldsr-rs:r .    # R 4.4 image with ldsRrs + ldsr-rs CLI
docker run --rm -v "$PWD:/data" ldsr-rs h2 --sumstats /data/trait.sspack
```

---

## Development & Testing

```sh
cargo test --workspace --locked           # 52 self-contained unit & integration tests
R CMD INSTALL --no-multiarch .
Rscript -e 'testthat::test_dir("tests/testthat", package = "ldsRrs", load_package = "installed")'
```

See `scripts/prep_fixtures.R` and `scripts/benchmark_and_verify.R` for the full multi-model benchmark and parity suite against `Ararder/ldsR`.
