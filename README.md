# ldsR2

Unified, ultra-fast Rust-backed R package and standalone CLI for **Bulik-Sullivan LDSC / S-LDSC** (both `--l2` / BED + pure-Rust hg38→hg19 liftover LD-score computation **and** `ldsc_h2`, `ldsc_rg`, `ldsc_h2_diff`, `ldsc_rg_diff`, `partition_h2`, `celltype_analysis`, `from_tidyGWAS`, `munge`, `to_rsid`).

Documentation & articles: **https://ararder.github.io/ldsR2/** · **S-LDSC from BED files**: [Getting Started Guide](https://ararder.github.io/ldsR2/articles/sldsc-from-bed.html) · **1000G EUR Reference**: [ref-1000g-eur-phase3](https://github.com/Ararder/ldsR2/releases/tag/ref-1000g-eur-phase3)

| Interface | What | Where |
|---|---|---|
| **R package `ldsR2`** | In-process, zero-copy C ABI (`EXTPTRSXP` cached `Arc<Sumstats>` handle); installs side-by-side with `ldsR` | `R/`, `src/`, `DESCRIPTION` |
| **CLI `ldsr2`** | Standalone Rust binary for HPC & agents: `l2`, `from-tidygwas`, `h2`, `rg`, `h2-diff`, `rg-diff`, `partition-h2`, `celltype`, `convert-v2`, `pack-*` | `crates/ldsr-cli` |
| **Docker** | Standalone multi-stage image (CLI by default, `--target r` adds `ldsR2`) | `Dockerfile` |

---

## Install in R (macOS & Linux — No Rust Required!)

**Option 1 — Precompiled binary via R-universe (fastest, zero Rust & zero compiler needed):**

```r
install.packages(
  "ldsR2",
  repos = c("https://ararder.r-universe.dev", "https://cloud.r-project.org")
)
```

**Option 2 — Direct from GitHub (also works without Rust!):**

If Rust (`cargo`) is not installed, `./configure` automatically downloads the matching verified prebuilt static library (`darwin-arm64`, `darwin-x86_64`, or `linux-x86_64`) from [GitHub Releases](https://github.com/Ararder/ldsR2/releases) and links `ldsR2.so` in ~2 seconds:

```r
pak::pak("Ararder/ldsR2")
# or: remotes::install_github("Ararder/ldsR2")
```

*(If Rust `>= 1.75` is installed, `pak` / `R CMD INSTALL` compiles from source automatically; set `LDSR_USE_PREBUILT=1` to skip compiling or `LDSR_FORCE_SOURCE=1` to always compile from source.)*

## 30-Second Quickstart (No External Files Needed)

`ldsR2` ships pre-indexed HapMap3 reference panels (`0.02 ms` zero-copy `mmap` load) plus a tiny bundled example dataset (`ldsr_example_data()`) so you can verify everything right after installation:

```r
library(ldsR2)

ex  <- ldsr_example_data()
scz <- from_tidyGWAS(ex$scz_tidygwas)
bip <- from_tidyGWAS(ex$bip_tidygwas)

ldsc_h2(scz, pop_prev = 0.01, sample_prev = 0.35)
ldsc_rg(scz, list(bip = bip))
partition_h2(scz, ex$baseline_v2, overlapping_annotations = TRUE)
celltype_analysis(scz, ex$baseline_v2, ex$celltypes_v2)
```

---

## Verified Benchmarks & Numerical Parity

Measured on a 1.1M-SNP schizophrenia GWAS (`scz` + `mdd`, `bip`, `edu`, `iq`) across 4 diverse S-LDSC models (`baseline_model-v1.2`, `yangli2023_subclass`, `human_enhancer_atlas`, and non-binary integer-count `roadmap2018_controls` 0–88) vs. pure-R `Ararder/ldsR` (median of 3 runs):

| Workload | Pure-R `ldsR` | `ldsR2` R (v2 cold / warm) | `ldsR2` R (packed warm) | `ldsr2` CLI (packed / v2) | Best Speedup | Max Diff (f64 / f32-v2 `\|ΔZ\|`) |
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

---

## Storage Formats

- **Sharing format (`ldsR` v2 — standard Apache Parquet)**: Designed for 1k–10k+ annotations:
  - `ld/shard_000.parquet`, ... (~200 annotations/shard, full-precision `Float32` with `BYTE_STREAM_SPLIT` + `Zstd(3)`, ~3.7 MB/annotation, `max |ΔZ| < 6e-7` vs. `Float64`).
  - `annot.parquet` (`annot`, `m`, `m50`, `shard`, `is_binary`).
  - `annot_ref_bits.parquet` (1 row/binary annotation: `annot`, `n_common`, `bits` Binary with `Zstd(3)`, ~80–135 KB/annotation; non-binary counts automatically use `annot_ref.parquet` with `ldsr_common_only=true`).
  - Readable directly in R (`arrow`), Python (`polars`/`pyarrow`/`duckdb`), and `ldsR2`/`ldsr2`. Legacy `ldsR` v1 directories remain 100% supported.
- **Bundled references (`inst/extdata/`)**: Pre-indexed zero-copy `mmap` binaries (`eur_w_ld.wpack`, `1000G_Phase3_weights_hm3_no_MHC.wpack`, `common_snps.bitmask`) with embedded open-addressing hash tables (`0.02 ms` load on Linux & macOS).
- **Local HPC caches (optional)**: `.ldsrpack`, `.sspack`, `.ldscref`.

---

## CLI (`ldsr2`) & Docker

```sh
cargo build --release -p ldsr-cli          # -> target/release/ldsr2

ldsr2 from-tidygwas --input scz/tidyGWAS_hivestyle --out scz.sspack
ldsr2 h2 --sumstats scz.sspack --pop-prev 0.01 --sample-prev 0.35 --format json
ldsr2 rg --sumstats1 scz.sspack --sumstats2 bip.sspack,mdd.sspack
ldsr2 h2-diff --sumstats1 scz.sspack --sumstats2 bip.sspack
ldsr2 rg-diff --a scz.sspack --b bip.sspack --c scz.sspack --d mdd.sspack
ldsr2 partition-h2 --sumstats scz.sspack --ld-dirs baseline_v2,yangli_v2 --overlapping-annotations
ldsr2 celltype --sumstats scz.sspack --covariate-dir baseline_v2 --ld-dir yangli_v2
ldsr2 l2 --bed enhancers.bed.gz --genome-build hg38 --chain hg38ToHg19.over.chain.gz \
  --ref-chr "1000G.{chr}.ldscref" --out-format ldsr-v2 --out out/enhancers_v2
```

```sh
docker build -t ldsr2 .                    # Standalone slim CLI image (default)
docker build --target r -t ldsr2:r .       # R 4.4 image with ldsR2 + ldsr2 CLI
# Or pull prebuilt CLI image into Apptainer on HPC:
apptainer pull ldsr2.sif docker://ghcr.io/ararder/ldsr2:latest
```
