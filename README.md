# ldsR2

**LD score regression, up to 2,000× faster.**

`ldsR2` is an R package (and standalone CLI) for Bulik-Sullivan LDSC and stratified LDSC, backed by a compiled Rust engine. It runs natively inside your R session with no Python environment, no external `liftOver` binary, and no per-chromosome file wrangling.

A few real numbers on a 1.1M-SNP schizophrenia GWAS (1000G EUR Phase 3, all 22 chromosomes):

- **BED file → genome-wide LD scores**: ~1 second (including built-in hg38 → hg19 liftover)
- **23 cell-type BEDs → `ldsR` LD scores**: ~4 seconds in a single pass
- **SNP heritability (`ldsc_h2`)**: ~25 milliseconds
- **Genetic correlation (`ldsc_rg`, 4 trait pairs)**: ~0.25 seconds
- **Cell-type S-LDSC (`celltype_analysis`, 213 cell types conditioned on 53 baseline annotations)**: < 1 second (down from ~7 minutes in pure R)

Numerical results match `Ararder/ldsR` and `bulik/ldsc` to machine precision.

---

## Install

No Rust compiler is required — on macOS and Linux, `./configure` downloads a verified prebuilt library from GitHub Releases automatically:

```r
pak::pak("Ararder/ldsR2")
# or: remotes::install_github("Ararder/ldsR2")
# or: renv::install("Ararder/ldsR2")
```

`ldsR2` installs side-by-side with `ldsR` so you can compare or migrate at your own pace.

---

## Quick Start

`ldsR2` ships with pre-indexed HapMap3 reference weights and a small bundled example dataset (`ldsr_example_data()`) so you can try every workflow immediately:

```r
library(ldsR2)

ex  <- ldsr_example_data()
scz <- from_tidyGWAS(ex$scz_tidygwas)
bip <- from_tidyGWAS(ex$bip_tidygwas)

# Univariate heritability & genetic correlation
ldsc_h2(scz, pop_prev = 0.01, sample_prev = 0.35)
ldsc_rg(scz, list(bip = bip))

# Stratified heritability & cell-type enrichment
partition_h2(scz, ex$baseline_v2, overlapping_annotations = TRUE)
celltype_analysis(scz, ex$baseline_v2, ex$celltypes_v2)
```

Going from your own BED files to S-LDSC enrichment takes two calls:

```r
bed_to_ldscores(
  bed = "path/to/celltype_beds/",
  ref_chr = "ref/1000G_EUR_Phase3_ldscref/1000G.EUR.QC.{chr}.ldscref",
  genome_build = "hg38",
  chain = "ref/hg38ToHg19.over.chain.gz",
  out = "out/my_atlas_v2",
  out_format = "ldsr-v2"
)

celltype_analysis(
  sumstat = scz,
  covariate_dir = "ref/baseline_v1.2_ldsr_v2",
  ldscore_dir = "out/my_atlas_v2",
  overlapping_annotations = TRUE
)
```

---

## Documentation & Reference Data

- **Website & API reference**: [ararder.github.io/ldsR2](https://ararder.github.io/ldsR2/)
- **S-LDSC from BED files**: [Step-by-step getting started guide](https://ararder.github.io/ldsR2/articles/sldsc-from-bed.html)
- **Methods & benchmarks**: [How the speed-up was achieved, storage formats, and parity](https://ararder.github.io/ldsR2/articles/methods.html)
- **1000G EUR Phase 3 reference bundle** (pre-packed `.ldscref` + `baseline_v1.2`): [ref-1000g-eur-phase3](https://github.com/Ararder/ldsR2/releases/tag/ref-1000g-eur-phase3)
- **HPC / CLI & Docker**: standalone `ldsr2` binary and container image (`docker://ghcr.io/ararder/ldsr2:latest`) — see the [CLI & BED article](https://ararder.github.io/ldsR2/articles/bed-and-cli.html).
