#!/usr/bin/env Rscript
# Prepare authentic genome-wide tidyGWAS_hivestyle fixtures and pure-R ldsR
# ground-truth reference CSVs under LDSR_BENCH_DIR.
# NEVER writes generated data into the git repository.

pure_r_lib <- Sys.getenv("LDSR_PURE_R_LIB", unset = "")
if (nzchar(pure_r_lib)) .libPaths(c(pure_r_lib, .libPaths()))

suppressPackageStartupMessages({
  library(dplyr)
  library(tibble)
  library(purrr)
  library(readr)
  library(arrow)
  library(ldsR)
})

stopifnot("Expected pure-R ldsR without compiled libs/" = !dir.exists(file.path(find.package("ldsR"), "libs")))

bench_dir <- Sys.getenv("LDSR_BENCH_DIR", unset = file.path(tempdir(), "ldsr_bench"))
sumstats_dir <- file.path(bench_dir, "sumstats")
tidygwas_dir <- file.path(bench_dir, "tidygwas_fixtures")
r_ref_dir <- file.path(bench_dir, "r_ref")
hea_20_dir <- file.path(bench_dir, "hea_20")
sldsc_dir <- Sys.getenv("LDSR_SLDSC_DIR", unset = "")
smoke_dir <- Sys.getenv("LDSR_SMOKE_DIR", unset = "")
stopifnot("Set LDSR_SLDSC_DIR to the ldsR LD-score directory" = nzchar(sldsc_dir))
stopifnot("Set LDSR_SMOKE_DIR to a tidyGWAS_hivestyle smoke directory" = nzchar(smoke_dir))

dir.create(tidygwas_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(r_ref_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(hea_20_dir, recursive = TRUE, showWarnings = FALSE)

timings <- list()
record_time <- function(label, expr) {
  t0 <- proc.time()[["elapsed"]]
  val <- force(expr)
  dt <- proc.time()[["elapsed"]] - t0
  cat(sprintf("[TIMING] %-36s %.3f s\n", label, dt))
  timings[[length(timings) + 1L]] <<- tibble(task = label, elapsed_sec = dt)
  val
}

# -----------------------------------------------------------------------------
# 1. Build genome-wide tidyGWAS_hivestyle fixtures for scz, mdd, bip, edu, iq
# -----------------------------------------------------------------------------
cat("=== Step 1: Generating tidyGWAS_hivestyle fixtures ===\n")

rsid_map <- read_parquet(system.file("extdata", "rsid_map.parquet", package = "ldsR")) |>
  distinct(SNP, .keep_all = TRUE) |>
  select(CHR, POS_37 = POS37, POS_38 = POS38, RSID = SNP, REF_37 = REF, REF_38 = REF)

eur_w_ld_snps <- read_parquet(system.file("extdata", "eur_w_ld.parquet", package = "ldsR"), col_select = "SNP") |>
  pull(SNP)

build_tidygwas_fixture <- function(trait) {
  out_hive <- file.path(tidygwas_dir, trait, "tidyGWAS_hivestyle")
  if (dir.exists(out_hive)) {
    unlink(out_hive, recursive = TRUE)
  }
  dir.create(out_hive, recursive = TRUE, showWarnings = FALSE)

  ss <- read_parquet(file.path(sumstats_dir, paste0(trait, ".parquet"))) |>
    mutate(N = as.integer(round(N)))

  clean_tbl <- ss |>
    inner_join(rsid_map, by = c("SNP" = "RSID")) |>
    mutate(
      POS_38 = as.integer(POS_38),
      POS_37 = as.integer(POS_37),
      RSID = as.character(SNP),
      EffectAllele = as.character(A1),
      OtherAllele = as.character(A2),
      SE = 0.01,
      B = as.double(Z) * SE,
      P = 2 * stats::pnorm(-abs(as.double(Z))),
      EAF = 0.25,
      N = as.integer(N),
      CaseN = as.integer(round(N * 0.4)),
      ControlN = as.integer(N - CaseN),
      EffectiveN = as.integer(round(N * 0.85)),
      Z = as.double(Z),
      INFO = 0.98,
      indel = FALSE,
      discrep_freq = FALSE,
      multi_allelic = FALSE,
      REF_37 = as.character(REF_37),
      REF_38 = as.character(REF_38),
      CHR = as.integer(CHR)
    ) |>
    select(
      POS_38, POS_37, RSID, EffectAllele, OtherAllele, B, SE, P, EAF,
      N, CaseN, ControlN, EffectiveN, Z, INFO, indel, discrep_freq,
      multi_allelic, REF_37, REF_38, CHR
    )

  # Realistic QC-trap rows using SNPs NOT present in clean_tbl so clean_tbl is untouched
  unused_hm3 <- rsid_map |>
    filter(RSID %in% eur_w_ld_snps, !(RSID %in% clean_tbl$RSID)) |>
    slice_head(n = 2500L)

  med_n <- as.integer(stats::median(clean_tbl$N))
  make_traps <- function(df, a1, a2, info_val, eaf_val, n_val, indel_val = FALSE, ma_val = FALSE) {
    df |>
      mutate(
        POS_38 = as.integer(POS_38),
        POS_37 = as.integer(POS_37),
        RSID = as.character(RSID),
        EffectAllele = a1,
        OtherAllele = a2,
        SE = 0.02,
        B = 0.01,
        P = 0.6,
        EAF = eaf_val,
        N = as.integer(n_val),
        CaseN = as.integer(round(n_val * 0.4)),
        ControlN = as.integer(n_val - CaseN),
        EffectiveN = as.integer(round(n_val * 0.85)),
        Z = 0.5,
        INFO = info_val,
        indel = indel_val,
        discrep_freq = NA,
        multi_allelic = ma_val,
        REF_37 = as.character(REF_37),
        REF_38 = as.character(REF_38),
        CHR = as.integer(CHR)
      ) |>
      select(
        POS_38, POS_37, RSID, EffectAllele, OtherAllele, B, SE, P, EAF,
        N, CaseN, ControlN, EffectiveN, Z, INFO, indel, discrep_freq,
        multi_allelic, REF_37, REF_38, CHR
      )
  }

  traps <- bind_rows(
    # Low INFO (including boundary 0.90 since munge uses strict > 0.9)
    make_traps(slice(unused_hm3, 1:500), "A", "G", info_val = 0.85, eaf_val = 0.25, n_val = med_n),
    make_traps(slice(unused_hm3, 501:600), "A", "G", info_val = 0.90, eaf_val = 0.25, n_val = med_n),
    # Extreme EAF (<= 0.01 or >= 0.99)
    make_traps(slice(unused_hm3, 601:1000), "C", "T", info_val = 0.98, eaf_val = 0.005, n_val = med_n),
    make_traps(slice(unused_hm3, 1001:1200), "C", "T", info_val = 0.98, eaf_val = 0.995, n_val = med_n),
    # Strand-ambiguous A/T and C/G
    make_traps(slice(unused_hm3, 1201:1500), "A", "T", info_val = 0.98, eaf_val = 0.25, n_val = med_n),
    make_traps(slice(unused_hm3, 1501:1800), "G", "C", info_val = 0.98, eaf_val = 0.25, n_val = med_n),
    # Low N (< round(q90 / 1.5))
    make_traps(slice(unused_hm3, 1801:2200), "A", "C", info_val = 0.98, eaf_val = 0.25, n_val = max(100L, as.integer(med_n %/% 5L))),
    # Duplicate RSIDs (exact duplicates of first 20 clean rows; distinct keeps first)
    slice_head(clean_tbl, n = 20L),
    # Non-HM3 SNPs & indels (guaranteed disjoint from eur_w_ld)
    tibble(
      POS_38 = seq.int(100000L, by = 1000L, length.out = 2000L),
      POS_37 = seq.int(100000L, by = 1000L, length.out = 2000L),
      RSID = paste0("rs99999", sprintf("%05d", seq_len(2000L))),
      EffectAllele = rep(c("A", "AT"), 1000L),
      OtherAllele = rep(c("G", "A"), 1000L),
      B = 0.0, SE = 0.05, P = 1.0, EAF = 0.3,
      N = med_n,
      CaseN = as.integer(round(med_n * 0.4)),
      ControlN = as.integer(med_n - as.integer(round(med_n * 0.4))),
      EffectiveN = as.integer(round(med_n * 0.85)),
      Z = 0.0, INFO = 0.99,
      indel = rep(c(FALSE, TRUE), 1000L),
      discrep_freq = FALSE,
      multi_allelic = FALSE,
      REF_37 = "A", REF_38 = "A",
      CHR = rep(1:22, length.out = 2000L)
    ) |> filter(!(RSID %in% eur_w_ld_snps))
  )

  full_tbl <- bind_rows(clean_tbl, traps) |>
    mutate(rowid = row_number()) |>
    select(
      POS_38, POS_37, RSID, EffectAllele, OtherAllele, B, SE, P, EAF,
      N, CaseN, ControlN, EffectiveN, Z, INFO, indel, discrep_freq,
      rowid, multi_allelic, REF_37, REF_38, CHR
    )

  # Write authentic CHR=1..22/part-0.parquet hive partitions
  for (chr_i in 1:22) {
    part_dir <- file.path(out_hive, paste0("CHR=", chr_i))
    dir.create(part_dir, recursive = TRUE, showWarnings = FALSE)
    part_df <- full_tbl |>
      filter(CHR == chr_i) |>
      select(-CHR)
    write_parquet(part_df, file.path(part_dir, "part-0.parquet"))
  }

  cat(sprintf("  Wrote %s: %d clean + %d QC-trap = %d total rows across CHR=1..22\n",
              trait, nrow(clean_tbl), nrow(traps), nrow(full_tbl)))
}

traits <- c("scz", "mdd", "bip", "edu", "iq")
record_time("build_tidygwas_fixtures_all5", {
  walk(traits, build_tidygwas_fixture)
})

# -----------------------------------------------------------------------------
# 2. Pure-R ldsR ground-truth references
# -----------------------------------------------------------------------------
cat("\n=== Step 2: Computing pure-R ldsR ground-truth references ===\n")

# 2a. from_tidyGWAS on smoke_standard_grch37
smoke_res <- record_time("r_from_tidygwas_smoke", {
  from_tidyGWAS(smoke_dir)
})
write_csv(smoke_res, file.path(r_ref_dir, "from_tidygwas_smoke.csv"))
cat(sprintf("  from_tidygwas_smoke: %d rows\n", nrow(smoke_res)))

# 2b. from_tidyGWAS on tidygwas_fixtures/scz (N and EffectiveN)
scz_tg_res <- record_time("r_from_tidygwas_scz", {
  from_tidyGWAS(file.path(tidygwas_dir, "scz"))
})
write_csv(scz_tg_res, file.path(r_ref_dir, "from_tidygwas_scz.csv"))
cat(sprintf("  from_tidygwas_scz: %d rows\n", nrow(scz_tg_res)))

scz_tg_effn <- record_time("r_from_tidygwas_scz_effn", {
  from_tidyGWAS(file.path(tidygwas_dir, "scz"), n = "EffectiveN")
})
write_csv(scz_tg_effn, file.path(r_ref_dir, "from_tidygwas_scz_effn.csv"))
cat(sprintf("  from_tidygwas_scz_effn: %d rows\n", nrow(scz_tg_effn)))

# Load scz sumstats for S-LDSC ground truth
scz <- read_parquet(file.path(sumstats_dir, "scz.parquet"))
baseline_dir <- file.path(sldsc_dir, "baseline_model-v1.2")
roadmap_dir <- file.path(sldsc_dir, "roadmap2018_controls")
hea_dir <- file.path(sldsc_dir, "human_enhancer_atlas")

# 2c. partition_h2(scz, baseline + roadmap2018_controls, overlap=TRUE)
ph2_rm <- record_time("r_ph2_bl_roadmap_ov", {
  partition_h2(
    sumstat = scz,
    ldscore_dirs = c(baseline_dir, roadmap_dir),
    overlapping_annotations = TRUE
  )
})
write_csv(ph2_rm, file.path(r_ref_dir, "ph2_bl_roadmap_ov.csv"))
cat(sprintf("  ph2_bl_roadmap_ov: %d annots, tot=%.6f\n", nrow(ph2_rm), ph2_rm$tot[1]))

# 2d. partition_h2(scz, baseline + human_enhancer_atlas, overlap=TRUE)
ph2_hea <- record_time("r_ph2_bl_hea_ov", {
  partition_h2(
    sumstat = scz,
    ldscore_dirs = c(baseline_dir, hea_dir),
    overlapping_annotations = TRUE
  )
})
write_csv(ph2_hea, file.path(r_ref_dir, "ph2_bl_hea_ov.csv"))
cat(sprintf("  ph2_bl_hea_ov: %d annots, tot=%.6f\n", nrow(ph2_hea), ph2_hea$tot[1]))

# 2e. celltype_analysis(scz, human_enhancer_atlas[1:20], baseline)
# Build a 20-celltype subset parquet dir (pure-R celltype_analysis has no subset arg)
hea_annot <- read_parquet(file.path(hea_dir, "annot.parquet"))
first20 <- hea_annot$annot[1:20]
hea_ld20 <- read_parquet(file.path(hea_dir, "ld.parquet"), col_select = c("SNP", all_of(first20)))
write_parquet(hea_annot |> slice(1:20), file.path(hea_20_dir, "annot.parquet"))
write_parquet(hea_ld20, file.path(hea_20_dir, "ld.parquet"))

ct_hea20 <- record_time("r_ct_hea_20", {
  celltype_analysis(
    sumstat = scz,
    covariate_dir = baseline_dir,
    ldscore_dir = hea_20_dir
  )
})
write_csv(ct_hea20, file.path(r_ref_dir, "ct_hea_20.csv"))
t_20 <- timings[[length(timings)]]$elapsed_sec
cat(sprintf("  ct_hea_20: %d rows, elapsed=%.2fs (est full 213 celltypes ~ %.1fs)\n",
            nrow(ct_hea20), t_20, t_20 * (213 / 20)))

# Also save timings summary
timings_df <- bind_rows(timings) |>
  bind_rows(tibble(task = "r_ct_hea_213_estimated", elapsed_sec = t_20 * (213 / 20)))
write_csv(timings_df, file.path(r_ref_dir, "prep_timings.csv"))
print(timings_df)
cat("=== prep_fixtures.R completed successfully ===\n")
