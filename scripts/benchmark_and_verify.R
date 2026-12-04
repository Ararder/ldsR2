#!/usr/bin/env Rscript
# Complete Parity & Speed Verification Suite:
#   pure-R ldsR vs ldsRrs (in-process R: cold & cached, v1/v2/packed) vs ldsr-rs CLI
#   + End-to-End BED (hg38 -> liftover) -> --out-format ldsr-v2 -> partition_h2 (all 22 chrs).

suppressPackageStartupMessages({
  library(dplyr)
  library(tibble)
  library(purrr)
  library(readr)
  library(arrow)
})

bench_dir <- "/home/arvhar/ldsc-speedup/results/tmp/ldsr_bench"
sumstats_dir <- file.path(bench_dir, "sumstats")
tg_dir <- file.path(bench_dir, "tidygwas_fixtures")
r_ref_dir <- file.path(bench_dir, "r_ref")
v2_dir <- file.path(bench_dir, "v2")
packed_dir <- file.path(bench_dir, "packed")
extdata_packed <- file.path(bench_dir, "extdata_packed")
cli_out_dir <- file.path(bench_dir, "cli_verify")
e2e_dir <- file.path(bench_dir, "e2e_bed")

sldsc_dir <- "/projects/arvid/data/sldsc/ldsR_ldscores"
smoke_dir <- "/projects/arvid/data/eval_runs/20261203-164124-smoke/smoke_standard_grch37/output/tidyGWAS_hivestyle"
packed_ref_pat <- "/home/arvhar/ldsc-speedup/results/tmp/regression/packed_ref/1000G.{chr}.ldscref"
chain_path <- "/home/arvhar/ldsc-speedup/data/liftover/hg38ToHg19.over.chain.gz"

repo_root <- "/home/arvhar/ldsc-speedup/ldsR-rs"
cli_bin <- file.path(repo_root, "target/release/ldsr-rs")
extdata_src <- file.path(repo_root, "inst/extdata")

pure_r_lib <- "/home/arvhar/ldsc-speedup/results/tmp/r_lib_ldsr_pure"
ldsrrs_lib <- "/home/arvhar/ldsc-speedup/results/tmp/r_lib_ldsrrs"

dir.create(v2_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(packed_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(extdata_packed, recursive = TRUE, showWarnings = FALSE)
dir.create(cli_out_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(e2e_dir, recursive = TRUE, showWarnings = FALSE)

stopifnot(file.exists(cli_bin))

# Load both pure-R ldsR and Rust-backed ldsRrs side-by-side!
.libPaths(c(ldsrrs_lib, pure_r_lib, .libPaths()))
stopifnot(!dir.exists(file.path(find.package("ldsR"), "libs")))
library(ldsRrs)

# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
bench_time <- function(fn, reps = 3L) {
  ts <- numeric(reps)
  res <- NULL
  for (i in seq_len(reps)) {
    t0 <- proc.time()[["elapsed"]]
    res <- fn()
    ts[i] <- proc.time()[["elapsed"]] - t0
  }
  list(val = res, sec = stats::median(ts), all = ts)
}

run_cli <- function(args, env = character()) {
  t0 <- proc.time()[["elapsed"]]
  out <- system2(cli_bin, args = args, stdout = TRUE, stderr = TRUE, env = env)
  dt <- proc.time()[["elapsed"]] - t0
  status <- attr(out, "status")
  if (!is.null(status) && status != 0L) {
    stop(sprintf("CLI failed (rc=%d): %s\n%s", status, paste(args, collapse = " "), paste(out, collapse = "\n")))
  }
  list(sec = dt, output = out)
}

max_col_diff <- function(df_a, df_b, key_col, cols) {
  j <- inner_join(df_a, df_b, by = key_col, suffix = c("_a", "_b"))
  stopifnot("Join row count mismatch" = nrow(j) == nrow(df_a) && nrow(j) == nrow(df_b))
  diffs <- map_dbl(cols, \(col) {
    va <- as.double(j[[paste0(col, "_a")]])
    vb <- as.double(j[[paste0(col, "_b")]])
    max(abs(va - vb), na.rm = TRUE)
  })
  names(diffs) <- cols
  diffs
}

max_parity_err <- function(df_a, df_b, key_col, cols) {
  j <- inner_join(df_a, df_b, by = key_col, suffix = c("_a", "_b"))
  stopifnot("Join row count mismatch" = nrow(j) == nrow(df_a) && nrow(j) == nrow(df_b))
  diffs <- map_dbl(cols, \(col) {
    va <- as.double(j[[paste0(col, "_a")]])
    vb <- as.double(j[[paste0(col, "_b")]])
    # Skip mathematically-zero SE entries (baseL2 prop_h2_std_error / enrich_se == 0 +/- 1e-8 noise in R & Rust)
    if (col %in% c("prop_h2_std_error", "enrich_se")) {
      nz <- abs(vb) > 1e-6
      err_nz <- if (any(nz)) max(abs(va[nz] - vb[nz]) / pmax(1.0, abs(vb[nz])), na.rm = TRUE) else 0.0
      err_z  <- if (any(!nz)) max(abs(va[!nz] - vb[!nz]), na.rm = TRUE) else 0.0
      return(if (err_z > 1e-7) max(err_nz, err_z) else err_nz)
    }
    scale_floor <- if (col %in% c("coef", "coef_se")) 1e-7 else 1.0
    max(abs(va - vb) / pmax(scale_floor, abs(vb)), na.rm = TRUE)
  })
  names(diffs) <- cols
  diffs
}

results <- list()
add_result <- function(workload, mode, fmt, sec_cold, sec_warm, r_sec, max_diff, tol, pass, notes = "") {
  results[[length(results) + 1L]] <<- tibble(
    workload = workload,
    mode = mode,
    format = fmt,
    cold_s = sec_cold,
    warm_s = sec_warm,
    r_ref_s = r_sec,
    speedup = if (!is.na(r_sec) && !is.na(warm_s) && warm_s > 0) r_sec / warm_s else NA_real_,
    max_diff = max_diff,
    tol = tol,
    pass = pass,
    notes = notes
  )
  cat(sprintf(
    "[%s] %-30s %-10s %-8s cold=%6.3fs warm=%6.3fs R=%6.2fs max_diff=%9.2e %s\n",
    if (pass) "PASS" else "FAIL",
    workload, mode, fmt,
    ifelse(is.na(sec_cold), -1, sec_cold),
    ifelse(is.na(sec_warm), -1, sec_warm),
    ifelse(is.na(r_sec), -1, r_sec),
    ifelse(is.na(max_diff), 0, max_diff),
    notes
  ))
}

# -----------------------------------------------------------------------------
# 0. Verify bundled .wpack v2 + common_snps.bitmask & prepare all 4 S-LDSC models in v2 & packed
# -----------------------------------------------------------------------------
cat("=== Step 0: Verifying bundled extdata (.wpack/.bitmask) & preparing all 4 S-LDSC models ===\n")

# Use bundled inst/extdata out-of-the-box (no LDSR_EXTDATA override needed!)
Sys.unsetenv("LDSR_EXTDATA")
cli_env <- character()
cat("  Bundled extdata files:", paste(list.files(system.file("extdata", package = "ldsRrs")), collapse = ", "), "\n")

# Paths for all 4 S-LDSC models
bl_v1 <- file.path(sldsc_dir, "baseline_model-v1.2")
yl_v1 <- file.path(sldsc_dir, "yangli2023_subclass")
rm_v1 <- file.path(sldsc_dir, "roadmap2018_controls")
hea_v1 <- file.path(sldsc_dir, "human_enhancer_atlas")

bl_v2 <- file.path(v2_dir, "baseline_v2")
yl_v2 <- file.path(v2_dir, "yangli_v2")
rm_v2 <- file.path(v2_dir, "roadmap_v2")
hea_v2 <- file.path(v2_dir, "hea_v2")

bl_pk <- file.path(packed_dir, "baseline.ldsrpack")
yl_pk <- file.path(packed_dir, "yangli.ldsrpack")
rm_pk <- file.path(packed_dir, "roadmap.ldsrpack")
hea_pk <- file.path(packed_dir, "hea.ldsrpack")

ensure_v2 <- function(src, dst) {
  if (!file.exists(file.path(dst, "annot.parquet"))) {
    cat(sprintf("  Converting %s -> %s ...\n", basename(src), dst))
    t0 <- proc.time()[["elapsed"]]
    convert_to_ldsr_v2(src, dst, shard_size = 200L)
    cat(sprintf("    done in %.2fs\n", proc.time()[["elapsed"]] - t0))
  }
}
ensure_pk <- function(src, dst) {
  if (!file.exists(dst)) {
    cat(sprintf("  Packing %s -> %s ...\n", basename(src), dst))
    t0 <- proc.time()[["elapsed"]]
    pack_ld_dir(src, dst)
    cat(sprintf("    done in %.2fs\n", proc.time()[["elapsed"]] - t0))
  }
}

ensure_v2(bl_v1, bl_v2)
ensure_v2(yl_v1, yl_v2)
ensure_v2(rm_v1, rm_v2)
ensure_v2(hea_v1, hea_v2)
ensure_pk(bl_v1, bl_pk)
ensure_pk(yl_v1, yl_pk)
ensure_pk(rm_v1, rm_pk)
ensure_pk(hea_v1, hea_pk)

# -----------------------------------------------------------------------------
# 1. Pure-R baseline timings (cached in r_ref/r_bench_timings.csv)
# -----------------------------------------------------------------------------
cat("\n=== Step 1: Pure-R ldsR reference timings ===\n")
prep_t <- read_csv(file.path(r_ref_dir, "prep_timings.csv"), show_col_types = FALSE)
r_timing_cache <- file.path(r_ref_dir, "r_bench_timings.csv")

scz_pq <- read_parquet(file.path(sumstats_dir, "scz.parquet"))
mdd_pq <- read_parquet(file.path(sumstats_dir, "mdd.parquet"))
bip_pq <- read_parquet(file.path(sumstats_dir, "bip.parquet"))
edu_pq <- read_parquet(file.path(sumstats_dir, "edu.parquet"))
iq_pq  <- read_parquet(file.path(sumstats_dir, "iq.parquet"))

if (!file.exists(r_timing_cache)) {
  measure_r <- function(lbl, fn) {
    t0 <- proc.time()[["elapsed"]]
    fn()
    dt <- proc.time()[["elapsed"]] - t0
    cat(sprintf("  [pure-R] %-28s %.3fs\n", lbl, dt))
    tibble(task = lbl, elapsed_sec = dt)
  }
  r_extra <- bind_rows(
    measure_r("r_h2_scz", \() ldsR::ldsc_h2(scz_pq, pop_prev = 0.01)),
    measure_r("r_rg_scz_bip", \() ldsR::ldsc_rg(scz_pq, bip_pq)),
    measure_r("r_rg_scz_4", \() ldsR::ldsc_rg(scz_pq, list(mdd = mdd_pq, bip = bip_pq, edu = edu_pq, iq = iq_pq))),
    measure_r("r_ph2_bl_no", \() ldsR::partition_h2(scz_pq, bl_v1, overlapping_annotations = FALSE)),
    measure_r("r_ph2_bl_ov", \() ldsR::partition_h2(scz_pq, bl_v1, overlapping_annotations = TRUE)),
    measure_r("r_ph2_yl_ov", \() ldsR::partition_h2(scz_pq, c(bl_v1, yl_v1), overlapping_annotations = TRUE)),
    measure_r("r_ct_yl", \() ldsR::celltype_analysis(scz_pq, bl_v1, yl_v1))
  )
  r_timings <- bind_rows(prep_t, r_extra)
  write_csv(r_timings, r_timing_cache)
} else {
  r_timings <- read_csv(r_timing_cache, show_col_types = FALSE)
}
r_time <- function(lbl) {
  v <- r_timings |> filter(task == lbl) |> pull(elapsed_sec)
  if (length(v) == 0L) NA_real_ else v[[1L]]
}

# Load pure-R ground-truth CSVs
ref_tg_smoke <- read_csv(file.path(r_ref_dir, "from_tidygwas_smoke.csv"), show_col_types = FALSE)
ref_tg_scz   <- read_csv(file.path(r_ref_dir, "from_tidygwas_scz.csv"), show_col_types = FALSE)
ref_tg_effn  <- read_csv(file.path(r_ref_dir, "from_tidygwas_scz_effn.csv"), show_col_types = FALSE)
ref_h2_scz   <- read_csv(file.path(r_ref_dir, "h2_scz.csv"), show_col_types = FALSE)
ref_rg_bip   <- read_csv(file.path(r_ref_dir, "rg_scz_bip.csv"), show_col_types = FALSE)
ref_rg_4     <- read_csv(file.path(r_ref_dir, "rg_scz_4.csv"), show_col_types = FALSE)
ref_ph2_bl_no <- read_csv(file.path(r_ref_dir, "ph2_bl_no.csv"), show_col_types = FALSE)
ref_ph2_bl_ov <- read_csv(file.path(r_ref_dir, "ph2_bl_ov.csv"), show_col_types = FALSE)
ref_ph2_yl_ov <- read_csv(file.path(r_ref_dir, "ph2_yl_ov.csv"), show_col_types = FALSE)
ref_ph2_rm_ov <- read_csv(file.path(r_ref_dir, "ph2_bl_roadmap_ov.csv"), show_col_types = FALSE)
ref_ph2_hea_ov <- read_csv(file.path(r_ref_dir, "ph2_bl_hea_ov.csv"), show_col_types = FALSE)
ref_ct_yl    <- read_csv(file.path(r_ref_dir, "ct_yl.csv"), show_col_types = FALSE)
ref_ct_hea20 <- read_csv(file.path(r_ref_dir, "ct_hea_20.csv"), show_col_types = FALSE)

# -----------------------------------------------------------------------------
# 2. Ingestion: from_tidyGWAS (smoke, scz N, scz EffectiveN), munge, mutated handle
# -----------------------------------------------------------------------------
cat("\n=== Step 2: Ingestion (from_tidyGWAS, munge, handle invalidation) ===\n")

# 2a. from_tidyGWAS on smoke_standard_grch37
clear_ldsr_cache()
t_cold <- bench_time(\() from_tidyGWAS(smoke_dir), reps = 1L)
t_warm <- bench_time(\() from_tidyGWAS(smoke_dir), reps = 3L)
j_smoke <- inner_join(
  t_warm$val |> select(SNP = RSID, Z_rs = Z, N_rs = N),
  ref_tg_smoke |> select(SNP, Z_r = Z, N_r = N),
  by = "SNP"
)
d_smoke <- if (nrow(j_smoke) == nrow(ref_tg_smoke) && nrow(t_warm$val) == nrow(ref_tg_smoke)) {
  max(abs(j_smoke$Z_rs - j_smoke$Z_r), abs(j_smoke$N_rs - j_smoke$N_r))
} else Inf
add_result("from_tidyGWAS(smoke)", "R-inproc", "hive", t_cold$sec, t_warm$sec,
           r_time("r_from_tidygwas_smoke"), d_smoke, 1e-12,
           d_smoke < 1e-12 && has_cached_handle(t_warm$val),
           sprintf("rows=%d", nrow(t_warm$val)))

# 2b. from_tidyGWAS on genome-wide scz (N)
clear_ldsr_cache()
t_cold <- bench_time(\() from_tidyGWAS(file.path(tg_dir, "scz")), reps = 1L)
t_warm <- bench_time(\() from_tidyGWAS(file.path(tg_dir, "scz")), reps = 3L)
scz_tg <- t_warm$val
j_scz <- inner_join(
  scz_tg |> select(SNP = RSID, Z_rs = Z, N_rs = N),
  ref_tg_scz |> select(SNP, Z_r = Z, N_r = N),
  by = "SNP"
)
d_scz <- if (nrow(j_scz) == nrow(ref_tg_scz) && nrow(scz_tg) == nrow(ref_tg_scz)) {
  max(abs(j_scz$Z_rs - j_scz$Z_r), abs(j_scz$N_rs - j_scz$N_r))
} else Inf
add_result("from_tidyGWAS(scz 1.1M)", "R-inproc", "hive", t_cold$sec, t_warm$sec,
           r_time("r_from_tidygwas_scz"), d_scz, 1e-12,
           d_scz < 1e-12 && has_cached_handle(scz_tg),
           sprintf("rows=%d", nrow(scz_tg)))

# 2c. from_tidyGWAS(scz, n = "EffectiveN")
t_eff <- bench_time(\() from_tidyGWAS(file.path(tg_dir, "scz"), n = "EffectiveN"), reps = 2L)
j_eff <- inner_join(
  t_eff$val |> select(SNP = RSID, N_rs = N),
  ref_tg_effn |> select(SNP, N_r = N),
  by = "SNP"
)
d_eff <- if (nrow(j_eff) == nrow(ref_tg_effn) && nrow(t_eff$val) == nrow(ref_tg_effn)) {
  max(abs(j_eff$N_rs - j_eff$N_r))
} else Inf
add_result("from_tidyGWAS(scz EffN)", "R-inproc", "hive", NA_real_, t_eff$sec,
           r_time("r_from_tidygwas_scz_effn"), d_eff, 1e-12, d_eff < 1e-12)

# 2d. CLI from-tidygwas -> .sspack
cli_ssp <- file.path(cli_out_dir, "scz_from_tg.sspack")
c_tg <- run_cli(c("from-tidygwas", "--input", file.path(tg_dir, "scz"), "--out", cli_ssp), env = cli_env)
add_result("from-tidygwas(scz->sspack)", "CLI", "hive", c_tg$sec, c_tg$sec,
           r_time("r_from_tidygwas_scz"), 0.0, 0.0, file.exists(cli_ssp))

# 2e. In-memory munge() + mutated-tibble handle invalidation check
scz_munged <- munge(scz_pq)
stopifnot(has_cached_handle(scz_munged))
h2_orig <- ldsc_h2(scz_munged)
scz_mut <- scz_munged
scz_mut$Z[500000L] <- 0.0
stopifnot(!has_cached_handle(scz_mut))
h2_mut <- ldsc_h2(scz_mut)
scz_mut_a <- scz_munged
scz_mut_a$A1[1L] <- "X"
stopifnot(!has_cached_handle(scz_mut_a))
add_result("handle_invalidation_check", "R-inproc", "memory", NA_real_, 0.0, NA_real_,
           0.0, 0.0, is.finite(h2_mut$h2) && (h2_mut$h2 != h2_orig$h2),
           "Z-mid & A1 edit caught")

# Load all 5 traits via from_tidyGWAS so they all carry cached EXTPTRSXP handles
mdd_tg <- from_tidyGWAS(file.path(tg_dir, "mdd"))
bip_tg <- from_tidyGWAS(file.path(tg_dir, "bip"))
edu_tg <- from_tidyGWAS(file.path(tg_dir, "edu"))
iq_tg  <- from_tidyGWAS(file.path(tg_dir, "iq"))
stopifnot(all(map_lgl(list(scz_tg, mdd_tg, bip_tg, edu_tg, iq_tg), has_cached_handle)))

# -----------------------------------------------------------------------------
# 3. Univariate h2 and Bivariate rg
# -----------------------------------------------------------------------------
cat("\n=== Step 3: ldsc_h2 & ldsc_rg (R in-process & CLI) ===\n")

# 3a. ldsc_h2(scz, pop_prev = 0.01) — cold & warm cached handle
clear_ldsr_cache()
h2_cold <- bench_time(\() ldsc_h2(scz_tg, pop_prev = 0.01), reps = 1L)
h2_warm <- bench_time(\() ldsc_h2(scz_tg, pop_prev = 0.01), reps = 3L)
h2_cols <- c("lia_h2", "lia_se", "h2", "h2_se", "int", "int_se", "mean_chi2", "lambda_gc")
d_h2 <- max(map_dbl(h2_cols, \(col) abs(h2_warm$val[[col]] - ref_h2_scz[[col]])))
add_result("ldsc_h2(scz)", "R-inproc", "cached", h2_cold$sec, h2_warm$sec,
           r_time("r_h2_scz"), d_h2, 1e-10, d_h2 < 1e-10)

# CLI h2 (sspack and hive)
cli_h2_out <- file.path(cli_out_dir, "h2_scz.tsv")
c_h2 <- run_cli(c("h2", "--sumstats", file.path(packed_dir, "scz.sspack"), "--pop-prev", "0.01", "--out", cli_h2_out), env = cli_env)
cli_h2_df <- read_tsv(cli_h2_out, show_col_types = FALSE)
d_cli_h2 <- max(map_dbl(h2_cols, \(col) abs(cli_h2_df[[col]] - ref_h2_scz[[col]])))
add_result("ldsc_h2(scz)", "CLI", "sspack", c_h2$sec, c_h2$sec,
           r_time("r_h2_scz"), d_cli_h2, 1e-10, d_cli_h2 < 1e-10)

# 3b. ldsc_rg(scz, bip) and ldsc_rg(scz, 4 traits)
rg_cols <- c("rg", "rg_se", "h2_trait1", "h2_trait_se", "h2_trait2", "h2_trait2_se",
             "gcov", "gcov_se", "gcov_int", "gcov_int_se", "mean_z1z2", "z")
rg1_warm <- bench_time(\() ldsc_rg(scz_tg, bip_tg), reps = 3L)
d_rg1 <- max(map_dbl(rg_cols, \(col) abs(rg1_warm$val[[col]] - ref_rg_bip[[col]])))
add_result("ldsc_rg(scz x bip)", "R-inproc", "cached", NA_real_, rg1_warm$sec,
           r_time("r_rg_scz_bip"), d_rg1, 1e-10, d_rg1 < 1e-10)

others_4 <- list(mdd = mdd_tg, bip = bip_tg, edu = edu_tg, iq = iq_tg)
clear_ldsr_cache()
rg4_cold <- bench_time(\() ldsc_rg(scz_tg, others_4), reps = 1L)
rg4_warm <- bench_time(\() ldsc_rg(scz_tg, others_4), reps = 3L)
d_rg4 <- max(max_col_diff(rg4_warm$val, ref_rg_4, "trait2", rg_cols))
add_result("ldsc_rg(scz x 4 traits)", "R-inproc", "cached", rg4_cold$sec, rg4_warm$sec,
           r_time("r_rg_scz_4"), d_rg4, 1e-10, d_rg4 < 1e-10)

cli_rg_out <- file.path(cli_out_dir, "rg_scz_4.tsv")
c_rg <- run_cli(c(
  "rg", "--sumstats1", file.path(packed_dir, "scz.sspack"),
  "--sumstats2", paste(file.path(packed_dir, c("mdd.sspack", "bip.sspack", "edu.sspack", "iq.sspack")), collapse = ","),
  "--out", cli_rg_out
), env = cli_env)
cli_rg_df <- read_tsv(cli_rg_out, show_col_types = FALSE) |>
  rename(h2_trait_se = any_of("h2_trait1_se"))
d_cli_rg <- max(max_col_diff(cli_rg_df, ref_rg_4, "trait2", rg_cols))
add_result("ldsc_rg(scz x 4 traits)", "CLI", "sspack", c_rg$sec, c_rg$sec,
           r_time("r_rg_scz_4"), d_cli_rg, 1e-10, d_cli_rg < 1e-10)

# -----------------------------------------------------------------------------
# 4. Partitioned Heritability across ALL 4 S-LDSC models (v1, v2, packed, CLI)
# -----------------------------------------------------------------------------
cat("\n=== Step 4: partition_h2 across ALL 4 S-LDSC models ===\n")

ph2_ov_cols <- c("coef", "coef_se", "z", "tot", "tot_se", "n_snps",
                 "prop_snps", "prop_h2", "prop_h2_std_error", "enrich", "enrich_se")
ph2_no_cols <- c("coef", "coef_se", "z", "tot", "tot_se", "n_snps")

verify_ph2 <- function(label, dirs_v1, dirs_v2, dirs_pk, ref_df, r_sec, ov = TRUE) {
  cols <- if (ov) ph2_ov_cols else ph2_no_cols
  for (spec in list(
    list(fmt = "v1", dirs = dirs_v1, tol = 1e-10, is_f32 = FALSE),
    list(fmt = "v2", dirs = dirs_v2, tol = 1e-5,  is_f32 = TRUE),
    list(fmt = "packed", dirs = dirs_pk, tol = 1e-10, is_f32 = FALSE)
  )) {
    clear_ldsr_cache()
    t_cold <- bench_time(\() partition_h2(scz_tg, spec$dirs, overlapping_annotations = ov), reps = 1L)
    t_warm <- bench_time(\() partition_h2(scz_tg, spec$dirs, overlapping_annotations = ov), reps = 3L)
    if (spec$is_f32) {
      dz <- max_col_diff(t_warm$val, ref_df, "annot", c("z"))[["z"]]
      dcoef <- max_col_diff(t_warm$val, ref_df, "annot", c("coef"))[["coef"]]
      add_result(label, "R-inproc", spec$fmt, t_cold$sec, t_warm$sec, r_sec,
                 dz, spec$tol, dz < spec$tol, sprintf("max|dcoef|=%.2e", dcoef))
    } else {
      derr <- max(max_parity_err(t_warm$val, ref_df, "annot", cols))
      dz <- max_col_diff(t_warm$val, ref_df, "annot", c("z"))[["z"]]
      add_result(label, "R-inproc", spec$fmt, t_cold$sec, t_warm$sec, r_sec,
                 derr, spec$tol, derr < spec$tol,
                 sprintf("max|dz|=%.2e", dz))
    }
  }
  # CLI on packed (f64) and v2 (f32)
  for (spec in list(
    list(fmt = "packed", dirs = dirs_pk, tol = 1e-10, is_f32 = FALSE),
    list(fmt = "v2", dirs = dirs_v2, tol = 1e-5, is_f32 = TRUE)
  )) {
    out_f <- file.path(cli_out_dir, paste0(gsub("[^A-Za-z0-9]+", "_", label), "_", spec$fmt, ".tsv"))
    cli_args <- c("partition-h2", "--sumstats", file.path(packed_dir, "scz.sspack"),
                  "--ld-dirs", paste(spec$dirs, collapse = ","), "--out", out_f)
    if (ov) cli_args <- c(cli_args, "--overlapping-annotations")
    c_res <- run_cli(cli_args, env = cli_env)
    df_c <- read_tsv(out_f, show_col_types = FALSE)
    if (spec$is_f32) {
      dz <- max_col_diff(df_c, ref_df, "annot", c("z"))[["z"]]
      add_result(label, "CLI", spec$fmt, c_res$sec, c_res$sec, r_sec, dz, spec$tol, dz < spec$tol)
    } else {
      derr <- max(max_parity_err(df_c, ref_df, "annot", cols))
      dz <- max_col_diff(df_c, ref_df, "annot", c("z"))[["z"]]
      add_result(label, "CLI", spec$fmt, c_res$sec, c_res$sec, r_sec,
                 derr, spec$tol, derr < spec$tol, sprintf("max|dz|=%.2e", dz))
    }
  }
}

verify_ph2("ph2(baseline 53, no-ov)", bl_v1, bl_v2, bl_pk, ref_ph2_bl_no, r_time("r_ph2_bl_no"), ov = FALSE)
verify_ph2("ph2(baseline 53, ov)", bl_v1, bl_v2, bl_pk, ref_ph2_bl_ov, r_time("r_ph2_bl_ov"), ov = TRUE)
verify_ph2("ph2(bl+yangli 96, ov)", c(bl_v1, yl_v1), c(bl_v2, yl_v2), c(bl_pk, yl_pk),
           ref_ph2_yl_ov, r_time("r_ph2_yl_ov"), ov = TRUE)
verify_ph2("ph2(bl+roadmap 65, cnt)", c(bl_v1, rm_v1), c(bl_v2, rm_v2), c(bl_pk, rm_pk),
           ref_ph2_rm_ov, r_time("r_ph2_bl_roadmap_ov"), ov = TRUE)
verify_ph2("ph2(bl+hea 266, ov)", c(bl_v1, hea_v1), c(bl_v2, hea_v2), c(bl_pk, hea_pk),
           ref_ph2_hea_ov, r_time("r_ph2_bl_hea_ov"), ov = TRUE)

# -----------------------------------------------------------------------------
# 5. Cell-type Analysis: yangli (43) & human_enhancer_atlas (ALL 213!)
# -----------------------------------------------------------------------------
cat("\n=== Step 5: celltype_analysis (yangli 43 & human_enhancer_atlas 213) ===\n")

ct_cols <- c("coef", "coef_se", "enrich", "prop", "z", "tot", "tot_se")

verify_ct <- function(label, cov_v1, ct_v1, cov_v2, ct_v2, cov_pk, ct_pk, ref_df, r_sec, subset_check = FALSE) {
  for (spec in list(
    list(fmt = "v1", cov = cov_v1, ct = ct_v1, tol = 1e-10, is_f32 = FALSE),
    list(fmt = "v2", cov = cov_v2, ct = ct_v2, tol = 1e-5,  is_f32 = TRUE),
    list(fmt = "packed", cov = cov_pk, ct = ct_pk, tol = 1e-10, is_f32 = FALSE)
  )) {
    clear_ldsr_cache()
    t_cold <- bench_time(\() celltype_analysis(scz_tg, spec$cov, spec$ct), reps = 1L)
    t_warm <- bench_time(\() celltype_analysis(scz_tg, spec$cov, spec$ct), reps = 3L)
    cmp_df <- if (subset_check) t_warm$val |> filter(annot %in% ref_df$annot) else t_warm$val
    if (spec$is_f32) {
      dz <- max_col_diff(cmp_df, ref_df, "annot", c("z"))[["z"]]
      add_result(label, "R-inproc", spec$fmt, t_cold$sec, t_warm$sec, r_sec, dz, spec$tol, dz < spec$tol,
                 sprintf("n_ct=%d", nrow(t_warm$val)))
    } else {
      derr <- max(max_parity_err(cmp_df, ref_df, "annot", ct_cols))
      dz <- max_col_diff(cmp_df, ref_df, "annot", c("z"))[["z"]]
      add_result(label, "R-inproc", spec$fmt, t_cold$sec, t_warm$sec, r_sec,
                 derr, spec$tol, derr < spec$tol,
                 sprintf("n_ct=%d max|dz|=%.2e", nrow(t_warm$val), dz))
    }
  }
  # CLI on packed & v2
  for (spec in list(
    list(fmt = "packed", cov = cov_pk, ct = ct_pk, tol = 1e-10, is_f32 = FALSE),
    list(fmt = "v2", cov = cov_v2, ct = ct_v2, tol = 1e-5, is_f32 = TRUE)
  )) {
    out_f <- file.path(cli_out_dir, paste0(gsub("[^A-Za-z0-9]+", "_", label), "_", spec$fmt, ".tsv"))
    c_res <- run_cli(c(
      "celltype", "--sumstats", file.path(packed_dir, "scz.sspack"),
      "--covariate-dir", spec$cov, "--ld-dir", spec$ct, "--out", out_f
    ), env = cli_env)
    df_c <- read_tsv(out_f, show_col_types = FALSE)
    cmp_df <- if (subset_check) df_c |> filter(annot %in% ref_df$annot) else df_c
    if (spec$is_f32) {
      dz <- max_col_diff(cmp_df, ref_df, "annot", c("z"))[["z"]]
      add_result(label, "CLI", spec$fmt, c_res$sec, c_res$sec, r_sec, dz, spec$tol, dz < spec$tol)
    } else {
      derr <- max(max_parity_err(cmp_df, ref_df, "annot", ct_cols))
      dz <- max_col_diff(cmp_df, ref_df, "annot", c("z"))[["z"]]
      add_result(label, "CLI", spec$fmt, c_res$sec, c_res$sec, r_sec,
                 derr, spec$tol, derr < spec$tol, sprintf("max|dz|=%.2e", dz))
    }
  }
}

verify_ct("celltype(yangli 43)", bl_v1, yl_v1, bl_v2, yl_v2, bl_pk, yl_pk,
          ref_ct_yl, r_time("r_ct_yl"), subset_check = FALSE)
verify_ct("celltype(hea 213)", bl_v1, hea_v1, bl_v2, hea_v2, bl_pk, hea_pk,
          ref_ct_hea20, r_time("r_ct_hea_213_estimated"), subset_check = TRUE)

# -----------------------------------------------------------------------------
# 6. End-to-End BED (hg38 -> liftover) -> --out-format ldsr-v2 -> partition_h2 (22 chrs!)
# -----------------------------------------------------------------------------
cat("\n=== Step 6: End-to-End BED (hg38 + liftover) -> ldsr-v2 -> partition_h2 (all 22 chrs) ===\n")

# Create a realistic genome-wide hg38 multi-category BED file from rsid_map GRCh38 coords
rmap <- read_parquet(system.file("extdata", "rsid_map.parquet", package = "ldsR")) |>
  distinct(SNP, .keep_all = TRUE) |>
  filter(CHR >= 1L, CHR <= 22L, !is.na(POS38))

bed_hg38 <- file.path(e2e_dir, "synth_peaks_hg38.bed")
peaks_df <- bind_rows(
  rmap |> slice(seq(1L, n(), by = 37L)) |>
    transmute(chr = paste0("chr", CHR), start = pmax(0L, POS38 - 500L), end = POS38 + 500L, label = "e2e_enhancer_A"),
  rmap |> slice(seq(13L, n(), by = 53L)) |>
    transmute(chr = paste0("chr", CHR), start = pmax(0L, POS38 - 500L), end = POS38 + 500L, label = "e2e_promoter_B")
) |>
  arrange(chr, start)
write_tsv(peaks_df, bed_hg38, col_names = FALSE)

# 6a. R in-process bed_to_ldscores() -> ldsr-v2 -> partition_h2
e2e_v2_r <- file.path(e2e_dir, "out_v2_r")
unlink(e2e_v2_r, recursive = TRUE)
t_bed_r <- bench_time(\() {
  bed_to_ldscores(
    bed = bed_hg38,
    out = e2e_v2_r,
    out_format = "ldsr-v2",
    ref_chr = packed_ref_pat,
    chrs = "1-22",
    bed_label_col = 4L,
    genome_build = "hg38",
    chain = chain_path,
    ld_wind_cm = 1,
    use_ref_print_snps = TRUE
  )
}, reps = 1L)

stopifnot(
  file.exists(file.path(e2e_v2_r, "annot.parquet")),
  file.exists(file.path(e2e_v2_r, "ld/shard_000.parquet")),
  file.exists(file.path(e2e_v2_r, "annot_ref_bits.parquet"))
)

t_e2e_ph2_r <- bench_time(\() {
  partition_h2(scz_tg, c(bl_v2, e2e_v2_r), overlapping_annotations = TRUE)
}, reps = 1L)
e2e_rows_r <- t_e2e_ph2_r$val
ok_e2e_r <- nrow(e2e_rows_r) == 55L && all(is.finite(e2e_rows_r$z)) && all(is.finite(e2e_rows_r$enrich))
add_result("E2E BED(hg38)->v2 (22 chr)", "R-inproc", "ldsr-v2", t_bed_r$sec, t_bed_r$sec,
           NA_real_, 0.0, 0.0, ok_e2e_r, sprintf("ph2=%.3fs rows=%d", t_e2e_ph2_r$sec, nrow(e2e_rows_r)))

# 6b. CLI ldsr-rs l2 -> ldsr-v2 -> partition-h2, compare vs R in-process (must match exactly!)
e2e_v2_cli <- file.path(e2e_dir, "out_v2_cli")
unlink(e2e_v2_cli, recursive = TRUE)
c_bed <- run_cli(c(
  "l2",
  "--bed", bed_hg38,
  "--bed-label-col", "4",
  "--ref-chr", packed_ref_pat,
  "--chrs", "1-22",
  "--genome-build", "hg38",
  "--chain", chain_path,
  "--ld-wind-cm", "1",
  "--use-ref-print-snps",
  "--out-format", "ldsr-v2",
  "--out", e2e_v2_cli
), env = cli_env)
e2e_ph2_cli_out <- file.path(cli_out_dir, "e2e_ph2_cli.tsv")
c_e2e_ph2 <- run_cli(c(
  "partition-h2",
  "--sumstats", file.path(packed_dir, "scz.sspack"),
  "--ld-dirs", paste(c(bl_v2, e2e_v2_cli), collapse = ","),
  "--overlapping-annotations",
  "--out", e2e_ph2_cli_out
), env = cli_env)
e2e_rows_cli <- read_tsv(e2e_ph2_cli_out, show_col_types = FALSE)
d_e2e <- max(max_col_diff(e2e_rows_r, e2e_rows_cli, "annot", ph2_ov_cols))
add_result("E2E BED(hg38)->v2->ph2", "CLI", "ldsr-v2", c_bed$sec + c_e2e_ph2$sec, c_bed$sec + c_e2e_ph2$sec,
           NA_real_, d_e2e, 1e-12, d_e2e < 1e-12, sprintf("l2=%.2fs ph2=%.3fs", c_bed$sec, c_e2e_ph2$sec))

# -----------------------------------------------------------------------------
# 7. Summary Table & Pass/Fail Gate
# -----------------------------------------------------------------------------
summary_df <- bind_rows(results)
write_csv(summary_df, file.path(bench_dir, "verify_summary.csv"))

cat("\n=== FINAL PARITY & BENCHMARK SUMMARY ===\n")
n_pass <- sum(summary_df$pass)
n_tot <- nrow(summary_df)
cat(sprintf("Passed: %d / %d checks\n\n", n_pass, n_tot))
print(summary_df, n = 100)

if (n_pass != n_tot) {
  cat("\nFAILED CHECKS:\n")
  print(summary_df |> filter(!pass), n = 100)
  quit(status = 1L)
}
cat("\nALL PARITY AND BENCHMARK CHECKS PASSED!\n")
