test_that("helper functions match ldsR", {
  expect_equal(calc_effective_n(500, 1000), 4 / (1 / 500 + 1 / 1000))
  expect_equal(
    liability_h2(0.25, 0.02),
    0.25 * 0.02^2 * 0.98^2 / 0.5 / 0.5 / dnorm(qnorm(0.02))^2
  )
})

synthetic_sumstats <- function(seed = 1) {
  rs <- reference_snps()
  set.seed(seed)
  tibble::tibble(
    RSID = rs,
    A1 = "A",
    A2 = "C",
    Z = stats::rnorm(length(rs)),
    N = 100000
  )
}

test_that("munge attaches a zero-copy handle that survives until mutation", {
  ss <- munge(synthetic_sumstats())
  expect_s3_class(ss, "tbl_df")
  expect_named(ss, c("RSID", "A1", "A2", "Z", "N"))
  expect_true(has_cached_handle(ss))

  ss_mut <- ss
  ss_mut$Z[10] <- ss_mut$Z[10] + 1
  expect_false(has_cached_handle(ss_mut))

  ss_filt <- ss[ss$Z^2 < 20, ]
  expect_false(has_cached_handle(ss_filt))
})

test_that("ldsc_h2 / ldsc_rg work on cached and re-marshaled input with identical results", {
  ss <- munge(synthetic_sumstats(2))
  h_cached <- ldsc_h2(ss)
  expect_true(all(is.finite(unlist(h_cached))))

  shuffled <- ss[sample.int(nrow(ss)), ]
  expect_false(has_cached_handle(shuffled))
  h_marsh <- ldsc_h2(shuffled)
  expect_equal(h_cached, h_marsh, tolerance = 1e-10)

  rg <- ldsc_rg(ss, list(self = ss, again = shuffled))
  expect_equal(nrow(rg), 2L)
  expect_equal(rg$trait2, c("self", "again"))
  expect_equal(abs(rg$rg), c(1, 1), tolerance = 0.05)
})

test_that("reference_snps returns rsIDs", {
  rs <- reference_snps("hm3")
  expect_type(rs, "character")
  expect_gt(length(rs), 1e6)
  expect_true(all(startsWith(rs[1:100], "rs")))
})

test_that("cache helpers run", {
  clear_ldsr_cache()
  expect_equal(unname(ldsr_cache_info()), c(0L, 0L, 0L))
})

test_that("errors are informative", {
  expect_error(ldsc_h2(tibble::tibble(x = 1)), "RSID")
  expect_error(partition_h2(tibble::tibble(RSID = "rs1", Z = 1, N = 1), "/nonexistent"), "does not exist")
})

test_that("bundled ldsr_example_data runs end-to-end", {
  ex <- ldsr_example_data()
  scz <- from_tidyGWAS(ex$scz_tidygwas)
  bip <- from_tidyGWAS(ex$bip_tidygwas)
  expect_true(nrow(scz) >= 2000L)
  expect_true(has_cached_handle(scz))

  h2 <- ldsc_h2(scz, pop_prev = 0.01, sample_prev = 0.35)
  expect_true(is.finite(h2$h2) && is.finite(h2$lia_h2))

  rg <- ldsc_rg(scz, list(bip = bip))
  expect_equal(nrow(rg), 1L)
  expect_true(is.finite(rg$rg))

  ph2 <- partition_h2(scz, ex$baseline_v2, overlapping_annotations = TRUE)
  expect_equal(nrow(ph2), 3L)
  expect_true(all(is.finite(ph2$coef)))

  ct <- celltype_analysis(scz, ex$baseline_v2, ex$celltypes_v2)
  expect_equal(nrow(ct), 2L)
  expect_true(all(is.finite(ct$z)))

  out_dir <- tempfile("bed_ex_")
  on.exit(unlink(out_dir, recursive = TRUE), add = TRUE)
  bed_to_ldscores(bed = ex$mini_bed, bfile = ex$mini_bfile, out = out_dir, out_format = "ldsr-v2", ld_wind_cm = 1)
  expect_true(file.exists(file.path(out_dir, "annot.parquet")))
  expect_true(file.exists(file.path(out_dir, "annot_ref_bits.parquet")))
})

test_that("ldsc_h2_diff and ldsc_rg_diff work end-to-end", {
  ex <- ldsr_example_data()
  scz <- from_tidyGWAS(ex$scz_tidygwas)
  bip <- from_tidyGWAS(ex$bip_tidygwas)

  hd <- ldsc_h2_diff(scz, bip, pop_prev1 = 0.01, sample_prev1 = 0.35, pop_prev2 = 0.01, sample_prev2 = 0.35)
  expect_s3_class(hd, "tbl_df")
  expect_named(hd, c("h2_1", "h2_2", "diff", "diff_jackknife", "diff_se", "z", "p"))
  expect_true(all(is.finite(unlist(hd))))
  expect_equal(hd$diff, hd$h2_1 - hd$h2_2, tolerance = 1e-12)

  hd_blk <- ldsc_h2_diff(scz, bip, return_blocks = TRUE)
  expect_equal(length(hd_blk$H1), 200L)
  expect_equal(length(hd_blk$H2), 200L)

  # Identical traits: diff == 0
  hd0 <- ldsc_h2_diff(scz, scz)
  expect_equal(hd0$diff, 0, tolerance = 1e-12)

  # rg_diff with shared trait and slightly perturbed second pair
  bip2 <- bip
  bip2$Z <- bip2$Z * 0.8 + stats::rnorm(nrow(bip2), sd = 0.2)
  rd <- ldsc_rg_diff(list(scz, bip), list(scz, bip2))
  expect_s3_class(rd, "tbl_df")
  expect_named(rd, c("rg1", "rg2", "diff", "diff_jackknife", "diff_se", "z", "p"))
  expect_true(all(is.finite(unlist(rd))))
  expect_equal(rd$diff, rd$rg1 - rd$rg2, tolerance = 1e-12)
})

test_that("to_rsid maps GRCh37/GRCh38 coordinates to RSIDs", {
  skip_if_not_installed("arrow")
  ref_path <- system.file("extdata", "rsid_map.parquet", package = "ldsR2")
  expect_true(file.exists(ref_path))
  sample_ref <- arrow::read_parquet(ref_path) |>
    dplyr::slice_head(n = 10)
  d37 <- tibble::tibble(
    CHR = paste0("chr", sample_ref$CHR),
    POS = sample_ref$POS37,
    A1 = sample_ref$ALT,
    A2 = sample_ref$REF
  )
  mapped <- suppressMessages(to_rsid(d37, build = "guess"))
  expect_equal(mapped$SNP, sample_ref$SNP)
})
