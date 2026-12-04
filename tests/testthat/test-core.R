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
