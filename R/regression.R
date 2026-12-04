#' Estimate SNP heritability with LD score regression
#'
#' Rust implementation of `ldsR::ldsc_h2()` (two-step IRWLS + block jackknife). The default
#' reference is the bundled `eur_w_ld` panel (M = 1,173,569); the panel is loaded once per R session.
#'
#' @param sumstat a tibble from [from_tidyGWAS()] / [munge()] (zero-copy when unmodified), any
#'   data.frame with `RSID` (or `SNP`), `Z`, `N`, or a path to a `.sspack` / `.parquet` / `.tsv` file.
#' @param pop_prev optional population prevalence (adds liability-scale `lia_h2`, `lia_se`).
#' @param sample_prev sample prevalence (default 0.5 = effective N).
#' @param weights `NULL` (bundled `eur_w_ld`) or a path to a weights file with `SNP`, `L2`.
#' @param M number of SNPs in the reference panel (required with custom `weights`).
#' @param n_blocks number of jackknife blocks.
#' @param twostep chi^2 cutoff of the first regression step.
#'
#' @return a [tibble::tibble()] with `h2`, `h2_se`, `int`, `int_se`, `mean_chi2`, `lambda_gc`
#'   (and `lia_h2`, `lia_se` first when `pop_prev` is given).
#' @export
ldsc_h2 <- function(sumstat, pop_prev = NULL, sample_prev = 0.5, weights = NULL, M = NULL,
                    n_blocks = 200, twostep = 30) {
  stopifnot("sample_prev must be a scalar double" = rlang::is_scalar_double(sample_prev))
  w <- .resolve_weights(weights, .eur_weights, need_M = TRUE, M = M)
  M <- w$M %||% 1173569
  ptr <- .ldsr_handle(sumstat)
  res <- .Call(
    c_ldsr_h2, ptr, w$path, as.double(M),
    if (is.null(pop_prev)) NULL else as.double(pop_prev),
    as.double(sample_prev), as.integer(n_blocks), as.double(twostep)
  )
  out <- tibble::tibble(
    h2 = res[[1]], h2_se = res[[2]], int = res[[3]], int_se = res[[4]],
    mean_chi2 = res[[5]], lambda_gc = res[[6]]
  )
  if (!is.null(pop_prev)) {
    out <- tibble::add_column(out, lia_h2 = res[[7]], lia_se = res[[8]], .before = 1L)
  }
  out
}

#' Estimate genetic correlation with LD score regression
#'
#' Rust implementation of `ldsR::ldsc_rg()`. `sumstats2` may be a single trait or a (named) list of
#' traits; all trait pairs run in parallel.
#'
#' @param sumstats1 first trait (tibble from [from_tidyGWAS()] / [munge()], data.frame with
#'   `RSID`/`SNP`, `A1`, `A2`, `Z`, `N`, or a file path).
#' @param sumstats2 second trait, or a list of traits (names become the `trait2` column).
#' @inheritParams ldsc_h2
#'
#' @return a [tibble::tibble()] with `rg`, `rg_se`, `h2_trait1`, `h2_trait_se`, `h2_trait2`,
#'   `h2_trait2_se`, `gcov`, `gcov_se`, `gcov_int`, `gcov_int_se`, `mean_z1z2`, `z`, `p`
#'   (with a leading `trait2` column when `sumstats2` is a list).
#' @export
ldsc_rg <- function(sumstats1, sumstats2, weights = NULL, M = NULL, n_blocks = 200, twostep = 30) {
  w <- .resolve_weights(weights, .eur_weights, need_M = TRUE, M = M)
  M <- w$M %||% 1173569
  single2 <- inherits(sumstats2, "data.frame") || inherits(sumstats2, "externalptr") ||
    (is.character(sumstats2) && length(sumstats2) == 1L)
  s2_list <- if (single2) list(sumstats2) else as.list(sumstats2)
  if (length(s2_list) == 0L) cli::cli_abort("`sumstats2` is empty")

  p1 <- .ldsr_handle(sumstats1)
  p2 <- purrr::map(s2_list, .ldsr_handle)
  mat <- .Call(c_ldsr_rg_many, p1, p2, w$path, as.double(M), as.integer(n_blocks), as.double(twostep))

  out <- tibble::tibble(
    rg = mat[1, ], rg_se = mat[2, ],
    h2_trait1 = mat[3, ], h2_trait_se = mat[4, ],
    h2_trait2 = mat[5, ], h2_trait2_se = mat[6, ],
    gcov = mat[7, ], gcov_se = mat[8, ],
    gcov_int = mat[9, ], gcov_int_se = mat[10, ],
    mean_z1z2 = mat[11, ], z = mat[12, ], p = mat[13, ]
  )
  if (!single2) {
    nms <- names(s2_list) %||% as.character(seq_along(s2_list))
    out <- tibble::add_column(out, trait2 = nms, .before = 1L)
  }
  out
}

#' Partitioned heritability (stratified LD score regression)
#'
#' Supports `ldsR` v1 Parquet directories, v2 sharded `Float32` directories (with
#' `annot_ref_bits.parquet`) and `.ldsrpack` files. LD directories are cached per session.
#'
#' @inheritParams ldsc_h2
#' @param ldscore_dirs LD-score directories / `.ldsrpack` files (character vector or list).
#' @param subset_annots optional annotation names to keep (see [get_annot_names()]).
#' @param overlapping_annotations adjust enrichment for overlapping annotations.
#' @param weights `NULL` (bundled `1000G_Phase3_weights_hm3_no_MHC`) or a path to a weights file.
#' @param chisq_max optional upper limit on chi^2 (SNPs with larger chi^2 are removed).
#'
#' @return a [tibble::tibble()] sorted by descending `z`, with `annot`, `coef`, `coef_se`, `z`,
#'   `tot`, `tot_se`, `n_snps` (+ `prop_snps`, `prop_h2`, `prop_h2_std_error`, `enrich`,
#'   `enrich_se` when `overlapping_annotations = TRUE`).
#' @export
partition_h2 <- function(sumstat, ldscore_dirs, subset_annots = NULL, overlapping_annotations = FALSE,
                         weights = NULL, n_blocks = 200, chisq_max = NULL) {
  stopifnot("`subset_annots` must be character" = is.null(subset_annots) || is.character(subset_annots))
  stopifnot(rlang::is_scalar_logical(overlapping_annotations))
  ldscore_dirs <- as.character(unlist(ldscore_dirs))
  purrr::walk(ldscore_dirs, check_is_path)
  w <- .resolve_weights(weights, .hm3_weights)
  cm <- if (overlapping_annotations) .common_snps_or_null() else NULL
  ptr <- .ldsr_handle(sumstat)
  .Call(
    c_ldsr_partition_h2, ptr, normalizePath(ldscore_dirs), subset_annots,
    isTRUE(overlapping_annotations),
    if (is.null(chisq_max)) NULL else as.double(chisq_max),
    w$path, cm, as.integer(n_blocks)
  ) |>
    tibble::as_tibble()
}

#' Cell-type analysis: every annotation conditioned on a baseline model
#'
#' Rust implementation of `ldsR::celltype_analysis()`; all cell types are evaluated in parallel.
#'
#' @inheritParams partition_h2
#' @param covariate_dir baseline LD-score directory (or `.ldsrpack`).
#' @param ldscore_dir cell-type LD-score directory (or `.ldsrpack`); each annotation is tested while
#'   adjusting for all annotations in `covariate_dir`.
#'
#' @return a [tibble::tibble()] with `annot`, `coef`, `coef_se`, `enrich`, `prop`, `z`, `tot`,
#'   `tot_se` (or the overlap-adjusted layout of [partition_h2()] when
#'   `overlapping_annotations = TRUE`).
#' @export
celltype_analysis <- function(sumstat, covariate_dir, ldscore_dir, weights = NULL,
                              overlapping_annotations = FALSE, n_blocks = 200, chisq_max = NULL) {
  check_is_path(covariate_dir)
  check_is_path(ldscore_dir)
  w <- .resolve_weights(weights, .hm3_weights)
  cm <- if (overlapping_annotations) .common_snps_or_null() else NULL
  ptr <- .ldsr_handle(sumstat)
  .Call(
    c_ldsr_celltype, ptr, normalizePath(covariate_dir), normalizePath(ldscore_dir),
    isTRUE(overlapping_annotations),
    if (is.null(chisq_max)) NULL else as.double(chisq_max),
    w$path, cm, as.integer(n_blocks)
  ) |>
    tibble::as_tibble()
}

.common_snps_or_null <- function() {
  tryCatch(.common_snps(), error = \(e) NULL)
}
