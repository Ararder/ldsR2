#' Munge GWAS summary statistics (`munge_sumstats.py` equivalent)
#'
#' Applies, in order, the same filters as `ldsR::munge()`:
#' 1. SNP present in the `eur_w_ld` reference panel
#' 2. SNP is an rsID (`^[rR][sS]?\\d{1,10}$`)
#' 3. `INFO > info_filter` (if an `INFO` column exists)
#' 4. `eaf_filter < EAF < 1 - eaf_filter` (if an `EAF` column exists)
#' 5. duplicated RSIDs removed (first occurrence kept)
#' 6. strand-ambiguous variants (A/T, C/G) removed
#' 7. `N > round(quantile(N, 0.9) / 1.5)`
#'
#' Rows with non-finite `Z` or `N` are dropped as well. The work is done in Rust; the returned
#' tibble carries a cached external pointer so that downstream calls ([ldsc_h2()], [ldsc_rg()],
#' [partition_h2()], [celltype_analysis()]) need no data marshaling.
#'
#' @param dset a data.frame/tibble with columns `RSID` (or `SNP`), `A1`, `A2`, `Z`, `N` and
#'   optional `INFO`, `EAF`, `B`, `SE`, `P`.
#' @param info_filter INFO score threshold (strictly greater is kept).
#' @param eaf_filter effect-allele-frequency threshold; `0.01` keeps `0.01 < EAF < 0.99`.
#'
#' @return a [tibble::tibble()] with columns `RSID`, `A1`, `A2`, `Z`, `N` (plus `B`, `SE`, `P`, `EAF`
#'   when present in the input).
#' @export
munge <- function(dset, info_filter = 0.9, eaf_filter = 0.01) {
  stopifnot("`dset` must be a data.frame" = inherits(dset, "data.frame"))
  if ("SNP" %in% colnames(dset) && !"RSID" %in% colnames(dset)) {
    dset <- dplyr::rename(dset, RSID = "SNP")
  }
  check_columns(c("RSID", "A1", "A2", "Z", "N"), dset, "dset")
  keep <- .Call(c_ldsr_munge_idx, dset, .eur_weights(), as.double(info_filter), as.double(eaf_filter))
  cols <- intersect(c("RSID", "A1", "A2", "Z", "N", "B", "SE", "P", "EAF"), colnames(dset))
  out <- dset[keep, cols, drop = FALSE] |>
    tibble::as_tibble()
  .ldsr_attach_handle(out, .Call(c_ldsr_ss_from_df, out, "trait"))
}

#' Parse the output of `tidyGWAS::tidyGWAS()` into munged summary statistics
#'
#' With a path, the `tidyGWAS_hivestyle/` dataset is read, filtered and merged natively in Rust
#' (parallel across chromosome partitions); with a data.frame the columns `RSID`, `EffectAllele`,
#' `OtherAllele`, `B`, `SE`, `N`/`EffectiveN` are mapped and passed through [munge()].
#'
#' @param tbl path to a tidyGWAS output directory (or its `tidyGWAS_hivestyle/` sub-directory), or a
#'   tidyGWAS data.frame/tibble.
#' @param n sample-size column to use: `"N"` or `"EffectiveN"`.
#'
#' @return a munged [tibble::tibble()] (see [munge()]) carrying a cached zero-copy handle.
#' @export
#' @examples \dontrun{
#' ss <- from_tidyGWAS("path/to/tidyGWAS/cleaned")
#' ldsc_h2(ss)
#' }
from_tidyGWAS <- function(tbl, n = c("N", "EffectiveN")) {
  n <- rlang::arg_match(n)

  if (inherits(tbl, "data.frame")) {
    check_columns(c("RSID", "EffectAllele", "OtherAllele", "B", "SE", n), tbl, "tbl")
    mapped <- tbl |>
      dplyr::mutate(Z = B / SE) |>
      dplyr::select(
        RSID = "RSID",
        A1 = "EffectAllele",
        A2 = "OtherAllele",
        "Z",
        N = dplyr::all_of(n),
        dplyr::any_of(c("B", "SE", "P", "INFO", "EAF"))
      )
    return(munge(mapped))
  }

  if (!(is.character(tbl) && length(tbl) == 1L)) {
    cli::cli_abort("`tbl` must be a path or a data.frame")
  }
  check_is_path(tbl)
  ptr <- .Call(c_ldsr_ss_load, normalizePath(tbl), n, TRUE, .eur_weights())
  cols <- .Call(c_ldsr_ss_export, ptr)
  .ldsr_attach_handle(tibble::as_tibble(cols), ptr)
}
