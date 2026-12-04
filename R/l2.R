# LD-score creation (PLINK / BED -> LD scores) calling `ldsr_core::l2::runner::run_l2()` in-process.

# Turn named R arguments into CLI-style tokens: `ld_wind_cm = 1` -> "--ld-wind-cm", "1";
# TRUE -> flag only; FALSE/NULL dropped; vectors comma-joined.
.l2_tokens <- function(args) {
  args <- args[!vapply(args, is.null, logical(1L))]
  if (length(args) > 0L && (is.null(names(args)) || any(!nzchar(names(args))))) {
    cli::cli_abort("All L2 options must be named, e.g. {.code ld_wind_cm = 1}")
  }
  purrr::imap(args, \(v, nm) {
    flag <- paste0("--", gsub("_", "-", nm, fixed = TRUE))
    if (is.logical(v)) {
      if (isTRUE(v)) flag else character(0)
    } else {
      c(flag, paste(format(v, scientific = FALSE, trim = TRUE), collapse = ","))
    }
  }) |>
    unlist(use.names = FALSE) |>
    as.character()
}

#' Compute LD scores with any `ldsr-rs l2` option
#'
#' Thin in-process wrapper over the Rust L2 engine. Every flag of `ldsr-rs l2` is available as a named
#' argument (underscores for hyphens): `ldsr_l2(bfile = "1000G.21", annot = "baseline.21.annot.gz",
#' ld_wind_cm = 1, print_snps = "hm_snp.txt", out = "out/baseline.21")`. Logical `TRUE` becomes a
#' bare flag, `FALSE`/`NULL` are dropped, vectors are comma-joined.
#'
#' @param ... named L2 options.
#' @param threads number of threads (default: all cores).
#' @return `NULL`, invisibly (results are written to disk).
#' @export
ldsr_l2 <- function(..., threads = NULL) {
  args <- c(rlang::list2(...), list(threads = threads))
  .Call(c_ldsr_l2, .l2_tokens(args))
  invisible(NULL)
}

#' LD scores of BED / gene-set annotations
#'
#' Scores one or more genomic BED files (optionally lifted over from hg38) against a PLINK
#' reference panel or a packed `.ldscref`, writing an `ldsR`-ready directory (`ld.parquet`,
#' `annot.parquet`, `annot_ref.parquet`) or the scalable v2 layout with `out_format = "ldsr-v2"`.
#'
#' @param bed BED file(s), a directory of BEDs, or `NULL` when `bed_manifest` is used.
#' @param bfile PLINK prefix (`.bed/.bim/.fam`) of one chromosome, or `NULL` when `ref`,
#'   `bfile_chr` or `ref_chr` is supplied via `...`.
#' @param out output prefix / directory.
#' @param ref optional packed reference panel (`.ldscref`).
#' @param out_format `"ldsr"` (default), `"ldsr-v2"`, `"parquet"`, `"tsv"` or `"ldsc"`.
#' @param ... further named L2 options, e.g. `genome_build = "hg38"`, `windowsize = 100000`,
#'   `ld_wind_cm = 1`, `bfile_chr = "ref/1000G.{chr}"`, `chrs = "1-22"`. See [ldsr_l2()].
#' @param threads number of threads (default: all cores).
#' @return `out`, invisibly.
#' @export
bed_to_ldscores <- function(bed = NULL, bfile = NULL, out, ref = NULL, out_format = NULL, ...,
                            threads = NULL) {
  if (is.null(bed) && is.null(rlang::list2(...)$bed_manifest)) {
    cli::cli_abort("Provide `bed` (or `bed_manifest = ` via `...`).")
  }
  ldsr_l2(bed = bed, bfile = bfile, ref = ref, out = out, out_format = out_format, ..., threads = threads)
  invisible(out)
}

#' Pack a PLINK reference panel into a zero-copy `.ldscref`
#'
#' @param bfile PLINK prefix of one chromosome (single-chromosome mode), or `NULL`.
#' @param out output `.ldscref` path (single-chromosome mode) or pattern (multi-chromosome mode).
#' @param bfile_chr multi-chromosome PLINK prefix pattern (`"ref/1000G.{chr}"`); `out` is then the
#'   `.ldscref` pattern and all `chrs` are packed.
#' @param ... further named L2 options (`maf`, `extract`, `keep`, `print_snps`, `chrs`, ...).
#' @param threads number of threads (default: all cores).
#' @return `out`, invisibly.
#' @export
pack_ref <- function(bfile = NULL, out, bfile_chr = NULL, ..., threads = NULL) {
  if (is.null(bfile) == is.null(bfile_chr)) {
    cli::cli_abort("Supply exactly one of `bfile` or `bfile_chr`.")
  }
  if (is.null(bfile_chr)) {
    ldsr_l2(bfile = bfile, pack_ref = out, ..., threads = threads)
  } else {
    ldsr_l2(bfile_chr = bfile_chr, pack_ref_chr = out, ..., threads = threads)
  }
  invisible(out)
}
