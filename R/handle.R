# Zero-copy sumstats handle -------------------------------------------------------------------
#
# `from_tidyGWAS()` / `munge()` return a tibble carrying two attributes:
#   .ldsr_sumstats_ptr    external pointer to the Rust-side `Arc<SsHandle>` (C finalizer attached)
#   .ldsr_sumstats_check  tiny integrity fingerprint (length, first/last/sum of Z and N, first/last RSID)
# Every regression entrypoint calls `.ldsr_handle()`: if the pointer is alive AND the fingerprint still
# matches the tibble, R -> Rust marshaling costs ~0 ms; otherwise (the user filtered / edited / reloaded
# the tibble) the columns are marshaled through zero-copy C pointers and a fresh handle is built.

.ldsr_check <- function(df) {
  id <- df[["RSID"]] %||% df[["SNP"]]
  z <- df[["Z"]]
  n <- df[["N"]]
  len <- length(z)
  if (len == 0L || is.null(id)) return(list(n = len))
  a1 <- df[["A1"]]
  a2 <- df[["A2"]]
  list(
    n = len,
    z = c(z[[1L]], z[[len]], sum(as.double(z))),
    nn = c(n[[1L]], n[[len]], sum(as.double(n))),
    id = c(id[[1L]], id[[len]]),
    a1 = if (is.null(a1)) NULL else c(a1[[1L]], a1[[len]]),
    a2 = if (is.null(a2)) NULL else c(a2[[1L]], a2[[len]])
  )
}

.ldsr_attach_handle <- function(df, ptr) {
  attr(df, ".ldsr_sumstats_ptr") <- ptr
  attr(df, ".ldsr_sumstats_check") <- .ldsr_check(df)
  df
}

# TRUE if `df` carries a live handle consistent with its current contents.
.ldsr_has_valid_handle <- function(df) {
  ptr <- attr(df, ".ldsr_sumstats_ptr", exact = TRUE)
  !is.null(ptr) &&
    .Call(c_ldsr_ptr_valid, ptr) &&
    identical(attr(df, ".ldsr_sumstats_check", exact = TRUE), .ldsr_check(df))
}

# Resolve any supported sumstats input to an external pointer.
#   character(1)          path (.sspack / .parquet / tidyGWAS dir / .tsv) -> loaded once, no munge
#   data.frame / tibble   cached handle when unmutated, else marshaled from the R columns
#   externalptr           passed through
.ldsr_handle <- function(x, name = "trait", n_col = "N") {
  if (inherits(x, "externalptr")) {
    return(x)
  }
  if (is.character(x) && length(x) == 1L) {
    check_is_path(x)
    return(.Call(c_ldsr_ss_load, normalizePath(x), n_col, FALSE, NULL))
  }
  if (!inherits(x, "data.frame")) {
    cli::cli_abort("`sumstat` must be a data.frame/tibble (with `RSID`/`SNP`, `Z`, `N`), a file path, or a handle.")
  }
  if (.ldsr_has_valid_handle(x)) {
    return(attr(x, ".ldsr_sumstats_ptr", exact = TRUE))
  }
  if (!any(c("RSID", "SNP") %in% colnames(x))) {
    cli::cli_abort("Required columns were missing from {.arg sumstat}: {.val RSID} (or {.val SNP})")
  }
  check_columns(c("Z", "N"), x, "sumstat")
  .Call(c_ldsr_ss_from_df, x, name)
}

#' Does a sumstats tibble still carry a valid cached Rust handle?
#'
#' Mostly useful for diagnostics / benchmarking: `TRUE` means R -> Rust marshaling is free.
#'
#' @param x a tibble returned by [from_tidyGWAS()] or [munge()]
#' @return a logical
#' @export
has_cached_handle <- function(x) {
  inherits(x, "data.frame") && .ldsr_has_valid_handle(x)
}
