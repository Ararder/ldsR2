#' Convert observed-scale heritability to liability scale
#'
#' @param obs_h2 observed-scale heritability
#' @param pop_prev prevalence of the disorder in the general population
#' @param sample_prev prevalence of the disorder in the sample. Default 0.5 (case-control GWAS
#'   using effective N as sample size)
#' @return a double
#' @export
#' @examples
#' liability_h2(0.25, 0.02)
liability_h2 <- function(obs_h2, pop_prev, sample_prev = 0.5) {
  K <- pop_prev
  P <- sample_prev
  zv <- stats::dnorm(stats::qnorm(K))
  obs_h2 * K^2 * (1 - K)^2 / P / (1 - P) / zv^2
}

#' Effective sample size of a case-control GWAS
#'
#' @param N_case number of cases
#' @param N_control number of controls
#' @return a double
#' @export
#' @examples
#' calc_effective_n(500, 1000)
calc_effective_n <- function(N_case, N_control) {
  4 / (((1 / N_case) + (1 / N_control)))
}

#' Names of the annotations in an LD-score directory
#'
#' Works for `ldsR` v1 / v2 directories (reads `annot.parquet`; needs the `arrow` package).
#'
#' @param ldscore_dir path to an LD-score directory
#' @return a character vector
#' @export
get_annot_names <- function(ldscore_dir) {
  p <- file.path(ldscore_dir, "annot.parquet")
  if (!file.exists(p)) cli::cli_abort("{.path {p}} does not exist")
  if (!requireNamespace("arrow", quietly = TRUE)) {
    cli::cli_abort("Package {.pkg arrow} is required for {.fn get_annot_names}.")
  }
  arrow::read_parquet(p, col_select = "annot") |>
    dplyr::pull("annot")
}

check_columns <- function(columns, df, arg = deparse(substitute(df))) {
  missing <- columns[!columns %in% colnames(df)]
  if (length(missing) > 0L) {
    cli::cli_abort("Required columns were missing from {.arg {arg}}: {.val {missing}}")
  }
  invisible(TRUE)
}

check_is_path <- function(path) {
  if (!rlang::is_scalar_character(path)) cli::cli_abort("The provided argument is not a string")
  if (!file.exists(path)) cli::cli_abort("The path {.path {path}} does not exist")
  invisible(TRUE)
}

#' RSIDs of the bundled reference panels
#'
#' Handy for building synthetic summary statistics or checking overlap with a GWAS.
#'
#' @param panel `"eur"` (`eur_w_ld`, ~1.29M HapMap3 SNPs) or `"hm3"` (`1000G_Phase3_weights_hm3_no_MHC`).
#' @return a character vector of rsIDs
#' @export
#' @examples \dontrun{
#' head(reference_snps())
#' }
reference_snps <- function(panel = c("eur", "hm3")) {
  panel <- rlang::arg_match(panel)
  path <- if (panel == "eur") .eur_weights() else .hm3_weights()
  .Call(c_ldsr_weights_snps, path)
}
