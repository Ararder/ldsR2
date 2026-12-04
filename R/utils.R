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

#' Paths to the bundled runnable example dataset
#'
#' Returns a named list of file and directory paths to a tiny (~480 KB) synthetic dataset
#' shipped inside `ldsR2` so every workflow (`from_tidyGWAS()`, `ldsc_h2()`, `ldsc_rg()`,
#' `partition_h2()`, `celltype_analysis()`, and `bed_to_ldscores()`) can be tested
#' immediately after installation without downloading external files.
#'
#' @return A named list with elements:
#'   - `scz_tidygwas`: multi-chromosome `tidyGWAS_hivestyle` directory (2,400 HapMap3 SNPs)
#'   - `bip_tidygwas`: correlated second trait `tidyGWAS_hivestyle` directory
#'   - `baseline_v2`: `ldsR` v2 sharded Parquet directory (3 overlapping annotations)
#'   - `celltypes_v2`: `ldsR` v2 sharded Parquet directory (2 cell-type annotations)
#'   - `mini_bfile`: PLINK prefix (`mini_ref.{bed,bim,fam}`, 48 SNPs x 32 individuals, chr22)
#'   - `mini_bed`: BED file (`mini_peaks.bed`, 3 intervals on chr22)
#' @export
#' @examples
#' ex <- ldsr_example_data()
#' scz <- from_tidyGWAS(ex$scz_tidygwas)
#' ldsc_h2(scz, pop_prev = 0.01)
ldsr_example_data <- function() {
  root <- system.file("extdata", "example", package = "ldsR2")
  if (!nzchar(root) || !dir.exists(root)) {
    cli::cli_abort("Bundled example dataset was not found in {.pkg ldsR2}.")
  }
  list(
    scz_tidygwas = file.path(root, "scz_mini"),
    bip_tidygwas = file.path(root, "bip_mini"),
    baseline_v2 = file.path(root, "baseline_v2"),
    celltypes_v2 = file.path(root, "celltypes_v2"),
    mini_bfile = file.path(root, "mini_ref"),
    mini_bed = file.path(root, "mini_peaks.bed")
  )
}
