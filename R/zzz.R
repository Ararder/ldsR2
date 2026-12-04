#' @keywords internal
#' @useDynLib ldsRrs, .registration = TRUE
#' @importFrom rlang %||%
"_PACKAGE"

utils::globalVariables(c("B", "SE", "Z", "N", "RSID", "SNP", "EffectAllele", "OtherAllele"))

.onUnload <- function(libpath) {
  library.dynam.unload("ldsRrs", libpath)
}

# Locate a bundled reference file. Search order: $LDSR_EXTDATA, then inst/extdata of the package.
# Packed formats (.wpack / .bitmask) win over Parquet when present.
.ref_file <- function(stem, exts = c("wpack", "parquet")) {
  dirs <- c(Sys.getenv("LDSR_EXTDATA", ""), system.file("extdata", package = "ldsRrs"))
  dirs <- dirs[nzchar(dirs)]
  for (d in dirs) {
    for (ext in exts) {
      p <- file.path(d, paste0(stem, ".", ext))
      if (file.exists(p)) return(p)
    }
  }
  cli::cli_abort(c(
    "Could not find the bundled reference file {.val {stem}}.",
    "i" = "Set {.envvar LDSR_EXTDATA} to a directory containing it, or pass the path explicitly."
  ))
}

.eur_weights <- function() .ref_file("eur_w_ld")
.hm3_weights <- function() .ref_file("1000G_Phase3_weights_hm3_no_MHC")
.common_snps <- function() .ref_file("common_snps", c("bitmask", "parquet"))

# Resolve a user-supplied `weights` argument (NULL = bundled, path = file).
.resolve_weights <- function(weights, bundled, need_M = FALSE, M = NULL) {
  if (is.null(weights)) {
    return(list(path = bundled(), M = M))
  }
  if (is.character(weights) && length(weights) == 1L) {
    if (!file.exists(weights)) cli::cli_abort("weights file {.path {weights}} does not exist")
    if (need_M && is.null(M)) cli::cli_abort("To use custom weights, you must also pass `M`")
    return(list(path = normalizePath(weights), M = M))
  }
  cli::cli_abort(c(
    "`weights` must be {.code NULL} or a path to a weights file (.parquet / .wpack).",
    "i" = "In-memory weights data.frames are not supported by ldsRrs; write them to Parquet first."
  ))
}
