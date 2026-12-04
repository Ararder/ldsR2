#' Convert an `ldsR` v1 directory into the scalable v2 layout
#'
#' Writes sharded `Float32` Parquet LD scores (`ld/shard_NNN.parquet`), `annot.parquet` (with a
#' `shard` column) and a compact bit-packed `annot_ref_bits.parquet` for fast overlap matrices.
#'
#' @param src_dir an existing `ldsR` v1 directory (`ld.parquet`, `annot.parquet`, `annot_ref.parquet`).
#' @param out_dir output directory.
#' @param shard_size maximum number of annotations per LD shard.
#' @param common_snps optional path to `common_snps.parquet` (default: bundled).
#' @return `out_dir`, invisibly.
#' @export
convert_to_ldsr_v2 <- function(src_dir, out_dir, shard_size = 200L, common_snps = NULL) {
  check_is_path(src_dir)
  cm <- common_snps %||% .common_snps_or_null()
  .Call(c_ldsr_convert_v2, normalizePath(src_dir), path.expand(out_dir), cm, as.integer(shard_size))
  invisible(out_dir)
}

#' Pack an LD-score directory into a zero-copy `.ldsrpack`
#'
#' @param ld_dir an `ldsR` v1 or v2 directory.
#' @param out_path output `.ldsrpack` path.
#' @param weights weights used for the canonical row order (default: bundled hm3 weights).
#' @param common_snps optional `common_snps` path (default: bundled).
#' @return `out_path`, invisibly.
#' @export
pack_ld_dir <- function(ld_dir, out_path, weights = NULL, common_snps = NULL) {
  check_is_path(ld_dir)
  w <- .resolve_weights(weights, .hm3_weights)
  cm <- common_snps %||% .common_snps_or_null()
  .Call(c_ldsr_pack_ld, normalizePath(ld_dir), w$path, cm, path.expand(out_path))
  invisible(out_path)
}

#' Pack summary statistics into a canonical-indexed `.sspack`
#'
#' @param sumstat tibble (see [munge()]) or a path to a `.parquet` / `.tsv` file.
#' @param out_path output `.sspack` path.
#' @param eur_weights,hm3_weights optional weight files (default: bundled).
#' @return `out_path`, invisibly.
#' @export
pack_sumstats <- function(sumstat, out_path, eur_weights = NULL, hm3_weights = NULL) {
  eur <- .resolve_weights(eur_weights, .eur_weights)$path
  hm3 <- .resolve_weights(hm3_weights, .hm3_weights)$path
  .Call(c_ldsr_pack_sumstats, .ldsr_handle(sumstat), eur, hm3, path.expand(out_path))
  invisible(out_path)
}

#' Pack a weights Parquet file into a zero-copy `.wpack`
#'
#' @param in_path weights file with columns `SNP`, `L2`.
#' @param out_path output `.wpack` path.
#' @return `out_path`, invisibly.
#' @export
pack_weights <- function(in_path, out_path) {
  check_is_path(in_path)
  .Call(c_ldsr_pack_weights, normalizePath(in_path), path.expand(out_path))
  invisible(out_path)
}

#' Drop all process-lifetime Rust caches
#'
#' Clears cached weights panels, common-SNP masks and LD-score directories (the next call
#' re-reads them from disk). Sumstats handles held by tibbles are unaffected.
#'
#' @export
clear_ldsr_cache <- function() {
  .Call(c_ldsr_clear_cache)
  invisible(NULL)
}

#' Number of entries currently held by the Rust caches
#' @return a named integer vector (`weights`, `common_snps`, `ld_dirs`)
#' @export
ldsr_cache_info <- function() {
  .Call(c_ldsr_cache_stats)
}

#' Set the number of Rust worker threads used by regression functions
#'
#' @param n number of threads; `0` restores the default (all cores or `RAYON_NUM_THREADS`).
#'   [bed_to_ldscores()] takes its own `threads` argument.
#' @return `NULL`, invisibly.
#' @export
ldsr_threads <- function(n = 0L) {
  .Call(c_ldsr_set_threads, as.integer(n))
  invisible(NULL)
}
