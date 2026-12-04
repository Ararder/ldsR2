#!/usr/bin/env Rscript
# Generates the tiny (~130 KB) self-contained runnable example dataset in
# inst/extdata/example/ for vignettes, @examples, and MacBook/CI smoke tests.

library(arrow)

set.seed(42)

repo_root <- normalizePath(getwd())
out_root <- file.path(repo_root, "inst", "extdata", "example")
unlink(out_root, recursive = TRUE)
dir.create(out_root, recursive = TRUE, showWarnings = FALSE)

# 1. Sample 2,400 real HapMap3 SNPs present in both eur_w_ld and hm3_no_MHC
eur <- read_parquet(file.path(repo_root, "data-raw", "eur_w_ld.parquet"))
hm3 <- read_parquet(file.path(repo_root, "data-raw", "1000G_Phase3_weights_hm3_no_MHC.parquet"))

shared <- dplyr::inner_join(
  eur |> dplyr::select(SNP, L2_eur = L2),
  hm3 |> dplyr::select(SNP, L2_hm3 = L2),
  by = "SNP"
) |>
  dplyr::filter(is.finite(L2_eur), is.finite(L2_hm3), L2_eur > 0.5, L2_hm3 > 0.5)

n_ex <- 2400L
idx <- round(seq(1, nrow(shared), length.out = n_ex))
snps <- shared[idx, ] |>
  dplyr::mutate(
    chr = dplyr::if_else(dplyr::row_number() <= n_ex / 2L, 1L, 2L),
    pos37 = as.integer(100000L + dplyr::row_number() * 10000L),
    pos38 = pos37 + 50000L
  )

# 2. Construct overlapping binary annotations & realistic LD scores
# Scale per-SNP tau so LDSC h2 ~ 0.35, Coding & Enhancer enriched, Neuron_Excitatory enriched
in_base <- rep(1L, n_ex)
in_coding <- as.integer(runif(n_ex) < 0.15)
in_enhancer <- as.integer(runif(n_ex) < 0.25)
in_neuron <- as.integer(runif(n_ex) < 0.20)
in_astro <- as.integer(runif(n_ex) < 0.20)

# LD scores: fraction of total LD attributable to each annotation (correlated with L2_eur)
ld_base <- snps$L2_eur
ld_coding <- pmax(0, in_coding * (0.6 + 0.35 * snps$L2_eur) + runif(n_ex, 0, 0.25) * snps$L2_eur * 0.12)
ld_enhancer <- pmax(0, in_enhancer * (0.7 + 0.40 * snps$L2_eur) + runif(n_ex, 0, 0.25) * snps$L2_eur * 0.18)
ld_neuron <- pmax(0, in_neuron * (0.8 + 0.45 * snps$L2_eur) + runif(n_ex, 0, 0.25) * snps$L2_eur * 0.15)
ld_astro <- pmax(0, in_astro * (0.8 + 0.45 * snps$L2_eur) + runif(n_ex, 0, 0.25) * snps$L2_eur * 0.15)

# Helper: pack binary 0/1 integer vector into little-endian bitset raw bytes
pack_bits <- \(vec) {
  n <- length(vec)
  n_bytes <- (n + 7L) %/% 8L
  out <- raw(n_bytes)
  ones <- which(vec != 0L) - 1L
  if (length(ones) > 0L) {
    byte_idx <- (ones %/% 8L) + 1L
    bit_pos <- ones %% 8L
    for (k in seq_along(ones)) {
      b <- byte_idx[k]
      out[b] <- as.raw(bitwOr(as.integer(out[b]), bitwShiftL(1L, bit_pos[k])))
    }
  }
  out
}

write_v2_dir <- \(dir_path, snp_vec, ld_named_list, bin_named_list) {
  dir.create(file.path(dir_path, "ld"), recursive = TRUE, showWarnings = FALSE)
  annot_names <- names(ld_named_list)
  n_common <- length(snp_vec)

  # 1. annot.parquet (m, m50 match n_common = 2,400 so prop_snps and enrichment are on exact [0, 1] scale)
  annot_tbl <- tibble::tibble(
    annot = annot_names,
    m = as.integer(purrr::map_dbl(bin_named_list, sum)),
    m50 = as.integer(purrr::map_dbl(bin_named_list, sum)),
    shard = rep(0L, length(annot_names)),
    is_binary = rep(TRUE, length(annot_names))
  )
  write_parquet(annot_tbl, file.path(dir_path, "annot.parquet"), compression = "zstd")

  # 2. ld/shard_000.parquet (SNP: utf8 + Float32 columns)
  cols <- c(
    list(SNP = Array$create(snp_vec, type = utf8())),
    purrr::map(ld_named_list, \(v) Array$create(as.numeric(v), type = float32()))
  )
  ld_tab <- do.call(arrow_table, cols)
  write_parquet(ld_tab, file.path(dir_path, "ld", "shard_000.parquet"), compression = "zstd")

  # 3. annot_ref_bits.parquet (annot: utf8, n_common: int32, bits: binary)
  bits_list <- purrr::map(bin_named_list, pack_bits)
  bits_tab <- arrow_table(
    annot = Array$create(annot_names, type = utf8()),
    n_common = Array$create(rep(as.integer(n_common), length(annot_names)), type = int32()),
    bits = Array$create(bits_list, type = binary())
  )
  write_parquet(bits_tab, file.path(dir_path, "annot_ref_bits.parquet"), compression = "zstd")
}

write_v2_dir(
  file.path(out_root, "baseline_v2"),
  snps$SNP,
  list(baseL2 = ld_base, CodingL2 = ld_coding, EnhancerL2 = ld_enhancer),
  list(baseL2 = in_base, CodingL2 = in_coding, EnhancerL2 = in_enhancer)
)

write_v2_dir(
  file.path(out_root, "celltypes_v2"),
  snps$SNP,
  list(Neuron_ExcitatoryL2 = ld_neuron, AstrocyteL2 = ld_astro),
  list(Neuron_ExcitatoryL2 = in_neuron, AstrocyteL2 = in_astro)
)

# 3. Simulate two genetically correlated GWAS traits (scz_mini & bip_mini)
# E[Z_1^2] = 1 + N * (tau_base * ld_base + tau_coding * ld_coding + tau_enh * ld_enhancer + tau_neuron * ld_neuron)
n_scz <- 80000
n_bip <- 65000
var_scz <- 1.0 + 0.015 * ld_base + 0.08 * ld_coding + 0.05 * ld_enhancer + 0.10 * ld_neuron
var_bip <- 1.0 + 0.012 * ld_base + 0.06 * ld_coding + 0.04 * ld_enhancer + 0.07 * ld_neuron
rho <- 0.68

u1 <- rnorm(n_ex)
u2 <- rho * u1 + sqrt(1 - rho^2) * rnorm(n_ex)
z_scz <- u1 * sqrt(var_scz)
z_bip <- u2 * sqrt(var_bip)

alleles_pool <- tibble::tibble(
  a1 = c("A", "C", "G", "T", "A", "C", "G", "T"),
  a2 = c("G", "T", "A", "C", "C", "A", "T", "G")
)
ap_idx <- ((seq_len(n_ex) - 1L) %% nrow(alleles_pool)) + 1L
a1_vec <- alleles_pool$a1[ap_idx]
a2_vec <- alleles_pool$a2[ap_idx]

write_tidygwas_hive <- \(trait_dir, z_vec, n_val, eff_n_val) {
  hive_dir <- file.path(trait_dir, "tidyGWAS_hivestyle")
  eaf_vec <- round(runif(n_ex, 0.05, 0.50), 4)
  se_vec <- round(1 / sqrt(2 * n_val * eaf_vec * (1 - eaf_vec)), 6)
  b_vec <- z_vec * se_vec
  p_vec <- 2 * pnorm(-abs(z_vec))

  df <- tibble::tibble(
    POS_38 = snps$pos38,
    POS_37 = snps$pos37,
    RSID = snps$SNP,
    EffectAllele = a1_vec,
    OtherAllele = a2_vec,
    B = b_vec,
    SE = se_vec,
    P = p_vec,
    EAF = eaf_vec,
    N = rep(as.integer(n_val), n_ex),
    CaseN = rep(as.integer(round(n_val * 0.35)), n_ex),
    ControlN = rep(as.integer(round(n_val * 0.65)), n_ex),
    EffectiveN = rep(as.integer(eff_n_val), n_ex),
    Z = z_vec,
    INFO = round(runif(n_ex, 0.92, 1.00), 4),
    indel = rep(FALSE, n_ex),
    multi_allelic = rep(FALSE, n_ex),
    REF_37 = a2_vec,
    REF_38 = a2_vec
  )

  for (chr_val in c(1L, 2L)) {
    sub_dir <- file.path(hive_dir, paste0("CHR=", chr_val))
    dir.create(sub_dir, recursive = TRUE, showWarnings = FALSE)
    write_parquet(df[snps$chr == chr_val, ], file.path(sub_dir, "part-0.parquet"), compression = "zstd")
  }
}

write_tidygwas_hive(file.path(out_root, "scz_mini"), z_scz, n_scz, 72000)
write_tidygwas_hive(file.path(out_root, "bip_mini"), z_bip, n_bip, 58000)

# 4. Tiny synthetic PLINK reference (48 SNPs x 32 indivs, chr22, spanning 2.4 cM > 1 cM window) + BED file
n_m <- 48L
n_ind <- 32L
bps <- seq(16050000L, by = 50000L, length.out = n_m)
cms <- seq(0.05, by = 0.05, length.out = n_m)
bim_lines <- purrr::map_chr(seq_len(n_m), \(j) {
  sprintf("22\trs9000%04d\t%.4f\t%d\tA\tG", j, cms[j], bps[j])
})
writeLines(bim_lines, file.path(out_root, "mini_ref.bim"))

fam_lines <- purrr::map_chr(seq_len(n_ind), \(i) {
  sprintf("IND%02d\tIND%02d\t0\t0\t1\t-9", i, i)
})
writeLines(fam_lines, file.path(out_root, "mini_ref.fam"))

# PLINK SNP-major .bed: magic 0x6c, 0x1b, 0x01, then ceil(32/4)=8 bytes per SNP
# 2-bit codes: 00 = hom A1 (2), 10 = het (1), 11 = hom A2 (0)
bytes_per_snp <- (n_ind + 3L) %/% 4L
bed_raw <- raw(3L + n_m * bytes_per_snp)
bed_raw[1:3] <- as.raw(c(0x6c, 0x1b, 0x01))
codes <- c(0L, 2L, 3L) # hom1, het, hom2
for (j in seq_len(n_m)) {
  # Induce local LD correlation along adjacent SNPs
  p_maf <- 0.15 + 0.30 * ((j %% 7L) / 6)
  g <- sample(codes, n_ind, replace = TRUE, prob = c(p_maf^2, 2 * p_maf * (1 - p_maf), (1 - p_maf)^2))
  if (length(unique(g)) < 2L) g[1] <- if (g[1] == 0L) 3L else 0L
  off <- 3L + (j - 1L) * bytes_per_snp
  for (b in seq_len(bytes_per_snp)) {
    val <- 0L
    for (k in 0:3) {
      idx_i <- (b - 1L) * 4L + k + 1L
      if (idx_i <= n_ind) {
        val <- bitwOr(val, bitwShiftL(g[idx_i], 2L * k))
      }
    }
    bed_raw[off + b] <- as.raw(val)
  }
}
writeBin(bed_raw, file.path(out_root, "mini_ref.bed"))

bed_intervals <- c(
  "chr22\t16050000\t16400000\tpeak_1",
  "chr22\t16800000\t17200000\tpeak_2",
  "chr22\t17600000\t18100000\tpeak_3"
)
writeLines(bed_intervals, file.path(out_root, "mini_peaks.bed"))

cat("Generated example dataset in", out_root, "\n")
