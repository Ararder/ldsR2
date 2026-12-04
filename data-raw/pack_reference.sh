#!/usr/bin/env sh
# Regenerate the packed reference files shipped in inst/extdata/ from the Parquet originals in data-raw/.
# usage: data-raw/pack_reference.sh [path/to/ldsr-rs]
set -eu
BIN="${1:-target/release/ldsr-rs}"
cd "$(dirname "$0")/.."
"$BIN" pack-weights --in data-raw/eur_w_ld.parquet --out inst/extdata/eur_w_ld.wpack
"$BIN" pack-weights --in data-raw/1000G_Phase3_weights_hm3_no_MHC.parquet --out inst/extdata/1000G_Phase3_weights_hm3_no_MHC.wpack
"$BIN" pack-common --in data-raw/common_snps.parquet --out inst/extdata/common_snps.bitmask
