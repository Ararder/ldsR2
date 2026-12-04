//! Modern genome-wide output writers (`ldsr`, `ldsr-v2`, `parquet`, `tsv`) and optional annotation export,
//! streaming one chromosome (Parquet row group / gzip member) at a time to keep peak RAM low.

use crate::l2::annot::AnnotData;
use crate::l2::fastgz::gzip_member;
use crate::l2::liftover::LiftStats;
use crate::l2::output::{compute_m_and_m5, write_m_file, write_outputs};
use crate::l2::plink::{BimData, GenotypeMatrix};
use anyhow::{bail, Context, Result};
use arrow_array::{
    ArrayRef, BinaryArray, BooleanArray, Float32Array, Float64Array, Int32Array, Int64Array,
    RecordBatch, StringArray,
};
use arrow_schema::{DataType, Field, Schema};
use parquet::arrow::ArrowWriter;
use parquet::basic::{Compression as ParquetCompression, Encoding, ZstdLevel};
use parquet::file::metadata::KeyValue;
use parquet::file::properties::WriterProperties;
use parquet::schema::types::ColumnPath;
use rayon::prelude::*;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Default number of annotations per LD shard in `--out-format ldsr-v2`.
pub const LDSR_V2_DEFAULT_SHARD_SIZE: usize = 200;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutFormat {
    /// Directory with `ld.parquet`, `annot.parquet`, and `annot_ref.parquet` (ready for `ldsR::partition_h2()`).
    Ldsr,
    /// Scalable `ldsR` v2 directory: sharded `Float32` Parquet (`ld/shard_NNN.parquet`),
    /// `annot.parquet` (`annot`, `m50`, `m`, `shard`, `is_binary`), `annot_ref_bits.parquet`
    /// for binary annotations, and `annot_ref.parquet` for non-binary annotations.
    LdsrV2,
    /// Single genome-wide `<out>.ldscore.parquet` (`CHR, SNP, BP, <annots...>`) + embedded metadata + `<out>.meta.json`.
    Parquet,
    /// Single genome-wide `<out>.ldscore.tsv.gz` + `<out>.M` + `<out>.M_5_50` + `<out>.meta.json`.
    Tsv,
    /// Backwards-compatible legacy Bulik-Sullivan per-chr `.l2.ldscore.gz`, `.l2.M`, `.l2.M_5_50`.
    Ldsc,
}

impl OutFormat {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "ldsr" => Ok(OutFormat::Ldsr),
            "ldsr-v2" | "ldsr2" | "v2" => Ok(OutFormat::LdsrV2),
            "parquet" | "pq" => Ok(OutFormat::Parquet),
            "tsv" | "tsv.gz" => Ok(OutFormat::Tsv),
            "ldsc" | "legacy" => Ok(OutFormat::Ldsc),
            other => bail!(
                "Invalid --out-format '{}': expected one of 'ldsr', 'ldsr-v2', 'parquet', 'tsv', 'ldsc'",
                other
            ),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            OutFormat::Ldsr => "ldsr",
            OutFormat::LdsrV2 => "ldsr-v2",
            OutFormat::Parquet => "parquet",
            OutFormat::Tsv => "tsv",
            OutFormat::Ldsc => "ldsc",
        }
    }
}

/// Provenance metadata recorded into Parquet metadata and `<out>.meta.json`.
#[derive(Debug, Clone)]
pub struct RunMetadata {
    pub genome_build: String,
    pub ld_window: String,
    pub n_chrs: usize,
    pub lift_stats: Option<LiftStats>,
    pub round_decimals: Option<u32>,
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn format_meta_json(
    colnames: &[String],
    m_tot: &[f64],
    m5_tot: &[f64],
    n_printed_snps: usize,
    n_ref_snps: usize,
    meta: &RunMetadata,
) -> String {
    let mut s = String::with_capacity(1024);
    s.push_str("{\n");
    s.push_str(&format!("  \"tool\": \"ldsc-rs\",\n"));
    s.push_str(&format!("  \"genome_build\": {},\n", json_escape(&meta.genome_build)));
    s.push_str(&format!("  \"ld_window\": {},\n", json_escape(&meta.ld_window)));
    s.push_str(&format!("  \"n_chromosomes\": {},\n", meta.n_chrs));
    s.push_str(&format!("  \"n_printed_snps\": {},\n", n_printed_snps));
    s.push_str(&format!("  \"n_ref_snps\": {},\n", n_ref_snps));
    match meta.round_decimals {
        Some(d) => s.push_str(&format!("  \"round_decimals\": {},\n", d)),
        None => s.push_str("  \"round_decimals\": null,\n"),
    }
    if let Some(ls) = meta.lift_stats {
        s.push_str(&format!(
            "  \"liftover\": {{\"input\": {}, \"lifted\": {}, \"unmapped_chr\": {}, \"unmapped_deleted\": {}, \"unmapped_partial\": {}, \"unmapped_split\": {}}},\n",
            ls.input, ls.lifted, ls.unmapped_chr, ls.unmapped_deleted, ls.unmapped_partial, ls.unmapped_split
        ));
    }
    s.push_str("  \"annotations\": [\n");
    for (i, name) in colnames.iter().enumerate() {
        let comma = if i + 1 < colnames.len() { "," } else { "" };
        s.push_str(&format!(
            "    {{\"annot\": {}, \"m\": {}, \"m50\": {}}}{}\n",
            json_escape(name),
            m_tot[i],
            m5_tot[i],
            comma
        ));
    }
    s.push_str("  ]\n}\n");
    s
}

#[inline]
fn maybe_round(v: f64, round_decimals: Option<u32>) -> f64 {
    match round_decimals {
        None => v,
        Some(d) => {
            let factor = 10f64.powi(d as i32);
            (v * factor).round_ties_even() / factor
        }
    }
}

fn parquet_writer_props() -> WriterProperties {
    WriterProperties::builder()
        .set_compression(ParquetCompression::SNAPPY)
        .set_max_row_group_size(1_000_000)
        // SNP IDs are unique per row: skip wasted dictionary hashing over 10M strings.
        .set_column_dictionary_enabled(ColumnPath::new(vec!["SNP".to_string()]), false)
        .build()
}

fn build_ld_col_arrays(
    ld_scores: &[f64],
    n_rows: usize,
    n_annot: usize,
    compact_scores: bool,
    print_indices: Option<&[usize]>,
    round_decimals: Option<u32>,
) -> Vec<ArrayRef> {
    (0..n_annot)
        .into_par_iter()
        .map(|c| {
            let mut col = Vec::with_capacity(n_rows);
            match print_indices {
                Some(pids) if !compact_scores => {
                    for &j in pids {
                        col.push(maybe_round(ld_scores[j * n_annot + c], round_decimals));
                    }
                }
                _ => {
                    for r in 0..n_rows {
                        col.push(maybe_round(ld_scores[r * n_annot + c], round_decimals));
                    }
                }
            }
            Arc::new(Float64Array::from(col)) as ArrayRef
        })
        .collect()
}

fn build_ld_col_arrays_f32(
    ld_scores: &[f64],
    n_rows: usize,
    n_annot: usize,
    compact_scores: bool,
    print_indices: Option<&[usize]>,
    round_decimals: Option<u32>,
) -> Vec<ArrayRef> {
    (0..n_annot)
        .into_par_iter()
        .map(|c| {
            let mut col = Vec::with_capacity(n_rows);
            match print_indices {
                Some(pids) if !compact_scores => {
                    for &j in pids {
                        col.push(maybe_round(ld_scores[j * n_annot + c], round_decimals) as f32);
                    }
                }
                _ => {
                    for r in 0..n_rows {
                        col.push(maybe_round(ld_scores[r * n_annot + c], round_decimals) as f32);
                    }
                }
            }
            Arc::new(Float32Array::from(col)) as ArrayRef
        })
        .collect()
}

/// Streaming per-annotation accumulator over common SNPs (`MAF > 0.05`) for `ldsR` v2.
/// Starts as a compact 1-bit-per-SNP bitset and promotes to dense `f64` automatically
/// if any non-binary value (`!= 0.0 && != 1.0`, e.g. `--nomerge` counts) is encountered.
enum StreamCommonCol {
    Bitset {
        words: Vec<u64>,
        n_bits: usize,
    },
    Dense {
        vals: Vec<f64>,
        is_all_int: bool,
        fits_i32: bool,
    },
}

impl StreamCommonCol {
    fn new_bitset() -> Self {
        Self::Bitset {
            words: Vec::new(),
            n_bits: 0,
        }
    }

    #[inline]
    fn push_bit(&mut self, val: bool) {
        match self {
            StreamCommonCol::Bitset { words, n_bits } => {
                let w = *n_bits >> 6;
                let b = *n_bits & 63;
                if w >= words.len() {
                    words.push(0);
                }
                if val {
                    words[w] |= 1u64 << b;
                }
                *n_bits += 1;
            }
            StreamCommonCol::Dense { vals, .. } => {
                vals.push(if val { 1.0 } else { 0.0 });
            }
        }
    }

    fn promote_to_dense(&mut self) {
        if let StreamCommonCol::Bitset { words, n_bits } = self {
            let nb = *n_bits;
            let mut vals = Vec::with_capacity(nb);
            for k in 0..nb {
                let bit = ((words[k >> 6] >> (k & 63)) & 1) != 0;
                vals.push(if bit { 1.0 } else { 0.0 });
            }
            *self = StreamCommonCol::Dense {
                vals,
                is_all_int: true,
                fits_i32: true,
            };
        }
    }

    #[inline]
    fn push_f64(&mut self, v: f64) {
        if v == 0.0 {
            self.push_bit(false);
            return;
        }
        if v == 1.0 {
            self.push_bit(true);
            return;
        }
        self.promote_to_dense();
        if let StreamCommonCol::Dense {
            vals,
            is_all_int,
            fits_i32,
        } = self
        {
            vals.push(v);
            if *is_all_int {
                if !v.is_finite() || v.fract() != 0.0 {
                    *is_all_int = false;
                    *fits_i32 = false;
                } else if *fits_i32 && (v < (i32::MIN as f64) || v > (i32::MAX as f64)) {
                    *fits_i32 = false;
                }
            }
        }
    }

    #[inline]
    fn is_binary(&self) -> bool {
        matches!(self, StreamCommonCol::Bitset { .. })
    }
}

fn build_annot_ref_col_arrays(
    annot: Option<&AnnotData>,
    m: usize,
    n_annot: usize,
    is_int_schema: bool,
) -> Vec<ArrayRef> {
    match annot {
        Some(a) => {
            if let Some(ref bin) = a.binary {
                (0..n_annot)
                    .into_par_iter()
                    .map(|c| {
                        let w = c / 64;
                        let bit = 1u64 << (c % 64);
                        let slice = &bin.raw_masks[w * m..(w + 1) * m];
                        if is_int_schema {
                            let mut col = Vec::with_capacity(m);
                            for &word in slice {
                                col.push(if (word & bit) != 0 { 1i32 } else { 0i32 });
                            }
                            Arc::new(Int32Array::from(col)) as ArrayRef
                        } else {
                            let mut col = Vec::with_capacity(m);
                            for &word in slice {
                                col.push(if (word & bit) != 0 { 1.0f64 } else { 0.0f64 });
                            }
                            Arc::new(Float64Array::from(col)) as ArrayRef
                        }
                    })
                    .collect()
            } else {
                (0..n_annot)
                    .into_par_iter()
                    .map(|c| {
                        if is_int_schema {
                            let mut col = Vec::with_capacity(m);
                            for j in 0..m {
                                col.push(a.data[j * n_annot + c].round() as i32);
                            }
                            Arc::new(Int32Array::from(col)) as ArrayRef
                        } else {
                            let mut col = Vec::with_capacity(m);
                            for j in 0..m {
                                col.push(a.data[j * n_annot + c]);
                            }
                            Arc::new(Float64Array::from(col)) as ArrayRef
                        }
                    })
                    .collect()
            }
        }
        None => {
            if is_int_schema {
                vec![Arc::new(Int32Array::from(vec![1i32; m])) as ArrayRef]
            } else {
                vec![Arc::new(Float64Array::from(vec![1.0f64; m])) as ArrayRef]
            }
        }
    }
}

struct LdsrV2Shard {
    rel_path: String,
    schema: Arc<Schema>,
    writer: ArrowWriter<File>,
    c0: usize,
    c1: usize,
}

enum WriterState {
    Ldsr {
        out_dir: PathBuf,
        ld_schema: Arc<Schema>,
        ld_writer: ArrowWriter<File>,
        annot_ref_schema: Option<Arc<Schema>>,
        annot_ref_writer: Option<ArrowWriter<File>>,
        annot_ref_is_int: bool,
    },
    LdsrV2 {
        out_dir: PathBuf,
        shard_size: usize,
        shards: Vec<LdsrV2Shard>,
        write_annot_ref: bool,
        common_cols: Vec<StreamCommonCol>,
        col_is_binary: Vec<bool>,
        common_snp_bytes: Vec<u8>,
        common_snp_offsets: Vec<usize>,
        n_common_snps: usize,
    },
    Parquet {
        meta_path: PathBuf,
        schema: Arc<Schema>,
        writer: ArrowWriter<File>,
    },
    Tsv {
        out_prefix: String,
        gz_file: BufWriter<File>,
    },
    Ldsc,
}

/// Streaming multi-chromosome output writer supporting `ldsr`, `ldsr-v2`, `parquet`, `tsv`, and `ldsc`.
pub struct GenomeWriter {
    pub colnames: Vec<String>,
    pub n_annot: usize,
    pub round_decimals: Option<u32>,
    pub scale_suffix: String,
    pub m_tot: Vec<f64>,
    pub m5_tot: Vec<f64>,
    pub all_int: bool,
    pub total_printed: usize,
    pub total_ref_snps: usize,
    state: WriterState,
}

impl GenomeWriter {
    pub fn new(
        format: OutFormat,
        out_target: &str,
        colnames: Vec<String>,
        annot_ref_is_int: bool,
        write_annot_ref: bool,
        round_decimals: Option<u32>,
        scale_suffix: &str,
    ) -> Result<Self> {
        let n_annot = colnames.len();
        let state = match format {
            OutFormat::Ldsr => {
                let out_dir = PathBuf::from(out_target);
                std::fs::create_dir_all(&out_dir).with_context(|| {
                    format!("Failed to create ldsR output directory {}", out_dir.display())
                })?;

                let mut ld_fields = Vec::with_capacity(n_annot + 1);
                ld_fields.push(Field::new("SNP", DataType::Utf8, false));
                for c in &colnames {
                    ld_fields.push(Field::new(c, DataType::Float64, false));
                }
                let ld_schema = Arc::new(Schema::new(ld_fields));
                let ld_path = out_dir.join("ld.parquet");
                let ld_file = File::create(&ld_path)
                    .with_context(|| format!("Failed to create {}", ld_path.display()))?;
                let ld_writer =
                    ArrowWriter::try_new(ld_file, ld_schema.clone(), Some(parquet_writer_props()))
                        .context("Failed to initialize ld.parquet writer")?;

                let (annot_ref_schema, annot_ref_writer) = if write_annot_ref {
                    let mut ar_fields = Vec::with_capacity(n_annot + 1);
                    ar_fields.push(Field::new("SNP", DataType::Utf8, false));
                    let dt = if annot_ref_is_int {
                        DataType::Int32
                    } else {
                        DataType::Float64
                    };
                    for c in &colnames {
                        ar_fields.push(Field::new(c, dt.clone(), false));
                    }
                    let ar_schema = Arc::new(Schema::new(ar_fields));
                    let ar_path = out_dir.join("annot_ref.parquet");
                    let ar_file = File::create(&ar_path)
                        .with_context(|| format!("Failed to create {}", ar_path.display()))?;
                    let ar_writer = ArrowWriter::try_new(
                        ar_file,
                        ar_schema.clone(),
                        Some(parquet_writer_props()),
                    )
                    .context("Failed to initialize annot_ref.parquet writer")?;
                    (Some(ar_schema), Some(ar_writer))
                } else {
                    (None, None)
                };

                WriterState::Ldsr {
                    out_dir,
                    ld_schema,
                    ld_writer,
                    annot_ref_schema,
                    annot_ref_writer,
                    annot_ref_is_int,
                }
            }
            OutFormat::LdsrV2 => {
                let out_dir = PathBuf::from(out_target);
                let ld_sub = out_dir.join("ld");
                std::fs::create_dir_all(&ld_sub).with_context(|| {
                    format!("Failed to create ldsR v2 output directory {}", ld_sub.display())
                })?;

                let shard_size = LDSR_V2_DEFAULT_SHARD_SIZE;
                let n_shards = if n_annot == 0 {
                    0
                } else {
                    (n_annot + shard_size - 1) / shard_size
                };
                let mut shards = Vec::with_capacity(n_shards);
                for s in 0..n_shards {
                    let c0 = s * shard_size;
                    let c1 = (c0 + shard_size).min(n_annot);
                    let rel_path = format!("ld/shard_{:03}.parquet", s);
                    let mut fields = Vec::with_capacity(1 + (c1 - c0));
                    fields.push(Field::new("SNP", DataType::Utf8, false));
                    let mut props_b = WriterProperties::builder()
                        .set_compression(ParquetCompression::ZSTD(ZstdLevel::try_new(3)?))
                        .set_max_row_group_size(1_000_000)
                        .set_column_dictionary_enabled(
                            ColumnPath::new(vec!["SNP".to_string()]),
                            false,
                        );
                    for nm in &colnames[c0..c1] {
                        fields.push(Field::new(nm, DataType::Float32, false));
                        let cp = ColumnPath::new(vec![nm.clone()]);
                        props_b = props_b
                            .set_column_dictionary_enabled(cp.clone(), false)
                            .set_column_encoding(cp, Encoding::BYTE_STREAM_SPLIT);
                    }
                    let schema = Arc::new(Schema::new(fields));
                    let spath = out_dir.join(&rel_path);
                    let sfile = File::create(&spath)
                        .with_context(|| format!("Failed to create {}", spath.display()))?;
                    let writer = ArrowWriter::try_new(sfile, schema.clone(), Some(props_b.build()))
                        .with_context(|| format!("Failed to initialize {}", rel_path))?;
                    shards.push(LdsrV2Shard {
                        rel_path,
                        schema,
                        writer,
                        c0,
                        c1,
                    });
                }

                let common_cols = if write_annot_ref {
                    (0..n_annot)
                        .map(|_| StreamCommonCol::new_bitset())
                        .collect()
                } else {
                    Vec::new()
                };
                WriterState::LdsrV2 {
                    out_dir,
                    shard_size,
                    shards,
                    write_annot_ref,
                    common_cols,
                    col_is_binary: vec![true; n_annot],
                    common_snp_bytes: Vec::new(),
                    common_snp_offsets: vec![0],
                    n_common_snps: 0,
                }
            }
            OutFormat::Parquet => {
                let out_parquet = if out_target.ends_with(".parquet") {
                    PathBuf::from(out_target)
                } else {
                    PathBuf::from(format!("{}.ldscore.parquet", out_target))
                };
                if let Some(parent) = out_parquet.parent() {
                    if !parent.as_os_str().is_empty() {
                        std::fs::create_dir_all(parent)?;
                    }
                }
                let meta_path = if let Some(stem) = out_target.strip_suffix(".parquet") {
                    PathBuf::from(format!("{}.meta.json", stem))
                } else {
                    PathBuf::from(format!("{}.meta.json", out_target))
                };

                let mut fields = Vec::with_capacity(n_annot + 3);
                fields.push(Field::new("CHR", DataType::Utf8, false));
                fields.push(Field::new("SNP", DataType::Utf8, false));
                fields.push(Field::new("BP", DataType::Int64, false));
                for c in &colnames {
                    fields.push(Field::new(c, DataType::Float64, false));
                }
                let schema = Arc::new(Schema::new(fields));
                let file = File::create(&out_parquet)
                    .with_context(|| format!("Failed to create {}", out_parquet.display()))?;
                let writer =
                    ArrowWriter::try_new(file, schema.clone(), Some(parquet_writer_props()))
                        .context("Failed to initialize Parquet writer")?;
                WriterState::Parquet {
                    meta_path,
                    schema,
                    writer,
                }
            }
            OutFormat::Tsv => {
                let tsv_path = PathBuf::from(format!("{}.ldscore.tsv.gz", out_target));
                if let Some(parent) = tsv_path.parent() {
                    if !parent.as_os_str().is_empty() {
                        std::fs::create_dir_all(parent)?;
                    }
                }
                let file = File::create(&tsv_path)
                    .with_context(|| format!("Failed to create {}", tsv_path.display()))?;
                let mut gz_file = BufWriter::with_capacity(1 << 20, file);
                let mut hdr = Vec::with_capacity(256);
                hdr.extend_from_slice(b"CHR\tSNP\tBP");
                for c in &colnames {
                    hdr.push(b'\t');
                    hdr.extend_from_slice(c.as_bytes());
                }
                hdr.push(b'\n');
                gz_file.write_all(&gzip_member(&hdr))?;
                WriterState::Tsv {
                    out_prefix: out_target.to_string(),
                    gz_file,
                }
            }
            OutFormat::Ldsc => WriterState::Ldsc,
        };

        Ok(GenomeWriter {
            colnames,
            n_annot,
            round_decimals,
            scale_suffix: scale_suffix.to_string(),
            m_tot: vec![0.0; n_annot],
            m5_tot: vec![0.0; n_annot],
            all_int: true,
            total_printed: 0,
            total_ref_snps: 0,
            state,
        })
    }

    /// Stream one chromosome's LD scores (and reference annotations if `ldsr`) to the active writer.
    pub fn write_chromosome(
        &mut self,
        chr_out_prefix: &str,
        bim: &BimData,
        geno: &GenotypeMatrix,
        annot: Option<&AnnotData>,
        ld_scores: &[f64],
        compact_scores: bool,
        print_indices: Option<&[usize]>,
    ) -> Result<usize> {
        let (m_vals, m5_vals, is_int) = compute_m_and_m5(geno, annot);
        for c in 0..self.n_annot {
            self.m_tot[c] += m_vals[c];
            self.m5_tot[c] += m5_vals[c];
        }
        if !is_int {
            self.all_int = false;
        }
        self.total_ref_snps += geno.m;

        let printed_count = match print_indices {
            Some(pids) => pids.len(),
            None => geno.m,
        };
        if print_indices.is_some() && printed_count == 0 {
            bail!("After merging with --print-snps, no SNPs remain.");
        }
        self.total_printed += printed_count;

        match &mut self.state {
            WriterState::Ldsc => {
                if let Some(parent) = Path::new(chr_out_prefix).parent() {
                    if !parent.as_os_str().is_empty() {
                        std::fs::create_dir_all(parent)?;
                    }
                }
                write_outputs(
                    chr_out_prefix,
                    bim,
                    geno,
                    annot,
                    ld_scores,
                    compact_scores,
                    &self.scale_suffix,
                    print_indices,
                )
            }
            WriterState::Ldsr {
                ld_schema,
                ld_writer,
                annot_ref_schema,
                annot_ref_writer,
                annot_ref_is_int,
                ..
            } => {
                // 1. Stream printed SNPs into ld.parquet
                let mut snps: Vec<&str> = Vec::with_capacity(printed_count);
                match print_indices {
                    Some(pids) => {
                        for &j in pids {
                            snps.push(
                                std::str::from_utf8(bim.snp_bytes_kept(geno, j))
                                    .context("Non-UTF8 SNP ID")?,
                            );
                        }
                    }
                    None => {
                        for j in 0..geno.m {
                            snps.push(
                                std::str::from_utf8(bim.snp_bytes_kept(geno, j))
                                    .context("Non-UTF8 SNP ID")?,
                            );
                        }
                    }
                }
                let snp_arr = Arc::new(StringArray::from(snps)) as ArrayRef;
                let ld_cols = build_ld_col_arrays(
                    ld_scores,
                    printed_count,
                    self.n_annot,
                    compact_scores,
                    print_indices,
                    self.round_decimals,
                );
                let mut cols = Vec::with_capacity(self.n_annot + 1);
                cols.push(snp_arr);
                cols.extend(ld_cols);
                let batch = RecordBatch::try_new(ld_schema.clone(), cols)?;
                ld_writer.write(&batch)?;

                // 2. Stream all kept 1000G SNPs into annot_ref.parquet
                if let (Some(ar_schema), Some(ar_writer)) =
                    (annot_ref_schema.as_ref(), annot_ref_writer.as_mut())
                {
                    let mut ref_snps: Vec<&str> = Vec::with_capacity(geno.m);
                    for j in 0..geno.m {
                        ref_snps.push(
                            std::str::from_utf8(bim.snp_bytes_kept(geno, j))
                                .context("Non-UTF8 SNP ID")?,
                        );
                    }
                    let ref_snp_arr = Arc::new(StringArray::from(ref_snps)) as ArrayRef;
                    let ar_cols =
                        build_annot_ref_col_arrays(annot, geno.m, self.n_annot, *annot_ref_is_int);
                    let mut all_cols = Vec::with_capacity(self.n_annot + 1);
                    all_cols.push(ref_snp_arr);
                    all_cols.extend(ar_cols);
                    let ar_batch = RecordBatch::try_new(ar_schema.clone(), all_cols)?;
                    ar_writer.write(&ar_batch)?;
                }

                Ok(printed_count)
            }
            WriterState::LdsrV2 {
                shards,
                write_annot_ref,
                common_cols,
                col_is_binary,
                common_snp_bytes,
                common_snp_offsets,
                n_common_snps,
                ..
            } => {
                // 1. Stream printed SNPs into sharded Float32 Parquet files (`ld/shard_NNN.parquet`)
                let mut snps: Vec<&str> = Vec::with_capacity(printed_count);
                match print_indices {
                    Some(pids) => {
                        for &j in pids {
                            snps.push(
                                std::str::from_utf8(bim.snp_bytes_kept(geno, j))
                                    .context("Non-UTF8 SNP ID")?,
                            );
                        }
                    }
                    None => {
                        for j in 0..geno.m {
                            snps.push(
                                std::str::from_utf8(bim.snp_bytes_kept(geno, j))
                                    .context("Non-UTF8 SNP ID")?,
                            );
                        }
                    }
                }
                let snp_arr = Arc::new(StringArray::from(snps)) as ArrayRef;
                let ld_cols = build_ld_col_arrays_f32(
                    ld_scores,
                    printed_count,
                    self.n_annot,
                    compact_scores,
                    print_indices,
                    self.round_decimals,
                );
                shards.par_iter_mut().try_for_each(|sh| -> Result<()> {
                    let mut cols = Vec::with_capacity(1 + (sh.c1 - sh.c0));
                    cols.push(snp_arr.clone());
                    for c in sh.c0..sh.c1 {
                        cols.push(ld_cols[c].clone());
                    }
                    let batch = RecordBatch::try_new(sh.schema.clone(), cols)?;
                    sh.writer.write(&batch)?;
                    Ok(())
                })?;

                // 2. Track common SNPs (MAF > 0.05) and accumulate bitsets / dense values
                let m = geno.m;
                let n_annot = self.n_annot;
                if *write_annot_ref {
                    let mut common_idx = Vec::with_capacity(m);
                    for j in 0..m {
                        if geno.maf[j] > 0.05 {
                            let s = bim.snp_bytes_kept(geno, j);
                            let _ = std::str::from_utf8(s).context("Non-UTF8 SNP ID")?;
                            common_snp_bytes.extend_from_slice(s);
                            common_snp_offsets.push(common_snp_bytes.len());
                            common_idx.push(j);
                        }
                    }
                    *n_common_snps += common_idx.len();

                    match annot {
                        Some(a) => {
                            if let Some(ref bin) = a.binary {
                                common_cols.par_iter_mut().enumerate().for_each(|(c, col)| {
                                    let w = c / 64;
                                    let bit = 1u64 << (c % 64);
                                    let slice = &bin.raw_masks[w * m..(w + 1) * m];
                                    for &j in &common_idx {
                                        col.push_bit((slice[j] & bit) != 0);
                                    }
                                });
                            } else {
                                let data = &a.data;
                                common_cols.par_iter_mut().enumerate().for_each(|(c, col)| {
                                    for &j in &common_idx {
                                        col.push_f64(data[j * n_annot + c]);
                                    }
                                });
                            }
                        }
                        None => {
                            for col in common_cols.iter_mut() {
                                for _ in &common_idx {
                                    col.push_bit(true);
                                }
                            }
                        }
                    }
                    for (c, col) in common_cols.iter().enumerate() {
                        col_is_binary[c] = col.is_binary();
                    }
                } else if let Some(a) = annot {
                    if a.binary.is_none() {
                        let data = &a.data;
                        col_is_binary.par_iter_mut().enumerate().for_each(|(c, is_bin)| {
                            if *is_bin {
                                for j in 0..m {
                                    let v = data[j * n_annot + c];
                                    if v != 0.0 && v != 1.0 {
                                        *is_bin = false;
                                        break;
                                    }
                                }
                            }
                        });
                    }
                }

                Ok(printed_count)
            }
            WriterState::Parquet { schema, writer, .. } => {
                let mut chrs: Vec<&str> = Vec::with_capacity(printed_count);
                let mut snps: Vec<&str> = Vec::with_capacity(printed_count);
                let mut bps: Vec<i64> = Vec::with_capacity(printed_count);
                match print_indices {
                    Some(pids) => {
                        for &j in pids {
                            let orig = geno.kept_snp(j);
                            chrs.push(
                                std::str::from_utf8(bim.chr_bytes_kept_or_orig(j, orig))
                                    .context("Non-UTF8 CHR")?,
                            );
                            snps.push(
                                std::str::from_utf8(bim.snp_bytes_kept(geno, j))
                                    .context("Non-UTF8 SNP")?,
                            );
                            bps.push(bim.bp_kept_or_orig(j, orig).round() as i64);
                        }
                    }
                    None => {
                        for j in 0..geno.m {
                            let orig = geno.kept_snp(j);
                            chrs.push(
                                std::str::from_utf8(bim.chr_bytes_kept_or_orig(j, orig))
                                    .context("Non-UTF8 CHR")?,
                            );
                            snps.push(
                                std::str::from_utf8(bim.snp_bytes_kept(geno, j))
                                    .context("Non-UTF8 SNP")?,
                            );
                            bps.push(bim.bp_kept_or_orig(j, orig).round() as i64);
                        }
                    }
                }
                let ld_cols = build_ld_col_arrays(
                    ld_scores,
                    printed_count,
                    self.n_annot,
                    compact_scores,
                    print_indices,
                    self.round_decimals,
                );
                let mut cols = Vec::with_capacity(self.n_annot + 3);
                cols.push(Arc::new(StringArray::from(chrs)) as ArrayRef);
                cols.push(Arc::new(StringArray::from(snps)) as ArrayRef);
                cols.push(Arc::new(Int64Array::from(bps)) as ArrayRef);
                cols.extend(ld_cols);
                let batch = RecordBatch::try_new(schema.clone(), cols)?;
                writer.write(&batch)?;
                Ok(printed_count)
            }
            WriterState::Tsv { gz_file, .. } => {
                let rows_to_print: Vec<(usize, usize, usize)> = match print_indices {
                    Some(pids) => pids
                        .iter()
                        .enumerate()
                        .map(|(p_idx, &j)| {
                            let s_row = if compact_scores { p_idx } else { j };
                            (s_row, j, geno.kept_snp(j))
                        })
                        .collect(),
                    None => (0..geno.m).map(|j| (j, j, geno.kept_snp(j))).collect(),
                };
                let n_annot = self.n_annot;
                let round_d = self.round_decimals;
                let num_threads = rayon::current_num_threads().max(1);
                let chunk_rows = (printed_count / (num_threads * 4)).clamp(256, 4096);
                let members: Vec<Vec<u8>> = rows_to_print
                    .par_chunks(chunk_rows)
                    .map_init(Vec::<u8>::new, |raw, chunk| {
                        raw.clear();
                        raw.reserve(chunk.len() * (24 + n_annot * 12));
                        for &(s_row, kept_idx, orig_idx) in chunk {
                            if let Some(prefix) = bim.row_prefix_bytes_kept(kept_idx) {
                                raw.extend_from_slice(prefix);
                            } else {
                                raw.extend_from_slice(bim.chr_bytes(orig_idx));
                                raw.push(b'\t');
                                raw.extend_from_slice(bim.snp_bytes(orig_idx));
                                raw.push(b'\t');
                                raw.extend_from_slice(bim.bp_raw_bytes(orig_idx));
                            }
                            let row = &ld_scores[s_row * n_annot..(s_row + 1) * n_annot];
                            for &v in row {
                                raw.push(b'\t');
                                match round_d {
                                    Some(d) => {
                                        let _ = write!(raw, "{:.*}", d as usize, v);
                                    }
                                    None => {
                                        let _ = write!(raw, "{:.6}", v);
                                    }
                                }
                            }
                            raw.push(b'\n');
                        }
                        gzip_member(raw)
                    })
                    .collect();
                for m in &members {
                    gz_file.write_all(m)?;
                }
                Ok(printed_count)
            }
        }
    }

    /// Finalize all files, writing `annot.parquet` / metadata / `.M` files as appropriate.
    pub fn finish(self, meta: &RunMetadata) -> Result<()> {
        let meta_json = format_meta_json(
            &self.colnames,
            &self.m_tot,
            &self.m5_tot,
            self.total_printed,
            self.total_ref_snps,
            meta,
        );

        match self.state {
            WriterState::Ldsr {
                out_dir,
                mut ld_writer,
                annot_ref_writer,
                ..
            } => {
                ld_writer.append_key_value_metadata(KeyValue::new(
                    "ldsc_rs_meta".to_string(),
                    meta_json.clone(),
                ));
                ld_writer.close().context("Failed to close ld.parquet")?;
                if let Some(mut arw) = annot_ref_writer {
                    arw.append_key_value_metadata(KeyValue::new(
                        "ldsc_rs_meta".to_string(),
                        meta_json.clone(),
                    ));
                    arw.close().context("Failed to close annot_ref.parquet")?;
                }

                // Write annot.parquet: columns annot (Utf8), m50 (Float64), m (Float64)
                let annot_schema = Arc::new(Schema::new(vec![
                    Field::new("annot", DataType::Utf8, false),
                    Field::new("m50", DataType::Float64, false),
                    Field::new("m", DataType::Float64, false),
                ]));
                let annot_path = out_dir.join("annot.parquet");
                let annot_file = File::create(&annot_path)
                    .with_context(|| format!("Failed to create {}", annot_path.display()))?;
                let mut annot_writer = ArrowWriter::try_new(
                    annot_file,
                    annot_schema.clone(),
                    Some(parquet_writer_props()),
                )?;
                let batch = RecordBatch::try_new(
                    annot_schema,
                    vec![
                        Arc::new(StringArray::from(self.colnames.clone())) as ArrayRef,
                        Arc::new(Float64Array::from(self.m5_tot.clone())) as ArrayRef,
                        Arc::new(Float64Array::from(self.m_tot.clone())) as ArrayRef,
                    ],
                )?;
                annot_writer.write(&batch)?;
                annot_writer.append_key_value_metadata(KeyValue::new(
                    "ldsc_rs_meta".to_string(),
                    meta_json.clone(),
                ));
                annot_writer.close().context("Failed to close annot.parquet")?;

                // Also write provenance sidecar meta.json inside the ldsR dir (ignored by ldsR)
                std::fs::write(out_dir.join("meta.json"), meta_json)?;
            }
            WriterState::LdsrV2 {
                out_dir,
                shard_size,
                shards,
                write_annot_ref,
                common_cols,
                col_is_binary,
                common_snp_bytes,
                common_snp_offsets,
                n_common_snps,
            } => {
                // 1. Close all LD shards in parallel
                let meta_ref = &meta_json;
                shards.into_par_iter().try_for_each(|mut sh| -> Result<()> {
                    sh.writer.append_key_value_metadata(KeyValue::new(
                        "ldsc_rs_meta".to_string(),
                        meta_ref.clone(),
                    ));
                    sh.writer
                        .close()
                        .with_context(|| format!("Failed to close {}", sh.rel_path))?;
                    Ok(())
                })?;

                // 2. Write annot.parquet: annot (Utf8), m50 (Float64), m (Float64), shard (Utf8), is_binary (Boolean)
                let annot_shards: Vec<String> = (0..self.n_annot)
                    .map(|c| format!("ld/shard_{:03}.parquet", c / shard_size))
                    .collect();
                let annot_schema = Arc::new(Schema::new(vec![
                    Field::new("annot", DataType::Utf8, false),
                    Field::new("m50", DataType::Float64, false),
                    Field::new("m", DataType::Float64, false),
                    Field::new("shard", DataType::Utf8, false),
                    Field::new("is_binary", DataType::Boolean, false),
                ]));
                let annot_path = out_dir.join("annot.parquet");
                let annot_file = File::create(&annot_path)
                    .with_context(|| format!("Failed to create {}", annot_path.display()))?;
                let mut annot_writer = ArrowWriter::try_new(
                    annot_file,
                    annot_schema.clone(),
                    Some(
                        WriterProperties::builder()
                            .set_compression(ParquetCompression::ZSTD(ZstdLevel::try_new(3)?))
                            .build(),
                    ),
                )?;
                let batch = RecordBatch::try_new(
                    annot_schema,
                    vec![
                        Arc::new(StringArray::from(self.colnames.clone())) as ArrayRef,
                        Arc::new(Float64Array::from(self.m5_tot.clone())) as ArrayRef,
                        Arc::new(Float64Array::from(self.m_tot.clone())) as ArrayRef,
                        Arc::new(StringArray::from(annot_shards)) as ArrayRef,
                        Arc::new(BooleanArray::from(col_is_binary.clone())) as ArrayRef,
                    ],
                )?;
                annot_writer.write(&batch)?;
                annot_writer.append_key_value_metadata(KeyValue::new(
                    "ldsc_rs_meta".to_string(),
                    meta_json.clone(),
                ));
                annot_writer.close().context("Failed to close annot.parquet")?;

                // 3. Write annot_ref_bits.parquet (for binary annotations) and annot_ref.parquet (for dense/count annotations)
                if write_annot_ref {
                    let n_words = (n_common_snps + 63) / 64;
                    let mut bit_names: Vec<String> = Vec::new();
                    let mut bit_bytes_bufs: Vec<Vec<u8>> = Vec::new();
                    let mut dense_cols: Vec<(usize, &Vec<f64>, bool, bool)> = Vec::new();

                    for (c, col) in common_cols.iter().enumerate() {
                        match col {
                            StreamCommonCol::Bitset { words, .. } => {
                                bit_names.push(self.colnames[c].clone());
                                let mut bytes = Vec::with_capacity(n_words * 8);
                                for wi in 0..n_words {
                                    let w = words.get(wi).copied().unwrap_or(0);
                                    bytes.extend_from_slice(&w.to_le_bytes());
                                }
                                bit_bytes_bufs.push(bytes);
                            }
                            StreamCommonCol::Dense {
                                vals,
                                is_all_int,
                                fits_i32,
                            } => {
                                dense_cols.push((c, vals, *is_all_int, *fits_i32));
                            }
                        }
                    }

                    if !bit_names.is_empty() {
                        let bits_schema = Arc::new(Schema::new(vec![
                            Field::new("annot", DataType::Utf8, false),
                            Field::new("n_common", DataType::Int32, false),
                            Field::new("bits", DataType::Binary, false),
                        ]));
                        let byte_slices: Vec<&[u8]> =
                            bit_bytes_bufs.iter().map(|v| v.as_slice()).collect();
                        let bits_batch = RecordBatch::try_new(
                            bits_schema.clone(),
                            vec![
                                Arc::new(StringArray::from(bit_names.clone())) as ArrayRef,
                                Arc::new(Int32Array::from(vec![
                                    n_common_snps as i32;
                                    bit_names.len()
                                ])) as ArrayRef,
                                Arc::new(BinaryArray::from(byte_slices)) as ArrayRef,
                            ],
                        )?;
                        let bf = File::create(out_dir.join("annot_ref_bits.parquet"))?;
                        let mut bw = ArrowWriter::try_new(
                            bf,
                            bits_schema,
                            Some(
                                WriterProperties::builder()
                                    .set_compression(ParquetCompression::ZSTD(ZstdLevel::try_new(
                                        3,
                                    )?))
                                    .set_max_row_group_size(64)
                                    .build(),
                            ),
                        )?;
                        bw.write(&bits_batch)?;
                        bw.append_key_value_metadata(KeyValue::new(
                            "ldsc_rs_meta".to_string(),
                            meta_json.clone(),
                        ));
                        bw.close().context("Failed to close annot_ref_bits.parquet")?;
                    }

                    if !dense_cols.is_empty() {
                        let mut snp_strs: Vec<&str> = Vec::with_capacity(n_common_snps);
                        for i in 0..n_common_snps {
                            let s = std::str::from_utf8(
                                &common_snp_bytes[common_snp_offsets[i]..common_snp_offsets[i + 1]],
                            )?;
                            snp_strs.push(s);
                        }
                        let mut ar_fields = Vec::with_capacity(1 + dense_cols.len());
                        ar_fields.push(Field::new("SNP", DataType::Utf8, false));
                        let mut ar_arrays: Vec<ArrayRef> =
                            Vec::with_capacity(1 + dense_cols.len());
                        ar_arrays.push(Arc::new(StringArray::from(snp_strs)) as ArrayRef);

                        for &(c, vals, is_all_int, fits_i32) in &dense_cols {
                            let nm = &self.colnames[c];
                            if is_all_int && fits_i32 {
                                ar_fields.push(Field::new(nm, DataType::Int32, false));
                                let iv: Vec<i32> = vals.iter().map(|&v| v.round() as i32).collect();
                                ar_arrays.push(Arc::new(Int32Array::from(iv)) as ArrayRef);
                            } else {
                                ar_fields.push(Field::new(nm, DataType::Float64, false));
                                ar_arrays
                                    .push(Arc::new(Float64Array::from(vals.clone())) as ArrayRef);
                            }
                        }

                        let ar_schema = Arc::new(Schema::new(ar_fields));
                        let ar_batch = RecordBatch::try_new(ar_schema.clone(), ar_arrays)?;
                        let ar_props = WriterProperties::builder()
                            .set_compression(ParquetCompression::ZSTD(ZstdLevel::try_new(3)?))
                            .set_max_row_group_size(250_000)
                            .set_column_dictionary_enabled(
                                ColumnPath::new(vec!["SNP".to_string()]),
                                false,
                            )
                            .build();
                        let ar_file = File::create(out_dir.join("annot_ref.parquet"))?;
                        let mut ar_writer =
                            ArrowWriter::try_new(ar_file, ar_schema, Some(ar_props))?;
                        ar_writer.write(&ar_batch)?;
                        ar_writer.append_key_value_metadata(KeyValue::new(
                            "ldsr_common_only".to_string(),
                            "true".to_string(),
                        ));
                        ar_writer.append_key_value_metadata(KeyValue::new(
                            "ldsc_rs_meta".to_string(),
                            meta_json.clone(),
                        ));
                        ar_writer.close().context("Failed to close annot_ref.parquet")?;
                    }
                }

                std::fs::write(out_dir.join("meta.json"), meta_json)?;
            }
            WriterState::Parquet {
                meta_path,
                mut writer,
                ..
            } => {
                writer.append_key_value_metadata(KeyValue::new(
                    "ldsc_rs_meta".to_string(),
                    meta_json.clone(),
                ));
                writer.close().context("Failed to close Parquet output")?;
                std::fs::write(&meta_path, meta_json)?;
            }
            WriterState::Tsv {
                out_prefix,
                mut gz_file,
            } => {
                gz_file.flush()?;
                write_m_file(&format!("{}.M", out_prefix), &self.m_tot, self.all_int)?;
                write_m_file(
                    &format!("{}.M_5_50", out_prefix),
                    &self.m5_tot,
                    self.all_int,
                )?;
                std::fs::write(format!("{}.meta.json", out_prefix), meta_json)?;
            }
            WriterState::Ldsc => {}
        }
        Ok(())
    }
}

/// Optional export of SNP-level `.annot.gz` (matching `make_annot.py` / `--thin-annot` or full LDSC format).
pub fn write_annot_gz(
    path: &Path,
    bim: &BimData,
    geno: &GenotypeMatrix,
    annot: &AnnotData,
    thin: bool,
) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let m = geno.m;
    let na = annot.n_annot;
    let mut header = Vec::with_capacity(256);
    if !thin {
        header.extend_from_slice(b"CHR\tBP\tSNP\tCM");
    }
    for (i, c) in annot.colnames.iter().enumerate() {
        if !thin || i > 0 {
            header.push(b'\t');
        }
        header.extend_from_slice(c.as_bytes());
    }
    header.push(b'\n');

    let num_threads = rayon::current_num_threads().max(1);
    let chunk_rows = (m / (num_threads * 4)).clamp(1024, 16384);
    let indices: Vec<usize> = (0..m).collect();
    let members: Vec<Vec<u8>> = indices
        .par_chunks(chunk_rows)
        .enumerate()
        .map_init(Vec::<u8>::new, |raw, (ci, chunk)| {
            raw.clear();
            raw.reserve(chunk.len() * (if thin { na * 2 + 2 } else { 28 + na * 2 }));
            if ci == 0 {
                raw.extend_from_slice(&header);
            }
            for &j in chunk {
                if !thin {
                    let orig = geno.kept_snp(j);
                    raw.extend_from_slice(bim.chr_bytes_kept_or_orig(j, orig));
                    raw.push(b'\t');
                    let _ = write!(raw, "{}", bim.bp_kept_or_orig(j, orig).round() as i64);
                    raw.push(b'\t');
                    raw.extend_from_slice(bim.snp_bytes_kept(geno, j));
                    raw.push(b'\t');
                    let _ = write!(raw, "{}", bim.cm_raw(orig));
                }
                if let Some(ref bin) = annot.binary {
                    for c in 0..na {
                        if !thin || c > 0 {
                            raw.push(b'\t');
                        }
                        let w = c / 64;
                        let bit = 1u64 << (c % 64);
                        raw.push(if (bin.raw_masks[w * m + j] & bit) != 0 {
                            b'1'
                        } else {
                            b'0'
                        });
                    }
                } else {
                    let row = &annot.data[j * na..(j + 1) * na];
                    for (c, &v) in row.iter().enumerate() {
                        if !thin || c > 0 {
                            raw.push(b'\t');
                        }
                        if annot.is_all_int {
                            let _ = write!(raw, "{}", v.round() as i64);
                        } else {
                            let _ = write!(raw, "{}", v);
                        }
                    }
                }
                raw.push(b'\n');
            }
            gzip_member(raw)
        })
        .collect();

    let mut f = BufWriter::with_capacity(
        1 << 20,
        File::create(path).with_context(|| format!("Failed to create {}", path.display()))?,
    );
    for mem in &members {
        f.write_all(mem)?;
    }
    f.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::l2::annot::BinaryAnnotPlan;
    use crate::l2::plink::{read_and_normalize_bed, read_bim, synthetic_plink_fixture, RoSlice};
    use crate::reg::io::{compute_overlap_matrix, load_ld_dir, CommonAnnotCol};
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_out_dir(tag: &str) -> PathBuf {
        let ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let p = std::env::temp_dir().join(format!(
            "ldsr_outfmt_test_{}_{}_{}",
            tag,
            std::process::id(),
            ns
        ));
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn test_outfmt_parse_ldsr_v2() {
        assert_eq!(OutFormat::parse("ldsr-v2").unwrap(), OutFormat::LdsrV2);
        assert_eq!(OutFormat::parse("ldsr2").unwrap(), OutFormat::LdsrV2);
        assert_eq!(OutFormat::parse("v2").unwrap(), OutFormat::LdsrV2);
        assert_eq!(OutFormat::LdsrV2.as_str(), "ldsr-v2");
        assert_eq!(OutFormat::parse("ldsr").unwrap(), OutFormat::Ldsr);
        assert_eq!(OutFormat::parse("parquet").unwrap(), OutFormat::Parquet);
        assert_eq!(OutFormat::parse("tsv").unwrap(), OutFormat::Tsv);
        assert_eq!(OutFormat::parse("ldsc").unwrap(), OutFormat::Ldsc);
    }

    #[test]
    fn test_outfmt_ldsr_v2_binary_multishard_and_nomerge_roundtrip() {
        let dir = temp_out_dir("v2");
        let base = synthetic_plink_fixture("outfmt_v2");
        let bim = read_bim(&base.with_extension("bim")).unwrap();
        let geno = read_and_normalize_bed(
            &base.with_extension("bed"),
            8,
            5,
            None,
            None,
            0.0,
            None,
        )
        .unwrap();
        // synthetic_plink_fixture keeps m=4 SNPs, all with MAF = 0.375..0.4 > 0.05
        assert_eq!(geno.m, 4);

        // 1. > 200 binary annotations across 2 shards (205 annots)
        let n_annot = 205usize;
        let colnames: Vec<String> = (0..n_annot).map(|i| format!("a_{}", i)).collect();
        let out_bin = dir.join("v2_bin");
        let mut gw = GenomeWriter::new(
            OutFormat::LdsrV2,
            out_bin.to_str().unwrap(),
            colnames.clone(),
            true,
            true,
            None,
            "",
        )
        .unwrap();

        let n_words = (n_annot + 63) / 64;
        let mut raw_masks = vec![0u64; n_words * geno.m];
        for c in 0..n_annot {
            let w = c / 64;
            let bit = 1u64 << (c % 64);
            for j in 0..geno.m {
                if (j + c) % 2 == 0 {
                    raw_masks[w * geno.m + j] |= bit;
                }
            }
        }
        let annot = AnnotData {
            colnames: colnames.clone(),
            n_annot,
            data: RoSlice::empty(),
            binary: Some(BinaryAnnotPlan::from_words(raw_masks, n_annot, geno.m)),
            is_all_int: true,
        };
        let ld_scores: Vec<f64> = (0..(geno.m * n_annot)).map(|i| (i % 17) as f64 + 0.5).collect();
        gw.write_chromosome("chr1", &bim, &geno, Some(&annot), &ld_scores, false, None)
            .unwrap();
        gw.finish(&RunMetadata {
            genome_build: "hg19".to_string(),
            ld_window: "1 cM".to_string(),
            n_chrs: 1,
            lift_stats: None,
            round_decimals: None,
        })
        .unwrap();

        assert!(out_bin.join("ld/shard_000.parquet").exists());
        assert!(out_bin.join("ld/shard_001.parquet").exists());
        assert!(out_bin.join("annot_ref_bits.parquet").exists());
        assert!(!out_bin.join("annot_ref.parquet").exists());

        let loaded = load_ld_dir(&out_bin, None, true, None).unwrap();
        assert_eq!(loaded.annot_names.len(), n_annot);
        assert_eq!(loaded.n_common_snps, geno.m);
        assert!((loaded.ld_cols[204][1] - ld_scores[1 * n_annot + 204]).abs() < 1e-6);

        // 2. Mixed binary + --nomerge non-binary counts promoted on chr2
        let mixed_names = vec![
            "m_bin0".to_string(),
            "m_counts".to_string(),
            "m_bin1".to_string(),
        ];
        let out_mix = dir.join("v2_mixed");
        let mut gw_mix = GenomeWriter::new(
            OutFormat::LdsrV2,
            out_mix.to_str().unwrap(),
            mixed_names.clone(),
            true,
            true,
            None,
            "",
        )
        .unwrap();

        // Chr 1: all binary
        let chr1_annot = AnnotData {
            colnames: mixed_names.clone(),
            n_annot: 3,
            data: RoSlice::from_vec(vec![
                1.0, 1.0, 0.0,
                0.0, 1.0, 1.0,
                1.0, 0.0, 1.0,
                0.0, 0.0, 0.0,
            ]),
            binary: None,
            is_all_int: true,
        };
        let chr1_ld = vec![1.0; geno.m * 3];
        gw_mix
            .write_chromosome("chr1", &bim, &geno, Some(&chr1_annot), &chr1_ld, false, None)
            .unwrap();

        // Chr 2: col 1 ("m_counts") now has count values 3 and 5 -> promotes mid-stream!
        let chr2_annot = AnnotData {
            colnames: mixed_names.clone(),
            n_annot: 3,
            data: RoSlice::from_vec(vec![
                1.0, 3.0, 1.0,
                0.0, 5.0, 0.0,
                0.0, 0.0, 1.0,
                1.0, 2.0, 0.0,
            ]),
            binary: None,
            is_all_int: true,
        };
        let chr2_ld = vec![2.0; geno.m * 3];
        gw_mix
            .write_chromosome("chr2", &bim, &geno, Some(&chr2_annot), &chr2_ld, false, None)
            .unwrap();
        gw_mix
            .finish(&RunMetadata {
                genome_build: "hg19".to_string(),
                ld_window: "1 cM".to_string(),
                n_chrs: 2,
                lift_stats: None,
                round_decimals: None,
            })
            .unwrap();

        assert!(out_mix.join("annot_ref_bits.parquet").exists());
        assert!(out_mix.join("annot_ref.parquet").exists());

        let loaded_mix = load_ld_dir(&out_mix, None, true, None).unwrap();
        assert_eq!(loaded_mix.annot_names, mixed_names);
        assert_eq!(loaded_mix.n_common_snps, 8);
        assert_eq!(loaded_mix.m50, vec![4.0, 12.0, 4.0]);
        let ca = loaded_mix.common_annots.as_ref().unwrap();
        assert!(matches!(ca[0], CommonAnnotCol::Bitset(_)));
        assert!(matches!(ca[1], CommonAnnotCol::Dense(_)));
        assert!(matches!(ca[2], CommonAnnotCol::Bitset(_)));

        // Exact overlap:
        // m_bin0:   [1, 0, 1, 0, 1, 0, 0, 1] -> sum=4
        // m_counts: [1, 1, 0, 0, 3, 5, 0, 2] -> sum_sq = 1+1+9+25+4 = 40, dot(bin0)=1+3+2=6
        // m_bin1:   [0, 1, 1, 0, 1, 0, 1, 0] -> sum=4, dot(bin0)=1+1=2, dot(counts)=1+3=4
        let refs: Vec<&CommonAnnotCol> = ca.iter().collect();
        assert_eq!(
            compute_overlap_matrix(&refs, 8),
            vec![
                4.0, 6.0, 2.0,
                6.0, 40.0, 4.0,
                2.0, 4.0, 4.0,
            ]
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
