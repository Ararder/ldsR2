//! Writers for a munged summary-statistics handle (`from-tidygwas` output): `.parquet`, `.tsv`, `.csv`.
//! (`.sspack` is written by `ldsr_core::reg::io::pack_sumstats`.)

use crate::handle::SsHandle;
use crate::table::{fmt_f64, Format};
use anyhow::Result;
use arrow_array::{ArrayRef, Float64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use parquet::arrow::ArrowWriter;
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::properties::WriterProperties;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::Arc;

/// Output extension → format. `Json` is not supported for sumstats.
pub fn is_parquet(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()).map(|e| e.eq_ignore_ascii_case("parquet")).unwrap_or(false)
}

pub fn is_sspack(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()).map(|e| e.eq_ignore_ascii_case("sspack")).unwrap_or(false)
}

fn columns(h: &SsHandle) -> (Vec<Option<String>>, Vec<Option<String>>, Vec<Option<String>>) {
    (
        h.rsid_strings(),
        SsHandle::allele_strings(&h.ss.a1),
        SsHandle::allele_strings(&h.ss.a2),
    )
}

pub fn write_parquet(h: &SsHandle, path: &Path) -> Result<()> {
    if let Some(p) = path.parent() {
        if !p.as_os_str().is_empty() {
            std::fs::create_dir_all(p)?;
        }
    }
    let (rsid, a1, a2) = columns(h);
    let has_alleles = h.has_alleles();
    let mut fields = vec![Field::new("RSID", DataType::Utf8, true)];
    let mut arrays: Vec<ArrayRef> = vec![Arc::new(StringArray::from(rsid))];
    if has_alleles {
        fields.push(Field::new("A1", DataType::Utf8, true));
        fields.push(Field::new("A2", DataType::Utf8, true));
        arrays.push(Arc::new(StringArray::from(a1)));
        arrays.push(Arc::new(StringArray::from(a2)));
    }
    fields.push(Field::new("Z", DataType::Float64, false));
    fields.push(Field::new("N", DataType::Float64, false));
    arrays.push(Arc::new(Float64Array::from(h.ss.z.to_vec())));
    arrays.push(Arc::new(Float64Array::from(h.ss.n.to_vec())));
    let schema = Arc::new(Schema::new(fields));
    let batch = RecordBatch::try_new(schema.clone(), arrays)?;
    let props = WriterProperties::builder()
        .set_compression(Compression::ZSTD(ZstdLevel::try_new(3)?))
        .build();
    let mut w = ArrowWriter::try_new(File::create(path)?, schema, Some(props))?;
    w.write(&batch)?;
    w.close()?;
    Ok(())
}

pub fn write_delimited(h: &SsHandle, path: &Path, fmt: Format) -> Result<()> {
    let sep = if fmt == Format::Csv { "," } else { "\t" };
    let (rsid, a1, a2) = columns(h);
    let has_alleles = h.has_alleles();
    let mut w = BufWriter::new(File::create(path)?);
    if has_alleles {
        writeln!(w, "RSID{sep}A1{sep}A2{sep}Z{sep}N")?;
    } else {
        writeln!(w, "RSID{sep}Z{sep}N")?;
    }
    for i in 0..h.len() {
        let r = rsid[i].as_deref().unwrap_or("NA");
        if has_alleles {
            writeln!(
                w,
                "{r}{sep}{}{sep}{}{sep}{}{sep}{}",
                a1[i].as_deref().unwrap_or("NA"),
                a2[i].as_deref().unwrap_or("NA"),
                fmt_f64(h.ss.z[i]),
                fmt_f64(h.ss.n[i])
            )?;
        } else {
            writeln!(w, "{r}{sep}{}{sep}{}", fmt_f64(h.ss.z[i]), fmt_f64(h.ss.n[i]))?;
        }
    }
    w.flush()?;
    Ok(())
}
