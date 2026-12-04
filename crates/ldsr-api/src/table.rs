//! Tabular output model shared by the CLI and tests (TSV / CSV / JSON).

use anyhow::{bail, Result};
use std::io::Write;

#[derive(Debug, Clone)]
pub enum Cell {
    S(String),
    F(f64),
    I(i64),
}

#[derive(Debug, Clone, Default)]
pub struct Table {
    pub cols: Vec<String>,
    pub rows: Vec<Vec<Cell>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    Tsv,
    Csv,
    Json,
}

impl Format {
    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "tsv" | "txt" => Ok(Format::Tsv),
            "csv" => Ok(Format::Csv),
            "json" => Ok(Format::Json),
            o => bail!("unknown --format '{o}' (expected tsv|csv|json)"),
        }
    }
}

/// Shortest round-trip float formatting (`NA` for NaN/inf in tabular formats).
pub fn fmt_f64(v: f64) -> String {
    if v.is_nan() {
        return "NA".to_string();
    }
    if v.is_infinite() {
        return if v > 0.0 { "Inf".into() } else { "-Inf".into() };
    }
    let a = v.abs();
    if a == 0.0 || (1e-4..1e15).contains(&a) {
        format!("{v}")
    } else {
        format!("{v:e}")
    }
}

fn json_escape(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    o.push('"');
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

fn csv_escape(s: &str) -> String {
    if s.contains([',', '"', '\n']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

impl Table {
    pub fn new(cols: &[&str]) -> Self {
        Self { cols: cols.iter().map(|s| s.to_string()).collect(), rows: Vec::new() }
    }

    pub fn push(&mut self, row: Vec<Cell>) {
        debug_assert_eq!(row.len(), self.cols.len());
        self.rows.push(row);
    }

    pub fn write<W: Write>(&self, w: &mut W, fmt: Format) -> Result<()> {
        match fmt {
            Format::Tsv | Format::Csv => {
                let sep = if fmt == Format::Tsv { "\t" } else { "," };
                let esc = |s: &str| if fmt == Format::Csv { csv_escape(s) } else { s.replace('\t', " ") };
                writeln!(w, "{}", self.cols.join(sep))?;
                for r in &self.rows {
                    let parts: Vec<String> = r
                        .iter()
                        .map(|c| match c {
                            Cell::S(s) => esc(s),
                            Cell::F(v) => fmt_f64(*v),
                            Cell::I(i) => i.to_string(),
                        })
                        .collect();
                    writeln!(w, "{}", parts.join(sep))?;
                }
            }
            Format::Json => {
                writeln!(w, "[")?;
                for (ri, r) in self.rows.iter().enumerate() {
                    let parts: Vec<String> = self
                        .cols
                        .iter()
                        .zip(r.iter())
                        .map(|(k, c)| {
                            let v = match c {
                                Cell::S(s) => json_escape(s),
                                Cell::F(v) if v.is_finite() => format!("{v:?}"),
                                Cell::F(_) => "null".to_string(),
                                Cell::I(i) => i.to_string(),
                            };
                            format!("{}:{}", json_escape(k), v)
                        })
                        .collect();
                    let comma = if ri + 1 < self.rows.len() { "," } else { "" };
                    writeln!(w, "  {{{}}}{}", parts.join(","), comma)?;
                }
                writeln!(w, "]")?;
            }
        }
        w.flush()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_all_formats() {
        let mut t = Table::new(&["name", "x", "n"]);
        t.push(vec![Cell::S("a\"b".into()), Cell::F(0.5), Cell::I(3)]);
        t.push(vec![Cell::S("c".into()), Cell::F(f64::NAN), Cell::I(4)]);
        let mut b = Vec::new();
        t.write(&mut b, Format::Tsv).unwrap();
        assert_eq!(String::from_utf8(b).unwrap(), "name\tx\tn\na\"b\t0.5\t3\nc\tNA\t4\n");
        let mut b = Vec::new();
        t.write(&mut b, Format::Json).unwrap();
        let s = String::from_utf8(b).unwrap();
        assert!(s.contains("\"name\":\"a\\\"b\"") && s.contains("\"x\":null"));
        let mut b = Vec::new();
        t.write(&mut b, Format::Csv).unwrap();
        assert!(String::from_utf8(b).unwrap().contains("\"a\"\"b\""));
    }

    #[test]
    fn float_format() {
        assert_eq!(fmt_f64(1e-20), "1e-20");
        assert_eq!(fmt_f64(0.25), "0.25");
        assert_eq!(fmt_f64(0.0), "0");
    }
}
