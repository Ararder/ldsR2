//! Native pure-Rust UCSC `.chain` / `.chain.gz` interval liftover (e.g., GRCh38/hg38 -> GRCh37/hg19).
//!
//! Implements UCSC `liftOver` (`kent/src/hg/lib/liftOver.c:remapRange`) semantics:
//! - Parses standard UCSC chain headers (`chain score tName tSize tStrand tStart tEnd qName qSize qStrand qStart qEnd id`)
//!   and ungapped block alignment records (`size dt dq` / final `size`).
//! - Indexes chains per source (`target`) chromosome sorted by descending `score` with a prefix-max
//!   `t_end` array for fast overlap pruning.
//! - Maps each 0-based half-open source interval `[start, end)` against overlapping chains in
//!   descending score order; accepts the highest-scoring chain covering at least `min_match`
//!   fraction of bases (default `0.95`, matching UCSC `liftOver`) and returns the mapped bounding
//!   interval `[min_dest, max_dest)` on the destination chromosome (handling both `+` and `-` query strands).

use crate::l2::plink::{open_maybe_gz, split_ascii_ws};
use anyhow::{bail, Context, Result};
use rayon::prelude::*;
use std::collections::HashMap;
use std::io::Read;
use std::path::Path;

/// A single ungapped aligned block inside a UCSC chain.
#[derive(Debug, Clone, Copy)]
struct ChainBlock {
    t_start: u64,
    t_end: u64,
    /// Query coordinate on `q_strand` corresponding to `t_start`.
    q_start: u64,
}

/// One UCSC chain mapping a target (source) region to a query (destination) region.
#[derive(Debug, Clone)]
struct Chain {
    score: f64,
    id: u64,
    t_start: u64,
    t_end: u64,
    q_name: String,
    q_size: u64,
    q_neg: bool,
    /// Sorted by `t_start` (disjoint ungapped blocks).
    blocks: Vec<ChainBlock>,
}

/// Per-source-chromosome indexed chains sorted by `t_start` with prefix-max `t_end`
/// for fast O(log C + k) overlap queries, storing original descending-score rank.
#[derive(Debug, Clone)]
struct ChrChainIndex {
    /// Chains sorted by `t_start` ascending.
    chains: Vec<Chain>,
    /// `max_end[i] = max_{0..=i} chains[j].t_end`.
    max_end: Vec<u64>,
    /// Rank by descending score (smaller = higher score).
    score_rank: Vec<usize>,
}

/// Parsed UCSC chain file ready for parallel interval liftover.
#[derive(Debug, Clone)]
pub struct ChainMap {
    by_src_chr: HashMap<String, ChrChainIndex>,
    pub n_chains: usize,
    pub n_blocks: usize,
}

/// Outcome statistics of a liftover batch.
#[derive(Debug, Default, Clone, Copy)]
pub struct LiftStats {
    pub input: usize,
    pub lifted: usize,
    pub unmapped_chr: usize,
    pub unmapped_deleted: usize,
    pub unmapped_partial: usize,
    pub unmapped_split: usize,
}

/// Normalize chromosome name to UCSC `"chr..."` style for chain lookups.
pub fn normalize_ucsc_chr(raw: &str) -> String {
    let s = raw.trim();
    if s.len() >= 3 && s[..3].eq_ignore_ascii_case("chr") {
        let rest = &s[3..];
        if rest.eq_ignore_ascii_case("m") || rest.eq_ignore_ascii_case("mt") {
            "chrM".to_string()
        } else if rest.eq_ignore_ascii_case("x") {
            "chrX".to_string()
        } else if rest.eq_ignore_ascii_case("y") {
            "chrY".to_string()
        } else {
            format!("chr{}", rest)
        }
    } else if s.eq_ignore_ascii_case("m") || s.eq_ignore_ascii_case("mt") {
        "chrM".to_string()
    } else if s.eq_ignore_ascii_case("x") {
        "chrX".to_string()
    } else if s.eq_ignore_ascii_case("y") {
        "chrY".to_string()
    } else {
        format!("chr{}", s)
    }
}

#[inline]
fn parse_u64_bytes(b: &[u8]) -> Result<u64> {
    let s = std::str::from_utf8(b).context("Non-UTF8 integer in chain file")?;
    s.parse::<u64>()
        .with_context(|| format!("Invalid integer '{}' in chain file", s))
}

impl ChainMap {
    /// Load a `.chain` or `.chain.gz` file into memory.
    pub fn from_file(path: &Path) -> Result<Self> {
        let mut reader = open_maybe_gz(path)?;
        let mut raw = Vec::new();
        reader
            .read_to_end(&mut raw)
            .with_context(|| format!("Failed to read chain file {}", path.display()))?;
        Self::from_bytes(&raw)
    }

    pub fn from_bytes(raw: &[u8]) -> Result<Self> {
        let mut by_chr_raw: HashMap<String, Vec<Chain>> = HashMap::new();
        let mut cur: Option<(String, Chain, u64, u64)> = None;
        let mut n_chains = 0usize;
        let mut n_blocks = 0usize;
        let mut toks: Vec<&[u8]> = Vec::with_capacity(16);

        for (line_no, line) in raw.split(|&b| b == b'\n').enumerate() {
            let line = if line.ends_with(b"\r") {
                &line[..line.len() - 1]
            } else {
                line
            };
            toks.clear();
            toks.extend(split_ascii_ws(line));
            if toks.is_empty() || toks[0].starts_with(b"#") {
                continue;
            }
            if toks[0] == b"chain" {
                if let Some((t_name, ch, _, _)) = cur.take() {
                    by_chr_raw.entry(t_name).or_default().push(ch);
                }
                if toks.len() < 13 {
                    bail!(
                        "Malformed chain header at line {}: expected 13 columns, got {}",
                        line_no + 1,
                        toks.len()
                    );
                }
                let score: f64 = std::str::from_utf8(toks[1])
                    .context("Invalid UTF-8 score")?
                    .parse()
                    .with_context(|| format!("Invalid chain score at line {}", line_no + 1))?;
                let t_name = normalize_ucsc_chr(
                    std::str::from_utf8(toks[2]).context("Invalid UTF-8 tName")?,
                );
                let _t_size = parse_u64_bytes(toks[3])?;
                let t_strand = toks[4];
                if t_strand != b"+" {
                    bail!(
                        "Unsupported negative target strand in chain header at line {}",
                        line_no + 1
                    );
                }
                let t_start = parse_u64_bytes(toks[5])?;
                let t_end = parse_u64_bytes(toks[6])?;
                let q_name = normalize_ucsc_chr(
                    std::str::from_utf8(toks[7]).context("Invalid UTF-8 qName")?,
                );
                let q_size = parse_u64_bytes(toks[8])?;
                let q_neg = match toks[9] {
                    b"+" => false,
                    b"-" => true,
                    other => bail!(
                        "Invalid qStrand '{}' at line {}",
                        String::from_utf8_lossy(other),
                        line_no + 1
                    ),
                };
                let q_start = parse_u64_bytes(toks[10])?;
                let _q_end = parse_u64_bytes(toks[11])?;
                let id = parse_u64_bytes(toks[12])?;

                n_chains += 1;
                let ch = Chain {
                    score,
                    id,
                    t_start,
                    t_end,
                    q_name,
                    q_size,
                    q_neg,
                    blocks: Vec::with_capacity(64),
                };
                cur = Some((t_name, ch, t_start, q_start));
            } else if let Some((_, ref mut ch, ref mut cur_t, ref mut cur_q)) = cur {
                let size = parse_u64_bytes(toks[0])?;
                if size > 0 {
                    ch.blocks.push(ChainBlock {
                        t_start: *cur_t,
                        t_end: *cur_t + size,
                        q_start: *cur_q,
                    });
                    n_blocks += 1;
                }
                if toks.len() >= 3 {
                    let dt = parse_u64_bytes(toks[1])?;
                    let dq = parse_u64_bytes(toks[2])?;
                    *cur_t += size + dt;
                    *cur_q += size + dq;
                } else if toks.len() == 1 {
                    *cur_t += size;
                    *cur_q += size;
                    if let Some((t_name, ch_done, _, _)) = cur.take() {
                        by_chr_raw.entry(t_name).or_default().push(ch_done);
                    }
                } else {
                    bail!(
                        "Malformed chain block line {} ({} columns)",
                        line_no + 1,
                        toks.len()
                    );
                }
            }
        }
        if let Some((t_name, ch, _, _)) = cur.take() {
            by_chr_raw.entry(t_name).or_default().push(ch);
        }

        let mut by_src_chr = HashMap::with_capacity(by_chr_raw.len());
        for (chr, mut chains) in by_chr_raw {
            // Sort by t_start ascending for interval search; compute score_rank (descending score).
            chains.sort_unstable_by(|a, b| a.t_start.cmp(&b.t_start).then(a.t_end.cmp(&b.t_end)));
            let mut order: Vec<usize> = (0..chains.len()).collect();
            order.sort_by(|&i, &j| {
                chains[j]
                    .score
                    .total_cmp(&chains[i].score)
                    .then(chains[i].id.cmp(&chains[j].id))
            });
            let mut score_rank = vec![0usize; chains.len()];
            for (rank, &idx) in order.iter().enumerate() {
                score_rank[idx] = rank;
            }
            let mut max_end = Vec::with_capacity(chains.len());
            let mut cur_max = 0u64;
            for ch in &chains {
                if ch.t_end > cur_max {
                    cur_max = ch.t_end;
                }
                max_end.push(cur_max);
            }
            by_src_chr.insert(
                chr,
                ChrChainIndex {
                    chains,
                    max_end,
                    score_rank,
                },
            );
        }

        Ok(ChainMap {
            by_src_chr,
            n_chains,
            n_blocks,
        })
    }

    /// Map a single 0-based half-open interval `(src_chr, start, end)` with UCSC `min_match`.
    /// Returns `Ok((dest_chr, dest_start, dest_end))` or `Err(UnmapReason)`.
    pub fn lift_interval(
        &self,
        src_chr: &str,
        start: u64,
        end: u64,
        min_match: f64,
    ) -> std::result::Result<(&str, u64, u64), UnmapReason> {
        let idx = match self.by_src_chr.get(src_chr) {
            Some(i) => i,
            None => return Err(UnmapReason::UnknownChr),
        };
        if end <= start {
            return Err(UnmapReason::Deleted);
        }
        let len = end - start;

        // Find rightmost chain with t_start < end
        let upper = idx.chains.partition_point(|c| c.t_start < end);
        if upper == 0 {
            return Err(UnmapReason::Deleted);
        }

        // Collect all overlapping chains: walk backward while max_end[i] > start
        let mut hits: Vec<usize> = Vec::with_capacity(8);
        let mut i = upper;
        while i > 0 {
            i -= 1;
            if idx.max_end[i] <= start {
                break;
            }
            if idx.chains[i].t_end > start {
                hits.push(i);
            }
        }
        if hits.is_empty() {
            return Err(UnmapReason::Deleted);
        }

        // Order overlapping chains by descending chain score (matching UCSC liftOver)
        hits.sort_unstable_by_key(|&ci| idx.score_rank[ci]);

        let mut total_covered_any = 0u64;
        let mut best_single_covered = 0u64;

        for &ci in &hits {
            let ch = &idx.chains[ci];
            if let Some((covered, d_start, d_end)) = map_through_chain(ch, start, end) {
                total_covered_any += covered;
                if covered > best_single_covered {
                    best_single_covered = covered;
                }
                if (covered as f64) / (len as f64) >= min_match - 1e-12 {
                    return Ok((ch.q_name.as_str(), d_start, d_end));
                }
            }
        }

        if total_covered_any == 0 {
            Err(UnmapReason::Deleted)
        } else if (total_covered_any as f64) / (len as f64) >= min_match - 1e-12
            && best_single_covered < total_covered_any
        {
            Err(UnmapReason::Split)
        } else {
            Err(UnmapReason::PartiallyDeleted)
        }
    }

    /// Parallel batch liftover of `(ucsc_chr, start, end)` intervals.
    pub fn lift_intervals_par(
        &self,
        intervals: &[(String, u64, u64)],
        min_match: f64,
    ) -> (Vec<(String, u64, u64)>, LiftStats) {
        if intervals.is_empty() {
            return (Vec::new(), LiftStats::default());
        }
        let chunk_size = (intervals.len() / (rayon::current_num_threads().max(1) * 4)).clamp(256, 8192);
        let parts: Vec<(Vec<(String, u64, u64)>, LiftStats)> = intervals
            .par_chunks(chunk_size)
            .map(|ch| {
                let mut out = Vec::with_capacity(ch.len());
                let mut st = LiftStats {
                    input: ch.len(),
                    ..Default::default()
                };
                for (chr, s, e) in ch {
                    match self.lift_interval(chr, *s, *e, min_match) {
                        Ok((dc, ds, de)) => {
                            out.push((dc.to_owned(), ds, de));
                            st.lifted += 1;
                        }
                        Err(UnmapReason::UnknownChr) => st.unmapped_chr += 1,
                        Err(UnmapReason::Deleted) => st.unmapped_deleted += 1,
                        Err(UnmapReason::PartiallyDeleted) => st.unmapped_partial += 1,
                        Err(UnmapReason::Split) => st.unmapped_split += 1,
                    }
                }
                (out, st)
            })
            .collect();

        let total_lifted: usize = parts.iter().map(|(v, _)| v.len()).sum();
        let mut all_out = Vec::with_capacity(total_lifted);
        let mut total_st = LiftStats::default();
        for (mut v, st) in parts {
            all_out.append(&mut v);
            total_st.input += st.input;
            total_st.lifted += st.lifted;
            total_st.unmapped_chr += st.unmapped_chr;
            total_st.unmapped_deleted += st.unmapped_deleted;
            total_st.unmapped_partial += st.unmapped_partial;
            total_st.unmapped_split += st.unmapped_split;
        }
        (all_out, total_st)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnmapReason {
    UnknownChr,
    Deleted,
    PartiallyDeleted,
    Split,
}

/// Map `[start, end)` through a single chain's ungapped blocks.
/// Returns `Some((covered_bases, dest_start, dest_end))` in destination forward coordinates.
#[inline]
fn map_through_chain(ch: &Chain, start: u64, end: u64) -> Option<(u64, u64, u64)> {
    // First block whose t_end > start
    let first = ch.blocks.partition_point(|b| b.t_end <= start);
    if first >= ch.blocks.len() || ch.blocks[first].t_start >= end {
        return None;
    }
    let mut covered = 0u64;
    let mut min_dest = u64::MAX;
    let mut max_dest = 0u64;

    for b in &ch.blocks[first..] {
        if b.t_start >= end {
            break;
        }
        let cs = start.max(b.t_start);
        let ce = end.min(b.t_end);
        if ce <= cs {
            continue;
        }
        let off_s = cs - b.t_start;
        let off_e = ce - b.t_start;
        covered += ce - cs;

        let (ds, de) = if !ch.q_neg {
            (b.q_start + off_s, b.q_start + off_e)
        } else {
            (ch.q_size - (b.q_start + off_e), ch.q_size - (b.q_start + off_s))
        };
        if ds < min_dest {
            min_dest = ds;
        }
        if de > max_dest {
            max_dest = de;
        }
    }

    if covered > 0 && max_dest > min_dest {
        Some((covered, min_dest, max_dest))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_chain_liftover_plus_and_minus_strand() {
        let chain_text = b"\
chain 5000 chr1 1000 + 100 300 chr1 1000 + 500 700 1
100\t20\t10
80
chain 3000 chr2 1000 + 100 200 chr2 1000 - 100 200 2
100
";
        let cm = ChainMap::from_bytes(chain_text).unwrap();
        assert_eq!(cm.n_chains, 2);
        assert_eq!(cm.n_blocks, 3);

        // Exact block 1 on chr1 (+): [110, 150) -> [510, 550)
        assert_eq!(cm.lift_interval("chr1", 110, 150, 0.95), Ok(("chr1", 510, 550)));

        // Spans gap [200, 220): [150, 250) has 80/100 matched -> fails 0.95, passes 0.80
        assert_eq!(
            cm.lift_interval("chr1", 150, 250, 0.95),
            Err(UnmapReason::PartiallyDeleted)
        );
        // Block 1 [150, 200)->[550,600), Block 2 [220,250)->[610,640) => bounding [550, 640)
        assert_eq!(cm.lift_interval("chr1", 150, 250, 0.80), Ok(("chr1", 550, 640)));

        // Minus strand on chr2: [110, 130) -> on - strand [110, 130) -> forward [1000-130, 1000-110) = [870, 890)
        assert_eq!(cm.lift_interval("chr2", 110, 130, 0.95), Ok(("chr2", 870, 890)));

        // Deleted region
        assert_eq!(cm.lift_interval("chr1", 500, 600, 0.95), Err(UnmapReason::Deleted));
    }
}
