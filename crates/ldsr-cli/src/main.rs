//! `ldsr2` – unified standalone CLI for LD-score computation (`l2`) and S-LDSC regression
//! (`h2`, `rg`, `partition-h2`, `celltype`) plus reference-format utilities.

use anyhow::{bail, Context, Result};
use clap::{Args, Parser, Subcommand};
use ldsr_api::cache;
use ldsr_api::handle::SsHandle;
use ldsr_api::refs::{self, expand_list, parse_subset_annots, resolve_ref_file, EUR_M};
use ldsr_api::run::{self, CelltypeParams, H2DiffOpts, H2Opts, PartitionParams, RgOpts};
use ldsr_api::sumout;
use ldsr_api::table::{Format, Table};
use ldsr_core::l2::runner::{run_l2, L2Args};
use ldsr_core::reg::io::{
    convert_to_ldsr_v2, load_weights, pack_common_snps_bitmask, pack_ld_dir, pack_sumstats, pack_weights,
    WeightsPanel,
};
use rayon::prelude::*;
use std::fs::File;
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

#[derive(Parser, Debug)]
#[command(
    name = "ldsr2",
    version,
    about = "Unified Rust LDSC toolkit: LD scores from PLINK/BED (l2), tidyGWAS ingestion, \
             h2 / rg / partition-h2 / celltype regression, and reference packing utilities",
    after_help = "Reference files (eur_w_ld, 1000G_Phase3_weights_hm3_no_MHC, common_snps) are discovered via \
                  --weights-dir, $LDSR_EXTDATA, <binary>/inst/extdata, ../share/ldsr2/extdata or ./inst/extdata."
)]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

/// Options shared by every regression subcommand.
#[derive(Args, Debug, Clone)]
struct Common {
    /// Number of worker threads (default: all cores)
    #[arg(long)]
    threads: Option<usize>,
    /// Directory holding bundled reference files (default: auto-discover `inst/extdata`, or $LDSR_EXTDATA)
    #[arg(long = "weights-dir", visible_alias = "ref-dir")]
    weights_dir: Option<PathBuf>,
    /// Output format: tsv | csv | json (default: from --out extension, else tsv)
    #[arg(long)]
    format: Option<String>,
    /// Write results to this file instead of stdout
    #[arg(long = "out")]
    out: Option<PathBuf>,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Compute LD scores from PLINK / .ldscref / BED annotations (all L2, BED, liftover, pack-ref flags)
    L2(L2Args),

    /// Ingest a tidyGWAS dataset / parquet / tsv, apply munge QC, write .sspack | .parquet | .tsv | .csv
    FromTidygwas {
        /// tidyGWAS output dir (containing `tidyGWAS_hivestyle/`), the hivestyle dir, or a file
        #[arg(long = "input", visible_alias = "in", required = true)]
        input: PathBuf,
        /// Output file (.sspack | .parquet | .tsv | .csv)
        #[arg(long = "out", required = true)]
        out: PathBuf,
        /// Sample-size column: N or EffectiveN
        #[arg(long = "n-col", default_value = "N")]
        n_col: String,
        /// Do NOT apply munge filters (reference panel, INFO, EAF, strand-ambiguous, N)
        #[arg(long = "no-munge", default_value_t = false)]
        no_munge: bool,
        #[arg(long)]
        threads: Option<usize>,
        #[arg(long = "weights-dir", visible_alias = "ref-dir")]
        weights_dir: Option<PathBuf>,
        /// eur_w_ld weights (default: auto-discovered)
        #[arg(long)]
        weights: Option<PathBuf>,
        /// hm3 weights, only used for .sspack output
        #[arg(long = "hm3-weights")]
        hm3_weights: Option<PathBuf>,
    },

    /// Univariate heritability (`ldsc_h2`) for one or more traits
    H2 {
        /// Sumstats (.sspack/.parquet/.tsv/tidyGWAS dir); comma-separated or repeatable
        #[arg(long = "sumstats", required = true)]
        sumstats: Vec<String>,
        /// Weights (default: eur_w_ld)
        #[arg(long)]
        weights: Option<PathBuf>,
        /// Reference M (default 1173569 for eur_w_ld)
        #[arg(long = "m", default_value_t = EUR_M)]
        m: f64,
        #[arg(long = "pop-prev")]
        pop_prev: Option<f64>,
        #[arg(long = "sample-prev", default_value_t = 0.5)]
        sample_prev: f64,
        #[arg(long = "n-blocks", default_value_t = 200)]
        n_blocks: usize,
        #[arg(long = "two-step", default_value_t = 30.0)]
        twostep: f64,
        /// Apply munge QC while loading raw sumstats
        #[arg(long, default_value_t = false)]
        munge: bool,
        #[arg(long = "n-col", default_value = "N")]
        n_col: String,
        #[command(flatten)]
        common: Common,
    },

    /// Genetic correlation (`ldsc_rg`): one trait vs many, or all pairs
    Rg {
        /// Trait 1 (or the full trait list with --all-pairs)
        #[arg(long = "sumstats1", required = true)]
        sumstats1: Vec<String>,
        /// Trait 2..K, comma-separated or repeatable
        #[arg(long = "sumstats2")]
        sumstats2: Vec<String>,
        #[arg(long = "all-pairs", default_value_t = false)]
        all_pairs: bool,
        #[arg(long)]
        weights: Option<PathBuf>,
        #[arg(long = "m", default_value_t = EUR_M)]
        m: f64,
        #[arg(long = "n-blocks", default_value_t = 200)]
        n_blocks: usize,
        #[arg(long = "two-step", default_value_t = 30.0)]
        twostep: f64,
        #[arg(long, default_value_t = false)]
        munge: bool,
        #[arg(long = "n-col", default_value = "N")]
        n_col: String,
        #[command(flatten)]
        common: Common,
    },

    /// Block jackknife test of h2(trait 1) - h2(trait 2) (`ldsc_h2_diff`)
    H2Diff {
        #[arg(long = "sumstats1", required = true)]
        sumstats1: PathBuf,
        #[arg(long = "sumstats2", required = true)]
        sumstats2: PathBuf,
        #[arg(long)]
        weights: Option<PathBuf>,
        #[arg(long = "m", default_value_t = EUR_M)]
        m: f64,
        #[arg(long = "pop-prev1")]
        pop_prev1: Option<f64>,
        #[arg(long = "sample-prev1", default_value_t = 0.5)]
        sample_prev1: f64,
        #[arg(long = "pop-prev2")]
        pop_prev2: Option<f64>,
        #[arg(long = "sample-prev2", default_value_t = 0.5)]
        sample_prev2: f64,
        #[arg(long = "n-blocks", default_value_t = 200)]
        n_blocks: usize,
        #[arg(long = "two-step", default_value_t = 30.0)]
        twostep: f64,
        #[arg(long, default_value_t = false)]
        munge: bool,
        #[arg(long = "n-col", default_value = "N")]
        n_col: String,
        #[command(flatten)]
        common: Common,
    },

    /// Block jackknife test of rG(A, B) - rG(C, D) (`ldsc_rg_diff`)
    RgDiff {
        #[arg(long = "a", required = true)]
        a: PathBuf,
        #[arg(long = "b", required = true)]
        b: PathBuf,
        #[arg(long = "c", required = true)]
        c: PathBuf,
        #[arg(long = "d", required = true)]
        d: PathBuf,
        #[arg(long)]
        weights: Option<PathBuf>,
        #[arg(long = "m", default_value_t = EUR_M)]
        m: f64,
        #[arg(long = "n-blocks", default_value_t = 200)]
        n_blocks: usize,
        #[arg(long = "two-step", default_value_t = 30.0)]
        twostep: f64,
        #[arg(long, default_value_t = false)]
        munge: bool,
        #[arg(long = "n-col", default_value = "N")]
        n_col: String,
        #[command(flatten)]
        common: Common,
    },

    /// Partitioned heritability (`partition_h2`) over one or more LD-score dirs / .ldsrpack files
    PartitionH2 {
        #[arg(long = "sumstats", required = true)]
        sumstats: PathBuf,
        #[arg(long = "ld-dirs", required = true)]
        ld_dirs: Vec<String>,
        /// Annotation subset: comma list or file with one name per line
        #[arg(long = "subset-annots")]
        subset_annots: Option<String>,
        #[arg(long = "overlapping-annotations", default_value_t = false)]
        overlapping_annotations: bool,
        #[arg(long = "chisq-max")]
        chisq_max: Option<f64>,
        /// Regression weights (default: 1000G_Phase3_weights_hm3_no_MHC)
        #[arg(long)]
        weights: Option<PathBuf>,
        #[arg(long = "common-snps")]
        common_snps: Option<PathBuf>,
        #[arg(long = "n-blocks", default_value_t = 200)]
        n_blocks: usize,
        #[arg(long, default_value_t = false)]
        munge: bool,
        #[arg(long = "n-col", default_value = "N")]
        n_col: String,
        #[command(flatten)]
        common: Common,
    },

    /// Cell-type analysis (`celltype_analysis`): every cell type conditioned on the baseline
    Celltype {
        #[arg(long = "sumstats", required = true)]
        sumstats: PathBuf,
        /// Baseline / covariate LD dir or .ldsrpack
        #[arg(long = "covariate-dir", visible_alias = "baseline", required = true)]
        covariate_dir: PathBuf,
        /// Cell-type LD dir or .ldsrpack
        #[arg(long = "ld-dir", visible_alias = "celltypes", required = true)]
        ld_dir: PathBuf,
        #[arg(long = "overlapping-annotations", default_value_t = false)]
        overlapping_annotations: bool,
        #[arg(long = "chisq-max")]
        chisq_max: Option<f64>,
        #[arg(long)]
        weights: Option<PathBuf>,
        #[arg(long = "common-snps")]
        common_snps: Option<PathBuf>,
        #[arg(long = "n-blocks", default_value_t = 200)]
        n_blocks: usize,
        #[arg(long, default_value_t = false)]
        munge: bool,
        #[arg(long = "n-col", default_value = "N")]
        n_col: String,
        #[command(flatten)]
        common: Common,
    },

    /// Convert an ldsR v1 directory to the v2 sharded Float32 Parquet + annot_ref_bits.parquet layout
    ConvertV2 {
        #[arg(long = "src", alias = "in", required = true)]
        src: PathBuf,
        #[arg(long = "out-dir", alias = "out", required = true)]
        out_dir: PathBuf,
        #[arg(long = "common-snps")]
        common_snps: Option<PathBuf>,
        /// Max annotations per LD shard
        #[arg(long = "shard-size", default_value_t = 200)]
        shard_size: usize,
        #[arg(long = "weights-dir", visible_alias = "ref-dir")]
        weights_dir: Option<PathBuf>,
        #[arg(long)]
        threads: Option<usize>,
    },

    /// Pack an ldsR directory (v1/v2) into a canonical-aligned zero-copy `.ldsrpack`
    PackLd {
        #[arg(long = "ld-dir", required = true)]
        ld_dir: PathBuf,
        #[arg(long)]
        weights: Option<PathBuf>,
        #[arg(long = "common-snps")]
        common_snps: Option<PathBuf>,
        #[arg(long = "out", required = true)]
        out: PathBuf,
        #[arg(long = "weights-dir", visible_alias = "ref-dir")]
        weights_dir: Option<PathBuf>,
        #[arg(long)]
        threads: Option<usize>,
    },

    /// Pack sumstats into a canonical-indexed `.sspack`
    PackSumstats {
        #[arg(long = "sumstats", required = true)]
        sumstats: PathBuf,
        #[arg(long = "eur-weights")]
        eur_weights: Option<PathBuf>,
        #[arg(long = "hm3-weights")]
        hm3_weights: Option<PathBuf>,
        #[arg(long, default_value_t = false)]
        munge: bool,
        #[arg(long = "n-col", default_value = "N")]
        n_col: String,
        #[arg(long = "out", required = true)]
        out: PathBuf,
        #[arg(long = "weights-dir", visible_alias = "ref-dir")]
        weights_dir: Option<PathBuf>,
        #[arg(long)]
        threads: Option<usize>,
    },

    /// Pack a weights Parquet into a zero-copy `.wpack`
    PackWeights {
        #[arg(long = "in", required = true)]
        input: PathBuf,
        #[arg(long = "out", required = true)]
        out: PathBuf,
        #[arg(long)]
        threads: Option<usize>,
    },

    /// Pack the common-SNP mask (`common_snps.parquet`) into a compact binary bitmask
    PackCommon {
        #[arg(long = "in", required = true)]
        input: PathBuf,
        #[arg(long = "out", required = true)]
        out: PathBuf,
    },
}

fn set_threads(t: Option<usize>) -> Result<()> {
    if let Some(t) = t {
        if t == 0 {
            bail!("--threads must be >= 1");
        }
        cache::set_threads(t)?;
    }
    Ok(())
}

fn pick_format(common: &Common) -> Result<Format> {
    if let Some(f) = &common.format {
        return Format::parse(f);
    }
    Ok(match common.out.as_deref().and_then(|p| p.extension()).and_then(|e| e.to_str()) {
        Some(e) if e.eq_ignore_ascii_case("csv") => Format::Csv,
        Some(e) if e.eq_ignore_ascii_case("json") => Format::Json,
        _ => Format::Tsv,
    })
}

fn emit(table: &Table, common: &Common) -> Result<()> {
    let fmt = pick_format(common)?;
    match &common.out {
        Some(p) => {
            if let Some(par) = p.parent() {
                if !par.as_os_str().is_empty() {
                    std::fs::create_dir_all(par)?;
                }
            }
            table.write(&mut BufWriter::new(File::create(p)?), fmt)
        }
        None => table.write(&mut BufWriter::new(std::io::stdout().lock()), fmt),
    }
}

fn w_eur(dir: Option<&Path>, explicit: Option<&Path>) -> Result<PathBuf> {
    resolve_ref_file(dir, explicit, refs::EUR_WEIGHTS)
}

fn w_hm3(dir: Option<&Path>, explicit: Option<&Path>) -> Result<PathBuf> {
    resolve_ref_file(dir, explicit, refs::HM3_WEIGHTS)
}

fn load_handles(
    paths: &[String],
    n_col: &str,
    munge: bool,
    wp: Option<&Arc<WeightsPanel>>,
) -> Result<Vec<Arc<SsHandle>>> {
    let paths: Vec<PathBuf> = expand_list(paths).into_iter().map(PathBuf::from).collect();
    cache::with_pool(|| {
        paths
            .par_iter()
            .map(|p| {
                SsHandle::load(p, n_col, munge, if munge { wp.map(|w| w.as_ref()) } else { None })
                    .with_context(|| format!("loading sumstats {}", p.display()))
            })
            .collect::<Result<Vec<_>>>()
    })
}

/// EUR weights for `--munge` in the S-LDSC subcommands (reference-panel membership filter).
fn munge_weights(munge: bool, dir: Option<&Path>) -> Result<Option<Arc<WeightsPanel>>> {
    if !munge {
        return Ok(None);
    }
    match refs::find_ref_file(dir, None, refs::EUR_WEIGHTS) {
        Some(e) => Ok(Some(cache::get_weights(&e)?)),
        None => bail!("--munge needs eur_w_ld weights (use --weights-dir or $LDSR_EXTDATA)"),
    }
}

fn main() -> Result<()> {
    let t0 = Instant::now();
    let cli = Cli::parse();
    match cli.cmd {
        Command::L2(args) => {
            // `--threads` is handled by run_l2 itself.
            run_l2(args)?;
        }

        Command::FromTidygwas { input, out, n_col, no_munge, threads, weights_dir, weights, hm3_weights } => {
            set_threads(threads)?;
            let eur = w_eur(weights_dir.as_deref(), weights.as_deref())?;
            let wp = cache::get_weights(&eur)?;
            let want_strings = !sumout::is_sspack(&out);
            let h = cache::with_pool(|| {
                if no_munge {
                    SsHandle::load(&input, &n_col, false, None)
                } else {
                    SsHandle::load_ingest(&input, &n_col, wp.as_ref(), want_strings, want_strings)
                }
            })?;
            if sumout::is_sspack(&out) {
                let hm3 = w_hm3(weights_dir.as_deref(), hm3_weights.as_deref())?;
                let hm3w = cache::get_weights(&hm3)?;
                pack_sumstats(&h.ss, &wp, &hm3w, &out)?;
            } else if sumout::is_parquet(&out) {
                sumout::write_parquet(&h, &out)?;
            } else {
                let fmt = if out.extension().and_then(|e| e.to_str()) == Some("csv") { Format::Csv } else { Format::Tsv };
                sumout::write_delimited(&h, &out, fmt)?;
            }
            eprintln!("ldsr2 from-tidygwas: {} SNPs -> {} ({:.3}s)", h.len(), out.display(), t0.elapsed().as_secs_f64());
        }

        Command::H2 { sumstats, weights, m, pop_prev, sample_prev, n_blocks, twostep, munge, n_col, common } => {
            set_threads(common.threads)?;
            let wpath = w_eur(common.weights_dir.as_deref(), weights.as_deref())?;
            let wp = cache::get_weights(&wpath)?;
            let hs = load_handles(&sumstats, &n_col, munge, Some(&wp))?;
            let opts = H2Opts { m, pop_prev, sample_prev, n_blocks, twostep };
            let res = run::run_h2(&hs, &wpath, &opts)?;
            let names: Vec<String> = hs.iter().map(|h| h.ss.name.clone()).collect();
            emit(&run::h2_table(&names, &res, pop_prev.is_some()), &common)?;
            eprintln!("ldsr2 h2: {} trait(s) in {:.3}s", res.len(), t0.elapsed().as_secs_f64());
        }

        Command::Rg { sumstats1, sumstats2, all_pairs, weights, m, n_blocks, twostep, munge, n_col, common } => {
            set_threads(common.threads)?;
            let wpath = w_eur(common.weights_dir.as_deref(), weights.as_deref())?;
            let wp = cache::get_weights(&wpath)?;
            let p1 = expand_list(&sumstats1);
            let p2 = expand_list(&sumstats2);
            let (all, pairs): (Vec<String>, Vec<(usize, usize)>) = if all_pairs {
                let mut u = p1;
                u.extend(p2);
                if u.len() < 2 {
                    bail!("--all-pairs requires at least 2 sumstats");
                }
                let pairs = (0..u.len()).flat_map(|i| ((i + 1)..u.len()).map(move |j| (i, j))).collect();
                (u, pairs)
            } else {
                if p1.len() != 1 || p2.is_empty() {
                    bail!("specify exactly 1 --sumstats1 and >=1 --sumstats2 (or use --all-pairs)");
                }
                let mut a = p1;
                let pairs = (1..=p2.len()).map(|j| (0, j)).collect();
                a.extend(p2);
                (a, pairs)
            };
            let hs = load_handles(&all, &n_col, munge, Some(&wp))?;
            let opts = RgOpts { m, n_blocks, twostep };
            let res = run::run_rg_pairs(&hs, &pairs, &wpath, &opts)?;
            let rows: Vec<_> = pairs
                .iter()
                .zip(res)
                .map(|(&(i, j), r)| (hs[i].ss.name.clone(), hs[j].ss.name.clone(), r))
                .collect();
            emit(&run::rg_table(&rows, false), &common)?;
            eprintln!("ldsr2 rg: {} pair(s) in {:.3}s", rows.len(), t0.elapsed().as_secs_f64());
        }

        Command::H2Diff {
            sumstats1, sumstats2, weights, m, pop_prev1, sample_prev1, pop_prev2, sample_prev2,
            n_blocks, twostep, munge, n_col, common,
        } => {
            set_threads(common.threads)?;
            let wpath = w_eur(common.weights_dir.as_deref(), weights.as_deref())?;
            let wp = cache::get_weights(&wpath)?;
            let paths = vec![
                sumstats1.to_string_lossy().into_owned(),
                sumstats2.to_string_lossy().into_owned(),
            ];
            let hs = load_handles(&paths, &n_col, munge, Some(&wp))?;
            let opts = H2DiffOpts { m, pop_prev1, sample_prev1, pop_prev2, sample_prev2, n_blocks, twostep };
            let res = run::run_h2_diff(&hs[0], &hs[1], &wpath, &opts)?;
            emit(&run::h2_diff_table(&res), &common)?;
            eprintln!("ldsr2 h2-diff: {} SNPs in {:.3}s", res.n_snps, t0.elapsed().as_secs_f64());
        }

        Command::RgDiff { a, b, c, d, weights, m, n_blocks, twostep, munge, n_col, common } => {
            set_threads(common.threads)?;
            let wpath = w_eur(common.weights_dir.as_deref(), weights.as_deref())?;
            let wp = cache::get_weights(&wpath)?;
            let paths = vec![
                a.to_string_lossy().into_owned(),
                b.to_string_lossy().into_owned(),
                c.to_string_lossy().into_owned(),
                d.to_string_lossy().into_owned(),
            ];
            let hs = load_handles(&paths, &n_col, munge, Some(&wp))?;
            let opts = RgOpts { m, n_blocks, twostep };
            let res = run::run_rg_diff(&hs[0], &hs[1], &hs[2], &hs[3], &wpath, &opts)?;
            emit(&run::rg_diff_table(&res), &common)?;
            eprintln!("ldsr2 rg-diff: {} SNPs in {:.3}s", res.n_snps, t0.elapsed().as_secs_f64());
        }

        Command::PartitionH2 {
            sumstats, ld_dirs, subset_annots, overlapping_annotations, chisq_max, weights, common_snps, n_blocks, munge, n_col, common,
        } => {
            set_threads(common.threads)?;
            let dir = common.weights_dir.as_deref();
            let wpath = w_hm3(dir, weights.as_deref())?;
            let wm = munge_weights(munge, dir)?;
            let h = load_handles(&[sumstats.to_string_lossy().into_owned()], &n_col, munge, wm.as_ref())?.remove(0);
            let p = PartitionParams {
                weights: wpath,
                common_snps: refs::find_ref_file(dir, common_snps.as_deref(), refs::COMMON_SNPS),
                ld_dirs: expand_list(&ld_dirs).into_iter().map(PathBuf::from).collect(),
                subset_annots: parse_subset_annots(subset_annots.as_deref())?,
                overlapping: overlapping_annotations,
                chisq_max,
                n_blocks,
            };
            let (rows, n_snps) = run::run_partition_h2(&h, &p)?;
            emit(&run::partition_table(&rows, overlapping_annotations, false), &common)?;
            eprintln!("ldsr2 partition-h2: {} annots x {} SNPs in {:.3}s", rows.len(), n_snps, t0.elapsed().as_secs_f64());
        }

        Command::Celltype {
            sumstats, covariate_dir, ld_dir, overlapping_annotations, chisq_max, weights, common_snps, n_blocks, munge, n_col, common,
        } => {
            set_threads(common.threads)?;
            let dir = common.weights_dir.as_deref();
            let wpath = w_hm3(dir, weights.as_deref())?;
            let wm = munge_weights(munge, dir)?;
            let h = load_handles(&[sumstats.to_string_lossy().into_owned()], &n_col, munge, wm.as_ref())?.remove(0);
            let p = CelltypeParams {
                weights: wpath,
                common_snps: refs::find_ref_file(dir, common_snps.as_deref(), refs::COMMON_SNPS),
                covariate_dir,
                ld_dir,
                overlapping: overlapping_annotations,
                chisq_max,
                n_blocks,
            };
            let (rows, n_snps) = run::run_celltype(&h, &p)?;
            emit(&run::partition_table(&rows, overlapping_annotations, true), &common)?;
            eprintln!("ldsr2 celltype: {} cell types x {} SNPs in {:.3}s", rows.len(), n_snps, t0.elapsed().as_secs_f64());
        }

        Command::ConvertV2 { src, out_dir, common_snps, shard_size, weights_dir, threads } => {
            set_threads(threads)?;
            let cm_path = refs::find_ref_file(weights_dir.as_deref(), common_snps.as_deref(), refs::COMMON_SNPS);
            let cm = match cm_path {
                Some(p) if src.join("annot_ref.parquet").exists() => Some(cache::get_common(&p)?),
                _ => None,
            };
            let (na, ns) = cache::with_pool(|| {
                convert_to_ldsr_v2(&src, &out_dir, cm.as_ref().map(|a| (a.0.as_slice(), a.1)), shard_size)
            })?;
            eprintln!("ldsr2 convert-v2: {} annots, {} SNPs -> {} ({:.3}s)", na, ns, out_dir.display(), t0.elapsed().as_secs_f64());
        }

        Command::PackLd { ld_dir, weights, common_snps, out, weights_dir, threads } => {
            set_threads(threads)?;
            let wpath = w_hm3(weights_dir.as_deref(), weights.as_deref())?;
            let wp = cache::get_weights(&wpath)?;
            let cm = if ld_dir.join("annot_ref.parquet").exists() {
                let p = resolve_ref_file(weights_dir.as_deref(), common_snps.as_deref(), refs::COMMON_SNPS)?;
                Some(cache::get_common(&p)?)
            } else {
                None
            };
            cache::with_pool(|| pack_ld_dir(&ld_dir, &wp, cm.as_ref().map(|a| (a.0.as_slice(), a.1)), &out))?;
            let mb = std::fs::metadata(&out)?.len() as f64 / 1e6;
            eprintln!("ldsr2 pack-ld: {} -> {} ({:.1} MB, {:.3}s)", ld_dir.display(), out.display(), mb, t0.elapsed().as_secs_f64());
        }

        Command::PackSumstats { sumstats, eur_weights, hm3_weights, munge, n_col, out, weights_dir, threads } => {
            set_threads(threads)?;
            let eur = w_eur(weights_dir.as_deref(), eur_weights.as_deref())?;
            let hm3 = w_hm3(weights_dir.as_deref(), hm3_weights.as_deref())?;
            let (e, h3) = (cache::get_weights(&eur)?, cache::get_weights(&hm3)?);
            let h = cache::with_pool(|| SsHandle::load(&sumstats, &n_col, munge, Some(e.as_ref())))?;
            pack_sumstats(&h.ss, &e, &h3, &out)?;
            eprintln!("ldsr2 pack-sumstats: {} SNPs -> {} ({:.3}s)", h.len(), out.display(), t0.elapsed().as_secs_f64());
        }

        Command::PackWeights { input, out, threads } => {
            set_threads(threads)?;
            let wp = load_weights(&input)?;
            pack_weights(&wp, &out)?;
            eprintln!("ldsr2 pack-weights: {} SNPs -> {} ({:.3}s)", wp.keys.len(), out.display(), t0.elapsed().as_secs_f64());
        }

        Command::PackCommon { input, out } => {
            let (n_total, n_common) = pack_common_snps_bitmask(&input, &out)?;
            eprintln!("ldsr2 pack-common: {} / {} common SNPs -> {} ({:.3}s)", n_common, n_total, out.display(), t0.elapsed().as_secs_f64());
        }
    }
    Ok(())
}
