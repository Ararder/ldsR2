use crate::l2::{affinity, annot, bed, ldscore, liftover, outfmt, plink, progannot, refbin, vnni};

use anyhow::{bail, Context, Result};
use rayon::prelude::*;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

#[derive(Debug, Clone)]
#[cfg_attr(feature = "cli", derive(clap::Args))]
pub struct L2Args {
    /// Output filename prefix (single-chromosome mode)
    #[cfg_attr(feature = "cli", arg(long, default_value = "ldsc"))]
    pub out: String,

    /// Prefix for PLINK .bed/.bim/.fam files
    #[cfg_attr(feature = "cli", arg(long))]
    pub bfile: Option<String>,

    /// Precompiled zero-copy binary reference panel (.ldscref)
    #[cfg_attr(feature = "cli", arg(long = "ref"))]
    pub ref_file: Option<PathBuf>,

    /// Estimate L2 LD scores (accepted for drop-in compatibility with ldsc.py)
    #[cfg_attr(feature = "cli", arg(long, default_value_t = false))]
    l2: bool,

    /// File with SNPs to include (one SNP ID per row)
    #[cfg_attr(feature = "cli", arg(long))]
    pub extract: Option<PathBuf>,

    /// File with individuals to include (one IID per row)
    #[cfg_attr(feature = "cli", arg(long))]
    pub keep: Option<PathBuf>,

    /// LD window size in number of SNPs
    #[cfg_attr(feature = "cli", arg(long = "ld-wind-snps"))]
    pub ld_wind_snps: Option<usize>,

    /// LD window size in kilobase-pairs (kb)
    #[cfg_attr(feature = "cli", arg(long = "ld-wind-kb"))]
    pub ld_wind_kb: Option<f64>,

    /// LD window size in centiMorgans (cM)
    #[cfg_attr(feature = "cli", arg(long = "ld-wind-cm"))]
    pub ld_wind_cm: Option<f64>,

    /// File with SNP IDs for which to print LD scores
    #[cfg_attr(feature = "cli", arg(long = "print-snps"))]
    pub print_snps: Option<PathBuf>,

    /// Use the pre-baked default print-snps mask stored inside .ldscref (zero hm_snp.txt I/O)
    #[cfg_attr(feature = "cli", arg(long = "use-ref-print-snps", default_value_t = false))]
    pub use_ref_print_snps: bool,

    /// Annotation file (.annot or .annot.gz) for partitioned/stratified LD scores
    #[cfg_attr(feature = "cli", arg(long))]
    pub annot: Option<PathBuf>,

    /// Precompiled zero-copy binary annotation file(s) (.bannot), comma-separated to batch multiple sets in one pass
    #[cfg_attr(feature = "cli", arg(long))]
    pub bannot: Option<String>,

    /// Annotation file has only annotation columns (no CHR/BP/SNP/CM columns)
    #[cfg_attr(feature = "cli", arg(long = "thin-annot", default_value_t = false))]
    pub thin_annot: bool,

    /// Per-allele LD scores (equivalent to --pq-exp 1)
    #[cfg_attr(feature = "cli", arg(long = "per-allele", default_value_t = false))]
    pub per_allele: bool,

    /// Scale factor exponent a for (p(1-p))^a r^2_{jk}
    #[cfg_attr(feature = "cli", arg(long = "pq-exp", allow_hyphen_values = true))]
    pub pq_exp: Option<f64>,

    /// Minor allele frequency lower bound (default: MAF > 0)
    #[cfg_attr(feature = "cli", arg(long))]
    pub maf: Option<f64>,

    /// Chunk size for LD score calculation (default: 50, matching ldsc.py)
    #[cfg_attr(feature = "cli", arg(long = "chunk-size", default_value_t = 50))]
    pub chunk_size: usize,

    /// Allow whole-chromosome LD score computation
    #[cfg_attr(feature = "cli", arg(long = "yes-really", default_value_t = false))]
    pub yes_really: bool,

    /// Number of threads (default: all available cores)
    #[cfg_attr(feature = "cli", arg(long))]
    pub threads: Option<usize>,

    /// Accepted for CLI compatibility (ternary/VNNI engine already achieves exact f64 parity faster than f32)
    #[cfg_attr(feature = "cli", arg(long, default_value_t = false))]
    f32: bool,

    // --- Packing commands ---
    /// Pack PLINK --bfile (plus optional --maf/--extract/--keep/--print-snps) into a .ldscref file
    #[cfg_attr(feature = "cli", arg(long = "pack-ref"))]
    pub pack_ref: Option<PathBuf>,

    /// Pack --annot into a .bannot file (requires --ref or --bfile for SNP alignment)
    #[cfg_attr(feature = "cli", arg(long = "pack-annot"))]
    pub pack_annot: Option<PathBuf>,

    // --- Multi-chromosome single-process mode ---
    /// Chromosomes to process in multi-chr mode (e.g. "1-22" or "1,2,21"; default "1-22")
    #[cfg_attr(feature = "cli", arg(long, default_value = "1-22"))]
    pub chrs: String,

    /// Multi-chr .ldscref pattern (replaces "{chr}" or appends "{chr}.ldscref")
    #[cfg_attr(feature = "cli", arg(long = "ref-chr"))]
    pub ref_chr: Option<String>,

    /// Multi-chr PLINK --bfile pattern (replaces "{chr}" or appends "{chr}")
    #[cfg_attr(feature = "cli", arg(long = "bfile-chr"))]
    pub bfile_chr: Option<String>,

    /// Multi-chr .bannot pattern(s), comma-separated (replaces "{chr}" or appends "{chr}.bannot")
    #[cfg_attr(feature = "cli", arg(long = "bannot-chr"))]
    pub bannot_chr: Option<String>,

    /// Multi-chr .annot.gz pattern (replaces "{chr}" or appends "{chr}.annot.gz")
    #[cfg_attr(feature = "cli", arg(long = "annot-chr"))]
    pub annot_chr: Option<String>,

    /// Multi-chr output prefix pattern (replaces "{chr}" or appends "{chr}")
    #[cfg_attr(feature = "cli", arg(long = "out-chr"))]
    pub out_chr: Option<String>,

    /// Pack all --chrs from --bfile-chr into .ldscref files matching this pattern
    #[cfg_attr(feature = "cli", arg(long = "pack-ref-chr"))]
    pub pack_ref_chr: Option<String>,

    /// Pack all --chrs from --annot-chr into .bannot files matching this pattern (parallel across chrs)
    #[cfg_attr(feature = "cli", arg(long = "pack-annot-chr"))]
    pub pack_annot_chr: Option<String>,

    // --- Native BED / Gene-set -> LD-score pipeline ---
    /// Input genomic BED file(s) (.bed, .bed.gz, comma-separated, repeatable, or directory of BEDs)
    #[cfg_attr(feature = "cli", arg(long = "bed", visible_alias = "bed-file"))]
    pub bed_files: Vec<String>,

    /// 2-column manifest file (<name> <bed_path>) for batch-scoring named BEDs in one genotype pass
    #[cfg_attr(feature = "cli", arg(long = "bed-manifest"))]
    pub bed_manifest: Option<PathBuf>,

    /// Split a single multi-category BED file by 1-based label column (e.g. 4) into one annotation per label
    #[cfg_attr(feature = "cli", arg(long = "bed-label-col"))]
    pub bed_label_col: Option<usize>,

    /// Override annotation name when passing a single --bed or --gene-set-file
    #[cfg_attr(feature = "cli", arg(long = "annot-name"))]
    pub annot_name: Option<String>,

    /// Pad BED or gene intervals by +-bp in target coordinates (default: 0)
    #[cfg_attr(feature = "cli", arg(long = "windowsize", default_value_t = 0))]
    pub windowsize: u64,

    /// Do not merge overlapping BED intervals; score overlap counts instead of binary 0/1 (matching make_annot.py)
    #[cfg_attr(feature = "cli", arg(long = "nomerge", default_value_t = false))]
    pub nomerge: bool,

    /// Gene set file (one gene ID per line, matching make_annot.py --gene-set-file)
    #[cfg_attr(feature = "cli", arg(long = "gene-set-file"))]
    pub gene_set_file: Option<PathBuf>,

    /// Gene coordinate table (GENE CHR START END, matching make_annot.py --gene-coord-file)
    #[cfg_attr(feature = "cli", arg(long = "gene-coord-file"))]
    pub gene_coord_file: Option<PathBuf>,

    // --- Genome build & native liftover ---
    /// Input BED genome build: hg19/grch37 (default) or hg38/grch38 (triggers native liftover to hg19)
    #[cfg_attr(feature = "cli", arg(long = "genome-build", default_value = "hg19"))]
    pub genome_build: String,

    /// UCSC .chain or .chain.gz file for liftover (auto-discovered if --genome-build hg38)
    #[cfg_attr(feature = "cli", arg(long = "chain"))]
    pub chain: Option<PathBuf>,

    /// Minimum fraction of bases that must remap during liftover (default: 0.95, matching UCSC liftOver)
    #[cfg_attr(feature = "cli", arg(long = "min-match", default_value_t = 0.95))]
    pub min_match: f64,

    // --- Output format & SNP export options ---
    /// Output format: ldsr (default in BED mode), parquet, tsv, or ldsc (default in legacy mode)
    #[cfg_attr(feature = "cli", arg(long = "out-format"))]
    pub out_format: Option<String>,

    /// Output all kept reference SNPs (overrides default HapMap3 print-snps mask in BED mode)
    #[cfg_attr(feature = "cli", arg(long = "all-snps", default_value_t = false))]
    pub all_snps: bool,

    /// Skip writing annot_ref.parquet in --out-format ldsr
    #[cfg_attr(feature = "cli", arg(long = "no-annot-ref", default_value_t = false))]
    pub no_annot_ref: bool,

    /// Optional decimal rounding for Parquet/ldsR/TSV LD scores (default: full f64 precision for Parquet/ldsR)
    #[cfg_attr(feature = "cli", arg(long = "round-ldscores"))]
    pub round_ldscores: Option<u32>,

    /// Optional pattern to save BED-derived SNP annotations as .annot.gz (replaces "{chr}" or appends "{chr}.annot.gz")
    #[cfg_attr(feature = "cli", arg(long = "save-annot"))]
    pub save_annot: Option<String>,

    /// Optional pattern to save BED-derived SNP annotations as .bannot (replaces "{chr}" or appends "{chr}.bannot")
    #[cfg_attr(feature = "cli", arg(long = "save-bannot"))]
    pub save_bannot: Option<String>,
}

impl Default for L2Args {
    fn default() -> Self {
        Self {
            out: "ldsc".to_string(),
            bfile: None,
            ref_file: None,
            l2: true,
            extract: None,
            keep: None,
            ld_wind_snps: None,
            ld_wind_kb: None,
            ld_wind_cm: None,
            print_snps: None,
            use_ref_print_snps: false,
            annot: None,
            bannot: None,
            thin_annot: false,
            per_allele: false,
            pq_exp: None,
            maf: None,
            chunk_size: 50,
            yes_really: false,
            threads: None,
            f32: false,
            pack_ref: None,
            pack_annot: None,
            chrs: "1-22".to_string(),
            ref_chr: None,
            bfile_chr: None,
            bannot_chr: None,
            annot_chr: None,
            out_chr: None,
            pack_ref_chr: None,
            pack_annot_chr: None,
            bed_files: Vec::new(),
            bed_manifest: None,
            bed_label_col: None,
            annot_name: None,
            windowsize: 0,
            nomerge: false,
            gene_set_file: None,
            gene_coord_file: None,
            genome_build: "hg19".to_string(),
            chain: None,
            min_match: 0.95,
            out_format: None,
            all_snps: false,
            no_annot_ref: false,
            round_ldscores: None,
            save_annot: None,
            save_bannot: None,
        }
    }
}

fn parse_chr_spec(spec: &str) -> Result<Vec<String>> {
    let mut out = Vec::new();
    for part in spec.split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        if let Some((a, b)) = p.split_once('-') {
            let start: u32 = a.trim().parse().with_context(|| format!("Invalid chr range '{}'", p))?;
            let end: u32 = b.trim().parse().with_context(|| format!("Invalid chr range '{}'", p))?;
            if start > end {
                bail!("Invalid descending chr range '{}'", p);
            }
            for c in start..=end {
                out.push(c.to_string());
            }
        } else {
            out.push(p.to_owned());
        }
    }
    if out.is_empty() {
        bail!("Empty --chrs specification");
    }
    Ok(out)
}

fn expand_chr_pattern(pat: &str, chr: &str, default_suffix: &str) -> String {
    if pat.contains("{chr}") {
        pat.replace("{chr}", chr)
    } else {
        format!("{}{}{}", pat, chr, default_suffix)
    }
}

fn mask_to_indices(mask: &[bool]) -> Vec<usize> {
    mask.iter()
        .enumerate()
        .filter_map(|(j, &keep)| if keep { Some(j) } else { None })
        .collect()
}

fn load_plink_for_pack(
    bfile: &str,
    extract: Option<&Path>,
    keep: Option<&Path>,
    maf: Option<f64>,
    print_snps_raw: Option<(&[u8], &Path)>,
    print_snps_path: Option<&Path>,
) -> Result<(plink::BimData, plink::GenotypeMatrix, Option<Vec<bool>>)> {
    let bim_path = PathBuf::from(format!("{}.bim", bfile));
    let fam_path = PathBuf::from(format!("{}.fam", bfile));
    let bed_path = PathBuf::from(format!("{}.bed", bfile));
    let bim = plink::read_bim(&bim_path)?;
    let fam = plink::read_fam(&fam_path)?;
    let m_raw = bim.len();
    let n_raw = fam.iids.len();

    let keep_snps: Option<Vec<usize>> = if let Some(ep) = extract {
        let (set, _) = plink::read_id_set(ep, false)?;
        let indices: Vec<usize> = (0..m_raw)
            .filter(|&i| std::str::from_utf8(bim.snp_bytes(i)).map(|s| set.contains(s)).unwrap_or(false))
            .collect();
        if indices.is_empty() {
            bail!("No SNPs retained after --extract");
        }
        Some(indices)
    } else {
        None
    };

    let keep_indivs: Option<Vec<usize>> = if let Some(kp) = keep {
        let (set, _) = plink::read_id_set(kp, false)?;
        let indices: Vec<usize> = fam
            .iids
            .iter()
            .enumerate()
            .filter_map(|(i, id)| if set.contains(id) { Some(i) } else { None })
            .collect();
        if indices.is_empty() {
            bail!("No individuals retained after --keep");
        }
        Some(indices)
    } else {
        None
    };

    let maf_min = maf.unwrap_or(0.0);
    let geno = plink::read_and_normalize_bed_ex(
        &bed_path,
        m_raw,
        n_raw,
        keep_snps.as_deref(),
        keep_indivs.as_deref(),
        maf_min,
        None,
        true,
    )?;

    let print_mask = if let Some((raw, p)) = print_snps_raw {
        let (mask, _) = plink::match_print_snps_from_raw(raw, p, &bim, &geno)?;
        Some(mask)
    } else if let Some(p) = print_snps_path {
        let (mask, _) = plink::read_print_snps_mask(p, &bim, &geno)?;
        Some(mask)
    } else {
        None
    };

    Ok((bim, geno, print_mask))
}

fn run_pack_ref(args: &L2Args, out_path: &Path) -> Result<()> {
    let t0 = Instant::now();
    let bfile = args
        .bfile
        .as_deref()
        .context("--pack-ref requires --bfile <PREFIX>")?;
    let (bim, geno, print_mask) = load_plink_for_pack(
        bfile,
        args.extract.as_deref(),
        args.keep.as_deref(),
        args.maf,
        None,
        args.print_snps.as_deref(),
    )?;
    let maf_min = args.maf.unwrap_or(0.0);
    let n_bytes = refbin::pack_ref(out_path, &bim, &geno, maf_min, print_mask.as_deref())?;
    let n_print = print_mask
        .as_ref()
        .map(|m| m.iter().filter(|&&b| b).count())
        .unwrap_or(0);
    eprintln!(
        "Packed {} SNPs x {} indivs -> {} ({:.2} MB, baked_print_snps={}, {:.3}s)",
        geno.m,
        geno.n,
        out_path.display(),
        (n_bytes as f64) / 1e6,
        n_print,
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

fn run_pack_ref_chr(args: &L2Args, out_pat: &str) -> Result<()> {
    let t0 = Instant::now();
    let bfile_pat = args
        .bfile_chr
        .as_deref()
        .context("--pack-ref-chr requires --bfile-chr <PATTERN>")?;
    let chrs = parse_chr_spec(&args.chrs)?;
    let ps_raw: Option<(Vec<u8>, PathBuf)> = match &args.print_snps {
        Some(p) => Some((plink::read_print_snps_raw(p)?, p.clone())),
        None => None,
    };
    let maf_min = args.maf.unwrap_or(0.0);
    let mut total_snps = 0usize;
    let mut total_bytes = 0u64;
    for chr in &chrs {
        let bf = expand_chr_pattern(bfile_pat, chr, "");
        let out_p = PathBuf::from(expand_chr_pattern(out_pat, chr, ".ldscref"));
        if let Some(parent) = out_p.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let (bim, geno, print_mask) = load_plink_for_pack(
            &bf,
            args.extract.as_deref(),
            args.keep.as_deref(),
            args.maf,
            ps_raw.as_ref().map(|(b, p)| (b.as_slice(), p.as_path())),
            None,
        )?;
        let nb = refbin::pack_ref(&out_p, &bim, &geno, maf_min, print_mask.as_deref())?;
        total_snps += geno.m;
        total_bytes += nb;
    }
    eprintln!(
        "Packed {} chromosomes ({} SNPs total, {:.2} MB) in {:.3}s",
        chrs.len(),
        total_snps,
        (total_bytes as f64) / 1e6,
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

fn pack_one_annot(
    annot_path: &Path,
    out_path: &Path,
    ref_path: Option<&Path>,
    bfile: Option<&str>,
    thin_annot: bool,
    maf: Option<f64>,
) -> Result<(usize, usize, u64)> {
    let (bim, geno, snp_hash) = if let Some(rp) = ref_path {
        let lr = refbin::load_ref(rp)?;
        (lr.bim, lr.geno, lr.snp_hash)
    } else if let Some(bf) = bfile {
        let (bim, geno, _) = load_plink_for_pack(bf, None, None, maf, None, None)?;
        let kept: Vec<usize> = (0..geno.m).map(|j| geno.kept_snp(j)).collect();
        let h = refbin::compute_snp_hash(&bim, &kept);
        (bim, geno, h)
    } else {
        bail!("--pack-annot requires --ref <FILE.ldscref> or --bfile <PREFIX>");
    };
    let raw = annot::read_annot_raw(annot_path)?;
    let mut a = annot::parse_annot_raw(&raw, annot_path, thin_annot, &bim, &geno, false)?;
    // Ensure xor_next is populated (BinaryAnnotPlan::build / from_words always fills xor_next).
    let hash_to_store = if thin_annot { 0 } else { snp_hash };
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let nb = refbin::pack_annot(out_path, &a, geno.m, hash_to_store)?;
    let na = a.n_annot;
    let m = geno.m;
    // Drop a cleanly
    let _ = &mut a;
    Ok((m, na, nb))
}

fn run_pack_annot(args: &L2Args, out_path: &Path) -> Result<()> {
    let t0 = Instant::now();
    let annot_path = args
        .annot
        .as_deref()
        .context("--pack-annot requires --annot <FILE>")?;
    let (m, na, nb) = pack_one_annot(
        annot_path,
        out_path,
        args.ref_file.as_deref(),
        args.bfile.as_deref(),
        args.thin_annot,
        args.maf,
    )?;
    eprintln!(
        "Packed {} annotations x {} SNPs -> {} ({:.2} MB, {:.3}s)",
        na,
        m,
        out_path.display(),
        (nb as f64) / 1e6,
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

fn run_pack_annot_chr(args: &L2Args, out_pat: &str) -> Result<()> {
    let t0 = Instant::now();
    let annot_pat = args
        .annot_chr
        .as_deref()
        .context("--pack-annot-chr requires --annot-chr <PATTERN>")?;
    let chrs = parse_chr_spec(&args.chrs)?;
    // Parallelize across chromosomes so single-threaded gzip decompression saturates all cores!
    let results: Vec<(usize, usize, u64)> = chrs
        .par_iter()
        .map(|chr| -> Result<(usize, usize, u64)> {
            let ap = PathBuf::from(expand_chr_pattern(annot_pat, chr, ".annot.gz"));
            let op = PathBuf::from(expand_chr_pattern(out_pat, chr, ".bannot"));
            let rp = args
                .ref_chr
                .as_deref()
                .map(|p| PathBuf::from(expand_chr_pattern(p, chr, ".ldscref")));
            let bf = args
                .bfile_chr
                .as_deref()
                .map(|p| expand_chr_pattern(p, chr, ""));
            pack_one_annot(&ap, &op, rp.as_deref(), bf.as_deref(), args.thin_annot, args.maf)
        })
        .collect::<Result<Vec<_>>>()?;
    let tot_m: usize = results.iter().map(|r| r.0).sum();
    let tot_b: u64 = results.iter().map(|r| r.2).sum();
    let na = results.first().map(|r| r.1).unwrap_or(0);
    eprintln!(
        "Packed {} chromosomes ({} annots x {} SNPs, {:.2} MB total) in {:.3}s",
        chrs.len(),
        na,
        tot_m,
        (tot_b as f64) / 1e6,
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

struct ChrJob {
    bfile: Option<String>,
    ref_file: Option<PathBuf>,
    annot: Option<PathBuf>,
    bannot_list: Vec<PathBuf>,
    out: String,
    save_annot: Option<PathBuf>,
    save_bannot: Option<PathBuf>,
}

fn is_bed_mode(args: &L2Args) -> bool {
    !args.bed_files.is_empty() || args.bed_manifest.is_some() || args.gene_set_file.is_some()
}

fn resolve_chain_path(args: &L2Args) -> Result<Option<PathBuf>> {
    if let Some(ref p) = args.chain {
        if !p.exists() {
            bail!("--chain file does not exist: {}", p.display());
        }
        return Ok(Some(p.clone()));
    }
    match args.genome_build.trim().to_ascii_lowercase().as_str() {
        "hg19" | "grch37" | "b37" => Ok(None),
        "hg38" | "grch38" | "b38" => {
            let mut candidates: Vec<PathBuf> = Vec::new();
            if let Ok(env_p) = std::env::var("LDSC_CHAIN_HG38_TO_HG19") {
                if !env_p.trim().is_empty() {
                    candidates.push(PathBuf::from(env_p));
                }
            }
            candidates.push(PathBuf::from("data/liftover/hg38ToHg19.over.chain.gz"));
            if let Ok(exe) = std::env::current_exe() {
                if let Some(root) = exe.parent().and_then(|p| p.parent()).and_then(|p| p.parent()) {
                    candidates.push(root.join("data/liftover/hg38ToHg19.over.chain.gz"));
                }
            }
            candidates.push(PathBuf::from(
                "/projects/arvid/data/sldsc/liftover/hg38ToHg19.over.chain.gz",
            ));
            for c in &candidates {
                if c.exists() {
                    return Ok(Some(c.clone()));
                }
            }
            bail!(
                "--genome-build {} requires a UCSC hg38->hg19 chain file, but none was found.\n\
                 Pass --chain <hg38ToHg19.over.chain.gz> or set LDSC_CHAIN_HG38_TO_HG19.",
                args.genome_build
            );
        }
        other => bail!(
            "Unsupported --genome-build '{}': expected 'hg19'/'grch37' or 'hg38'/'grch38' (or supply --chain)",
            other
        ),
    }
}

fn parse_bannot_arg(s: &str) -> Vec<PathBuf> {
    s.split(',')
        .map(|p| p.trim())
        .filter(|p| !p.is_empty())
        .map(PathBuf::from)
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn run_one_chr(
    job: &ChrJob,
    args: &L2Args,
    n_threads: usize,
    pq_exp: Option<f64>,
    pin_handle: &mut Option<std::thread::JoinHandle<Option<Vec<Vec<usize>>>>>,
    preloaded_print_snps: Option<(&[u8], &Path)>,
    bed_coll: Option<&bed::BedCollection>,
    out_format: outfmt::OutFormat,
    out_target_root: &str,
    genome_writer: &mut Option<outfmt::GenomeWriter>,
    recycle_buf: bool,
    t_proc_start: Instant,
) -> Result<()> {
    let tdbg = std::env::var_os("LDSC_TIMING").is_some();
    let t_chr = Instant::now();

    if job.ref_file.is_some() && (args.extract.is_some() || args.keep.is_some() || args.maf.is_some()) {
        bail!("--extract, --keep, and --maf apply at --pack-ref time, not when reading --ref");
    }
    let n_annot_sources = (job.annot.is_some() as u8)
        + (!job.bannot_list.is_empty() as u8)
        + (bed_coll.is_some() as u8);
    if n_annot_sources > 1 {
        bail!("Cannot combine --annot, --bannot, and --bed/--bed-manifest/--gene-set-file");
    }

    let auto_ref_print = bed_coll.is_some() && !args.all_snps && args.print_snps.is_none();

    let (bim, geno, mut annot_data, print_indices, prog_active, ref_snp_hash) = if let Some(ref ref_path) = job.ref_file {
        // ================= ZERO-COPY `.ldscref` PATH =================
        let t_io = Instant::now();
        let loaded = refbin::load_ref(ref_path)?;
        if tdbg {
            eprintln!("  [ref] mmap {} SNPs x {} indivs in {:.4}s", loaded.geno.m, loaded.geno.n, t_io.elapsed().as_secs_f64());
        }

        // Start progressive text .annot.gz if --annot (not --bannot/--bed) is given with --ref
        let prog = match &job.annot {
            Some(p) if n_threads > 1 && pq_exp.is_none() && std::env::var_os("LDSC_NO_PROG").is_none() => {
                Some(progannot::Progressive::spawn(p.clone(), args.thin_annot, loaded.geno.m))
            }
            _ => None,
        };

        let refbin::LoadedRef {
            bim,
            geno,
            snp_hash,
            default_print_indices,
            ..
        } = loaded;
        let bim = Arc::new(bim);

        let print_indices: Option<Vec<usize>> = if args.use_ref_print_snps {
            let idxs = default_print_indices.with_context(|| {
                format!(
                    "--use-ref-print-snps requested, but {} has no baked print-snps mask (re-pack with --print-snps)",
                    ref_path.display()
                )
            })?;
            Some(idxs.iter().map(|&x| x as usize).collect())
        } else if auto_ref_print {
            default_print_indices.map(|idxs| idxs.iter().map(|&x| x as usize).collect())
        } else if let Some((raw, p)) = preloaded_print_snps {
            let t_ps = Instant::now();
            let (mask, n_read) = plink::match_print_snps_from_raw(raw, p, &bim, &geno)?;
            if tdbg {
                eprintln!("  [ref] print-snps ({} IDs) {:.4}s", n_read, t_ps.elapsed().as_secs_f64());
            }
            Some(mask_to_indices(&mask))
        } else if let Some(ref ps_path) = args.print_snps {
            let t_ps = Instant::now();
            let (mask, n_read) = plink::read_print_snps_mask(ps_path, &bim, &geno)?;
            eprintln!(
                "Read {} SNP IDs from --print-snps {} ({:.3}s)",
                n_read,
                ps_path.display(),
                t_ps.elapsed().as_secs_f64()
            );
            Some(mask_to_indices(&mask))
        } else {
            None
        };

        let mut prog_active: Option<(progannot::Progressive, Vec<String>, usize)> = None;
        let mut annot_raw: Option<Vec<u8>> = None;
        if let Some(p) = prog {
            match p.header() {
                Ok(h) if h.n_annot <= 64 && ldscore::binary_flip_enabled(&geno) => {
                    if let Some(j) = h.prefault {
                        let _ = j.join();
                    }
                    prog_active = Some((p, h.colnames, h.n_annot));
                }
                _ => {
                    p.start(None);
                    match p.finish()? {
                        progannot::Outcome::Raw(raw) => annot_raw = Some(raw),
                        progannot::Outcome::Binary => unreachable!(),
                    }
                }
            }
        }

        let annot_data = if let Some(bc) = bed_coll {
            let t_ov = Instant::now();
            let a = bc.build_chr_annot(&bim, &geno)?;
            if tdbg {
                eprintln!(
                    "  [bed] overlapped {} tracks x {} SNPs ({}) in {:.4}s",
                    a.n_annot,
                    geno.m,
                    if a.binary.is_some() { "binary" } else { "counts" },
                    t_ov.elapsed().as_secs_f64()
                );
            }
            Some(a)
        } else if !job.bannot_list.is_empty() {
            let need_red = !ldscore::binary_flip_enabled(&geno);
            let a = refbin::load_bannot_list(&job.bannot_list, geno.m, Some(snp_hash), need_red)?;
            if tdbg {
                eprintln!(
                    "  [bannot] mmap {} annots ({}) in {:.4}s",
                    a.n_annot,
                    if a.binary.is_some() { "binary" } else { "dense" },
                    t_io.elapsed().as_secs_f64()
                );
            }
            Some(a)
        } else if let Some((ref p, ref colnames, n_annot)) = prog_active {
            let m = geno.m;
            let masks = annot::SyncU64Buf::zeroed(m);
            let xor_next = annot::SyncU64Buf::zeroed(m);
            let keep_map = geno.build_keep_map(bim.len());
            p.start(Some(progannot::StartInfo::new(
                bim.clone(),
                keep_map,
                m,
                masks.clone(),
                xor_next.clone(),
            )));
            Some(annot::AnnotData {
                colnames: colnames.clone(),
                n_annot,
                data: plink::RoSlice::empty(),
                binary: Some(annot::BinaryAnnotPlan::flip_only(masks, xor_next, n_annot)),
                is_all_int: true,
            })
        } else if let Some(ref annot_path) = job.annot {
            let raw = match annot_raw {
                Some(r) => r,
                None => annot::read_annot_raw(annot_path)?,
            };
            let a = annot::parse_annot_raw(&raw, annot_path, args.thin_annot, &bim, &geno, pq_exp.is_some())?;
            Some(a)
        } else {
            None
        };

        (bim, geno, annot_data, print_indices, prog_active, Some(snp_hash))
    } else {
        // ================= CLASSIC PLINK `.bed/.bim/.fam` PATH =================
        let bfile = job
            .bfile
            .as_deref()
            .context("Must specify --bfile, --ref, --bfile-chr, or --ref-chr")?;
        let bim_path = PathBuf::from(format!("{}.bim", bfile));
        let fam_path = PathBuf::from(format!("{}.fam", bfile));
        let bed_path = PathBuf::from(format!("{}.bed", bfile));

        let dosage_prefault = {
            let n_fam = std::fs::read(&fam_path)
                .map(|b| b.split(|&c| c == b'\n').filter(|l| !plink::trim_ascii_whitespace(l).is_empty()).count())
                .unwrap_or(0);
            let bed_len = std::fs::metadata(&bed_path).map(|m| m.len() as usize).unwrap_or(0);
            let bps = (n_fam + 3) / 4;
            if n_threads > 1 && n_fam > 0 && bed_len > 3 && (bed_len - 3) % bps == 0 {
                let m_est = (bed_len - 3) / bps;
                let bytes = if plink::should_use_tern() {
                    m_est * ((n_fam + 511) / 512) * 128
                } else {
                    m_est * ((n_fam + 63) & !63)
                };
                Some(std::thread::spawn(move || plink::BedPrealloc::build(m_est, bytes)))
            } else {
                None
            }
        };

        let prog = match &job.annot {
            Some(p) if n_threads > 1 && pq_exp.is_none() && std::env::var_os("LDSC_NO_PROG").is_none() => {
                let m_est = {
                    let n_fam = std::fs::read(&fam_path)
                        .map(|b| b.split(|&c| c == b'\n').filter(|l| !plink::trim_ascii_whitespace(l).is_empty()).count())
                        .unwrap_or(0);
                    let bed_len = std::fs::metadata(&bed_path).map(|m| m.len() as usize).unwrap_or(0);
                    let bps = (n_fam + 3) / 4;
                    if bps > 0 && bed_len > 3 { (bed_len - 3) / bps } else { 0 }
                };
                Some(progannot::Progressive::spawn(p.clone(), args.thin_annot, m_est))
            }
            _ => None,
        };
        let use_prog = prog.is_some();

        let t_io = Instant::now();
        let (annot_raw_res, plink_res) = rayon::join(
            || -> Result<Option<Vec<u8>>> {
                if use_prog {
                    Ok(None)
                } else if let Some(ref annot_path) = job.annot {
                    Ok(Some(annot::read_annot_raw(annot_path)?))
                } else {
                    Ok(None)
                }
            },
            || -> Result<(plink::BimData, plink::GenotypeMatrix, Option<(Vec<bool>, usize)>)> {
                let t0 = Instant::now();
                let bim = plink::read_bim(&bim_path)?;
                let fam = plink::read_fam(&fam_path)?;
                let m_raw = bim.len();
                let n_raw = fam.iids.len();
                eprintln!(
                    "Read {} SNPs from {} and {} individuals from {} ({:.3}s)",
                    m_raw,
                    bim_path.display(),
                    n_raw,
                    fam_path.display(),
                    t0.elapsed().as_secs_f64()
                );

                let keep_snps: Option<Vec<usize>> = if let Some(ref extract_path) = args.extract {
                    let (set, n_read) = plink::read_id_set(extract_path, false)?;
                    let indices: Vec<usize> = (0..m_raw)
                        .filter(|&i| {
                            std::str::from_utf8(bim.snp_bytes(i))
                                .map(|s| set.contains(s))
                                .unwrap_or(false)
                        })
                        .collect();
                    if indices.is_empty() {
                        bail!("No SNPs retained after --extract");
                    }
                    eprintln!(
                        "Read {} SNPs from {}; {} remain after merge",
                        n_read,
                        extract_path.display(),
                        indices.len()
                    );
                    Some(indices)
                } else {
                    None
                };

                let keep_indivs: Option<Vec<usize>> = if let Some(ref keep_path) = args.keep {
                    let (set, n_read) = plink::read_id_set(keep_path, false)?;
                    let indices: Vec<usize> = fam
                        .iids
                        .iter()
                        .enumerate()
                        .filter_map(|(i, id)| if set.contains(id) { Some(i) } else { None })
                        .collect();
                    if indices.is_empty() {
                        bail!("No individuals retained after --keep");
                    }
                    eprintln!(
                        "Read {} individuals from {}; {} remain after merge",
                        n_read,
                        keep_path.display(),
                        indices.len()
                    );
                    Some(indices)
                } else {
                    None
                };

                let t_bed = Instant::now();
                let maf_min = args.maf.unwrap_or(0.0);
                let geno = plink::read_and_normalize_bed(
                    &bed_path,
                    m_raw,
                    n_raw,
                    keep_snps.as_deref(),
                    keep_indivs.as_deref(),
                    maf_min,
                    dosage_prefault.and_then(|h| h.join().ok()),
                )?;
                eprintln!(
                    "Read & decoded {} kept SNPs x {} individuals from {} ({:.3}s)",
                    geno.m,
                    geno.n,
                    bed_path.display(),
                    t_bed.elapsed().as_secs_f64()
                );

                let print_mask = if let Some((raw, p)) = preloaded_print_snps {
                    let t_ps = Instant::now();
                    let (mask, n_read) = plink::match_print_snps_from_raw(raw, p, &bim, &geno)?;
                    eprintln!(
                        "Matched {} SNP IDs from --print-snps {} ({:.3}s)",
                        n_read,
                        p.display(),
                        t_ps.elapsed().as_secs_f64()
                    );
                    Some((mask, n_read))
                } else if let Some(ref ps_path) = args.print_snps {
                    let t_ps = Instant::now();
                    let (mask, n_read) = plink::read_print_snps_mask(ps_path, &bim, &geno)?;
                    eprintln!(
                        "Read {} SNP IDs from --print-snps {} ({:.3}s)",
                        n_read,
                        ps_path.display(),
                        t_ps.elapsed().as_secs_f64()
                    );
                    Some((mask, n_read))
                } else {
                    None
                };

                Ok((bim, geno, print_mask))
            },
        );

        if tdbg {
            eprintln!("  [main] io joined {:.4}s", t_proc_start.elapsed().as_secs_f64());
        }
        let mut annot_raw = annot_raw_res?;
        let (bim, geno, print_mask_info) = plink_res?;
        let bim = Arc::new(bim);
        let print_indices = print_mask_info.map(|(m, _)| mask_to_indices(&m));

        let mut prog_active: Option<(progannot::Progressive, Vec<String>, usize)> = None;
        if let Some(p) = prog {
            match p.header() {
                Ok(h) if h.n_annot <= 64 && ldscore::binary_flip_enabled(&geno) => {
                    if let Some(j) = h.prefault {
                        let _ = j.join();
                    }
                    prog_active = Some((p, h.colnames, h.n_annot));
                }
                _ => {
                    p.start(None);
                    match p.finish()? {
                        progannot::Outcome::Raw(raw) => annot_raw = Some(raw),
                        progannot::Outcome::Binary => unreachable!(),
                    }
                }
            }
        }

        let t_annot = Instant::now();
        let annot_data = if let Some(bc) = bed_coll {
            let a = bc.build_chr_annot(&bim, &geno)?;
            if tdbg {
                eprintln!(
                    "  [bed] overlapped {} tracks x {} SNPs ({}) in {:.4}s",
                    a.n_annot,
                    geno.m,
                    if a.binary.is_some() { "binary" } else { "counts" },
                    t_annot.elapsed().as_secs_f64()
                );
            }
            Some(a)
        } else if !job.bannot_list.is_empty() {
            let need_red = !ldscore::binary_flip_enabled(&geno);
            Some(refbin::load_bannot_list(&job.bannot_list, geno.m, None, need_red)?)
        } else if let Some((ref p, ref colnames, n_annot)) = prog_active {
            let m = geno.m;
            let masks = annot::SyncU64Buf::zeroed(m);
            let xor_next = annot::SyncU64Buf::zeroed(m);
            let keep_map = geno.build_keep_map(bim.len());
            p.start(Some(progannot::StartInfo::new(
                bim.clone(),
                keep_map,
                m,
                masks.clone(),
                xor_next.clone(),
            )));
            Some(annot::AnnotData {
                colnames: colnames.clone(),
                n_annot,
                data: plink::RoSlice::empty(),
                binary: Some(annot::BinaryAnnotPlan::flip_only(masks, xor_next, n_annot)),
                is_all_int: true,
            })
        } else if let (Some(ref annot_path), Some(ref raw)) = (&job.annot, &annot_raw) {
            let a = annot::parse_annot_raw(
                raw,
                annot_path,
                args.thin_annot,
                &bim,
                &geno,
                pq_exp.is_some(),
            )?;
            eprintln!(
                "Parsed {} annotations ({}) for {} SNPs from {} ({:.3}s; total I/O {:.3}s)",
                a.n_annot,
                if let Some(ref b) = a.binary {
                    if b.n_words == 1 {
                        format!("binary u64, {} reduced", b.n_red)
                    } else {
                        format!("binary {}x u64", b.n_words)
                    }
                } else {
                    "dense f64".to_owned()
                },
                geno.m,
                annot_path.display(),
                t_annot.elapsed().as_secs_f64(),
                t_io.elapsed().as_secs_f64()
            );
            Some(a)
        } else {
            None
        };

        (bim, geno, annot_data, print_indices, prog_active, None)
    };

    let mut prog_active = prog_active;

    // Optional export of BED-derived SNP annotations (.annot.gz / .bannot) before any pq_exp scaling
    if let (Some(ref p), Some(ref a)) = (&job.save_annot, &annot_data) {
        outfmt::write_annot_gz(p, &bim, &geno, a, args.thin_annot)?;
    }
    if let (Some(ref p), Some(ref a)) = (&job.save_bannot, &annot_data) {
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let hash = ref_snp_hash.unwrap_or_else(|| {
            let kept: Vec<usize> = (0..geno.m).map(|j| geno.kept_snp(j)).collect();
            refbin::compute_snp_hash(&bim, &kept)
        });
        refbin::pack_annot(p, a, geno.m, hash)?;
    }

    let scale_suffix = format_scale_suffix(args.per_allele, pq_exp);
    if let Some(exp) = pq_exp {
        annot::apply_pq_exp(&mut annot_data, &geno.maf, exp);
    }

    let (coords, max_dist): (std::borrow::Cow<'_, [f64]>, f64) = if let Some(w) = args.ld_wind_snps {
        (std::borrow::Cow::Owned((0..geno.m).map(|i| i as f64).collect()), w as f64)
    } else if let Some(w_kb) = args.ld_wind_kb {
        (bim.bp_kept(&geno), w_kb * 1000.0)
    } else {
        let w_cm = args.ld_wind_cm.unwrap_or(1.0);
        (bim.cm_kept(&geno), w_cm)
    };

    let block_left = ldscore::get_block_lefts(&coords, max_dist);
    if !block_left.is_empty() && block_left[block_left.len() - 1] == 0 && !args.yes_really {
        bail!(
            "Do you really want to compute whole-chromosome LD Score? If so, set --yes-really"
        );
    }

    // Apply thread pinning once (on first chromosome in multi-chr mode).
    if let Some(h) = pin_handle.take() {
        if let Ok(Some(cpus)) = h.join() {
            rayon::broadcast(|ctx| {
                if let Some(c) = cpus.get(ctx.index()) {
                    affinity::pin_current(c);
                }
            });
        }
    }
    if tdbg {
        eprintln!("  [main] pre-ld {:.4}s", t_chr.elapsed().as_secs_f64());
    }

    let t_ld = Instant::now();
    let mut score_res = ldscore::compute_ld_scores(
        &geno,
        &block_left,
        args.chunk_size,
        annot_data.as_ref(),
        prog_active.as_ref().map(|(p, _, _)| (&*p.watermark, &*p.aborted)),
        print_indices.as_deref(),
    );
    if let Some((p, _, _)) = prog_active.take() {
        match p.finish()? {
            progannot::Outcome::Binary => {
                eprintln!(
                    "Parsed {} binary annotations progressively from {} (overlapped with LD)",
                    annot_data.as_ref().map(|a| a.n_annot).unwrap_or(0),
                    job.annot.as_ref().unwrap().display()
                );
            }
            progannot::Outcome::Raw(raw) => {
                let a = annot::parse_annot_raw(
                    &raw,
                    job.annot.as_ref().unwrap(),
                    args.thin_annot,
                    &bim,
                    &geno,
                    false,
                )?;
                annot_data = Some(a);
                score_res = ldscore::compute_ld_scores(
                    &geno,
                    &block_left,
                    args.chunk_size,
                    annot_data.as_ref(),
                    None,
                    print_indices.as_deref(),
                );
            }
        }
    }
    eprintln!(
        "Estimated LD scores (threads={}, engine={}, mode={}) in {:.3}s",
        rayon::current_num_threads(),
        if geno.use_tern {
            "ternary-popcnt-f64"
        } else if vnni::has_avx512_vnni() {
            "vnni-f64"
        } else {
            "scalar-f64"
        },
        if score_res.compact { "sparse-target" } else { "full" },
        t_ld.elapsed().as_secs_f64()
    );

    if let Ok(p) = std::env::var("LDSC_DUMP_RAW") {
        use std::io::Write;
        let mut f = std::io::BufWriter::new(std::fs::File::create(p)?);
        for v in score_res.scores.iter() {
            writeln!(f, "{:e}", v)?;
        }
    }

    let t_out = Instant::now();
    if genome_writer.is_none() {
        let colnames: Vec<String> = match annot_data.as_ref() {
            Some(a) => {
                if scale_suffix.is_empty() {
                    a.colnames.clone()
                } else {
                    a.colnames
                        .iter()
                        .map(|c| format!("{}{}", c, scale_suffix))
                        .collect()
                }
            }
            None => vec![format!("L2{}", scale_suffix)],
        };
        let is_int = annot_data.as_ref().map(|a| a.is_all_int).unwrap_or(true);
        *genome_writer = Some(outfmt::GenomeWriter::new(
            out_format,
            out_target_root,
            colnames,
            is_int,
            !args.no_annot_ref,
            args.round_ldscores,
            &scale_suffix,
        )?);
    }
    let gw = genome_writer.as_mut().unwrap();
    let n_printed = gw.write_chromosome(
        &job.out,
        &bim,
        &geno,
        annot_data.as_ref(),
        &score_res.scores,
        score_res.compact,
        print_indices.as_deref(),
    )?;
    if recycle_buf {
        score_res.scores.recycle();
    }
    if out_format == outfmt::OutFormat::Ldsc {
        eprintln!(
            "Wrote LD scores for {} SNPs to {}.l2.ldscore.gz ({:.3}s)",
            n_printed,
            job.out,
            t_out.elapsed().as_secs_f64()
        );
    } else if tdbg {
        eprintln!(
            "  [out] streamed {} SNPs ({}) in {:.4}s",
            n_printed,
            out_format.as_str(),
            t_out.elapsed().as_secs_f64()
        );
    }
    Ok(())
}

fn validate_args(args: &L2Args) -> Result<Option<f64>> {
    if matches!(args.threads, Some(0)) {
        bail!("--threads must be >= 1");
    }
    if args.chunk_size == 0 {
        bail!("--chunk-size must be >= 1");
    }
    if (args.annot.is_some()
        || args.bannot.is_some()
        || args.annot_chr.is_some()
        || args.bannot_chr.is_some()
        || is_bed_mode(args))
        && args.extract.is_some()
    {
        bail!("--annot/--bannot/--bed and --extract are incompatible (matching ldsc.py)");
    }
    if args.per_allele && args.pq_exp.is_some() {
        bail!("Cannot set both --per-allele and --pq-exp");
    }
    if let Some(e) = args.pq_exp {
        if !e.is_finite() {
            bail!("--pq-exp must be finite");
        }
    }
    if let Some(m) = args.maf {
        if !m.is_finite() {
            bail!("--maf must be finite");
        }
    }
    if !args.min_match.is_finite() || args.min_match <= 0.0 || args.min_match > 1.0 {
        bail!("--min-match must be finite in (0, 1]");
    }
    if args.gene_set_file.is_some() && args.gene_coord_file.is_none() {
        bail!("--gene-set-file requires --gene-coord-file <PATH>");
    }
    if args.gene_set_file.is_some()
        && (!args.bed_files.is_empty() || args.bed_manifest.is_some())
    {
        bail!("Cannot combine --gene-set-file with --bed / --bed-manifest");
    }
    let wind_count = args.ld_wind_snps.is_some() as u8
        + args.ld_wind_kb.is_some() as u8
        + args.ld_wind_cm.is_some() as u8;
    if is_bed_mode(args) {
        if wind_count > 1 {
            bail!("Specify at most one --ld-wind-* option");
        }
    } else if wind_count != 1 {
        bail!("Must specify exactly one --ld-wind-* option");
    }
    if let Some(0) = args.ld_wind_snps {
        bail!("--ld-wind-snps must be >= 1");
    }
    if let Some(w) = args.ld_wind_kb {
        if !w.is_finite() || w <= 0.0 {
            bail!("--ld-wind-kb must be finite and > 0");
        }
    }
    if let Some(w) = args.ld_wind_cm {
        if !w.is_finite() || w <= 0.0 {
            bail!("--ld-wind-cm must be finite and > 0");
        }
    }
    Ok(if args.per_allele { Some(1.0) } else { args.pq_exp })
}

fn format_scale_suffix(per_allele: bool, pq_exp: Option<f64>) -> String {
    match pq_exp {
        None => String::new(),
        Some(_) if per_allele => "_S1".to_owned(),
        Some(exp) if exp.fract() == 0.0 && exp.abs() < 1e15 => format!("_S{:.1}", exp),
        Some(exp) => format!("_S{}", exp),
    }
}

fn format_ld_window(args: &L2Args) -> String {
    if let Some(w) = args.ld_wind_snps {
        format!("{} snps", w)
    } else if let Some(w) = args.ld_wind_kb {
        format!("{} kb", w)
    } else {
        format!("{} cM", args.ld_wind_cm.unwrap_or(1.0))
    }
}

pub fn run_l2(args: L2Args) -> Result<()> {
    let t_total = Instant::now();

    let n_threads = match args.threads {
        Some(0) => bail!("--threads must be >= 1"),
        Some(t) => t,
        None => std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1),
    };
    let mut pin_plan_handle = if n_threads > 1 {
        Some(std::thread::spawn(move || affinity::plan(n_threads)))
    } else {
        None
    };
    let _ = rayon::ThreadPoolBuilder::new().num_threads(n_threads).build_global();

    let tdbg = std::env::var_os("LDSC_TIMING").is_some();
    if tdbg {
        eprintln!("  [main] pool ready {:.4}s", t_total.elapsed().as_secs_f64());
    }

    // Dispatch packing modes first (they don't require --ld-wind-*).
    if let Some(ref out_p) = args.pack_ref {
        return run_pack_ref(&args, out_p);
    }
    if let Some(ref out_pat) = args.pack_ref_chr {
        return run_pack_ref_chr(&args, out_pat);
    }
    if let Some(ref out_p) = args.pack_annot {
        return run_pack_annot(&args, out_p);
    }
    if let Some(ref out_pat) = args.pack_annot_chr {
        return run_pack_annot_chr(&args, out_pat);
    }

    let pq_exp = validate_args(&args)?;
    let bed_mode = is_bed_mode(&args);
    let out_format = match args.out_format.as_deref() {
        Some(f) => outfmt::OutFormat::parse(f)?,
        None if bed_mode => outfmt::OutFormat::Ldsr,
        None => outfmt::OutFormat::Ldsc,
    };

    // Load BED / Gene-set collection (+ optional native UCSC chain liftover) once across all chromosomes
    let bed_coll: Option<bed::BedCollection> = if bed_mode {
        let t_bed = Instant::now();
        let chain_path = resolve_chain_path(&args)?;
        let chain_map = match chain_path {
            Some(ref cp) => {
                let tc = Instant::now();
                let cm = liftover::ChainMap::from_file(cp)?;
                eprintln!(
                    "Loaded liftover chain {} ({} chains, {} blocks) in {:.3}s",
                    cp.display(),
                    cm.n_chains,
                    cm.n_blocks,
                    tc.elapsed().as_secs_f64()
                );
                Some(cm)
            }
            None => None,
        };
        let coll = if let Some(ref gsf) = args.gene_set_file {
            let gcf = args.gene_coord_file.as_ref().unwrap();
            bed::load_gene_set_collection(
                gsf,
                gcf,
                args.annot_name.as_deref(),
                chain_map.as_ref(),
                args.min_match,
                args.windowsize,
                args.nomerge,
            )?
        } else {
            let specs = bed::resolve_bed_specs(
                &args.bed_files,
                args.bed_manifest.as_deref(),
                args.annot_name.as_deref(),
            )?;
            bed::load_bed_collection(
                &specs,
                args.bed_label_col,
                chain_map.as_ref(),
                args.min_match,
                args.windowsize,
                args.nomerge,
            )?
        };
        let tot_raw: usize = coll.tracks.iter().map(|t| t.n_raw_intervals).sum();
        let tot_final: usize = coll.tracks.iter().map(|t| t.n_final_intervals).sum();
        if let Some(st) = coll.aggregate_lift_stats() {
            let pct = if st.input > 0 {
                100.0 * (st.lifted as f64) / (st.input as f64)
            } else {
                0.0
            };
            eprintln!(
                "Prepared {} BED track(s) (build={}, liftover {}/{} [{:.2}%] lifted, unmapped: chr={} del={} partial={} split={}, final={} intervals, windowsize={}bp, nomerge={}) in {:.3}s",
                coll.n_annot(),
                args.genome_build,
                st.lifted,
                st.input,
                pct,
                st.unmapped_chr,
                st.unmapped_deleted,
                st.unmapped_partial,
                st.unmapped_split,
                tot_final,
                args.windowsize,
                args.nomerge,
                t_bed.elapsed().as_secs_f64()
            );
        } else {
            eprintln!(
                "Prepared {} BED track(s) (build={}, {} raw -> {} {} intervals, windowsize={}bp) in {:.3}s",
                coll.n_annot(),
                args.genome_build,
                tot_raw,
                tot_final,
                if args.nomerge { "unmerged" } else { "merged" },
                args.windowsize,
                t_bed.elapsed().as_secs_f64()
            );
        }
        Some(coll)
    } else {
        None
    };

    let mut genome_writer: Option<outfmt::GenomeWriter> = None;

    // Multi-chromosome single-process mode (`--ref-chr` or `--bfile-chr`)
    if args.ref_chr.is_some() || args.bfile_chr.is_some() {
        let chrs = parse_chr_spec(&args.chrs)?;
        let out_pat = args
            .out_chr
            .as_deref()
            .unwrap_or(&args.out);
        let preloaded_ps: Option<(Vec<u8>, PathBuf)> = if !args.use_ref_print_snps {
            match &args.print_snps {
                Some(p) => Some((plink::read_print_snps_raw(p)?, p.clone())),
                None => None,
            }
        } else {
            None
        };
        let bannot_pats: Vec<&str> = args
            .bannot_chr
            .as_deref()
            .map(|s| s.split(',').map(|x| x.trim()).filter(|x| !x.is_empty()).collect())
            .unwrap_or_default();

        for chr in &chrs {
            let job = ChrJob {
                bfile: args.bfile_chr.as_deref().map(|p| expand_chr_pattern(p, chr, "")),
                ref_file: args
                    .ref_chr
                    .as_deref()
                    .map(|p| PathBuf::from(expand_chr_pattern(p, chr, ".ldscref"))),
                annot: args
                    .annot_chr
                    .as_deref()
                    .map(|p| PathBuf::from(expand_chr_pattern(p, chr, ".annot.gz"))),
                bannot_list: bannot_pats
                    .iter()
                    .map(|p| PathBuf::from(expand_chr_pattern(p, chr, ".bannot")))
                    .collect(),
                out: expand_chr_pattern(out_pat, chr, ""),
                save_annot: args
                    .save_annot
                    .as_deref()
                    .map(|p| PathBuf::from(expand_chr_pattern(p, chr, ".annot.gz"))),
                save_bannot: args
                    .save_bannot
                    .as_deref()
                    .map(|p| PathBuf::from(expand_chr_pattern(p, chr, ".bannot"))),
            };
            run_one_chr(
                &job,
                &args,
                n_threads,
                pq_exp,
                &mut pin_plan_handle,
                preloaded_ps.as_ref().map(|(b, p)| (b.as_slice(), p.as_path())),
                bed_coll.as_ref(),
                out_format,
                &args.out,
                &mut genome_writer,
                true,
                t_total,
            )?;
        }
        if let Some(gw) = genome_writer.take() {
            let total_printed = gw.total_printed;
            let n_annot = gw.n_annot;
            let meta = outfmt::RunMetadata {
                genome_build: args.genome_build.clone(),
                ld_window: format_ld_window(&args),
                n_chrs: chrs.len(),
                lift_stats: bed_coll.as_ref().and_then(|b| b.aggregate_lift_stats()),
                round_decimals: args.round_ldscores,
            };
            gw.finish(&meta)?;
            if out_format != outfmt::OutFormat::Ldsc {
                eprintln!(
                    "Wrote {} ({} annotations x {} SNPs across {} chrs) -> {}",
                    out_format.as_str(),
                    n_annot,
                    total_printed,
                    chrs.len(),
                    args.out
                );
            }
        }
        eprintln!(
            "Total multi-chr ({} chrs) time: {:.3}s",
            chrs.len(),
            t_total.elapsed().as_secs_f64()
        );
        return Ok(());
    }

    // Single-chromosome mode
    let job = ChrJob {
        bfile: args.bfile.clone(),
        ref_file: args.ref_file.clone(),
        annot: args.annot.clone(),
        bannot_list: args
            .bannot
            .as_deref()
            .map(parse_bannot_arg)
            .unwrap_or_default(),
        out: args.out.clone(),
        save_annot: args.save_annot.as_deref().map(PathBuf::from),
        save_bannot: args.save_bannot.as_deref().map(PathBuf::from),
    };
    run_one_chr(
        &job,
        &args,
        n_threads,
        pq_exp,
        &mut pin_plan_handle,
        None,
        bed_coll.as_ref(),
        out_format,
        &args.out,
        &mut genome_writer,
        false,
        t_total,
    )?;
    if let Some(gw) = genome_writer.take() {
        let total_printed = gw.total_printed;
        let n_annot = gw.n_annot;
        let meta = outfmt::RunMetadata {
            genome_build: args.genome_build.clone(),
            ld_window: format_ld_window(&args),
            n_chrs: 1,
            lift_stats: bed_coll.as_ref().and_then(|b| b.aggregate_lift_stats()),
            round_decimals: args.round_ldscores,
        };
        gw.finish(&meta)?;
        if out_format != outfmt::OutFormat::Ldsc {
            eprintln!(
                "Wrote {} ({} annotations x {} SNPs) -> {}",
                out_format.as_str(),
                n_annot,
                total_printed,
                args.out
            );
        }
    }
    eprintln!("Total time: {:.3}s", t_total.elapsed().as_secs_f64());
    Ok(())
}

#[cfg(all(test, feature = "cli"))]
mod tests {
    use clap::Parser;
    #[derive(Parser)]
    struct TestCli {
        #[command(flatten)]
        args: L2Args,
    }
    use super::*;

    #[test]
    fn test_cli_validation_and_pq_exp() {
        // Negative --pq-exp must parse without requiring `--pq-exp=-0.5`.
        let a = TestCli::try_parse_from(["ldsc-rs", "--bfile", "x", "--ld-wind-cm", "1", "--pq-exp", "-0.5"]).unwrap();
        assert_eq!(validate_args(&a.args).unwrap(), Some(-0.5));
        assert_eq!(format_scale_suffix(false, Some(-0.5)), "_S-0.5");

        // Header suffix parity with Python ldsc.py (--per-allele -> _S1, --pq-exp 1 -> _S1.0, --pq-exp 0 -> _S0.0).
        assert_eq!(format_scale_suffix(true, Some(1.0)), "_S1");
        assert_eq!(format_scale_suffix(false, Some(1.0)), "_S1.0");
        assert_eq!(format_scale_suffix(false, Some(0.0)), "_S0.0");
        assert_eq!(format_scale_suffix(false, Some(0.25)), "_S0.25");

        // Invalid windows, chunk-size, and non-finite args must be rejected.
        for bad in [
            vec!["ldsc-rs", "--bfile", "x", "--ld-wind-cm=-1"],
            vec!["ldsc-rs", "--bfile", "x", "--ld-wind-cm", "0"],
            vec!["ldsc-rs", "--bfile", "x", "--ld-wind-cm", "NaN"],
            vec!["ldsc-rs", "--bfile", "x", "--ld-wind-cm", "inf"],
            vec!["ldsc-rs", "--bfile", "x", "--ld-wind-kb=-1"],
            vec!["ldsc-rs", "--bfile", "x", "--ld-wind-kb", "0"],
            vec!["ldsc-rs", "--bfile", "x", "--ld-wind-snps", "0"],
            vec!["ldsc-rs", "--bfile", "x", "--ld-wind-cm", "1", "--chunk-size", "0"],
            vec!["ldsc-rs", "--bfile", "x", "--ld-wind-cm", "1", "--maf", "NaN"],
            vec!["ldsc-rs", "--bfile", "x", "--ld-wind-cm", "1", "--pq-exp", "NaN"],
            vec!["ldsc-rs", "--bfile", "x", "--ld-wind-cm", "1", "--pq-exp", "inf"],
            vec!["ldsc-rs", "--bed", "a.bed", "--min-match", "0"],
            vec!["ldsc-rs", "--bed", "a.bed", "--min-match", "1.5"],
            vec!["ldsc-rs", "--gene-set-file", "g.txt"],
        ] {
            let parsed = TestCli::try_parse_from(&bad).unwrap_or_else(|e| panic!("parse failed for {:?}: {}", bad, e));
            assert!(validate_args(&parsed.args).is_err(), "expected error for {:?}", bad);
        }

        // BED mode defaults LD window to 1 cM without needing explicit --ld-wind-cm.
        let b = TestCli::try_parse_from(["ldsc-rs", "--bed", "a.bed", "--ref-chr", "r.{chr}.ldscref", "--out", "o"]).unwrap();
        assert!(is_bed_mode(&b.args));
        assert!(validate_args(&b.args).is_ok());
        assert_eq!(format_ld_window(&b.args), "1 cM");
    }
}
