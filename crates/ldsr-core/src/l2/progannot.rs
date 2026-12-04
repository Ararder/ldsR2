//! Progressive `.annot[.gz]` loading: a helper thread inflates and parses the annotation file
//! while `.bim`/`.bed` load and the LD kernels already run. Binary annotation bitmasks are
//! published in SNP order behind an atomic watermark; LD work items only start once every SNP
//! they touch has its final mask (see `ldscore::run_slabs`). Any non-binary value or parse error
//! is reported back so the caller can fall back to (or fail like) the classic path.

use crate::l2::annot::SyncU64Buf;
use crate::l2::plink::{split_ascii_ws, trim_ascii_whitespace, BimData};
use anyhow::{bail, Context, Result};
use std::io::Read;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender, TryRecvError};
use std::sync::Arc;
use std::thread::JoinHandle;

/// Binary annotation mask of a `0/1` field block "a0 a1 ... a(n-1)" with single-byte separators
/// (tab or space), `region.len() == 2n - 1`. Returns None if the block isn't of that exact form.
#[inline]
fn bin_mask_fast(region: &[u8], n: usize) -> Option<u64> {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512bw") && std::arch::is_x86_feature_detected!("bmi2") {
            return unsafe { bin_mask_avx512(region, n) };
        }
    }
    let mut mask = 0u64;
    for c in 0..n {
        let b = region[2 * c];
        if b == b'1' {
            mask |= 1u64 << c;
        } else if b != b'0' {
            return None;
        }
        if c + 1 < n {
            let sep = region[2 * c + 1];
            if sep != b'\t' && sep != b' ' {
                return None;
            }
        }
    }
    Some(mask)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,bmi2")]
unsafe fn bin_mask_avx512(region: &[u8], n: usize) -> Option<u64> {
    use std::arch::x86_64::*;
    let len = region.len();
    let mut mask = 0u64;
    let mut s = 0usize;
    let mut blk = 0usize;
    while s < len {
        let valid = (len - s).min(64);
        let k: u64 = if valid == 64 { u64::MAX } else { (1u64 << valid) - 1 };
        let v = _mm512_maskz_loadu_epi8(k, region.as_ptr().add(s) as *const i8);
        let one = _mm512_cmpeq_epi8_mask(v, _mm512_set1_epi8(b'1' as i8)) & k;
        let zero = _mm512_cmpeq_epi8_mask(v, _mm512_set1_epi8(b'0' as i8)) & k;
        let sep = (_mm512_cmpeq_epi8_mask(v, _mm512_set1_epi8(b'\t' as i8))
            | _mm512_cmpeq_epi8_mask(v, _mm512_set1_epi8(b' ' as i8)))
            & k;
        let n_even = n.saturating_sub(32 * blk).min(32);
        let n_odd = (n - 1).saturating_sub(32 * blk).min(32);
        let low = |c: usize| if c >= 64 { u64::MAX } else { (1u64 << c) - 1 };
        let ev = _pext_u64(one | zero, 0x5555_5555_5555_5555);
        let od = _pext_u64(sep, 0xAAAA_AAAA_AAAA_AAAA);
        if ev & low(n_even) != low(n_even) || od & low(n_odd) != low(n_odd) {
            return None;
        }
        mask |= (_pext_u64(one, 0x5555_5555_5555_5555) & low(n_even)) << (32 * blk);
        s += 64;
        blk += 1;
    }
    Some(mask)
}

pub struct Header {
    pub colnames: Vec<String>,
    pub n_annot: usize,
    /// Background population of the zeroed (m_est x n_annot) LD score buffer.
    pub prefault: Option<JoinHandle<()>>,
}

pub struct StartInfo {
    pub bim: Arc<BimData>,
    /// raw .bim row -> kept index (u32::MAX if dropped)
    pub keep_map: Vec<u32>,
    pub m: usize,
    masks: SyncU64Buf,
    xor_next: SyncU64Buf,
}

impl StartInfo {
    pub fn new(bim: Arc<BimData>, keep_map: Vec<u32>, m: usize, masks: SyncU64Buf, xor_next: SyncU64Buf) -> Self {
        Self { bim, keep_map, m, masks, xor_next }
    }
}

pub enum Outcome {
    /// All values binary; masks/xor_next fully written.
    Binary,
    /// Non-binary values present (or parse not requested): full raw text for the classic path.
    Raw(Vec<u8>),
}

pub struct Progressive {
    header_rx: Receiver<Result<Header>>,
    start_tx: Sender<Option<StartInfo>>,
    join: Option<JoinHandle<Result<Outcome>>>,
    pub watermark: Arc<AtomicUsize>,
    pub aborted: Arc<AtomicBool>,
    cancel: Arc<AtomicBool>,
}

impl Drop for Progressive {
    fn drop(&mut self) {
        if let Some(h) = self.join.take() {
            self.cancel.store(true, Ordering::Release);
            let _ = self.start_tx.send(None);
            let _ = h.join();
        }
    }
}

/// Releases the watermark (and marks aborted unless completed cleanly) however the helper exits,
/// so LD workers never hang or waste work on failed/non-binary inputs.
struct Release {
    wm: Arc<AtomicUsize>,
    aborted: Arc<AtomicBool>,
    completed: bool,
}

impl Drop for Release {
    fn drop(&mut self) {
        if !self.completed {
            self.aborted.store(true, Ordering::Release);
            self.wm.store(usize::MAX, Ordering::Release);
        }
    }
}

impl Progressive {
    pub fn spawn(path: PathBuf, thin_annot: bool, m_est: usize) -> Self {
        let (header_tx, header_rx) = channel();
        let (start_tx, start_rx) = channel();
        let watermark = Arc::new(AtomicUsize::new(0));
        let aborted = Arc::new(AtomicBool::new(false));
        let cancel = Arc::new(AtomicBool::new(false));
        let wm = watermark.clone();
        let ab = aborted.clone();
        let cn = cancel.clone();
        let join = std::thread::spawn(move || {
            let mut rel = Release { wm: wm.clone(), aborted: ab.clone(), completed: false };
            helper(path, thin_annot, m_est, header_tx, start_rx, wm, ab, cn, &mut rel)
        });
        Self { header_rx, start_tx, join: Some(join), watermark, aborted, cancel }
    }

    pub fn header(&self) -> Result<Header> {
        self.header_rx.recv().unwrap_or_else(|_| Err(anyhow::anyhow!("annotation reader thread failed")))
    }

    pub fn start(&self, info: Option<StartInfo>) {
        let _ = self.start_tx.send(info);
    }

    pub fn finish(mut self) -> Result<Outcome> {
        match self.join.take().unwrap().join() {
            Ok(r) => r,
            Err(_) => bail!("annotation reader thread panicked"),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn helper(
    path: PathBuf,
    thin_annot: bool,
    m_est: usize,
    header_tx: Sender<Result<Header>>,
    start_rx: Receiver<Option<StartInfo>>,
    wm: Arc<AtomicUsize>,
    aborted: Arc<AtomicBool>,
    cancel: Arc<AtomicBool>,
    rel: &mut Release,
) -> Result<Outcome> {
    let file = std::fs::File::open(&path).with_context(|| format!("Failed to open {}", path.display()))?;
    let is_gz = path.to_str().map(|s| s.ends_with(".gz")).unwrap_or(false);
    let mut reader: Box<dyn Read> = if is_gz {
        Box::new(flate2::read::MultiGzDecoder::new(std::io::BufReader::with_capacity(1 << 20, file)))
    } else {
        Box::new(file)
    };
    const CHUNK: usize = 1 << 20;
    let mut raw: Vec<u8> = Vec::with_capacity(32 << 20);
    let mut eof = false;

    // State
    let mut header_done = false;
    let mut skip_cols = 0usize;
    let mut snp_col_idx: Option<usize> = None;
    let mut n_annot = 0usize;
    let mut start: Option<Option<StartInfo>> = None;
    let mut pos = 0usize; // next unparsed line start
    let mut row = 0usize;
    let mut k = 0usize; // kept rows written
    let mut nonbinary = false;
    let mut header_err = false;

    loop {
        if cancel.load(Ordering::Acquire) {
            return Ok(Outcome::Raw(Vec::new()));
        }
        if !eof {
            let len = raw.len();
            raw.resize(len + CHUNK, 0);
            let mut got = 0usize;
            while got < CHUNK {
                let n = reader.read(&mut raw[len + got..len + CHUNK])?;
                if n == 0 {
                    eof = true;
                    break;
                }
                got += n;
            }
            raw.truncate(len + got);
        }

        if !header_done {
            if let Some(e) = raw.iter().position(|&b| b == b'\n').or(if eof { Some(raw.len()) } else { None }) {
                header_done = true;
                pos = (e + 1).min(raw.len());
                let toks: Vec<String> = split_ascii_ws(trim_ascii_whitespace(&raw[..e]))
                    .map(|b| String::from_utf8_lossy(b).into_owned())
                    .collect();
                let res = if thin_annot {
                    skip_cols = 0;
                    Ok(toks.clone())
                } else if toks.len() < 5 {
                    Err(anyhow::anyhow!("bad header"))
                } else {
                    skip_cols = 4;
                    snp_col_idx = Some(toks[..4].iter().position(|c| c == "SNP").unwrap_or(2));
                    Ok(toks[4..].to_vec())
                };
                match res {
                    Ok(cols) if !cols.is_empty() => {
                        n_annot = cols.len();
                        let prefault = if n_annot <= 64 && m_est > 0 {
                            let bytes = m_est * n_annot * 8;
                            Some(std::thread::spawn(move || {
                                crate::l2::ldscore::offer_prezeroed(crate::l2::plink::AlignedBuf::prefault_anon(bytes))
                            }))
                        } else {
                            None
                        };
                        let _ = header_tx.send(Ok(Header { colnames: cols, n_annot, prefault }));
                    }
                    _ => {
                        header_err = true;
                        let _ = header_tx.send(Err(anyhow::anyhow!("bad annotation header")));
                    }
                }
            }
        }

        if header_done && start.is_none() {
            match if eof { start_rx.recv().map_err(|_| TryRecvError::Disconnected) } else { start_rx.try_recv() } {
                Ok(s) => start = Some(s),
                Err(TryRecvError::Empty) => {}
                Err(TryRecvError::Disconnected) => start = Some(None),
            }
        }

        // Parse complete lines if parsing was requested.
        if let Some(Some(ref info)) = start {
            if !nonbinary && !header_err {
                let limit = if eof { raw.len() } else { raw[..].iter().rposition(|&b| b == b'\n').map(|p| p + 1).unwrap_or(0) };
                let m_raw = info.bim.len();
                let region_len = 2 * n_annot - 1;
                while pos < limit {
                    // Fast path: metadata tokens with single separators, then an exact 0/1 block + '\n'.
                    {
                        let mut p = pos;
                        let mut ok = row < m_raw && !matches!(raw[p], b'\t' | b' ' | b'\n' | b'\r');
                        let mut snp_ok = true;
                        if ok {
                            for col in 0..skip_cols {
                                let st = p;
                                while p < limit && !matches!(raw[p], b'\t' | b' ' | b'\n' | b'\r') {
                                    p += 1;
                                }
                                if p >= limit || raw[p] == b'\n' || raw[p] == b'\r' || p == st {
                                    ok = false;
                                    break;
                                }
                                if Some(col) == snp_col_idx && &raw[st..p] != info.bim.snp_bytes(row) {
                                    snp_ok = false;
                                }
                                p += 1;
                            }
                        }
                        if ok && snp_ok && p + region_len < limit && raw[p + region_len] == b'\n' {
                            if let Some(mask) = bin_mask_fast(&raw[p..p + region_len], n_annot) {
                                pos = p + region_len + 1;
                                let dst = info.keep_map[row];
                                row += 1;
                                if dst != u32::MAX {
                                    unsafe {
                                        info.masks.write_unchecked(k, mask);
                                        if k > 0 {
                                            info.xor_next.write_unchecked(k - 1, info.masks.read_unchecked(k - 1) ^ mask);
                                        }
                                    }
                                    k += 1;
                                    if k & 1023 == 0 {
                                        wm.store(k, Ordering::Release);
                                    }
                                }
                                continue;
                            }
                        }
                    }
                    let rel_end = raw[pos..limit].iter().position(|&b| b == b'\n').unwrap_or(limit - pos);
                    let line = trim_ascii_whitespace(&raw[pos..pos + rel_end]);
                    pos += rel_end + 1;
                    if line.is_empty() {
                        continue;
                    }
                    if row >= m_raw {
                        bail!("Annotation file {} has more rows than .bim ({})", path.display(), m_raw);
                    }
                    let mut fields = split_ascii_ws(line);
                    if let Some(s_idx) = snp_col_idx {
                        for col in 0..skip_cols {
                            let tok = fields.next().with_context(|| format!("Missing metadata column {} on annot line {}", col, row + 2))?;
                            if col == s_idx && tok != info.bim.snp_bytes(row) {
                                bail!(
                                    "The .annot file must contain the same SNPs in the same order as the .bim file (mismatch at row {}: '{}' vs '{}')",
                                    row + 1,
                                    String::from_utf8_lossy(tok),
                                    String::from_utf8_lossy(info.bim.snp_bytes(row))
                                );
                            }
                        }
                    }
                    let mut mask = 0u64;
                    for col in 0..n_annot {
                        let tok = fields.next().with_context(|| format!("Missing annotation column {} on annot line {}", col, row + 2))?;
                        if tok.len() == 1 && tok[0] == b'1' {
                            mask |= 1u64 << col;
                        } else if !(tok.len() == 1 && tok[0] == b'0') {
                            nonbinary = true;
                            aborted.store(true, Ordering::Release);
                            wm.store(usize::MAX, Ordering::Release);
                            break;
                        }
                    }
                    if nonbinary {
                        break;
                    }
                    let dst = info.keep_map[row];
                    row += 1;
                    if dst != u32::MAX {
                        debug_assert_eq!(dst as usize, k);
                        unsafe {
                            info.masks.write_unchecked(k, mask);
                            if k > 0 {
                                info.xor_next.write_unchecked(k - 1, info.masks.read_unchecked(k - 1) ^ mask);
                            }
                        }
                        k += 1;
                        if k & 1023 == 0 {
                            wm.store(k, Ordering::Release);
                        }
                    }
                }
                if !nonbinary {
                    wm.store(k, Ordering::Release);
                }
            }
        }

        if eof && start.is_some() {
            break;
        }
    }

    match start {
        Some(Some(info)) if !nonbinary && !header_err => {
            let m_raw = info.bim.len();
            if row != m_raw {
                bail!("Annotation file {} has {} rows, expected {} (matching .bim)", path.display(), row, m_raw);
            }
            if k != info.m {
                bail!("internal: kept annotation rows {} != {}", k, info.m);
            }
            // xor_next[info.m - 1] is already 0 from zeroed allocation; do not mutate after wm release.
            rel.completed = true;
            wm.store(info.m, Ordering::Release);
            Ok(Outcome::Binary)
        }
        _ => Ok(Outcome::Raw(raw)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::l2::plink::read_bim;

    #[test]
    fn test_progressive_binary_nonbinary_and_mismatch() {
        let dir = std::env::temp_dir().join(format!("ldsc_prog_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);

        // Minimal 3-SNP .bim
        let bim_path = dir.join("t.bim");
        std::fs::write(
            &bim_path,
            "21\trs1\t0.1\t100\tA\tG\n21\trs2\t0.2\t200\tC\tT\n21\trs3\t0.3\t300\tG\tA\n",
        )
        .unwrap();
        let bim = Arc::new(read_bim(&bim_path).unwrap());

        // 1. Binary 64-col annot with CRLF and dropped middle SNP
        let annot_bin = dir.join("bin64.annot");
        let hdr = format!(
            "CHR\tBP\tSNP\tCM\t{}\r\n",
            (0..64).map(|i| format!("A{}", i)).collect::<Vec<_>>().join("\t")
        );
        let row0 = format!("21\t100\trs1\t0.1\t{}\r\n", (0..64).map(|i| if i == 0 || i == 63 { "1" } else { "0" }).collect::<Vec<_>>().join("\t"));
        let row1 = format!("21\t200\trs2\t0.2\t{}\r\n", vec!["0"; 64].join("\t"));
        let row2 = format!("21\t300\trs3\t0.3\t{}", (0..64).map(|i| if i == 1 || i == 63 { "1" } else { "0" }).collect::<Vec<_>>().join("\t"));
        std::fs::write(&annot_bin, format!("{}{}{}{}", hdr, row0, row1, row2)).unwrap();

        let p = Progressive::spawn(annot_bin, false, 3);
        let h = p.header().unwrap();
        assert_eq!(h.n_annot, 64);
        let masks = SyncU64Buf::zeroed(2);
        let xn = SyncU64Buf::zeroed(2);
        p.start(Some(StartInfo::new(bim.clone(), vec![0, u32::MAX, 1], 2, masks.clone(), xn.clone())));
        assert!(matches!(p.finish().unwrap(), Outcome::Binary));
        let expected0 = 1u64 | (1u64 << 63);
        let expected1 = (1u64 << 1) | (1u64 << 63);
        assert_eq!(masks.as_slice(), &[expected0, expected1]);
        assert_eq!(xn.as_slice(), &[expected0 ^ expected1, 0]);

        // 2. Non-binary annot aborts immediately and returns Outcome::Raw
        let annot_cts = dir.join("cts.annot");
        std::fs::write(
            &annot_cts,
            "CHR\tBP\tSNP\tCM\tA0\n21\t100\trs1\t0.1\t1\n21\t200\trs2\t0.2\t0.5\n21\t300\trs3\t0.3\t0\n",
        )
        .unwrap();
        let p = Progressive::spawn(annot_cts, false, 3);
        let _h = p.header().unwrap();
        let wm = p.watermark.clone();
        let ab = p.aborted.clone();
        p.start(Some(StartInfo::new(bim.clone(), vec![0, 1, 2], 3, SyncU64Buf::zeroed(3), SyncU64Buf::zeroed(3))));
        assert!(matches!(p.finish().unwrap(), Outcome::Raw(_)));
        assert!(ab.load(Ordering::Acquire));
        assert_eq!(wm.load(Ordering::Acquire), usize::MAX);

        // 3. SNP mismatch sets aborted and returns Err
        let annot_bad = dir.join("bad.annot");
        std::fs::write(
            &annot_bad,
            "CHR\tBP\tSNP\tCM\tA0\n21\t100\trs1\t0.1\t1\n21\t200\trsWRONG\t0.2\t0\n21\t300\trs3\t0.3\t0\n",
        )
        .unwrap();
        let p = Progressive::spawn(annot_bad, false, 3);
        let _h = p.header().unwrap();
        let ab = p.aborted.clone();
        p.start(Some(StartInfo::new(bim.clone(), vec![0, 1, 2], 3, SyncU64Buf::zeroed(3), SyncU64Buf::zeroed(3))));
        let err = p.finish().err().expect("expected mismatch error");
        assert!(err.to_string().contains("mismatch"), "unexpected err: {}", err);
        assert!(ab.load(Ordering::Acquire));

        // 4. Early Drop without finish() joins cleanly
        let annot_drop = dir.join("drop.annot");
        std::fs::write(&annot_drop, "A0\n1\n0\n1\n").unwrap();
        let p = Progressive::spawn(annot_drop, true, 3);
        let _ = p.header().unwrap();
        drop(p);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
