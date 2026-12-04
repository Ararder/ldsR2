//! Process-lifetime caches (weights panels, common-SNP masks, LD directories) and the
//! optional custom rayon thread pool.
//!
//! Every cache entry is keyed by path **and** a cheap file signature (mtime + length), so
//! re-packing a file on disk transparently invalidates the entry.

use anyhow::Result;
use ldsr_core::reg::io::{load_common_snps_mask, load_ld_dir, load_weights, LdDirData, WeightsPanel};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::UNIX_EPOCH;

/// Maximum number of entries per cache (override with `LDSR_CACHE_ENTRIES`).
pub fn max_entries() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("LDSR_CACHE_ENTRIES")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(4)
            .max(1)
    })
}

/// Cheap identity of a file or (for directories) its `annot.parquet`: `(mtime_ns, len)`.
pub fn file_sig(path: &Path) -> (u128, u64) {
    let p = if path.is_dir() { path.join("annot.parquet") } else { path.to_path_buf() };
    match std::fs::metadata(&p) {
        Ok(m) => {
            let t = m
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            (t, m.len())
        }
        Err(_) => (0, 0),
    }
}

/// Small insertion-ordered LRU (most recently used last).
struct Lru<K: PartialEq, V> {
    items: Vec<(K, V)>,
}

impl<K: PartialEq, V: Clone> Lru<K, V> {
    const fn new() -> Self {
        Self { items: Vec::new() }
    }
    fn get(&mut self, k: &K) -> Option<V> {
        let pos = self.items.iter().position(|(kk, _)| kk == k)?;
        let item = self.items.remove(pos);
        let v = item.1.clone();
        self.items.push(item);
        Some(v)
    }
    fn put(&mut self, k: K, v: V) {
        if let Some(pos) = self.items.iter().position(|(kk, _)| *kk == k) {
            self.items.remove(pos);
        }
        self.items.push((k, v));
        while self.items.len() > max_entries() {
            self.items.remove(0);
        }
    }
    fn len(&self) -> usize {
        self.items.len()
    }
    fn clear(&mut self) {
        self.items.clear();
    }
}

type WKey = (PathBuf, u128, u64);
static WEIGHTS: Mutex<Lru<WKey, Arc<WeightsPanel>>> = Mutex::new(Lru::new());
static COMMON: Mutex<Lru<WKey, Arc<(Vec<bool>, usize)>>> = Mutex::new(Lru::new());

#[derive(PartialEq)]
struct LdKey {
    path: PathBuf,
    sig: (u128, u64),
    subset: Option<Vec<String>>,
    overlap: bool,
}
static LD_DIRS: Mutex<Lru<LdKey, Arc<LdDirData>>> = Mutex::new(Lru::new());

fn canon(p: &Path) -> PathBuf {
    std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf())
}

/// Weights panel (`eur_w_ld` / `hm3_no_MHC`), loaded once per process.
pub fn get_weights(path: &Path) -> Result<Arc<WeightsPanel>> {
    let (t, l) = file_sig(path);
    let key = (canon(path), t, l);
    if let Some(w) = WEIGHTS.lock().unwrap().get(&key) {
        return Ok(w);
    }
    let w = Arc::new(load_weights(path)?);
    WEIGHTS.lock().unwrap().put(key, w.clone());
    Ok(w)
}

/// Common-SNP boolean mask + number of `true`s, loaded once per process.
pub fn get_common(path: &Path) -> Result<Arc<(Vec<bool>, usize)>> {
    let (t, l) = file_sig(path);
    let key = (canon(path), t, l);
    if let Some(c) = COMMON.lock().unwrap().get(&key) {
        return Ok(c);
    }
    let c = Arc::new(load_common_snps_mask(path)?);
    COMMON.lock().unwrap().put(key, c.clone());
    Ok(c)
}

/// S-LDSC LD directory (v1 / v2 / `.ldsrpack`), cached per `(path, subset, overlap)`.
/// A cached `overlap = true` entry also satisfies an `overlap = false` request.
pub fn get_ld_dir(
    path: &Path,
    subset: Option<&[String]>,
    need_overlap: bool,
    common: Option<&(Vec<bool>, usize)>,
) -> Result<Arc<LdDirData>> {
    let sig = file_sig(path);
    let cp = canon(path);
    let mk = |overlap: bool| LdKey {
        path: cp.clone(),
        sig,
        subset: subset.map(|s| s.to_vec()),
        overlap,
    };
    {
        let mut g = LD_DIRS.lock().unwrap();
        if let Some(d) = g.get(&mk(need_overlap)) {
            return Ok(d);
        }
        if !need_overlap {
            if let Some(d) = g.get(&mk(true)) {
                return Ok(d);
            }
        }
    }
    let d = Arc::new(load_ld_dir(
        path,
        subset,
        need_overlap,
        common.map(|(m, c)| (m.as_slice(), *c)),
    )?);
    LD_DIRS.lock().unwrap().put(mk(need_overlap), d.clone());
    Ok(d)
}

/// Drop every cached weights panel, common mask and LD directory.
pub fn clear_all() {
    WEIGHTS.lock().unwrap().clear();
    COMMON.lock().unwrap().clear();
    LD_DIRS.lock().unwrap().clear();
}

/// `(n_weights, n_common, n_ld_dirs)` currently cached.
pub fn stats() -> (usize, usize, usize) {
    (
        WEIGHTS.lock().unwrap().len(),
        COMMON.lock().unwrap().len(),
        LD_DIRS.lock().unwrap().len(),
    )
}

// ---------------------------------------------------------------------------------------------
// Optional custom thread pool (R: `ldsr_threads(n)`); default is rayon's global pool.
// ---------------------------------------------------------------------------------------------

static POOL: RwLock<Option<Arc<rayon::ThreadPool>>> = RwLock::new(None);

/// Use a dedicated pool with `n` threads for all subsequent [`with_pool`] calls (`0` = reset to global).
pub fn set_threads(n: usize) -> Result<()> {
    let mut g = POOL.write().unwrap();
    if n == 0 {
        *g = None;
    } else {
        *g = Some(Arc::new(rayon::ThreadPoolBuilder::new().num_threads(n).build()?));
    }
    Ok(())
}

/// Run `f` inside the configured pool (or directly on the global pool).
pub fn with_pool<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    let pool = POOL.read().unwrap().clone();
    match pool {
        Some(p) => p.install(f),
        None => f(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lru_evicts_oldest() {
        let mut l: Lru<u32, u32> = Lru::new();
        for i in 0..10 {
            l.put(i, i);
        }
        assert_eq!(l.len(), max_entries());
        assert_eq!(l.get(&9), Some(9));
        assert_eq!(l.get(&0), None);
    }
}
