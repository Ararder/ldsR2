//! Fast Parquet, tidyGWAS hive, TSV, and zero-copy `mmap` packed binary I/O (`.wpack`, `.ldsrpack`, `.sspack`).
//!
//! Key performance optimizations:
//! - Parses `rs<digits>` SNP IDs directly into `u64` keys (zero heap `String` allocations during 1.2M-row joins).
//! - Parallel Parquet column decoding & column projection (only reads requested `--subset-annots`).
//! - On-the-fly 1-bit-per-SNP bitset extraction for `annot_ref.parquet` restricted to the 5,961,159 common SNPs
//!   (745 KB per annotation instead of 48 MB `f64`), enabling sub-millisecond `popcnt` overlap matrices.
//! - Zero-copy `mmap` `.ldsrpack` / `.sspack` / `.wpack` formats aligned to canonical weights SNP order
//!   (zero runtime string hashing or joins).

use anyhow::{bail, Context, Result};
use arrow_array::types::Int32Type;
use arrow_array::{
    Array, ArrayRef, BinaryArray, BooleanArray, DictionaryArray, Float32Array, Float64Array,
    Int32Array, Int64Array, LargeStringArray, RecordBatch, StringArray, UInt32Array, UInt64Array,
};
use arrow_schema::{DataType, Field, Schema};
use flate2::read::MultiGzDecoder;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::{ArrowWriter, ProjectionMask};
use parquet::basic::{Compression as ParquetCompression, Encoding, ZstdLevel};
use parquet::file::metadata::KeyValue;
use parquet::file::properties::WriterProperties;
use parquet::schema::types::ColumnPath;
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::hash::{BuildHasherDefault, Hasher};
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

/// Ultra-fast non-cryptographic FxHasher for `u64` SNP keys (~1ns lookup).
#[derive(Default)]
pub struct FxHasher(u64);

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ (b as u64)).wrapping_mul(0x517cc1b727220a95);
        }
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517cc1b727220a95);
    }
}

pub type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;
pub type FastSet<K> = HashSet<K, BuildHasherDefault<FxHasher>>;

// =============================================================================
// Fast zero-allocation SNP & allele keys
// =============================================================================

/// Compact 64-bit SNP key: `rs<digits>` encodes directly as its integer value (top bit = 0);
/// any non-rsID string encodes as `0x8000_0000_0000_0000 | fnv1a_64(bytes)`.
#[inline]
pub fn snp_key(s: &[u8]) -> u64 {
    if s.len() >= 3 && (s[0] == b'r' || s[0] == b'R') && (s[1] == b's' || s[1] == b'S') {
        let mut val = 0u64;
        let mut ok = true;
        for &b in &s[2..] {
            if b.is_ascii_digit() {
                val = match val.checked_mul(10).and_then(|v| v.checked_add((b - b'0') as u64)) {
                    Some(v) if v < (1u64 << 63) => v,
                    _ => {
                        ok = false;
                        break;
                    }
                };
            } else {
                ok = false;
                break;
            }
        }
        if ok {
            return val;
        }
    }
    let mut h = 0xcbf29ce484222325u64;
    for &b in s {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h | (1u64 << 63)
}

/// Pack an allele string (up to 7 ASCII bytes, else FNV hash with high bit set) into a `u64`.
#[inline]
pub fn allele_key(s: &[u8]) -> u64 {
    if s.len() <= 7 {
        let mut v = (s.len() as u64) << 56;
        for (i, &b) in s.iter().enumerate() {
            v |= (b as u64) << (i * 8);
        }
        v
    } else {
        let mut h = 0xcbf29ce484222325u64;
        for &b in s {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        h | (1u64 << 63)
    }
}

#[inline]
pub fn is_valid_rsid(s: &[u8]) -> bool {
    // Matches R regex: ^[rR][sS]?\d{1,10}$
    if s.len() < 2 {
        return false;
    }
    if s[0] != b'r' && s[0] != b'R' {
        return false;
    }
    let digits = if s[1] == b's' || s[1] == b'S' {
        &s[2..]
    } else {
        &s[1..]
    };
    !digits.is_empty() && digits.len() <= 10 && digits.iter().all(|b| b.is_ascii_digit())
}

#[inline]
pub fn is_strand_ambig(a1: u64, a2: u64) -> bool {
    let a = allele_key(b"A");
    let t = allele_key(b"T");
    let c = allele_key(b"C");
    let g = allele_key(b"G");
    (a1 == a && a2 == t) || (a1 == t && a2 == a) || (a1 == c && a2 == g) || (a1 == g && a2 == c)
}

/// Format an `rs<digits>` `u64` SNP key (top bit = 0) into a stack buffer without heap allocation.
/// Returns `None` if `key` was a hashed non-rsID (top bit = 1).
#[inline]
pub fn format_snp_key<'a>(key: u64, buf: &'a mut [u8; 24]) -> Option<&'a str> {
    if (key >> 63) != 0 {
        return None;
    }
    buf[0] = b'r';
    buf[1] = b's';
    let mut v = key;
    let mut pos = 24usize;
    loop {
        pos -= 1;
        buf[pos] = b'0' + (v % 10) as u8;
        v /= 10;
        if v == 0 {
            break;
        }
    }
    let n_digits = 24 - pos;
    buf.copy_within(pos..24, 2);
    // SAFETY: only ASCII 'r', 's', and '0'..='9' were written.
    Some(unsafe { std::str::from_utf8_unchecked(&buf[..2 + n_digits]) })
}

/// Decode a packed `u64` allele key (`len <= 7`, top bit = 0) into a stack buffer without heap allocation.
/// Returns `None` if `key` was hashed (`len > 7`, top bit = 1).
#[inline]
pub fn format_allele_key<'a>(key: u64, buf: &'a mut [u8; 7]) -> Option<&'a str> {
    if (key >> 63) != 0 {
        return None;
    }
    let len = ((key >> 56) & 0x7F) as usize;
    if len > 7 {
        return None;
    }
    for i in 0..len {
        buf[i] = ((key >> (i * 8)) & 0xFF) as u8;
    }
    std::str::from_utf8(&buf[..len]).ok()
}

/// SplitMix64 finalizer used for `.wpack` v2 embedded flat open-addressing hash table.
#[inline]
fn mix64(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

// =============================================================================
// Read-only mmap helper
// =============================================================================

pub struct MappedFile {
    ptr: *const u8,
    len: usize,
    owned: Option<Vec<u8>>,
}

unsafe impl Send for MappedFile {}
unsafe impl Sync for MappedFile {}

impl MappedFile {
    pub fn open(path: &Path) -> Result<Self> {
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        {
            use std::os::unix::io::AsRawFd;
            extern "C" {
                fn mmap(
                    addr: *mut std::ffi::c_void,
                    len: usize,
                    prot: i32,
                    flags: i32,
                    fd: i32,
                    off: i64,
                ) -> *mut std::ffi::c_void;
            }
            let f = File::open(path).with_context(|| format!("Failed to open {}", path.display()))?;
            let len = f.metadata()?.len() as usize;
            if len > 0 {
                const PROT_READ: i32 = 1;
                const MAP_PRIVATE: i32 = 2;
                let p = unsafe { mmap(std::ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, f.as_raw_fd(), 0) };
                if p as isize != -1 && !p.is_null() {
                    return Ok(Self {
                        ptr: p as *const u8,
                        len,
                        owned: None,
                    });
                }
            }
        }
        let buf = std::fs::read(path).with_context(|| format!("Failed to read {}", path.display()))?;
        let ptr = buf.as_ptr();
        let len = buf.len();
        Ok(Self {
            ptr,
            len,
            owned: Some(buf),
        })
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }
}

impl Drop for MappedFile {
    fn drop(&mut self) {
        if self.owned.is_none() && self.len > 0 {
            #[cfg(any(target_os = "linux", target_os = "macos"))]
            {
                extern "C" {
                    fn munmap(addr: *mut std::ffi::c_void, len: usize) -> i32;
                }
                unsafe {
                    munmap(self.ptr as *mut std::ffi::c_void, self.len);
                }
            }
        }
    }
}

/// Zero-copy slice backed either by an owned `Vec<T>` or an `Arc<MappedFile>`.
#[derive(Clone)]
pub struct RoSlice<T: Copy> {
    ptr: *const T,
    len: usize,
    _owner: SliceOwner<T>,
}

#[derive(Clone)]
#[allow(dead_code)]
enum SliceOwner<T> {
    Owned(Arc<Vec<T>>),
    Mapped(Arc<MappedFile>),
}

unsafe impl<T: Copy + Send + Sync> Send for RoSlice<T> {}
unsafe impl<T: Copy + Send + Sync> Sync for RoSlice<T> {}

impl<T: Copy> RoSlice<T> {
    pub fn from_vec(v: Vec<T>) -> Self {
        let arc = Arc::new(v);
        Self {
            ptr: arc.as_ptr(),
            len: arc.len(),
            _owner: SliceOwner::Owned(arc),
        }
    }

    pub unsafe fn from_mapped(file: Arc<MappedFile>, byte_off: usize, len: usize) -> Self {
        let ptr = file.as_slice().as_ptr().add(byte_off) as *const T;
        Self {
            ptr,
            len,
            _owner: SliceOwner::Mapped(file),
        }
    }

    /// Bounds-checked and alignment-checked zero-copy view into a `MappedFile`.
    pub fn try_from_mapped(file: Arc<MappedFile>, byte_off: usize, len: usize) -> Result<Self> {
        let total = file.as_slice().len();
        let bytes_needed = len
            .checked_mul(std::mem::size_of::<T>())
            .context("Slice length overflow")?;
        let end = byte_off
            .checked_add(bytes_needed)
            .context("Slice offset overflow")?;
        if end > total {
            bail!(
                "Truncated packed binary file: need {} bytes at offset {}, file has {}",
                bytes_needed,
                byte_off,
                total
            );
        }
        let align = std::mem::align_of::<T>();
        if len > 0 && ((file.as_slice().as_ptr() as usize + byte_off) & (align - 1)) != 0 {
            bail!("Unaligned offset {} for alignment {}", byte_off, align);
        }
        Ok(unsafe { Self::from_mapped(file, byte_off, len) })
    }

    #[inline]
    pub fn as_slice(&self) -> &[T] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }
}

impl<T: Copy> std::ops::Deref for RoSlice<T> {
    type Target = [T];
    #[inline]
    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}

// =============================================================================
// Core in-memory data structures
// =============================================================================

#[derive(Clone)]
enum KeyStorage {
    U64(RoSlice<u64>),
    U32(RoSlice<u32>),
}

/// Zero-copy SNP key vector supporting both compact `u32` (when all rsIDs fit in `u32`)
/// and full `u64` storage, while remaining deref-compatible with `[u64]`.
pub struct KeySlice {
    storage: KeyStorage,
    expanded: OnceLock<Vec<u64>>,
}

impl KeySlice {
    pub fn from_u64(s: RoSlice<u64>) -> Self {
        Self {
            storage: KeyStorage::U64(s),
            expanded: OnceLock::new(),
        }
    }

    pub fn from_u32(s: RoSlice<u32>) -> Self {
        Self {
            storage: KeyStorage::U32(s),
            expanded: OnceLock::new(),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        match &self.storage {
            KeyStorage::U64(s) => s.len(),
            KeyStorage::U32(s) => s.len(),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn get(&self, idx: usize) -> Option<u64> {
        match &self.storage {
            KeyStorage::U64(s) => s.as_slice().get(idx).copied(),
            KeyStorage::U32(s) => s.as_slice().get(idx).map(|&v| v as u64),
        }
    }

    #[inline]
    pub fn get_at(&self, idx: usize) -> u64 {
        match &self.storage {
            KeyStorage::U64(s) => s.as_slice()[idx],
            KeyStorage::U32(s) => s.as_slice()[idx] as u64,
        }
    }

    /// Zero-allocation iterator over all `u64` keys.
    pub fn iter_u64(&self) -> Box<dyn Iterator<Item = u64> + '_> {
        match &self.storage {
            KeyStorage::U64(s) => Box::new(s.as_slice().iter().copied()),
            KeyStorage::U32(s) => Box::new(s.as_slice().iter().map(|&v| v as u64)),
        }
    }
}

impl std::ops::Deref for KeySlice {
    type Target = [u64];
    #[inline]
    fn deref(&self) -> &[u64] {
        match &self.storage {
            KeyStorage::U64(s) => s.as_slice(),
            KeyStorage::U32(s) => self
                .expanded
                .get_or_init(|| s.as_slice().iter().map(|&v| v as u64).collect())
                .as_slice(),
        }
    }
}

enum EmbeddedTable {
    None,
    /// Flat open-addressing hash table: `[11-bit hash tag | 21-bit row_idx]`, empty = `u32::MAX`.
    TaggedU32 {
        slots: RoSlice<u32>,
        mask: usize,
    },
    /// Flat open-addressing hash table: `[32-bit hash tag | 32-bit row_idx]`, empty = `u64::MAX`.
    TaggedU64 {
        slots: RoSlice<u64>,
        mask: usize,
    },
}

/// Reference weights panel (e.g., `eur_w_ld` or `1000G_Phase3_weights_hm3_no_MHC`).
pub struct WeightsPanel {
    pub keys: KeySlice,
    pub l2: RoSlice<f64>,
    table: EmbeddedTable,
    index_cell: OnceLock<FastMap<u64, u32>>,
}

impl WeightsPanel {
    pub fn new(keys: RoSlice<u64>, l2: RoSlice<f64>) -> Self {
        Self {
            keys: KeySlice::from_u64(keys),
            l2,
            table: EmbeddedTable::None,
            index_cell: OnceLock::new(),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.keys.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    #[inline]
    pub fn key_at(&self, idx: usize) -> u64 {
        self.keys.get_at(idx)
    }

    /// O(1) SNP lookup: uses the zero-copy mmap embedded open-addressing hash table when loaded
    /// from `.wpack` v2 (~10 ns, 0 ms startup), falling back to `self.index()` for v1 / Parquet.
    #[inline]
    pub fn lookup(&self, key: u64) -> Option<u32> {
        let n = self.keys.len();
        match &self.table {
            EmbeddedTable::TaggedU32 { slots, mask } => {
                let h = mix64(key);
                let mut pos = (h as usize) & *mask;
                let want_tag = (h >> 53) as u32;
                let s = slots.as_slice();
                loop {
                    // SAFETY: pos & mask < slots.len() (power-of-two capacity)
                    let entry = unsafe { *s.get_unchecked(pos) };
                    if entry == u32::MAX {
                        return None;
                    }
                    if (entry >> 21) == want_tag {
                        let idx = (entry & 0x1F_FFFF) as usize;
                        if idx < n && self.keys.get_at(idx) == key {
                            return Some(idx as u32);
                        }
                    }
                    pos = (pos + 1) & *mask;
                }
            }
            EmbeddedTable::TaggedU64 { slots, mask } => {
                let h = mix64(key);
                let mut pos = (h as usize) & *mask;
                let want_tag = h >> 32;
                let s = slots.as_slice();
                loop {
                    let entry = unsafe { *s.get_unchecked(pos) };
                    if entry == u64::MAX {
                        return None;
                    }
                    if (entry >> 32) == want_tag {
                        let idx = (entry & 0xFFFF_FFFF) as usize;
                        if idx < n && self.keys.get_at(idx) == key {
                            return Some(idx as u32);
                        }
                    }
                    pos = (pos + 1) & *mask;
                }
            }
            EmbeddedTable::None => self.index().get(&key).copied(),
        }
    }

    /// Lazily build `snp_key -> canonical_row_idx` map when a `&FastMap` is explicitly needed.
    /// Skipped completely when using `.wpack` v2 `lookup()` or `.sspack` + `.ldsrpack`.
    pub fn index(&self) -> &FastMap<u64, u32> {
        self.index_cell.get_or_init(|| {
            let mut map = FastMap::with_capacity_and_hasher(self.keys.len(), Default::default());
            for (i, k) in self.keys.iter_u64().enumerate() {
                map.entry(k).or_insert(i as u32);
            }
            map
        })
    }
}

/// Compact 1-bit-per-SNP bitmask for `common_snps` (1.25 MB for 9.997M SNPs, `< 0.1 ms` via mmap).
pub struct CommonSnpsBitmask {
    pub n_total: usize,
    pub n_common: usize,
    pub words: RoSlice<u64>,
}

impl CommonSnpsBitmask {
    #[inline]
    pub fn is_common(&self, idx: usize) -> bool {
        let w = idx >> 6;
        w < self.words.len() && ((self.words[w] >> (idx & 63)) & 1) != 0
    }

    pub fn to_bool_vec(&self) -> Vec<bool> {
        let mut out = Vec::with_capacity(self.n_total);
        let full_words = self.n_total / 64;
        let words = self.words.as_slice();
        for w in 0..full_words {
            let word = words[w];
            for b in 0..64 {
                out.push(((word >> b) & 1) != 0);
            }
        }
        let rem = self.n_total % 64;
        if rem > 0 {
            let word = words[full_words];
            for b in 0..rem {
                out.push(((word >> b) & 1) != 0);
            }
        }
        out
    }
}

/// Options controlling `load_tidygwas()`.
#[derive(Debug, Clone)]
pub struct TidyGwasOpts {
    /// Sample-size column name (`"N"` or `"EffectiveN"`). Falls back to `CaseN`/`ControlN` or `N`.
    pub n_col: String,
    /// Strict minimum `INFO` filter (`INFO > info_min`), matching `ldsR::munge(info_filter = 0.9)`.
    pub info_min: Option<f64>,
    /// Strict minimum `EAF` filter (`EAF > eaf_min && EAF < 1 - eaf_min`), matching `ldsR::munge(eaf_filter = 0.01)`.
    pub eaf_min: Option<f64>,
    /// Drop rows with `indel == true` (default: `true`).
    pub drop_indels: bool,
    /// Drop rows with `multi_allelic == true` (default: `true`).
    pub drop_multi_allelic: bool,
    /// Drop strand-ambiguous SNPs (`A/T`, `T/A`, `C/G`, `G/C`) (default: `true`).
    pub drop_strand_ambig: bool,
    /// Deduplicate by RSID keeping first occurrence (default: `true`).
    pub dedup: bool,
    /// Apply `N > round(quantile(N, 0.9) / 1.5)` filter (default: `true`).
    pub n_quantile_filter: bool,
    /// Retain original `RSID`/`A1`/`A2` string vectors on `Sumstats` (default: `false`).
    pub keep_strings: bool,
    /// Also extract optional extra columns (`B`, `SE`, `P`, `EAF`) onto `Sumstats` if present (default: `false`).
    pub keep_extra_cols: bool,
}

impl Default for TidyGwasOpts {
    fn default() -> Self {
        Self {
            n_col: "N".to_string(),
            info_min: Some(0.9),
            eaf_min: Some(0.01),
            drop_indels: true,
            drop_multi_allelic: true,
            drop_strand_ambig: true,
            dedup: true,
            n_quantile_filter: true,
            keep_strings: false,
            keep_extra_cols: false,
        }
    }
}

/// Loaded GWAS summary statistics (either owned `Vec` or zero-copy `mmap` `.sspack`).
pub struct Sumstats {
    pub name: String,
    pub keys: RoSlice<u64>,
    pub z: RoSlice<f64>,
    pub n: RoSlice<f64>,
    pub a1: RoSlice<u64>,
    pub a2: RoSlice<u64>,
    /// If loaded from `.sspack` or `load_tidygwas()`, pre-mapped canonical indices (`u32::MAX` = absent).
    pub eur_idx: Option<RoSlice<u32>>,
    pub hm3_idx: Option<RoSlice<u32>>,
    /// Optional original RSID and allele strings (populated when `keep_strings = true` or non-canonical keys exist).
    pub rsid_strings: Option<Vec<String>>,
    pub a1_strings: Option<Vec<String>>,
    pub a2_strings: Option<Vec<String>>,
    /// Optional extra columns from `load_tidygwas()` when `keep_extra_cols = true`.
    pub b: Option<RoSlice<f64>>,
    pub se: Option<RoSlice<f64>>,
    pub p: Option<RoSlice<f64>>,
    pub eaf: Option<RoSlice<f64>>,
}

impl Sumstats {
    /// Construct `Sumstats` from in-memory vectors (e.g., R `SEXP` columns).
    pub fn from_arrays(
        name: String,
        keys: Vec<u64>,
        z: Vec<f64>,
        n: Vec<f64>,
        a1: Vec<u64>,
        a2: Vec<u64>,
    ) -> Self {
        Self {
            name,
            keys: RoSlice::from_vec(keys),
            z: RoSlice::from_vec(z),
            n: RoSlice::from_vec(n),
            a1: RoSlice::from_vec(a1),
            a2: RoSlice::from_vec(a2),
            eur_idx: None,
            hm3_idx: None,
            rsid_strings: None,
            a1_strings: None,
            a2_strings: None,
            b: None,
            se: None,
            p: None,
            eaf: None,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.keys.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    /// Zero-allocation RSID string view for row `i` using either `rsid_strings` or `format_snp_key`.
    #[inline]
    pub fn rsid_str_at<'a>(&'a self, i: usize, buf: &'a mut [u8; 24]) -> &'a str {
        if let Some(ref v) = self.rsid_strings {
            return v[i].as_str();
        }
        format_snp_key(self.keys[i], buf).unwrap_or("")
    }

    /// Zero-allocation A1 string view for row `i`.
    #[inline]
    pub fn a1_str_at<'a>(&'a self, i: usize, buf: &'a mut [u8; 7]) -> &'a str {
        if let Some(ref v) = self.a1_strings {
            return v[i].as_str();
        }
        if i < self.a1.len() {
            format_allele_key(self.a1[i], buf).unwrap_or("")
        } else {
            ""
        }
    }

    /// Zero-allocation A2 string view for row `i`.
    #[inline]
    pub fn a2_str_at<'a>(&'a self, i: usize, buf: &'a mut [u8; 7]) -> &'a str {
        if let Some(ref v) = self.a2_strings {
            return v[i].as_str();
        }
        if i < self.a2.len() {
            format_allele_key(self.a2[i], buf).unwrap_or("")
        } else {
            ""
        }
    }

    /// Return RSID strings (`Vec<String>`), cloning `rsid_strings` if stored or reconstructing in parallel.
    pub fn rsid_strings(&self) -> Vec<String> {
        if let Some(ref v) = self.rsid_strings {
            return v.clone();
        }
        self.keys
            .par_iter()
            .map(|&k| {
                let mut buf = [0u8; 24];
                format_snp_key(k, &mut buf)
                    .map(|s| s.to_owned())
                    .unwrap_or_else(|| format!("hash_{:016x}", k))
            })
            .collect()
    }

    /// Return A1 allele strings (`Vec<String>`).
    pub fn a1_strings(&self) -> Vec<String> {
        if let Some(ref v) = self.a1_strings {
            return v.clone();
        }
        self.a1
            .par_iter()
            .map(|&k| {
                let mut buf = [0u8; 7];
                format_allele_key(k, &mut buf).unwrap_or("").to_owned()
            })
            .collect()
    }

    /// Return A2 allele strings (`Vec<String>`).
    pub fn a2_strings(&self) -> Vec<String> {
        if let Some(ref v) = self.a2_strings {
            return v.clone();
        }
        self.a2
            .par_iter()
            .map(|&k| {
                let mut buf = [0u8; 7];
                format_allele_key(k, &mut buf).unwrap_or("").to_owned()
            })
            .collect()
    }
}

/// Common-SNP reference annotation column (either packed 1-bit bitset or dense f64).
pub enum CommonAnnotCol {
    Bitset(RoSlice<u64>),
    Dense(RoSlice<f64>),
}

/// Loaded S-LDSC directory (`ld.parquet` + `annot.parquet` + optional `annot_ref` bitsets),
/// either from raw Parquet or zero-copy `.ldsrpack`.
pub struct LdDirData {
    pub annot_names: Vec<String>,
    pub m50: Vec<f64>,
    pub m: Vec<f64>,
    /// If `aligned_to_hm3 == true`, `ld_cols[k]` has length `1,187,349` aligned 1:1 with `hm3_no_mhc` weights!
    /// Otherwise `snp_keys` gives the row keys for `ld_cols[k]`.
    pub aligned_to_hm3: bool,
    pub snp_keys: Option<RoSlice<u64>>,
    pub ld_cols: Vec<RoSlice<f64>>,
    /// Common-SNP reference annotations (`n_common_snps` = 5,961,159).
    pub common_annots: Option<Vec<CommonAnnotCol>>,
    pub n_common_snps: usize,
    /// Optional precomputed intra-directory overlap matrix (`n_annot x n_annot`).
    pub intra_overlap: Option<RoSlice<f64>>,
}

// =============================================================================
// Null-safe Arrow column extraction helpers
// =============================================================================

enum StringCol<'a> {
    Utf8(&'a StringArray, bool),
    LargeUtf8(&'a LargeStringArray, bool),
    DictUtf8(&'a DictionaryArray<Int32Type>, &'a StringArray, bool),
    DictLargeUtf8(&'a DictionaryArray<Int32Type>, &'a LargeStringArray, bool),
}

impl<'a> StringCol<'a> {
    fn from_array(arr: &'a Arc<dyn Array>, col_name: &str) -> Result<Self> {
        let has_nulls = arr.null_count() > 0;
        if let Some(a) = arr.as_any().downcast_ref::<StringArray>() {
            return Ok(Self::Utf8(a, has_nulls));
        }
        if let Some(a) = arr.as_any().downcast_ref::<LargeStringArray>() {
            return Ok(Self::LargeUtf8(a, has_nulls));
        }
        if let Some(d) = arr.as_any().downcast_ref::<DictionaryArray<Int32Type>>() {
            if let Some(vals) = d.values().as_any().downcast_ref::<StringArray>() {
                return Ok(Self::DictUtf8(d, vals, has_nulls));
            }
            if let Some(vals) = d.values().as_any().downcast_ref::<LargeStringArray>() {
                return Ok(Self::DictLargeUtf8(d, vals, has_nulls));
            }
        }
        bail!(
            "Expected Utf8/LargeUtf8 string column for '{}', got {:?}",
            col_name,
            arr.data_type()
        )
    }

    #[inline]
    fn get(&self, i: usize) -> Option<&str> {
        match self {
            Self::Utf8(a, has_nulls) => {
                if *has_nulls && a.is_null(i) {
                    None
                } else {
                    Some(a.value(i))
                }
            }
            Self::LargeUtf8(a, has_nulls) => {
                if *has_nulls && a.is_null(i) {
                    None
                } else {
                    Some(a.value(i))
                }
            }
            Self::DictUtf8(d, vals, has_nulls) => {
                if *has_nulls && d.is_null(i) {
                    None
                } else {
                    let idx = d.keys().value(i) as usize;
                    if vals.is_null(idx) {
                        None
                    } else {
                        Some(vals.value(idx))
                    }
                }
            }
            Self::DictLargeUtf8(d, vals, has_nulls) => {
                if *has_nulls && d.is_null(i) {
                    None
                } else {
                    let idx = d.keys().value(i) as usize;
                    if vals.is_null(idx) {
                        None
                    } else {
                        Some(vals.value(idx))
                    }
                }
            }
        }
    }
}

enum NumCol<'a> {
    F64(&'a Float64Array, bool),
    F32(&'a Float32Array, bool),
    I64(&'a Int64Array, bool),
    I32(&'a Int32Array, bool),
    U64(&'a UInt64Array, bool),
    U32(&'a UInt32Array, bool),
}

impl<'a> NumCol<'a> {
    fn from_array(arr: &'a Arc<dyn Array>, col_name: &str) -> Result<Self> {
        let has_nulls = arr.null_count() > 0;
        if let Some(a) = arr.as_any().downcast_ref::<Float64Array>() {
            return Ok(Self::F64(a, has_nulls));
        }
        if let Some(a) = arr.as_any().downcast_ref::<Float32Array>() {
            return Ok(Self::F32(a, has_nulls));
        }
        if let Some(a) = arr.as_any().downcast_ref::<Int64Array>() {
            return Ok(Self::I64(a, has_nulls));
        }
        if let Some(a) = arr.as_any().downcast_ref::<Int32Array>() {
            return Ok(Self::I32(a, has_nulls));
        }
        if let Some(a) = arr.as_any().downcast_ref::<UInt64Array>() {
            return Ok(Self::U64(a, has_nulls));
        }
        if let Some(a) = arr.as_any().downcast_ref::<UInt32Array>() {
            return Ok(Self::U32(a, has_nulls));
        }
        bail!(
            "Unsupported numeric Arrow type {:?} for column '{}'",
            arr.data_type(),
            col_name
        )
    }

    #[inline]
    fn get_f64(&self, i: usize) -> f64 {
        match self {
            Self::F64(a, has_nulls) => {
                if *has_nulls && a.is_null(i) {
                    f64::NAN
                } else {
                    a.value(i)
                }
            }
            Self::F32(a, has_nulls) => {
                if *has_nulls && a.is_null(i) {
                    f64::NAN
                } else {
                    a.value(i) as f64
                }
            }
            Self::I64(a, has_nulls) => {
                if *has_nulls && a.is_null(i) {
                    f64::NAN
                } else {
                    a.value(i) as f64
                }
            }
            Self::I32(a, has_nulls) => {
                if *has_nulls && a.is_null(i) {
                    f64::NAN
                } else {
                    a.value(i) as f64
                }
            }
            Self::U64(a, has_nulls) => {
                if *has_nulls && a.is_null(i) {
                    f64::NAN
                } else {
                    a.value(i) as f64
                }
            }
            Self::U32(a, has_nulls) => {
                if *has_nulls && a.is_null(i) {
                    f64::NAN
                } else {
                    a.value(i) as f64
                }
            }
        }
    }
}

#[inline]
fn bool_col_at(arr: &BooleanArray, has_nulls: bool, i: usize) -> bool {
    !(has_nulls && arr.is_null(i)) && arr.value(i)
}

fn col_to_f64_into(col: &Arc<dyn Array>, dst: &mut Vec<f64>) -> Result<()> {
    let nc = NumCol::from_array(col, "numeric")?;
    match nc {
        NumCol::F64(a, false) => dst.extend_from_slice(a.values()),
        NumCol::F32(a, false) => dst.extend(a.values().iter().map(|&v| v as f64)),
        NumCol::I64(a, false) => dst.extend(a.values().iter().map(|&v| v as f64)),
        NumCol::I32(a, false) => dst.extend(a.values().iter().map(|&v| v as f64)),
        NumCol::U64(a, false) => dst.extend(a.values().iter().map(|&v| v as f64)),
        NumCol::U32(a, false) => dst.extend(a.values().iter().map(|&v| v as f64)),
        other => {
            for i in 0..col.len() {
                dst.push(other.get_f64(i));
            }
        }
    }
    Ok(())
}

fn col_to_snp_keys_into(col: &Arc<dyn Array>, dst: &mut Vec<u64>) -> Result<()> {
    let sc = StringCol::from_array(col, "SNP")?;
    for i in 0..col.len() {
        let s = sc.get(i).unwrap_or("");
        dst.push(snp_key(s.as_bytes()));
    }
    Ok(())
}

// =============================================================================
// Parquet & zero-copy packed readers (weights, common_snps, sumstats, tidyGWAS)
// =============================================================================

#[inline]
fn file_starts_with_magic(path: &Path, magic: &[u8; 8]) -> bool {
    let Ok(mut f) = File::open(path) else {
        return false;
    };
    let mut buf = [0u8; 8];
    f.read_exact(&mut buf).is_ok() && &buf == magic
}

/// Load a reference weights panel (auto-detecting `.wpack` v1/v2 vs `.parquet`).
pub fn load_weights(path: &Path) -> Result<WeightsPanel> {
    if path.extension().and_then(|s| s.to_str()) == Some("wpack")
        || file_starts_with_magic(path, WPACK_MAGIC)
    {
        return load_wpack(path);
    }
    let file = File::open(path).with_context(|| format!("Failed to open weights {}", path.display()))?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)?;
    let n_rows = builder.metadata().file_metadata().num_rows() as usize;
    let schema = builder.schema().clone();
    let i_snp = schema.index_of("SNP").context("Weights missing SNP column")?;
    let i_l2 = schema.index_of("L2").context("Weights missing L2 column")?;
    let mask = ProjectionMask::roots(builder.parquet_schema(), [i_snp, i_l2]);
    let reader = builder.with_projection(mask).with_batch_size(131072).build()?;

    let mut keys = Vec::with_capacity(n_rows);
    let mut l2 = Vec::with_capacity(n_rows);
    for batch in reader {
        let b = batch?;
        let sc = b.schema();
        let bi_snp = sc.index_of("SNP")?;
        let bi_l2 = sc.index_of("L2")?;
        col_to_snp_keys_into(b.column(bi_snp), &mut keys)?;
        col_to_f64_into(b.column(bi_l2), &mut l2)?;
    }
    Ok(WeightsPanel::new(
        RoSlice::from_vec(keys),
        RoSlice::from_vec(l2),
    ))
}

const CMB_MAGIC: &[u8; 8] = b"LDSRCMB\0";

/// Pack `common_snps.parquet` (`common: bool`) into a compact 1-bit-per-SNP `.bitmask` binary
/// (`~1.25 MB` for 9.997M SNPs, zero-copy `mmap` load in `< 0.1 ms`).
/// Returns `(n_total, n_common)`.
pub fn pack_common_snps_bitmask(parquet_path: &Path, out_path: &Path) -> Result<(usize, usize)> {
    let file = File::open(parquet_path)
        .with_context(|| format!("Failed to open {}", parquet_path.display()))?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)?;
    let n_rows = builder.metadata().file_metadata().num_rows() as usize;
    let reader = builder.with_batch_size(262144).build()?;
    let n_words = (n_rows + 63) / 64;
    let mut words = vec![0u64; n_words];
    let mut idx = 0usize;
    let mut n_common = 0usize;
    for batch in reader {
        let b = batch?;
        let a = b
            .column(0)
            .as_any()
            .downcast_ref::<BooleanArray>()
            .context("Expected BooleanArray in common_snps.parquet")?;
        let has_nulls = a.null_count() > 0;
        for i in 0..a.len() {
            if bool_col_at(a, has_nulls, i) {
                words[idx >> 6] |= 1u64 << (idx & 63);
                n_common += 1;
            }
            idx += 1;
        }
    }

    if let Some(p) = out_path.parent() {
        if !p.as_os_str().is_empty() {
            std::fs::create_dir_all(p)?;
        }
    }
    let f = File::create(out_path)
        .with_context(|| format!("Failed to create {}", out_path.display()))?;
    let mut w = BufWriter::with_capacity(1 << 20, f);
    let mut hdr = [0u8; 64];
    hdr[0..8].copy_from_slice(CMB_MAGIC);
    hdr[8..12].copy_from_slice(&1u32.to_le_bytes());
    hdr[16..24].copy_from_slice(&(idx as u64).to_le_bytes());
    hdr[24..32].copy_from_slice(&(n_common as u64).to_le_bytes());
    hdr[32..40].copy_from_slice(&64u64.to_le_bytes());
    w.write_all(&hdr)?;
    for word in &words {
        w.write_all(&word.to_le_bytes())?;
    }
    w.flush()?;
    Ok((idx, n_common))
}

/// Load `common_snps` as a compact `CommonSnpsBitmask` (auto-detecting `.bitmask` mmap vs `.parquet`).
pub fn load_common_snps_bitmask(path: &Path) -> Result<CommonSnpsBitmask> {
    if path.extension().and_then(|s| s.to_str()) == Some("bitmask")
        || file_starts_with_magic(path, CMB_MAGIC)
    {
        let mf = Arc::new(MappedFile::open(path)?);
        let b = mf.as_slice();
        if b.len() < 64 || &b[0..8] != CMB_MAGIC {
            bail!("Invalid .bitmask file {}", path.display());
        }
        let ver = read_u32_le(b, 8);
        if ver != 1 {
            bail!("Unsupported .bitmask version {} in {}", ver, path.display());
        }
        let n_total = read_u64_le(b, 16) as usize;
        let n_common = read_u64_le(b, 24) as usize;
        let off_words = read_u64_le(b, 32) as usize;
        let n_words = (n_total + 63) / 64;
        let words = RoSlice::<u64>::try_from_mapped(mf, off_words, n_words)?;
        return Ok(CommonSnpsBitmask {
            n_total,
            n_common,
            words,
        });
    }

    let file = File::open(path).with_context(|| format!("Failed to open {}", path.display()))?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)?;
    let n_rows = builder.metadata().file_metadata().num_rows() as usize;
    let reader = builder.with_batch_size(262144).build()?;
    let n_words = (n_rows + 63) / 64;
    let mut words = vec![0u64; n_words];
    let mut idx = 0usize;
    let mut n_common = 0usize;
    for batch in reader {
        let b = batch?;
        let a = b
            .column(0)
            .as_any()
            .downcast_ref::<BooleanArray>()
            .context("Expected BooleanArray in common_snps.parquet")?;
        let has_nulls = a.null_count() > 0;
        for i in 0..a.len() {
            if bool_col_at(a, has_nulls, i) {
                words[idx >> 6] |= 1u64 << (idx & 63);
                n_common += 1;
            }
            idx += 1;
        }
    }
    Ok(CommonSnpsBitmask {
        n_total: idx,
        n_common,
        words: RoSlice::from_vec(words),
    })
}

pub fn load_common_snps_mask(path: &Path) -> Result<(Vec<bool>, usize)> {
    let bm = load_common_snps_bitmask(path)?;
    Ok((bm.to_bool_vec(), bm.n_common))
}

/// Derive a clean trait name from a sumstats file/dir path.
pub fn trait_name_from_path(path: &Path) -> String {
    let mut s = path
        .file_name()
        .map(|x| x.to_string_lossy().into_owned())
        .unwrap_or_else(|| "trait".to_string());
    if s == "tidyGWAS_hivestyle" {
        if let Some(p) = path.parent().and_then(|x| x.file_name()) {
            return p.to_string_lossy().into_owned();
        }
    }
    for suf in [".sspack", ".parquet", ".gz", ".sumstats", ".tsv", ".txt"] {
        if let Some(st) = s.strip_suffix(suf) {
            s = st.to_string();
        }
    }
    s
}

#[derive(Clone, Copy)]
enum RefLookup<'a> {
    Panel(&'a WeightsPanel),
    Map(&'a FastMap<u64, u32>),
}

impl<'a> RefLookup<'a> {
    #[inline]
    fn lookup(&self, key: u64) -> Option<u32> {
        match self {
            RefLookup::Panel(wp) => wp.lookup(key),
            RefLookup::Map(m) => m.get(&key).copied(),
        }
    }

    #[inline]
    fn panel_len(&self) -> Option<usize> {
        match self {
            RefLookup::Panel(wp) => Some(wp.len()),
            RefLookup::Map(_) => None,
        }
    }
}

#[inline]
fn compute_n_quantile_threshold(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut tmp = vals.to_vec();
    let h = 0.9 * ((tmp.len() - 1) as f64);
    let lo = h.floor() as usize;
    let hi = h.ceil() as usize;
    let (_, lo_ref, right) = tmp.select_nth_unstable_by(lo, |a, b| a.total_cmp(b));
    let lo_val = *lo_ref;
    let hi_val = if hi == lo {
        lo_val
    } else {
        right
            .iter()
            .copied()
            .min_by(|a, b| a.total_cmp(b))
            .unwrap_or(lo_val)
    };
    let q90 = lo_val + (h - (lo as f64)) * (hi_val - lo_val);
    (q90 / 1.5).round_ties_even()
}

fn hive_chr_sort_key(path: &Path) -> (u8, u32, String) {
    for comp in path.components() {
        let s = comp.as_os_str().to_string_lossy();
        if let Some(rest) = s
            .strip_prefix("CHR=")
            .or_else(|| s.strip_prefix("chr="))
        {
            let trimmed = rest.trim().trim_start_matches("chr").trim_start_matches("CHR");
            if let Ok(num) = trimmed.parse::<u32>() {
                return (0, num, path.to_string_lossy().into_owned());
            }
            let r = match trimmed.to_ascii_uppercase().as_str() {
                "X" => 23,
                "Y" => 24,
                "MT" | "M" => 25,
                _ => 100,
            };
            return (1, r, path.to_string_lossy().into_owned());
        }
    }
    (2, 0, path.to_string_lossy().into_owned())
}

struct ChunkDecoded {
    keys: Vec<u64>,
    eur_idx: Vec<u32>,
    z: Vec<f64>,
    n: Vec<f64>,
    a1: Vec<u64>,
    a2: Vec<u64>,
    rsid_strings: Vec<String>,
    a1_strings: Vec<String>,
    a2_strings: Vec<String>,
    b: Vec<f64>,
    se: Vec<f64>,
    p: Vec<f64>,
    eaf: Vec<f64>,
    has_b: bool,
    has_se: bool,
    has_p: bool,
    has_eaf: bool,
}

fn read_parquet_sumstats_rg(
    path: &Path,
    rg_idx: usize,
    opts: &TidyGwasOpts,
    do_munge: bool,
    ref_lookup: Option<RefLookup<'_>>,
) -> Result<ChunkDecoded> {
    let file = File::open(path).with_context(|| format!("Failed to open {}", path.display()))?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)?;
    let schema = builder.schema().clone();

    let snp_name = if schema.index_of("SNP").is_ok() {
        "SNP"
    } else if schema.index_of("RSID").is_ok() {
        "RSID"
    } else {
        bail!("Parquet {} missing SNP/RSID column", path.display());
    };
    let a1_name = if schema.index_of("A1").is_ok() {
        Some("A1")
    } else if schema.index_of("EffectAllele").is_ok() {
        Some("EffectAllele")
    } else {
        None
    };
    let a2_name = if schema.index_of("A2").is_ok() {
        Some("A2")
    } else if schema.index_of("OtherAllele").is_ok() {
        Some("OtherAllele")
    } else {
        None
    };

    let has_z = schema.index_of("Z").is_ok();
    let has_b = schema.index_of("B").is_ok();
    let has_se = schema.index_of("SE").is_ok();
    if !has_z && !(has_b && has_se) {
        bail!("Parquet {} missing Z (and B/SE fallback)", path.display());
    }
    let z_has_nulls = if has_z {
        builder
            .metadata()
            .row_group(rg_idx)
            .column(schema.index_of("Z")?)
            .statistics()
            .and_then(|s| s.null_count_opt())
            .map(|c| c > 0)
            .unwrap_or(true)
    } else {
        true
    };
    let need_b_se = !has_z || z_has_nulls || opts.keep_extra_cols;

    let use_case_ctrl_eff_n = schema.index_of(&opts.n_col).is_err()
        && opts.n_col.eq_ignore_ascii_case("EffectiveN")
        && schema.index_of("CaseN").is_ok()
        && schema.index_of("ControlN").is_ok();
    let actual_n_name: Option<&str> = if use_case_ctrl_eff_n {
        None
    } else if schema.index_of(&opts.n_col).is_ok() {
        Some(opts.n_col.as_str())
    } else if schema.index_of("N").is_ok() {
        Some("N")
    } else if schema.index_of("EffectiveN").is_ok() {
        Some("EffectiveN")
    } else {
        bail!("Parquet {} missing sample-size column '{}'", path.display(), opts.n_col);
    };

    let read_info = do_munge && opts.info_min.is_some() && schema.index_of("INFO").is_ok();
    let read_eaf = ((do_munge && opts.eaf_min.is_some()) || opts.keep_extra_cols)
        && schema.index_of("EAF").is_ok();
    let read_p = opts.keep_extra_cols && schema.index_of("P").is_ok();
    let read_indel = do_munge && opts.drop_indels && schema.index_of("indel").is_ok();
    let read_ma = do_munge && opts.drop_multi_allelic && schema.index_of("multi_allelic").is_ok();

    let mut proj_idx = vec![schema.index_of(snp_name)?];
    if has_z {
        proj_idx.push(schema.index_of("Z")?);
    }
    if need_b_se && has_b {
        proj_idx.push(schema.index_of("B")?);
    }
    if need_b_se && has_se {
        proj_idx.push(schema.index_of("SE")?);
    }
    if let Some(nn) = actual_n_name {
        proj_idx.push(schema.index_of(nn)?);
    } else {
        proj_idx.push(schema.index_of("CaseN")?);
        proj_idx.push(schema.index_of("ControlN")?);
    }
    if let Some(an) = a1_name {
        proj_idx.push(schema.index_of(an)?);
    }
    if let Some(an) = a2_name {
        proj_idx.push(schema.index_of(an)?);
    }
    if read_info {
        proj_idx.push(schema.index_of("INFO")?);
    }
    if read_eaf {
        proj_idx.push(schema.index_of("EAF")?);
    }
    if read_p {
        proj_idx.push(schema.index_of("P")?);
    }
    if read_indel {
        proj_idx.push(schema.index_of("indel")?);
    }
    if read_ma {
        proj_idx.push(schema.index_of("multi_allelic")?);
    }
    proj_idx.sort_unstable();
    proj_idx.dedup();

    let rg_rows = builder.metadata().row_group(rg_idx).num_rows() as usize;
    let est_cap = if ref_lookup.is_some() {
        (rg_rows / 6).max(64)
    } else {
        rg_rows
    };

    let mask = ProjectionMask::roots(builder.parquet_schema(), proj_idx);
    let reader = builder
        .with_projection(mask)
        .with_row_groups(vec![rg_idx])
        .with_batch_size(131072)
        .build()?;

    let mut out = ChunkDecoded {
        keys: Vec::with_capacity(est_cap),
        eur_idx: Vec::with_capacity(if ref_lookup.is_some() { est_cap } else { 0 }),
        z: Vec::with_capacity(est_cap),
        n: Vec::with_capacity(est_cap),
        a1: Vec::with_capacity(if a1_name.is_some() { est_cap } else { 0 }),
        a2: Vec::with_capacity(if a2_name.is_some() { est_cap } else { 0 }),
        rsid_strings: Vec::with_capacity(if opts.keep_strings { est_cap } else { 0 }),
        a1_strings: Vec::with_capacity(if opts.keep_strings && a1_name.is_some() { est_cap } else { 0 }),
        a2_strings: Vec::with_capacity(if opts.keep_strings && a2_name.is_some() { est_cap } else { 0 }),
        b: Vec::with_capacity(if opts.keep_extra_cols && has_b { est_cap } else { 0 }),
        se: Vec::with_capacity(if opts.keep_extra_cols && has_se { est_cap } else { 0 }),
        p: Vec::with_capacity(if opts.keep_extra_cols && read_p { est_cap } else { 0 }),
        eaf: Vec::with_capacity(if opts.keep_extra_cols && read_eaf { est_cap } else { 0 }),
        has_b: opts.keep_extra_cols && has_b,
        has_se: opts.keep_extra_cols && has_se,
        has_p: opts.keep_extra_cols && read_p,
        has_eaf: opts.keep_extra_cols && read_eaf,
    };

    for batch in reader {
        let batch = batch?;
        let sc = batch.schema();
        let snp_col = StringCol::from_array(batch.column(sc.index_of(snp_name)?), snp_name)?;
        let z_col = if has_z {
            Some(NumCol::from_array(batch.column(sc.index_of("Z")?), "Z")?)
        } else {
            None
        };
        let b_col = if need_b_se && has_b {
            Some(NumCol::from_array(batch.column(sc.index_of("B")?), "B")?)
        } else {
            None
        };
        let se_col = if need_b_se && has_se {
            Some(NumCol::from_array(batch.column(sc.index_of("SE")?), "SE")?)
        } else {
            None
        };
        let n_col = match actual_n_name {
            Some(nn) => Some(NumCol::from_array(batch.column(sc.index_of(nn)?), nn)?),
            None => None,
        };
        let case_col = if use_case_ctrl_eff_n {
            Some(NumCol::from_array(batch.column(sc.index_of("CaseN")?), "CaseN")?)
        } else {
            None
        };
        let ctrl_col = if use_case_ctrl_eff_n {
            Some(NumCol::from_array(
                batch.column(sc.index_of("ControlN")?),
                "ControlN",
            )?)
        } else {
            None
        };
        let a1_col = match a1_name {
            Some(an) => Some(StringCol::from_array(batch.column(sc.index_of(an)?), an)?),
            None => None,
        };
        let a2_col = match a2_name {
            Some(an) => Some(StringCol::from_array(batch.column(sc.index_of(an)?), an)?),
            None => None,
        };
        let info_col = if read_info {
            Some(NumCol::from_array(batch.column(sc.index_of("INFO")?), "INFO")?)
        } else {
            None
        };
        let eaf_col = if read_eaf {
            Some(NumCol::from_array(batch.column(sc.index_of("EAF")?), "EAF")?)
        } else {
            None
        };
        let p_col = if read_p {
            Some(NumCol::from_array(batch.column(sc.index_of("P")?), "P")?)
        } else {
            None
        };
        let indel_col = if read_indel {
            let arr = batch
                .column(sc.index_of("indel")?)
                .as_any()
                .downcast_ref::<BooleanArray>()
                .context("Expected BooleanArray for indel")?;
            Some((arr, arr.null_count() > 0))
        } else {
            None
        };
        let ma_col = if read_ma {
            let arr = batch
                .column(sc.index_of("multi_allelic")?)
                .as_any()
                .downcast_ref::<BooleanArray>()
                .context("Expected BooleanArray for multi_allelic")?;
            Some((arr, arr.null_count() > 0))
        } else {
            None
        };

        for i in 0..batch.num_rows() {
            let Some(snp_str) = snp_col.get(i) else {
                continue;
            };
            let sb = snp_str.as_bytes();
            if do_munge && !is_valid_rsid(sb) {
                continue;
            }
            let key = snp_key(sb);
            let wi = if let Some(rl) = ref_lookup {
                match rl.lookup(key) {
                    Some(w) => w,
                    None => continue,
                }
            } else {
                u32::MAX
            };

            if let Some((arr, has_nulls)) = indel_col {
                if bool_col_at(arr, has_nulls, i) {
                    continue;
                }
            }
            if let Some((arr, has_nulls)) = ma_col {
                if bool_col_at(arr, has_nulls, i) {
                    continue;
                }
            }
            if do_munge {
                if let (Some(min_info), Some(ref ic)) = (opts.info_min, info_col.as_ref()) {
                    let iv = ic.get_f64(i);
                    if !(iv > min_info) {
                        continue;
                    }
                }
            }
            let eaf_val = eaf_col.as_ref().map(|c| c.get_f64(i));
            if do_munge {
                if let (Some(min_eaf), Some(ev)) = (opts.eaf_min, eaf_val) {
                    if !(ev > min_eaf && ev < 1.0 - min_eaf) {
                        continue;
                    }
                }
            }

            let b_val = b_col.as_ref().map(|c| c.get_f64(i));
            let se_val = se_col.as_ref().map(|c| c.get_f64(i));
            let z_val = match z_col.as_ref().map(|c| c.get_f64(i)) {
                Some(zv) if zv.is_finite() => zv,
                _ => match (b_val, se_val) {
                    (Some(bv), Some(sv)) if bv.is_finite() && sv.is_finite() && sv > 0.0 => bv / sv,
                    _ => continue,
                },
            };
            let n_val = if let Some(ref nc) = n_col {
                nc.get_f64(i)
            } else if let (Some(ref cc), Some(ref kc)) = (&case_col, &ctrl_col) {
                let cn = cc.get_f64(i);
                let kn = kc.get_f64(i);
                if cn.is_finite() && kn.is_finite() && cn > 0.0 && kn > 0.0 {
                    4.0 / (1.0 / cn + 1.0 / kn)
                } else {
                    continue;
                }
            } else {
                continue;
            };
            if !n_val.is_finite() || (do_munge && n_val <= 0.0) {
                continue;
            }

            let a1_s = a1_col.as_ref().and_then(|c| c.get(i));
            let a2_s = a2_col.as_ref().and_then(|c| c.get(i));
            if (a1_col.is_some() && a1_s.is_none_or(|s| s.is_empty()))
                || (a2_col.is_some() && a2_s.is_none_or(|s| s.is_empty()))
            {
                continue;
            }

            out.keys.push(key);
            if ref_lookup.is_some() {
                out.eur_idx.push(wi);
            }
            out.z.push(z_val);
            out.n.push(n_val);
            if let Some(s) = a1_s {
                out.a1.push(allele_key(s.as_bytes()));
                if opts.keep_strings {
                    out.a1_strings.push(s.to_owned());
                }
            }
            if let Some(s) = a2_s {
                out.a2.push(allele_key(s.as_bytes()));
                if opts.keep_strings {
                    out.a2_strings.push(s.to_owned());
                }
            }
            if opts.keep_strings {
                out.rsid_strings.push(snp_str.to_owned());
            }
            if opts.keep_extra_cols {
                if has_b {
                    out.b.push(b_val.unwrap_or(f64::NAN));
                }
                if has_se {
                    out.se.push(se_val.unwrap_or(f64::NAN));
                }
                if read_p {
                    out.p.push(p_col.as_ref().map(|c| c.get_f64(i)).unwrap_or(f64::NAN));
                }
                if read_eaf {
                    out.eaf.push(eaf_val.unwrap_or(f64::NAN));
                }
            }
        }
    }

    Ok(out)
}

fn finalize_decoded_chunks(
    name: String,
    chunks: Vec<ChunkDecoded>,
    opts: &TidyGwasOpts,
    do_munge: bool,
    ref_lookup: Option<RefLookup<'_>>,
) -> Sumstats {
    let tot: usize = chunks.iter().map(|c| c.keys.len()).sum();
    let keep_str = opts.keep_strings;
    let has_alleles = chunks.iter().any(|c| !c.a1.is_empty() && !c.a2.is_empty())
        && chunks.iter().all(|c| {
            c.keys.is_empty()
                || (!c.a1.is_empty()
                    && !c.a2.is_empty()
                    && (!keep_str || (!c.a1_strings.is_empty() && !c.a2_strings.is_empty())))
        });
    let has_eur = ref_lookup.is_some();
    let any_b = opts.keep_extra_cols && chunks.iter().any(|c| c.has_b);
    let any_se = opts.keep_extra_cols && chunks.iter().any(|c| c.has_se);
    let any_p = opts.keep_extra_cols && chunks.iter().any(|c| c.has_p);
    let any_eaf = opts.keep_extra_cols && chunks.iter().any(|c| c.has_eaf);

    let mut keys = Vec::with_capacity(tot);
    let mut eur_idx = Vec::with_capacity(if has_eur { tot } else { 0 });
    let mut z = Vec::with_capacity(tot);
    let mut n = Vec::with_capacity(tot);
    let mut a1 = Vec::with_capacity(if has_alleles { tot } else { 0 });
    let mut a2 = Vec::with_capacity(if has_alleles { tot } else { 0 });
    let mut rsid_str = Vec::with_capacity(if keep_str { tot } else { 0 });
    let mut a1_str = Vec::with_capacity(if keep_str && has_alleles { tot } else { 0 });
    let mut a2_str = Vec::with_capacity(if keep_str && has_alleles { tot } else { 0 });
    let mut b_vec = Vec::with_capacity(if any_b { tot } else { 0 });
    let mut se_vec = Vec::with_capacity(if any_se { tot } else { 0 });
    let mut p_vec = Vec::with_capacity(if any_p { tot } else { 0 });
    let mut eaf_vec = Vec::with_capacity(if any_eaf { tot } else { 0 });

    // Fast L2-resident bitset deduplication when mapped to a WeightsPanel!
    let panel_n = ref_lookup.and_then(|r| r.panel_len());
    let mut seen_bits = panel_n.map(|pn| vec![0u64; (pn + 63) / 64]);
    let mut seen_set = if do_munge && opts.dedup && seen_bits.is_none() {
        Some(FastSet::with_capacity_and_hasher(tot, Default::default()))
    } else {
        None
    };

    for ch in chunks {
        let len = ch.keys.len();
        for i in 0..len {
            let k = ch.keys[i];
            if do_munge && opts.dedup {
                if let Some(ref mut bits) = seen_bits {
                    let wi = ch.eur_idx[i] as usize;
                    let w = wi >> 6;
                    let mask = 1u64 << (wi & 63);
                    if (bits[w] & mask) != 0 {
                        continue;
                    }
                    bits[w] |= mask;
                } else if let Some(ref mut set) = seen_set {
                    if !set.insert(k) {
                        continue;
                    }
                }
            }
            if do_munge && opts.drop_strand_ambig && has_alleles && is_strand_ambig(ch.a1[i], ch.a2[i]) {
                continue;
            }
            keys.push(k);
            if has_eur {
                eur_idx.push(ch.eur_idx[i]);
            }
            z.push(ch.z[i]);
            n.push(ch.n[i]);
            if has_alleles {
                a1.push(ch.a1[i]);
                a2.push(ch.a2[i]);
            }
            if keep_str {
                rsid_str.push(ch.rsid_strings[i].clone());
                if has_alleles {
                    a1_str.push(ch.a1_strings[i].clone());
                    a2_str.push(ch.a2_strings[i].clone());
                }
            }
            if any_b {
                b_vec.push(if ch.has_b { ch.b[i] } else { f64::NAN });
            }
            if any_se {
                se_vec.push(if ch.has_se { ch.se[i] } else { f64::NAN });
            }
            if any_p {
                p_vec.push(if ch.has_p { ch.p[i] } else { f64::NAN });
            }
            if any_eaf {
                eaf_vec.push(if ch.has_eaf { ch.eaf[i] } else { f64::NAN });
            }
        }
    }

    // Global N > round(quantile(N, 0.9) / 1.5) filter
    if do_munge && opts.n_quantile_filter && !n.is_empty() {
        let n_filter = compute_n_quantile_threshold(&n);
        let mut w_idx = 0usize;
        for r_idx in 0..keys.len() {
            if n[r_idx] > n_filter {
                if w_idx != r_idx {
                    keys[w_idx] = keys[r_idx];
                    if has_eur {
                        eur_idx[w_idx] = eur_idx[r_idx];
                    }
                    z[w_idx] = z[r_idx];
                    n[w_idx] = n[r_idx];
                    if has_alleles {
                        a1[w_idx] = a1[r_idx];
                        a2[w_idx] = a2[r_idx];
                    }
                    if keep_str {
                        rsid_str.swap(w_idx, r_idx);
                        if has_alleles {
                            a1_str.swap(w_idx, r_idx);
                            a2_str.swap(w_idx, r_idx);
                        }
                    }
                    if any_b {
                        b_vec[w_idx] = b_vec[r_idx];
                    }
                    if any_se {
                        se_vec[w_idx] = se_vec[r_idx];
                    }
                    if any_p {
                        p_vec[w_idx] = p_vec[r_idx];
                    }
                    if any_eaf {
                        eaf_vec[w_idx] = eaf_vec[r_idx];
                    }
                }
                w_idx += 1;
            }
        }
        keys.truncate(w_idx);
        if has_eur {
            eur_idx.truncate(w_idx);
        }
        z.truncate(w_idx);
        n.truncate(w_idx);
        if has_alleles {
            a1.truncate(w_idx);
            a2.truncate(w_idx);
        }
        if keep_str {
            rsid_str.truncate(w_idx);
            if has_alleles {
                a1_str.truncate(w_idx);
                a2_str.truncate(w_idx);
            }
        }
        if any_b {
            b_vec.truncate(w_idx);
        }
        if any_se {
            se_vec.truncate(w_idx);
        }
        if any_p {
            p_vec.truncate(w_idx);
        }
        if any_eaf {
            eaf_vec.truncate(w_idx);
        }
    }

    Sumstats {
        name,
        keys: RoSlice::from_vec(keys),
        z: RoSlice::from_vec(z),
        n: RoSlice::from_vec(n),
        a1: RoSlice::from_vec(a1),
        a2: RoSlice::from_vec(a2),
        eur_idx: if has_eur {
            Some(RoSlice::from_vec(eur_idx))
        } else {
            None
        },
        hm3_idx: None,
        rsid_strings: if keep_str { Some(rsid_str) } else { None },
        a1_strings: if keep_str && has_alleles {
            Some(a1_str)
        } else {
            None
        },
        a2_strings: if keep_str && has_alleles {
            Some(a2_str)
        } else {
            None
        },
        b: if any_b {
            Some(RoSlice::from_vec(b_vec))
        } else {
            None
        },
        se: if any_se {
            Some(RoSlice::from_vec(se_vec))
        } else {
            None
        },
        p: if any_p {
            Some(RoSlice::from_vec(p_vec))
        } else {
            None
        },
        eaf: if any_eaf {
            Some(RoSlice::from_vec(eaf_vec))
        } else {
            None
        },
    }
}

fn load_parquet_set_parallel(
    files: &[PathBuf],
    trait_name: String,
    opts: &TidyGwasOpts,
    do_munge: bool,
    ref_lookup: Option<RefLookup<'_>>,
) -> Result<Sumstats> {
    let mut jobs: Vec<(&PathBuf, usize)> = Vec::new();
    for fp in files {
        let f = File::open(fp).with_context(|| format!("Failed to open {}", fp.display()))?;
        let bld = ParquetRecordBatchReaderBuilder::try_new(f)?;
        let n_rg = bld.metadata().num_row_groups();
        for rg in 0..n_rg {
            jobs.push((fp, rg));
        }
    }
    let chunks: Vec<ChunkDecoded> = if jobs.len() > 1 && rayon::current_num_threads() > 1 {
        jobs.par_iter()
            .map(|&(fp, rg)| read_parquet_sumstats_rg(fp, rg, opts, do_munge, ref_lookup))
            .collect::<Result<Vec<_>>>()?
    } else {
        jobs.iter()
            .map(|&(fp, rg)| read_parquet_sumstats_rg(fp, rg, opts, do_munge, ref_lookup))
            .collect::<Result<Vec<_>>>()?
    };
    Ok(finalize_decoded_chunks(
        trait_name,
        chunks,
        opts,
        do_munge,
        ref_lookup,
    ))
}

/// High-speed parallel native Rust `from_tidyGWAS()` reader for `tidyGWAS_hivestyle/` directories
/// or single Parquet files.
///
/// Filters on-the-fly against `weights` (using `.wpack` v2 zero-copy lookup) during parallel
/// chromosome/row-group decoding so non-HapMap3 SNPs are discarded immediately, applies QC filters
/// matching `ldsR::from_tidyGWAS()` + `munge()`, and pre-populates `eur_idx`.
pub fn load_tidygwas(
    dir_or_file: &Path,
    weights: &WeightsPanel,
    opts: &TidyGwasOpts,
) -> Result<Sumstats> {
    if dir_or_file.is_file() {
        if dir_or_file.extension().and_then(|s| s.to_str()) == Some("sspack") {
            return load_sspack(dir_or_file);
        }
        return load_parquet_set_parallel(
            &[dir_or_file.to_path_buf()],
            trait_name_from_path(dir_or_file),
            opts,
            true,
            Some(RefLookup::Panel(weights)),
        );
    }

    let target_dir = if dir_or_file.join("tidyGWAS_hivestyle").is_dir() {
        dir_or_file.join("tidyGWAS_hivestyle")
    } else {
        dir_or_file.to_path_buf()
    };
    let mut parquet_files = Vec::new();
    collect_parquet_files(&target_dir, &mut parquet_files)?;
    parquet_files.sort_by_key(|p| hive_chr_sort_key(p));
    if parquet_files.is_empty() {
        bail!("No .parquet files found under {}", target_dir.display());
    }
    load_parquet_set_parallel(
        &parquet_files,
        trait_name_from_path(dir_or_file),
        opts,
        true,
        Some(RefLookup::Panel(weights)),
    )
}

/// Load GWAS sumstats from `.sspack`, `.parquet`, `tidyGWAS_hivestyle/` dir, or `.tsv`/`.sumstats.gz`.
pub fn load_sumstats(
    path: &Path,
    n_col: &str,
    do_munge: bool,
    ref_filter: Option<&FastMap<u64, u32>>,
) -> Result<Sumstats> {
    load_sumstats_inner(path, n_col, do_munge, ref_filter.map(RefLookup::Map))
}

/// Load GWAS sumstats using a `WeightsPanel` directly (zero `FastMap` construction with `.wpack` v2).
pub fn load_sumstats_with_weights(
    path: &Path,
    n_col: &str,
    do_munge: bool,
    weights: Option<&WeightsPanel>,
) -> Result<Sumstats> {
    load_sumstats_inner(path, n_col, do_munge, weights.map(RefLookup::Panel))
}

fn load_sumstats_inner(
    path: &Path,
    n_col: &str,
    do_munge: bool,
    ref_lookup: Option<RefLookup<'_>>,
) -> Result<Sumstats> {
    if path.extension().and_then(|s| s.to_str()) == Some("sspack") {
        return load_sspack(path);
    }
    let opts = TidyGwasOpts {
        n_col: n_col.to_string(),
        ..Default::default()
    };
    if path.is_dir() {
        let target_dir = if path.join("tidyGWAS_hivestyle").is_dir() {
            path.join("tidyGWAS_hivestyle")
        } else {
            path.to_path_buf()
        };
        let mut parquet_files = Vec::new();
        collect_parquet_files(&target_dir, &mut parquet_files)?;
        parquet_files.sort_by_key(|p| hive_chr_sort_key(p));
        if parquet_files.is_empty() {
            bail!("No .parquet files found under {}", target_dir.display());
        }
        return load_parquet_set_parallel(
            &parquet_files,
            trait_name_from_path(path),
            &opts,
            true,
            ref_lookup,
        );
    }
    if path.extension().and_then(|s| s.to_str()) == Some("parquet") {
        return load_parquet_set_parallel(
            &[path.to_path_buf()],
            trait_name_from_path(path),
            &opts,
            do_munge,
            ref_lookup,
        );
    }
    load_sumstats_tsv_inner(path, n_col, do_munge, ref_lookup)
}

fn collect_parquet_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    for entry in std::fs::read_dir(dir)? {
        let p = entry?.path();
        if p.is_dir() {
            collect_parquet_files(&p, out)?;
        } else if p.extension().and_then(|s| s.to_str()) == Some("parquet") {
            out.push(p);
        }
    }
    Ok(())
}

fn load_sumstats_tsv_inner(
    path: &Path,
    n_col: &str,
    do_munge: bool,
    ref_lookup: Option<RefLookup<'_>>,
) -> Result<Sumstats> {
    let f = File::open(path).with_context(|| format!("Failed to open {}", path.display()))?;
    let is_gz = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|e| e.eq_ignore_ascii_case("gz"))
        .unwrap_or(false);
    let reader: Box<dyn Read> = if is_gz {
        Box::new(MultiGzDecoder::new(f))
    } else {
        Box::new(f)
    };
    let mut br = BufReader::with_capacity(1 << 20, reader);
    let mut header = String::new();
    br.read_line(&mut header)?;
    let cols: Vec<&str> = header.split_whitespace().collect();
    let find = |names: &[&str]| -> Option<usize> {
        for &cand in names {
            if let Some(i) = cols.iter().position(|c| c.eq_ignore_ascii_case(cand)) {
                return Some(i);
            }
        }
        None
    };
    let i_snp = find(&["SNP", "RSID"]).context("TSV sumstats missing SNP/RSID column")?;
    let i_z = find(&["Z"]);
    let i_b = find(&["B", "BETA"]);
    let i_se = find(&["SE"]);
    if i_z.is_none() && (i_b.is_none() || i_se.is_none()) {
        bail!("TSV sumstats missing Z (and B/SE fallback)");
    }
    let i_n = find(&[n_col, "N", "EffectiveN"]).context("TSV sumstats missing N column")?;
    let i_a1 = find(&["A1", "EffectAllele"]);
    let i_a2 = find(&["A2", "OtherAllele"]);
    let i_info = if do_munge { find(&["INFO"]) } else { None };
    let i_eaf = if do_munge { find(&["EAF"]) } else { None };

    let min_cols = [Some(i_snp), Some(i_n), i_z, i_b, i_se]
        .into_iter()
        .flatten()
        .max()
        .unwrap_or(0);

    let mut keys = Vec::new();
    let mut z = Vec::new();
    let mut n = Vec::new();
    let mut a1 = Vec::new();
    let mut a2 = Vec::new();
    let mut info = Vec::new();
    let mut eaf = Vec::new();
    let mut valid_rsid = Vec::new();
    let mut line = String::new();

    while br.read_line(&mut line)? > 0 {
        let toks: Vec<&str> = line.split_whitespace().collect();
        if toks.len() <= min_cols {
            line.clear();
            continue;
        }
        let zv: f64 = match i_z.and_then(|iz| toks[iz].parse::<f64>().ok()) {
            Some(v) if v.is_finite() => v,
            _ => match (
                i_b.and_then(|ib| toks[ib].parse::<f64>().ok()),
                i_se.and_then(|is| toks[is].parse::<f64>().ok()),
            ) {
                (Some(bv), Some(sv)) if bv.is_finite() && sv.is_finite() && sv > 0.0 => bv / sv,
                _ => {
                    line.clear();
                    continue;
                }
            },
        };
        let nv: f64 = match toks[i_n].parse::<f64>() {
            Ok(v) if v.is_finite() => v,
            _ => {
                line.clear();
                continue;
            }
        };
        let sb = toks[i_snp].as_bytes();
        keys.push(snp_key(sb));
        z.push(zv);
        n.push(nv);
        if let Some(i) = i_a1 {
            a1.push(allele_key(toks[i].as_bytes()));
        }
        if let Some(i) = i_a2 {
            a2.push(allele_key(toks[i].as_bytes()));
        }
        if let Some(i) = i_info {
            info.push(toks[i].parse().unwrap_or(f64::NAN));
        }
        if let Some(i) = i_eaf {
            eaf.push(toks[i].parse().unwrap_or(f64::NAN));
        }
        if do_munge {
            valid_rsid.push(is_valid_rsid(sb));
        }
        line.clear();
    }

    let name = trait_name_from_path(path);
    if do_munge {
        Ok(munge_sumstats_inner(
            name,
            keys,
            z,
            n,
            a1,
            a2,
            valid_rsid,
            i_info.map(|_| info),
            i_eaf.map(|_| eaf),
            ref_lookup,
            Some(0.9),
            Some(0.01),
        ))
    } else {
        Ok(Sumstats::from_arrays(name, keys, z, n, a1, a2))
    }
}

/// Exact port of `ldsR::munge()`.
#[allow(clippy::too_many_arguments)]
pub fn munge_sumstats(
    name: String,
    keys: Vec<u64>,
    z: Vec<f64>,
    n: Vec<f64>,
    a1: Vec<u64>,
    a2: Vec<u64>,
    valid_rsid: Vec<bool>,
    info: Option<Vec<f64>>,
    eaf: Option<Vec<f64>>,
    ref_filter: Option<&FastMap<u64, u32>>,
) -> Sumstats {
    munge_sumstats_inner(
        name,
        keys,
        z,
        n,
        a1,
        a2,
        valid_rsid,
        info,
        eaf,
        ref_filter.map(RefLookup::Map),
        Some(0.9),
        Some(0.01),
    )
}

/// Exact port of `ldsR::munge()` using `WeightsPanel::lookup()` (zero `FastMap` construction on `.wpack` v2)
/// and configurable `info_min` / `eaf_min` thresholds.
#[allow(clippy::too_many_arguments)]
pub fn munge_sumstats_with_weights(
    name: String,
    keys: Vec<u64>,
    z: Vec<f64>,
    n: Vec<f64>,
    a1: Vec<u64>,
    a2: Vec<u64>,
    valid_rsid: Vec<bool>,
    info: Option<Vec<f64>>,
    eaf: Option<Vec<f64>>,
    weights: Option<&WeightsPanel>,
    info_min: Option<f64>,
    eaf_min: Option<f64>,
) -> Sumstats {
    munge_sumstats_inner(
        name,
        keys,
        z,
        n,
        a1,
        a2,
        valid_rsid,
        info,
        eaf,
        weights.map(RefLookup::Panel),
        info_min,
        eaf_min,
    )
}

#[allow(clippy::too_many_arguments)]
fn munge_sumstats_inner(
    name: String,
    keys: Vec<u64>,
    z: Vec<f64>,
    n: Vec<f64>,
    a1: Vec<u64>,
    a2: Vec<u64>,
    valid_rsid: Vec<bool>,
    info: Option<Vec<f64>>,
    eaf: Option<Vec<f64>>,
    ref_lookup: Option<RefLookup<'_>>,
    info_min: Option<f64>,
    eaf_min: Option<f64>,
) -> Sumstats {
    let mut seen: FastSet<u64> = FastSet::with_capacity_and_hasher(keys.len(), Default::default());
    let mut keep_idx = Vec::with_capacity(keys.len());
    let mut keep_eur = Vec::with_capacity(if ref_lookup.is_some() { keys.len() } else { 0 });
    let has_alleles = a1.len() == keys.len() && a2.len() == keys.len();

    for i in 0..keys.len() {
        if !z[i].is_finite() || !n[i].is_finite() || n[i] <= 0.0 {
            continue;
        }
        let wi = if let Some(rl) = ref_lookup {
            match rl.lookup(keys[i]) {
                Some(w) => w,
                None => continue,
            }
        } else {
            u32::MAX
        };
        if !valid_rsid[i] {
            continue;
        }
        if let (Some(min_i), Some(ref iv)) = (info_min, &info) {
            if !(iv[i] > min_i) {
                continue;
            }
        }
        if let (Some(min_e), Some(ref ev)) = (eaf_min, &eaf) {
            if !(ev[i] > min_e && ev[i] < 1.0 - min_e) {
                continue;
            }
        }
        if !seen.insert(keys[i]) {
            continue;
        }
        if has_alleles && is_strand_ambig(a1[i], a2[i]) {
            continue;
        }
        keep_idx.push(i);
        if ref_lookup.is_some() {
            keep_eur.push(wi);
        }
    }

    // Filter N > round(quantile(N, 0.9) / 1.5) (R quantile type 7) in O(N)
    let n_vals: Vec<f64> = keep_idx.iter().map(|&i| n[i]).collect();
    let n_filter = compute_n_quantile_threshold(&n_vals);

    let mut out_k = Vec::with_capacity(keep_idx.len());
    let mut out_z = Vec::with_capacity(keep_idx.len());
    let mut out_n = Vec::with_capacity(keep_idx.len());
    let mut out_a1 = Vec::with_capacity(if has_alleles { keep_idx.len() } else { 0 });
    let mut out_a2 = Vec::with_capacity(if has_alleles { keep_idx.len() } else { 0 });
    let mut out_eur = Vec::with_capacity(if ref_lookup.is_some() { keep_idx.len() } else { 0 });
    for (pos, &i) in keep_idx.iter().enumerate() {
        if n[i] > n_filter {
            out_k.push(keys[i]);
            out_z.push(z[i]);
            out_n.push(n[i]);
            if has_alleles {
                out_a1.push(a1[i]);
                out_a2.push(a2[i]);
            }
            if ref_lookup.is_some() {
                out_eur.push(keep_eur[pos]);
            }
        }
    }

    let mut ss = Sumstats::from_arrays(name, out_k, out_z, out_n, out_a1, out_a2);
    if ref_lookup.is_some() {
        ss.eur_idx = Some(RoSlice::from_vec(out_eur));
    }
    ss
}

/// Helper: read `(selected_names, snp_keys, selected_ld_cols)` from one Parquet file with column projection & parallel row groups.
fn read_ld_parquet_cols(
    ld_path: &Path,
    wanted_names: Option<&[String]>,
) -> Result<(Vec<String>, Vec<u64>, Vec<Vec<f64>>)> {
    let ld_file = File::open(ld_path).with_context(|| format!("Failed to open {}", ld_path.display()))?;
    let lb = ParquetRecordBatchReaderBuilder::try_new(ld_file)?;
    let n_ld_rows = lb.metadata().file_metadata().num_rows() as usize;
    let ld_schema = lb.schema().clone();
    let i_snp = ld_schema.index_of("SNP").context("ld parquet missing SNP")?;

    let (selected_names, proj_indices): (Vec<String>, Vec<usize>) = if let Some(wanted) = wanted_names {
        let mut names = Vec::with_capacity(wanted.len());
        let mut idxs = Vec::with_capacity(wanted.len() + 1);
        idxs.push(i_snp);
        for w in wanted {
            if let Ok(ci) = ld_schema.index_of(w) {
                names.push(w.clone());
                idxs.push(ci);
            }
        }
        (names, idxs)
    } else {
        let mut names = Vec::new();
        let mut idxs = vec![i_snp];
        for (ci, field) in ld_schema.fields().iter().enumerate() {
            if ci != i_snp {
                names.push(field.name().clone());
                idxs.push(ci);
            }
        }
        (names, idxs)
    };

    if selected_names.is_empty() {
        return Ok((Vec::new(), Vec::new(), Vec::new()));
    }

    let n_rg = lb.metadata().num_row_groups();
    let n_sel = selected_names.len();
    let (snp_keys_vec, ld_vecs) = if n_rg >= 2 && rayon::current_num_threads() > 1 {
        let rg_parts: Vec<(Vec<u64>, Vec<Vec<f64>>)> = (0..n_rg)
            .into_par_iter()
            .map(|rg| -> Result<(Vec<u64>, Vec<Vec<f64>>)> {
                let f = File::open(ld_path)?;
                let bld = ParquetRecordBatchReaderBuilder::try_new(f)?;
                let rg_rows = bld.metadata().row_group(rg).num_rows() as usize;
                let mask = ProjectionMask::roots(bld.parquet_schema(), proj_indices.clone());
                let rdr = bld
                    .with_projection(mask)
                    .with_row_groups(vec![rg])
                    .with_batch_size(131072)
                    .build()?;
                let mut ks = Vec::with_capacity(rg_rows);
                let mut cols: Vec<Vec<f64>> = (0..n_sel).map(|_| Vec::with_capacity(rg_rows)).collect();
                for batch in rdr {
                    let b = batch?;
                    let b_schema = b.schema();
                    let bi_snp = b_schema.index_of("SNP")?;
                    col_to_snp_keys_into(b.column(bi_snp), &mut ks)?;
                    for (k, nm) in selected_names.iter().enumerate() {
                        let ci = b_schema.index_of(nm)?;
                        col_to_f64_into(b.column(ci), &mut cols[k])?;
                    }
                }
                Ok((ks, cols))
            })
            .collect::<Result<Vec<_>>>()?;

        let mut ks = Vec::with_capacity(n_ld_rows);
        let mut cols: Vec<Vec<f64>> = (0..n_sel).map(|_| Vec::with_capacity(n_ld_rows)).collect();
        for (mut pks, mut pcols) in rg_parts {
            ks.append(&mut pks);
            for k in 0..n_sel {
                cols[k].append(&mut pcols[k]);
            }
        }
        (ks, cols)
    } else {
        let mask = ProjectionMask::roots(lb.parquet_schema(), proj_indices);
        let rdr = lb.with_projection(mask).with_batch_size(131072).build()?;
        let mut ks = Vec::with_capacity(n_ld_rows);
        let mut cols: Vec<Vec<f64>> = (0..n_sel).map(|_| Vec::with_capacity(n_ld_rows)).collect();
        for batch in rdr {
            let b = batch?;
            let b_schema = b.schema();
            let bi_snp = b_schema.index_of("SNP")?;
            col_to_snp_keys_into(b.column(bi_snp), &mut ks)?;
            for (k, nm) in selected_names.iter().enumerate() {
                let ci = b_schema.index_of(nm)?;
                col_to_f64_into(b.column(ci), &mut cols[k])?;
            }
        }
        (ks, cols)
    };

    Ok((selected_names, snp_keys_vec, ld_vecs))
}

/// Read `ldsR` v2 `annot_ref_bits.parquet`: returns map of `annot -> Bitset` for any wanted columns present.
fn load_annot_ref_bits_map(
    bits_path: &Path,
    col_names: &[String],
) -> Result<(HashMap<String, CommonAnnotCol>, usize)> {
    let f = File::open(bits_path).with_context(|| format!("Failed to open {}", bits_path.display()))?;
    let bld = ParquetRecordBatchReaderBuilder::try_new(f)?;
    let rdr = bld.with_batch_size(256).build()?;

    let wanted: HashSet<&str> = col_names.iter().map(|s| s.as_str()).collect();
    let mut found: HashMap<String, CommonAnnotCol> = HashMap::with_capacity(col_names.len());
    let mut n_common_out = 0usize;

    for batch in rdr {
        let b = batch?;
        let sc = b.schema();
        let names = StringCol::from_array(b.column(sc.index_of("annot")?), "annot")?;
        let n_comm = NumCol::from_array(b.column(sc.index_of("n_common")?), "n_common")?;
        let bits_arr = b
            .column(sc.index_of("bits")?)
            .as_any()
            .downcast_ref::<BinaryArray>()
            .context("annot_ref_bits.parquet: bits must be Binary")?;

        for i in 0..b.num_rows() {
            let Some(nm) = names.get(i) else {
                continue;
            };
            if !wanted.contains(nm) {
                continue;
            }
            n_common_out = n_comm.get_f64(i) as usize;
            let raw = bits_arr.value(i);
            let n_words = (n_common_out + 63) / 64;
            let mut words = vec![0u64; n_words];
            let n_copy = raw.len().min(n_words * 8);
            unsafe {
                std::ptr::copy_nonoverlapping(raw.as_ptr(), words.as_mut_ptr() as *mut u8, n_copy);
            }
            found.insert(nm.to_string(), CommonAnnotCol::Bitset(RoSlice::from_vec(words)));
        }
    }

    Ok((found, n_common_out))
}

#[derive(Clone, Copy)]
enum CommonMaskRef<'a> {
    Bools(&'a [bool], usize),
    Bitmask(&'a CommonSnpsBitmask),
    /// All rows in `annot_ref.parquet` are already restricted to common SNPs (`ldsr_common_only = true`).
    AllCommon(usize),
}

impl<'a> CommonMaskRef<'a> {
    #[inline]
    fn n_common(&self) -> usize {
        match self {
            CommonMaskRef::Bools(_, nc) => *nc,
            CommonMaskRef::Bitmask(bm) => bm.n_common,
            CommonMaskRef::AllCommon(nc) => *nc,
        }
    }

    #[inline]
    fn total_len(&self) -> usize {
        match self {
            CommonMaskRef::Bools(b, _) => b.len(),
            CommonMaskRef::Bitmask(bm) => bm.n_total,
            CommonMaskRef::AllCommon(nc) => *nc,
        }
    }

    #[inline]
    fn is_common(&self, idx: usize) -> bool {
        match self {
            CommonMaskRef::Bools(b, _) => b[idx],
            CommonMaskRef::Bitmask(bm) => bm.is_common(idx),
            CommonMaskRef::AllCommon(_) => true,
        }
    }
}

fn is_annot_ref_common_only(ar_path: &Path) -> bool {
    let Ok(f) = File::open(ar_path) else {
        return false;
    };
    let Ok(bld) = ParquetRecordBatchReaderBuilder::try_new(f) else {
        return false;
    };
    let Some(kvs) = bld.metadata().file_metadata().key_value_metadata() else {
        return false;
    };
    kvs.iter()
        .any(|kv| kv.key == "ldsr_common_only" && kv.value.as_deref() == Some("true"))
}

/// Load an `ldsR` v1 Parquet dir (`ld.parquet` + `annot.parquet` + `annot_ref.parquet`),
/// an `ldsR` v2 sharded Float32 Parquet dir (`annot.parquet` with `shard` + `ld/shard_*.parquet` + `annot_ref_bits.parquet` / `annot_ref.parquet`),
/// OR a zero-copy `.ldsrpack` binary!
pub fn load_ld_dir(
    path: &Path,
    subset_annots: Option<&[String]>,
    need_overlap: bool,
    common_mask: Option<(&[bool], usize)>,
) -> Result<LdDirData> {
    let cm = common_mask.map(|(b, n)| CommonMaskRef::Bools(b, n));
    load_ld_dir_inner(path, subset_annots, need_overlap, cm)
}

/// Same as `load_ld_dir()`, accepting a zero-copy `CommonSnpsBitmask` (`< 0.1 ms` load).
pub fn load_ld_dir_with_bitmask(
    path: &Path,
    subset_annots: Option<&[String]>,
    need_overlap: bool,
    common_bitmask: Option<&CommonSnpsBitmask>,
) -> Result<LdDirData> {
    let cm = common_bitmask.map(CommonMaskRef::Bitmask);
    load_ld_dir_inner(path, subset_annots, need_overlap, cm)
}

fn load_ld_dir_inner(
    path: &Path,
    subset_annots: Option<&[String]>,
    need_overlap: bool,
    common_mask: Option<CommonMaskRef<'_>>,
) -> Result<LdDirData> {
    if path.extension().and_then(|s| s.to_str()) == Some("ldsrpack") || (path.is_file() && !path.is_dir()) {
        return load_ldsrpack(path, subset_annots, need_overlap);
    }

    // 1. Read annot.parquet (annot, m50/M_5_50, m/M, optional shard [Utf8 or Int32])
    let annot_path = path.join("annot.parquet");
    let annot_file = File::open(&annot_path)
        .with_context(|| format!("Failed to open {}", annot_path.display()))?;
    let ab = ParquetRecordBatchReaderBuilder::try_new(annot_file)?;
    let ar = ab.build()?;
    let mut annot_order: Vec<String> = Vec::new();
    let mut annot_map: HashMap<String, (f64, f64, Option<String>)> = HashMap::new();
    let mut has_shards = false;
    for batch in ar {
        let b = batch?;
        let sc = b.schema();
        let names_col = StringCol::from_array(b.column(sc.index_of("annot")?), "annot")?;
        let mut m50_v = Vec::new();
        let mut m_v = Vec::new();
        let m50_idx = sc
            .index_of("m50")
            .or_else(|_| sc.index_of("M_5_50"))
            .context("annot.parquet missing m50 / M_5_50 column")?;
        col_to_f64_into(b.column(m50_idx), &mut m50_v)?;
        if let Ok(mi) = sc.index_of("m").or_else(|_| sc.index_of("M")) {
            col_to_f64_into(b.column(mi), &mut m_v)?;
        } else {
            m_v = m50_v.clone();
        }

        let shard_idx = sc.index_of("shard").ok();
        let shard_str = shard_idx.and_then(|si| StringCol::from_array(b.column(si), "shard").ok());
        let shard_num = if shard_str.is_none() {
            shard_idx.and_then(|si| NumCol::from_array(b.column(si), "shard").ok())
        } else {
            None
        };
        if shard_str.is_some() || shard_num.is_some() {
            has_shards = true;
        }
        for i in 0..b.num_rows() {
            let nm = names_col.get(i).unwrap_or("").to_string();
            let sh = if let Some(ref ss) = shard_str {
                ss.get(i).map(|s| s.to_string())
            } else if let Some(ref sn) = shard_num {
                let s_id = sn.get_f64(i);
                if s_id.is_finite() {
                    Some(format!("ld/shard_{:03}.parquet", s_id.round() as i64))
                } else {
                    None
                }
            } else {
                None
            };
            annot_order.push(nm.clone());
            annot_map.insert(nm, (m50_v[i], m_v[i], sh));
        }
    }

    let subset_set: Option<HashSet<&str>> = subset_annots.map(|s| s.iter().map(|x| x.as_str()).collect());

    // 2. Read LD scores: either sharded v2 (`ld/shard_*.parquet`) or single-file `ld.parquet`
    let (selected_names, snp_keys_vec, ld_vecs) = if has_shards && !path.join("ld.parquet").exists() {
        let mut shard_order: Vec<String> = Vec::new();
        let mut by_shard: HashMap<String, Vec<String>> = HashMap::new();
        for nm in &annot_order {
            if let Some(ref ss) = subset_set {
                if !ss.contains(nm.as_str()) {
                    continue;
                }
            }
            if let Some((_, _, Some(ref sh))) = annot_map.get(nm) {
                if !by_shard.contains_key(sh) {
                    shard_order.push(sh.clone());
                }
                by_shard.entry(sh.clone()).or_default().push(nm.clone());
            }
        }
        if shard_order.is_empty() {
            (Vec::new(), Vec::new(), Vec::new())
        } else {
            let shard_results: Vec<(Vec<String>, Vec<u64>, Vec<Vec<f64>>)> = shard_order
                .par_iter()
                .map(|sh| {
                    let sp = path.join(sh);
                    read_ld_parquet_cols(&sp, Some(&by_shard[sh]))
                })
                .collect::<Result<Vec<_>>>()?;

            let mut all_names = Vec::new();
            let mut all_cols = Vec::new();
            let mut snp_keys = Vec::new();
            for (idx, (mut nms, ks, mut cols)) in shard_results.into_iter().enumerate() {
                if idx == 0 {
                    snp_keys = ks;
                }
                all_names.append(&mut nms);
                all_cols.append(&mut cols);
            }
            (all_names, snp_keys, all_cols)
        }
    } else {
        let ld_path = path.join("ld.parquet");
        let wanted_vec: Option<Vec<String>> = subset_annots.map(|s| s.to_vec());
        let ld_file = File::open(&ld_path).with_context(|| format!("Failed to open {}", ld_path.display()))?;
        let lb = ParquetRecordBatchReaderBuilder::try_new(ld_file)?;
        let ld_schema = lb.schema().clone();
        let ordered_wanted: Option<Vec<String>> = wanted_vec.map(|_| {
            let ss = subset_set.as_ref().unwrap();
            ld_schema
                .fields()
                .iter()
                .filter(|f| f.name() != "SNP" && ss.contains(f.name().as_str()))
                .map(|f| f.name().clone())
                .collect()
        });
        read_ld_parquet_cols(&ld_path, ordered_wanted.as_deref())?
    };

    if selected_names.is_empty() {
        return Ok(LdDirData {
            annot_names: Vec::new(),
            m50: Vec::new(),
            m: Vec::new(),
            aligned_to_hm3: false,
            snp_keys: Some(RoSlice::from_vec(Vec::new())),
            ld_cols: Vec::new(),
            common_annots: if need_overlap { Some(Vec::new()) } else { None },
            n_common_snps: common_mask.map(|cm| cm.n_common()).unwrap_or(0),
            intra_overlap: None,
        });
    }

    let mut m50 = Vec::with_capacity(selected_names.len());
    let mut m = Vec::with_capacity(selected_names.len());
    for nm in &selected_names {
        let &(v50, vm, _) = annot_map
            .get(nm)
            .with_context(|| format!("Annotation '{}' in LD parquet missing from annot.parquet", nm))?;
        m50.push(v50);
        m.push(vm);
    }

    // 3. Optional overlap reference: combine v2 `annot_ref_bits.parquet` (binary) and
    //    `annot_ref.parquet` (non-binary or v1 fallback), preserving `selected_names` order!
    let (common_annots, n_common_snps) = if need_overlap {
        let bits_path = path.join("annot_ref_bits.parquet");
        let ar_path = path.join("annot_ref.parquet");
        let (mut bits_map, mut n_common_out) = if bits_path.exists() {
            load_annot_ref_bits_map(&bits_path, &selected_names)?
        } else {
            (HashMap::new(), 0usize)
        };

        let missing: Vec<String> = selected_names
            .iter()
            .filter(|nm| !bits_map.contains_key(nm.as_str()))
            .cloned()
            .collect();

        let mut ar_map: HashMap<String, CommonAnnotCol> = HashMap::new();
        if !missing.is_empty() {
            if !ar_path.exists() {
                bail!(
                    "Annotations {:?} missing from {} and {} does not exist",
                    missing,
                    bits_path.display(),
                    ar_path.display()
                );
            }
            let f_ar = File::open(&ar_path)?;
            let b_ar = ParquetRecordBatchReaderBuilder::try_new(f_ar)?;
            let ar_rows = b_ar.metadata().file_metadata().num_rows() as usize;
            let mask_ref = if is_annot_ref_common_only(&ar_path)
                || (n_common_out > 0 && ar_rows == n_common_out && common_mask.is_none_or(|c| ar_rows != c.total_len()))
            {
                n_common_out = ar_rows;
                CommonMaskRef::AllCommon(ar_rows)
            } else {
                let cm = common_mask.context(
                    "common_snps.parquet/.bitmask required for v1 annot_ref.parquet",
                )?;
                n_common_out = cm.n_common();
                cm
            };
            let cols = load_annot_ref_common_cols_inner(&ar_path, &missing, mask_ref)?;
            for (nm, col) in missing.into_iter().zip(cols.into_iter()) {
                ar_map.insert(nm, col);
            }
        }

        let mut combined = Vec::with_capacity(selected_names.len());
        for nm in &selected_names {
            if let Some(c) = bits_map.remove(nm) {
                combined.push(c);
            } else if let Some(c) = ar_map.remove(nm) {
                combined.push(c);
            } else {
                bail!("Annotation '{}' missing overlap column", nm);
            }
        }
        (Some(combined), n_common_out)
    } else {
        (None, 0)
    };

    Ok(LdDirData {
        annot_names: selected_names,
        m50,
        m,
        aligned_to_hm3: false,
        snp_keys: Some(RoSlice::from_vec(snp_keys_vec)),
        ld_cols: ld_vecs.into_iter().map(RoSlice::from_vec).collect(),
        common_annots,
        n_common_snps,
        intra_overlap: None,
    })
}

fn read_snp_strings_filtered(
    parquet_path: &Path,
    filter: Option<CommonMaskRef<'_>>,
) -> Result<Vec<String>> {
    let sf = File::open(parquet_path)
        .with_context(|| format!("Failed to open {}", parquet_path.display()))?;
    let sb = ParquetRecordBatchReaderBuilder::try_new(sf)?;
    let i_snp = sb.schema().index_of("SNP").context("Missing SNP column")?;
    let mask = ProjectionMask::roots(sb.parquet_schema(), [i_snp]);
    let srdr = sb.with_projection(mask).with_batch_size(131072).build()?;
    let mut out = Vec::new();
    let mut row_idx = 0usize;
    for batch in srdr {
        let b = batch?;
        let sc = StringCol::from_array(b.column(0), "SNP")?;
        for i in 0..b.num_rows() {
            let keep = filter.map(|cm| cm.is_common(row_idx)).unwrap_or(true);
            row_idx += 1;
            if keep {
                out.push(sc.get(i).unwrap_or("").to_string());
            }
        }
    }
    Ok(out)
}

/// Convert an `ldsR` v1 (or v2) Parquet directory into the scalable `ldsR` v2 format:
/// - `annot.parquet`: (`annot`, `m50`, `m`, `shard`, `is_binary`)
/// - `ld/shard_NNN.parquet`: `SNP` (Utf8) + up to `shard_size` `Float32` LD columns (`BYTE_STREAM_SPLIT` + `Zstd(3)`)
/// - `annot_ref_bits.parquet`: binary `{0,1}` annotations (`annot`, `n_common`, `bits` Binary, `Zstd(3)`)
/// - `annot_ref.parquet`: non-binary annotations (`ldsr_common_only=true`, `Int32` if exact integer else `Float64`)
pub fn convert_to_ldsr_v2(
    src_dir: &Path,
    out_dir: &Path,
    common_mask: Option<(&[bool], usize)>,
    shard_size: usize,
) -> Result<(usize, usize)> {
    let cm = common_mask.map(|(b, n)| CommonMaskRef::Bools(b, n));
    convert_to_ldsr_v2_inner(src_dir, out_dir, cm, shard_size)
}

/// Same as `convert_to_ldsr_v2()`, accepting a zero-copy `CommonSnpsBitmask`.
pub fn convert_to_ldsr_v2_bitmask(
    src_dir: &Path,
    out_dir: &Path,
    common_bitmask: Option<&CommonSnpsBitmask>,
    shard_size: usize,
) -> Result<(usize, usize)> {
    let cm = common_bitmask.map(CommonMaskRef::Bitmask);
    convert_to_ldsr_v2_inner(src_dir, out_dir, cm, shard_size)
}

fn convert_to_ldsr_v2_inner(
    src_dir: &Path,
    out_dir: &Path,
    common_mask: Option<CommonMaskRef<'_>>,
    shard_size: usize,
) -> Result<(usize, usize)> {
    let shard_size = shard_size.max(1);
    let src_bits = src_dir.join("annot_ref_bits.parquet");
    let src_ar = src_dir.join("annot_ref.parquet");
    let need_ov = src_bits.exists()
        || (src_ar.exists() && (common_mask.is_some() || is_annot_ref_common_only(&src_ar)));

    let ld_data = load_ld_dir_inner(src_dir, None, need_ov, common_mask)?;
    let n_annot = ld_data.annot_names.len();

    // Read original SNP string column from src_dir/ld.parquet or first v2 shard
    let src_ld_path = if src_dir.join("ld.parquet").exists() {
        src_dir.join("ld.parquet")
    } else {
        src_dir.join("ld/shard_000.parquet")
    };
    let snp_strings = read_snp_strings_filtered(&src_ld_path, None)?;

    let ld_sub = out_dir.join("ld");
    std::fs::create_dir_all(&ld_sub)?;

    // Write LD shards in parallel (Float32 + BYTE_STREAM_SPLIT + Zstd(3))
    let n_shards = if n_annot == 0 {
        0
    } else {
        (n_annot + shard_size - 1) / shard_size
    };
    let snp_arc = Arc::new(StringArray::from(snp_strings)) as ArrayRef;
    let shard_names: Vec<String> = (0..n_shards)
        .map(|s| format!("ld/shard_{:03}.parquet", s))
        .collect();

    (0..n_shards)
        .into_par_iter()
        .try_for_each(|s| -> Result<()> {
            let c0 = s * shard_size;
            let c1 = (c0 + shard_size).min(n_annot);
            let mut fields = Vec::with_capacity(1 + (c1 - c0));
            fields.push(Field::new("SNP", DataType::Utf8, false));
            let mut cols: Vec<ArrayRef> = Vec::with_capacity(1 + (c1 - c0));
            cols.push(snp_arc.clone());

            let mut props_b = WriterProperties::builder()
                .set_compression(ParquetCompression::ZSTD(ZstdLevel::try_new(3)?))
                .set_max_row_group_size(250_000)
                .set_column_dictionary_enabled(ColumnPath::new(vec!["SNP".to_string()]), false);

            for c in c0..c1 {
                let nm = &ld_data.annot_names[c];
                fields.push(Field::new(nm, DataType::Float32, false));
                let f32_v: Vec<f32> = ld_data.ld_cols[c].iter().map(|&v| v as f32).collect();
                cols.push(Arc::new(Float32Array::from(f32_v)) as ArrayRef);
                let cp = ColumnPath::new(vec![nm.clone()]);
                props_b = props_b
                    .set_column_dictionary_enabled(cp.clone(), false)
                    .set_column_encoding(cp, Encoding::BYTE_STREAM_SPLIT);
            }

            let schema = Arc::new(Schema::new(fields));
            let batch = RecordBatch::try_new(schema.clone(), cols)?;
            let out_p = out_dir.join(&shard_names[s]);
            let f = File::create(&out_p)?;
            let mut w = ArrowWriter::try_new(f, schema, Some(props_b.build()))?;
            w.write(&batch)?;
            w.close()?;
            Ok(())
        })?;

    let is_binary_flags: Vec<bool> = match &ld_data.common_annots {
        Some(cols) => cols
            .iter()
            .map(|c| matches!(c, CommonAnnotCol::Bitset(_)))
            .collect(),
        None => vec![true; n_annot],
    };

    // Write annot.parquet (annot, m50, m, shard, is_binary)
    let mut annot_shards = Vec::with_capacity(n_annot);
    for c in 0..n_annot {
        annot_shards.push(shard_names[c / shard_size].clone());
    }
    let annot_schema = Arc::new(Schema::new(vec![
        Field::new("annot", DataType::Utf8, false),
        Field::new("m50", DataType::Float64, false),
        Field::new("m", DataType::Float64, false),
        Field::new("shard", DataType::Utf8, false),
        Field::new("is_binary", DataType::Boolean, false),
    ]));
    let annot_batch = RecordBatch::try_new(
        annot_schema.clone(),
        vec![
            Arc::new(StringArray::from(ld_data.annot_names.clone())) as ArrayRef,
            Arc::new(Float64Array::from(ld_data.m50.clone())) as ArrayRef,
            Arc::new(Float64Array::from(ld_data.m.clone())) as ArrayRef,
            Arc::new(StringArray::from(annot_shards)) as ArrayRef,
            Arc::new(BooleanArray::from(is_binary_flags)) as ArrayRef,
        ],
    )?;
    let af = File::create(out_dir.join("annot.parquet"))?;
    let mut aw = ArrowWriter::try_new(
        af,
        annot_schema,
        Some(
            WriterProperties::builder()
                .set_compression(ParquetCompression::ZSTD(ZstdLevel::try_new(3)?))
                .build(),
        ),
    )?;
    aw.write(&annot_batch)?;
    aw.close()?;

    // Write annot_ref_bits.parquet for binary columns AND annot_ref.parquet for non-binary columns
    if let Some(ref cols) = ld_data.common_annots {
        let mut bit_names: Vec<String> = Vec::new();
        let mut bit_slices: Vec<&[u8]> = Vec::new();
        let mut dense_cols: Vec<(usize, &[f64])> = Vec::new();

        for (c, col) in cols.iter().enumerate() {
            match col {
                CommonAnnotCol::Bitset(bs) => {
                    bit_names.push(ld_data.annot_names[c].clone());
                    bit_slices.push(unsafe {
                        std::slice::from_raw_parts(bs.as_ptr() as *const u8, bs.len() * 8)
                    });
                }
                CommonAnnotCol::Dense(ds) => {
                    dense_cols.push((c, ds.as_slice()));
                }
            }
        }

        if !bit_names.is_empty() {
            let n_comm = ld_data.n_common_snps as i32;
            let bits_schema = Arc::new(Schema::new(vec![
                Field::new("annot", DataType::Utf8, false),
                Field::new("n_common", DataType::Int32, false),
                Field::new("bits", DataType::Binary, false),
            ]));
            let bits_batch = RecordBatch::try_new(
                bits_schema.clone(),
                vec![
                    Arc::new(StringArray::from(bit_names.clone())) as ArrayRef,
                    Arc::new(Int32Array::from(vec![n_comm; bit_names.len()])) as ArrayRef,
                    Arc::new(BinaryArray::from(bit_slices)) as ArrayRef,
                ],
            )?;
            let bf = File::create(out_dir.join("annot_ref_bits.parquet"))?;
            let mut bw = ArrowWriter::try_new(
                bf,
                bits_schema,
                Some(
                    WriterProperties::builder()
                        .set_compression(ParquetCompression::ZSTD(ZstdLevel::try_new(3)?))
                        .set_max_row_group_size(64)
                        .build(),
                ),
            )?;
            bw.write(&bits_batch)?;
            bw.close()?;
        }

        if !dense_cols.is_empty() {
            let mut ar_fields = Vec::with_capacity(1 + dense_cols.len());
            let mut ar_arrays: Vec<ArrayRef> = Vec::with_capacity(1 + dense_cols.len());

            if src_ar.exists() {
                let ar_filter = if is_annot_ref_common_only(&src_ar) {
                    None
                } else {
                    common_mask
                };
                if let Ok(common_snps_str) = read_snp_strings_filtered(&src_ar, ar_filter) {
                    if common_snps_str.len() == ld_data.n_common_snps {
                        ar_fields.push(Field::new("SNP", DataType::Utf8, false));
                        ar_arrays.push(Arc::new(StringArray::from(common_snps_str)) as ArrayRef);
                    }
                }
            }

            for &(c, vals) in &dense_cols {
                let nm = &ld_data.annot_names[c];
                let fits_i32 = vals.iter().all(|&v| {
                    v.is_finite()
                        && v.fract() == 0.0
                        && v >= (i32::MIN as f64)
                        && v <= (i32::MAX as f64)
                });
                if fits_i32 {
                    ar_fields.push(Field::new(nm, DataType::Int32, false));
                    let iv: Vec<i32> = vals.iter().map(|&v| v.round() as i32).collect();
                    ar_arrays.push(Arc::new(Int32Array::from(iv)) as ArrayRef);
                } else {
                    ar_fields.push(Field::new(nm, DataType::Float64, false));
                    ar_arrays.push(Arc::new(Float64Array::from(vals.to_vec())) as ArrayRef);
                }
            }

            let ar_schema = Arc::new(Schema::new(ar_fields));
            let ar_batch = RecordBatch::try_new(ar_schema.clone(), ar_arrays)?;
            let mut ar_props_b = WriterProperties::builder()
                .set_compression(ParquetCompression::ZSTD(ZstdLevel::try_new(3)?))
                .set_max_row_group_size(250_000);
            if ar_schema.index_of("SNP").is_ok() {
                ar_props_b = ar_props_b
                    .set_column_dictionary_enabled(ColumnPath::new(vec!["SNP".to_string()]), false);
            }
            let af = File::create(out_dir.join("annot_ref.parquet"))?;
            let mut aw = ArrowWriter::try_new(af, ar_schema, Some(ar_props_b.build()))?;
            aw.write(&ar_batch)?;
            aw.append_key_value_metadata(KeyValue::new(
                "ldsr_common_only".to_string(),
                "true".to_string(),
            ));
            aw.close()?;
        }
    }

    Ok((n_annot, n_shards))
}

/// Read selected columns from `annot_ref.parquet` in parallel across columns,
/// filtering to common SNPs and packing binary `{0,1}` columns into 1-bit `u64` bitsets
/// (or keeping `Dense(Vec<f64>)` for non-binary / integer count columns).
fn load_annot_ref_common_cols_inner(
    ar_path: &Path,
    col_names: &[String],
    common_mask: CommonMaskRef<'_>,
) -> Result<Vec<CommonAnnotCol>> {
    let f0 = File::open(ar_path).with_context(|| format!("Failed to open {}", ar_path.display()))?;
    let b0 = ParquetRecordBatchReaderBuilder::try_new(f0)?;
    let n_rows = b0.metadata().file_metadata().num_rows() as usize;
    if n_rows != common_mask.total_len() {
        bail!(
            "annot_ref.parquet row count ({}) != common_snps mask length ({})",
            n_rows,
            common_mask.total_len()
        );
    }
    let schema = b0.schema().clone();
    let col_indices: Vec<usize> = col_names
        .iter()
        .map(|nm| {
            schema
                .index_of(nm)
                .with_context(|| format!("Column '{}' missing from {}", nm, ar_path.display()))
        })
        .collect::<Result<Vec<_>>>()?;

    let n_common = common_mask.n_common();
    let n_words = (n_common + 63) / 64;

    col_indices
        .into_par_iter()
        .map(|ci| -> Result<CommonAnnotCol> {
            let f = File::open(ar_path)?;
            let bld = ParquetRecordBatchReaderBuilder::try_new(f)?;
            let mask = ProjectionMask::roots(bld.parquet_schema(), [ci]);
            let rdr = bld.with_projection(mask).with_batch_size(262144).build()?;

            let mut bits = vec![0u64; n_words];
            let mut dense: Option<Vec<f64>> = None;
            let mut row_idx = 0usize;
            let mut comm_idx = 0usize;

            let mut push_val = |v: f64| {
                let is_c = common_mask.is_common(row_idx);
                row_idx += 1;
                if !is_c {
                    return;
                }
                if let Some(ref mut d) = dense {
                    d[comm_idx] = v;
                } else if v == 1.0 {
                    bits[comm_idx >> 6] |= 1u64 << (comm_idx & 63);
                } else if v != 0.0 {
                    let mut d = vec![0.0f64; n_common];
                    for k in 0..comm_idx {
                        if (bits[k >> 6] >> (k & 63)) & 1 != 0 {
                            d[k] = 1.0;
                        }
                    }
                    d[comm_idx] = v;
                    dense = Some(d);
                }
                comm_idx += 1;
            };

            for batch in rdr {
                let b = batch?;
                let arr = b.column(0);
                let nc = NumCol::from_array(arr, "annot_ref")?;
                match nc {
                    NumCol::I32(a, false) => {
                        for &v in a.values() {
                            push_val(v as f64);
                        }
                    }
                    NumCol::I64(a, false) => {
                        for &v in a.values() {
                            push_val(v as f64);
                        }
                    }
                    NumCol::F64(a, false) => {
                        for &v in a.values() {
                            push_val(v);
                        }
                    }
                    other => {
                        for i in 0..arr.len() {
                            let v = other.get_f64(i);
                            push_val(if v.is_finite() { v } else { 0.0 });
                        }
                    }
                }
            }
            if let Some(d) = dense {
                Ok(CommonAnnotCol::Dense(RoSlice::from_vec(d)))
            } else {
                Ok(CommonAnnotCol::Bitset(RoSlice::from_vec(bits)))
            }
        })
        .collect()
}

fn to_annot_col_refs<'a>(cols: &'a [&'a CommonAnnotCol]) -> Vec<crate::reg::math::AnnotColRef<'a>> {
    cols.iter()
        .map(|c| match c {
            CommonAnnotCol::Bitset(b) => crate::reg::math::AnnotColRef::Bits(b.as_slice()),
            CommonAnnotCol::Dense(d) => crate::reg::math::AnnotColRef::Dense(d.as_slice()),
        })
        .collect()
}

/// Compute overlap matrix `A^T A` (`k x k`, row-major) for arbitrary mix of binary bitsets and dense `f64` columns!
pub fn compute_overlap_matrix(cols: &[&CommonAnnotCol], n_common: usize) -> Vec<f64> {
    let refs = to_annot_col_refs(cols);
    crate::reg::math::overlap_matrix_mixed(&refs, n_common)
}

/// Compute cross-overlap matrix `A^T B` (`na x nb`, row-major) in parallel.
pub fn compute_cross_overlap(
    a_cols: &[&CommonAnnotCol],
    b_cols: &[&CommonAnnotCol],
    n_common: usize,
) -> Vec<f64> {
    let a_refs = to_annot_col_refs(a_cols);
    let b_refs = to_annot_col_refs(b_cols);
    crate::reg::math::cross_overlap_mixed(&a_refs, &b_refs, n_common)
}

// =============================================================================
// Zero-copy mmap packed binary formats: `.wpack`, `.sspack`, `.ldsrpack`
// =============================================================================

#[inline]
fn align_up(v: usize, a: usize) -> usize {
    (v + a - 1) & !(a - 1)
}

fn write_pad(w: &mut BufWriter<File>, pos: &mut usize, align: usize) -> Result<()> {
    let pad = align_up(*pos, align) - *pos;
    if pad > 0 {
        w.write_all(&vec![0u8; pad])?;
        *pos += pad;
    }
    Ok(())
}

fn write_slice_bytes<T>(w: &mut BufWriter<File>, pos: &mut usize, s: &[T]) -> Result<usize> {
    write_pad(w, pos, 64)?;
    let off = *pos;
    let bytes = unsafe {
        std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s))
    };
    w.write_all(bytes)?;
    *pos += bytes.len();
    Ok(off)
}

#[inline]
fn read_u64_le(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(buf[off..off + 8].try_into().unwrap())
}

#[inline]
fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
}

// --- .wpack (packed weights v2 with embedded pre-built flat open-addressing hash table) ---
const WPACK_MAGIC: &[u8; 8] = b"LDSRWPK\0";
const WPACK_FLAG_KEYS_U32: u32 = 1;
const WPACK_FLAG_TABLE_U32: u32 = 2;

/// Pack a `WeightsPanel` into `.wpack` v2 (embedded open-addressing hash table for `< 0.5 ms` cold mmap).
pub fn pack_weights(weights: &WeightsPanel, out_path: &Path) -> Result<()> {
    pack_weights_v2(weights, out_path)
}

/// Pack a `WeightsPanel` into `.wpack` v2 format with embedded flat open-addressing hash table.
/// Uses compact `u32` keys (`rs < 4.29B`) + tagged `u32` hash slots (`[11-bit tag | 21-bit idx]`)
/// when `n < 2,097,151`, keeping `eur_w_ld.wpack` (~23.9 MB) and `hm3.wpack` (~22.6 MB) under 25 MB.
pub fn pack_weights_v2(weights: &WeightsPanel, out_path: &Path) -> Result<()> {
    if let Some(p) = out_path.parent() {
        if !p.as_os_str().is_empty() {
            std::fs::create_dir_all(p)?;
        }
    }
    let n = weights.len();
    let fits_u32 = weights.keys.iter_u64().all(|k| k < (u32::MAX as u64));
    let use_table_u32 = n < ((1 << 21) - 1);
    let table_cap = if n == 0 {
        16
    } else {
        ((n * 100) / 65).max(n + 1).next_power_of_two()
    };
    let mask = table_cap - 1;

    let mut flags = 0u32;
    if fits_u32 {
        flags |= WPACK_FLAG_KEYS_U32;
    }
    if use_table_u32 {
        flags |= WPACK_FLAG_TABLE_U32;
    }

    let f = File::create(out_path)?;
    let mut w = BufWriter::with_capacity(1 << 20, f);
    let mut hdr = [0u8; 64];
    w.write_all(&hdr)?;
    let mut pos = 64usize;

    let off_keys = if fits_u32 {
        let keys_u32: Vec<u32> = weights.keys.iter_u64().map(|k| k as u32).collect();
        write_slice_bytes(&mut w, &mut pos, &keys_u32)?
    } else {
        let keys_u64: Vec<u64> = weights.keys.iter_u64().collect();
        write_slice_bytes(&mut w, &mut pos, &keys_u64)?
    };
    let off_l2 = write_slice_bytes(&mut w, &mut pos, &weights.l2)?;
    let off_table = if use_table_u32 {
        let mut table = vec![u32::MAX; table_cap];
        for (idx, k) in weights.keys.iter_u64().enumerate() {
            let h = mix64(k);
            let want_tag = (h >> 53) as u32;
            let mut slot_pos = (h as usize) & mask;
            loop {
                let cur = table[slot_pos];
                if cur == u32::MAX {
                    table[slot_pos] = (want_tag << 21) | (idx as u32);
                    break;
                }
                if (cur >> 21) == want_tag && weights.key_at((cur & 0x1F_FFFF) as usize) == k {
                    break;
                }
                slot_pos = (slot_pos + 1) & mask;
            }
        }
        write_slice_bytes(&mut w, &mut pos, &table)?
    } else {
        let mut table = vec![u64::MAX; table_cap];
        for (idx, k) in weights.keys.iter_u64().enumerate() {
            let h = mix64(k);
            let want_tag = h >> 32;
            let mut slot_pos = (h as usize) & mask;
            loop {
                let cur = table[slot_pos];
                if cur == u64::MAX {
                    table[slot_pos] = (want_tag << 32) | (idx as u64);
                    break;
                }
                if (cur >> 32) == want_tag && weights.key_at((cur & 0xFFFF_FFFF) as usize) == k {
                    break;
                }
                slot_pos = (slot_pos + 1) & mask;
            }
        }
        write_slice_bytes(&mut w, &mut pos, &table)?
    };
    w.flush()?;

    hdr[0..8].copy_from_slice(WPACK_MAGIC);
    hdr[8..12].copy_from_slice(&2u32.to_le_bytes());
    hdr[12..16].copy_from_slice(&flags.to_le_bytes());
    hdr[16..24].copy_from_slice(&(n as u64).to_le_bytes());
    hdr[24..32].copy_from_slice(&(table_cap as u64).to_le_bytes());
    hdr[32..40].copy_from_slice(&(off_keys as u64).to_le_bytes());
    hdr[40..48].copy_from_slice(&(off_l2 as u64).to_le_bytes());
    hdr[48..56].copy_from_slice(&(off_table as u64).to_le_bytes());

    let mut f = w.into_inner()?;
    use std::io::Seek;
    f.seek(std::io::SeekFrom::Start(0))?;
    f.write_all(&hdr)?;
    Ok(())
}

/// Load a `.wpack` v1 or v2 file via zero-copy `mmap`.
pub fn load_wpack(path: &Path) -> Result<WeightsPanel> {
    let mf = Arc::new(MappedFile::open(path)?);
    let b = mf.as_slice();
    if b.len() < 64 || &b[0..8] != WPACK_MAGIC {
        bail!("Invalid .wpack file {}", path.display());
    }
    let version = read_u32_le(b, 8);
    match version {
        1 => {
            let n = read_u64_le(b, 16) as usize;
            let off_keys = read_u64_le(b, 24) as usize;
            let off_l2 = read_u64_le(b, 32) as usize;
            let keys = RoSlice::<u64>::try_from_mapped(mf.clone(), off_keys, n)?;
            let l2 = RoSlice::<f64>::try_from_mapped(mf, off_l2, n)?;
            Ok(WeightsPanel::new(keys, l2))
        }
        2 => {
            let flags = read_u32_le(b, 12);
            let n = read_u64_le(b, 16) as usize;
            let table_cap = read_u64_le(b, 24) as usize;
            let off_keys = read_u64_le(b, 32) as usize;
            let off_l2 = read_u64_le(b, 40) as usize;
            let off_table = read_u64_le(b, 48) as usize;
            if !table_cap.is_power_of_two() || table_cap <= n {
                bail!(
                    "Corrupted .wpack v2 table_cap ({}) for n={} in {}",
                    table_cap,
                    n,
                    path.display()
                );
            }
            let keys = if (flags & WPACK_FLAG_KEYS_U32) != 0 {
                KeySlice::from_u32(RoSlice::<u32>::try_from_mapped(mf.clone(), off_keys, n)?)
            } else {
                KeySlice::from_u64(RoSlice::<u64>::try_from_mapped(mf.clone(), off_keys, n)?)
            };
            let l2 = RoSlice::<f64>::try_from_mapped(mf.clone(), off_l2, n)?;
            let table = if (flags & WPACK_FLAG_TABLE_U32) != 0 {
                EmbeddedTable::TaggedU32 {
                    slots: RoSlice::<u32>::try_from_mapped(mf, off_table, table_cap)?,
                    mask: table_cap - 1,
                }
            } else {
                EmbeddedTable::TaggedU64 {
                    slots: RoSlice::<u64>::try_from_mapped(mf, off_table, table_cap)?,
                    mask: table_cap - 1,
                }
            };
            Ok(WeightsPanel {
                keys,
                l2,
                table,
                index_cell: OnceLock::new(),
            })
        }
        other => bail!("Unsupported .wpack version {} in {}", other, path.display()),
    }
}

// --- .sspack (packed canonical-indexed sumstats) ---
const SSPACK_MAGIC: &[u8; 8] = b"LDSRSSP\0";

pub fn pack_sumstats(
    ss: &Sumstats,
    eur_w: &WeightsPanel,
    hm3_w: &WeightsPanel,
    out_path: &Path,
) -> Result<()> {
    if let Some(p) = out_path.parent() {
        if !p.as_os_str().is_empty() {
            std::fs::create_dir_all(p)?;
        }
    }
    let n = ss.keys.len();
    let eur_idx: Vec<u32> = ss
        .keys
        .iter()
        .map(|&k| eur_w.lookup(k).unwrap_or(u32::MAX))
        .collect();
    let hm3_idx: Vec<u32> = ss
        .keys
        .iter()
        .map(|&k| hm3_w.lookup(k).unwrap_or(u32::MAX))
        .collect();
    let a1 = if ss.a1.len() == n { ss.a1.to_vec() } else { vec![0u64; n] };
    let a2 = if ss.a2.len() == n { ss.a2.to_vec() } else { vec![0u64; n] };

    let f = File::create(out_path)?;
    let mut w = BufWriter::with_capacity(1 << 20, f);
    let mut hdr = [0u8; 128];
    w.write_all(&hdr)?;
    let mut pos = 128usize;

    let off_keys = write_slice_bytes(&mut w, &mut pos, &ss.keys)?;
    let off_z = write_slice_bytes(&mut w, &mut pos, &ss.z)?;
    let off_n = write_slice_bytes(&mut w, &mut pos, &ss.n)?;
    let off_a1 = write_slice_bytes(&mut w, &mut pos, &a1)?;
    let off_a2 = write_slice_bytes(&mut w, &mut pos, &a2)?;
    let off_eur = write_slice_bytes(&mut w, &mut pos, &eur_idx)?;
    let off_hm3 = write_slice_bytes(&mut w, &mut pos, &hm3_idx)?;
    w.flush()?;

    hdr[0..8].copy_from_slice(SSPACK_MAGIC);
    hdr[8..12].copy_from_slice(&1u32.to_le_bytes());
    hdr[16..24].copy_from_slice(&(n as u64).to_le_bytes());
    hdr[24..32].copy_from_slice(&(off_keys as u64).to_le_bytes());
    hdr[32..40].copy_from_slice(&(off_z as u64).to_le_bytes());
    hdr[40..48].copy_from_slice(&(off_n as u64).to_le_bytes());
    hdr[48..56].copy_from_slice(&(off_a1 as u64).to_le_bytes());
    hdr[56..64].copy_from_slice(&(off_a2 as u64).to_le_bytes());
    hdr[64..72].copy_from_slice(&(off_eur as u64).to_le_bytes());
    hdr[72..80].copy_from_slice(&(off_hm3 as u64).to_le_bytes());
    let mut f = w.into_inner()?;
    use std::io::Seek;
    f.seek(std::io::SeekFrom::Start(0))?;
    f.write_all(&hdr)?;
    Ok(())
}

pub fn load_sspack(path: &Path) -> Result<Sumstats> {
    let mf = Arc::new(MappedFile::open(path)?);
    let b = mf.as_slice();
    if b.len() < 128 || &b[0..8] != SSPACK_MAGIC {
        bail!("Invalid .sspack file {}", path.display());
    }
    let n = read_u64_le(b, 16) as usize;
    let off_keys = read_u64_le(b, 24) as usize;
    let off_z = read_u64_le(b, 32) as usize;
    let off_n = read_u64_le(b, 40) as usize;
    let off_a1 = read_u64_le(b, 48) as usize;
    let off_a2 = read_u64_le(b, 56) as usize;
    let off_eur = read_u64_le(b, 64) as usize;
    let off_hm3 = read_u64_le(b, 72) as usize;
    Ok(Sumstats {
        name: trait_name_from_path(path),
        keys: RoSlice::<u64>::try_from_mapped(mf.clone(), off_keys, n)?,
        z: RoSlice::<f64>::try_from_mapped(mf.clone(), off_z, n)?,
        n: RoSlice::<f64>::try_from_mapped(mf.clone(), off_n, n)?,
        a1: RoSlice::<u64>::try_from_mapped(mf.clone(), off_a1, n)?,
        a2: RoSlice::<u64>::try_from_mapped(mf.clone(), off_a2, n)?,
        eur_idx: Some(RoSlice::<u32>::try_from_mapped(mf.clone(), off_eur, n)?),
        hm3_idx: Some(RoSlice::<u32>::try_from_mapped(mf, off_hm3, n)?),
        rsid_strings: None,
        a1_strings: None,
        a2_strings: None,
        b: None,
        se: None,
        p: None,
        eaf: None,
    })
}

// --- .ldsrpack (zero-copy mmap packed S-LDSC directory aligned to canonical hm3_no_mhc weights) ---
const LDBIN_MAGIC: &[u8; 8] = b"LDSRLDP\0";

pub fn pack_ld_dir(
    ld_dir: &Path,
    hm3_weights: &WeightsPanel,
    common_mask: Option<(&[bool], usize)>,
    out_path: &Path,
) -> Result<()> {
    let cm = common_mask.map(|(b, n)| CommonMaskRef::Bools(b, n));
    pack_ld_dir_inner(ld_dir, hm3_weights, cm, out_path)
}

/// Same as `pack_ld_dir()`, accepting a zero-copy `CommonSnpsBitmask`.
pub fn pack_ld_dir_with_bitmask(
    ld_dir: &Path,
    hm3_weights: &WeightsPanel,
    common_bitmask: Option<&CommonSnpsBitmask>,
    out_path: &Path,
) -> Result<()> {
    let cm = common_bitmask.map(CommonMaskRef::Bitmask);
    pack_ld_dir_inner(ld_dir, hm3_weights, cm, out_path)
}

fn pack_ld_dir_inner(
    ld_dir: &Path,
    hm3_weights: &WeightsPanel,
    common_mask: Option<CommonMaskRef<'_>>,
    out_path: &Path,
) -> Result<()> {
    let has_bits = ld_dir.join("annot_ref_bits.parquet").exists();
    let ar_path = ld_dir.join("annot_ref.parquet");
    let need_ov = has_bits || (ar_path.exists() && (common_mask.is_some() || is_annot_ref_common_only(&ar_path)));
    let raw = load_ld_dir_inner(ld_dir, None, need_ov, common_mask)?;
    let n_annot = raw.annot_names.len();
    let n_hm3 = hm3_weights.len();

    // Map raw ld.parquet rows -> canonical hm3_no_mhc order (ZERO runtime joins ever again!)
    let raw_keys = raw.snp_keys.as_ref().unwrap();
    let mut raw_map: FastMap<u64, u32> = FastMap::with_capacity_and_hasher(raw_keys.len(), Default::default());
    for (i, &k) in raw_keys.iter().enumerate() {
        raw_map.entry(k).or_insert(i as u32);
    }
    let mut map_idx = vec![u32::MAX; n_hm3];
    for (hi, hk) in hm3_weights.keys.iter_u64().enumerate() {
        if let Some(&ri) = raw_map.get(&hk) {
            map_idx[hi] = ri;
        }
    }

    // Reorder LD columns into canonical hm3_no_mhc order in parallel
    let aligned_ld: Vec<Vec<f64>> = (0..n_annot)
        .into_par_iter()
        .map(|c| {
            let src = raw.ld_cols[c].as_slice();
            let mut dst = vec![f64::NAN; n_hm3];
            for hi in 0..n_hm3 {
                let ri = map_idx[hi];
                if ri != u32::MAX {
                    dst[hi] = src[ri as usize];
                }
            }
            dst
        })
        .collect();

    // Precompute intra-directory overlap matrix!
    let intra_ov: Option<Vec<f64>> = raw.common_annots.as_ref().map(|cols| {
        let refs: Vec<&CommonAnnotCol> = cols.iter().collect();
        compute_overlap_matrix(&refs, raw.n_common_snps)
    });

    if let Some(p) = out_path.parent() {
        if !p.as_os_str().is_empty() {
            std::fs::create_dir_all(p)?;
        }
    }
    let f = File::create(out_path)?;
    let mut w = BufWriter::with_capacity(1 << 20, f);
    let mut hdr = [0u8; 128];
    w.write_all(&hdr)?;
    let mut pos = 128usize;

    // 1. Names blob
    let mut names_buf = Vec::new();
    names_buf.extend_from_slice(&(n_annot as u32).to_le_bytes());
    for nm in &raw.annot_names {
        let nb = nm.as_bytes();
        names_buf.extend_from_slice(&(nb.len() as u32).to_le_bytes());
        names_buf.extend_from_slice(nb);
    }
    let off_names = write_slice_bytes(&mut w, &mut pos, &names_buf)?;
    let names_len = names_buf.len();

    // 2. m50 and m
    let off_m50 = write_slice_bytes(&mut w, &mut pos, &raw.m50)?;
    let off_m = write_slice_bytes(&mut w, &mut pos, &raw.m)?;

    // 3. Column-major aligned LD matrix (`n_annot * n_hm3` f64s)
    write_pad(&mut w, &mut pos, 64)?;
    let off_ld = pos;
    for col in &aligned_ld {
        let bytes = unsafe {
            std::slice::from_raw_parts(col.as_ptr() as *const u8, col.len() * 8)
        };
        w.write_all(bytes)?;
        pos += bytes.len();
    }

    // 4. Optional common-SNP annotations (bitset or dense) + precomputed intra_overlap
    let mut flags = 0u32;
    let mut off_ov = 0usize;
    let mut off_col_meta = 0usize;
    let n_common = raw.n_common_snps;
    if let (Some(ref cols), Some(ref ov)) = (&raw.common_annots, &intra_ov) {
        flags |= 1; // HAS_OVERLAP
        off_ov = write_slice_bytes(&mut w, &mut pos, ov)?;
        // Write per-column data and record (kind: u64, byte_off: u64, elem_len: u64)
        let mut meta = Vec::with_capacity(n_annot * 3);
        for col in cols {
            match col {
                CommonAnnotCol::Bitset(bs) => {
                    let off = write_slice_bytes(&mut w, &mut pos, bs)?;
                    meta.push(0u64); // kind = Bitset
                    meta.push(off as u64);
                    meta.push(bs.len() as u64);
                }
                CommonAnnotCol::Dense(ds) => {
                    let off = write_slice_bytes(&mut w, &mut pos, ds)?;
                    meta.push(1u64); // kind = Dense f64
                    meta.push(off as u64);
                    meta.push(ds.len() as u64);
                }
            }
        }
        off_col_meta = write_slice_bytes(&mut w, &mut pos, &meta)?;
    }

    w.flush()?;

    hdr[0..8].copy_from_slice(LDBIN_MAGIC);
    hdr[8..12].copy_from_slice(&1u32.to_le_bytes());
    hdr[12..16].copy_from_slice(&flags.to_le_bytes());
    hdr[16..24].copy_from_slice(&(n_hm3 as u64).to_le_bytes());
    hdr[24..32].copy_from_slice(&(n_annot as u64).to_le_bytes());
    hdr[32..40].copy_from_slice(&(n_common as u64).to_le_bytes());
    hdr[40..48].copy_from_slice(&(off_names as u64).to_le_bytes());
    hdr[48..56].copy_from_slice(&(names_len as u64).to_le_bytes());
    hdr[56..64].copy_from_slice(&(off_m50 as u64).to_le_bytes());
    hdr[64..72].copy_from_slice(&(off_m as u64).to_le_bytes());
    hdr[72..80].copy_from_slice(&(off_ld as u64).to_le_bytes());
    hdr[80..88].copy_from_slice(&(off_ov as u64).to_le_bytes());
    hdr[88..96].copy_from_slice(&(off_col_meta as u64).to_le_bytes());

    let mut f = w.into_inner()?;
    use std::io::Seek;
    f.seek(std::io::SeekFrom::Start(0))?;
    f.write_all(&hdr)?;
    Ok(())
}

pub fn load_ldsrpack(
    path: &Path,
    subset_annots: Option<&[String]>,
    need_overlap: bool,
) -> Result<LdDirData> {
    let mf = Arc::new(MappedFile::open(path)?);
    let b = mf.as_slice();
    if b.len() < 128 || &b[0..8] != LDBIN_MAGIC {
        bail!("Invalid .ldsrpack file {}", path.display());
    }
    let version = read_u32_le(b, 8);
    if version != 1 {
        bail!("Unsupported .ldsrpack version {} in {}", version, path.display());
    }
    let flags = read_u32_le(b, 12);
    let n_hm3 = read_u64_le(b, 16) as usize;
    let n_annot_all = read_u64_le(b, 24) as usize;
    let n_common = read_u64_le(b, 32) as usize;
    let off_names = read_u64_le(b, 40) as usize;
    let names_len = read_u64_le(b, 48) as usize;
    let off_m50 = read_u64_le(b, 56) as usize;
    let off_m = read_u64_le(b, 64) as usize;
    let off_ld = read_u64_le(b, 72) as usize;
    let off_ov = read_u64_le(b, 80) as usize;
    let off_col_meta = read_u64_le(b, 88) as usize;

    // Parse names with bounds checking
    let names_end = off_names
        .checked_add(names_len)
        .filter(|&e| e <= b.len())
        .with_context(|| format!("Truncated names section in {}", path.display()))?;
    let mut cur = off_names;
    if cur + 4 > names_end {
        bail!("Truncated names count in {}", path.display());
    }
    let cnt = read_u32_le(b, cur) as usize;
    cur += 4;
    if cnt != n_annot_all {
        bail!(
            "Corrupt .ldsrpack {} (name count {} != n_annot {})",
            path.display(),
            cnt,
            n_annot_all
        );
    }
    let mut all_names = Vec::with_capacity(cnt);
    for _ in 0..cnt {
        if cur + 4 > names_end {
            bail!("Truncated annot name length in {}", path.display());
        }
        let len = read_u32_le(b, cur) as usize;
        cur += 4;
        if cur + len > names_end {
            bail!("Truncated annot name payload in {}", path.display());
        }
        all_names.push(std::str::from_utf8(&b[cur..cur + len])?.to_string());
        cur += len;
    }

    let m50_ro = RoSlice::<f64>::try_from_mapped(mf.clone(), off_m50, n_annot_all)?;
    let m_ro = RoSlice::<f64>::try_from_mapped(mf.clone(), off_m, n_annot_all)?;
    let all_m50 = m50_ro.as_slice();
    let all_m = m_ro.as_slice();

    let subset_set: Option<HashSet<&str>> = subset_annots.map(|s| s.iter().map(|x| x.as_str()).collect());
    let mut keep_cols = Vec::new();
    for (ci, nm) in all_names.iter().enumerate() {
        if let Some(ref ss) = subset_set {
            if !ss.contains(nm.as_str()) {
                continue;
            }
        }
        keep_cols.push(ci);
    }

    let annot_names: Vec<String> = keep_cols.iter().map(|&ci| all_names[ci].clone()).collect();
    let m50: Vec<f64> = keep_cols.iter().map(|&ci| all_m50[ci]).collect();
    let m: Vec<f64> = keep_cols.iter().map(|&ci| all_m[ci]).collect();

    // Bounds-checked zero-copy mmap slice per selected LD column
    let mut ld_cols = Vec::with_capacity(keep_cols.len());
    for &ci in &keep_cols {
        let col_bytes = ci
            .checked_mul(n_hm3)
            .and_then(|x| x.checked_mul(8))
            .and_then(|x| off_ld.checked_add(x))
            .context("LD column offset overflow")?;
        ld_cols.push(RoSlice::<f64>::try_from_mapped(mf.clone(), col_bytes, n_hm3)?);
    }

    let has_ov = (flags & 1) != 0;
    let (common_annots, intra_overlap) = if need_overlap {
        if !has_ov {
            bail!(
                "{} was packed without annot_ref overlap data; re-pack with common_snps",
                path.display()
            );
        }
        let meta_len = n_annot_all.checked_mul(3).context("Column metadata overflow")?;
        let meta_ro = RoSlice::<u64>::try_from_mapped(mf.clone(), off_col_meta, meta_len)?;
        let meta = meta_ro.as_slice();
        let mut ca = Vec::with_capacity(keep_cols.len());
        for &ci in &keep_cols {
            let kind = meta[ci * 3];
            let coff = meta[ci * 3 + 1] as usize;
            let clen = meta[ci * 3 + 2] as usize;
            match kind {
                0 => ca.push(CommonAnnotCol::Bitset(RoSlice::<u64>::try_from_mapped(
                    mf.clone(),
                    coff,
                    clen,
                )?)),
                1 => ca.push(CommonAnnotCol::Dense(RoSlice::<f64>::try_from_mapped(
                    mf.clone(),
                    coff,
                    clen,
                )?)),
                _ => bail!("Unknown CommonAnnotCol kind {} in {}", kind, path.display()),
            }
        }
        let ov_len = n_annot_all
            .checked_mul(n_annot_all)
            .context("Overlap matrix length overflow")?;
        let ov_ro = RoSlice::<f64>::try_from_mapped(mf.clone(), off_ov, ov_len)?;
        let iov = if keep_cols.len() == n_annot_all {
            Some(ov_ro)
        } else {
            // Slice precomputed submatrix in O(k^2) — microseconds!
            let full_ov = ov_ro.as_slice();
            let k = keep_cols.len();
            let mut sub = vec![0.0f64; k * k];
            for (r, &ri) in keep_cols.iter().enumerate() {
                for (c, &ci) in keep_cols.iter().enumerate() {
                    sub[r * k + c] = full_ov[ri * n_annot_all + ci];
                }
            }
            Some(RoSlice::from_vec(sub))
        };
        (Some(ca), iov)
    } else {
        (None, None)
    };

    Ok(LdDirData {
        annot_names,
        m50,
        m,
        aligned_to_hm3: true,
        snp_keys: None,
        ld_cols,
        common_annots,
        n_common_snps: n_common,
        intra_overlap,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn make_temp_dir(tag: &str) -> PathBuf {
        let ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let p = std::env::temp_dir().join(format!("ldsr_io_test_{}_{}_{}", tag, std::process::id(), ns));
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn test_wpack_v2_and_v1_roundtrip_and_key_helpers() {
        let dir = make_temp_dir("wpack");

        // 1. Key formatting roundtrip
        let mut sbuf = [0u8; 24];
        assert_eq!(format_snp_key(snp_key(b"rs0"), &mut sbuf), Some("rs0"));
        assert_eq!(format_snp_key(snp_key(b"rs45444695"), &mut sbuf), Some("rs45444695"));
        assert_eq!(format_snp_key(snp_key(b"non_rsid"), &mut sbuf), None);

        let mut abuf = [0u8; 7];
        assert_eq!(format_allele_key(allele_key(b"A"), &mut abuf), Some("A"));
        assert_eq!(format_allele_key(allele_key(b"ATGCA"), &mut abuf), Some("ATGCA"));
        assert_eq!(format_allele_key(allele_key(b"LONGALLELE"), &mut abuf), None);

        // 2. .wpack v2 with rs<digits> keys (KEYS_U32 + TABLE_U32) + duplicate key
        let raw_keys = vec![
            snp_key(b"rs10"),
            snp_key(b"rs3094315"),
            snp_key(b"rs45444695"),
            snp_key(b"rs10"), // duplicate: lookup must return first index (0)
        ];
        let raw_l2 = vec![1.25, 7.07, 4.5, 99.0];
        let wp = WeightsPanel::new(RoSlice::from_vec(raw_keys.clone()), RoSlice::from_vec(raw_l2.clone()));
        let wpack2_path = dir.join("test_u32.wpack");
        pack_weights_v2(&wp, &wpack2_path).unwrap();

        let loaded2 = load_weights(&wpack2_path).unwrap();
        assert_eq!(loaded2.len(), 4);
        assert_eq!(loaded2.keys.len(), 4);
        assert_eq!(loaded2.lookup(snp_key(b"rs10")), Some(0));
        assert_eq!(loaded2.lookup(snp_key(b"rs3094315")), Some(1));
        assert_eq!(loaded2.lookup(snp_key(b"rs45444695")), Some(2));
        assert_eq!(loaded2.lookup(snp_key(b"rs999999")), None);
        assert_eq!(&*loaded2.keys, &raw_keys[..]);
        assert_eq!(loaded2.l2.as_slice(), &raw_l2[..]);

        // 3. .wpack v2 with >u32 / non-rsID keys (KEYS_U64 + TABLE_U32)
        let big_keys = vec![snp_key(b"rs123"), snp_key(b"chr1:555:A:G"), 5_000_000_000u64];
        let big_l2 = vec![2.0, 3.0, 4.0];
        let wp_big = WeightsPanel::new(RoSlice::from_vec(big_keys.clone()), RoSlice::from_vec(big_l2.clone()));
        let wpack_big = dir.join("test_u64.wpack");
        pack_weights(&wp_big, &wpack_big).unwrap();
        let loaded_big = load_wpack(&wpack_big).unwrap();
        assert_eq!(loaded_big.lookup(snp_key(b"chr1:555:A:G")), Some(1));
        assert_eq!(loaded_big.lookup(5_000_000_000u64), Some(2));
        assert_eq!(loaded_big.lookup(snp_key(b"rs999")), None);

        // 4. Legacy .wpack v1 compatibility check
        let v1_path = dir.join("legacy_v1.bin");
        {
            let f = File::create(&v1_path).unwrap();
            let mut w = BufWriter::new(f);
            let mut hdr = [0u8; 64];
            w.write_all(&hdr).unwrap();
            let mut pos = 64usize;
            let off_k = write_slice_bytes(&mut w, &mut pos, &big_keys).unwrap();
            let off_l = write_slice_bytes(&mut w, &mut pos, &big_l2).unwrap();
            w.flush().unwrap();
            hdr[0..8].copy_from_slice(WPACK_MAGIC);
            hdr[8..12].copy_from_slice(&1u32.to_le_bytes());
            hdr[16..24].copy_from_slice(&(big_keys.len() as u64).to_le_bytes());
            hdr[24..32].copy_from_slice(&(off_k as u64).to_le_bytes());
            hdr[32..40].copy_from_slice(&(off_l as u64).to_le_bytes());
            use std::io::Seek;
            let mut f = w.into_inner().unwrap();
            f.seek(std::io::SeekFrom::Start(0)).unwrap();
            f.write_all(&hdr).unwrap();
        }
        // Magic-byte auto-detection works even without .wpack extension!
        let loaded_v1 = load_weights(&v1_path).unwrap();
        assert_eq!(loaded_v1.lookup(snp_key(b"chr1:555:A:G")), Some(1));
        assert_eq!(loaded_v1.l2.as_slice(), &big_l2[..]);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_common_snps_bitmask_roundtrip() {
        let dir = make_temp_dir("bitmask");
        let pq_path = dir.join("common_snps.parquet");
        let bm_path = dir.join("common_snps.bitmask");

        let bools: Vec<Option<bool>> = (0..135)
            .map(|i| {
                if i == 7 {
                    None
                } else {
                    Some(i % 3 == 0 || i == 134)
                }
            })
            .collect();
        let schema = Arc::new(Schema::new(vec![Field::new("common", DataType::Boolean, true)]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(BooleanArray::from(bools.clone())) as ArrayRef],
        )
        .unwrap();
        let mut aw = ArrowWriter::try_new(File::create(&pq_path).unwrap(), schema, None).unwrap();
        aw.write(&batch).unwrap();
        aw.close().unwrap();

        let (n_tot, n_comm) = pack_common_snps_bitmask(&pq_path, &bm_path).unwrap();
        assert_eq!(n_tot, 135);
        let expected: Vec<bool> = bools.iter().map(|x| x.unwrap_or(false)).collect();
        let exp_cnt = expected.iter().filter(|&&b| b).count();
        assert_eq!(n_comm, exp_cnt);

        let bm = load_common_snps_bitmask(&bm_path).unwrap();
        assert_eq!(bm.n_total, 135);
        assert_eq!(bm.n_common, exp_cnt);
        assert_eq!(bm.to_bool_vec(), expected);

        let bm_from_pq = load_common_snps_bitmask(&pq_path).unwrap();
        assert_eq!(bm_from_pq.to_bool_vec(), expected);

        let (mask_vec, cnt) = load_common_snps_mask(&bm_path).unwrap();
        assert_eq!(cnt, exp_cnt);
        assert_eq!(mask_vec, expected);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_load_tidygwas_hive_qc_filters_and_extra_cols() {
        let dir = make_temp_dir("tidygwas");
        let hive = dir.join("my_trait/tidyGWAS_hivestyle");
        std::fs::create_dir_all(hive.join("CHR=1")).unwrap();
        std::fs::create_dir_all(hive.join("CHR=2")).unwrap();
        std::fs::create_dir_all(hive.join("CHR=X")).unwrap();

        // Reference weights panel: rs1..rs10
        let w_keys: Vec<u64> = (1..=10).map(|i| snp_key(format!("rs{}", i).as_bytes())).collect();
        let w_l2: Vec<f64> = (1..=10).map(|i| i as f64).collect();
        let w_raw = WeightsPanel::new(RoSlice::from_vec(w_keys), RoSlice::from_vec(w_l2));
        let wp_path = dir.join("weights.wpack");
        pack_weights_v2(&w_raw, &wp_path).unwrap();
        let wp = load_weights(&wp_path).unwrap();

        let schema = Arc::new(Schema::new(vec![
            Field::new("RSID", DataType::Utf8, true),
            Field::new("EffectAllele", DataType::Utf8, true),
            Field::new("OtherAllele", DataType::Utf8, true),
            Field::new("B", DataType::Float64, true),
            Field::new("SE", DataType::Float64, true),
            Field::new("P", DataType::Float64, true),
            Field::new("EAF", DataType::Float64, true),
            Field::new("N", DataType::Int32, true),
            Field::new("EffectiveN", DataType::Int32, true),
            Field::new("Z", DataType::Float64, true),
            Field::new("INFO", DataType::Float64, true),
            Field::new("indel", DataType::Boolean, true),
            Field::new("multi_allelic", DataType::Boolean, true),
        ]));

        // CHR=1:
        // rs1: pass (Z present)
        // rs2: pass via Z=null -> B/SE fallback (0.2 / 0.1 = 2.0)
        // rs3: fail indel=true
        // rs4: fail multi_allelic=true
        // rs5: fail INFO == 0.9 (strict >)
        // rs6: fail EAF == 0.01 (strict >)
        // rs7: fail strand-ambig A/T
        // None: fail null RSID
        // rs999: fail not in weights
        let b1 = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(vec![
                    Some("rs1"), Some("rs2"), Some("rs3"), Some("rs4"), Some("rs5"),
                    Some("rs6"), Some("rs7"), None, Some("rs999"),
                ])) as ArrayRef,
                Arc::new(StringArray::from(vec![
                    Some("A"), Some("C"), Some("A"), Some("G"), Some("A"),
                    Some("C"), Some("A"), Some("A"), Some("A"),
                ])) as ArrayRef,
                Arc::new(StringArray::from(vec![
                    Some("G"), Some("T"), Some("G"), Some("A"), Some("C"),
                    Some("A"), Some("T"), Some("G"), Some("G"),
                ])) as ArrayRef,
                Arc::new(Float64Array::from(vec![
                    Some(0.1), Some(0.2), Some(0.1), Some(0.1), Some(0.1),
                    Some(0.1), Some(0.1), Some(0.1), Some(0.1),
                ])) as ArrayRef,
                Arc::new(Float64Array::from(vec![
                    Some(0.05), Some(0.1), Some(0.05), Some(0.05), Some(0.05),
                    Some(0.05), Some(0.05), Some(0.05), Some(0.05),
                ])) as ArrayRef,
                Arc::new(Float64Array::from(vec![Some(0.01); 9])) as ArrayRef,
                Arc::new(Float64Array::from(vec![
                    Some(0.2), Some(0.3), Some(0.2), Some(0.2), Some(0.2),
                    Some(0.01), Some(0.2), Some(0.2), Some(0.2),
                ])) as ArrayRef,
                Arc::new(Int32Array::from(vec![Some(10000); 9])) as ArrayRef,
                Arc::new(Int32Array::from(vec![Some(9000); 9])) as ArrayRef,
                Arc::new(Float64Array::from(vec![
                    Some(2.5), None, Some(1.0), Some(1.0), Some(1.0),
                    Some(1.0), Some(1.0), Some(1.0), Some(1.0),
                ])) as ArrayRef,
                Arc::new(Float64Array::from(vec![
                    Some(0.95), Some(0.98), Some(0.99), Some(0.99), Some(0.9),
                    Some(0.99), Some(0.99), Some(0.99), Some(0.99),
                ])) as ArrayRef,
                Arc::new(BooleanArray::from(vec![
                    false, false, true, false, false, false, false, false, false,
                ])) as ArrayRef,
                Arc::new(BooleanArray::from(vec![
                    false, false, false, true, false, false, false, false, false,
                ])) as ArrayRef,
            ],
        )
        .unwrap();
        let mut w1 = ArrowWriter::try_new(File::create(hive.join("CHR=1/part-0.parquet")).unwrap(), schema.clone(), None).unwrap();
        w1.write(&b1).unwrap();
        w1.close().unwrap();

        // CHR=2:
        // rs1: duplicate of CHR=1 rs1 (Z=99.0 must be ignored, CHR=1 Z=2.5 kept!)
        // rs8: pass (N=10000)
        // rs9: pass (N=10000)
        // rs10: fail low N=5000 (quantile(N,0.9)=10000 -> threshold=6667)
        let b2 = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(vec![Some("rs1"), Some("rs8"), Some("rs9"), Some("rs10")])) as ArrayRef,
                Arc::new(StringArray::from(vec![Some("A"), Some("G"), Some("T"), Some("A")])) as ArrayRef,
                Arc::new(StringArray::from(vec![Some("G"), Some("A"), Some("C"), Some("C")])) as ArrayRef,
                Arc::new(Float64Array::from(vec![Some(0.5), Some(0.3), Some(-0.1), Some(0.1)])) as ArrayRef,
                Arc::new(Float64Array::from(vec![Some(0.1); 4])) as ArrayRef,
                Arc::new(Float64Array::from(vec![Some(0.02); 4])) as ArrayRef,
                Arc::new(Float64Array::from(vec![Some(0.4); 4])) as ArrayRef,
                Arc::new(Int32Array::from(vec![Some(10000), Some(10000), Some(10000), Some(5000)])) as ArrayRef,
                Arc::new(Int32Array::from(vec![Some(9000), Some(9000), Some(9000), Some(4000)])) as ArrayRef,
                Arc::new(Float64Array::from(vec![Some(99.0), Some(3.0), Some(-1.0), Some(1.5)])) as ArrayRef,
                Arc::new(Float64Array::from(vec![Some(0.99); 4])) as ArrayRef,
                Arc::new(BooleanArray::from(vec![false; 4])) as ArrayRef,
                Arc::new(BooleanArray::from(vec![false; 4])) as ArrayRef,
            ],
        )
        .unwrap();
        let mut w2 = ArrowWriter::try_new(File::create(hive.join("CHR=2/part-0.parquet")).unwrap(), schema.clone(), None).unwrap();
        w2.write(&b2).unwrap();
        w2.close().unwrap();

        // CHR=X: non-weights SNP
        let bx = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(vec![Some("rs8888")])) as ArrayRef,
                Arc::new(StringArray::from(vec![Some("A")])) as ArrayRef,
                Arc::new(StringArray::from(vec![Some("G")])) as ArrayRef,
                Arc::new(Float64Array::from(vec![Some(0.1)])) as ArrayRef,
                Arc::new(Float64Array::from(vec![Some(0.1)])) as ArrayRef,
                Arc::new(Float64Array::from(vec![Some(0.5)])) as ArrayRef,
                Arc::new(Float64Array::from(vec![Some(0.2)])) as ArrayRef,
                Arc::new(Int32Array::from(vec![Some(10000)])) as ArrayRef,
                Arc::new(Int32Array::from(vec![Some(9000)])) as ArrayRef,
                Arc::new(Float64Array::from(vec![Some(1.0)])) as ArrayRef,
                Arc::new(Float64Array::from(vec![Some(0.99)])) as ArrayRef,
                Arc::new(BooleanArray::from(vec![false])) as ArrayRef,
                Arc::new(BooleanArray::from(vec![false])) as ArrayRef,
            ],
        )
        .unwrap();
        let mut wx = ArrowWriter::try_new(File::create(hive.join("CHR=X/part-0.parquet")).unwrap(), schema, None).unwrap();
        wx.write(&bx).unwrap();
        wx.close().unwrap();

        // Load with keep_strings + keep_extra_cols
        let opts = TidyGwasOpts {
            n_col: "EffectiveN".to_string(),
            keep_strings: true,
            keep_extra_cols: true,
            ..Default::default()
        };
        let ss = load_tidygwas(&dir.join("my_trait"), &wp, &opts).unwrap();
        assert_eq!(ss.name, "my_trait");
        assert_eq!(ss.rsid_strings(), vec!["rs1", "rs2", "rs8", "rs9"]);
        assert_eq!(ss.a1_strings(), vec!["A", "C", "G", "T"]);
        assert_eq!(ss.a2_strings(), vec!["G", "T", "A", "C"]);
        assert_eq!(ss.z.as_slice(), &[2.5, 2.0, 3.0, -1.0]);
        assert_eq!(ss.n.as_slice(), &[9000.0, 9000.0, 9000.0, 9000.0]);
        assert_eq!(ss.eur_idx.as_ref().unwrap().as_slice(), &[0, 1, 7, 8]);
        assert_eq!(ss.b.as_ref().unwrap().as_slice(), &[0.1, 0.2, 0.3, -0.1]);
        assert_eq!(ss.eaf.as_ref().unwrap().as_slice(), &[0.2, 0.3, 0.4, 0.4]);

        // Also test fast path without keep_strings (stack reconstruction)
        let ss_fast = load_tidygwas(&hive, &wp, &TidyGwasOpts::default()).unwrap();
        assert!(ss_fast.rsid_strings.is_none());
        let mut buf = [0u8; 24];
        assert_eq!(ss_fast.rsid_str_at(1, &mut buf), "rs2");
        assert_eq!(ss_fast.rsid_strings(), vec!["rs1", "rs2", "rs8", "rs9"]);
        assert_eq!(ss_fast.n.as_slice(), &[10000.0, 10000.0, 10000.0, 10000.0]);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_ldsr_v2_mixed_binary_and_nonbinary_roundtrip() {
        let dir = make_temp_dir("v2_mixed");
        let v1_dir = dir.join("v1");
        let v2_dir = dir.join("v2");
        let pack_path = dir.join("model.ldsrpack");
        std::fs::create_dir_all(&v1_dir).unwrap();

        // 4 reference SNPs, 3 of which are common (rows 0, 2, 3)
        let common_bools = vec![true, false, true, true];
        let cm_bm = CommonSnpsBitmask {
            n_total: 4,
            n_common: 3,
            words: RoSlice::from_vec(vec![0b1101u64]),
        };

        // 3 annotations: bin_a (binary {0,1}), cnt_b (integer counts 0..88), bin_c (binary {0,1})
        let annot_names = vec!["bin_a".to_string(), "cnt_b".to_string(), "bin_c".to_string()];
        let annot_schema = Arc::new(Schema::new(vec![
            Field::new("annot", DataType::Utf8, false),
            Field::new("m50", DataType::Float64, false),
            Field::new("m", DataType::Float64, false),
        ]));
        let annot_batch = RecordBatch::try_new(
            annot_schema.clone(),
            vec![
                Arc::new(StringArray::from(annot_names.clone())) as ArrayRef,
                Arc::new(Float64Array::from(vec![2.0, 10.0, 2.0])) as ArrayRef,
                Arc::new(Float64Array::from(vec![3.0, 14.0, 2.0])) as ArrayRef,
            ],
        )
        .unwrap();
        let mut aw = ArrowWriter::try_new(File::create(v1_dir.join("annot.parquet")).unwrap(), annot_schema, None).unwrap();
        aw.write(&annot_batch).unwrap();
        aw.close().unwrap();

        let ld_schema = Arc::new(Schema::new(vec![
            Field::new("SNP", DataType::Utf8, false),
            Field::new("bin_a", DataType::Float64, false),
            Field::new("cnt_b", DataType::Float64, false),
            Field::new("bin_c", DataType::Float64, false),
        ]));
        let ld_batch = RecordBatch::try_new(
            ld_schema.clone(),
            vec![
                Arc::new(StringArray::from(vec!["rs1", "rs3", "rs4"])) as ArrayRef,
                Arc::new(Float64Array::from(vec![1.5, 2.5, 3.5])) as ArrayRef,
                Arc::new(Float64Array::from(vec![12.25, 44.5, 88.75])) as ArrayRef,
                Arc::new(Float64Array::from(vec![0.5, 1.5, 2.5])) as ArrayRef,
            ],
        )
        .unwrap();
        let mut lw = ArrowWriter::try_new(File::create(v1_dir.join("ld.parquet")).unwrap(), ld_schema, None).unwrap();
        lw.write(&ld_batch).unwrap();
        lw.close().unwrap();

        // annot_ref.parquet has all 4 rows; common rows (0, 2, 3) have:
        // bin_a = [1, 0, 1]
        // cnt_b = [3, 0, 7]   (non-binary!)
        // bin_c = [1, 1, 0]
        let ar_schema = Arc::new(Schema::new(vec![
            Field::new("SNP", DataType::Utf8, false),
            Field::new("bin_a", DataType::Int32, false),
            Field::new("cnt_b", DataType::Int32, false),
            Field::new("bin_c", DataType::Int32, false),
        ]));
        let ar_batch = RecordBatch::try_new(
            ar_schema.clone(),
            vec![
                Arc::new(StringArray::from(vec!["rs1", "rs2", "rs3", "rs4"])) as ArrayRef,
                Arc::new(Int32Array::from(vec![1, 1, 0, 1])) as ArrayRef,
                Arc::new(Int32Array::from(vec![3, 99, 0, 7])) as ArrayRef,
                Arc::new(Int32Array::from(vec![1, 0, 1, 0])) as ArrayRef,
            ],
        )
        .unwrap();
        let mut arw = ArrowWriter::try_new(File::create(v1_dir.join("annot_ref.parquet")).unwrap(), ar_schema, None).unwrap();
        arw.write(&ar_batch).unwrap();
        arw.close().unwrap();

        // Convert to v2 with shard_size = 2 -> 2 shards (shard_000, shard_001)
        let (na, ns) = convert_to_ldsr_v2(&v1_dir, &v2_dir, Some((&common_bools, 3)), 2).unwrap();
        assert_eq!((na, ns), (3, 2));
        assert!(v2_dir.join("ld/shard_000.parquet").exists());
        assert!(v2_dir.join("ld/shard_001.parquet").exists());
        assert!(v2_dir.join("annot_ref_bits.parquet").exists());
        assert!(v2_dir.join("annot_ref.parquet").exists());

        // Load v2 WITHOUT passing common_mask (annot_ref_bits + ldsr_common_only annot_ref)
        let d_v2 = load_ld_dir(&v2_dir, None, true, None).unwrap();
        assert_eq!(d_v2.annot_names, annot_names);
        assert_eq!(d_v2.n_common_snps, 3);
        assert_eq!(d_v2.ld_cols[1].as_slice(), &[12.25, 44.5, 88.75]);
        let ca = d_v2.common_annots.as_ref().unwrap();
        assert!(matches!(ca[0], CommonAnnotCol::Bitset(_)));
        assert!(matches!(ca[1], CommonAnnotCol::Dense(_)));
        assert!(matches!(ca[2], CommonAnnotCol::Bitset(_)));

        // Exact overlap matrix:
        // bin_a = [1, 0, 1], cnt_b = [3, 0, 7], bin_c = [1, 1, 0]
        // [ [2, 10, 1], [10, 58, 3], [1, 3, 2] ]
        let refs: Vec<&CommonAnnotCol> = ca.iter().collect();
        let ov = compute_overlap_matrix(&refs, 3);
        assert_eq!(ov, vec![2.0, 10.0, 1.0, 10.0, 58.0, 3.0, 1.0, 3.0, 2.0]);

        // Test subset_annots across mixed shards
        let sub = vec!["cnt_b".to_string(), "bin_c".to_string()];
        let d_sub = load_ld_dir(&v2_dir, Some(&sub), true, None).unwrap();
        assert_eq!(d_sub.annot_names, sub);
        let sub_refs: Vec<&CommonAnnotCol> = d_sub.common_annots.as_ref().unwrap().iter().collect();
        assert_eq!(compute_overlap_matrix(&sub_refs, 3), vec![58.0, 3.0, 3.0, 2.0]);

        // Test pack_ld_dir_with_bitmask on v2 dir WITHOUT passing common_mask!
        let hm3 = WeightsPanel::new(
            RoSlice::from_vec(vec![snp_key(b"rs1"), snp_key(b"rs3"), snp_key(b"rs4")]),
            RoSlice::from_vec(vec![1.0, 2.0, 3.0]),
        );
        pack_ld_dir_with_bitmask(&v2_dir, &hm3, Some(&cm_bm), &pack_path).unwrap();
        let d_pack = load_ld_dir(&pack_path, None, true, None).unwrap();
        assert_eq!(d_pack.intra_overlap.as_ref().unwrap().as_slice(), ov.as_slice());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_ldsrpack_bounds_check_and_mixed_chunk_alleles() {
        let dir = make_temp_dir("safety");
        std::fs::create_dir_all(&dir).unwrap();

        // 1. Corrupt/truncated .ldsrpack must fail gracefully with Err
        let bad_pack = dir.join("bad.ldsrpack");
        let mut raw = vec![0u8; 256];
        raw[0..8].copy_from_slice(LDBIN_MAGIC);
        raw[8..12].copy_from_slice(&1u32.to_le_bytes());
        raw[24..32].copy_from_slice(&5u64.to_le_bytes());
        raw[40..48].copy_from_slice(&200u64.to_le_bytes());
        raw[48..56].copy_from_slice(&1000u64.to_le_bytes());
        std::fs::write(&bad_pack, &raw).unwrap();
        assert!(load_ldsrpack(&bad_pack, None, false).is_err());

        // 2. finalize_decoded_chunks when chunks differ in allele availability
        let c1 = ChunkDecoded {
            keys: vec![snp_key(b"rs1")],
            eur_idx: vec![0],
            z: vec![2.5],
            n: vec![10000.0],
            a1: vec![1],
            a2: vec![3],
            rsid_strings: vec!["rs1".to_string()],
            a1_strings: vec!["A".to_string()],
            a2_strings: vec!["G".to_string()],
            b: vec![],
            se: vec![],
            p: vec![],
            eaf: vec![],
            has_b: false,
            has_se: false,
            has_p: false,
            has_eaf: false,
        };
        let c2 = ChunkDecoded {
            keys: vec![snp_key(b"rs2")],
            eur_idx: vec![1],
            z: vec![-1.5],
            n: vec![10000.0],
            a1: vec![],
            a2: vec![],
            rsid_strings: vec!["rs2".to_string()],
            a1_strings: vec![],
            a2_strings: vec![],
            b: vec![],
            se: vec![],
            p: vec![],
            eaf: vec![],
            has_b: false,
            has_se: false,
            has_p: false,
            has_eaf: false,
        };
        let opts = TidyGwasOpts {
            keep_strings: true,
            ..Default::default()
        };
        let ss = finalize_decoded_chunks("mix".to_string(), vec![c1, c2], &opts, false, None);
        assert_eq!(ss.len(), 2);
        assert!(ss.a1.is_empty());
        assert!(ss.a2.is_empty());
        assert_eq!(ss.rsid_strings(), vec!["rs1".to_string(), "rs2".to_string()]);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
