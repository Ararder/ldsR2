use anyhow::{bail, Context, Result};
use flate2::read::MultiGzDecoder;
use rayon::prelude::*;
use std::collections::HashSet;
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;
use std::sync::Arc;

/// Zero-branch read-only slice backed by either an owned `Vec<T>` or a memory-mapped file.
pub struct RoSlice<T> {
    ptr: *const T,
    len: usize,
    _owner: SliceOwner<T>,
}

enum SliceOwner<T> {
    Empty,
    Owned(Vec<T>),
    Mapped(#[allow(dead_code)] Arc<MappedFile>),
    /// Sound interior-mutable cell backing (used by progressive `.annot.gz` streaming).
    SyncCell(#[allow(dead_code)] Arc<Box<[std::cell::UnsafeCell<T>]>>),
}

unsafe impl<T: Send + Sync> Send for RoSlice<T> {}
unsafe impl<T: Send + Sync> Sync for RoSlice<T> {}

impl<T> RoSlice<T> {
    #[inline]
    pub fn empty() -> Self {
        Self {
            ptr: std::ptr::NonNull::<T>::dangling().as_ptr(),
            len: 0,
            _owner: SliceOwner::Empty,
        }
    }

    #[inline]
    pub fn from_vec(v: Vec<T>) -> Self {
        let ptr = v.as_ptr();
        let len = v.len();
        Self {
            ptr,
            len,
            _owner: SliceOwner::Owned(v),
        }
    }

    #[inline]
    pub fn from_sync_cell(buf: Arc<Box<[std::cell::UnsafeCell<T>]>>) -> Self {
        let ptr = buf.as_ptr() as *const T;
        let len = buf.len();
        Self {
            ptr,
            len,
            _owner: SliceOwner::SyncCell(buf),
        }
    }

    #[inline]
    pub unsafe fn read_unchecked(&self, i: usize) -> T
    where
        T: Copy,
    {
        *self.ptr.add(i)
    }

    #[inline]
    pub unsafe fn from_mapped(file: Arc<MappedFile>, ptr: *const T, len: usize) -> Self {
        Self {
            ptr,
            len,
            _owner: SliceOwner::Mapped(file),
        }
    }

    #[inline]
    pub fn as_slice(&self) -> &[T] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    #[inline]
    pub fn into_vec(self) -> Vec<T>
    where
        T: Copy,
    {
        match self._owner {
            SliceOwner::Owned(v) => v,
            SliceOwner::Empty => Vec::new(),
            SliceOwner::Mapped(_) | SliceOwner::SyncCell(_) => self.as_slice().to_vec(),
        }
    }
}

impl<T> std::ops::Deref for RoSlice<T> {
    type Target = [T];
    #[inline]
    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}

/// Advise Linux kernel to back a large slice with 2 MiB Transparent Huge Pages (MADV_HUGEPAGE).
/// Reduces minor page faults by 512x and eliminates L2 DTLB page walks during AVX-512 GEMM.
#[inline]
pub fn hint_hugepage<T>(buf: &[T]) {
    #[cfg(target_os = "linux")]
    {
        extern "C" {
            fn madvise(addr: *mut std::ffi::c_void, length: usize, advice: i32) -> i32;
        }
        let adv = if std::env::var_os("LDSC_NO_THP").is_some() { 15 } else { 14 };
        const MADV_HUGEPAGE: i32 = 14;
        let _ = MADV_HUGEPAGE;
        let bytes = std::mem::size_of_val(buf);
        if bytes >= 2 * 1024 * 1024 {
            let ptr = buf.as_ptr() as usize;
            let aligned_ptr = ptr & !4095usize;
            let aligned_len = bytes + (ptr - aligned_ptr);
            unsafe {
                let _ = madvise(aligned_ptr as *mut std::ffi::c_void, aligned_len, adv);
            }
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = buf;
    }
}

/// 2 MiB-aligned byte buffer (THP-friendly). Either heap-allocated (uninitialized) or an
/// anonymous mmap pre-populated with zeroed pages (`prefault_anon`, meant for a background thread).
pub struct AlignedBuf {
    ptr: *mut u8,
    len: usize,
    kind: BufKind,
}

enum BufKind {
    Empty,
    Heap { cap: usize },
    #[allow(dead_code)]
    Mmap { base: usize, map_len: usize },
    MappedFile { _file: Arc<MappedFile> },
}

unsafe impl Send for AlignedBuf {}
unsafe impl Sync for AlignedBuf {}

#[cfg(target_os = "linux")]
extern "C" {
    fn mmap(addr: *mut std::ffi::c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut std::ffi::c_void;
    fn munmap(addr: *mut std::ffi::c_void, len: usize) -> i32;
    fn madvise(addr: *mut std::ffi::c_void, length: usize, advice: i32) -> i32;
}

impl AlignedBuf {
    const ALIGN: usize = 2 * 1024 * 1024;

    pub fn new_uninit(len: usize) -> Self {
        if len == 0 {
            return Self { ptr: std::ptr::NonNull::<u8>::dangling().as_ptr(), len: 0, kind: BufKind::Empty };
        }
        let cap = (len + Self::ALIGN - 1) & !(Self::ALIGN - 1);
        let layout = std::alloc::Layout::from_size_align(cap, Self::ALIGN).unwrap();
        let ptr = unsafe { std::alloc::alloc(layout) };
        if ptr.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        hint_hugepage(unsafe { std::slice::from_raw_parts(ptr, cap) });
        Self { ptr, len, kind: BufKind::Heap { cap } }
    }

    /// Anonymous zeroed mapping of `len` bytes, eagerly populated (MADV_POPULATE_WRITE) with
    /// transparent huge pages, so later writes take no page faults.
    pub fn prefault_anon(len: usize) -> Self {
        #[cfg(target_os = "linux")]
        if len > 0 {
            const PROT_RW: i32 = 1 | 2;
            const MAP_PRIVATE: i32 = 2;
            const MAP_ANONYMOUS: i32 = 0x20;
            const MADV_HUGEPAGE: i32 = 14;
            const MADV_POPULATE_WRITE: i32 = 23;
            let map_len = len + Self::ALIGN;
            unsafe {
                let p = mmap(std::ptr::null_mut(), map_len, PROT_RW, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                if p as isize != -1 && !p.is_null() {
                    let base = p as usize;
                    let aligned = (base + Self::ALIGN - 1) & !(Self::ALIGN - 1);
                    let _ = madvise(aligned as *mut _, map_len - (aligned - base), MADV_HUGEPAGE);
                    let t = std::time::Instant::now();
                    let r = madvise(aligned as *mut _, (len + 4095) & !4095, MADV_POPULATE_WRITE);
                    if std::env::var_os("LDSC_TIMING").is_some() {
                        eprintln!("  [prefault] {} MB ret={} {:.4}s", len >> 20, r, t.elapsed().as_secs_f64());
                    }
                    return Self { ptr: aligned as *mut u8, len, kind: BufKind::Mmap { base, map_len } };
                }
            }
        }
        let mut b = Self::new_uninit(len);
        b.fill(0);
        b
    }

    /// Shrink the logical length (memory stays allocated).
    pub fn truncate(&mut self, new_len: usize) {
        assert!(new_len <= self.len);
        self.len = new_len;
    }

    /// Zero-copy read-only view into an aligned offset of a `MappedFile`.
    pub fn from_mapped(file: Arc<MappedFile>, offset: usize, len: usize) -> Self {
        if len == 0 {
            return Self {
                ptr: std::ptr::NonNull::<u8>::dangling().as_ptr(),
                len: 0,
                kind: BufKind::Empty,
            };
        }
        let raw = file.as_slice();
        assert!(offset + len <= raw.len());
        let ptr = unsafe { raw.as_ptr().add(offset) as *mut u8 };
        Self {
            ptr,
            len,
            kind: BufKind::MappedFile { _file: file },
        }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        match self.kind {
            BufKind::Empty | BufKind::MappedFile { .. } => {}
            BufKind::Heap { cap } => unsafe {
                std::alloc::dealloc(self.ptr, std::alloc::Layout::from_size_align(cap, Self::ALIGN).unwrap());
            },
            BufKind::Mmap { base, map_len } => {
                #[cfg(target_os = "linux")]
                unsafe {
                    munmap(base as *mut _, map_len);
                }
                let _ = (base, map_len);
            }
        }
    }
}

impl std::ops::Deref for AlignedBuf {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl std::ops::DerefMut for AlignedBuf {
    fn deref_mut(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

/// Buffers allocated and first-touched on a background thread while .bim/.fam are parsed.
#[derive(Default)]
pub struct BedPrealloc {
    pub buf: Option<AlignedBuf>,
    pub f64s: Vec<Vec<f64>>,
    pub i64s: Vec<Vec<i64>>,
    pub idx: Option<Vec<usize>>,
}

impl BedPrealloc {
    pub fn build(m_est: usize, buf_bytes: usize) -> Self {
        let t0 = std::time::Instant::now();
        let r = Self::build_inner(m_est, buf_bytes);
        if std::env::var_os("LDSC_TIMING").is_some() {
            eprintln!("  [prealloc] built in {:.4}s", t0.elapsed().as_secs_f64());
        }
        r
    }

    fn build_inner(m_est: usize, buf_bytes: usize) -> Self {
        // Touch the per-SNP arrays on a few helper threads while this one populates the planes.
        let hf: Vec<std::thread::JoinHandle<Vec<f64>>> = (0..6)
            .map(|_| std::thread::spawn(move || {
                let mut v = Vec::with_capacity(m_est);
                v.resize(m_est, 0.0f64);
                v
            }))
            .collect();
        let hi: Vec<std::thread::JoinHandle<Vec<i64>>> = (0..2)
            .map(|_| std::thread::spawn(move || {
                let mut v = Vec::with_capacity(m_est);
                v.resize(m_est, 0i64);
                v
            }))
            .collect();
        let hx = std::thread::spawn(move || {
            let mut v = Vec::with_capacity(m_est);
            v.resize(m_est, 0usize);
            v
        });
        let buf = Some(AlignedBuf::prefault_anon(buf_bytes));
        Self {
            buf,
            f64s: hf.into_iter().filter_map(|h| h.join().ok()).collect(),
            i64s: hi.into_iter().filter_map(|h| h.join().ok()).collect(),
            idx: hx.join().ok(),
        }
    }
}

/// Read-only memory-mapped file (falls back to an owned buffer when mmap is unavailable).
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
                fn mmap(addr: *mut std::ffi::c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut std::ffi::c_void;
            }
            let f = File::open(path).with_context(|| format!("Failed to open {}", path.display()))?;
            let len = f.metadata()?.len() as usize;
            if len > 0 {
                const PROT_READ: i32 = 1;
                const MAP_PRIVATE: i32 = 2;
                #[cfg(target_os = "linux")]
                const EXTRA_FLAGS: i32 = 0x8000; // MAP_POPULATE
                #[cfg(not(target_os = "linux"))]
                const EXTRA_FLAGS: i32 = 0;
                let p = unsafe { mmap(std::ptr::null_mut(), len, PROT_READ, MAP_PRIVATE | EXTRA_FLAGS, f.as_raw_fd(), 0) };
                if p as isize != -1 && !p.is_null() {
                    return Ok(Self { ptr: p as *const u8, len, owned: None });
                }
            }
        }
        let v = std::fs::read(path).with_context(|| format!("Failed to read {}", path.display()))?;
        Ok(Self { ptr: v.as_ptr(), len: v.len(), owned: Some(v) })
    }

    pub fn open_lazy(path: &Path) -> Result<Self> {
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        {
            use std::os::unix::io::AsRawFd;
            extern "C" {
                fn mmap(addr: *mut std::ffi::c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut std::ffi::c_void;
            }
            let f = File::open(path).with_context(|| format!("Failed to open {}", path.display()))?;
            let len = f.metadata()?.len() as usize;
            if len > 0 {
                const PROT_READ: i32 = 1;
                const MAP_PRIVATE: i32 = 2;
                let p = unsafe { mmap(std::ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, f.as_raw_fd(), 0) };
                if p as isize != -1 && !p.is_null() {
                    return Ok(Self { ptr: p as *const u8, len, owned: None });
                }
            }
        }
        let v = std::fs::read(path).with_context(|| format!("Failed to read {}", path.display()))?;
        Ok(Self { ptr: v.as_ptr(), len: v.len(), owned: Some(v) })
    }

    #[inline]
    pub fn advise_willneed(&self, off: usize, len: usize) {
        #[cfg(target_os = "linux")]
        if self.owned.is_none() && len > 0 && off + len <= self.len {
            const MADV_WILLNEED: i32 = 3;
            let addr = (self.ptr as usize) + off;
            let aligned = addr & !4095usize;
            let alen = len + (addr - aligned);
            unsafe {
                let _ = madvise(aligned as *mut std::ffi::c_void, alen, MADV_WILLNEED);
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (off, len);
        }
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        if let Some(ref v) = self.owned {
            return v;
        }
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl Drop for MappedFile {
    fn drop(&mut self) {
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        if self.owned.is_none() && self.len > 0 {
            extern "C" {
                fn munmap(addr: *mut std::ffi::c_void, len: usize) -> i32;
            }
            unsafe {
                munmap(self.ptr as *mut std::ffi::c_void, self.len);
            }
        }
    }
}

/// Compact zero-copy .bim metadata backed either by a raw `.bim` file or a `.ldscref` binary file.
pub enum BimData {
    Text {
        raw: MappedFile,
        chr_spans: Vec<(u32, u32)>,
        snp_spans: Vec<(u32, u32)>,
        bp_raw_spans: Vec<(u32, u32)>,
        cm: Vec<f64>,
        bp: Vec<f64>,
    },
    Ref(crate::l2::refbin::RefBim),
}

impl BimData {
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            BimData::Text { snp_spans, .. } => snp_spans.len(),
            BimData::Ref(r) => r.len_raw(),
        }
    }

    #[inline]
    pub fn chr_bytes(&self, i: usize) -> &[u8] {
        match self {
            BimData::Text { raw, chr_spans, .. } => {
                let (s, l) = chr_spans[i];
                &raw.as_slice()[s as usize..(s + l) as usize]
            }
            BimData::Ref(r) => r.chr_bytes_kept(i),
        }
    }

    #[inline]
    pub fn snp_bytes(&self, i: usize) -> &[u8] {
        match self {
            BimData::Text { raw, snp_spans, .. } => {
                let (s, l) = snp_spans[i];
                &raw.as_slice()[s as usize..(s + l) as usize]
            }
            BimData::Ref(r) => r.snp_bytes_raw(i),
        }
    }

    #[inline]
    pub fn bp_raw_bytes(&self, i: usize) -> &[u8] {
        match self {
            BimData::Text { raw, bp_raw_spans, .. } => {
                let (s, l) = bp_raw_spans[i];
                &raw.as_slice()[s as usize..(s + l) as usize]
            }
            BimData::Ref(r) => r.bp_raw_bytes_kept(i),
        }
    }

    /// Fast pre-formatted `CHR\tSNP\tBP` bytes for kept SNP index `kept_idx` (zero-copy on `.ldscref`).
    #[inline]
    pub fn row_prefix_bytes_kept(&self, kept_idx: usize) -> Option<&[u8]> {
        match self {
            BimData::Text { .. } => None,
            BimData::Ref(r) => Some(r.row_prefix_bytes_kept(kept_idx)),
        }
    }

    #[inline]
    pub fn snp_bytes_kept(&self, geno: &GenotypeMatrix, kept_idx: usize) -> &[u8] {
        match self {
            BimData::Text { .. } => self.snp_bytes(geno.kept_snp(kept_idx)),
            BimData::Ref(r) => r.snp_bytes_kept(kept_idx),
        }
    }

    #[inline]
    pub fn chr_bytes_kept_or_orig(&self, kept_idx: usize, orig_idx: usize) -> &[u8] {
        match self {
            BimData::Text { .. } => self.chr_bytes(orig_idx),
            BimData::Ref(r) => r.chr_bytes_kept(kept_idx),
        }
    }

    #[inline]
    pub fn bp_kept_or_orig(&self, kept_idx: usize, orig_idx: usize) -> f64 {
        match self {
            BimData::Text { bp, .. } => bp[orig_idx],
            BimData::Ref(r) => r.bp_kept[kept_idx],
        }
    }

    #[inline]
    pub fn cm_raw(&self, orig_idx: usize) -> f64 {
        match self {
            BimData::Text { cm, .. } => cm[orig_idx],
            BimData::Ref(r) => r.cm_kept[orig_idx],
        }
    }

    #[inline]
    pub fn bp_raw(&self, orig_idx: usize) -> f64 {
        match self {
            BimData::Text { bp, .. } => bp[orig_idx],
            BimData::Ref(r) => r.bp_kept[orig_idx],
        }
    }

    pub fn cm_kept(&self, geno: &GenotypeMatrix) -> std::borrow::Cow<'_, [f64]> {
        match self {
            BimData::Ref(r) => std::borrow::Cow::Borrowed(&r.cm_kept[..]),
            BimData::Text { cm, .. } => {
                if geno.all_kept {
                    std::borrow::Cow::Borrowed(&cm[..geno.m])
                } else {
                    std::borrow::Cow::Owned((0..geno.m).map(|j| cm[geno.kept_snp(j)]).collect())
                }
            }
        }
    }

    pub fn bp_kept(&self, geno: &GenotypeMatrix) -> std::borrow::Cow<'_, [f64]> {
        match self {
            BimData::Ref(r) => std::borrow::Cow::Borrowed(&r.bp_kept[..]),
            BimData::Text { bp, .. } => {
                if geno.all_kept {
                    std::borrow::Cow::Borrowed(&bp[..geno.m])
                } else {
                    std::borrow::Cow::Owned((0..geno.m).map(|j| bp[geno.kept_snp(j)]).collect())
                }
            }
        }
    }
}

pub struct FamData {
    pub iids: Vec<String>,
}

/// Compact SNP-major genotype matrix (either owned or zero-copy mmap from `.ldscref`).
pub struct GenotypeMatrix {
    pub m: usize,
    pub n: usize,
    /// Row stride in bytes (multiple of 64 for cache-line & AVX-512 alignment).
    pub stride_bytes: usize,
    /// Number of 4-individual chunks: ceil(n / 4).
    pub k4: usize,
    /// Row-major (m, stride_bytes) u8 dosages in {0, 1, 2}; missing and padding are 0.
    /// Empty when the ternary engine is used (it only needs `tern`).
    pub dosages: AlignedBuf,
    /// Balanced-ternary planes (see tern.rs): `tern_w` 512-individual blocks x (nz, neg) x 64 B per SNP.
    pub tern: AlignedBuf,
    pub tern_w: usize,
    /// S_i = Σ_k g_ik (missing counted as 0) and S_i - n, as exact integers.
    pub gsum: RoSlice<i64>,
    pub sadj: RoSlice<i64>,
    /// True when the ternary popcount engine is active (else VNNI/scalar on `dosages`).
    pub use_tern: bool,
    /// Per-SNP mean over non-missing individuals.
    pub avg: RoSlice<f64>,
    /// Per-SNP `1.0 / std_i` (ddof=0 over all n individuals after mean imputation).
    pub inv_std: RoSlice<f64>,
    /// Per-SNP `inv_std[i] / (n as f64)`.
    pub inv_n_std: RoSlice<f64>,
    /// Per-SNP `avg[i] * inv_std[i]`.
    pub c_shift: RoSlice<f64>,
    /// Original .bim indices of kept SNPs (empty when `all_kept == true`, i.e., `kept_snp(j) == j`).
    pub kept_snps_u32: RoSlice<u32>,
    pub all_kept: bool,
    #[allow(dead_code)]
    pub freq: RoSlice<f64>,
    pub maf: RoSlice<f64>,
    /// Sparse missingness structures (empty when `has_any_miss == false`).
    pub has_any_miss: bool,
    /// Prefix sum of `(n_miss[i] > 0) as u32`, length `m + 1`.
    pub miss_prefix_count: RoSlice<u32>,
    /// CSR offsets into `miss_indices`, length `m + 1`.
    pub miss_offsets: RoSlice<u32>,
    /// Sorted missing individual indices for each SNP.
    pub miss_indices: RoSlice<u32>,
    /// Maps SNP `i` -> dense row index in `miss_bitsets`, or `u32::MAX` if no missing genotypes.
    pub miss_snp_id: RoSlice<u32>,
    /// Bitsets (row-major, `miss_n_words` u64s per missing SNP) for O(1) popcnt intersection.
    pub miss_bitsets: RoSlice<u64>,
    pub miss_n_words: usize,
}

impl GenotypeMatrix {
    #[inline]
    pub fn kept_snp(&self, j: usize) -> usize {
        if self.all_kept {
            j
        } else {
            self.kept_snps_u32[j] as usize
        }
    }

    pub fn build_keep_map(&self, m_raw: usize) -> Vec<u32> {
        let mut map = vec![u32::MAX; m_raw];
        if self.all_kept {
            for j in 0..self.m {
                map[j] = j as u32;
            }
        } else {
            for (j, &orig) in self.kept_snps_u32.iter().enumerate() {
                map[orig as usize] = j as u32;
            }
        }
        map
    }

    #[inline]
    pub fn range_has_miss(&self, start: usize, end: usize) -> bool {
        self.has_any_miss && self.miss_prefix_count[end] != self.miss_prefix_count[start]
    }

    #[inline]
    pub fn snp_miss_indices(&self, i: usize) -> &[u32] {
        let s = self.miss_offsets[i] as usize;
        let e = self.miss_offsets[i + 1] as usize;
        &self.miss_indices[s..e]
    }

    #[inline]
    pub fn snp_miss_bitset(&self, i: usize) -> Option<&[u64]> {
        let id = self.miss_snp_id[i];
        if id == u32::MAX {
            None
        } else {
            let off = (id as usize) * self.miss_n_words;
            Some(&self.miss_bitsets[off..off + self.miss_n_words])
        }
    }
}

pub fn open_maybe_gz(path: &Path) -> Result<Box<dyn BufRead>> {
    let file = File::open(path).with_context(|| format!("Failed to open {}", path.display()))?;
    let is_gz = path
        .to_str()
        .map(|s| s.ends_with(".gz"))
        .unwrap_or(false);
    if is_gz {
        Ok(Box::new(BufReader::with_capacity(
            512 * 1024,
            MultiGzDecoder::new(file),
        )))
    } else {
        Ok(Box::new(BufReader::with_capacity(512 * 1024, file)))
    }
}

#[inline]
fn parse_u64_ascii(b: &[u8]) -> Option<u64> {
    if b.is_empty() {
        return None;
    }
    let mut acc = 0u64;
    for &c in b {
        let d = c.wrapping_sub(b'0');
        if d > 9 {
            return None;
        }
        acc = acc.checked_mul(10)?.checked_add(d as u64)?;
    }
    Some(acc)
}

#[inline]
fn parse_f64_fast(b: &[u8]) -> Result<f64> {
    if b == b"0" {
        return Ok(0.0);
    }
    if let Some(v) = parse_u64_ascii(b) {
        return Ok(v as f64);
    }
    let s = std::str::from_utf8(b)?;
    Ok(s.parse::<f64>()?)
}

pub fn read_bim(path: &Path) -> Result<BimData> {
    let dbg = std::env::var_os("LDSC_TIMING").is_some();
    let t0 = std::time::Instant::now();
    let map = MappedFile::open(path)?;
    let raw: &[u8] = map.as_slice();
    if raw.len() > u32::MAX as usize {
        bail!(".bim file {} exceeds 4 GiB limit", path.display());
    }
    let base_ptr = raw.as_ptr() as usize;

    let num_threads = rayon::current_num_threads().max(1);
    let chunk_ranges: Vec<(usize, usize)> = if raw.len() < 128 * 1024 || num_threads == 1 {
        vec![(0, raw.len())]
    } else {
        let target_chunks = (num_threads * 4).min(256);
        let step = (raw.len() + target_chunks - 1) / target_chunks;
        let mut ranges = Vec::with_capacity(target_chunks);
        let mut pos = 0usize;
        while pos < raw.len() {
            let mut end = (pos + step).min(raw.len());
            while end < raw.len() && raw[end - 1] != b'\n' {
                end += 1;
            }
            ranges.push((pos, end));
            pos = end;
        }
        ranges
    };

    // Pass 1: count non-empty lines per chunk; pass 2: parse straight into final arrays.
    let counts: Vec<usize> = chunk_ranges
        .par_iter()
        .map(|&(s0, e0)| {
            raw[s0..e0]
                .split(|&b| b == b'\n')
                .filter(|l| !trim_ascii_whitespace(l).is_empty())
                .count()
        })
        .collect();
    let mut offs = Vec::with_capacity(counts.len());
    let mut total = 0usize;
    for &c in &counts {
        offs.push(total);
        total += c;
    }
    let mut chr_spans: Vec<(u32, u32)> = Vec::with_capacity(total);
    let mut snp_spans: Vec<(u32, u32)> = Vec::with_capacity(total);
    let mut bp_raw_spans: Vec<(u32, u32)> = Vec::with_capacity(total);
    let mut cm: Vec<f64> = Vec::with_capacity(total);
    let mut bp: Vec<f64> = Vec::with_capacity(total);
    #[derive(Clone, Copy)]
    struct P<T>(*mut T);
    unsafe impl<T> Send for P<T> {}
    unsafe impl<T> Sync for P<T> {}
    let (pc, ps, pb, pcm, pbp) = (
        P(chr_spans.as_mut_ptr()),
        P(snp_spans.as_mut_ptr()),
        P(bp_raw_spans.as_mut_ptr()),
        P(cm.as_mut_ptr()),
        P(bp.as_mut_ptr()),
    );
    chunk_ranges
        .par_iter()
        .zip(offs.par_iter())
        .try_for_each(|(&(s0, e0), &off)| -> Result<()> {
            let (pc, ps, pb, pcm, pbp) = (pc, ps, pb, pcm, pbp);
            let mut k = off;
            for raw_line in raw[s0..e0].split(|&b| b == b'\n') {
                let line = trim_ascii_whitespace(raw_line);
                if line.is_empty() {
                    continue;
                }
                let mut fields = split_ascii_ws(line);
                let c = fields.next().context("Missing CHR column on .bim line")?;
                let sn = fields.next().context("Missing SNP column on .bim line")?;
                let cm_b = fields.next().context("Missing CM column on .bim line")?;
                let bp_b = fields.next().context("Missing BP column on .bim line")?;
                let cm_val = parse_f64_fast(cm_b)
                    .with_context(|| format!("Invalid CM '{}'", String::from_utf8_lossy(cm_b)))?;
                let bp_val = parse_f64_fast(bp_b)
                    .with_context(|| format!("Invalid BP '{}'", String::from_utf8_lossy(bp_b)))?;
                unsafe {
                    *pc.0.add(k) = ((c.as_ptr() as usize - base_ptr) as u32, c.len() as u32);
                    *ps.0.add(k) = ((sn.as_ptr() as usize - base_ptr) as u32, sn.len() as u32);
                    *pb.0.add(k) = ((bp_b.as_ptr() as usize - base_ptr) as u32, bp_b.len() as u32);
                    *pcm.0.add(k) = cm_val;
                    *pbp.0.add(k) = bp_val;
                }
                k += 1;
            }
            Ok(())
        })?;
    unsafe {
        chr_spans.set_len(total);
        snp_spans.set_len(total);
        bp_raw_spans.set_len(total);
        cm.set_len(total);
        bp.set_len(total);
    }
    if dbg {
        eprintln!("  [bim] {:.4}s", t0.elapsed().as_secs_f64());
    }
    Ok(BimData::Text {
        raw: map,
        chr_spans,
        snp_spans,
        bp_raw_spans,
        cm,
        bp,
    })
}

pub fn read_fam(path: &Path) -> Result<FamData> {
    let bytes = std::fs::read(path).with_context(|| format!("Failed to read {}", path.display()))?;
    let mut iids = Vec::new();
    for (line_idx, raw_line) in bytes.split(|&b| b == b'\n').enumerate() {
        let line = trim_ascii_whitespace(raw_line);
        if line.is_empty() {
            continue;
        }
        let mut fields = split_ascii_ws(line);
        let _fid = fields
            .next()
            .with_context(|| format!("Missing FID column on .fam line {}", line_idx + 1))?;
        let iid = fields
            .next()
            .with_context(|| format!("Missing IID column on .fam line {}", line_idx + 1))?;
        iids.push(std::str::from_utf8(iid)?.to_owned());
    }
    Ok(FamData { iids })
}

/// Fast non-cryptographic 64-bit hash (FNV-1a / wyhash-style mix) for SNP IDs.
#[inline]
fn hash_bytes_fast(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    let mut i = 0usize;
    while i + 8 <= bytes.len() {
        let w = u64::from_ne_bytes(bytes[i..i + 8].try_into().unwrap());
        h = (h ^ w).wrapping_mul(0x517cc1b727220a95);
        i += 8;
    }
    while i < bytes.len() {
        h = (h ^ (bytes[i] as u64)).wrapping_mul(0x100000001b3);
        i += 1;
    }
    h ^ (h >> 33)
}

/// Flat open-addressing hash table mapping SNP byte slices -> kept indices (zero per-key Vec allocs!).
/// Handles duplicate SNP IDs via an intrusive linked list (`next_dup`).
struct FlatSnpMap<'a> {
    bim: &'a BimData,
    geno: &'a GenotypeMatrix,
    /// Table slots: `u32::MAX` = empty, else `(kept_idx as u32)` with cached 32-bit hash tag.
    slots: Vec<(u32, u32)>, // (hash_tag, kept_idx)
    next_dup: Vec<u32>,
    mask: usize,
}

impl<'a> FlatSnpMap<'a> {
    fn build(bim: &'a BimData, geno: &'a GenotypeMatrix) -> Self {
        let m = geno.m;
        let cap = (m * 2).next_power_of_two().max(16);
        let mask = cap - 1;
        let mut slots = vec![(0u32, u32::MAX); cap];
        let mut next_dup = vec![u32::MAX; m];

        for j in 0..m {
            let key = bim.snp_bytes_kept(geno, j);
            let h = hash_bytes_fast(key);
            let tag = (h >> 32) as u32;
            let mut idx = (h as usize) & mask;
            loop {
                let (s_tag, s_val) = slots[idx];
                if s_val == u32::MAX {
                    slots[idx] = (tag, j as u32);
                    break;
                }
                if s_tag == tag && bim.snp_bytes_kept(geno, s_val as usize) == key {
                    // Duplicate SNP ID: chain into intrusive list
                    next_dup[j] = s_val;
                    slots[idx] = (tag, j as u32);
                    break;
                }
                idx = (idx + 1) & mask;
            }
        }
        Self {
            bim,
            geno,
            slots,
            next_dup,
            mask,
        }
    }

    #[inline]
    fn lookup(&self, key: &[u8]) -> Option<u32> {
        let h = hash_bytes_fast(key);
        let tag = (h >> 32) as u32;
        let mut idx = (h as usize) & self.mask;
        loop {
            let (s_tag, s_val) = unsafe { *self.slots.get_unchecked(idx) };
            if s_val == u32::MAX {
                return None;
            }
            if s_tag == tag && self.bim.snp_bytes_kept(self.geno, s_val as usize) == key {
                return Some(s_val);
            }
            idx = (idx + 1) & self.mask;
        }
    }
}

pub fn read_print_snps_raw(path: &Path) -> Result<Vec<u8>> {
    let is_gz = path.to_str().map(|s| s.ends_with(".gz")).unwrap_or(false);
    if !is_gz {
        std::fs::read(path).with_context(|| format!("Failed to read {}", path.display()))
    } else {
        let mut reader = open_maybe_gz(path)?;
        let mut buf = Vec::new();
        reader.read_to_end(&mut buf)?;
        Ok(buf)
    }
}

pub fn read_print_snps_mask(
    path: &Path,
    bim: &BimData,
    geno: &GenotypeMatrix,
) -> Result<(Vec<bool>, usize)> {
    // Overlap reading the file with building the flat hash table!
    let (raw_res, map) = rayon::join(
        || read_print_snps_raw(path),
        || FlatSnpMap::build(bim, geno),
    );
    let raw_bytes = raw_res?;
    match_print_snps_bytes(&raw_bytes, path, &map, geno.m)
}

pub fn match_print_snps_from_raw(
    raw_bytes: &[u8],
    path: &Path,
    bim: &BimData,
    geno: &GenotypeMatrix,
) -> Result<(Vec<bool>, usize)> {
    let map = FlatSnpMap::build(bim, geno);
    match_print_snps_bytes(raw_bytes, path, &map, geno.m)
}

fn match_print_snps_bytes(
    raw_bytes: &[u8],
    path: &Path,
    map: &FlatSnpMap<'_>,
    m: usize,
) -> Result<(Vec<bool>, usize)> {
    let num_threads = rayon::current_num_threads().max(1);
    if raw_bytes.len() < 256 * 1024 || num_threads == 1 {
        let mut mask = vec![false; m];
        let mut n_read = 0usize;
        for (line_idx, raw_line) in raw_bytes.split(|&b| b == b'\n').enumerate() {
            let line = trim_ascii_whitespace(raw_line);
            if line.is_empty() {
                continue;
            }
            // Fast path: check if any internal whitespace exists
            if line.iter().any(|b| b.is_ascii_whitespace()) {
                bail!(
                    "{} must contain a single column of IDs (line {} has extra columns)",
                    path.display(),
                    line_idx + 1
                );
            }
            n_read += 1;
            if let Some(mut cur) = map.lookup(line) {
                while cur != u32::MAX {
                    mask[cur as usize] = true;
                    cur = map.next_dup[cur as usize];
                }
            }
        }
        return Ok((mask, n_read));
    }

    // Parallel scan of print-snps file chunks
    let target_chunks = (num_threads * 2).min(64);
    let step = (raw_bytes.len() + target_chunks - 1) / target_chunks;
    let mut ranges = Vec::with_capacity(target_chunks);
    let mut pos = 0usize;
    while pos < raw_bytes.len() {
        let mut end = (pos + step).min(raw_bytes.len());
        while end < raw_bytes.len() && raw_bytes[end - 1] != b'\n' {
            end += 1;
        }
        ranges.push((pos, end));
        pos = end;
    }

    let chunk_hits: Vec<(Vec<u32>, usize)> = ranges
        .into_par_iter()
        .map(|(start, end)| -> Result<(Vec<u32>, usize)> {
            let mut hits = Vec::with_capacity(512);
            let mut n_read = 0usize;
            for raw_line in raw_bytes[start..end].split(|&b| b == b'\n') {
                let line = trim_ascii_whitespace(raw_line);
                if line.is_empty() {
                    continue;
                }
                if line.iter().any(|b| b.is_ascii_whitespace()) {
                    bail!(
                        "{} must contain a single column of IDs (extra columns found)",
                        path.display()
                    );
                }
                n_read += 1;
                if let Some(cur) = map.lookup(line) {
                    hits.push(cur);
                }
            }
            Ok((hits, n_read))
        })
        .collect::<Result<Vec<_>>>()?;

    let mut mask = vec![false; m];
    let mut total_read = 0usize;
    for (hits, nr) in chunk_hits {
        total_read += nr;
        for mut cur in hits {
            while cur != u32::MAX {
                mask[cur as usize] = true;
                cur = map.next_dup[cur as usize];
            }
        }
    }
    Ok((mask, total_read))
}

pub fn read_id_set(path: &Path, single_col_strict: bool) -> Result<(HashSet<String>, usize)> {
    let mut reader = open_maybe_gz(path)?;
    let mut buf = String::new();
    reader.read_to_string(&mut buf)?;
    let mut set = HashSet::new();
    let mut count = 0usize;
    for (line_idx, raw_line) in buf.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let mut it = line.split_ascii_whitespace();
        if let Some(first) = it.next() {
            if single_col_strict && it.next().is_some() {
                bail!(
                    "{} must contain a single column of IDs (line {} has extra columns)",
                    path.display(),
                    line_idx + 1
                );
            }
            set.insert(first.to_owned());
            count += 1;
        }
    }
    Ok((set, count))
}

const fn build_count_lut() -> [u64; 256] {
    let mut lut = [0u64; 256];
    let mut byte = 0usize;
    while byte < 256 {
        let mut a = 0u64;
        let mut b = 0u64;
        let mut c = 0u64;
        let mut k = 0usize;
        while k < 4 {
            let code = (byte >> (2 * k)) & 3;
            match code {
                0 => {}
                1 => a += 1,
                2 => b += 1,
                3 => {
                    a += 1;
                    b += 1;
                    c += 1;
                }
                _ => unreachable!(),
            }
            k += 1;
        }
        lut[byte] = (a << 40) | (b << 20) | c;
        byte += 1;
    }
    lut
}

const fn build_decode_u8_lut() -> [u32; 256] {
    let mut lut = [0u32; 256];
    let mut byte = 0usize;
    while byte < 256 {
        let mut packed = 0u32;
        let mut k = 0usize;
        while k < 4 {
            let code = (byte >> (2 * k)) & 3;
            let val: u32 = match code {
                0 => 0,
                1 => 0,
                2 => 1,
                3 => 2,
                _ => unreachable!(),
            };
            packed |= val << (8 * k);
            k += 1;
        }
        lut[byte] = packed;
        byte += 1;
    }
    lut
}

static COUNT_LUT: [u64; 256] = build_count_lut();
static DECODE_U8_LUT: [u32; 256] = build_decode_u8_lut();

#[inline]
fn count_snp_all(snp_bytes: &[u8], n: usize) -> (usize, usize, usize) {
    let full_bytes = n / 4;
    let rem = n % 4;
    // a = #(code & 1), b = #(code & 2), c = #(code == 3), via 64-bit popcounts (32 genotypes/word).
    const LO: u64 = 0x5555_5555_5555_5555;
    let n_words = full_bytes / 8;
    let (mut a, mut b, mut c) = (0usize, 0usize, 0usize);
    for w_idx in 0..n_words {
        let w = u64::from_le_bytes(snp_bytes[w_idx * 8..w_idx * 8 + 8].try_into().unwrap());
        a += (w & LO).count_ones() as usize;
        b += (w & !LO).count_ones() as usize;
        c += (w & (w >> 1) & LO).count_ones() as usize;
    }
    let mut acc = 0u64;
    for &byte in &snp_bytes[n_words * 8..full_bytes] {
        acc += COUNT_LUT[byte as usize];
    }
    a += ((acc >> 40) & 0xFFFFF) as usize;
    b += ((acc >> 20) & 0xFFFFF) as usize;
    c += (acc & 0xFFFFF) as usize;
    if rem > 0 {
        let last = snp_bytes[full_bytes];
        for k in 0..rem {
            match (last >> (2 * k)) & 3 {
                0 => {}
                1 => a += 1,
                2 => b += 1,
                3 => {
                    a += 1;
                    b += 1;
                    c += 1;
                }
                _ => unreachable!(),
            }
        }
    }
    (a, b, c)
}

#[inline]
fn count_snp_subset(snp_bytes: &[u8], keep_indivs: &[usize]) -> (usize, usize, usize) {
    let mut a = 0usize;
    let mut b = 0usize;
    let mut c = 0usize;
    for &idx in keep_indivs {
        let byte = snp_bytes[idx >> 2];
        let code = (byte >> (2 * (idx & 3))) & 3;
        match code {
            0 => {}
            1 => a += 1,
            2 => b += 1,
            3 => {
                a += 1;
                b += 1;
                c += 1;
            }
            _ => unreachable!(),
        }
    }
    (a, b, c)
}

/// Decode one SNP row with 64-byte non-temporal stores (the u8 matrix is written once and is far
/// larger than cache, so streaming stores halve DRAM traffic by skipping read-for-ownership).
#[inline]
fn decode_u8_all(snp_bytes: &[u8], n: usize, dst: &mut [u8], miss_out: Option<&mut Vec<u32>>) {
    #[cfg(target_arch = "x86_64")]
    if dst.len() % 64 == 0 && (dst.as_ptr() as usize) % 64 == 0 && std::arch::is_x86_feature_detected!("avx512f") {
        unsafe { decode_u8_all_nt(snp_bytes, n, dst) };
        if let Some(mvec) = miss_out {
            collect_missing(snp_bytes, n, mvec);
        }
        return;
    }
    decode_u8_all_scalar(snp_bytes, n, dst, miss_out)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn decode_u8_all_nt(snp_bytes: &[u8], n: usize, dst: &mut [u8]) {
    use std::arch::x86_64::*;
    #[repr(C, align(64))]
    struct Line([u32; 16]);
    let full_bytes = n / 4;
    let rem = n % 4;
    let n_lines = dst.len() / 64;
    let mut line = Line([0u32; 16]);
    for l in 0..n_lines {
        let b0 = l * 16;
        if b0 + 16 <= full_bytes {
            for k in 0..16 {
                line.0[k] = *DECODE_U8_LUT.get_unchecked(*snp_bytes.get_unchecked(b0 + k) as usize);
            }
        } else {
            let lb = line.0.as_mut_ptr() as *mut u8;
            for k in 0..16 {
                let bi = b0 + k;
                let v = if bi < full_bytes {
                    *DECODE_U8_LUT.get_unchecked(*snp_bytes.get_unchecked(bi) as usize)
                } else if bi == full_bytes && rem > 0 {
                    let bv = *snp_bytes.get_unchecked(bi) as usize;
                    let lut = [0u32, 0, 1, 2];
                    let mut p = 0u32;
                    for q in 0..rem {
                        p |= lut[(bv >> (2 * q)) & 3] << (8 * q);
                    }
                    p
                } else {
                    0
                };
                *(lb as *mut u32).add(k) = v;
            }
        }
        _mm512_stream_si512(dst.as_mut_ptr().add(l * 64) as *mut _, _mm512_load_si512(line.0.as_ptr() as *const _));
    }
}

fn collect_missing(snp_bytes: &[u8], n: usize, mvec: &mut Vec<u32>) {
    let full_bytes = n / 4;
    let rem = n % 4;
    for b_idx in 0..full_bytes {
        let bv = snp_bytes[b_idx];
        let miss_mask = (bv & 0x55) & (!(bv >> 1) & 0x55);
        if miss_mask != 0 {
            let base = (b_idx * 4) as u32;
            for q in 0..4 {
                if (miss_mask >> (2 * q)) & 1 != 0 {
                    mvec.push(base + q as u32);
                }
            }
        }
    }
    if rem > 0 {
        let bv = snp_bytes[full_bytes];
        let base = (full_bytes * 4) as u32;
        for k in 0..rem {
            if ((bv >> (2 * k)) & 3) == 1 {
                mvec.push(base + k as u32);
            }
        }
    }
}

#[inline]
fn decode_u8_all_scalar(snp_bytes: &[u8], n: usize, dst: &mut [u8], miss_out: Option<&mut Vec<u32>>) {
    let full_bytes = n / 4;
    let rem = n % 4;

    let dst_u32 = dst.as_mut_ptr() as *mut u32;
    for b_idx in 0..full_bytes {
        unsafe {
            *dst_u32.add(b_idx) = *DECODE_U8_LUT.get_unchecked(*snp_bytes.get_unchecked(b_idx) as usize);
        }
    }
    let mut out_idx = full_bytes * 4;
    if rem > 0 {
        let bv = snp_bytes[full_bytes] as usize;
        let lut = [0u8, 0u8, 1u8, 2u8];
        for k in 0..rem {
            dst[out_idx + k] = lut[(bv >> (2 * k)) & 3];
        }
        out_idx += rem;
    }
    dst[out_idx..].fill(0);

    if let Some(mvec) = miss_out {
        for b_idx in 0..full_bytes {
            let bv = snp_bytes[b_idx];
            let miss_mask = (bv & 0x55) & (!(bv >> 1) & 0x55);
            if miss_mask != 0 {
                let base = (b_idx * 4) as u32;
                if (miss_mask & 0x01) != 0 {
                    mvec.push(base);
                }
                if (miss_mask & 0x04) != 0 {
                    mvec.push(base + 1);
                }
                if (miss_mask & 0x10) != 0 {
                    mvec.push(base + 2);
                }
                if (miss_mask & 0x40) != 0 {
                    mvec.push(base + 3);
                }
            }
        }
        if rem > 0 {
            let bv = snp_bytes[full_bytes];
            let base = (full_bytes * 4) as u32;
            for k in 0..rem {
                if ((bv >> (2 * k)) & 3) == 1 {
                    mvec.push(base + k as u32);
                }
            }
        }
    }
}

#[inline]
fn decode_u8_subset(
    snp_bytes: &[u8],
    keep_indivs: &[usize],
    dst: &mut [u8],
    mut miss_out: Option<&mut Vec<u32>>,
) {
    let lut = [0u8, 0u8, 1u8, 2u8];
    for (out_idx, &idx) in keep_indivs.iter().enumerate() {
        let byte = snp_bytes[idx >> 2] as usize;
        let code = (byte >> (2 * (idx & 3))) & 3;
        dst[out_idx] = lut[code];
        if code == 1 {
            if let Some(ref mut mvec) = miss_out {
                mvec.push(out_idx as u32);
            }
        }
    }
    dst[keep_indivs.len()..].fill(0);
}

#[derive(Clone, Copy)]
struct KeptSnpMeta {
    orig_j: usize,
    f: f64,
    maf: f64,
    a: usize,
    b: usize,
    c: usize,
}

/// Whether the balanced-ternary popcount engine should be selected for this run.
/// Disabled when `LDSC_ENGINE=vnni` or `LDSC_NO_FLIP` is set (since the non-flip subset-reduced
/// binary kernel reads unpacked `u8` dosages rather than ternary bitplanes).
#[inline]
pub fn should_use_tern() -> bool {
    crate::l2::tern::available()
        && std::env::var("LDSC_ENGINE").map(|v| v != "vnni").unwrap_or(true)
        && std::env::var_os("LDSC_NO_FLIP").is_none()
}

pub fn read_and_normalize_bed(
    bed_path: &Path,
    m_raw: usize,
    n_raw: usize,
    keep_snps: Option<&[usize]>,
    keep_indivs: Option<&[usize]>,
    maf_min: f64,
    prealloc: Option<BedPrealloc>,
) -> Result<GenotypeMatrix> {
    read_and_normalize_bed_ex(bed_path, m_raw, n_raw, keep_snps, keep_indivs, maf_min, prealloc, false)
}

pub fn read_and_normalize_bed_ex(
    bed_path: &Path,
    m_raw: usize,
    n_raw: usize,
    keep_snps: Option<&[usize]>,
    keep_indivs: Option<&[usize]>,
    maf_min: f64,
    prealloc: Option<BedPrealloc>,
    force_tern: bool,
) -> Result<GenotypeMatrix> {
    let dbg = std::env::var_os("LDSC_TIMING").is_some();
    let t0 = std::time::Instant::now();
    let bed_map = MappedFile::open(bed_path)?;
    let bed_bytes: &[u8] = bed_map.as_slice();
    if dbg { eprintln!("  [bed] read {:.4}s", t0.elapsed().as_secs_f64()); }
    if bed_bytes.len() < 3 {
        bail!("Plink .bed file {} is too short", bed_path.display());
    }
    if bed_bytes[0] != 0x6c || bed_bytes[1] != 0x1b {
        bail!("Magic number from Plink .bed file not recognized");
    }
    if bed_bytes[2] != 0x01 {
        bail!("Plink .bed file must be in default SNP-major mode");
    }
    let bytes_per_snp = (n_raw + 3) / 4;
    let expected_len = 3 + m_raw * bytes_per_snp;
    if bed_bytes.len() != expected_len {
        bail!(
            "Plink .bed file has {} bytes, expected {}",
            bed_bytes.len(),
            expected_len
        );
    }
    let geno_data = &bed_bytes[3..];
    let n = keep_indivs.map(|k| k.len()).unwrap_or(n_raw);
    if n == 0 {
        bail!("After filtering, no individuals remain");
    }

    // Two passes over candidate chunks, with no per-SNP intermediate allocations:
    //   pass 1 counts kept SNPs per chunk (popcount-based, ~0.5 ms), pass 2 recomputes the counts and
    //   writes every output at its final index.
    let filter_one = |j: usize| -> Option<KeptSnpMeta> {
        let snp_bytes = &geno_data[j * bytes_per_snp..(j + 1) * bytes_per_snp];
        let (a, b, c) = match keep_indivs {
            Some(ki) => count_snp_subset(snp_bytes, ki),
            None => count_snp_all(snp_bytes, n),
        };
        let major_ct = b + c;
        let n_nomiss = n - a + c;
        let f = if n_nomiss > 0 {
            (major_ct as f64) / ((2 * n_nomiss) as f64)
        } else {
            0.0
        };
        let het_miss_ct = a + b - 2 * c;
        let maf = f.min(1.0 - f);
        if maf > maf_min && het_miss_ct < n {
            Some(KeptSnpMeta {
                orig_j: j,
                f,
                maf,
                a,
                b,
                c,
            })
        } else {
            None
        }
    };

    let cand_count = keep_snps.map(|k| k.len()).unwrap_or(m_raw);
    let cand_at = |idx: usize| -> usize {
        match keep_snps {
            Some(ks) => ks[idx],
            None => idx,
        }
    };
    const CH: usize = 2048;
    let n_cch = (cand_count + CH - 1) / CH;
    let chunk_info: Vec<(usize, bool)> = (0..n_cch)
        .into_par_iter()
        .map(|ci| {
            let mut cnt = 0usize;
            let mut miss = false;
            for idx in ci * CH..((ci + 1) * CH).min(cand_count) {
                if let Some(km) = filter_one(cand_at(idx)) {
                    cnt += 1;
                    miss |= km.a != km.c;
                }
            }
            (cnt, miss)
        })
        .collect();
    let mut offsets = Vec::with_capacity(n_cch);
    let mut m = 0usize;
    for &(c, _) in &chunk_info {
        offsets.push(m);
        m += c;
    }
    if m == 0 {
        bail!("After filtering, no SNPs remain");
    }
    let has_any_miss = chunk_info.iter().any(|&(_, mi)| mi);
    if dbg { eprintln!("  [bed] filter {:.4}s", t0.elapsed().as_secs_f64()); }

    let stride_bytes = (n + 63) & !63;
    let k4 = (n + 3) / 4;
    let use_tern = force_tern || should_use_tern();
    let tern_w = (n + 511) / 512;
    let tern_words = tern_w * 16;
    let tern_bytes = if use_tern { m * tern_words * 8 } else { 0 };
    let dos_len = if use_tern { 0 } else { m * stride_bytes };

    let mut pre = prealloc.unwrap_or_default();
    let mut take_buf = |len: usize| -> AlignedBuf {
        match pre.buf.take() {
            Some(mut b) if b.len() >= len && len > 0 => {
                b.truncate(len);
                b
            }
            other => {
                pre.buf = other;
                AlignedBuf::new_uninit(len)
            }
        }
    };
    let mut tern = take_buf(tern_bytes);
    let mut dosages = take_buf(dos_len);
    fn arr<T: Copy + Default>(v: Option<Vec<T>>, m: usize) -> Vec<T> {
        match v {
            Some(mut v) if v.len() >= m => {
                v.truncate(m);
                v
            }
            _ => {
                let mut v = Vec::with_capacity(m);
                v.resize(m, T::default());
                v
            }
        }
    }
    let mut kept_snps: Vec<usize> = arr(pre.idx.take(), m);
    let mut freq: Vec<f64> = arr(pre.f64s.pop(), m);
    let mut maf: Vec<f64> = arr(pre.f64s.pop(), m);
    let mut avg: Vec<f64> = arr(pre.f64s.pop(), m);
    let mut inv_std: Vec<f64> = arr(pre.f64s.pop(), m);
    let mut inv_n_std: Vec<f64> = arr(pre.f64s.pop(), m);
    let mut c_shift: Vec<f64> = arr(pre.f64s.pop(), m);
    let mut gsum: Vec<i64> = arr(pre.i64s.pop(), m);
    let mut sadj: Vec<i64> = arr(pre.i64s.pop(), m);
    if dbg { eprintln!("  [bed] arrays {:.4}s", t0.elapsed().as_secs_f64()); }

    let n_f64 = n as f64;
    let inv_n = 1.0 / n_f64;

    #[derive(Clone, Copy)]
    struct P<T>(*mut T);
    unsafe impl<T> Send for P<T> {}
    unsafe impl<T> Sync for P<T> {}
    let p_ks = P(kept_snps.as_mut_ptr());
    let p_freq = P(freq.as_mut_ptr());
    let p_maf = P(maf.as_mut_ptr());
    let p_avg = P(avg.as_mut_ptr());
    let p_is = P(inv_std.as_mut_ptr());
    let p_ins = P(inv_n_std.as_mut_ptr());
    let p_cs = P(c_shift.as_mut_ptr());
    let p_gs = P(gsum.as_mut_ptr());
    let p_sa = P(sadj.as_mut_ptr());
    let p_dos = P(dosages.as_mut_ptr());
    let p_tern = P(tern.as_mut_ptr() as *mut u64);
    let offsets_ref = &offsets;

    let miss_per_chunk: Vec<Vec<(usize, Vec<u32>)>> = (0..n_cch)
        .into_par_iter()
        .map(|ci| {
            let (p_ks, p_freq, p_maf, p_avg, p_is, p_ins, p_cs, p_gs, p_sa, p_dos, p_tern) =
                (p_ks, p_freq, p_maf, p_avg, p_is, p_ins, p_cs, p_gs, p_sa, p_dos, p_tern);
            let mut out = offsets_ref[ci];
            let mut local_miss: Vec<(usize, Vec<u32>)> = Vec::new();
            for idx in ci * CH..((ci + 1) * CH).min(cand_count) {
                let km = match filter_one(cand_at(idx)) {
                    Some(km) => km,
                    None => continue,
                };
                let gi = out;
                out += 1;
                let n_miss = km.a - km.c;
                let n_nomiss = n - n_miss;
                let n2 = km.c;
                let n1 = km.b - km.c;
                let n0 = n_nomiss - n1 - n2;
                let avg_v = (n1 as f64 + 2.0 * n2 as f64) / (n_nomiss as f64);
                let d0 = -avg_v;
                let d1 = 1.0 - avg_v;
                let d2 = 2.0 - avg_v;
                let sum_sq = (n0 as f64) * d0 * d0 + (n1 as f64) * d1 * d1 + (n2 as f64) * d2 * d2;
                let mut denom = (sum_sq / n_f64).sqrt();
                if denom == 0.0 {
                    denom = 1.0;
                }
                let inv_std_v = 1.0 / denom;
                unsafe {
                    *p_ks.0.add(gi) = km.orig_j;
                    *p_freq.0.add(gi) = km.f;
                    *p_maf.0.add(gi) = km.maf;
                    *p_avg.0.add(gi) = avg_v;
                    *p_is.0.add(gi) = inv_std_v;
                    *p_ins.0.add(gi) = inv_std_v * inv_n;
                    *p_cs.0.add(gi) = avg_v * inv_std_v;
                    let gs = (km.b + km.c) as i64;
                    *p_gs.0.add(gi) = gs;
                    *p_sa.0.add(gi) = gs - n as i64;
                }
                let snp_bytes = &geno_data[km.orig_j * bytes_per_snp..(km.orig_j + 1) * bytes_per_snp];
                let mut mvec = if n_miss > 0 { Some(Vec::with_capacity(n_miss)) } else { None };
                if use_tern {
                    let dst = unsafe { std::slice::from_raw_parts_mut(p_tern.0.add(gi * tern_words), tern_words) };
                    match keep_indivs {
                        Some(ki) => crate::l2::tern::build_planes_subset(snp_bytes, ki, dst),
                        None => crate::l2::tern::build_planes_all(snp_bytes, n, dst),
                    }
                    if let Some(ref mut mv) = mvec {
                        match keep_indivs {
                            Some(ki) => {
                                for (k, &ix) in ki.iter().enumerate() {
                                    if (snp_bytes[ix >> 2] >> (2 * (ix & 3))) & 3 == 1 {
                                        mv.push(k as u32);
                                    }
                                }
                            }
                            None => collect_missing(snp_bytes, n, mv),
                        }
                    }
                } else {
                    let dst_row = unsafe { std::slice::from_raw_parts_mut(p_dos.0.add(gi * stride_bytes), stride_bytes) };
                    match keep_indivs {
                        Some(ki) => decode_u8_subset(snp_bytes, ki, dst_row, mvec.as_mut()),
                        None => decode_u8_all(snp_bytes, n, dst_row, mvec.as_mut()),
                    }
                }
                if let Some(mv) = mvec {
                    local_miss.push((gi, mv));
                }
            }
            local_miss
        })
        .collect();
    #[cfg(target_arch = "x86_64")]
    if !use_tern {
        // Order the streaming stores of the u8 decode.
        rayon::broadcast(|_| unsafe { std::arch::x86_64::_mm_sfence() });
    }
    if dbg { eprintln!("  [bed] decode {:.4}s", t0.elapsed().as_secs_f64()); }

    let miss_n_words = (n + 63) / 64;
    let (miss_prefix_count, miss_offsets, miss_indices, miss_snp_id, miss_bitsets) = if !has_any_miss
    {
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new())
    } else {
        let total_miss_snps: usize = miss_per_chunk.iter().map(|v| v.len()).sum();
        let total_miss_entries: usize = miss_per_chunk
            .iter()
            .flat_map(|v| v.iter())
            .map(|(_, mv)| mv.len())
            .sum();

        let mut miss_prefix_count = vec![0u32; m + 1];
        let mut miss_offsets = vec![0u32; m + 1];
        let mut miss_indices = Vec::with_capacity(total_miss_entries);
        let mut miss_snp_id = vec![u32::MAX; m];
        let mut miss_bitsets = vec![0u64; total_miss_snps * miss_n_words];

        // Fill in exact SNP order (miss_per_chunk is already sorted by SNP index!)
        let mut cur_snp = 0usize;
        let mut miss_snp_counter = 0u32;
        for chunk_list in miss_per_chunk {
            for (snp_i, mvec) in chunk_list {
                while cur_snp < snp_i {
                    miss_prefix_count[cur_snp + 1] = miss_snp_counter;
                    miss_offsets[cur_snp + 1] = miss_indices.len() as u32;
                    cur_snp += 1;
                }
                let id = miss_snp_counter;
                miss_snp_counter += 1;
                miss_snp_id[snp_i] = id;
                let bs_off = (id as usize) * miss_n_words;
                for &idx in &mvec {
                    let k = idx as usize;
                    miss_bitsets[bs_off + (k >> 6)] |= 1u64 << (k & 63);
                }
                miss_indices.extend_from_slice(&mvec);
                miss_prefix_count[snp_i + 1] = miss_snp_counter;
                miss_offsets[snp_i + 1] = miss_indices.len() as u32;
                cur_snp = snp_i + 1;
            }
        }
        while cur_snp < m {
            miss_prefix_count[cur_snp + 1] = miss_snp_counter;
            miss_offsets[cur_snp + 1] = miss_indices.len() as u32;
            cur_snp += 1;
        }
        (
            miss_prefix_count,
            miss_offsets,
            miss_indices,
            miss_snp_id,
            miss_bitsets,
        )
    };

    let all_kept = m == m_raw && keep_snps.is_none() && kept_snps.iter().enumerate().all(|(j, &o)| j == o);
    let kept_snps_u32 = if all_kept {
        RoSlice::empty()
    } else {
        RoSlice::from_vec(kept_snps.iter().map(|&o| o as u32).collect())
    };

    Ok(GenotypeMatrix {
        m,
        n,
        stride_bytes,
        k4,
        dosages,
        tern,
        tern_w,
        gsum: RoSlice::from_vec(gsum),
        sadj: RoSlice::from_vec(sadj),
        use_tern,
        avg: RoSlice::from_vec(avg),
        inv_std: RoSlice::from_vec(inv_std),
        inv_n_std: RoSlice::from_vec(inv_n_std),
        c_shift: RoSlice::from_vec(c_shift),
        kept_snps_u32,
        all_kept,
        freq: RoSlice::from_vec(freq),
        maf: RoSlice::from_vec(maf),
        has_any_miss,
        miss_prefix_count: RoSlice::from_vec(miss_prefix_count),
        miss_offsets: RoSlice::from_vec(miss_offsets),
        miss_indices: RoSlice::from_vec(miss_indices),
        miss_snp_id: RoSlice::from_vec(miss_snp_id),
        miss_bitsets: RoSlice::from_vec(miss_bitsets),
        miss_n_words,
    })
}

#[inline]
pub fn trim_ascii_whitespace(mut s: &[u8]) -> &[u8] {
    while let Some(&first) = s.first() {
        if first.is_ascii_whitespace() {
            s = &s[1..];
        } else {
            break;
        }
    }
    while let Some(&last) = s.last() {
        if last.is_ascii_whitespace() {
            s = &s[..s.len() - 1];
        } else {
            break;
        }
    }
    s
}

#[inline]
pub fn split_ascii_ws(s: &[u8]) -> impl Iterator<Item = &[u8]> {
    s.split(|b| b.is_ascii_whitespace())
        .filter(|tok| !tok.is_empty())
}

#[cfg(test)]
pub(crate) fn synthetic_plink_fixture(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("ldsr_rs_test_{}_{}", tag, std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let base = dir.join("plink");
    let bim = "1\trs_0\t0\t1\t0\t0\n1\trs_1\t0\t2\t0\t1\n1\trs_2\t0\t3\t2\t1\n1\trs_3\t0\t4\t0\t2\n1\trs_4\t0\t5\t1\t2\n1\trs_5\t0\t6\t1\t2\n1\trs_6\t0\t7\t2\t1\n1\trs_7\t0\t8\t2\t1\n";
    let fam = "per0\tper0\t0\t0\t2\t2\nper1\tper1\t0\t0\t2\t2\nper2\tper2\t0\t0\t2\t2\nper3\tper3\t0\t0\t2\t2\nper4\tper4\t0\t0\t2\t2\n";
    let bed: [u8; 19] = [108, 27, 1, 85, 1, 255, 1, 170, 1, 255, 1, 232, 3, 232, 3, 45, 3, 45, 3];
    std::fs::write(base.with_extension("bim"), bim).unwrap();
    std::fs::write(base.with_extension("fam"), fam).unwrap();
    std::fs::write(base.with_extension("bed"), bed).unwrap();
    base
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn plink_fixture_base() -> PathBuf {
        synthetic_plink_fixture("plink")
    }

    #[test]
    fn test_ldsc_plink_fixture() {
        let base = plink_fixture_base();
        let bim = read_bim(&base.with_extension("bim")).unwrap();
        let fam = read_fam(&base.with_extension("fam")).unwrap();
        assert_eq!(bim.len(), 8);
        assert_eq!(fam.iids.len(), 5);

        let g = read_and_normalize_bed(&base.with_extension("bed"), 8, 5, None, None, 0.0, None).unwrap();
        assert_eq!(g.m, 4);
        assert_eq!(g.n, 5);
        let expected_freq = [0.6, 0.6, 0.625, 0.625];
        for (a, b) in g.freq.iter().zip(expected_freq.iter()) {
            assert!((a - b).abs() < 1e-12, "{} != {}", a, b);
        }
        // Verify exact reconstructed self-correlation == 1.0 (even with missingness!)
        for i in 0..g.m {
            let (dot, corr) = if g.use_tern {
                let words = g.tern_w * 16;
                let p = unsafe { std::slice::from_raw_parts((g.tern.as_ptr() as *const u64).add(i * words), words) };
                let mut hh = 0i64;
                for blk in 0..g.tern_w {
                    for w in 0..8 {
                        hh += p[blk * 16 + w].count_ones() as i64;
                    }
                }
                let dot = (hh + g.sadj[i] + g.gsum[i]) as f64;
                let corr = if g.has_any_miss { crate::l2::tern::miss_correction_pair_tern(&g, i, i) } else { 0.0 };
                (dot, corr)
            } else {
                let row = &g.dosages[i * g.stride_bytes..i * g.stride_bytes + g.n];
                let dot: u32 = row.iter().map(|&v| (v as u32) * (v as u32)).sum();
                let mut corr = 0.0;
                if g.has_any_miss {
                    let mi = g.snp_miss_indices(i);
                    let s_g: u32 = mi.iter().map(|&k| row[k as usize] as u32).sum();
                    corr = 2.0 * g.avg[i] * (s_g as f64) + g.avg[i] * g.avg[i] * (mi.len() as f64);
                }
                (dot as f64, corr)
            };
            let r_ii = (dot + corr) * (g.inv_n_std[i] * g.inv_std[i]) - g.c_shift[i] * g.c_shift[i];
            assert!((r_ii - 1.0).abs() < 1e-12, "r_ii = {} != 1.0", r_ii);
        }
    }

    #[test]
    fn test_ldsc_plink_filter_indivs_and_snps() {
        let base = plink_fixture_base();
        let g = read_and_normalize_bed(
            &base.with_extension("bed"),
            8,
            5,
            Some(&[1, 5]),
            Some(&[0, 1]),
            0.0,
            None,
        )
        .unwrap();
        assert_eq!(g.m, 1);
        assert_eq!(g.n, 2);
    }
}
