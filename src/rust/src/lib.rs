//! C-ABI static library bridging `ldsr-api` / `ldsr-core` to the `ldsR2` R package.
//!
//! Design (see `src/entrypoint.c`):
//! * A summary-statistics handle is a `Box<Arc<SsHandle>>` leaked to C and wrapped by R in an
//!   `EXTPTRSXP` with a registered C finalizer (`ldsr_rs_ss_free`). R→Rust marshaling of an
//!   unmutated handle is therefore a pointer pass (~0 ms).
//! * Foreign R columns are only read when no valid handle exists (user mutated the tibble):
//!   strings arrive as `const char*` pointers into R's CHARSXP cache (no copies), `Z`/`N` as `double*`.
//! * Every entrypoint returns `0` / non-null on success and writes a message into `err_buf` on failure;
//!   panics are caught so they never unwind across the FFI boundary.

use anyhow::{bail, Context, Result};
use clap::Parser;
use ldsr_api::cache;
use ldsr_api::handle::{make_sumstats, SsHandle};
use ldsr_api::munge::{munge_keep, MungeInput};
use ldsr_api::run::{self, CelltypeParams, H2DiffOpts, H2Opts, PartitionParams, RgOpts};
use ldsr_api::table::{Cell, Table};
use ldsr_core::l2::runner::{run_l2, L2Args};
use ldsr_core::reg::io::{
    allele_key, convert_to_ldsr_v2, is_valid_rsid, pack_ld_dir, pack_sumstats, pack_weights, snp_key,
};
use std::ffi::{c_void, CStr, CString};
use std::os::raw::{c_char, c_int};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::Arc;

// =============================================================================================
// helpers
// =============================================================================================

fn write_err(err_buf: *mut c_char, err_len: usize, msg: &str) {
    if err_buf.is_null() || err_len == 0 {
        return;
    }
    let bytes = msg.as_bytes();
    let n = bytes.len().min(err_len - 1);
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), err_buf as *mut u8, n);
        *err_buf.add(n) = 0;
    }
}

/// Run `f`, converting errors and panics into an error message.
fn guard<T>(f: impl FnOnce() -> Result<T>) -> std::result::Result<T, String> {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(v)) => Ok(v),
        Ok(Err(e)) => Err(format!("{e:#}")),
        Err(p) => {
            let m = p
                .downcast_ref::<&str>()
                .map(|s| s.to_string())
                .or_else(|| p.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "unknown panic".to_string());
            Err(format!("internal panic: {m}"))
        }
    }
}

unsafe fn cstr_opt(p: *const c_char) -> Option<String> {
    if p.is_null() {
        None
    } else {
        let s = CStr::from_ptr(p).to_string_lossy().into_owned();
        if s.is_empty() {
            None
        } else {
            Some(s)
        }
    }
}

unsafe fn cstr_req(p: *const c_char, what: &str) -> Result<String> {
    cstr_opt(p).with_context(|| format!("{what} is required"))
}

unsafe fn cstr_vec(arr: *const *const c_char, n: usize) -> Vec<String> {
    if arr.is_null() || n == 0 {
        return Vec::new();
    }
    std::slice::from_raw_parts(arr, n)
        .iter()
        .map(|&p| if p.is_null() { String::new() } else { CStr::from_ptr(p).to_string_lossy().into_owned() })
        .collect()
}

/// Borrow the `Arc<SsHandle>` behind a handle pointer.
unsafe fn handle_ref<'a>(p: *const c_void) -> Result<&'a Arc<SsHandle>> {
    if p.is_null() {
        bail!("null sumstats handle (was the object saved/restored from disk?)");
    }
    Ok(&*(p as *const Arc<SsHandle>))
}

fn leak_handle(h: Arc<SsHandle>) -> *mut c_void {
    Box::into_raw(Box::new(h)) as *mut c_void
}

// =============================================================================================
// sumstats handle lifecycle
// =============================================================================================

/// Finalizer target for the R `EXTPTRSXP`.
#[no_mangle]
pub unsafe extern "C" fn ldsr_rs_ss_free(p: *mut c_void) {
    if !p.is_null() {
        drop(Box::from_raw(p as *mut Arc<SsHandle>));
    }
}

#[no_mangle]
pub unsafe extern "C" fn ldsr_rs_ss_len(p: *const c_void) -> usize {
    handle_ref(p).map(|h| h.len()).unwrap_or(0)
}

/// Build a handle from R column memory. `rsid[i] == NULL` encodes `NA_character_`.
/// `a1`/`a2` may be NULL (no alleles). `z`/`n` are read-only views of R `double` vectors.
#[no_mangle]
pub unsafe extern "C" fn ldsr_rs_ss_from_cols(
    len: usize,
    rsid: *const *const c_char,
    a1: *const *const c_char,
    a2: *const *const c_char,
    z: *const f64,
    n: *const f64,
    name: *const c_char,
    err_buf: *mut c_char,
    err_len: usize,
) -> *mut c_void {
    let r = guard(|| -> Result<*mut c_void> {
        if rsid.is_null() || z.is_null() || n.is_null() {
            bail!("RSID, Z and N columns are required");
        }
        let (keys, _valid) = keys_from_cstrs(rsid, len);
        let (k1, k2) = if !a1.is_null() && !a2.is_null() {
            (allele_keys_from_cstrs(a1, len), allele_keys_from_cstrs(a2, len))
        } else {
            (Vec::new(), Vec::new())
        };
        let ss = make_sumstats(
            cstr_opt(name).unwrap_or_else(|| "trait".to_string()),
            keys,
            std::slice::from_raw_parts(z, len).to_vec(),
            std::slice::from_raw_parts(n, len).to_vec(),
            k1,
            k2,
        );
        Ok(leak_handle(SsHandle::new(ss)))
    });
    match r {
        Ok(p) => p,
        Err(m) => {
            write_err(err_buf, err_len, &m);
            std::ptr::null_mut()
        }
    }
}

unsafe fn keys_from_cstrs(p: *const *const c_char, len: usize) -> (Vec<u64>, Vec<bool>) {
    let s = std::slice::from_raw_parts(p, len);
    let mut keys = Vec::with_capacity(len);
    let mut valid = Vec::with_capacity(len);
    for &c in s {
        if c.is_null() {
            keys.push(u64::MAX); // NA never matches a real key (rs keys < 2^63, hashes set bit 63 but are FNV)
            valid.push(false);
        } else {
            let b = CStr::from_ptr(c).to_bytes();
            keys.push(snp_key(b));
            valid.push(is_valid_rsid(b));
        }
    }
    (keys, valid)
}

unsafe fn allele_keys_from_cstrs(p: *const *const c_char, len: usize) -> Vec<u64> {
    std::slice::from_raw_parts(p, len)
        .iter()
        .map(|&c| if c.is_null() { u64::MAX } else { allele_key(CStr::from_ptr(c).to_bytes()) })
        .collect()
}

/// Load a handle from a file / directory (`.sspack`, `.parquet`, `tidyGWAS_hivestyle/`, `.tsv`, ...).
/// With `do_munge != 0` the `eur_w_ld` reference-panel filter and all `munge()` QC steps are applied.
#[no_mangle]
pub unsafe extern "C" fn ldsr_rs_ss_load(
    path: *const c_char,
    n_col: *const c_char,
    do_munge: c_int,
    weights_path: *const c_char,
    err_buf: *mut c_char,
    err_len: usize,
) -> *mut c_void {
    let r = guard(|| -> Result<*mut c_void> {
        let p = PathBuf::from(cstr_req(path, "path")?);
        let n_col = cstr_opt(n_col).unwrap_or_else(|| "N".to_string());
        let wp = if do_munge != 0 {
            let w = cstr_req(weights_path, "weights_path (needed for munge)")?;
            Some(cache::get_weights(Path::new(&w))?)
        } else {
            None
        };
        let h = cache::with_pool(|| match wp.as_deref() {
            Some(w) => SsHandle::load_ingest(&p, &n_col, w, true, true),
            None => SsHandle::load(&p, &n_col, false, None),
        })?;
        Ok(leak_handle(h))
    });
    match r {
        Ok(p) => p,
        Err(m) => {
            write_err(err_buf, err_len, &m);
            std::ptr::null_mut()
        }
    }
}

/// Apply `ldsR::munge()` to in-memory columns; writes the surviving 1-based row indices into a
/// Rust-allocated `u32` array (free with `ldsr_rs_free_u32`).
#[no_mangle]
pub unsafe extern "C" fn ldsr_rs_munge_idx(
    len: usize,
    rsid: *const *const c_char,
    a1: *const *const c_char,
    a2: *const *const c_char,
    z: *const f64,
    n: *const f64,
    info: *const f64,
    eaf: *const f64,
    weights_path: *const c_char,
    info_filter: f64,
    eaf_filter: f64,
    out_idx: *mut *mut u32,
    out_n: *mut usize,
    err_buf: *mut c_char,
    err_len: usize,
) -> c_int {
    let r = guard(|| -> Result<()> {
        if rsid.is_null() || z.is_null() || n.is_null() {
            bail!("SNP/RSID, Z and N columns are required");
        }
        let w = cstr_req(weights_path, "weights_path")?;
        let wp = cache::get_weights(Path::new(&w))?;
        let (keys, valid) = keys_from_cstrs(rsid, len);
        let (k1, k2) = if !a1.is_null() && !a2.is_null() {
            (allele_keys_from_cstrs(a1, len), allele_keys_from_cstrs(a2, len))
        } else {
            (Vec::new(), Vec::new())
        };
        let zs = std::slice::from_raw_parts(z, len);
        let ns = std::slice::from_raw_parts(n, len);
        let infos = if info.is_null() { None } else { Some(std::slice::from_raw_parts(info, len)) };
        let eafs = if eaf.is_null() { None } else { Some(std::slice::from_raw_parts(eaf, len)) };
        let inp = MungeInput {
            keys: &keys,
            valid_rsid: &valid,
            a1: &k1,
            a2: &k2,
            z: zs,
            n: ns,
            info: infos,
            eaf: eafs,
        };
        let idx = cache::with_pool(|| munge_keep(&inp, &wp, info_filter, eaf_filter));
        let one_based: Vec<u32> = idx.iter().map(|&i| i + 1).collect();
        *out_n = one_based.len();
        *out_idx = Box::into_raw(one_based.into_boxed_slice()) as *mut u32;
        Ok(())
    });
    match r {
        Ok(()) => 0,
        Err(m) => {
            write_err(err_buf, err_len, &m);
            1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn ldsr_rs_free_u32(p: *mut u32, n: usize) {
    if !p.is_null() {
        drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(p, n)));
    }
}

// ----- column export (handle -> R tibble) -------------------------------------------------

/// One string column as a concatenated buffer; `len[i] == u32::MAX` encodes `NA`.
#[repr(C)]
pub struct CStrCol {
    pub buf: *const u8,
    pub off: *const u64,
    pub len: *const u32,
}

#[repr(C)]
pub struct CExport {
    pub n: usize,
    pub rsid: CStrCol,
    pub a1: CStrCol,
    pub a2: CStrCol,
    pub has_alleles: c_int,
    pub z: *const f64,
    pub n_eff: *const f64,
    /// Optional extra numeric columns (NULL when absent).
    pub b: *const f64,
    pub se: *const f64,
    pub p: *const f64,
    pub eaf: *const f64,
    // owned storage (opaque to C)
    _owner: *mut ExportOwner,
}

struct StrStore {
    buf: Vec<u8>,
    off: Vec<u64>,
    len: Vec<u32>,
}

impl StrStore {
    fn from(v: &[Option<String>]) -> Self {
        let mut buf = Vec::new();
        let mut off = Vec::with_capacity(v.len());
        let mut len = Vec::with_capacity(v.len());
        for s in v {
            off.push(buf.len() as u64);
            match s {
                Some(s) => {
                    buf.extend_from_slice(s.as_bytes());
                    len.push(s.len() as u32);
                }
                None => len.push(u32::MAX),
            }
        }
        Self { buf, off, len }
    }
    fn col(&self) -> CStrCol {
        CStrCol { buf: self.buf.as_ptr(), off: self.off.as_ptr(), len: self.len.as_ptr() }
    }
}

struct ExportOwner {
    _h: Arc<SsHandle>,
    _rsid: StrStore,
    _a1: StrStore,
    _a2: StrStore,
}

#[no_mangle]
pub unsafe extern "C" fn ldsr_rs_ss_export(p: *const c_void, err_buf: *mut c_char, err_len: usize) -> *mut CExport {
    let r = guard(|| -> Result<*mut CExport> {
        let h = handle_ref(p)?.clone();
        let rsid = StrStore::from(&h.rsid_strings());
        let has = h.has_alleles();
        let (a1, a2) = if has {
            (StrStore::from(&h.a1_strings()), StrStore::from(&h.a2_strings()))
        } else {
            (StrStore::from(&[]), StrStore::from(&[]))
        };
        let extra = |o: Option<&[f64]>| o.map(|s| s.as_ptr()).unwrap_or(std::ptr::null());
        let out = CExport {
            n: h.len(),
            rsid: rsid.col(),
            a1: a1.col(),
            a2: a2.col(),
            has_alleles: has as c_int,
            z: h.ss.z.as_slice().as_ptr(),
            n_eff: h.ss.n.as_slice().as_ptr(),
            b: extra(h.extra_b()),
            se: extra(h.extra_se()),
            p: extra(h.extra_p()),
            eaf: extra(h.extra_eaf()),
            _owner: Box::into_raw(Box::new(ExportOwner { _h: h, _rsid: rsid, _a1: a1, _a2: a2 })),
        };
        Ok(Box::into_raw(Box::new(out)))
    });
    match r {
        Ok(p) => p,
        Err(m) => {
            write_err(err_buf, err_len, &m);
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn ldsr_rs_export_free(p: *mut CExport) {
    if p.is_null() {
        return;
    }
    let b = Box::from_raw(p);
    if !b._owner.is_null() {
        drop(Box::from_raw(b._owner));
    }
}

/// RSIDs of a weights panel (`rs<digits>` reconstructed from keys; hashed non-rs keys become NA).
/// Returned through the `rsid` column of a `CExport` (all other fields empty); free with `ldsr_rs_export_free`.
#[no_mangle]
pub unsafe extern "C" fn ldsr_rs_weights_snps(
    weights_path: *const c_char,
    err_buf: *mut c_char,
    err_len: usize,
) -> *mut CExport {
    let r = guard(|| -> Result<*mut CExport> {
        let wp = cache::get_weights(Path::new(&cstr_req(weights_path, "weights_path")?))?;
        let strs: Vec<Option<String>> = wp
            .keys
            .iter()
            .map(|&k| if k >> 63 == 0 { Some(format!("rs{k}")) } else { None })
            .collect();
        let rsid = StrStore::from(&strs);
        let (a1, a2) = (StrStore::from(&[]), StrStore::from(&[]));
        let out = CExport {
            n: strs.len(),
            rsid: rsid.col(),
            a1: a1.col(),
            a2: a2.col(),
            has_alleles: 0,
            z: std::ptr::null(),
            n_eff: std::ptr::null(),
            b: std::ptr::null(),
            se: std::ptr::null(),
            p: std::ptr::null(),
            eaf: std::ptr::null(),
            _owner: Box::into_raw(Box::new(ExportOwner {
                _h: SsHandle::new(make_sumstats("w".into(), vec![], vec![], vec![], vec![], vec![])),
                _rsid: rsid,
                _a1: a1,
                _a2: a2,
            })),
        };
        Ok(Box::into_raw(Box::new(out)))
    });
    match r {
        Ok(p) => p,
        Err(m) => {
            write_err(err_buf, err_len, &m);
            std::ptr::null_mut()
        }
    }
}

// =============================================================================================
// regression entrypoints
// =============================================================================================

/// `ldsc_h2`: writes `[h2, h2_se, int, int_se, mean_chi2, lambda_gc, lia_h2, lia_se, n_snps]` into `out9`.
#[no_mangle]
pub unsafe extern "C" fn ldsr_rs_h2(
    ss: *const c_void,
    weights_path: *const c_char,
    m: f64,
    has_pop_prev: c_int,
    pop_prev: f64,
    sample_prev: f64,
    n_blocks: usize,
    twostep: f64,
    out9: *mut f64,
    err_buf: *mut c_char,
    err_len: usize,
) -> c_int {
    let r = guard(|| -> Result<()> {
        let h = handle_ref(ss)?.clone();
        let w = cstr_req(weights_path, "weights_path")?;
        let opts = H2Opts {
            m,
            pop_prev: if has_pop_prev != 0 { Some(pop_prev) } else { None },
            sample_prev,
            n_blocks,
            twostep,
        };
        let res = run::run_h2(&[h], Path::new(&w), &opts)?;
        let r = &res[0];
        let out = std::slice::from_raw_parts_mut(out9, 9);
        out.copy_from_slice(&[
            r.h2,
            r.h2_se,
            r.int,
            r.int_se,
            r.mean_chi2,
            r.lambda_gc,
            r.lia_h2.unwrap_or(f64::NAN),
            r.lia_se.unwrap_or(f64::NAN),
            r.n_snps as f64,
        ]);
        Ok(())
    });
    status(r, err_buf, err_len)
}

fn status(r: std::result::Result<(), String>, err_buf: *mut c_char, err_len: usize) -> c_int {
    match r {
        Ok(()) => 0,
        Err(m) => {
            write_err(err_buf, err_len, &m);
            1
        }
    }
}

/// 1-vs-K `ldsc_rg`: writes `14 * k` doubles (column-major R matrix, 14 rows:
/// `rg, rg_se, h2_1, h2_1_se, h2_2, h2_2_se, gcov, gcov_se, gcov_int, gcov_int_se, mean_z1z2, z, p, n_snps`).
#[no_mangle]
pub unsafe extern "C" fn ldsr_rs_rg_many(
    ss1: *const c_void,
    ss2: *const *const c_void,
    k: usize,
    weights_path: *const c_char,
    m: f64,
    n_blocks: usize,
    twostep: f64,
    out: *mut f64,
    err_buf: *mut c_char,
    err_len: usize,
) -> c_int {
    let r = guard(|| -> Result<()> {
        let s1 = handle_ref(ss1)?.clone();
        let w = cstr_req(weights_path, "weights_path")?;
        let ptrs = std::slice::from_raw_parts(ss2, k);
        let others: Vec<Arc<SsHandle>> =
            ptrs.iter().map(|&p| handle_ref(p).map(|h| h.clone())).collect::<Result<_>>()?;
        let res = run::run_rg_one_vs_many(&s1, &others, Path::new(&w), &RgOpts { m, n_blocks, twostep })?;
        let o = std::slice::from_raw_parts_mut(out, 14 * k);
        for (i, r) in res.iter().enumerate() {
            o[i * 14..(i + 1) * 14].copy_from_slice(&[
                r.rg,
                r.rg_se,
                r.h2_trait1,
                r.h2_trait1_se,
                r.h2_trait2,
                r.h2_trait2_se,
                r.gcov,
                r.gcov_se,
                r.gcov_int,
                r.gcov_int_se,
                r.mean_z1z2,
                r.z,
                r.p,
                r.n_snps as f64,
            ]);
        }
        Ok(())
    });
    status(r, err_buf, err_len)
}

/// `ldsc_h2_diff`: writes 8 doubles (`h2_1, h2_2, diff, diff_jackknife, diff_se, z, p, n_snps`)
/// and optionally `n_blocks` delete values into `out_h1` and `out_h2` when non-null.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn ldsr_rs_h2_diff(
    ss1: *const c_void,
    ss2: *const c_void,
    weights_path: *const c_char,
    m: f64,
    has_pop_prev1: c_int,
    pop_prev1: f64,
    sample_prev1: f64,
    has_pop_prev2: c_int,
    pop_prev2: f64,
    sample_prev2: f64,
    n_blocks: usize,
    twostep: f64,
    out8: *mut f64,
    out_h1: *mut f64,
    out_h2: *mut f64,
    err_buf: *mut c_char,
    err_len: usize,
) -> c_int {
    let r = guard(|| -> Result<()> {
        let s1 = handle_ref(ss1)?.clone();
        let s2 = handle_ref(ss2)?.clone();
        let w = cstr_req(weights_path, "weights_path")?;
        let opts = H2DiffOpts {
            m,
            pop_prev1: if has_pop_prev1 != 0 { Some(pop_prev1) } else { None },
            sample_prev1,
            pop_prev2: if has_pop_prev2 != 0 { Some(pop_prev2) } else { None },
            sample_prev2,
            n_blocks,
            twostep,
        };
        let res = run::run_h2_diff(&s1, &s2, Path::new(&w), &opts)?;
        let o = std::slice::from_raw_parts_mut(out8, 8);
        o.copy_from_slice(&[
            res.h2_1,
            res.h2_2,
            res.diff,
            res.diff_jackknife,
            res.diff_se,
            res.z,
            res.p,
            res.n_snps as f64,
        ]);
        if !out_h1.is_null() {
            std::slice::from_raw_parts_mut(out_h1, n_blocks).copy_from_slice(&res.h1_blocks);
        }
        if !out_h2.is_null() {
            std::slice::from_raw_parts_mut(out_h2, n_blocks).copy_from_slice(&res.h2_blocks);
        }
        Ok(())
    });
    status(r, err_buf, err_len)
}

/// `ldsc_rg_diff`: writes 8 doubles (`rg1, rg2, diff, diff_jackknife, diff_se, z, p, n_snps`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn ldsr_rs_rg_diff(
    sa: *const c_void,
    sb: *const c_void,
    sc: *const c_void,
    sd: *const c_void,
    weights_path: *const c_char,
    m: f64,
    n_blocks: usize,
    twostep: f64,
    out8: *mut f64,
    err_buf: *mut c_char,
    err_len: usize,
) -> c_int {
    let r = guard(|| -> Result<()> {
        let ha = handle_ref(sa)?.clone();
        let hb = handle_ref(sb)?.clone();
        let hc = handle_ref(sc)?.clone();
        let hd = handle_ref(sd)?.clone();
        let w = cstr_req(weights_path, "weights_path")?;
        let res = run::run_rg_diff(&ha, &hb, &hc, &hd, Path::new(&w), &RgOpts { m, n_blocks, twostep })?;
        let o = std::slice::from_raw_parts_mut(out8, 8);
        o.copy_from_slice(&[
            res.rg1,
            res.rg2,
            res.diff,
            res.diff_jackknife,
            res.diff_se,
            res.z,
            res.p,
            res.n_snps as f64,
        ]);
        Ok(())
    });
    status(r, err_buf, err_len)
}

// ----- generic result table -------------------------------------------------------------------

/// Column-oriented table allocated in Rust. `kinds[j] == 0` -> `f64` column (`data[j]: *const f64`),
/// `kinds[j] == 1` -> string column (`data[j]: *const *const c_char`).
#[repr(C)]
pub struct CTable {
    pub n_rows: usize,
    pub n_cols: usize,
    pub names: *const *const c_char,
    pub kinds: *const c_int,
    pub data: *const *const c_void,
    _owner: *mut TableOwner,
}

struct TableOwner {
    _names: Vec<CString>,
    _name_ptrs: Vec<*const c_char>,
    _kinds: Vec<c_int>,
    _f64: Vec<Vec<f64>>,
    _strs: Vec<Vec<CString>>,
    _str_ptrs: Vec<Vec<*const c_char>>,
    _data: Vec<*const c_void>,
}

fn table_to_c(t: &Table) -> *mut CTable {
    let nr = t.rows.len();
    let nc = t.cols.len();
    let names: Vec<CString> =
        t.cols.iter().map(|s| CString::new(s.as_str()).unwrap_or_else(|_| CString::new("col").unwrap())).collect();
    let name_ptrs: Vec<*const c_char> = names.iter().map(|c| c.as_ptr()).collect();
    let mut kinds = Vec::with_capacity(nc);
    let mut f64s: Vec<Vec<f64>> = Vec::new();
    let mut strs: Vec<Vec<CString>> = Vec::new();
    let mut str_ptrs: Vec<Vec<*const c_char>> = Vec::new();
    let mut slots: Vec<(c_int, usize)> = Vec::with_capacity(nc);
    for j in 0..nc {
        let is_str = matches!(t.rows.first().map(|r| &r[j]), Some(Cell::S(_)));
        if is_str {
            let v: Vec<CString> = t
                .rows
                .iter()
                .map(|r| match &r[j] {
                    Cell::S(s) => CString::new(s.as_str()).unwrap_or_else(|_| CString::new("").unwrap()),
                    _ => CString::new("").unwrap(),
                })
                .collect();
            str_ptrs.push(v.iter().map(|c| c.as_ptr()).collect());
            strs.push(v);
            kinds.push(1);
            slots.push((1, strs.len() - 1));
        } else {
            f64s.push(
                t.rows
                    .iter()
                    .map(|r| match &r[j] {
                        Cell::F(v) => *v,
                        Cell::I(i) => *i as f64,
                        Cell::S(_) => f64::NAN,
                    })
                    .collect(),
            );
            kinds.push(0);
            slots.push((0, f64s.len() - 1));
        }
    }
    let data: Vec<*const c_void> = slots
        .iter()
        .map(|&(k, i)| if k == 1 { str_ptrs[i].as_ptr() as *const c_void } else { f64s[i].as_ptr() as *const c_void })
        .collect();
    let owner = Box::new(TableOwner {
        _names: names,
        _name_ptrs: name_ptrs,
        _kinds: kinds,
        _f64: f64s,
        _strs: strs,
        _str_ptrs: str_ptrs,
        _data: data,
    });
    let out = CTable {
        n_rows: nr,
        n_cols: nc,
        names: owner._name_ptrs.as_ptr(),
        kinds: owner._kinds.as_ptr(),
        data: owner._data.as_ptr(),
        _owner: Box::into_raw(owner),
    };
    Box::into_raw(Box::new(out))
}

#[no_mangle]
pub unsafe extern "C" fn ldsr_rs_table_free(p: *mut CTable) {
    if p.is_null() {
        return;
    }
    let b = Box::from_raw(p);
    if !b._owner.is_null() {
        drop(Box::from_raw(b._owner));
    }
}

fn opt_f64(has: c_int, v: f64) -> Option<f64> {
    if has != 0 {
        Some(v)
    } else {
        None
    }
}

/// `partition_h2` (v1 / v2 / `.ldsrpack`); `n_snps_out` receives the number of regression SNPs.
#[no_mangle]
pub unsafe extern "C" fn ldsr_rs_partition_h2(
    ss: *const c_void,
    ld_dirs: *const *const c_char,
    n_ld_dirs: usize,
    subset_annots: *const *const c_char,
    n_subset: usize,
    overlapping: c_int,
    has_chisq_max: c_int,
    chisq_max: f64,
    weights_path: *const c_char,
    common_snps_path: *const c_char,
    n_blocks: usize,
    err_buf: *mut c_char,
    err_len: usize,
) -> *mut CTable {
    let r = guard(|| -> Result<*mut CTable> {
        let h = handle_ref(ss)?.clone();
        let subset = cstr_vec(subset_annots, n_subset);
        let p = PartitionParams {
            weights: PathBuf::from(cstr_req(weights_path, "weights_path")?),
            common_snps: cstr_opt(common_snps_path).map(PathBuf::from),
            ld_dirs: cstr_vec(ld_dirs, n_ld_dirs).into_iter().map(PathBuf::from).collect(),
            subset_annots: if subset.is_empty() { None } else { Some(subset) },
            overlapping: overlapping != 0,
            chisq_max: opt_f64(has_chisq_max, chisq_max),
            n_blocks,
        };
        let (rows, _n) = run::run_partition_h2(&h, &p)?;
        Ok(table_to_c(&run::partition_table(&rows, p.overlapping, false)))
    });
    table_result(r, err_buf, err_len)
}

fn table_result(r: std::result::Result<*mut CTable, String>, err_buf: *mut c_char, err_len: usize) -> *mut CTable {
    match r {
        Ok(p) => p,
        Err(m) => {
            write_err(err_buf, err_len, &m);
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn ldsr_rs_celltype(
    ss: *const c_void,
    covariate_dir: *const c_char,
    ld_dir: *const c_char,
    overlapping: c_int,
    has_chisq_max: c_int,
    chisq_max: f64,
    weights_path: *const c_char,
    common_snps_path: *const c_char,
    n_blocks: usize,
    err_buf: *mut c_char,
    err_len: usize,
) -> *mut CTable {
    let r = guard(|| -> Result<*mut CTable> {
        let h = handle_ref(ss)?.clone();
        let p = CelltypeParams {
            weights: PathBuf::from(cstr_req(weights_path, "weights_path")?),
            common_snps: cstr_opt(common_snps_path).map(PathBuf::from),
            covariate_dir: PathBuf::from(cstr_req(covariate_dir, "covariate_dir")?),
            ld_dir: PathBuf::from(cstr_req(ld_dir, "ld_dir")?),
            overlapping: overlapping != 0,
            chisq_max: opt_f64(has_chisq_max, chisq_max),
            n_blocks,
        };
        let (rows, _n) = run::run_celltype(&h, &p)?;
        Ok(table_to_c(&run::partition_table(&rows, p.overlapping, true)))
    });
    table_result(r, err_buf, err_len)
}

// =============================================================================================
// format utilities / L2 / cache control
// =============================================================================================

#[no_mangle]
pub unsafe extern "C" fn ldsr_rs_convert_v2(
    src_dir: *const c_char,
    out_dir: *const c_char,
    common_snps_path: *const c_char,
    shard_size: usize,
    err_buf: *mut c_char,
    err_len: usize,
) -> c_int {
    let r = guard(|| -> Result<()> {
        let src = PathBuf::from(cstr_req(src_dir, "src_dir")?);
        let out = PathBuf::from(cstr_req(out_dir, "out_dir")?);
        let cm = match cstr_opt(common_snps_path) {
            Some(p) if src.join("annot_ref.parquet").exists() => Some(cache::get_common(Path::new(&p))?),
            _ => None,
        };
        cache::with_pool(|| {
            convert_to_ldsr_v2(&src, &out, cm.as_ref().map(|a| (a.0.as_slice(), a.1)), shard_size)
        })?;
        Ok(())
    });
    status(r, err_buf, err_len)
}

#[no_mangle]
pub unsafe extern "C" fn ldsr_rs_pack_ld(
    ld_dir: *const c_char,
    weights_path: *const c_char,
    common_snps_path: *const c_char,
    out_path: *const c_char,
    err_buf: *mut c_char,
    err_len: usize,
) -> c_int {
    let r = guard(|| -> Result<()> {
        let ld = PathBuf::from(cstr_req(ld_dir, "ld_dir")?);
        let wp = cache::get_weights(Path::new(&cstr_req(weights_path, "weights_path")?))?;
        let cm = match cstr_opt(common_snps_path) {
            Some(p) if ld.join("annot_ref.parquet").exists() => Some(cache::get_common(Path::new(&p))?),
            _ => None,
        };
        let out = PathBuf::from(cstr_req(out_path, "out_path")?);
        cache::with_pool(|| pack_ld_dir(&ld, &wp, cm.as_ref().map(|a| (a.0.as_slice(), a.1)), &out))?;
        Ok(())
    });
    status(r, err_buf, err_len)
}

#[no_mangle]
pub unsafe extern "C" fn ldsr_rs_pack_sumstats(
    ss: *const c_void,
    eur_weights_path: *const c_char,
    hm3_weights_path: *const c_char,
    out_path: *const c_char,
    err_buf: *mut c_char,
    err_len: usize,
) -> c_int {
    let r = guard(|| -> Result<()> {
        let h = handle_ref(ss)?.clone();
        let eur = cache::get_weights(Path::new(&cstr_req(eur_weights_path, "eur_weights_path")?))?;
        let hm3 = cache::get_weights(Path::new(&cstr_req(hm3_weights_path, "hm3_weights_path")?))?;
        let out = PathBuf::from(cstr_req(out_path, "out_path")?);
        pack_sumstats(&h.ss, &eur, &hm3, &out)?;
        Ok(())
    });
    status(r, err_buf, err_len)
}

#[no_mangle]
pub unsafe extern "C" fn ldsr_rs_pack_weights(
    in_path: *const c_char,
    out_path: *const c_char,
    err_buf: *mut c_char,
    err_len: usize,
) -> c_int {
    let r = guard(|| -> Result<()> {
        let wp = cache::get_weights(Path::new(&cstr_req(in_path, "in_path")?))?;
        pack_weights(&wp, Path::new(&cstr_req(out_path, "out_path")?))?;
        Ok(())
    });
    status(r, err_buf, err_len)
}

/// `argv` are CLI-style `--flag value` tokens (without program name), parsed by the very same
/// `clap` definition as `ldsr2 l2`, so every L2 / BED / liftover / pack-ref / multi-chr flag works.
#[no_mangle]
pub unsafe extern "C" fn ldsr_rs_l2(
    argv: *const *const c_char,
    argc: usize,
    err_buf: *mut c_char,
    err_len: usize,
) -> c_int {
    #[derive(Parser)]
    #[command(name = "ldsr2 l2", no_binary_name = true)]
    struct L2Cli {
        #[command(flatten)]
        args: L2Args,
    }
    let r = guard(|| -> Result<()> {
        // Never pin R's own threads to cores.
        if std::env::var_os("LDSC_NO_PIN").is_none() {
            std::env::set_var("LDSC_NO_PIN", "1");
        }
        let toks = cstr_vec(argv, argc);
        let cli = L2Cli::try_parse_from(toks).map_err(|e| anyhow::anyhow!("{}", e.render()))?;
        run_l2(cli.args)
    });
    status(r, err_buf, err_len)
}

#[no_mangle]
pub extern "C" fn ldsr_rs_clear_cache() {
    cache::clear_all();
}

/// Writes `[n_weights, n_common, n_ld_dirs]` into `out3`.
#[no_mangle]
pub unsafe extern "C" fn ldsr_rs_cache_stats(out3: *mut usize) {
    let (a, b, c) = cache::stats();
    let o = std::slice::from_raw_parts_mut(out3, 3);
    o.copy_from_slice(&[a, b, c]);
}

/// `n == 0` resets to rayon's global pool (all cores / `RAYON_NUM_THREADS`).
#[no_mangle]
pub unsafe extern "C" fn ldsr_rs_set_threads(n: usize, err_buf: *mut c_char, err_len: usize) -> c_int {
    let r = guard(|| cache::set_threads(n));
    status(r, err_buf, err_len)
}
