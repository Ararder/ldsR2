/*
 * entrypoint.c -- .Call glue between R and the Rust static library (libldsr_r_bridge.a).
 *
 * Memory/GC rules followed throughout:
 *   - Every SEXP that must survive an allocation is PROTECTed; each function keeps a single
 *     counter `np` and calls UNPROTECT(np) exactly once on every success path.
 *   - Error paths call Rf_error() only while nothing owned by Rust/malloc is outstanding
 *     (Rust results are freed before raising); scratch arrays use R_alloc (auto-reclaimed).
 *   - A sumstats handle is an EXTPTRSXP (tag = `ldsr_sumstats_handle`) whose C finalizer
 *     (run on GC and at R exit) drops the Rust `Box<Arc<SsHandle>>`.
 */
#define R_NO_REMAP
#include <R.h>
#include <Rinternals.h>
#include <R_ext/Rdynload.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define ERR_LEN 4096

/* ------------------------------------------------------------------ Rust ABI ---- */

typedef struct { const uint8_t *buf; const uint64_t *off; const uint32_t *len; } CStrCol;

typedef struct {
    size_t n;
    CStrCol rsid, a1, a2;
    int has_alleles;
    const double *z, *n_eff, *b, *se, *p, *eaf;
    void *owner;
} CExport;

typedef struct {
    size_t n_rows, n_cols;
    const char *const *names;
    const int *kinds;           /* 0 = double, 1 = string */
    const void *const *data;    /* double* or const char** per column */
    void *owner;
} CTable;

extern void ldsr_rs_ss_free(void *p);
extern size_t ldsr_rs_ss_len(const void *p);
extern void *ldsr_rs_ss_from_cols(size_t len, const char *const *rsid, const char *const *a1,
                                  const char *const *a2, const double *z, const double *n,
                                  const char *name, char *err, size_t err_len);
extern void *ldsr_rs_ss_load(const char *path, const char *n_col, int do_munge,
                             const char *weights_path, char *err, size_t err_len);
extern int ldsr_rs_munge_idx(size_t len, const char *const *rsid, const char *const *a1,
                             const char *const *a2, const double *z, const double *n,
                             const double *info, const double *eaf, const char *weights_path,
                             double info_filter, double eaf_filter, uint32_t **out_idx,
                             size_t *out_n, char *err, size_t err_len);
extern void ldsr_rs_free_u32(uint32_t *p, size_t n);
extern CExport *ldsr_rs_ss_export(const void *p, char *err, size_t err_len);
extern void ldsr_rs_export_free(CExport *p);
extern CExport *ldsr_rs_weights_snps(const char *weights_path, char *err, size_t err_len);
extern int ldsr_rs_h2(const void *ss, const char *weights_path, double m, int has_pop_prev,
                      double pop_prev, double sample_prev, size_t n_blocks, double twostep,
                      double *out9, char *err, size_t err_len);
extern int ldsr_rs_rg_many(const void *ss1, const void *const *ss2, size_t k,
                           const char *weights_path, double m, size_t n_blocks, double twostep,
                           double *out, char *err, size_t err_len);
extern int ldsr_rs_h2_diff(const void *ss1, const void *ss2, const char *weights_path, double m,
                           int has_pp1, double pp1, double sp1, int has_pp2, double pp2, double sp2,
                           size_t n_blocks, double twostep, double *out8, double *out_h1,
                           double *out_h2, char *err, size_t err_len);
extern int ldsr_rs_rg_diff(const void *sa, const void *sb, const void *sc, const void *sd,
                           const char *weights_path, double m, size_t n_blocks, double twostep,
                           double *out8, char *err, size_t err_len);
extern CTable *ldsr_rs_partition_h2(const void *ss, const char *const *ld_dirs, size_t n_ld_dirs,
                                    const char *const *subset, size_t n_subset, int overlapping,
                                    int has_chisq_max, double chisq_max, const char *weights_path,
                                    const char *common_snps_path, size_t n_blocks, char *err,
                                    size_t err_len);
extern CTable *ldsr_rs_celltype(const void *ss, const char *covariate_dir, const char *ld_dir,
                                int overlapping, int has_chisq_max, double chisq_max,
                                const char *weights_path, const char *common_snps_path,
                                size_t n_blocks, char *err, size_t err_len);
extern void ldsr_rs_table_free(CTable *p);
extern int ldsr_rs_convert_v2(const char *src, const char *out, const char *cm, size_t shard,
                              char *err, size_t err_len);
extern int ldsr_rs_pack_ld(const char *ld_dir, const char *w, const char *cm, const char *out,
                           char *err, size_t err_len);
extern int ldsr_rs_pack_sumstats(const void *ss, const char *eur, const char *hm3, const char *out,
                                 char *err, size_t err_len);
extern int ldsr_rs_pack_weights(const char *in, const char *out, char *err, size_t err_len);
extern int ldsr_rs_l2(const char *const *argv, size_t argc, char *err, size_t err_len);
extern void ldsr_rs_clear_cache(void);
extern void ldsr_rs_cache_stats(size_t *out3);
extern int ldsr_rs_set_threads(size_t n, char *err, size_t err_len);

/* ------------------------------------------------------------------ helpers ---- */

static SEXP ss_tag;

static void finalize_sumstats_ptr(SEXP ext) {
    void *p = R_ExternalPtrAddr(ext);
    if (p) {
        ldsr_rs_ss_free(p);
        R_ClearExternalPtr(ext);
    }
}

/* Wrap a freshly created Rust handle (never raises with `p` outstanding except on OOM). */
static SEXP make_handle(void *p) {
    SEXP ext = PROTECT(R_MakeExternalPtr(p, ss_tag, R_NilValue));
    R_RegisterCFinalizerEx(ext, finalize_sumstats_ptr, TRUE);
    UNPROTECT(1);
    return ext;
}

static int handle_ok(SEXP ext) {
    return TYPEOF(ext) == EXTPTRSXP && R_ExternalPtrTag(ext) == ss_tag && R_ExternalPtrAddr(ext) != NULL;
}

static const void *handle_ptr(SEXP ext) {
    if (!handle_ok(ext))
        Rf_error("invalid or expired sumstats handle (re-create it with from_tidyGWAS()/munge())");
    return R_ExternalPtrAddr(ext);
}

/* Validated scalar arguments (NA / non-finite would otherwise wrap into huge size_t values). */
static size_t pos_size(SEXP x, const char *what) {
    int v = Rf_asInteger(x);
    if (v == NA_INTEGER || v < 1) Rf_error("`%s` must be a positive integer", what);
    return (size_t)v;
}

static double fin_real(SEXP x, const char *what) {
    double v = Rf_asReal(x);
    if (!R_FINITE(v)) Rf_error("`%s` must be a finite number", what);
    return v;
}

static const char *scalar_str(SEXP x, const char *what) {
    if (TYPEOF(x) != STRSXP || Rf_xlength(x) < 1 || STRING_ELT(x, 0) == NA_STRING)
        Rf_error("`%s` must be a single non-NA string", what);
    return CHAR(STRING_ELT(x, 0));
}

static const char *opt_str(SEXP x) {
    if (x == R_NilValue) return NULL;
    if (TYPEOF(x) != STRSXP || Rf_xlength(x) < 1 || STRING_ELT(x, 0) == NA_STRING) return NULL;
    return CHAR(STRING_ELT(x, 0));
}

static SEXP find_col(SEXP df, const char *a, const char *b) {
    SEXP names = Rf_getAttrib(df, R_NamesSymbol);
    if (TYPEOF(df) != VECSXP || TYPEOF(names) != STRSXP) return R_NilValue;
    R_xlen_t nc = Rf_xlength(df);
    for (R_xlen_t i = 0; i < nc; ++i) {
        const char *nm = CHAR(STRING_ELT(names, i));
        if (strcmp(nm, a) == 0 || (b && strcmp(nm, b) == 0)) return VECTOR_ELT(df, i);
    }
    return R_NilValue;
}

/* Pointer array into R's CHARSXP cache (NULL = NA). Memory from R_alloc. */
static const char **str_ptrs(SEXP s, const char *what, R_xlen_t expect) {
    if (TYPEOF(s) != STRSXP) Rf_error("column `%s` must be a character vector", what);
    if (Rf_xlength(s) != expect) Rf_error("column `%s` has inconsistent length", what);
    const char **out = (const char **)R_alloc((size_t)(expect > 0 ? expect : 1), sizeof(char *));
    /* STRING_PTR_RO forces ALTREP strings (e.g. arrow) to materialize, so every CHARSXP stays
     * referenced by `s` for the whole .Call; STRING_ELT on ALTREP may return unprotected CHARSXPs
     * that a later allocation could free while we still hold their CHAR() pointers. */
    const SEXP *elts = STRING_PTR_RO(s);
    for (R_xlen_t i = 0; i < expect; ++i) {
        SEXP e = elts[i];
        out[i] = (e == NA_STRING) ? NULL : CHAR(e);
    }
    return out;
}

/* REAL view of a numeric column; coerced copy is PROTECTed (caller adds to *np). */
static const double *real_view(SEXP x, const char *what, R_xlen_t expect, SEXP *holder, int *np) {
    if (Rf_xlength(x) != expect) Rf_error("column `%s` has inconsistent length", what);
    if (TYPEOF(x) == REALSXP) { *holder = x; return REAL(x); }
    if (TYPEOF(x) != INTSXP && TYPEOF(x) != LGLSXP)
        Rf_error("column `%s` must be numeric", what);
    *holder = PROTECT(Rf_coerceVector(x, REALSXP));
    (*np)++;
    return REAL(*holder);
}

static SEXP make_dbl_vec(const double *src, size_t n) {
    SEXP v = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)n));
    if (n) memcpy(REAL(v), src, n * sizeof(double));
    UNPROTECT(1);
    return v;
}

static SEXP make_str_vec(const CStrCol *c, size_t n) {
    SEXP v = PROTECT(Rf_allocVector(STRSXP, (R_xlen_t)n));
    for (size_t i = 0; i < n; ++i) {
        if (c->len[i] == UINT32_MAX)
            SET_STRING_ELT(v, (R_xlen_t)i, NA_STRING);
        else
            SET_STRING_ELT(v, (R_xlen_t)i,
                           Rf_mkCharLenCE((const char *)(c->buf + c->off[i]), (int)c->len[i], CE_UTF8));
    }
    UNPROTECT(1);
    return v;
}

static SEXP table_to_df(CTable *t) {
    size_t nr = t->n_rows, nc = t->n_cols;
    int np = 0;
    SEXP df = PROTECT(Rf_allocVector(VECSXP, (R_xlen_t)nc)); np++;
    SEXP names = PROTECT(Rf_allocVector(STRSXP, (R_xlen_t)nc)); np++;
    for (size_t j = 0; j < nc; ++j) {
        SET_STRING_ELT(names, (R_xlen_t)j, Rf_mkChar(t->names[j]));
        if (t->kinds[j] == 1) {
            const char *const *s = (const char *const *)t->data[j];
            SEXP col = PROTECT(Rf_allocVector(STRSXP, (R_xlen_t)nr));
            for (size_t i = 0; i < nr; ++i)
                SET_STRING_ELT(col, (R_xlen_t)i, Rf_mkCharCE(s[i], CE_UTF8));
            SET_VECTOR_ELT(df, (R_xlen_t)j, col);
            UNPROTECT(1);
        } else {
            SET_VECTOR_ELT(df, (R_xlen_t)j, make_dbl_vec((const double *)t->data[j], nr));
        }
    }
    Rf_setAttrib(df, R_NamesSymbol, names);
    SEXP rn = PROTECT(Rf_allocVector(INTSXP, 2)); np++;
    INTEGER(rn)[0] = NA_INTEGER;
    INTEGER(rn)[1] = -(int)nr;
    Rf_setAttrib(df, R_RowNamesSymbol, rn);
    SEXP cls = PROTECT(Rf_mkString("data.frame")); np++;
    Rf_setAttrib(df, R_ClassSymbol, cls);
    UNPROTECT(np);
    return df;
}

/* ------------------------------------------------------------ handle creation ---- */

SEXP c_ldsr_ss_load(SEXP path, SEXP n_col, SEXP do_munge, SEXP w_path) {
    char err[ERR_LEN] = {0};
    void *p = ldsr_rs_ss_load(scalar_str(path, "path"), opt_str(n_col), Rf_asLogical(do_munge) == 1,
                              opt_str(w_path), err, sizeof(err));
    if (!p) Rf_error("%s", err);
    return make_handle(p);
}

SEXP c_ldsr_ss_from_df(SEXP df, SEXP name) {
    SEXP s_rsid = find_col(df, "RSID", "SNP"), s_z = find_col(df, "Z", NULL), s_n = find_col(df, "N", NULL);
    SEXP s_a1 = find_col(df, "A1", NULL), s_a2 = find_col(df, "A2", NULL);
    if (s_rsid == R_NilValue || s_z == R_NilValue || s_n == R_NilValue)
        Rf_error("sumstats must contain RSID (or SNP), Z and N columns");
    int np = 0;
    R_xlen_t len = Rf_xlength(s_rsid);
    SEXP hz, hn;
    const double *z = real_view(s_z, "Z", len, &hz, &np);
    const double *n = real_view(s_n, "N", len, &hn, &np);
    const char **rsid = str_ptrs(s_rsid, "RSID", len);
    const char **a1 = NULL, **a2 = NULL;
    if (s_a1 != R_NilValue && s_a2 != R_NilValue) {
        a1 = str_ptrs(s_a1, "A1", len);
        a2 = str_ptrs(s_a2, "A2", len);
    }
    char err[ERR_LEN] = {0};
    void *p = ldsr_rs_ss_from_cols((size_t)len, rsid, a1, a2, z, n, opt_str(name), err, sizeof(err));
    UNPROTECT(np);
    if (!p) Rf_error("%s", err);
    return make_handle(p);
}

/* 1-based indices of rows surviving ldsR::munge() */
SEXP c_ldsr_munge_idx(SEXP df, SEXP w_path, SEXP info_filter, SEXP eaf_filter) {
    SEXP s_rsid = find_col(df, "SNP", "RSID"), s_z = find_col(df, "Z", NULL), s_n = find_col(df, "N", NULL);
    SEXP s_a1 = find_col(df, "A1", NULL), s_a2 = find_col(df, "A2", NULL);
    SEXP s_info = find_col(df, "INFO", NULL), s_eaf = find_col(df, "EAF", NULL);
    if (s_rsid == R_NilValue || s_z == R_NilValue || s_n == R_NilValue)
        Rf_error("sumstats must contain SNP (or RSID), Z and N columns");
    int np = 0;
    R_xlen_t len = Rf_xlength(s_rsid);
    SEXP hz, hn, hi, he;
    const double *z = real_view(s_z, "Z", len, &hz, &np);
    const double *n = real_view(s_n, "N", len, &hn, &np);
    const double *info = (s_info == R_NilValue) ? NULL : real_view(s_info, "INFO", len, &hi, &np);
    const double *eaf = (s_eaf == R_NilValue) ? NULL : real_view(s_eaf, "EAF", len, &he, &np);
    const char **rsid = str_ptrs(s_rsid, "SNP", len);
    const char **a1 = NULL, **a2 = NULL;
    if (s_a1 != R_NilValue && s_a2 != R_NilValue) {
        a1 = str_ptrs(s_a1, "A1", len);
        a2 = str_ptrs(s_a2, "A2", len);
    }
    uint32_t *idx = NULL;
    size_t nk = 0;
    char err[ERR_LEN] = {0};
    int rc = ldsr_rs_munge_idx((size_t)len, rsid, a1, a2, z, n, info, eaf, scalar_str(w_path, "weights"),
                               fin_real(info_filter, "info_filter"), fin_real(eaf_filter, "eaf_filter"), &idx, &nk, err, sizeof(err));
    if (rc != 0) { UNPROTECT(np); Rf_error("%s", err); }
    SEXP out = PROTECT(Rf_allocVector(INTSXP, (R_xlen_t)nk)); np++;
    for (size_t i = 0; i < nk; ++i) INTEGER(out)[i] = (int)idx[i];
    ldsr_rs_free_u32(idx, nk);
    UNPROTECT(np);
    return out;
}

SEXP c_ldsr_ptr_valid(SEXP ext) { return Rf_ScalarLogical(handle_ok(ext)); }

SEXP c_ldsr_ss_len(SEXP ext) { return Rf_ScalarReal((double)ldsr_rs_ss_len(handle_ptr(ext))); }

/* handle -> named list(RSID, A1, A2, Z, N[, B, SE, P, EAF]) */
SEXP c_ldsr_ss_export(SEXP ext) {
    char err[ERR_LEN] = {0};
    CExport *ex = ldsr_rs_ss_export(handle_ptr(ext), err, sizeof(err));
    if (!ex) Rf_error("%s", err);
    size_t n = ex->n;
    int ncol = 3 + (ex->has_alleles ? 2 : 0) + (ex->b ? 1 : 0) + (ex->se ? 1 : 0) + (ex->p ? 1 : 0) + (ex->eaf ? 1 : 0);
    int np = 0, c = 0;
    SEXP lst = PROTECT(Rf_allocVector(VECSXP, ncol)); np++;
    SEXP nms = PROTECT(Rf_allocVector(STRSXP, ncol)); np++;
#define PUT(name, expr) do { SET_STRING_ELT(nms, c, Rf_mkChar(name)); SET_VECTOR_ELT(lst, c, (expr)); c++; } while (0)
    PUT("RSID", make_str_vec(&ex->rsid, n));
    if (ex->has_alleles) {
        PUT("A1", make_str_vec(&ex->a1, n));
        PUT("A2", make_str_vec(&ex->a2, n));
    }
    PUT("Z", make_dbl_vec(ex->z, n));
    PUT("N", make_dbl_vec(ex->n_eff, n));
    if (ex->b) PUT("B", make_dbl_vec(ex->b, n));
    if (ex->se) PUT("SE", make_dbl_vec(ex->se, n));
    if (ex->p) PUT("P", make_dbl_vec(ex->p, n));
    if (ex->eaf) PUT("EAF", make_dbl_vec(ex->eaf, n));
#undef PUT
    Rf_setAttrib(lst, R_NamesSymbol, nms);
    ldsr_rs_export_free(ex);
    UNPROTECT(np);
    return lst;
}

/* RSIDs of a weights panel (character vector) */
SEXP c_ldsr_weights_snps(SEXP w_path) {
    char err[ERR_LEN] = {0};
    CExport *ex = ldsr_rs_weights_snps(scalar_str(w_path, "weights"), err, sizeof(err));
    if (!ex) Rf_error("%s", err);
    SEXP out = make_str_vec(&ex->rsid, ex->n);
    ldsr_rs_export_free(ex);
    return out;
}

/* ------------------------------------------------------------------ regression ---- */

SEXP c_ldsr_h2(SEXP ss, SEXP w_path, SEXP m, SEXP pop_prev, SEXP sample_prev, SEXP n_blocks, SEXP twostep) {
    int has_pp = (pop_prev != R_NilValue);
    double out[9];
    char err[ERR_LEN] = {0};
    int rc = ldsr_rs_h2(handle_ptr(ss), scalar_str(w_path, "weights"), fin_real(m, "M"), has_pp,
                        has_pp ? fin_real(pop_prev, "pop_prev") : 0.0, fin_real(sample_prev, "sample_prev"),
                        pos_size(n_blocks, "n_blocks"), fin_real(twostep, "twostep"), out, err, sizeof(err));
    if (rc != 0) Rf_error("ldsc_h2 failed: %s", err);
    return make_dbl_vec(out, 9);
}

SEXP c_ldsr_rg_many(SEXP ss1, SEXP ss2_list, SEXP w_path, SEXP m, SEXP n_blocks, SEXP twostep) {
    if (TYPEOF(ss2_list) != VECSXP) Rf_error("`sumstats2` handles must be a list");
    R_xlen_t k = Rf_xlength(ss2_list);
    if (k < 1) Rf_error("at least one second trait is required");
    const void **ptrs = (const void **)R_alloc((size_t)k, sizeof(void *));
    for (R_xlen_t i = 0; i < k; ++i) ptrs[i] = handle_ptr(VECTOR_ELT(ss2_list, i));
    int np = 0;
    SEXP mat = PROTECT(Rf_allocMatrix(REALSXP, 14, (int)k)); np++;
    char err[ERR_LEN] = {0};
    int rc = ldsr_rs_rg_many(handle_ptr(ss1), ptrs, (size_t)k, scalar_str(w_path, "weights"), fin_real(m, "M"),
                             pos_size(n_blocks, "n_blocks"), fin_real(twostep, "twostep"), REAL(mat), err, sizeof(err));
    if (rc != 0) { UNPROTECT(np); Rf_error("ldsc_rg failed: %s", err); }
    UNPROTECT(np);
    return mat;
}

SEXP c_ldsr_h2_diff(SEXP ss1, SEXP ss2, SEXP w_path, SEXP m, SEXP pp1, SEXP sp1, SEXP pp2, SEXP sp2,
                    SEXP n_blocks, SEXP twostep, SEXP ret_blocks) {
    int has_pp1 = (pp1 != R_NilValue);
    int has_pp2 = (pp2 != R_NilValue);
    int want_blocks = (Rf_asLogical(ret_blocks) == 1);
    size_t nb = pos_size(n_blocks, "n_blocks");
    double out[8];
    int np = 0;
    SEXP h1_vec = R_NilValue, h2_vec = R_NilValue;
    if (want_blocks) {
        h1_vec = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)nb)); np++;
        h2_vec = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)nb)); np++;
    }
    char err[ERR_LEN] = {0};
    int rc = ldsr_rs_h2_diff(
        handle_ptr(ss1), handle_ptr(ss2), scalar_str(w_path, "weights"), fin_real(m, "M"),
        has_pp1, has_pp1 ? fin_real(pp1, "pop_prev1") : 0.0, fin_real(sp1, "sample_prev1"),
        has_pp2, has_pp2 ? fin_real(pp2, "pop_prev2") : 0.0, fin_real(sp2, "sample_prev2"),
        nb, fin_real(twostep, "twostep"), out,
        want_blocks ? REAL(h1_vec) : NULL, want_blocks ? REAL(h2_vec) : NULL,
        err, sizeof(err));
    if (rc != 0) { UNPROTECT(np); Rf_error("ldsc_h2_diff failed: %s", err); }
    SEXP stats_vec = PROTECT(make_dbl_vec(out, 8)); np++;
    if (!want_blocks) {
        UNPROTECT(np);
        return stats_vec;
    }
    SEXP lst = PROTECT(Rf_allocVector(VECSXP, 3)); np++;
    SET_VECTOR_ELT(lst, 0, stats_vec);
    SET_VECTOR_ELT(lst, 1, h1_vec);
    SET_VECTOR_ELT(lst, 2, h2_vec);
    UNPROTECT(np);
    return lst;
}

SEXP c_ldsr_rg_diff(SEXP sa, SEXP sb, SEXP sc, SEXP sd, SEXP w_path, SEXP m, SEXP n_blocks, SEXP twostep) {
    double out[8];
    char err[ERR_LEN] = {0};
    int rc = ldsr_rs_rg_diff(
        handle_ptr(sa), handle_ptr(sb), handle_ptr(sc), handle_ptr(sd),
        scalar_str(w_path, "weights"), fin_real(m, "M"),
        pos_size(n_blocks, "n_blocks"), fin_real(twostep, "twostep"),
        out, err, sizeof(err));
    if (rc != 0) Rf_error("ldsc_rg_diff failed: %s", err);
    return make_dbl_vec(out, 8);
}

static const char **chr_ptrs(SEXP x, size_t *n) {
    if (x == R_NilValue) { *n = 0; return NULL; }
    if (TYPEOF(x) != STRSXP) Rf_error("expected a character vector");
    R_xlen_t len = Rf_xlength(x);
    const char **out = (const char **)R_alloc((size_t)(len > 0 ? len : 1), sizeof(char *));
    for (R_xlen_t i = 0; i < len; ++i) {
        if (STRING_ELT(x, i) == NA_STRING) Rf_error("NA is not allowed in character arguments");
        out[i] = CHAR(STRING_ELT(x, i));
    }
    *n = (size_t)len;
    return out;
}

SEXP c_ldsr_partition_h2(SEXP ss, SEXP ld_dirs, SEXP subset, SEXP ov, SEXP chisq_max, SEXP w_path,
                         SEXP cm_path, SEXP n_blocks) {
    size_t nd = 0, ns = 0;
    const char **dirs = chr_ptrs(ld_dirs, &nd);
    const char **subs = chr_ptrs(subset, &ns);
    int has_cm = (chisq_max != R_NilValue);
    char err[ERR_LEN] = {0};
    CTable *t = ldsr_rs_partition_h2(handle_ptr(ss), dirs, nd, subs, ns, Rf_asLogical(ov) == 1, has_cm,
                                     has_cm ? fin_real(chisq_max, "chisq_max") : 0.0, scalar_str(w_path, "weights"),
                                     opt_str(cm_path), pos_size(n_blocks, "n_blocks"), err, sizeof(err));
    if (!t) Rf_error("partition_h2 failed: %s", err);
    SEXP df = table_to_df(t);
    ldsr_rs_table_free(t);
    return df;
}

SEXP c_ldsr_celltype(SEXP ss, SEXP cov_dir, SEXP ld_dir, SEXP ov, SEXP chisq_max, SEXP w_path,
                     SEXP cm_path, SEXP n_blocks) {
    int has_cm = (chisq_max != R_NilValue);
    char err[ERR_LEN] = {0};
    CTable *t = ldsr_rs_celltype(handle_ptr(ss), scalar_str(cov_dir, "covariate dir"), scalar_str(ld_dir, "ld dir"),
                                 Rf_asLogical(ov) == 1, has_cm, has_cm ? fin_real(chisq_max, "chisq_max") : 0.0,
                                 scalar_str(w_path, "weights"), opt_str(cm_path),
                                 pos_size(n_blocks, "n_blocks"), err, sizeof(err));
    if (!t) Rf_error("celltype_analysis failed: %s", err);
    SEXP df = table_to_df(t);
    ldsr_rs_table_free(t);
    return df;
}

/* ------------------------------------------------------------ format utilities ---- */

SEXP c_ldsr_convert_v2(SEXP src, SEXP out, SEXP cm, SEXP shard) {
    char err[ERR_LEN] = {0};
    int rc = ldsr_rs_convert_v2(scalar_str(src, "src_dir"), scalar_str(out, "out_dir"), opt_str(cm),
                                pos_size(shard, "shard_size"), err, sizeof(err));
    if (rc != 0) Rf_error("convert_to_ldsr_v2 failed: %s", err);
    return R_NilValue;
}

SEXP c_ldsr_pack_ld(SEXP ld, SEXP w, SEXP cm, SEXP out) {
    char err[ERR_LEN] = {0};
    int rc = ldsr_rs_pack_ld(scalar_str(ld, "ld_dir"), scalar_str(w, "weights"), opt_str(cm),
                             scalar_str(out, "out_path"), err, sizeof(err));
    if (rc != 0) Rf_error("pack_ld_dir failed: %s", err);
    return R_NilValue;
}

SEXP c_ldsr_pack_sumstats(SEXP ss, SEXP eur, SEXP hm3, SEXP out) {
    char err[ERR_LEN] = {0};
    int rc = ldsr_rs_pack_sumstats(handle_ptr(ss), scalar_str(eur, "eur_weights"), scalar_str(hm3, "hm3_weights"),
                                   scalar_str(out, "out_path"), err, sizeof(err));
    if (rc != 0) Rf_error("pack_sumstats failed: %s", err);
    return R_NilValue;
}

SEXP c_ldsr_pack_weights(SEXP in, SEXP out) {
    char err[ERR_LEN] = {0};
    int rc = ldsr_rs_pack_weights(scalar_str(in, "in_path"), scalar_str(out, "out_path"), err, sizeof(err));
    if (rc != 0) Rf_error("pack_weights failed: %s", err);
    return R_NilValue;
}

SEXP c_ldsr_l2(SEXP args) {
    size_t n = 0;
    const char **argv = chr_ptrs(args, &n);
    char err[ERR_LEN] = {0};
    int rc = ldsr_rs_l2(argv, n, err, sizeof(err));
    if (rc != 0) Rf_error("LD score computation failed: %s", err);
    return R_NilValue;
}

/* ------------------------------------------------------------------ cache/threads ---- */

SEXP c_ldsr_clear_cache(void) {
    ldsr_rs_clear_cache();
    return R_NilValue;
}

SEXP c_ldsr_cache_stats(void) {
    size_t s[3];
    ldsr_rs_cache_stats(s);
    SEXP v = PROTECT(Rf_allocVector(INTSXP, 3));
    for (int i = 0; i < 3; ++i) INTEGER(v)[i] = (int)s[i];
    SEXP nm = PROTECT(Rf_allocVector(STRSXP, 3));
    SET_STRING_ELT(nm, 0, Rf_mkChar("weights"));
    SET_STRING_ELT(nm, 1, Rf_mkChar("common_snps"));
    SET_STRING_ELT(nm, 2, Rf_mkChar("ld_dirs"));
    Rf_setAttrib(v, R_NamesSymbol, nm);
    UNPROTECT(2);
    return v;
}

SEXP c_ldsr_set_threads(SEXP n) {
    int k = Rf_asInteger(n);
    if (k == NA_INTEGER || k < 0) Rf_error("`n` must be a non-negative integer");
    char err[ERR_LEN] = {0};
    if (ldsr_rs_set_threads((size_t)k, err, sizeof(err)) != 0) Rf_error("%s", err);
    return R_NilValue;
}

/* ------------------------------------------------------------------ registration ---- */

static const R_CallMethodDef CallEntries[] = {
    {"c_ldsr_ss_load",       (DL_FUNC) &c_ldsr_ss_load,       4},
    {"c_ldsr_ss_from_df",    (DL_FUNC) &c_ldsr_ss_from_df,    2},
    {"c_ldsr_munge_idx",     (DL_FUNC) &c_ldsr_munge_idx,     4},
    {"c_ldsr_ptr_valid",     (DL_FUNC) &c_ldsr_ptr_valid,     1},
    {"c_ldsr_ss_len",        (DL_FUNC) &c_ldsr_ss_len,        1},
    {"c_ldsr_ss_export",     (DL_FUNC) &c_ldsr_ss_export,     1},
    {"c_ldsr_weights_snps",  (DL_FUNC) &c_ldsr_weights_snps,  1},
    {"c_ldsr_h2",            (DL_FUNC) &c_ldsr_h2,            7},
    {"c_ldsr_rg_many",       (DL_FUNC) &c_ldsr_rg_many,       6},
    {"c_ldsr_h2_diff",       (DL_FUNC) &c_ldsr_h2_diff,      11},
    {"c_ldsr_rg_diff",       (DL_FUNC) &c_ldsr_rg_diff,       8},
    {"c_ldsr_partition_h2",  (DL_FUNC) &c_ldsr_partition_h2,  8},
    {"c_ldsr_celltype",      (DL_FUNC) &c_ldsr_celltype,      8},
    {"c_ldsr_convert_v2",    (DL_FUNC) &c_ldsr_convert_v2,    4},
    {"c_ldsr_pack_ld",       (DL_FUNC) &c_ldsr_pack_ld,       4},
    {"c_ldsr_pack_sumstats", (DL_FUNC) &c_ldsr_pack_sumstats, 4},
    {"c_ldsr_pack_weights",  (DL_FUNC) &c_ldsr_pack_weights,  2},
    {"c_ldsr_l2",            (DL_FUNC) &c_ldsr_l2,            1},
    {"c_ldsr_clear_cache",   (DL_FUNC) &c_ldsr_clear_cache,   0},
    {"c_ldsr_cache_stats",   (DL_FUNC) &c_ldsr_cache_stats,   0},
    {"c_ldsr_set_threads",   (DL_FUNC) &c_ldsr_set_threads,   1},
    {NULL, NULL, 0}
};

void R_init_ldsR2(DllInfo *dll) {
    ss_tag = Rf_install("ldsr_sumstats_handle");
    R_registerRoutines(dll, NULL, CallEntries, NULL, NULL);
    R_useDynamicSymbols(dll, FALSE);
    R_forceSymbols(dll, FALSE);
}
