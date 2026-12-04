//! Balanced-ternary bit-plane engine (AVX-512 VPOPCNTDQ) plugged into the same exact-f64
//! accumulation framework as the VNNI engine.
//!
//! Each SNP stores, per 512-individual block, two 64-byte planes of h = g - 1 in {-1, 0, +1}:
//!   nz  = (h != 0)   i.e. g in {0, 2}   (missing genotypes are stored as g = 0, like the u8 path)
//!   neg = (h == -1)  i.e. g == 0
//! (padding individuals k >= n have nz = 0). Then, exactly in integers,
//!   Σ_k h_ik h_jk = popcnt(nz_i & nz_j) - 2 popcnt(nz_i & nz_j & (neg_i ^ neg_j))
//!   dot_g(i, j)   = Σ_k g_ik g_jk = hh + (S_i - n) + S_j,   S_i = Σ_k g_ik
//! so the downstream f64 Pearson r (and the missingness correction) is bit-identical to the
//! u8/VNNI path: r = (dot_g + miss_corr) * (inv_n_std_i * inv_std_j) - c_i * c_j.

use crate::l2::annot::BinaryAnnotPlan;
use crate::l2::plink::GenotypeMatrix;
use crate::l2::vnni::{SharedCorSum, WorkerScratch, ZmmF64};

#[inline]
pub fn available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512dq")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512vpopcntdq")
            && std::arch::is_x86_feature_detected!("bmi2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// u64 words of the planes of SNP `i`: [nz_blk0(8), neg_blk0(8), nz_blk1(8), ...].
#[inline]
fn planes(geno: &GenotypeMatrix, i: usize) -> &[u64] {
    let words = geno.tern_w * 16;
    let p = geno.tern.as_ptr() as *const u64;
    unsafe { std::slice::from_raw_parts(p.add(i * words), words) }
}

/// Σ_{k in M} g_jk computed from j's planes: #(g=1) + 2 #(g=2) over the missing set M of SNP i.
#[inline]
fn masked_gsum(geno: &GenotypeMatrix, miss_bits: &[u64], j: usize) -> u32 {
    let pj = planes(geno, j);
    let mut s = 0u32;
    for (q, &m) in miss_bits.iter().enumerate() {
        if m == 0 {
            continue;
        }
        let blk = q >> 3;
        let w = q & 7;
        let nz = pj[blk * 16 + w];
        let neg = pj[blk * 16 + 8 + w];
        s += (m & !nz).count_ones() + 2 * (m & nz & !neg).count_ones();
    }
    s
}

/// Exact sparse 3-term mean-imputation correction (same integers/order as the u8 path).
#[inline]
pub fn miss_correction_pair_tern(geno: &GenotypeMatrix, i: usize, j: usize) -> f64 {
    let bi = geno.snp_miss_bitset(i);
    let bj = geno.snp_miss_bitset(j);
    if bi.is_none() && bj.is_none() {
        return 0.0;
    }
    let mut corr = 0.0f64;
    if let Some(bi) = bi {
        corr += geno.avg[i] * (masked_gsum(geno, bi, j) as f64);
    }
    if let Some(bj) = bj {
        corr += geno.avg[j] * (masked_gsum(geno, bj, i) as f64);
    }
    if let (Some(bi), Some(bj)) = (bi, bj) {
        let mut inter = 0u32;
        for w in 0..geno.miss_n_words {
            inter += (bi[w] & bj[w]).count_ones();
        }
        corr += geno.avg[i] * geno.avg[j] * (inter as f64);
    }
    corr
}

/// Build the planes of one SNP from its PLINK 2-bit bytes (all individuals kept).
/// PLINK codes: 00 -> g=0, 01 -> missing (g=0), 10 -> g=1, 11 -> g=2.
/// nz = bit0 | !bit1 ; neg = !bit1.
pub fn build_planes_all(snp_bytes: &[u8], n: usize, dst: &mut [u64]) {
    let tern_w = (n + 511) / 512;
    debug_assert!(dst.len() >= tern_w * 16);
    for q in 0..tern_w * 8 {
        // individuals [64q, 64q+64): bed bytes [16q, 16q+16)
        let mut lo = 0u64;
        let mut hi = 0u64;
        for half in 0..2 {
            let byte0 = 16 * q + 8 * half;
            let mut w = 0u64;
            for k in 0..8 {
                let bi = byte0 + k;
                if bi < snp_bytes.len() {
                    w |= (snp_bytes[bi] as u64) << (8 * k);
                }
            }
            let (l, h) = unzip_bits(w);
            lo |= l << (32 * half);
            hi |= h << (32 * half);
        }
        let start = 64 * q;
        let valid = if start >= n {
            0u64
        } else if n - start >= 64 {
            u64::MAX
        } else {
            (1u64 << (n - start)) - 1
        };
        let blk = q >> 3;
        let w = q & 7;
        dst[blk * 16 + w] = (lo | !hi) & valid;
        dst[blk * 16 + 8 + w] = (!hi) & valid;
    }
}

/// Split interleaved 2-bit codes of a u64 (32 genotypes) into (bit0s, bit1s) as 32-bit values.
#[inline]
fn unzip_bits(w: u64) -> (u64, u64) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("bmi2") {
            unsafe {
                return (
                    std::arch::x86_64::_pext_u64(w, 0x5555_5555_5555_5555),
                    std::arch::x86_64::_pext_u64(w, 0xAAAA_AAAA_AAAA_AAAA),
                );
            }
        }
    }
    let mut lo = 0u64;
    let mut hi = 0u64;
    for k in 0..32 {
        lo |= ((w >> (2 * k)) & 1) << k;
        hi |= ((w >> (2 * k + 1)) & 1) << k;
    }
    (lo, hi)
}

/// Build planes for a subset of individuals (`--keep`).
pub fn build_planes_subset(snp_bytes: &[u8], keep: &[usize], dst: &mut [u64]) {
    for v in dst.iter_mut() {
        *v = 0;
    }
    for (k, &idx) in keep.iter().enumerate() {
        let code = (snp_bytes[idx >> 2] >> (2 * (idx & 3))) & 3;
        let blk = k >> 9;
        let w = (k >> 6) & 7;
        let bit = 1u64 << (k & 63);
        let b0 = code & 1;
        let b1 = (code >> 1) & 1;
        if b0 == 1 || b1 == 0 {
            dst[blk * 16 + w] |= bit;
        }
        if b1 == 0 {
            dst[blk * 16 + 8 + w] |= bit;
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx512 {
    use super::*;
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn pair_lanes(nz_a: __m512i, ng_a: __m512i, nz_b: __m512i, ng_b: __m512i) -> __m512i {
        let both = _mm512_and_si512(nz_a, nz_b);
        let diff = _mm512_ternarylogic_epi64::<0x60>(both, ng_a, ng_b); // both & (ng_a ^ ng_b)
        let p = _mm512_popcnt_epi64(both);
        let q = _mm512_popcnt_epi64(diff);
        _mm512_sub_epi64(p, _mm512_add_epi64(q, q))
    }

    /// Incremental 8-pair dot + horizontal sum (lane r = dot of A row r with B); peak ~4 temps.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn dot8(
        nz0: __m512i, ng0: __m512i, nz1: __m512i, ng1: __m512i, nz2: __m512i, ng2: __m512i,
        nz3: __m512i, ng3: __m512i, nz4: __m512i, ng4: __m512i, nz5: __m512i, ng5: __m512i,
        nz6: __m512i, ng6: __m512i, nz7: __m512i, ng7: __m512i, nzb: __m512i, ngb: __m512i,
    ) -> __m512i {
        let d0 = pair_lanes(nz0, ng0, nzb, ngb);
        let d1 = pair_lanes(nz1, ng1, nzb, ngb);
        let t0 = _mm512_add_epi64(_mm512_unpacklo_epi64(d0, d1), _mm512_unpackhi_epi64(d0, d1));
        let d2 = pair_lanes(nz2, ng2, nzb, ngb);
        let d3 = pair_lanes(nz3, ng3, nzb, ngb);
        let t1 = _mm512_add_epi64(_mm512_unpacklo_epi64(d2, d3), _mm512_unpackhi_epi64(d2, d3));
        let u0 = _mm512_add_epi64(_mm512_shuffle_i64x2::<0x88>(t0, t1), _mm512_shuffle_i64x2::<0xDD>(t0, t1));
        let d4 = pair_lanes(nz4, ng4, nzb, ngb);
        let d5 = pair_lanes(nz5, ng5, nzb, ngb);
        let t2 = _mm512_add_epi64(_mm512_unpacklo_epi64(d4, d5), _mm512_unpackhi_epi64(d4, d5));
        let d6 = pair_lanes(nz6, ng6, nzb, ngb);
        let d7 = pair_lanes(nz7, ng7, nzb, ngb);
        let t3 = _mm512_add_epi64(_mm512_unpacklo_epi64(d6, d7), _mm512_unpackhi_epi64(d6, d7));
        let u1 = _mm512_add_epi64(_mm512_shuffle_i64x2::<0x88>(t2, t3), _mm512_shuffle_i64x2::<0xDD>(t2, t3));
        _mm512_add_epi64(_mm512_shuffle_i64x2::<0x88>(u0, u1), _mm512_shuffle_i64x2::<0xDD>(u0, u1))
    }

    /// Zero-spill leaf: 1 block (N <= 512), no missingness. A planes stay in 16 zmm.
    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vpopcntdq")]
    unsafe fn r2_cols_1blk_nomiss(
        planes: &[*const __m512i; 8],
        s_a: __m512d,
        c_a: __m512d,
        sadj_a: __m512i,
        mask: __mmask8,
        base: *const __m512i,
        gsum: *const i64,
        inv_std: *const f64,
        c_shift: *const f64,
        b0: usize,
        w: usize,
        out: *mut __m512d,
    ) {
        let p = planes;
        let nz0 = _mm512_load_si512(p[0]);
        let ng0 = _mm512_load_si512(p[0].add(1));
        let nz1 = _mm512_load_si512(p[1]);
        let ng1 = _mm512_load_si512(p[1].add(1));
        let nz2 = _mm512_load_si512(p[2]);
        let ng2 = _mm512_load_si512(p[2].add(1));
        let nz3 = _mm512_load_si512(p[3]);
        let ng3 = _mm512_load_si512(p[3].add(1));
        let nz4 = _mm512_load_si512(p[4]);
        let ng4 = _mm512_load_si512(p[4].add(1));
        let nz5 = _mm512_load_si512(p[5]);
        let ng5 = _mm512_load_si512(p[5].add(1));
        let nz6 = _mm512_load_si512(p[6]);
        let ng6 = _mm512_load_si512(p[6].add(1));
        let nz7 = _mm512_load_si512(p[7]);
        let ng7 = _mm512_load_si512(p[7].add(1));
        for jj in 0..w {
            let j = b0 + jj;
            let bp = base.add(j * 2);
            let hh = dot8(
                nz0, ng0, nz1, ng1, nz2, ng2, nz3, ng3, nz4, ng4, nz5, ng5, nz6, ng6, nz7, ng7,
                _mm512_load_si512(bp),
                _mm512_load_si512(bp.add(1)),
            );
            let dot = _mm512_add_epi64(_mm512_add_epi64(hh, sadj_a), _mm512_set1_epi64(*gsum.add(j)));
            let df = _mm512_cvtepi64_pd(dot);
            let r = _mm512_fmsub_pd(
                df,
                _mm512_mul_pd(s_a, _mm512_set1_pd(*inv_std.add(j))),
                _mm512_mul_pd(c_a, _mm512_set1_pd(*c_shift.add(j))),
            );
            _mm512_store_pd(out.add(jj) as *mut f64, _mm512_maskz_mul_pd(mask, r, r));
        }
    }

    /// lane r of result = horizontal sum of d[r].
    #[inline(always)]
    unsafe fn hsum8(d: &[__m512i; 8]) -> __m512i {
        let t0 = _mm512_add_epi64(_mm512_unpacklo_epi64(d[0], d[1]), _mm512_unpackhi_epi64(d[0], d[1]));
        let t1 = _mm512_add_epi64(_mm512_unpacklo_epi64(d[2], d[3]), _mm512_unpackhi_epi64(d[2], d[3]));
        let u0 = _mm512_add_epi64(_mm512_shuffle_i64x2::<0x88>(t0, t1), _mm512_shuffle_i64x2::<0xDD>(t0, t1));
        let t2 = _mm512_add_epi64(_mm512_unpacklo_epi64(d[4], d[5]), _mm512_unpackhi_epi64(d[4], d[5]));
        let t3 = _mm512_add_epi64(_mm512_unpacklo_epi64(d[6], d[7]), _mm512_unpackhi_epi64(d[6], d[7]));
        let u1 = _mm512_add_epi64(_mm512_shuffle_i64x2::<0x88>(t2, t3), _mm512_shuffle_i64x2::<0xDD>(t2, t3));
        _mm512_add_epi64(_mm512_shuffle_i64x2::<0x88>(u0, u1), _mm512_shuffle_i64x2::<0xDD>(u0, u1))
    }

    /// In-register 8x8 f64 transpose.
    #[inline(always)]
    pub unsafe fn transpose8(r: &[__m512d; 8]) -> [__m512d; 8] {
        let t0 = _mm512_unpacklo_pd(r[0], r[1]);
        let t1 = _mm512_unpackhi_pd(r[0], r[1]);
        let t2 = _mm512_unpacklo_pd(r[2], r[3]);
        let t3 = _mm512_unpackhi_pd(r[2], r[3]);
        let t4 = _mm512_unpacklo_pd(r[4], r[5]);
        let t5 = _mm512_unpackhi_pd(r[4], r[5]);
        let t6 = _mm512_unpacklo_pd(r[6], r[7]);
        let t7 = _mm512_unpackhi_pd(r[6], r[7]);
        let u0 = _mm512_shuffle_f64x2::<0x88>(t0, t2);
        let u1 = _mm512_shuffle_f64x2::<0x88>(t1, t3);
        let u2 = _mm512_shuffle_f64x2::<0xDD>(t0, t2);
        let u3 = _mm512_shuffle_f64x2::<0xDD>(t1, t3);
        let u4 = _mm512_shuffle_f64x2::<0x88>(t4, t6);
        let u5 = _mm512_shuffle_f64x2::<0x88>(t5, t7);
        let u6 = _mm512_shuffle_f64x2::<0xDD>(t4, t6);
        let u7 = _mm512_shuffle_f64x2::<0xDD>(t5, t7);
        [
            _mm512_shuffle_f64x2::<0x88>(u0, u4),
            _mm512_shuffle_f64x2::<0x88>(u1, u5),
            _mm512_shuffle_f64x2::<0x88>(u2, u6),
            _mm512_shuffle_f64x2::<0x88>(u3, u7),
            _mm512_shuffle_f64x2::<0xDD>(u0, u4),
            _mm512_shuffle_f64x2::<0xDD>(u1, u5),
            _mm512_shuffle_f64x2::<0xDD>(u2, u6),
            _mm512_shuffle_f64x2::<0xDD>(u3, u7),
        ]
    }

    /// Per-8-row-block constants (lanes = rows; invalid rows zeroed and masked).
    pub struct RowBlock {
        pub row_ids: [usize; 8],
        pub valid: usize,
        pub mask: __mmask8,
        s_a: __m512d,
        c_a: __m512d,
        sadj_a: __m512i,
        planes: [*const __m512i; 8],
    }

    #[inline(always)]
    pub unsafe fn row_block(geno: &GenotypeMatrix, a0: usize, valid: usize) -> RowBlock {
        let mut s = [0.0f64; 8];
        let mut c = [0.0f64; 8];
        let mut sa = [0i64; 8];
        let mut row_ids = [a0; 8];
        let words = geno.tern_w * 2; // zmm per SNP
        let base = geno.tern.as_ptr() as *const __m512i;
        let mut planes = [base.add(a0 * words); 8];
        for r in 0..valid {
            let id = a0 + r;
            row_ids[r] = id;
            s[r] = *geno.inv_n_std.get_unchecked(id);
            c[r] = *geno.c_shift.get_unchecked(id);
            sa[r] = *geno.sadj.get_unchecked(id);
            planes[r] = base.add(id * words);
        }
        RowBlock {
            row_ids,
            valid,
            mask: if valid >= 8 { 0xFF } else { ((1u16 << valid) - 1) as u8 },
            s_a: _mm512_loadu_pd(s.as_ptr()),
            c_a: _mm512_loadu_pd(c.as_ptr()),
            sadj_a: _mm512_loadu_si512(sa.as_ptr() as *const _),
            planes,
        }
    }

    #[inline(always)]
    pub unsafe fn row_block_indexed(geno: &GenotypeMatrix, ids: &[usize]) -> RowBlock {
        let valid = ids.len().min(8);
        let first = ids[0];
        let mut s = [0.0f64; 8];
        let mut c = [0.0f64; 8];
        let mut sa = [0i64; 8];
        let mut row_ids = [first; 8];
        let words = geno.tern_w * 2;
        let base = geno.tern.as_ptr() as *const __m512i;
        let mut planes = [base.add(first * words); 8];
        for r in 0..valid {
            let id = ids[r];
            row_ids[r] = id;
            s[r] = *geno.inv_n_std.get_unchecked(id);
            c[r] = *geno.c_shift.get_unchecked(id);
            sa[r] = *geno.sadj.get_unchecked(id);
            planes[r] = base.add(id * words);
        }
        RowBlock {
            row_ids,
            valid,
            mask: if valid >= 8 { 0xFF } else { ((1u16 << valid) - 1) as u8 },
            s_a: _mm512_loadu_pd(s.as_ptr()),
            c_a: _mm512_loadu_pd(c.as_ptr()),
            sadj_a: _mm512_loadu_si512(sa.as_ptr() as *const _),
            planes,
        }
    }

    /// r² for the 8 rows of `rb` against columns [b0, b0+w) -> out[jj] (lanes = rows).
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vpopcntdq")]
    pub unsafe fn r2_cols(
        geno: &GenotypeMatrix,
        rb: &RowBlock,
        b0: usize,
        w: usize,
        has_miss: bool,
        out: &mut [__m512d],
    ) {
        let tw = geno.tern_w;
        let words = tw * 2;
        let base = geno.tern.as_ptr() as *const __m512i;
        let gsum = geno.gsum.as_ptr();
        let inv_std = geno.inv_std.as_ptr();
        let c_shift = geno.c_shift.as_ptr();
        if tw == 1 && !has_miss {
            r2_cols_1blk_nomiss(
                &rb.planes, rb.s_a, rb.c_a, rb.sadj_a, rb.mask, base, gsum, inv_std, c_shift, b0, w,
                out.as_mut_ptr(),
            );
        } else if tw == 1 {
            let p = &rb.planes;
            let nz0 = _mm512_load_si512(p[0]);
            let ng0 = _mm512_load_si512(p[0].add(1));
            let nz1 = _mm512_load_si512(p[1]);
            let ng1 = _mm512_load_si512(p[1].add(1));
            let nz2 = _mm512_load_si512(p[2]);
            let ng2 = _mm512_load_si512(p[2].add(1));
            let nz3 = _mm512_load_si512(p[3]);
            let ng3 = _mm512_load_si512(p[3].add(1));
            let nz4 = _mm512_load_si512(p[4]);
            let ng4 = _mm512_load_si512(p[4].add(1));
            let nz5 = _mm512_load_si512(p[5]);
            let ng5 = _mm512_load_si512(p[5].add(1));
            let nz6 = _mm512_load_si512(p[6]);
            let ng6 = _mm512_load_si512(p[6].add(1));
            let nz7 = _mm512_load_si512(p[7]);
            let ng7 = _mm512_load_si512(p[7].add(1));
            for jj in 0..w {
                let j = b0 + jj;
                let bp = base.add(j * 2);
                let nzb = _mm512_load_si512(bp);
                let ngb = _mm512_load_si512(bp.add(1));
                let d = [
                    pair_lanes(nz0, ng0, nzb, ngb),
                    pair_lanes(nz1, ng1, nzb, ngb),
                    pair_lanes(nz2, ng2, nzb, ngb),
                    pair_lanes(nz3, ng3, nzb, ngb),
                    pair_lanes(nz4, ng4, nzb, ngb),
                    pair_lanes(nz5, ng5, nzb, ngb),
                    pair_lanes(nz6, ng6, nzb, ngb),
                    pair_lanes(nz7, ng7, nzb, ngb),
                ];
                let hh = hsum8(&d);
                let dot = _mm512_add_epi64(_mm512_add_epi64(hh, rb.sadj_a), _mm512_set1_epi64(*gsum.add(j)));
                let mut df = _mm512_cvtepi64_pd(dot);
                if has_miss {
                    let mut mc = [0.0f64; 8];
                    for r in 0..rb.valid {
                        mc[r] = miss_correction_pair_tern(geno, rb.row_ids[r], j);
                    }
                    df = _mm512_add_pd(df, _mm512_loadu_pd(mc.as_ptr()));
                }
                let r = _mm512_fmsub_pd(
                    df,
                    _mm512_mul_pd(rb.s_a, _mm512_set1_pd(*inv_std.add(j))),
                    _mm512_mul_pd(rb.c_a, _mm512_set1_pd(*c_shift.add(j))),
                );
                *out.get_unchecked_mut(jj) = _mm512_maskz_mul_pd(rb.mask, r, r);
            }
        } else {
            for jj in 0..w {
                let j = b0 + jj;
                let bp = base.add(j * words);
                let mut acc = [_mm512_setzero_si512(); 8];
                for blk in 0..tw {
                    let nzb = _mm512_load_si512(bp.add(2 * blk));
                    let ngb = _mm512_load_si512(bp.add(2 * blk + 1));
                    for r in 0..8 {
                        let pa = rb.planes[r].add(2 * blk);
                        acc[r] = _mm512_add_epi64(
                            acc[r],
                            pair_lanes(_mm512_load_si512(pa), _mm512_load_si512(pa.add(1)), nzb, ngb),
                        );
                    }
                }
                let hh = hsum8(&acc);
                let dot = _mm512_add_epi64(_mm512_add_epi64(hh, rb.sadj_a), _mm512_set1_epi64(*gsum.add(j)));
                let mut df = _mm512_cvtepi64_pd(dot);
                if has_miss {
                    let mut mc = [0.0f64; 8];
                    for r in 0..rb.valid {
                        mc[r] = miss_correction_pair_tern(geno, rb.row_ids[r], j);
                    }
                    df = _mm512_add_pd(df, _mm512_loadu_pd(mc.as_ptr()));
                }
                let r = _mm512_fmsub_pd(
                    df,
                    _mm512_mul_pd(rb.s_a, _mm512_set1_pd(*inv_std.add(j))),
                    _mm512_mul_pd(rb.c_a, _mm512_set1_pd(*c_shift.add(j))),
                );
                *out.get_unchecked_mut(jj) = _mm512_maskz_mul_pd(rb.mask, r, r);
            }
        }
    }

    /// Unannotated rectangle: Σ_j r² into A rows (and Σ_i r² into B columns if UPDATE_B).
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vpopcntdq")]
    pub unsafe fn rect_unannot<const UPDATE_B: bool>(
        geno: &GenotypeMatrix,
        a_start: usize,
        a_end: usize,
        b_start: usize,
        b_end: usize,
        shared: &SharedCorSum,
        scratch: &mut WorkerScratch,
    ) {
        let rows = a_end - a_start;
        let cols = b_end - b_start;
        if rows == 0 || cols == 0 {
            return;
        }
        let has_miss = geno.range_has_miss(a_start, a_end) || geno.range_has_miss(b_start, b_end);
        if scratch.s_a_unannot.len() < rows + 8 {
            scratch.s_a_unannot.resize(rows + 8, 0.0);
        }
        if UPDATE_B {
            if scratch.prefix.len() < cols {
                scratch.prefix.resize(cols, ZmmF64([0.0; 8]));
            }
            for v in &mut scratch.prefix[..cols] {
                v.0 = [0.0; 8];
            }
        }
        const CH: usize = 64;
        let mut out = [_mm512_setzero_pd(); CH];
        let col_acc = scratch.prefix.as_mut_ptr() as *mut f64;
        let mut ai = 0usize;
        while ai < rows {
            let valid = (rows - ai).min(8);
            let rb = row_block(geno, a_start + ai, valid);
            let mut row_acc = _mm512_setzero_pd();
            let mut bj = 0usize;
            while bj < cols {
                let w = (cols - bj).min(CH);
                r2_cols(geno, &rb, b_start + bj, w, has_miss, &mut out[..w]);
                for jj in 0..w {
                    let v = out[jj];
                    row_acc = _mm512_add_pd(row_acc, v);
                    if UPDATE_B {
                        let p = col_acc.add((bj + jj) * 8);
                        _mm512_store_pd(p, _mm512_add_pd(_mm512_load_pd(p), v));
                    }
                }
                bj += w;
            }
            _mm512_storeu_pd(scratch.s_a_unannot.as_mut_ptr().add(ai), row_acc);
            ai += valid;
        }
        shared.add_unannot(a_start, &scratch.s_a_unannot[..rows]);
        if UPDATE_B {
            if scratch.s_b_unannot.len() < cols {
                scratch.s_b_unannot.resize(cols, 0.0);
            }
            for j in 0..cols {
                scratch.s_b_unannot[j] = _mm512_reduce_add_pd(_mm512_load_pd(col_acc.add(j * 8)));
            }
            shared.add_unannot(b_start, &scratch.s_b_unannot[..cols]);
        }
    }

    /// Binary-stratified rectangle with prefix-sum + annotation bit-flip accumulation
    /// (see vnni::process_rect_bin_flip for the identity). A-stationary 8-row blocks; side A
    /// accumulates directly on row-lane vectors, side B after 8x8 transposes.
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vpopcntdq")]
    pub unsafe fn rect_bin_flip<const UPDATE_B: bool>(
        geno: &GenotypeMatrix,
        plan: &BinaryAnnotPlan,
        a_start: usize,
        a_end: usize,
        b_start: usize,
        b_end: usize,
        shared: &SharedCorSum,
        scratch: &mut WorkerScratch,
    ) {
        let rows = a_end - a_start;
        let cols = b_end - b_start;
        if rows == 0 || cols == 0 {
            return;
        }
        let n_slots = plan.n_annot;
        let masks = plan.raw_masks.as_ptr();
        let xn = plan.xor_next.as_ptr();
        let has_miss = geno.range_has_miss(a_start, a_end) || geno.range_has_miss(b_start, b_end);

        let mut b_union = 0u64;
        for j in b_start..b_end {
            b_union |= *masks.add(j);
        }
        let mut a_union = 0u64;
        if UPDATE_B {
            for i in a_start..a_end {
                a_union |= *masks.add(i);
            }
        }
        if b_union == 0 && a_union == 0 {
            return;
        }
        let mut touched_a = [0usize; 64];
        let mut n_ta = 0usize;
        let mut bits = b_union;
        while bits != 0 {
            touched_a[n_ta] = bits.trailing_zeros() as usize;
            n_ta += 1;
            bits &= bits - 1;
        }
        let mut touched_b = [0usize; 64];
        let mut n_tb = 0usize;
        let mut bits = a_union;
        while bits != 0 {
            touched_b[n_tb] = bits.trailing_zeros() as usize;
            n_tb += 1;
            bits &= bits - 1;
        }

        const NB: usize = 48; // columns per side-B strip (6 vectors)
        let n_strips = (cols + NB - 1) / NB;
        if UPDATE_B && a_union != 0 {
            let need_sb = n_strips * n_slots * 6;
            if scratch.s_b_soa.len() < need_sb {
                scratch.s_b_soa.resize(need_sb, ZmmF64([0.0; 8]));
            }
            for s in 0..n_strips {
                for &c in &touched_b[..n_tb] {
                    let base = (s * n_slots + c) * 6;
                    for g in 0..6 {
                        scratch.s_b_soa.get_unchecked_mut(base + g).0 = [0.0; 8];
                    }
                }
            }
            if scratch.prefix.len() < n_strips * 6 {
                scratch.prefix.resize(n_strips * 6, ZmmF64([0.0; 8]));
            }
            for v in &mut scratch.prefix[..n_strips * 6] {
                v.0 = [0.0; 8];
            }
        }
        const MC_BLKS: usize = 16;
        let need_sa = MC_BLKS * n_slots;
        if scratch.s_a_blocks.len() < need_sa {
            scratch.s_a_blocks.resize(need_sa, ZmmF64([0.0; 8]));
        }
        let do_b = UPDATE_B && a_union != 0;
        let do_a = b_union != 0;
        let a_last = a_end - 1;
        let b_last = b_end - 1;
        let pb_base = scratch.prefix.as_mut_ptr() as *mut f64;
        let sb_base = scratch.s_b_soa.as_mut_ptr() as *mut f64;
        let sa_base = scratch.s_a_blocks.as_mut_ptr() as *mut f64;

        let mut out = [_mm512_setzero_pd(); NB];
        let mut ai = 0usize;
        let mut blk_start = 0usize; // first row (relative) of the current MC batch
        let mut sub = 0usize;
        while ai < rows {
            let valid = (rows - ai).min(8);
            let rb = row_block(geno, a_start + ai, valid);
            let sa_ptr = sa_base.add(sub * n_slots * 8);
            if do_a {
                for &c in &touched_a[..n_ta] {
                    _mm512_store_pd(sa_ptr.add(c * 8), _mm512_setzero_pd());
                }
            }
            let mut pa = _mm512_setzero_pd();
            for s in 0..n_strips {
                let bj = s * NB;
                let w = (cols - bj).min(NB);
                let b_cur = b_start + bj;
                r2_cols(geno, &rb, b_cur, w, has_miss, &mut out[..w]);
                for jj in w..NB {
                    out[jj] = _mm512_setzero_pd();
                }
                // Side A: running prefix over columns j (lanes = rows).
                if do_a {
                    for jj in 0..w {
                        pa = _mm512_add_pd(pa, out[jj]);
                        let j = b_cur + jj;
                        if j < b_last {
                            let x = *xn.add(j);
                            if x != 0 {
                                let nxt = *masks.add(j + 1);
                                let mut on = x & nxt;
                                let mut off = x & !nxt;
                                while on != 0 {
                                    let c = on.trailing_zeros() as usize;
                                    on &= on - 1;
                                    let p = sa_ptr.add(c * 8);
                                    _mm512_store_pd(p, _mm512_sub_pd(_mm512_load_pd(p), pa));
                                }
                                while off != 0 {
                                    let c = off.trailing_zeros() as usize;
                                    off &= off - 1;
                                    let p = sa_ptr.add(c * 8);
                                    _mm512_store_pd(p, _mm512_add_pd(_mm512_load_pd(p), pa));
                                }
                            }
                        }
                    }
                }
                // Side B: transpose to row vectors (lanes = columns), running prefix over rows.
                if do_b {
                    let n_g = (w + 7) / 8;
                    let mut rg = [[_mm512_setzero_pd(); 8]; 6];
                    for g in 0..n_g {
                        let blk: &[__m512d; 8] = &*(out.as_ptr().add(g * 8) as *const [__m512d; 8]);
                        rg[g] = transpose8(blk);
                    }
                    let pb_ptr = pb_base.add(s * 48);
                    let sb_strip = sb_base.add(s * n_slots * 48);
                    let mut pb = [_mm512_setzero_pd(); 6];
                    for g in 0..n_g {
                        pb[g] = _mm512_load_pd(pb_ptr.add(g * 8));
                    }
                    for r in 0..valid {
                        for g in 0..6 {
                            if g < n_g {
                                pb[g] = _mm512_add_pd(pb[g], rg[g][r]);
                            }
                        }
                        let i = a_start + ai + r;
                        if i < a_last {
                            let x = *xn.add(i);
                            if x != 0 {
                                let nxt = *masks.add(i + 1);
                                let mut on = x & nxt;
                                let mut off = x & !nxt;
                                while on != 0 {
                                    let c = on.trailing_zeros() as usize;
                                    on &= on - 1;
                                    let dst = sb_strip.add(c * 48);
                                    for g in 0..n_g {
                                        let p = dst.add(g * 8);
                                        _mm512_store_pd(p, _mm512_sub_pd(_mm512_load_pd(p), pb[g]));
                                    }
                                }
                                while off != 0 {
                                    let c = off.trailing_zeros() as usize;
                                    off &= off - 1;
                                    let dst = sb_strip.add(c * 48);
                                    for g in 0..n_g {
                                        let p = dst.add(g * 8);
                                        _mm512_store_pd(p, _mm512_add_pd(_mm512_load_pd(p), pb[g]));
                                    }
                                }
                            }
                        }
                    }
                    for g in 0..n_g {
                        _mm512_store_pd(pb_ptr.add(g * 8), pb[g]);
                    }
                }
            }
            // Finalize side A for this row block: + P_last for bits of mask(b_last).
            if do_a {
                let mut bits = *masks.add(b_last);
                while bits != 0 {
                    let c = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let p = sa_ptr.add(c * 8);
                    _mm512_store_pd(p, _mm512_add_pd(_mm512_load_pd(p), pa));
                }
            }
            ai += valid;
            sub += 1;
            if sub == MC_BLKS || ai >= rows {
                if do_a {
                    shared.add_soa_batch(
                        a_start + blk_start,
                        ai - blk_start,
                        n_slots,
                        &scratch.s_a_blocks,
                        &touched_a[..n_ta],
                    );
                }
                blk_start = ai;
                sub = 0;
            }
        }

        if do_b {
            let mut bits = *masks.add(a_last);
            while bits != 0 {
                let c = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                for s in 0..n_strips {
                    let sb_strip = sb_base.add(s * n_slots * 48);
                    let pb_ptr = pb_base.add(s * 48);
                    for g in 0..6 {
                        let p = sb_strip.add(c * 48 + g * 8);
                        _mm512_store_pd(p, _mm512_add_pd(_mm512_load_pd(p), _mm512_load_pd(pb_ptr.add(g * 8))));
                    }
                }
            }
            shared.add_soa_b_48(b_start, cols, n_slots, &scratch.s_b_soa, &touched_b[..n_tb]);
        }
    }

    /// One-sided sparse-target unannotated kernel: computes exact `Σ_{j in [lo[id], hi[id])} r²(id, j)`
    /// for up to 8 target SNPs `ids` directly into `out_scores[0..ids.len()]`.
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vpopcntdq")]
    pub unsafe fn printed_block_unannot(
        geno: &GenotypeMatrix,
        ids: &[usize],
        lo: &[u32],
        hi: &[u32],
        out_scores: &mut [f64],
    ) {
        let valid = ids.len();
        if valid == 0 {
            return;
        }
        let mut row_lo = [0usize; 8];
        let mut row_hi = [0usize; 8];
        let mut j_min = usize::MAX;
        let mut j_max = 0usize;
        let mut j_com_lo = 0usize;
        let mut j_com_hi = usize::MAX;
        for r in 0..valid {
            let l = lo[ids[r]] as usize;
            let h = hi[ids[r]] as usize;
            row_lo[r] = l;
            row_hi[r] = h;
            j_min = j_min.min(l);
            j_max = j_max.max(h);
            j_com_lo = j_com_lo.max(l);
            j_com_hi = j_com_hi.min(h);
        }
        if j_min >= j_max {
            out_scores[..valid].fill(0.0);
            return;
        }
        let mut has_miss = geno.range_has_miss(j_min, j_max);
        if !has_miss && geno.has_any_miss {
            for &id in ids {
                if geno.snp_miss_bitset(id).is_some() {
                    has_miss = true;
                    break;
                }
            }
        }
        let rb = row_block_indexed(geno, ids);
        let mut acc = _mm512_setzero_pd();
        const CH: usize = 64;
        let mut out = [_mm512_setzero_pd(); CH];
        let mut b_cur = j_min;
        while b_cur < j_max {
            let w = (j_max - b_cur).min(CH);
            r2_cols(geno, &rb, b_cur, w, has_miss, &mut out[..w]);
            if b_cur >= j_com_lo && b_cur + w <= j_com_hi {
                for jj in 0..w {
                    acc = _mm512_add_pd(acc, out[jj]);
                }
            } else {
                for jj in 0..w {
                    let j = b_cur + jj;
                    let mut m: u8 = 0;
                    for r in 0..valid {
                        if j >= row_lo[r] && j < row_hi[r] {
                            m |= 1u8 << r;
                        }
                    }
                    acc = _mm512_add_pd(acc, _mm512_maskz_mov_pd(m, out[jj]));
                }
            }
            b_cur += w;
        }
        let mut tmp = [0.0f64; 8];
        _mm512_storeu_pd(tmp.as_mut_ptr(), acc);
        out_scores[..valid].copy_from_slice(&tmp[..valid]);
    }

    /// One-sided sparse-target binary bit-flip kernel: computes exact
    /// `Σ_{j in [lo[id], hi[id])} r²(id, j) * A[j, c]` for up to 8 target SNPs `ids` directly into
    /// `out_rows` (row-major `valid x n_annot`). Supports both single-word (`n_annot <= 64`) and
    /// multi-word (`n_annot > 64`) binary annotations with zero `SharedCorSum` / transpose overhead!
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vpopcntdq")]
    pub unsafe fn printed_block_bin_flip(
        geno: &GenotypeMatrix,
        plan: &BinaryAnnotPlan,
        ids: &[usize],
        lo: &[u32],
        hi: &[u32],
        out_rows: &mut [f64],
        scratch: &mut WorkerScratch,
    ) {
        let valid = ids.len();
        if valid == 0 {
            return;
        }
        let n_annot = plan.n_annot;
        let n_words = plan.n_words;
        let m = plan.m;

        let mut row_lo = [0usize; 8];
        let mut row_hi = [0usize; 8];
        let mut j_min = usize::MAX;
        let mut j_max = 0usize;
        let mut j_com_lo = 0usize;
        let mut j_com_hi = usize::MAX;
        for r in 0..valid {
            let l = lo[ids[r]] as usize;
            let h = hi[ids[r]] as usize;
            row_lo[r] = l;
            row_hi[r] = h;
            j_min = j_min.min(l);
            j_max = j_max.max(h);
            j_com_lo = j_com_lo.max(l);
            j_com_hi = j_com_hi.min(h);
        }
        if j_min >= j_max {
            out_rows[..valid * n_annot].fill(0.0);
            return;
        }

        let mut has_miss = geno.range_has_miss(j_min, j_max);
        if !has_miss && geno.has_any_miss {
            for &id in ids {
                if geno.snp_miss_bitset(id).is_some() {
                    has_miss = true;
                    break;
                }
            }
        }

        if scratch.s_a_blocks.len() < n_annot {
            scratch.s_a_blocks.resize(n_annot, ZmmF64([0.0; 8]));
        }
        let sa_ptr = scratch.s_a_blocks.as_mut_ptr() as *mut f64;
        for c in 0..n_annot {
            _mm512_store_pd(sa_ptr.add(c * 8), _mm512_setzero_pd());
        }

        let rb = row_block_indexed(geno, ids);
        let j_last = j_max - 1;
        let masks_base = plan.raw_masks.as_ptr();
        let xn_base = plan.xor_next.as_ptr();

        const CH: usize = 64;
        let mut out = [_mm512_setzero_pd(); CH];
        let mut pa = _mm512_setzero_pd();
        let mut b_cur = j_min;

        if n_words == 1 {
            while b_cur < j_max {
                let w = (j_max - b_cur).min(CH);
                r2_cols(geno, &rb, b_cur, w, has_miss, &mut out[..w]);
                let all_common = b_cur >= j_com_lo && b_cur + w <= j_com_hi;
                if all_common {
                    for jj in 0..w {
                        pa = _mm512_add_pd(pa, out[jj]);
                        let j = b_cur + jj;
                        if j < j_last {
                            let x = *xn_base.add(j);
                            if x != 0 {
                                let nxt = *masks_base.add(j + 1);
                                let mut on = x & nxt;
                                let mut off = x & !nxt;
                                while on != 0 {
                                    let c = on.trailing_zeros() as usize;
                                    on &= on - 1;
                                    let p = sa_ptr.add(c * 8);
                                    _mm512_store_pd(p, _mm512_sub_pd(_mm512_load_pd(p), pa));
                                }
                                while off != 0 {
                                    let c = off.trailing_zeros() as usize;
                                    off &= off - 1;
                                    let p = sa_ptr.add(c * 8);
                                    _mm512_store_pd(p, _mm512_add_pd(_mm512_load_pd(p), pa));
                                }
                            }
                        }
                    }
                } else {
                    for jj in 0..w {
                        let j = b_cur + jj;
                        let mut m_j: u8 = 0;
                        for r in 0..valid {
                            if j >= row_lo[r] && j < row_hi[r] {
                                m_j |= 1u8 << r;
                            }
                        }
                        pa = _mm512_add_pd(pa, _mm512_maskz_mov_pd(m_j, out[jj]));
                        if j < j_last {
                            let x = *xn_base.add(j);
                            if x != 0 {
                                let nxt = *masks_base.add(j + 1);
                                let mut on = x & nxt;
                                let mut off = x & !nxt;
                                while on != 0 {
                                    let c = on.trailing_zeros() as usize;
                                    on &= on - 1;
                                    let p = sa_ptr.add(c * 8);
                                    _mm512_store_pd(p, _mm512_sub_pd(_mm512_load_pd(p), pa));
                                }
                                while off != 0 {
                                    let c = off.trailing_zeros() as usize;
                                    off &= off - 1;
                                    let p = sa_ptr.add(c * 8);
                                    _mm512_store_pd(p, _mm512_add_pd(_mm512_load_pd(p), pa));
                                }
                            }
                        }
                    }
                }
                b_cur += w;
            }
            let mut bits = *masks_base.add(j_last);
            while bits != 0 {
                let c = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let p = sa_ptr.add(c * 8);
                _mm512_store_pd(p, _mm512_add_pd(_mm512_load_pd(p), pa));
            }
        } else {
            while b_cur < j_max {
                let w = (j_max - b_cur).min(CH);
                r2_cols(geno, &rb, b_cur, w, has_miss, &mut out[..w]);
                let all_common = b_cur >= j_com_lo && b_cur + w <= j_com_hi;
                for jj in 0..w {
                    let j = b_cur + jj;
                    let v = if all_common {
                        out[jj]
                    } else {
                        let mut m_j: u8 = 0;
                        for r in 0..valid {
                            if j >= row_lo[r] && j < row_hi[r] {
                                m_j |= 1u8 << r;
                            }
                        }
                        _mm512_maskz_mov_pd(m_j, out[jj])
                    };
                    pa = _mm512_add_pd(pa, v);
                    if j < j_last {
                        for wd in 0..n_words {
                            let x = *xn_base.add(wd * m + j);
                            if x != 0 {
                                let nxt = *masks_base.add(wd * m + j + 1);
                                let bc = wd * 64;
                                let mut on = x & nxt;
                                let mut off = x & !nxt;
                                while on != 0 {
                                    let c = bc + on.trailing_zeros() as usize;
                                    on &= on - 1;
                                    let p = sa_ptr.add(c * 8);
                                    _mm512_store_pd(p, _mm512_sub_pd(_mm512_load_pd(p), pa));
                                }
                                while off != 0 {
                                    let c = bc + off.trailing_zeros() as usize;
                                    off &= off - 1;
                                    let p = sa_ptr.add(c * 8);
                                    _mm512_store_pd(p, _mm512_add_pd(_mm512_load_pd(p), pa));
                                }
                            }
                        }
                    }
                }
                b_cur += w;
            }
            for wd in 0..n_words {
                let mut bits = *masks_base.add(wd * m + j_last);
                let bc = wd * 64;
                while bits != 0 {
                    let c = bc + bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let p = sa_ptr.add(c * 8);
                    _mm512_store_pd(p, _mm512_add_pd(_mm512_load_pd(p), pa));
                }
            }
        }

        // Write valid rows out directly (sa_ptr[c*8 + r] -> out_rows[r*n_annot + c]).
        for r in 0..valid {
            let dst = out_rows.as_mut_ptr().add(r * n_annot);
            for c in 0..n_annot {
                *dst.add(c) = *sa_ptr.add(c * 8 + r);
            }
        }
    }

    /// Multi-word (`n_annot > 64`) binary-stratified rectangle with bit-flip accumulation.
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vpopcntdq")]
    pub unsafe fn rect_bin_flip_multi<const UPDATE_B: bool>(
        geno: &GenotypeMatrix,
        plan: &BinaryAnnotPlan,
        a_start: usize,
        a_end: usize,
        b_start: usize,
        b_end: usize,
        shared: &SharedCorSum,
        scratch: &mut WorkerScratch,
    ) {
        let rows = a_end - a_start;
        let cols = b_end - b_start;
        if rows == 0 || cols == 0 {
            return;
        }
        let n_slots = plan.n_annot;
        let n_words = plan.n_words;
        let m = plan.m;
        let masks_base = plan.raw_masks.as_ptr();
        let xn_base = plan.xor_next.as_ptr();
        let has_miss = geno.range_has_miss(a_start, a_end) || geno.range_has_miss(b_start, b_end);

        let mut touched_a: Vec<usize> = Vec::with_capacity(n_slots);
        for wd in 0..n_words {
            let mut u = 0u64;
            let mp = masks_base.add(wd * m);
            for j in b_start..b_end {
                u |= *mp.add(j);
            }
            let bc = wd * 64;
            while u != 0 {
                touched_a.push(bc + u.trailing_zeros() as usize);
                u &= u - 1;
            }
        }
        let mut touched_b: Vec<usize> = Vec::new();
        if UPDATE_B {
            touched_b.reserve(n_slots);
            for wd in 0..n_words {
                let mut u = 0u64;
                let mp = masks_base.add(wd * m);
                for i in a_start..a_end {
                    u |= *mp.add(i);
                }
                let bc = wd * 64;
                while u != 0 {
                    touched_b.push(bc + u.trailing_zeros() as usize);
                    u &= u - 1;
                }
            }
        }
        if touched_a.is_empty() && touched_b.is_empty() {
            return;
        }

        const NB: usize = 48;
        let n_strips = (cols + NB - 1) / NB;
        let do_b = UPDATE_B && !touched_b.is_empty();
        let do_a = !touched_a.is_empty();

        if do_b {
            let need_sb = n_strips * n_slots * 6;
            if scratch.s_b_soa.len() < need_sb {
                scratch.s_b_soa.resize(need_sb, ZmmF64([0.0; 8]));
            }
            for s in 0..n_strips {
                for &c in &touched_b {
                    let base = (s * n_slots + c) * 6;
                    for g in 0..6 {
                        scratch.s_b_soa.get_unchecked_mut(base + g).0 = [0.0; 8];
                    }
                }
            }
            if scratch.prefix.len() < n_strips * 6 {
                scratch.prefix.resize(n_strips * 6, ZmmF64([0.0; 8]));
            }
            for v in &mut scratch.prefix[..n_strips * 6] {
                v.0 = [0.0; 8];
            }
        }

        const MC_BLKS: usize = 16;
        let need_sa = MC_BLKS * n_slots;
        if scratch.s_a_blocks.len() < need_sa {
            scratch.s_a_blocks.resize(need_sa, ZmmF64([0.0; 8]));
        }
        let a_last = a_end - 1;
        let b_last = b_end - 1;
        let pb_base = scratch.prefix.as_mut_ptr() as *mut f64;
        let sb_base = scratch.s_b_soa.as_mut_ptr() as *mut f64;
        let sa_base = scratch.s_a_blocks.as_mut_ptr() as *mut f64;

        let mut out = [_mm512_setzero_pd(); NB];
        let mut ai = 0usize;
        let mut blk_start = 0usize;
        let mut sub = 0usize;
        while ai < rows {
            let valid = (rows - ai).min(8);
            let rb = row_block(geno, a_start + ai, valid);
            let sa_ptr = sa_base.add(sub * n_slots * 8);
            if do_a {
                for &c in &touched_a {
                    _mm512_store_pd(sa_ptr.add(c * 8), _mm512_setzero_pd());
                }
            }
            let mut pa = _mm512_setzero_pd();
            for s in 0..n_strips {
                let bj = s * NB;
                let w = (cols - bj).min(NB);
                let b_cur = b_start + bj;
                r2_cols(geno, &rb, b_cur, w, has_miss, &mut out[..w]);
                for jj in w..NB {
                    out[jj] = _mm512_setzero_pd();
                }
                if do_a {
                    for jj in 0..w {
                        pa = _mm512_add_pd(pa, out[jj]);
                        let j = b_cur + jj;
                        if j < b_last {
                            for wd in 0..n_words {
                                let x = *xn_base.add(wd * m + j);
                                if x != 0 {
                                    let nxt = *masks_base.add(wd * m + j + 1);
                                    let bc = wd * 64;
                                    let mut on = x & nxt;
                                    let mut off = x & !nxt;
                                    while on != 0 {
                                        let c = bc + on.trailing_zeros() as usize;
                                        on &= on - 1;
                                        let p = sa_ptr.add(c * 8);
                                        _mm512_store_pd(p, _mm512_sub_pd(_mm512_load_pd(p), pa));
                                    }
                                    while off != 0 {
                                        let c = bc + off.trailing_zeros() as usize;
                                        off &= off - 1;
                                        let p = sa_ptr.add(c * 8);
                                        _mm512_store_pd(p, _mm512_add_pd(_mm512_load_pd(p), pa));
                                    }
                                }
                            }
                        }
                    }
                }
                if do_b {
                    let n_g = (w + 7) / 8;
                    let mut rg = [[_mm512_setzero_pd(); 8]; 6];
                    for g in 0..n_g {
                        let blk: &[__m512d; 8] = &*(out.as_ptr().add(g * 8) as *const [__m512d; 8]);
                        rg[g] = transpose8(blk);
                    }
                    let pb_ptr = pb_base.add(s * 48);
                    let sb_strip = sb_base.add(s * n_slots * 48);
                    let mut pb = [_mm512_setzero_pd(); 6];
                    for g in 0..n_g {
                        pb[g] = _mm512_load_pd(pb_ptr.add(g * 8));
                    }
                    for r in 0..valid {
                        for g in 0..6 {
                            if g < n_g {
                                pb[g] = _mm512_add_pd(pb[g], rg[g][r]);
                            }
                        }
                        let i = a_start + ai + r;
                        if i < a_last {
                            for wd in 0..n_words {
                                let x = *xn_base.add(wd * m + i);
                                if x != 0 {
                                    let nxt = *masks_base.add(wd * m + i + 1);
                                    let bc = wd * 64;
                                    let mut on = x & nxt;
                                    let mut off = x & !nxt;
                                    while on != 0 {
                                        let c = bc + on.trailing_zeros() as usize;
                                        on &= on - 1;
                                        let dst = sb_strip.add(c * 48);
                                        for g in 0..n_g {
                                            let p = dst.add(g * 8);
                                            _mm512_store_pd(p, _mm512_sub_pd(_mm512_load_pd(p), pb[g]));
                                        }
                                    }
                                    while off != 0 {
                                        let c = bc + off.trailing_zeros() as usize;
                                        off &= off - 1;
                                        let dst = sb_strip.add(c * 48);
                                        for g in 0..n_g {
                                            let p = dst.add(g * 8);
                                            _mm512_store_pd(p, _mm512_add_pd(_mm512_load_pd(p), pb[g]));
                                        }
                                    }
                                }
                            }
                        }
                    }
                    for g in 0..n_g {
                        _mm512_store_pd(pb_ptr.add(g * 8), pb[g]);
                    }
                }
            }
            if do_a {
                for wd in 0..n_words {
                    let mut bits = *masks_base.add(wd * m + b_last);
                    let bc = wd * 64;
                    while bits != 0 {
                        let c = bc + bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        let p = sa_ptr.add(c * 8);
                        _mm512_store_pd(p, _mm512_add_pd(_mm512_load_pd(p), pa));
                    }
                }
            }
            ai += valid;
            sub += 1;
            if sub == MC_BLKS || ai >= rows {
                if do_a {
                    shared.add_soa_batch(
                        a_start + blk_start,
                        ai - blk_start,
                        n_slots,
                        &scratch.s_a_blocks,
                        &touched_a,
                    );
                }
                blk_start = ai;
                sub = 0;
            }
        }
        if do_b {
            for wd in 0..n_words {
                let mut bits = *masks_base.add(wd * m + a_last);
                let bc = wd * 64;
                while bits != 0 {
                    let c = bc + bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    for s in 0..n_strips {
                        let sb_strip = sb_base.add(s * n_slots * 48);
                        let pb_ptr = pb_base.add(s * 48);
                        for g in 0..6 {
                            let p = sb_strip.add(c * 48 + g * 8);
                            _mm512_store_pd(
                                p,
                                _mm512_add_pd(_mm512_load_pd(p), _mm512_load_pd(pb_ptr.add(g * 8))),
                            );
                        }
                    }
                }
            }
            shared.add_soa_b_48(b_start, cols, n_slots, &scratch.s_b_soa, &touched_b);
        }
    }

    /// Dense r² rectangle (row-major rows x cols) for the continuous-annotation fallback.
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vpopcntdq")]
    pub unsafe fn r2_matrix(geno: &GenotypeMatrix, a_start: usize, a_end: usize, b_start: usize, b_end: usize, r2_out: &mut [f64]) {
        let rows = a_end - a_start;
        let cols = b_end - b_start;
        let has_miss = geno.range_has_miss(a_start, a_end) || geno.range_has_miss(b_start, b_end);
        const CH: usize = 64;
        let mut out = [_mm512_setzero_pd(); CH];
        let mut ai = 0usize;
        while ai < rows {
            let valid = (rows - ai).min(8);
            let rb = row_block(geno, a_start + ai, valid);
            let mut bj = 0usize;
            while bj < cols {
                let w = (cols - bj).min(CH);
                r2_cols(geno, &rb, b_start + bj, w, has_miss, &mut out[..w]);
                for jj in 0..w {
                    let mut tmp = [0.0f64; 8];
                    _mm512_storeu_pd(tmp.as_mut_ptr(), out[jj]);
                    for r in 0..valid {
                        *r2_out.get_unchecked_mut((ai + r) * cols + bj + jj) = tmp[r];
                    }
                }
                bj += w;
            }
            ai += valid;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Dispatch wrappers (callers guarantee `available()`).
// ---------------------------------------------------------------------------------------------

#[inline]
pub fn rect_unannot<const UPDATE_B: bool>(
    geno: &GenotypeMatrix,
    a_start: usize,
    a_end: usize,
    b_start: usize,
    b_end: usize,
    shared: &SharedCorSum,
    scratch: &mut WorkerScratch,
) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        avx512::rect_unannot::<UPDATE_B>(geno, a_start, a_end, b_start, b_end, shared, scratch)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (geno, a_start, a_end, b_start, b_end, shared, scratch);
        unreachable!()
    }
}

/// Diagonal block exploiting symmetry in 48-SNP sub-blocks.
#[inline]
pub fn diag_unannot(geno: &GenotypeMatrix, b_start: usize, b_end: usize, shared: &SharedCorSum, scratch: &mut WorkerScratch) {
    const BLK: usize = 48;
    let mut bi = b_start;
    while bi < b_end {
        let be = (bi + BLK).min(b_end);
        rect_unannot::<false>(geno, bi, be, bi, be, shared, scratch);
        if be < b_end {
            rect_unannot::<true>(geno, bi, be, be, b_end, shared, scratch);
        }
        bi = be;
    }
}

#[inline]
pub fn rect_bin_flip<const UPDATE_B: bool>(
    geno: &GenotypeMatrix,
    plan: &BinaryAnnotPlan,
    a_start: usize,
    a_end: usize,
    b_start: usize,
    b_end: usize,
    shared: &SharedCorSum,
    scratch: &mut WorkerScratch,
) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        if plan.n_words == 1 {
            avx512::rect_bin_flip::<UPDATE_B>(geno, plan, a_start, a_end, b_start, b_end, shared, scratch)
        } else {
            avx512::rect_bin_flip_multi::<UPDATE_B>(geno, plan, a_start, a_end, b_start, b_end, shared, scratch)
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (geno, plan, a_start, a_end, b_start, b_end, shared, scratch);
        unreachable!()
    }
}

#[inline]
pub fn printed_block_unannot(
    geno: &GenotypeMatrix,
    ids: &[usize],
    lo: &[u32],
    hi: &[u32],
    out_scores: &mut [f64],
) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        avx512::printed_block_unannot(geno, ids, lo, hi, out_scores)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (geno, ids, lo, hi, out_scores);
        unreachable!()
    }
}

#[inline]
pub fn printed_block_bin_flip(
    geno: &GenotypeMatrix,
    plan: &BinaryAnnotPlan,
    ids: &[usize],
    lo: &[u32],
    hi: &[u32],
    out_rows: &mut [f64],
    scratch: &mut WorkerScratch,
) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        avx512::printed_block_bin_flip(geno, plan, ids, lo, hi, out_rows, scratch)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (geno, plan, ids, lo, hi, out_rows, scratch);
        unreachable!()
    }
}

#[inline]
pub fn r2_matrix(geno: &GenotypeMatrix, a_start: usize, a_end: usize, b_start: usize, b_end: usize, r2_out: &mut [f64]) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        avx512::r2_matrix(geno, a_start, a_end, b_start, b_end, r2_out)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (geno, a_start, a_end, b_start, b_end, r2_out);
        unreachable!()
    }
}
