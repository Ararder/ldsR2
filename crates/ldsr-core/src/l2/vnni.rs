use crate::l2::annot::BinaryAnnotPlan;
use crate::l2::plink::GenotypeMatrix;
use gemm::{gemm, Parallelism};
use std::marker::PhantomData;
use std::sync::Mutex;

/// 64-byte aligned block of 16 `u32`s (= 64 `u8`s = 1 AVX-512 ZMM register).
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct ZmmU32(pub [u32; 16]);

/// 64-byte aligned block of 8 `f64`s (= 1 AVX-512 ZMM register).
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct ZmmF64(pub [f64; 8]);

/// Striped lock table protecting disjoint 256-SNP stripes of the single global `cor_sum` buffer.
/// Eliminates hundreds of MB of per-slab `local_cor` allocations and the merge pass.
pub struct SharedCorSum<'a> {
    ptr: *mut f64,
    len: usize,
    /// Row stride in `cor_sum` (equal to `n_annot`).
    n_cols: usize,
    stripe_shift: usize, // 256 SNPs per stripe => shift = 8
    locks: Vec<Mutex<()>>,
    _marker: PhantomData<&'a mut [f64]>,
}

unsafe impl Send for SharedCorSum<'_> {}
unsafe impl Sync for SharedCorSum<'_> {}

impl<'a> SharedCorSum<'a> {
    pub fn new(buf: &'a mut [f64], m: usize, n_cols: usize) -> Self {
        let stripe_shift = 8usize;
        let n_stripes = ((m + (1 << stripe_shift) - 1) >> stripe_shift).max(1);
        let mut locks = Vec::with_capacity(n_stripes);
        for _ in 0..n_stripes {
            locks.push(Mutex::new(()));
        }
        Self {
            ptr: buf.as_mut_ptr(),
            len: buf.len(),
            n_cols,
            stripe_shift,
            locks,
            _marker: PhantomData,
        }
    }

    /// Add `vals` (shape `(count, src_stride)` with `src_stride <= n_cols`) into rows `[row_start .. row_start + count)`.
    #[inline]
    pub fn add_rows_strided(&self, row_start: usize, count: usize, src_stride: usize, vals: &[f64]) {
        if count == 0 || src_stride == 0 {
            return;
        }
        let n_cols = self.n_cols;
        let mut cur = row_start;
        let end = row_start + count;
        while cur < end {
            let stripe_idx = cur >> self.stripe_shift;
            let stripe_end = ((stripe_idx + 1) << self.stripe_shift).min(end);
            let _guard = self.locks[stripe_idx].lock().unwrap();
            unsafe {
                if src_stride == n_cols {
                    let sub_rows = stripe_end - cur;
                    let src_off = (cur - row_start) * n_cols;
                    let dst_off = cur * n_cols;
                    let len = sub_rows * n_cols;
                    debug_assert!(dst_off + len <= self.len);
                    let dst = std::slice::from_raw_parts_mut(self.ptr.add(dst_off), len);
                    let src = &vals[src_off..src_off + len];
                    for i in 0..len {
                        *dst.get_unchecked_mut(i) += *src.get_unchecked(i);
                    }
                } else {
                    for r in cur..stripe_end {
                        let dst_ptr = self.ptr.add(r * n_cols);
                        let src_off = (r - row_start) * src_stride;
                        for c in 0..src_stride {
                            *dst_ptr.add(c) += *vals.get_unchecked(src_off + c);
                        }
                    }
                }
            }
            cur = stripe_end;
        }
    }

    /// Add `vals` (shape `(count, n_cols)`) into rows `[row_start .. row_start + count)`.
    #[inline]
    pub fn add_rows(&self, row_start: usize, count: usize, vals: &[f64]) {
        self.add_rows_strided(row_start, count, self.n_cols, vals);
    }

    /// Add unannotated `vals` (length `count`) into `[row_start .. row_start + count)` (n_cols == 1).
    #[inline]
    pub fn add_unannot(&self, row_start: usize, vals: &[f64]) {
        self.add_rows_strided(row_start, vals.len(), 1, vals);
    }

    /// Add a batch of SoA-8 blocks (`s_a_blocks[blk * n_slots + slot].0[lane]`) into `[row_start .. row_start + total_rows)`.
    #[inline]
    pub fn add_soa_batch(
        &self,
        row_start: usize,
        total_rows: usize,
        n_slots: usize,
        s_a_blocks: &[ZmmF64],
        touched_slots: &[usize],
    ) {
        if total_rows == 0 || touched_slots.is_empty() {
            return;
        }
        let n_cols = self.n_cols;
        let mut cur = row_start;
        let end = row_start + total_rows;
        while cur < end {
            let stripe_idx = cur >> self.stripe_shift;
            let stripe_end = ((stripe_idx + 1) << self.stripe_shift).min(end);
            let _guard = self.locks[stripe_idx].lock().unwrap();
            unsafe {
                for r in cur..stripe_end {
                    let rel = r - row_start;
                    let blk = rel >> 3;
                    let lane = rel & 7;
                    let blk_off = blk * n_slots;
                    let row_ptr = self.ptr.add(r * n_cols);
                    for &slot in touched_slots {
                        *row_ptr.add(slot) += s_a_blocks.get_unchecked(blk_off + slot).0[lane];
                    }
                }
            }
            cur = stripe_end;
        }
    }

    /// Add SoA B strips (`s_b_soa[(strip * n_slots + slot) * 6 + g].0[lane]`, 48 cols/strip)
    /// directly into `[b_start .. b_start + cols)` without an intermediate dense buffer!
    #[inline]
    pub fn add_soa_b_48(
        &self,
        b_start: usize,
        cols: usize,
        n_slots: usize,
        s_b_soa: &[ZmmF64],
        touched_slots: &[usize],
    ) {
        if cols == 0 || touched_slots.is_empty() {
            return;
        }
        let n_cols = self.n_cols;
        let mut cur = b_start;
        let end = b_start + cols;
        while cur < end {
            let stripe_idx = cur >> self.stripe_shift;
            let stripe_end = ((stripe_idx + 1) << self.stripe_shift).min(end);
            let _guard = self.locks[stripe_idx].lock().unwrap();
            unsafe {
                for r in cur..stripe_end {
                    let rel = r - b_start;
                    let strip = rel / 48;
                    let cc = rel - strip * 48;
                    let g = cc >> 3;
                    let lane = cc & 7;
                    let strip_base = strip * n_slots * 6;
                    let row_ptr = self.ptr.add(r * n_cols);
                    for &slot in touched_slots {
                        *row_ptr.add(slot) +=
                            s_b_soa.get_unchecked(strip_base + slot * 6 + g).0[lane];
                    }
                }
            }
            cur = stripe_end;
        }
    }
}

/// Thread-local reusable scratch buffers for zero-allocation hot loops.
pub struct WorkerScratch {
    pub b_packed: Vec<ZmmU32>,
    pub s_a_unannot: Vec<f64>,
    pub s_b_unannot: Vec<f64>,
    /// Binary stratified scratch: `s_b_soa` holds `[strip][slot][6]` ZmmF64 (48 cols per strip)
    pub s_b_soa: Vec<ZmmF64>,
    /// Binary stratified scratch for MC=128 rows of A: `16 * n_slots` ZmmF64
    pub s_a_blocks: Vec<ZmmF64>,
    /// Running prefix sums for the bit-flip binary kernel
    pub prefix: Vec<ZmmF64>,
    /// Dense fallback `r2_buf` (only used for continuous annotations / n_annot > 64)
    pub r2_buf: Vec<f64>,
    /// Dense fallback `tmp_cor`
    pub tmp_cor: Vec<f64>,
}

impl WorkerScratch {
    pub fn new() -> Self {
        Self {
            b_packed: Vec::new(),
            s_a_unannot: Vec::new(),
            s_b_unannot: Vec::new(),
            s_b_soa: Vec::new(),
            s_a_blocks: Vec::new(),
            prefix: Vec::new(),
            r2_buf: Vec::new(),
            tmp_cor: Vec::new(),
        }
    }
}

#[inline]
pub fn has_avx512_vnni() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512dq")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512vnni")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Exact sparse missingness correction for a single SNP pair `(i, j)`.
#[inline]
fn miss_correction_pair(geno: &GenotypeMatrix, i: usize, j: usize) -> f64 {
    let mi = geno.snp_miss_indices(i);
    let mj = geno.snp_miss_indices(j);
    if mi.is_empty() && mj.is_empty() {
        return 0.0;
    }
    let stride = geno.stride_bytes;
    let mut corr = 0.0f64;
    if !mi.is_empty() {
        let g_j = &geno.dosages[j * stride..];
        let mut s = 0u32;
        for &k in mi {
            s += unsafe { *g_j.get_unchecked(k as usize) } as u32;
        }
        corr += geno.avg[i] * (s as f64);
    }
    if !mj.is_empty() {
        let g_i = &geno.dosages[i * stride..];
        let mut s = 0u32;
        for &k in mj {
            s += unsafe { *g_i.get_unchecked(k as usize) } as u32;
        }
        corr += geno.avg[j] * (s as f64);
    }
    if !mi.is_empty() && !mj.is_empty() {
        let bs_i = geno.snp_miss_bitset(i).unwrap();
        let bs_j = geno.snp_miss_bitset(j).unwrap();
        let mut inter = 0u32;
        for w in 0..geno.miss_n_words {
            inter += (bs_i[w] & bs_j[w]).count_ones();
        }
        corr += geno.avg[i] * geno.avg[j] * (inter as f64);
    }
    corr
}

/// Pack `w_strip` (`<= N_VECS * 16`) SNPs of B starting at `b_start` into `dst` (length `>= k4 * N_VECS`).
#[inline]
fn pack_b_strip<const N_VECS: usize>(
    geno: &GenotypeMatrix,
    b_start: usize,
    w_strip: usize,
    dst: &mut [ZmmU32],
) {
    let k4 = geno.k4;
    let stride_u32 = geno.stride_bytes >> 2;
    let base_u32 = geno.dosages.as_ptr() as *const u32;
    let nr = N_VECS * 16;
    debug_assert!(w_strip <= nr);
    debug_assert!(dst.len() >= k4 * N_VECS);

    let dst_u32 = dst.as_mut_ptr() as *mut u32;
    if w_strip < nr {
        for z in &mut dst[..k4 * N_VECS] {
            z.0 = [0u32; 16];
        }
    }

    let mut c = 0usize;
    while c + 4 <= w_strip {
        unsafe {
            let p0 = base_u32.add((b_start + c) * stride_u32);
            let p1 = base_u32.add((b_start + c + 1) * stride_u32);
            let p2 = base_u32.add((b_start + c + 2) * stride_u32);
            let p3 = base_u32.add((b_start + c + 3) * stride_u32);
            for k in 0..k4 {
                let out = dst_u32.add(k * nr + c);
                *out = *p0.add(k);
                *out.add(1) = *p1.add(k);
                *out.add(2) = *p2.add(k);
                *out.add(3) = *p3.add(k);
            }
        }
        c += 4;
    }
    while c < w_strip {
        unsafe {
            let p0 = base_u32.add((b_start + c) * stride_u32);
            for k in 0..k4 {
                *dst_u32.add(k * nr + c) = *p0.add(k);
            }
        }
        c += 1;
    }
}

// ============================================================================
// AVX-512 VNNI kernels (x86_64)
// ============================================================================

#[cfg(target_arch = "x86_64")]
mod avx512 {
    use super::*;
    use std::arch::x86_64::*;

    /// Exact AVX-512 in-register 8x8 f64 transpose (24 shuffle/unpack ops, zero memory traffic).
    #[target_feature(enable = "avx512f,avx512dq")]
    #[inline]
    pub unsafe fn transpose_8x8_pd(r: [__m512d; 8]) -> [__m512d; 8] {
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

    /// 8x48 AVX-512 VNNI integer dot-product microkernel (24 ZMM accumulators, zero spills).
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
    #[inline]
    pub unsafe fn vnni_dot_8x48(
        a_ptrs: [*const i32; 8],
        b_packed: *const __m512i,
        k4: usize,
    ) -> [[__m512i; 3]; 8] {
        let z = _mm512_setzero_si512();
        let mut c00 = z; let mut c01 = z; let mut c02 = z;
        let mut c10 = z; let mut c11 = z; let mut c12 = z;
        let mut c20 = z; let mut c21 = z; let mut c22 = z;
        let mut c30 = z; let mut c31 = z; let mut c32 = z;
        let mut c40 = z; let mut c41 = z; let mut c42 = z;
        let mut c50 = z; let mut c51 = z; let mut c52 = z;
        let mut c60 = z; let mut c61 = z; let mut c62 = z;
        let mut c70 = z; let mut c71 = z; let mut c72 = z;

        let p0 = a_ptrs[0];
        let p1 = a_ptrs[1];
        let p2 = a_ptrs[2];
        let p3 = a_ptrs[3];
        let p4 = a_ptrs[4];
        let p5 = a_ptrs[5];
        let p6 = a_ptrs[6];
        let p7 = a_ptrs[7];

        macro_rules! step_k {
            ($k:expr) => {{
                let bp = b_packed.add($k * 3);
                let b0 = _mm512_load_si512(bp);
                let b1 = _mm512_load_si512(bp.add(1));
                let b2 = _mm512_load_si512(bp.add(2));

                let a0 = _mm512_set1_epi32(*p0.add($k));
                c00 = _mm512_dpbusd_epi32(c00, a0, b0);
                c01 = _mm512_dpbusd_epi32(c01, a0, b1);
                c02 = _mm512_dpbusd_epi32(c02, a0, b2);

                let a1 = _mm512_set1_epi32(*p1.add($k));
                c10 = _mm512_dpbusd_epi32(c10, a1, b0);
                c11 = _mm512_dpbusd_epi32(c11, a1, b1);
                c12 = _mm512_dpbusd_epi32(c12, a1, b2);

                let a2 = _mm512_set1_epi32(*p2.add($k));
                c20 = _mm512_dpbusd_epi32(c20, a2, b0);
                c21 = _mm512_dpbusd_epi32(c21, a2, b1);
                c22 = _mm512_dpbusd_epi32(c22, a2, b2);

                let a3 = _mm512_set1_epi32(*p3.add($k));
                c30 = _mm512_dpbusd_epi32(c30, a3, b0);
                c31 = _mm512_dpbusd_epi32(c31, a3, b1);
                c32 = _mm512_dpbusd_epi32(c32, a3, b2);

                let a4 = _mm512_set1_epi32(*p4.add($k));
                c40 = _mm512_dpbusd_epi32(c40, a4, b0);
                c41 = _mm512_dpbusd_epi32(c41, a4, b1);
                c42 = _mm512_dpbusd_epi32(c42, a4, b2);

                let a5 = _mm512_set1_epi32(*p5.add($k));
                c50 = _mm512_dpbusd_epi32(c50, a5, b0);
                c51 = _mm512_dpbusd_epi32(c51, a5, b1);
                c52 = _mm512_dpbusd_epi32(c52, a5, b2);

                let a6 = _mm512_set1_epi32(*p6.add($k));
                c60 = _mm512_dpbusd_epi32(c60, a6, b0);
                c61 = _mm512_dpbusd_epi32(c61, a6, b1);
                c62 = _mm512_dpbusd_epi32(c62, a6, b2);

                let a7 = _mm512_set1_epi32(*p7.add($k));
                c70 = _mm512_dpbusd_epi32(c70, a7, b0);
                c71 = _mm512_dpbusd_epi32(c71, a7, b1);
                c72 = _mm512_dpbusd_epi32(c72, a7, b2);
            }};
        }

        let mut k = 0usize;
        while k + 4 <= k4 {
            step_k!(k);
            step_k!(k + 1);
            step_k!(k + 2);
            step_k!(k + 3);
            k += 4;
        }
        while k < k4 {
            step_k!(k);
            k += 1;
        }

        [
            [c00, c01, c02],
            [c10, c11, c12],
            [c20, c21, c22],
            [c30, c31, c32],
            [c40, c41, c42],
            [c50, c51, c52],
            [c60, c61, c62],
            [c70, c71, c72],
        ]
    }

    /// 8x32 AVX-512 VNNI integer dot-product microkernel (16 ZMM accumulators).
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
    #[inline]
    pub unsafe fn vnni_dot_8x32(
        a_ptrs: [*const i32; 8],
        b_packed: *const __m512i,
        k4: usize,
    ) -> [[__m512i; 2]; 8] {
        let z = _mm512_setzero_si512();
        let mut c00 = z; let mut c01 = z;
        let mut c10 = z; let mut c11 = z;
        let mut c20 = z; let mut c21 = z;
        let mut c30 = z; let mut c31 = z;
        let mut c40 = z; let mut c41 = z;
        let mut c50 = z; let mut c51 = z;
        let mut c60 = z; let mut c61 = z;
        let mut c70 = z; let mut c71 = z;

        let p0 = a_ptrs[0];
        let p1 = a_ptrs[1];
        let p2 = a_ptrs[2];
        let p3 = a_ptrs[3];
        let p4 = a_ptrs[4];
        let p5 = a_ptrs[5];
        let p6 = a_ptrs[6];
        let p7 = a_ptrs[7];

        macro_rules! step_k {
            ($k:expr) => {{
                let bp = b_packed.add($k * 2);
                let b0 = _mm512_load_si512(bp);
                let b1 = _mm512_load_si512(bp.add(1));

                let a0 = _mm512_set1_epi32(*p0.add($k));
                c00 = _mm512_dpbusd_epi32(c00, a0, b0);
                c01 = _mm512_dpbusd_epi32(c01, a0, b1);

                let a1 = _mm512_set1_epi32(*p1.add($k));
                c10 = _mm512_dpbusd_epi32(c10, a1, b0);
                c11 = _mm512_dpbusd_epi32(c11, a1, b1);

                let a2 = _mm512_set1_epi32(*p2.add($k));
                c20 = _mm512_dpbusd_epi32(c20, a2, b0);
                c21 = _mm512_dpbusd_epi32(c21, a2, b1);

                let a3 = _mm512_set1_epi32(*p3.add($k));
                c30 = _mm512_dpbusd_epi32(c30, a3, b0);
                c31 = _mm512_dpbusd_epi32(c31, a3, b1);

                let a4 = _mm512_set1_epi32(*p4.add($k));
                c40 = _mm512_dpbusd_epi32(c40, a4, b0);
                c41 = _mm512_dpbusd_epi32(c41, a4, b1);

                let a5 = _mm512_set1_epi32(*p5.add($k));
                c50 = _mm512_dpbusd_epi32(c50, a5, b0);
                c51 = _mm512_dpbusd_epi32(c51, a5, b1);

                let a6 = _mm512_set1_epi32(*p6.add($k));
                c60 = _mm512_dpbusd_epi32(c60, a6, b0);
                c61 = _mm512_dpbusd_epi32(c61, a6, b1);

                let a7 = _mm512_set1_epi32(*p7.add($k));
                c70 = _mm512_dpbusd_epi32(c70, a7, b0);
                c71 = _mm512_dpbusd_epi32(c71, a7, b1);
            }};
        }

        let mut k = 0usize;
        while k + 4 <= k4 {
            step_k!(k);
            step_k!(k + 1);
            step_k!(k + 2);
            step_k!(k + 3);
            k += 4;
        }
        while k < k4 {
            step_k!(k);
            k += 1;
        }

        [
            [c00, c01],
            [c10, c11],
            [c20, c21],
            [c30, c31],
            [c40, c41],
            [c50, c51],
            [c60, c61],
            [c70, c71],
        ]
    }

    /// 8x16 AVX-512 VNNI integer dot-product microkernel (8 ZMM accumulators, for narrow tail strips).
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
    #[inline]
    pub unsafe fn vnni_dot_8x16(
        a_ptrs: [*const i32; 8],
        b_packed: *const __m512i,
        k4: usize,
    ) -> [__m512i; 8] {
        let z = _mm512_setzero_si512();
        let mut c0 = z; let mut c1 = z; let mut c2 = z; let mut c3 = z;
        let mut c4 = z; let mut c5 = z; let mut c6 = z; let mut c7 = z;

        let p0 = a_ptrs[0];
        let p1 = a_ptrs[1];
        let p2 = a_ptrs[2];
        let p3 = a_ptrs[3];
        let p4 = a_ptrs[4];
        let p5 = a_ptrs[5];
        let p6 = a_ptrs[6];
        let p7 = a_ptrs[7];

        macro_rules! step_k {
            ($k:expr) => {{
                let b0 = _mm512_load_si512(b_packed.add($k));
                c0 = _mm512_dpbusd_epi32(c0, _mm512_set1_epi32(*p0.add($k)), b0);
                c1 = _mm512_dpbusd_epi32(c1, _mm512_set1_epi32(*p1.add($k)), b0);
                c2 = _mm512_dpbusd_epi32(c2, _mm512_set1_epi32(*p2.add($k)), b0);
                c3 = _mm512_dpbusd_epi32(c3, _mm512_set1_epi32(*p3.add($k)), b0);
                c4 = _mm512_dpbusd_epi32(c4, _mm512_set1_epi32(*p4.add($k)), b0);
                c5 = _mm512_dpbusd_epi32(c5, _mm512_set1_epi32(*p5.add($k)), b0);
                c6 = _mm512_dpbusd_epi32(c6, _mm512_set1_epi32(*p6.add($k)), b0);
                c7 = _mm512_dpbusd_epi32(c7, _mm512_set1_epi32(*p7.add($k)), b0);
            }};
        }

        let mut k = 0usize;
        while k + 4 <= k4 {
            step_k!(k);
            step_k!(k + 1);
            step_k!(k + 2);
            step_k!(k + 3);
            k += 4;
        }
        while k < k4 {
            step_k!(k);
            k += 1;
        }

        [c0, c1, c2, c3, c4, c5, c6, c7]
    }

    #[inline]
    unsafe fn build_a_ptrs(geno: &GenotypeMatrix, a_row: usize, valid_rows: usize) -> [*const i32; 8] {
        let base = geno.dosages.as_ptr();
        let stride = geno.stride_bytes;
        let first = base.add(a_row * stride) as *const i32;
        let mut ptrs = [first; 8];
        for r in 1..valid_rows {
            ptrs[r] = base.add((a_row + r) * stride) as *const i32;
        }
        ptrs
    }

    /// Fused unannotated rectangle kernel with **MC=128 A-blocking + pre-packed B panel**!
    /// Reads each A row from L3 **ONLY ONCE** per WorkItem (5x less L3 traffic!) while
    /// keeping packed B strips (23.6 KB) hot in L1d across all 16 A-strips!
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
    pub unsafe fn process_rect_unannot<const UPDATE_B: bool>(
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

        let k4 = geno.k4;
        let block_has_miss =
            geno.range_has_miss(a_start, a_end) || geno.range_has_miss(b_start, b_end);

        if scratch.s_a_unannot.len() < rows {
            scratch.s_a_unannot.resize(rows, 0.0);
        }
        scratch.s_a_unannot[..rows].fill(0.0);

        if UPDATE_B {
            if scratch.s_b_unannot.len() < cols {
                scratch.s_b_unannot.resize(cols, 0.0);
            }
            scratch.s_b_unannot[..cols].fill(0.0);
        }

        // Pre-pack ALL strips of B (48 cols/strip) ONCE into L2-resident buffer (~118 KB for w_b=200)
        let n_strips = (cols + 47) / 48;
        let pack_stride_zmm = k4 * 3;
        let need_pack = n_strips * pack_stride_zmm;
        if scratch.b_packed.len() < need_pack {
            scratch.b_packed.resize(need_pack, ZmmU32([0; 16]));
        }

        for s in 0..n_strips {
            let bj = s * 48;
            let w_strip = (cols - bj).min(48);
            let dst = &mut scratch.b_packed[s * pack_stride_zmm..(s + 1) * pack_stride_zmm];
            if w_strip > 32 {
                pack_b_strip::<3>(geno, b_start + bj, w_strip, dst);
            } else if w_strip > 16 {
                pack_b_strip::<2>(geno, b_start + bj, w_strip, dst);
            } else {
                pack_b_strip::<1>(geno, b_start + bj, w_strip, dst);
            }
        }

        // Outer loop over A blocks of MC = 128 (64 KB of A stays hot in L2 across all B strips!)
        const MC: usize = 128;
        let mut a_blk = 0usize;
        while a_blk < rows {
            let blk_rows = (rows - a_blk).min(MC);

            for s in 0..n_strips {
                let bj = s * 48;
                let w_strip = (cols - bj).min(48);
                let b_cur = b_start + bj;
                let b_ptr = scratch.b_packed.as_ptr().add(s * pack_stride_zmm) as *const __m512i;

                let mut inv_std_b_arr = [0.0f64; 48];
                let mut c_b_arr = [0.0f64; 48];
                inv_std_b_arr[..w_strip].copy_from_slice(&geno.inv_std[b_cur..b_cur + w_strip]);
                c_b_arr[..w_strip].copy_from_slice(&geno.c_shift[b_cur..b_cur + w_strip]);

                if w_strip > 32 {
                    let is_b0 = _mm512_loadu_pd(inv_std_b_arr.as_ptr());
                    let is_b1 = _mm512_loadu_pd(inv_std_b_arr.as_ptr().add(8));
                    let is_b2 = _mm512_loadu_pd(inv_std_b_arr.as_ptr().add(16));
                    let is_b3 = _mm512_loadu_pd(inv_std_b_arr.as_ptr().add(24));
                    let is_b4 = _mm512_loadu_pd(inv_std_b_arr.as_ptr().add(32));
                    let is_b5 = _mm512_loadu_pd(inv_std_b_arr.as_ptr().add(40));

                    let cb0 = _mm512_loadu_pd(c_b_arr.as_ptr());
                    let cb1 = _mm512_loadu_pd(c_b_arr.as_ptr().add(8));
                    let cb2 = _mm512_loadu_pd(c_b_arr.as_ptr().add(16));
                    let cb3 = _mm512_loadu_pd(c_b_arr.as_ptr().add(24));
                    let cb4 = _mm512_loadu_pd(c_b_arr.as_ptr().add(32));
                    let cb5 = _mm512_loadu_pd(c_b_arr.as_ptr().add(40));

                    let mut sb0 = _mm512_setzero_pd();
                    let mut sb1 = _mm512_setzero_pd();
                    let mut sb2 = _mm512_setzero_pd();
                    let mut sb3 = _mm512_setzero_pd();
                    let mut sb4 = _mm512_setzero_pd();
                    let mut sb5 = _mm512_setzero_pd();

                    let rem5 = w_strip.saturating_sub(40);
                    let mask5: __mmask8 = if rem5 >= 8 { 0xFF } else { ((1u16 << rem5) - 1) as u8 };
                    let rem4 = w_strip.saturating_sub(32).min(8);
                    let mask4: __mmask8 = if rem4 >= 8 { 0xFF } else { ((1u16 << rem4) - 1) as u8 };

                    let mut ai = a_blk;
                    let ai_end = a_blk + blk_rows;
                    while ai < ai_end {
                        let valid_a = (ai_end - ai).min(8);
                        let a_ptrs = build_a_ptrs(geno, a_start + ai, valid_a);
                        let dots = vnni_dot_8x48(a_ptrs, b_ptr, k4);

                        for r in 0..valid_a {
                            let a_idx = a_start + ai + r;
                            let s_i = _mm512_set1_pd(*geno.inv_n_std.get_unchecked(a_idx));
                            let c_i = _mm512_set1_pd(*geno.c_shift.get_unchecked(a_idx));

                            let mut d0 = _mm512_cvtepi32_pd(_mm512_castsi512_si256(dots[r][0]));
                            let mut d1 = _mm512_cvtepi32_pd(_mm512_extracti32x8_epi32::<1>(dots[r][0]));
                            let mut d2 = _mm512_cvtepi32_pd(_mm512_castsi512_si256(dots[r][1]));
                            let mut d3 = _mm512_cvtepi32_pd(_mm512_extracti32x8_epi32::<1>(dots[r][1]));
                            let mut d4 = _mm512_cvtepi32_pd(_mm512_castsi512_si256(dots[r][2]));
                            let mut d5 = _mm512_cvtepi32_pd(_mm512_extracti32x8_epi32::<1>(dots[r][2]));

                            if block_has_miss {
                                let mut mc = [0.0f64; 48];
                                for cc in 0..w_strip {
                                    mc[cc] = miss_correction_pair(geno, a_idx, b_cur + cc);
                                }
                                d0 = _mm512_add_pd(d0, _mm512_loadu_pd(mc.as_ptr()));
                                d1 = _mm512_add_pd(d1, _mm512_loadu_pd(mc.as_ptr().add(8)));
                                d2 = _mm512_add_pd(d2, _mm512_loadu_pd(mc.as_ptr().add(16)));
                                d3 = _mm512_add_pd(d3, _mm512_loadu_pd(mc.as_ptr().add(24)));
                                d4 = _mm512_add_pd(d4, _mm512_loadu_pd(mc.as_ptr().add(32)));
                                d5 = _mm512_add_pd(d5, _mm512_loadu_pd(mc.as_ptr().add(40)));
                            }

                            let r0 = _mm512_fmsub_pd(d0, _mm512_mul_pd(s_i, is_b0), _mm512_mul_pd(c_i, cb0));
                            let r1 = _mm512_fmsub_pd(d1, _mm512_mul_pd(s_i, is_b1), _mm512_mul_pd(c_i, cb1));
                            let r2 = _mm512_fmsub_pd(d2, _mm512_mul_pd(s_i, is_b2), _mm512_mul_pd(c_i, cb2));
                            let r3 = _mm512_fmsub_pd(d3, _mm512_mul_pd(s_i, is_b3), _mm512_mul_pd(c_i, cb3));
                            let r4 = _mm512_maskz_fmsub_pd(mask4, d4, _mm512_mul_pd(s_i, is_b4), _mm512_mul_pd(c_i, cb4));
                            let r5 = _mm512_maskz_fmsub_pd(mask5, d5, _mm512_mul_pd(s_i, is_b5), _mm512_mul_pd(c_i, cb5));

                            let mut ra = _mm512_mul_pd(r0, r0);
                            ra = _mm512_fmadd_pd(r1, r1, ra);
                            ra = _mm512_fmadd_pd(r2, r2, ra);
                            ra = _mm512_fmadd_pd(r3, r3, ra);
                            ra = _mm512_fmadd_pd(r4, r4, ra);
                            ra = _mm512_fmadd_pd(r5, r5, ra);
                            *scratch.s_a_unannot.get_unchecked_mut(ai + r) += _mm512_reduce_add_pd(ra);

                            if UPDATE_B {
                                sb0 = _mm512_fmadd_pd(r0, r0, sb0);
                                sb1 = _mm512_fmadd_pd(r1, r1, sb1);
                                sb2 = _mm512_fmadd_pd(r2, r2, sb2);
                                sb3 = _mm512_fmadd_pd(r3, r3, sb3);
                                sb4 = _mm512_fmadd_pd(r4, r4, sb4);
                                sb5 = _mm512_fmadd_pd(r5, r5, sb5);
                            }
                        }
                        ai += valid_a;
                    }

                    if UPDATE_B {
                        let mut tmp = [0.0f64; 48];
                        _mm512_storeu_pd(tmp.as_mut_ptr(), sb0);
                        _mm512_storeu_pd(tmp.as_mut_ptr().add(8), sb1);
                        _mm512_storeu_pd(tmp.as_mut_ptr().add(16), sb2);
                        _mm512_storeu_pd(tmp.as_mut_ptr().add(24), sb3);
                        _mm512_storeu_pd(tmp.as_mut_ptr().add(32), sb4);
                        _mm512_storeu_pd(tmp.as_mut_ptr().add(40), sb5);
                        for cc in 0..w_strip {
                            *scratch.s_b_unannot.get_unchecked_mut(bj + cc) += tmp[cc];
                        }
                    }
                } else if w_strip > 16 {
                    let is_b0 = _mm512_loadu_pd(inv_std_b_arr.as_ptr());
                    let is_b1 = _mm512_loadu_pd(inv_std_b_arr.as_ptr().add(8));
                    let is_b2 = _mm512_loadu_pd(inv_std_b_arr.as_ptr().add(16));
                    let is_b3 = _mm512_loadu_pd(inv_std_b_arr.as_ptr().add(24));

                    let cb0 = _mm512_loadu_pd(c_b_arr.as_ptr());
                    let cb1 = _mm512_loadu_pd(c_b_arr.as_ptr().add(8));
                    let cb2 = _mm512_loadu_pd(c_b_arr.as_ptr().add(16));
                    let cb3 = _mm512_loadu_pd(c_b_arr.as_ptr().add(24));

                    let mut sb0 = _mm512_setzero_pd();
                    let mut sb1 = _mm512_setzero_pd();
                    let mut sb2 = _mm512_setzero_pd();
                    let mut sb3 = _mm512_setzero_pd();

                    let rem3 = w_strip.saturating_sub(24);
                    let mask3: __mmask8 = if rem3 >= 8 { 0xFF } else { ((1u16 << rem3) - 1) as u8 };
                    let rem2 = w_strip.saturating_sub(16).min(8);
                    let mask2: __mmask8 = if rem2 >= 8 { 0xFF } else { ((1u16 << rem2) - 1) as u8 };

                    let mut ai = a_blk;
                    let ai_end = a_blk + blk_rows;
                    while ai < ai_end {
                        let valid_a = (ai_end - ai).min(8);
                        let a_ptrs = build_a_ptrs(geno, a_start + ai, valid_a);
                        let dots = vnni_dot_8x32(a_ptrs, b_ptr, k4);

                        for r in 0..valid_a {
                            let a_idx = a_start + ai + r;
                            let s_i = _mm512_set1_pd(*geno.inv_n_std.get_unchecked(a_idx));
                            let c_i = _mm512_set1_pd(*geno.c_shift.get_unchecked(a_idx));

                            let mut d0 = _mm512_cvtepi32_pd(_mm512_castsi512_si256(dots[r][0]));
                            let mut d1 = _mm512_cvtepi32_pd(_mm512_extracti32x8_epi32::<1>(dots[r][0]));
                            let mut d2 = _mm512_cvtepi32_pd(_mm512_castsi512_si256(dots[r][1]));
                            let mut d3 = _mm512_cvtepi32_pd(_mm512_extracti32x8_epi32::<1>(dots[r][1]));

                            if block_has_miss {
                                let mut mc = [0.0f64; 32];
                                for cc in 0..w_strip {
                                    mc[cc] = miss_correction_pair(geno, a_idx, b_cur + cc);
                                }
                                d0 = _mm512_add_pd(d0, _mm512_loadu_pd(mc.as_ptr()));
                                d1 = _mm512_add_pd(d1, _mm512_loadu_pd(mc.as_ptr().add(8)));
                                d2 = _mm512_add_pd(d2, _mm512_loadu_pd(mc.as_ptr().add(16)));
                                d3 = _mm512_add_pd(d3, _mm512_loadu_pd(mc.as_ptr().add(24)));
                            }

                            let r0 = _mm512_fmsub_pd(d0, _mm512_mul_pd(s_i, is_b0), _mm512_mul_pd(c_i, cb0));
                            let r1 = _mm512_fmsub_pd(d1, _mm512_mul_pd(s_i, is_b1), _mm512_mul_pd(c_i, cb1));
                            let r2 = _mm512_maskz_fmsub_pd(mask2, d2, _mm512_mul_pd(s_i, is_b2), _mm512_mul_pd(c_i, cb2));
                            let r3 = _mm512_maskz_fmsub_pd(mask3, d3, _mm512_mul_pd(s_i, is_b3), _mm512_mul_pd(c_i, cb3));

                            let mut ra = _mm512_mul_pd(r0, r0);
                            ra = _mm512_fmadd_pd(r1, r1, ra);
                            ra = _mm512_fmadd_pd(r2, r2, ra);
                            ra = _mm512_fmadd_pd(r3, r3, ra);
                            *scratch.s_a_unannot.get_unchecked_mut(ai + r) += _mm512_reduce_add_pd(ra);

                            if UPDATE_B {
                                sb0 = _mm512_fmadd_pd(r0, r0, sb0);
                                sb1 = _mm512_fmadd_pd(r1, r1, sb1);
                                sb2 = _mm512_fmadd_pd(r2, r2, sb2);
                                sb3 = _mm512_fmadd_pd(r3, r3, sb3);
                            }
                        }
                        ai += valid_a;
                    }

                    if UPDATE_B {
                        let mut tmp = [0.0f64; 32];
                        _mm512_storeu_pd(tmp.as_mut_ptr(), sb0);
                        _mm512_storeu_pd(tmp.as_mut_ptr().add(8), sb1);
                        _mm512_storeu_pd(tmp.as_mut_ptr().add(16), sb2);
                        _mm512_storeu_pd(tmp.as_mut_ptr().add(24), sb3);
                        for cc in 0..w_strip {
                            *scratch.s_b_unannot.get_unchecked_mut(bj + cc) += tmp[cc];
                        }
                    }
                } else {
                    let is_b0 = _mm512_loadu_pd(inv_std_b_arr.as_ptr());
                    let is_b1 = _mm512_loadu_pd(inv_std_b_arr.as_ptr().add(8));
                    let cb0 = _mm512_loadu_pd(c_b_arr.as_ptr());
                    let cb1 = _mm512_loadu_pd(c_b_arr.as_ptr().add(8));

                    let mut sb0 = _mm512_setzero_pd();
                    let mut sb1 = _mm512_setzero_pd();

                    let rem0 = w_strip.min(8);
                    let mask0: __mmask8 = if rem0 >= 8 { 0xFF } else { ((1u16 << rem0) - 1) as u8 };
                    let rem1 = w_strip.saturating_sub(8);
                    let mask1: __mmask8 = if rem1 >= 8 { 0xFF } else { ((1u16 << rem1) - 1) as u8 };

                    let mut ai = a_blk;
                    let ai_end = a_blk + blk_rows;
                    while ai < ai_end {
                        let valid_a = (ai_end - ai).min(8);
                        let a_ptrs = build_a_ptrs(geno, a_start + ai, valid_a);
                        let dots = vnni_dot_8x16(a_ptrs, b_ptr, k4);

                        for r in 0..valid_a {
                            let a_idx = a_start + ai + r;
                            let s_i = _mm512_set1_pd(*geno.inv_n_std.get_unchecked(a_idx));
                            let c_i = _mm512_set1_pd(*geno.c_shift.get_unchecked(a_idx));

                            let mut d0 = _mm512_cvtepi32_pd(_mm512_castsi512_si256(dots[r]));
                            let mut d1 = _mm512_cvtepi32_pd(_mm512_extracti32x8_epi32::<1>(dots[r]));

                            if block_has_miss {
                                let mut mc = [0.0f64; 16];
                                for cc in 0..w_strip {
                                    mc[cc] = miss_correction_pair(geno, a_idx, b_cur + cc);
                                }
                                d0 = _mm512_add_pd(d0, _mm512_loadu_pd(mc.as_ptr()));
                                d1 = _mm512_add_pd(d1, _mm512_loadu_pd(mc.as_ptr().add(8)));
                            }

                            let r0 = _mm512_maskz_fmsub_pd(mask0, d0, _mm512_mul_pd(s_i, is_b0), _mm512_mul_pd(c_i, cb0));
                            let r1 = _mm512_maskz_fmsub_pd(mask1, d1, _mm512_mul_pd(s_i, is_b1), _mm512_mul_pd(c_i, cb1));

                            let mut ra = _mm512_mul_pd(r0, r0);
                            ra = _mm512_fmadd_pd(r1, r1, ra);
                            *scratch.s_a_unannot.get_unchecked_mut(ai + r) += _mm512_reduce_add_pd(ra);

                            if UPDATE_B {
                                sb0 = _mm512_fmadd_pd(r0, r0, sb0);
                                sb1 = _mm512_fmadd_pd(r1, r1, sb1);
                            }
                        }
                        ai += valid_a;
                    }

                    if UPDATE_B {
                        let mut tmp = [0.0f64; 16];
                        _mm512_storeu_pd(tmp.as_mut_ptr(), sb0);
                        _mm512_storeu_pd(tmp.as_mut_ptr().add(8), sb1);
                        for cc in 0..w_strip {
                            *scratch.s_b_unannot.get_unchecked_mut(bj + cc) += tmp[cc];
                        }
                    }
                }
            }

            a_blk += blk_rows;
        }

        shared.add_unannot(a_start, &scratch.s_a_unannot[..rows]);
        if UPDATE_B {
            shared.add_unannot(b_start, &scratch.s_b_unannot[..cols]);
        }
    }

    /// Fused binary-stratified rectangle kernel using **8x48 AVX-512 VNNI** (24 ZMM accumulators)
    /// + MC=128 A-blocking + reduced binary annotation masks + run-length coalescing on BOTH A & B!
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
    pub unsafe fn process_rect_bin_strat<const UPDATE_B: bool>(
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

        let n_red = plan.n_red;
        let has_all = plan.has_all_ones;
        let n_slots = n_red + usize::from(has_all);
        if n_slots == 0 {
            return;
        }
        let all_slot = n_red;

        let k4 = geno.k4;
        let block_has_miss =
            geno.range_has_miss(a_start, a_end) || geno.range_has_miss(b_start, b_end);

        // Divide B into strips of NR = 48 (24 ZMM accumulators: 4 strips + 1 tiny tail for w_b=200!)
        let n_strips = (cols + 47) / 48;
        let pack_stride_zmm = k4 * 3;
        let need_pack = n_strips * pack_stride_zmm;
        if scratch.b_packed.len() < need_pack {
            scratch.b_packed.resize(need_pack, ZmmU32([0; 16]));
        }

        let mut b_touched_mask = 0u64;
        for s in 0..n_strips {
            let bj = s * 48;
            let w_strip = (cols - bj).min(48);
            let dst = &mut scratch.b_packed[s * pack_stride_zmm..(s + 1) * pack_stride_zmm];
            if w_strip > 32 {
                pack_b_strip::<3>(geno, b_start + bj, w_strip, dst);
            } else if w_strip > 16 {
                pack_b_strip::<2>(geno, b_start + bj, w_strip, dst);
            } else {
                pack_b_strip::<1>(geno, b_start + bj, w_strip, dst);
            }
            for cc in 0..w_strip {
                b_touched_mask |= *plan.reduced_masks.get_unchecked(b_start + bj + cc);
            }
        }

        let mut touched_a_slots = [0usize; 65];
        let mut n_touched_a = 0usize;
        {
            let mut bits = b_touched_mask;
            while bits != 0 {
                let c = bits.trailing_zeros() as usize;
                touched_a_slots[n_touched_a] = c;
                n_touched_a += 1;
                bits &= bits - 1;
            }
            if has_all {
                touched_a_slots[n_touched_a] = all_slot;
                n_touched_a += 1;
            }
        }

        // Compute touched slots for B flush (union of A's reduced_masks)
        let mut a_touched_mask = 0u64;
        if UPDATE_B {
            for r in a_start..a_end {
                a_touched_mask |= *plan.reduced_masks.get_unchecked(r);
            }
            let need_sb = n_strips * n_slots * 6;
            if scratch.s_b_soa.len() < need_sb {
                scratch.s_b_soa.resize(need_sb, ZmmF64([0.0; 8]));
            }
            for v in &mut scratch.s_b_soa[..need_sb] {
                v.0 = [0.0; 8];
            }
        }

        const MC: usize = 128;
        const MC_BLKS: usize = MC / 8;
        let need_sa = MC_BLKS * n_slots;
        if scratch.s_a_blocks.len() < need_sa {
            scratch.s_a_blocks.resize(need_sa, ZmmF64([0.0; 8]));
        }

        let mut a_blk = 0usize;
        while a_blk < rows {
            let blk_rows = (rows - a_blk).min(MC);
            let n_sub = (blk_rows + 7) / 8;

            for sub in 0..n_sub {
                let base = sub * n_slots;
                for &slot in &touched_a_slots[..n_touched_a] {
                    scratch.s_a_blocks.get_unchecked_mut(base + slot).0 = [0.0; 8];
                }
            }

            for s in 0..n_strips {
                let bj = s * 48;
                let w_strip = (cols - bj).min(48);
                let b_cur = b_start + bj;
                let b_ptr = scratch.b_packed.as_ptr().add(s * pack_stride_zmm) as *const __m512i;

                let mut inv_std_b_arr = [0.0f64; 48];
                let mut c_b_arr = [0.0f64; 48];
                inv_std_b_arr[..w_strip].copy_from_slice(&geno.inv_std[b_cur..b_cur + w_strip]);
                c_b_arr[..w_strip].copy_from_slice(&geno.c_shift[b_cur..b_cur + w_strip]);

                let is_b0 = _mm512_loadu_pd(inv_std_b_arr.as_ptr());
                let is_b1 = _mm512_loadu_pd(inv_std_b_arr.as_ptr().add(8));
                let is_b2 = _mm512_loadu_pd(inv_std_b_arr.as_ptr().add(16));
                let is_b3 = _mm512_loadu_pd(inv_std_b_arr.as_ptr().add(24));
                let is_b4 = _mm512_loadu_pd(inv_std_b_arr.as_ptr().add(32));
                let is_b5 = _mm512_loadu_pd(inv_std_b_arr.as_ptr().add(40));

                let cb0 = _mm512_loadu_pd(c_b_arr.as_ptr());
                let cb1 = _mm512_loadu_pd(c_b_arr.as_ptr().add(8));
                let cb2 = _mm512_loadu_pd(c_b_arr.as_ptr().add(16));
                let cb3 = _mm512_loadu_pd(c_b_arr.as_ptr().add(24));
                let cb4 = _mm512_loadu_pd(c_b_arr.as_ptr().add(32));
                let cb5 = _mm512_loadu_pd(c_b_arr.as_ptr().add(40));

                let rem0 = w_strip.min(8);
                let mask0: __mmask8 = if rem0 >= 8 { 0xFF } else { ((1u16 << rem0) - 1) as u8 };
                let rem1 = w_strip.saturating_sub(8).min(8);
                let mask1: __mmask8 = if rem1 >= 8 { 0xFF } else { ((1u16 << rem1) - 1) as u8 };
                let rem2 = w_strip.saturating_sub(16).min(8);
                let mask2: __mmask8 = if rem2 >= 8 { 0xFF } else { ((1u16 << rem2) - 1) as u8 };
                let rem3 = w_strip.saturating_sub(24).min(8);
                let mask3: __mmask8 = if rem3 >= 8 { 0xFF } else { ((1u16 << rem3) - 1) as u8 };
                let rem4 = w_strip.saturating_sub(32).min(8);
                let mask4: __mmask8 = if rem4 >= 8 { 0xFF } else { ((1u16 << rem4) - 1) as u8 };
                let rem5 = w_strip.saturating_sub(40).min(8);
                let mask5: __mmask8 = if rem5 >= 8 { 0xFF } else { ((1u16 << rem5) - 1) as u8 };

                let sb_strip_base = s * n_slots * 6;
                let n_col_chunks = (w_strip + 7) / 8; // 1..=6 groups of 8 cols

                for sub in 0..n_sub {
                    let ai_rel = a_blk + sub * 8;
                    let valid_a = (blk_rows - sub * 8).min(8);
                    let a_row_base = a_start + ai_rel;
                    let a_ptrs = build_a_ptrs(geno, a_row_base, valid_a);

                    let mut r2_g = [[_mm512_setzero_pd(); 8]; 6];

                    if w_strip > 32 {
                        let dots = vnni_dot_8x48(a_ptrs, b_ptr, k4);
                        for r in 0..valid_a {
                            let a_idx = a_row_base + r;
                            let s_i = _mm512_set1_pd(*geno.inv_n_std.get_unchecked(a_idx));
                            let c_i = _mm512_set1_pd(*geno.c_shift.get_unchecked(a_idx));

                            let mut d0 = _mm512_cvtepi32_pd(_mm512_castsi512_si256(dots[r][0]));
                            let mut d1 = _mm512_cvtepi32_pd(_mm512_extracti32x8_epi32::<1>(dots[r][0]));
                            let mut d2 = _mm512_cvtepi32_pd(_mm512_castsi512_si256(dots[r][1]));
                            let mut d3 = _mm512_cvtepi32_pd(_mm512_extracti32x8_epi32::<1>(dots[r][1]));
                            let mut d4 = _mm512_cvtepi32_pd(_mm512_castsi512_si256(dots[r][2]));
                            let mut d5 = _mm512_cvtepi32_pd(_mm512_extracti32x8_epi32::<1>(dots[r][2]));

                            if block_has_miss {
                                let mut mc = [0.0f64; 48];
                                for cc in 0..w_strip {
                                    mc[cc] = miss_correction_pair(geno, a_idx, b_cur + cc);
                                }
                                d0 = _mm512_add_pd(d0, _mm512_loadu_pd(mc.as_ptr()));
                                d1 = _mm512_add_pd(d1, _mm512_loadu_pd(mc.as_ptr().add(8)));
                                d2 = _mm512_add_pd(d2, _mm512_loadu_pd(mc.as_ptr().add(16)));
                                d3 = _mm512_add_pd(d3, _mm512_loadu_pd(mc.as_ptr().add(24)));
                                d4 = _mm512_add_pd(d4, _mm512_loadu_pd(mc.as_ptr().add(32)));
                                d5 = _mm512_add_pd(d5, _mm512_loadu_pd(mc.as_ptr().add(40)));
                            }

                            let v0 = _mm512_fmsub_pd(d0, _mm512_mul_pd(s_i, is_b0), _mm512_mul_pd(c_i, cb0));
                            let v1 = _mm512_fmsub_pd(d1, _mm512_mul_pd(s_i, is_b1), _mm512_mul_pd(c_i, cb1));
                            let v2 = _mm512_fmsub_pd(d2, _mm512_mul_pd(s_i, is_b2), _mm512_mul_pd(c_i, cb2));
                            let v3 = _mm512_fmsub_pd(d3, _mm512_mul_pd(s_i, is_b3), _mm512_mul_pd(c_i, cb3));
                            let v4 = _mm512_maskz_fmsub_pd(mask4, d4, _mm512_mul_pd(s_i, is_b4), _mm512_mul_pd(c_i, cb4));
                            let v5 = _mm512_maskz_fmsub_pd(mask5, d5, _mm512_mul_pd(s_i, is_b5), _mm512_mul_pd(c_i, cb5));

                            r2_g[0][r] = _mm512_mul_pd(v0, v0);
                            r2_g[1][r] = _mm512_mul_pd(v1, v1);
                            r2_g[2][r] = _mm512_mul_pd(v2, v2);
                            r2_g[3][r] = _mm512_mul_pd(v3, v3);
                            r2_g[4][r] = _mm512_mul_pd(v4, v4);
                            r2_g[5][r] = _mm512_mul_pd(v5, v5);
                        }
                    } else if w_strip > 16 {
                        let dots = vnni_dot_8x32(a_ptrs, b_ptr, k4);
                        for r in 0..valid_a {
                            let a_idx = a_row_base + r;
                            let s_i = _mm512_set1_pd(*geno.inv_n_std.get_unchecked(a_idx));
                            let c_i = _mm512_set1_pd(*geno.c_shift.get_unchecked(a_idx));

                            let mut d0 = _mm512_cvtepi32_pd(_mm512_castsi512_si256(dots[r][0]));
                            let mut d1 = _mm512_cvtepi32_pd(_mm512_extracti32x8_epi32::<1>(dots[r][0]));
                            let mut d2 = _mm512_cvtepi32_pd(_mm512_castsi512_si256(dots[r][1]));
                            let mut d3 = _mm512_cvtepi32_pd(_mm512_extracti32x8_epi32::<1>(dots[r][1]));

                            if block_has_miss {
                                let mut mc = [0.0f64; 32];
                                for cc in 0..w_strip {
                                    mc[cc] = miss_correction_pair(geno, a_idx, b_cur + cc);
                                }
                                d0 = _mm512_add_pd(d0, _mm512_loadu_pd(mc.as_ptr()));
                                d1 = _mm512_add_pd(d1, _mm512_loadu_pd(mc.as_ptr().add(8)));
                                d2 = _mm512_add_pd(d2, _mm512_loadu_pd(mc.as_ptr().add(16)));
                                d3 = _mm512_add_pd(d3, _mm512_loadu_pd(mc.as_ptr().add(24)));
                            }

                            let v0 = _mm512_fmsub_pd(d0, _mm512_mul_pd(s_i, is_b0), _mm512_mul_pd(c_i, cb0));
                            let v1 = _mm512_fmsub_pd(d1, _mm512_mul_pd(s_i, is_b1), _mm512_mul_pd(c_i, cb1));
                            let v2 = _mm512_maskz_fmsub_pd(mask2, d2, _mm512_mul_pd(s_i, is_b2), _mm512_mul_pd(c_i, cb2));
                            let v3 = _mm512_maskz_fmsub_pd(mask3, d3, _mm512_mul_pd(s_i, is_b3), _mm512_mul_pd(c_i, cb3));

                            r2_g[0][r] = _mm512_mul_pd(v0, v0);
                            r2_g[1][r] = _mm512_mul_pd(v1, v1);
                            r2_g[2][r] = _mm512_mul_pd(v2, v2);
                            r2_g[3][r] = _mm512_mul_pd(v3, v3);
                        }
                    } else {
                        let dots = vnni_dot_8x16(a_ptrs, b_ptr, k4);
                        for r in 0..valid_a {
                            let a_idx = a_row_base + r;
                            let s_i = _mm512_set1_pd(*geno.inv_n_std.get_unchecked(a_idx));
                            let c_i = _mm512_set1_pd(*geno.c_shift.get_unchecked(a_idx));

                            let mut d0 = _mm512_cvtepi32_pd(_mm512_castsi512_si256(dots[r]));
                            let mut d1 = _mm512_cvtepi32_pd(_mm512_extracti32x8_epi32::<1>(dots[r]));

                            if block_has_miss {
                                let mut mc = [0.0f64; 16];
                                for cc in 0..w_strip {
                                    mc[cc] = miss_correction_pair(geno, a_idx, b_cur + cc);
                                }
                                d0 = _mm512_add_pd(d0, _mm512_loadu_pd(mc.as_ptr()));
                                d1 = _mm512_add_pd(d1, _mm512_loadu_pd(mc.as_ptr().add(8)));
                            }

                            let v0 = _mm512_maskz_fmsub_pd(mask0, d0, _mm512_mul_pd(s_i, is_b0), _mm512_mul_pd(c_i, cb0));
                            let v1 = _mm512_maskz_fmsub_pd(mask1, d1, _mm512_mul_pd(s_i, is_b1), _mm512_mul_pd(c_i, cb1));

                            r2_g[0][r] = _mm512_mul_pd(v0, v0);
                            r2_g[1][r] = _mm512_mul_pd(v1, v1);
                        }
                    }

                    // 2. Side B update: run-length coalesced accumulation into S_B_soa (6 ZMMs/slot)
                    if UPDATE_B {
                        let sb_ptr = scratch.s_b_soa.as_mut_ptr().add(sb_strip_base);
                        let mut r = 0usize;
                        while r < valid_a {
                            let mask = *plan.reduced_masks.get_unchecked(a_row_base + r);
                            let mut sum0 = r2_g[0][r];
                            let mut sum1 = r2_g[1][r];
                            let mut sum2 = r2_g[2][r];
                            let mut sum3 = r2_g[3][r];
                            let mut sum4 = r2_g[4][r];
                            let mut sum5 = r2_g[5][r];
                            r += 1;
                            while r < valid_a
                                && *plan.reduced_masks.get_unchecked(a_row_base + r) == mask
                            {
                                sum0 = _mm512_add_pd(sum0, r2_g[0][r]);
                                if n_col_chunks > 1 { sum1 = _mm512_add_pd(sum1, r2_g[1][r]); }
                                if n_col_chunks > 2 { sum2 = _mm512_add_pd(sum2, r2_g[2][r]); }
                                if n_col_chunks > 3 { sum3 = _mm512_add_pd(sum3, r2_g[3][r]); }
                                if n_col_chunks > 4 { sum4 = _mm512_add_pd(sum4, r2_g[4][r]); }
                                if n_col_chunks > 5 { sum5 = _mm512_add_pd(sum5, r2_g[5][r]); }
                                r += 1;
                            }

                            if has_all {
                                let dst = sb_ptr.add(all_slot * 6) as *mut f64;
                                _mm512_store_pd(dst, _mm512_add_pd(_mm512_load_pd(dst), sum0));
                                if n_col_chunks > 1 { _mm512_store_pd(dst.add(8), _mm512_add_pd(_mm512_load_pd(dst.add(8)), sum1)); }
                                if n_col_chunks > 2 { _mm512_store_pd(dst.add(16), _mm512_add_pd(_mm512_load_pd(dst.add(16)), sum2)); }
                                if n_col_chunks > 3 { _mm512_store_pd(dst.add(24), _mm512_add_pd(_mm512_load_pd(dst.add(24)), sum3)); }
                                if n_col_chunks > 4 { _mm512_store_pd(dst.add(32), _mm512_add_pd(_mm512_load_pd(dst.add(32)), sum4)); }
                                if n_col_chunks > 5 { _mm512_store_pd(dst.add(40), _mm512_add_pd(_mm512_load_pd(dst.add(40)), sum5)); }
                            }

                            let mut bits = mask;
                            if n_col_chunks == 6 {
                                while bits != 0 {
                                    let c = bits.trailing_zeros() as usize;
                                    bits &= bits - 1;
                                    let dst = sb_ptr.add(c * 6) as *mut f64;
                                    _mm512_store_pd(dst, _mm512_add_pd(_mm512_load_pd(dst), sum0));
                                    _mm512_store_pd(dst.add(8), _mm512_add_pd(_mm512_load_pd(dst.add(8)), sum1));
                                    _mm512_store_pd(dst.add(16), _mm512_add_pd(_mm512_load_pd(dst.add(16)), sum2));
                                    _mm512_store_pd(dst.add(24), _mm512_add_pd(_mm512_load_pd(dst.add(24)), sum3));
                                    _mm512_store_pd(dst.add(32), _mm512_add_pd(_mm512_load_pd(dst.add(32)), sum4));
                                    _mm512_store_pd(dst.add(40), _mm512_add_pd(_mm512_load_pd(dst.add(40)), sum5));
                                }
                            } else {
                                while bits != 0 {
                                    let c = bits.trailing_zeros() as usize;
                                    bits &= bits - 1;
                                    let dst = sb_ptr.add(c * 6) as *mut f64;
                                    _mm512_store_pd(dst, _mm512_add_pd(_mm512_load_pd(dst), sum0));
                                    if n_col_chunks > 1 { _mm512_store_pd(dst.add(8), _mm512_add_pd(_mm512_load_pd(dst.add(8)), sum1)); }
                                    if n_col_chunks > 2 { _mm512_store_pd(dst.add(16), _mm512_add_pd(_mm512_load_pd(dst.add(16)), sum2)); }
                                    if n_col_chunks > 3 { _mm512_store_pd(dst.add(24), _mm512_add_pd(_mm512_load_pd(dst.add(24)), sum3)); }
                                    if n_col_chunks > 4 { _mm512_store_pd(dst.add(32), _mm512_add_pd(_mm512_load_pd(dst.add(32)), sum4)); }
                                }
                            }
                        }
                    }

                    // 3. Side A update: in-register 8x8 transpose + run-length coalescing on B's reduced_masks!
                    let sa_ptr = scratch.s_a_blocks.as_mut_ptr().add(sub * n_slots) as *mut f64;
                    let mut all_a_acc = if has_all {
                        _mm512_load_pd(sa_ptr.add(all_slot * 8))
                    } else {
                        _mm512_setzero_pd()
                    };

                    for g in 0..n_col_chunks {
                        let cols_t = transpose_8x8_pd(r2_g[g]);
                        let g_valid = (w_strip - g * 8).min(8);
                        let b_g_base = b_cur + g * 8;

                        let mut j = 0usize;
                        while j < g_valid {
                            let mask = *plan.reduced_masks.get_unchecked(b_g_base + j);
                            let mut col_sum = cols_t[j];
                            j += 1;
                            while j < g_valid
                                && *plan.reduced_masks.get_unchecked(b_g_base + j) == mask
                            {
                                col_sum = _mm512_add_pd(col_sum, cols_t[j]);
                                j += 1;
                            }
                            if has_all {
                                all_a_acc = _mm512_add_pd(all_a_acc, col_sum);
                            }
                            let mut bits = mask;
                            while bits != 0 {
                                let c = bits.trailing_zeros() as usize;
                                bits &= bits - 1;
                                let dst = sa_ptr.add(c * 8);
                                _mm512_store_pd(dst, _mm512_add_pd(_mm512_load_pd(dst), col_sum));
                            }
                        }
                    }

                    if has_all {
                        _mm512_store_pd(sa_ptr.add(all_slot * 8), all_a_acc);
                    }
                }
            }

            // Flush MC=128 rows of A into global cor_sum ONCE!
            shared.add_soa_batch(
                a_start + a_blk,
                blk_rows,
                n_slots,
                &scratch.s_a_blocks,
                &touched_a_slots[..n_touched_a],
            );

            a_blk += blk_rows;
        }

        // Flush B directly from S_B_soa into global cor_sum (no intermediate dense copy!)
        if UPDATE_B {
            let mut touched_b_slots = [0usize; 65];
            let mut n_touched_b = 0usize;
            let mut bits = a_touched_mask;
            while bits != 0 {
                let c = bits.trailing_zeros() as usize;
                touched_b_slots[n_touched_b] = c;
                n_touched_b += 1;
                bits &= bits - 1;
            }
            if has_all {
                touched_b_slots[n_touched_b] = all_slot;
                n_touched_b += 1;
            }
            shared.add_soa_b_48(
                b_start,
                cols,
                n_slots,
                &scratch.s_b_soa,
                &touched_b_slots[..n_touched_b],
            );
        }
    }


    /// Binary-stratified rectangle kernel using **prefix-sum + annotation bit-flip** accumulation:
    ///   Σ_i r²_ij a_ic = P_last·a_last,c − Σ_i P_i·(a_{i+1,c} − a_{i,c}),  P_i = Σ_{i'≤i} r²_i'j
    /// so per pair we only touch accumulators where an annotation bit FLIPS between consecutive
    /// SNPs (~2.3/SNP) instead of every set bit (~11.4/SNP). Applied along A (rows, side B
    /// update) and along B (columns, side A update, after an in-register 8x8 transpose).
    /// Slots are the raw annotation columns (stride `n_annot` in `shared`).
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
    pub unsafe fn process_rect_bin_flip<const UPDATE_B: bool>(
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

        let k4 = geno.k4;
        let block_has_miss =
            geno.range_has_miss(a_start, a_end) || geno.range_has_miss(b_start, b_end);

        let n_strips = (cols + 47) / 48;
        let pack_stride_zmm = k4 * 3;
        let need_pack = n_strips * pack_stride_zmm;
        if scratch.b_packed.len() < need_pack {
            scratch.b_packed.resize(need_pack, ZmmU32([0; 16]));
        }

        let mut b_union = 0u64;
        for s in 0..n_strips {
            let bj = s * 48;
            let w_strip = (cols - bj).min(48);
            let dst = &mut scratch.b_packed[s * pack_stride_zmm..(s + 1) * pack_stride_zmm];
            if w_strip > 32 {
                pack_b_strip::<3>(geno, b_start + bj, w_strip, dst);
            } else if w_strip > 16 {
                pack_b_strip::<2>(geno, b_start + bj, w_strip, dst);
            } else {
                pack_b_strip::<1>(geno, b_start + bj, w_strip, dst);
            }
            for cc in 0..w_strip {
                b_union |= *masks.add(b_start + bj + cc);
            }
        }
        if b_union == 0 && !UPDATE_B {
            return;
        }
        let mut touched_a = [0usize; 64];
        let mut n_touched_a = 0usize;
        {
            let mut bits = b_union;
            while bits != 0 {
                touched_a[n_touched_a] = bits.trailing_zeros() as usize;
                n_touched_a += 1;
                bits &= bits - 1;
            }
        }

        let mut a_union = 0u64;
        let mut touched_b = [0usize; 64];
        let mut n_touched_b = 0usize;
        if UPDATE_B {
            for r in a_start..a_end {
                a_union |= *masks.add(r);
            }
            let mut bits = a_union;
            while bits != 0 {
                touched_b[n_touched_b] = bits.trailing_zeros() as usize;
                n_touched_b += 1;
                bits &= bits - 1;
            }
            let need_sb = n_strips * n_slots * 6;
            if scratch.s_b_soa.len() < need_sb {
                scratch.s_b_soa.resize(need_sb, ZmmF64([0.0; 8]));
            }
            for s in 0..n_strips {
                for &c in &touched_b[..n_touched_b] {
                    let base = (s * n_slots + c) * 6;
                    for g in 0..6 {
                        scratch.s_b_soa.get_unchecked_mut(base + g).0 = [0.0; 8];
                    }
                }
            }
        }
        if b_union == 0 && a_union == 0 {
            return;
        }

        // Running prefix sums: P_B per strip (6 zmm, persists across A blocks), P_A per 8-row sub-block.
        const MC: usize = 128;
        const MC_BLKS: usize = MC / 8;
        let need_p = n_strips * 6 + MC_BLKS;
        if scratch.prefix.len() < need_p {
            scratch.prefix.resize(need_p, ZmmF64([0.0; 8]));
        }
        for v in &mut scratch.prefix[..need_p] {
            v.0 = [0.0; 8];
        }
        let pb_base = scratch.prefix.as_mut_ptr() as *mut f64;
        let pa_base = pb_base.add(n_strips * 6 * 8);

        let need_sa = MC_BLKS * n_slots;
        if scratch.s_a_blocks.len() < need_sa {
            scratch.s_a_blocks.resize(need_sa, ZmmF64([0.0; 8]));
        }

        let a_last = a_end - 1;
        let b_last = b_end - 1;

        let mut a_blk = 0usize;
        while a_blk < rows {
            let blk_rows = (rows - a_blk).min(MC);
            let n_sub = (blk_rows + 7) / 8;
            for sub in 0..n_sub {
                let base = sub * n_slots;
                for &c in &touched_a[..n_touched_a] {
                    scratch.s_a_blocks.get_unchecked_mut(base + c).0 = [0.0; 8];
                }
                _mm512_store_pd(pa_base.add(sub * 8), _mm512_setzero_pd());
            }

            for s in 0..n_strips {
                let bj = s * 48;
                let w_strip = (cols - bj).min(48);
                let b_cur = b_start + bj;
                let b_ptr = scratch.b_packed.as_ptr().add(s * pack_stride_zmm) as *const __m512i;

                let mut inv_std_b_arr = [0.0f64; 48];
                let mut c_b_arr = [0.0f64; 48];
                inv_std_b_arr[..w_strip].copy_from_slice(&geno.inv_std[b_cur..b_cur + w_strip]);
                c_b_arr[..w_strip].copy_from_slice(&geno.c_shift[b_cur..b_cur + w_strip]);

                let mut is_b = [_mm512_setzero_pd(); 6];
                let mut cb = [_mm512_setzero_pd(); 6];
                let mut msk = [0u8; 6];
                for g in 0..6 {
                    is_b[g] = _mm512_loadu_pd(inv_std_b_arr.as_ptr().add(g * 8));
                    cb[g] = _mm512_loadu_pd(c_b_arr.as_ptr().add(g * 8));
                    let rem = w_strip.saturating_sub(g * 8).min(8);
                    msk[g] = if rem >= 8 { 0xFF } else { ((1u16 << rem) - 1) as u8 };
                }
                let n_col_chunks = (w_strip + 7) / 8;

                let sb_strip = if UPDATE_B {
                    scratch.s_b_soa.as_mut_ptr().add(s * n_slots * 6) as *mut f64
                } else {
                    std::ptr::null_mut()
                };
                let pb_ptr = pb_base.add(s * 48);
                let mut pb = [_mm512_setzero_pd(); 6];
                if UPDATE_B {
                    for g in 0..6 {
                        pb[g] = _mm512_load_pd(pb_ptr.add(g * 8));
                    }
                }

                for sub in 0..n_sub {
                    let valid_a = (blk_rows - sub * 8).min(8);
                    let a_row_base = a_start + a_blk + sub * 8;
                    let a_ptrs = build_a_ptrs(geno, a_row_base, valid_a);

                    let mut r2_g = [[_mm512_setzero_pd(); 8]; 6];

                    macro_rules! finish_row {
                        ($r:expr, $d:expr, $ng:expr) => {{
                            let a_idx = a_row_base + $r;
                            let s_i = _mm512_set1_pd(*geno.inv_n_std.get_unchecked(a_idx));
                            let c_i = _mm512_set1_pd(*geno.c_shift.get_unchecked(a_idx));
                            let mut d = $d;
                            if block_has_miss {
                                let mut mc = [0.0f64; 48];
                                for cc in 0..w_strip {
                                    mc[cc] = miss_correction_pair(geno, a_idx, b_cur + cc);
                                }
                                for g in 0..$ng {
                                    d[g] = _mm512_add_pd(d[g], _mm512_loadu_pd(mc.as_ptr().add(g * 8)));
                                }
                            }
                            for g in 0..$ng {
                                let v = _mm512_maskz_fmsub_pd(
                                    msk[g],
                                    d[g],
                                    _mm512_mul_pd(s_i, is_b[g]),
                                    _mm512_mul_pd(c_i, cb[g]),
                                );
                                r2_g[g][$r] = _mm512_mul_pd(v, v);
                            }
                        }};
                    }

                    if w_strip > 32 {
                        let dots = vnni_dot_8x48(a_ptrs, b_ptr, k4);
                        for r in 0..valid_a {
                            let d = [
                                _mm512_cvtepi32_pd(_mm512_castsi512_si256(dots[r][0])),
                                _mm512_cvtepi32_pd(_mm512_extracti32x8_epi32::<1>(dots[r][0])),
                                _mm512_cvtepi32_pd(_mm512_castsi512_si256(dots[r][1])),
                                _mm512_cvtepi32_pd(_mm512_extracti32x8_epi32::<1>(dots[r][1])),
                                _mm512_cvtepi32_pd(_mm512_castsi512_si256(dots[r][2])),
                                _mm512_cvtepi32_pd(_mm512_extracti32x8_epi32::<1>(dots[r][2])),
                            ];
                            finish_row!(r, d, 6);
                        }
                    } else if w_strip > 16 {
                        let dots = vnni_dot_8x32(a_ptrs, b_ptr, k4);
                        for r in 0..valid_a {
                            let d = [
                                _mm512_cvtepi32_pd(_mm512_castsi512_si256(dots[r][0])),
                                _mm512_cvtepi32_pd(_mm512_extracti32x8_epi32::<1>(dots[r][0])),
                                _mm512_cvtepi32_pd(_mm512_castsi512_si256(dots[r][1])),
                                _mm512_cvtepi32_pd(_mm512_extracti32x8_epi32::<1>(dots[r][1])),
                            ];
                            finish_row!(r, d, 4);
                        }
                    } else {
                        let dots = vnni_dot_8x16(a_ptrs, b_ptr, k4);
                        for r in 0..valid_a {
                            let d = [
                                _mm512_cvtepi32_pd(_mm512_castsi512_si256(dots[r])),
                                _mm512_cvtepi32_pd(_mm512_extracti32x8_epi32::<1>(dots[r])),
                            ];
                            finish_row!(r, d, 2);
                        }
                    }

                    // Side B: running prefix over A rows; touch accumulators only on bit flips.
                    if UPDATE_B {
                        for r in 0..valid_a {
                            let i = a_row_base + r;
                            for g in 0..6 {
                                if g < n_col_chunks {
                                    pb[g] = _mm512_add_pd(pb[g], r2_g[g][r]);
                                }
                            }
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
                                        for g in 0..n_col_chunks {
                                            let p = dst.add(g * 8);
                                            _mm512_store_pd(p, _mm512_sub_pd(_mm512_load_pd(p), pb[g]));
                                        }
                                    }
                                    while off != 0 {
                                        let c = off.trailing_zeros() as usize;
                                        off &= off - 1;
                                        let dst = sb_strip.add(c * 48);
                                        for g in 0..n_col_chunks {
                                            let p = dst.add(g * 8);
                                            _mm512_store_pd(p, _mm512_add_pd(_mm512_load_pd(p), pb[g]));
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // Side A: transpose to column vectors (8 rows), running prefix over B columns.
                    if b_union != 0 {
                        let sa_ptr = scratch.s_a_blocks.as_mut_ptr().add(sub * n_slots) as *mut f64;
                        let mut pa = _mm512_load_pd(pa_base.add(sub * 8));
                        for g in 0..n_col_chunks {
                            let cols_t = transpose_8x8_pd(r2_g[g]);
                            let g_valid = (w_strip - g * 8).min(8);
                            let jb = b_cur + g * 8;
                            for jj in 0..g_valid {
                                pa = _mm512_add_pd(pa, cols_t[jj]);
                                let j = jb + jj;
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
                        _mm512_store_pd(pa_base.add(sub * 8), pa);
                    }
                }

                if UPDATE_B {
                    for g in 0..6 {
                        _mm512_store_pd(pb_ptr.add(g * 8), pb[g]);
                    }
                }
            }

            // Finalize side A for this block: S_A[c] += P_A for c in mask(b_last); flush.
            if b_union != 0 {
                let last_bits = *masks.add(b_last);
                for sub in 0..n_sub {
                    let sa_ptr = scratch.s_a_blocks.as_mut_ptr().add(sub * n_slots) as *mut f64;
                    let pa = _mm512_load_pd(pa_base.add(sub * 8));
                    let mut bits = last_bits;
                    while bits != 0 {
                        let c = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        let p = sa_ptr.add(c * 8);
                        _mm512_store_pd(p, _mm512_add_pd(_mm512_load_pd(p), pa));
                    }
                }
                shared.add_soa_batch(
                    a_start + a_blk,
                    blk_rows,
                    n_slots,
                    &scratch.s_a_blocks,
                    &touched_a[..n_touched_a],
                );
            }

            a_blk += blk_rows;
        }

        if UPDATE_B && a_union != 0 {
            let last_bits = *masks.add(a_last);
            for s in 0..n_strips {
                let sb_strip = scratch.s_b_soa.as_mut_ptr().add(s * n_slots * 6) as *mut f64;
                let pb_ptr = pb_base.add(s * 48);
                let mut bits = last_bits;
                while bits != 0 {
                    let c = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    for g in 0..6 {
                        let p = sb_strip.add(c * 48 + g * 8);
                        _mm512_store_pd(p, _mm512_add_pd(_mm512_load_pd(p), _mm512_load_pd(pb_ptr.add(g * 8))));
                    }
                }
            }
            shared.add_soa_b_48(b_start, cols, n_slots, &scratch.s_b_soa, &touched_b[..n_touched_b]);
        }
    }

    /// Compute exact `r^2` matrix of shape `(rows, cols)` into `r2_out` using AVX-512 VNNI.
    /// Used for general continuous / `n_annot > 64` stratified fallback.
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
    pub unsafe fn compute_r2_matrix_vnni(
        geno: &GenotypeMatrix,
        a_start: usize,
        a_end: usize,
        b_start: usize,
        b_end: usize,
        r2_out: &mut [f64],
        b_packed: &mut Vec<ZmmU32>,
    ) {
        let rows = a_end - a_start;
        let cols = b_end - b_start;
        let k4 = geno.k4;
        let block_has_miss =
            geno.range_has_miss(a_start, a_end) || geno.range_has_miss(b_start, b_end);
        let need_pack = k4 * 3;
        if b_packed.len() < need_pack {
            b_packed.resize(need_pack, ZmmU32([0; 16]));
        }

        let mut bj = 0usize;
        while bj < cols {
            let w_strip = (cols - bj).min(48);
            let b_cur = b_start + bj;
            let mut inv_std_b_arr = [0.0f64; 48];
            let mut c_b_arr = [0.0f64; 48];
            inv_std_b_arr[..w_strip].copy_from_slice(&geno.inv_std[b_cur..b_cur + w_strip]);
            c_b_arr[..w_strip].copy_from_slice(&geno.c_shift[b_cur..b_cur + w_strip]);

            if w_strip > 32 {
                pack_b_strip::<3>(geno, b_cur, w_strip, b_packed);
                let b_ptr = b_packed.as_ptr() as *const __m512i;
                let is_b = [
                    _mm512_loadu_pd(inv_std_b_arr.as_ptr()),
                    _mm512_loadu_pd(inv_std_b_arr.as_ptr().add(8)),
                    _mm512_loadu_pd(inv_std_b_arr.as_ptr().add(16)),
                    _mm512_loadu_pd(inv_std_b_arr.as_ptr().add(24)),
                    _mm512_loadu_pd(inv_std_b_arr.as_ptr().add(32)),
                    _mm512_loadu_pd(inv_std_b_arr.as_ptr().add(40)),
                ];
                let cb = [
                    _mm512_loadu_pd(c_b_arr.as_ptr()),
                    _mm512_loadu_pd(c_b_arr.as_ptr().add(8)),
                    _mm512_loadu_pd(c_b_arr.as_ptr().add(16)),
                    _mm512_loadu_pd(c_b_arr.as_ptr().add(24)),
                    _mm512_loadu_pd(c_b_arr.as_ptr().add(32)),
                    _mm512_loadu_pd(c_b_arr.as_ptr().add(40)),
                ];

                let mut ai = 0usize;
                while ai < rows {
                    let valid_a = (rows - ai).min(8);
                    let a_ptrs = build_a_ptrs(geno, a_start + ai, valid_a);
                    let dots = vnni_dot_8x48(a_ptrs, b_ptr, k4);
                    for r in 0..valid_a {
                        let a_idx = a_start + ai + r;
                        let s_i = _mm512_set1_pd(*geno.inv_n_std.get_unchecked(a_idx));
                        let c_i = _mm512_set1_pd(*geno.c_shift.get_unchecked(a_idx));
                        let mut d = [
                            _mm512_cvtepi32_pd(_mm512_castsi512_si256(dots[r][0])),
                            _mm512_cvtepi32_pd(_mm512_extracti32x8_epi32::<1>(dots[r][0])),
                            _mm512_cvtepi32_pd(_mm512_castsi512_si256(dots[r][1])),
                            _mm512_cvtepi32_pd(_mm512_extracti32x8_epi32::<1>(dots[r][1])),
                            _mm512_cvtepi32_pd(_mm512_castsi512_si256(dots[r][2])),
                            _mm512_cvtepi32_pd(_mm512_extracti32x8_epi32::<1>(dots[r][2])),
                        ];
                        if block_has_miss {
                            let mut mc = [0.0f64; 48];
                            for cc in 0..w_strip {
                                mc[cc] = miss_correction_pair(geno, a_idx, b_cur + cc);
                            }
                            for g in 0..6 {
                                d[g] = _mm512_add_pd(d[g], _mm512_loadu_pd(mc.as_ptr().add(g * 8)));
                            }
                        }
                        let mut tmp = [0.0f64; 48];
                        for g in 0..6 {
                            let rv = _mm512_fmsub_pd(d[g], _mm512_mul_pd(s_i, is_b[g]), _mm512_mul_pd(c_i, cb[g]));
                            _mm512_storeu_pd(tmp.as_mut_ptr().add(g * 8), _mm512_mul_pd(rv, rv));
                        }
                        let row_dst = &mut r2_out[(ai + r) * cols + bj..(ai + r) * cols + bj + w_strip];
                        row_dst.copy_from_slice(&tmp[..w_strip]);
                    }
                    ai += valid_a;
                }
            } else if w_strip > 16 {
                pack_b_strip::<2>(geno, b_cur, w_strip, b_packed);
                let b_ptr = b_packed.as_ptr() as *const __m512i;
                let is_b = [
                    _mm512_loadu_pd(inv_std_b_arr.as_ptr()),
                    _mm512_loadu_pd(inv_std_b_arr.as_ptr().add(8)),
                    _mm512_loadu_pd(inv_std_b_arr.as_ptr().add(16)),
                    _mm512_loadu_pd(inv_std_b_arr.as_ptr().add(24)),
                ];
                let cb = [
                    _mm512_loadu_pd(c_b_arr.as_ptr()),
                    _mm512_loadu_pd(c_b_arr.as_ptr().add(8)),
                    _mm512_loadu_pd(c_b_arr.as_ptr().add(16)),
                    _mm512_loadu_pd(c_b_arr.as_ptr().add(24)),
                ];
                let mut ai = 0usize;
                while ai < rows {
                    let valid_a = (rows - ai).min(8);
                    let a_ptrs = build_a_ptrs(geno, a_start + ai, valid_a);
                    let dots = vnni_dot_8x32(a_ptrs, b_ptr, k4);
                    for r in 0..valid_a {
                        let a_idx = a_start + ai + r;
                        let s_i = _mm512_set1_pd(*geno.inv_n_std.get_unchecked(a_idx));
                        let c_i = _mm512_set1_pd(*geno.c_shift.get_unchecked(a_idx));
                        let mut d = [
                            _mm512_cvtepi32_pd(_mm512_castsi512_si256(dots[r][0])),
                            _mm512_cvtepi32_pd(_mm512_extracti32x8_epi32::<1>(dots[r][0])),
                            _mm512_cvtepi32_pd(_mm512_castsi512_si256(dots[r][1])),
                            _mm512_cvtepi32_pd(_mm512_extracti32x8_epi32::<1>(dots[r][1])),
                        ];
                        if block_has_miss {
                            let mut mc = [0.0f64; 32];
                            for cc in 0..w_strip {
                                mc[cc] = miss_correction_pair(geno, a_idx, b_cur + cc);
                            }
                            for g in 0..4 {
                                d[g] = _mm512_add_pd(d[g], _mm512_loadu_pd(mc.as_ptr().add(g * 8)));
                            }
                        }
                        let mut tmp = [0.0f64; 32];
                        for g in 0..4 {
                            let rv = _mm512_fmsub_pd(d[g], _mm512_mul_pd(s_i, is_b[g]), _mm512_mul_pd(c_i, cb[g]));
                            _mm512_storeu_pd(tmp.as_mut_ptr().add(g * 8), _mm512_mul_pd(rv, rv));
                        }
                        let row_dst = &mut r2_out[(ai + r) * cols + bj..(ai + r) * cols + bj + w_strip];
                        row_dst.copy_from_slice(&tmp[..w_strip]);
                    }
                    ai += valid_a;
                }
            } else {
                pack_b_strip::<1>(geno, b_cur, w_strip, b_packed);
                let b_ptr = b_packed.as_ptr() as *const __m512i;
                let is_b = [
                    _mm512_loadu_pd(inv_std_b_arr.as_ptr()),
                    _mm512_loadu_pd(inv_std_b_arr.as_ptr().add(8)),
                ];
                let cb = [
                    _mm512_loadu_pd(c_b_arr.as_ptr()),
                    _mm512_loadu_pd(c_b_arr.as_ptr().add(8)),
                ];
                let mut ai = 0usize;
                while ai < rows {
                    let valid_a = (rows - ai).min(8);
                    let a_ptrs = build_a_ptrs(geno, a_start + ai, valid_a);
                    let dots = vnni_dot_8x16(a_ptrs, b_ptr, k4);
                    for r in 0..valid_a {
                        let a_idx = a_start + ai + r;
                        let s_i = _mm512_set1_pd(*geno.inv_n_std.get_unchecked(a_idx));
                        let c_i = _mm512_set1_pd(*geno.c_shift.get_unchecked(a_idx));
                        let mut d = [
                            _mm512_cvtepi32_pd(_mm512_castsi512_si256(dots[r])),
                            _mm512_cvtepi32_pd(_mm512_extracti32x8_epi32::<1>(dots[r])),
                        ];
                        if block_has_miss {
                            let mut mc = [0.0f64; 16];
                            for cc in 0..w_strip {
                                mc[cc] = miss_correction_pair(geno, a_idx, b_cur + cc);
                            }
                            for g in 0..2 {
                                d[g] = _mm512_add_pd(d[g], _mm512_loadu_pd(mc.as_ptr().add(g * 8)));
                            }
                        }
                        let mut tmp = [0.0f64; 16];
                        for g in 0..2 {
                            let rv = _mm512_fmsub_pd(d[g], _mm512_mul_pd(s_i, is_b[g]), _mm512_mul_pd(c_i, cb[g]));
                            _mm512_storeu_pd(tmp.as_mut_ptr().add(g * 8), _mm512_mul_pd(rv, rv));
                        }
                        let row_dst = &mut r2_out[(ai + r) * cols + bj..(ai + r) * cols + bj + w_strip];
                        row_dst.copy_from_slice(&tmp[..w_strip]);
                    }
                    ai += valid_a;
                }
            }
            bj += w_strip;
        }
    }
}

// ============================================================================
// Portable scalar fallback (when AVX-512 VNNI is not available)
// ============================================================================

fn compute_r2_pair_scalar(geno: &GenotypeMatrix, i: usize, j: usize, block_has_miss: bool) -> f64 {
    let stride = geno.stride_bytes;
    let gi = &geno.dosages[i * stride..i * stride + geno.n];
    let gj = &geno.dosages[j * stride..j * stride + geno.n];
    let mut dot = 0u32;
    for k in 0..geno.n {
        dot += (gi[k] as u32) * (gj[k] as u32);
    }
    let mut cov_num = dot as f64;
    if block_has_miss {
        cov_num += miss_correction_pair(geno, i, j);
    }
    let r = cov_num * (geno.inv_n_std[i] * geno.inv_std[j]) - geno.c_shift[i] * geno.c_shift[j];
    r * r
}

fn process_rect_unannot_scalar<const UPDATE_B: bool>(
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
    let block_has_miss = geno.range_has_miss(a_start, a_end) || geno.range_has_miss(b_start, b_end);
    if scratch.s_a_unannot.len() < rows {
        scratch.s_a_unannot.resize(rows, 0.0);
    }
    scratch.s_a_unannot[..rows].fill(0.0);
    if UPDATE_B {
        if scratch.s_b_unannot.len() < cols {
            scratch.s_b_unannot.resize(cols, 0.0);
        }
        scratch.s_b_unannot[..cols].fill(0.0);
    }
    for ai in 0..rows {
        let mut ra = 0.0f64;
        for bj in 0..cols {
            let r2 = compute_r2_pair_scalar(geno, a_start + ai, b_start + bj, block_has_miss);
            ra += r2;
            if UPDATE_B {
                scratch.s_b_unannot[bj] += r2;
            }
        }
        scratch.s_a_unannot[ai] = ra;
    }
    shared.add_unannot(a_start, &scratch.s_a_unannot[..rows]);
    if UPDATE_B {
        shared.add_unannot(b_start, &scratch.s_b_unannot[..cols]);
    }
}

fn process_rect_bin_strat_scalar<const UPDATE_B: bool>(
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
    let n_red = plan.n_red;
    let has_all = plan.has_all_ones;
    let n_slots = n_red + usize::from(has_all);
    if rows == 0 || cols == 0 || n_slots == 0 {
        return;
    }
    let all_slot = n_red;
    let block_has_miss = geno.range_has_miss(a_start, a_end) || geno.range_has_miss(b_start, b_end);

    let mut sa = vec![0.0f64; rows * n_slots];
    let mut sb = if UPDATE_B {
        vec![0.0f64; cols * n_slots]
    } else {
        Vec::new()
    };

    for ai in 0..rows {
        let ma = plan.reduced_masks[a_start + ai];
        for bj in 0..cols {
            let r2 = compute_r2_pair_scalar(geno, a_start + ai, b_start + bj, block_has_miss);
            let mb = plan.reduced_masks[b_start + bj];
            let a_row = &mut sa[ai * n_slots..(ai + 1) * n_slots];
            if has_all {
                a_row[all_slot] += r2;
            }
            let mut bits = mb;
            while bits != 0 {
                let c = bits.trailing_zeros() as usize;
                a_row[c] += r2;
                bits &= bits - 1;
            }
            if UPDATE_B {
                let b_row = &mut sb[bj * n_slots..(bj + 1) * n_slots];
                if has_all {
                    b_row[all_slot] += r2;
                }
                let mut bits = ma;
                while bits != 0 {
                    let c = bits.trailing_zeros() as usize;
                    b_row[c] += r2;
                    bits &= bits - 1;
                }
            }
        }
    }
    shared.add_rows_strided(a_start, rows, n_slots, &sa);
    if UPDATE_B {
        shared.add_rows_strided(b_start, cols, n_slots, &sb);
    }
    let _ = scratch;
}

// ============================================================================
// Public Dispatch API
// ============================================================================

#[inline]
pub fn process_rect_unannot<const UPDATE_B: bool>(
    geno: &GenotypeMatrix,
    a_start: usize,
    a_end: usize,
    b_start: usize,
    b_end: usize,
    shared: &SharedCorSum,
    scratch: &mut WorkerScratch,
    use_vnni: bool,
) {
    if geno.use_tern {
        crate::l2::tern::rect_unannot::<UPDATE_B>(geno, a_start, a_end, b_start, b_end, shared, scratch);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if use_vnni {
        unsafe {
            avx512::process_rect_unannot::<UPDATE_B>(geno, a_start, a_end, b_start, b_end, shared, scratch);
        }
        return;
    }
    process_rect_unannot_scalar::<UPDATE_B>(geno, a_start, a_end, b_start, b_end, shared, scratch);
}

/// Symmetric diagonal block `[b_start, b_end) x [b_start, b_end)` for unannotated mode.
#[inline]
pub fn process_diag_unannot(
    geno: &GenotypeMatrix,
    b_start: usize,
    b_end: usize,
    shared: &SharedCorSum,
    scratch: &mut WorkerScratch,
    use_vnni: bool,
) {
    let w = b_end - b_start;
    if w == 0 {
        return;
    }
    if geno.use_tern {
        crate::l2::tern::diag_unannot(geno, b_start, b_end, shared, scratch);
        return;
    }
    const BLK: usize = 48;
    if w <= BLK {
        process_rect_unannot::<false>(geno, b_start, b_end, b_start, b_end, shared, scratch, use_vnni);
        return;
    }
    let mut bi = b_start;
    while bi < b_end {
        let bi_end = (bi + BLK).min(b_end);
        process_rect_unannot::<false>(geno, bi, bi_end, bi, bi_end, shared, scratch, use_vnni);
        if bi_end < b_end {
            process_rect_unannot::<true>(geno, bi, bi_end, bi_end, b_end, shared, scratch, use_vnni);
        }
        bi = bi_end;
    }
}

#[inline]
pub fn process_rect_bin_strat<const UPDATE_B: bool>(
    geno: &GenotypeMatrix,
    plan: &BinaryAnnotPlan,
    a_start: usize,
    a_end: usize,
    b_start: usize,
    b_end: usize,
    shared: &SharedCorSum,
    scratch: &mut WorkerScratch,
    use_vnni: bool,
) {
    assert!(!geno.use_tern, "process_rect_bin_strat requires unpacked u8 dosages");
    #[cfg(target_arch = "x86_64")]
    if use_vnni {
        unsafe {
            avx512::process_rect_bin_strat::<UPDATE_B>(
                geno, plan, a_start, a_end, b_start, b_end, shared, scratch,
            );
        }
        return;
    }
    process_rect_bin_strat_scalar::<UPDATE_B>(
        geno, plan, a_start, a_end, b_start, b_end, shared, scratch,
    );
}

/// Symmetric diagonal block `[b_start, b_end) x [b_start, b_end)` for binary stratified mode.
#[inline]
pub fn process_diag_bin_strat(
    geno: &GenotypeMatrix,
    plan: &BinaryAnnotPlan,
    b_start: usize,
    b_end: usize,
    shared: &SharedCorSum,
    scratch: &mut WorkerScratch,
    use_vnni: bool,
) {
    let w = b_end - b_start;
    if w == 0 {
        return;
    }
    const BLK: usize = 48;
    if w <= BLK {
        process_rect_bin_strat::<false>(
            geno, plan, b_start, b_end, b_start, b_end, shared, scratch, use_vnni,
        );
        return;
    }
    let mut bi = b_start;
    while bi < b_end {
        let bi_end = (bi + BLK).min(b_end);
        process_rect_bin_strat::<false>(geno, plan, bi, bi_end, bi, bi_end, shared, scratch, use_vnni);
        if bi_end < b_end {
            process_rect_bin_strat::<true>(geno, plan, bi, bi_end, bi_end, b_end, shared, scratch, use_vnni);
        }
        bi = bi_end;
    }
}

/// Bit-flip binary-stratified rectangle (VNNI only; slots = raw annotation columns).
#[cfg(target_arch = "x86_64")]
#[inline]
pub fn process_rect_bin_flip<const UPDATE_B: bool>(
    geno: &GenotypeMatrix,
    plan: &BinaryAnnotPlan,
    a_start: usize,
    a_end: usize,
    b_start: usize,
    b_end: usize,
    shared: &SharedCorSum,
    scratch: &mut WorkerScratch,
) {
    if geno.use_tern {
        crate::l2::tern::rect_bin_flip::<UPDATE_B>(geno, plan, a_start, a_end, b_start, b_end, shared, scratch);
        return;
    }
    unsafe {
        avx512::process_rect_bin_flip::<UPDATE_B>(geno, plan, a_start, a_end, b_start, b_end, shared, scratch);
    }
}

#[cfg(not(target_arch = "x86_64"))]
#[inline]
pub fn process_rect_bin_flip<const UPDATE_B: bool>(
    _geno: &GenotypeMatrix,
    _plan: &BinaryAnnotPlan,
    _a_start: usize,
    _a_end: usize,
    _b_start: usize,
    _b_end: usize,
    _shared: &SharedCorSum,
    _scratch: &mut WorkerScratch,
) {
    unreachable!("bit-flip kernel requires x86_64 AVX-512");
}

/// Symmetric diagonal block for the bit-flip binary kernel.
#[inline]
pub fn process_diag_bin_flip(
    geno: &GenotypeMatrix,
    plan: &BinaryAnnotPlan,
    b_start: usize,
    b_end: usize,
    shared: &SharedCorSum,
    scratch: &mut WorkerScratch,
) {
    const BLK: usize = 48;
    let mut bi = b_start;
    while bi < b_end {
        let bi_end = (bi + BLK).min(b_end);
        process_rect_bin_flip::<false>(geno, plan, bi, bi_end, bi, bi_end, shared, scratch);
        if bi_end < b_end {
            process_rect_bin_flip::<true>(geno, plan, bi, bi_end, bi_end, b_end, shared, scratch);
        }
        bi = bi_end;
    }
}

/// General dense stratified rectangle (`continuous annotations`, `--per-allele`, or `n_annot > 64`).
#[allow(clippy::too_many_arguments)]
pub fn process_rect_dense_strat<const UPDATE_B: bool>(
    geno: &GenotypeMatrix,
    annot: &[f64],
    n_annot: usize,
    a_start: usize,
    a_end: usize,
    b_start: usize,
    b_end: usize,
    shared: &SharedCorSum,
    scratch: &mut WorkerScratch,
    use_vnni: bool,
    inv_denom: f64,
) {
    let rows = a_end - a_start;
    let cols = b_end - b_start;
    if rows == 0 || cols == 0 {
        return;
    }
    let ann_a_all = &annot[a_start * n_annot..a_end * n_annot];
    let ann_b = &annot[b_start * n_annot..b_end * n_annot];
    if ann_b.iter().all(|&v| v == 0.0) && (!UPDATE_B || ann_a_all.iter().all(|&v| v == 0.0)) {
        return;
    }

    const A_TILE: usize = 256;
    let mut b_acc = if UPDATE_B {
        vec![0.0f64; cols * n_annot]
    } else {
        Vec::new()
    };

    let mut ai = 0usize;
    while ai < rows {
        let r_cur = (rows - ai).min(A_TILE);
        let a_lo = a_start + ai;
        let a_hi = a_lo + r_cur;

        let need = r_cur * cols;
        if scratch.r2_buf.len() < need {
            scratch.r2_buf.resize(need, 0.0);
        }

        if geno.use_tern {
            crate::l2::tern::r2_matrix(geno, a_lo, a_hi, b_start, b_end, &mut scratch.r2_buf[..need]);
        } else {
            #[cfg(target_arch = "x86_64")]
            let done = if use_vnni {
                unsafe {
                    avx512::compute_r2_matrix_vnni(
                        geno,
                        a_lo,
                        a_hi,
                        b_start,
                        b_end,
                        &mut scratch.r2_buf[..need],
                        &mut scratch.b_packed,
                    );
                }
                true
            } else {
                false
            };
            #[cfg(not(target_arch = "x86_64"))]
            let done = {
                let _ = use_vnni;
                false
            };
            if !done {
                let block_has_miss = geno.range_has_miss(a_lo, a_hi) || geno.range_has_miss(b_start, b_end);
                for r in 0..r_cur {
                    for c in 0..cols {
                        scratch.r2_buf[r * cols + c] =
                            compute_r2_pair_scalar(geno, a_lo + r, b_start + c, block_has_miss);
                    }
                }
            }
        }

        // Exact per-pair unbiased r^2 (same formula/order as ldscore.py rfunc), required for
        // bit-exact parity with continuous annotations (no floating rank-1 shift here).
        for v in scratch.r2_buf[..need].iter_mut() {
            let sq = *v;
            *v = sq - (1.0 - sq) * inv_denom;
        }

        let need_a = r_cur * n_annot;
        if scratch.tmp_cor.len() < need_a {
            scratch.tmp_cor.resize(need_a, 0.0);
        }
        unsafe {
            gemm(
                r_cur,
                n_annot,
                cols,
                scratch.tmp_cor.as_mut_ptr(),
                1,
                n_annot as isize,
                false,
                scratch.r2_buf.as_ptr(),
                1,
                cols as isize,
                ann_b.as_ptr(),
                1,
                n_annot as isize,
                0.0,
                1.0,
                false,
                false,
                false,
                Parallelism::None,
            );
        }
        shared.add_rows(a_lo, r_cur, &scratch.tmp_cor[..need_a]);

        if UPDATE_B {
            let ann_a = &annot[a_lo * n_annot..a_hi * n_annot];
            unsafe {
                gemm(
                    cols,
                    n_annot,
                    r_cur,
                    b_acc.as_mut_ptr(),
                    1,
                    n_annot as isize,
                    true,
                    scratch.r2_buf.as_ptr(),
                    cols as isize,
                    1,
                    ann_a.as_ptr(),
                    1,
                    n_annot as isize,
                    1.0,
                    1.0,
                    false,
                    false,
                    false,
                    Parallelism::None,
                );
            }
        }

        ai += r_cur;
    }

    if UPDATE_B {
        shared.add_rows(b_start, cols, &b_acc);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn test_transpose_8x8_pd() {
        if !has_avx512_vnni() {
            return;
        }
        unsafe {
            use std::arch::x86_64::*;
            let mut input = [[0.0f64; 8]; 8];
            for i in 0..8 {
                for j in 0..8 {
                    input[i][j] = (i * 10 + j) as f64;
                }
            }
            let r = [
                _mm512_loadu_pd(input[0].as_ptr()),
                _mm512_loadu_pd(input[1].as_ptr()),
                _mm512_loadu_pd(input[2].as_ptr()),
                _mm512_loadu_pd(input[3].as_ptr()),
                _mm512_loadu_pd(input[4].as_ptr()),
                _mm512_loadu_pd(input[5].as_ptr()),
                _mm512_loadu_pd(input[6].as_ptr()),
                _mm512_loadu_pd(input[7].as_ptr()),
            ];
            let t = avx512::transpose_8x8_pd(r);
            for j in 0..8 {
                let mut out = [0.0f64; 8];
                _mm512_storeu_pd(out.as_mut_ptr(), t[j]);
                for i in 0..8 {
                    assert_eq!(out[i], input[i][j], "mismatch at ({}, {})", i, j);
                }
            }
        }
    }
}
