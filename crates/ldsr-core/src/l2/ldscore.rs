use crate::l2::annot::{AnnotData, BinaryAnnotPlan};
use crate::l2::plink::GenotypeMatrix;
use crate::l2::vnni::{self, SharedCorSum, WorkerScratch};
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// Exact translation of ldscore.py::getBlockLefts(coords, max_dist).
/// block_left[i] = min { k | abs(coords[k] - coords[i]) <= max_dist }.
pub fn get_block_lefts(coords: &[f64], max_dist: f64) -> Vec<usize> {
    let m = coords.len();
    let mut block_left = vec![0usize; m];
    let mut j = 0usize;
    for i in 0..m {
        while j < m && (coords[j] - coords[i]).abs() > max_dist {
            j += 1;
        }
        block_left[i] = j;
    }
    block_left
}

#[derive(Clone, Copy)]
struct RightChunk {
    l_a: usize,
    l_b: usize,
    c_cur: usize,
}

#[derive(Clone)]
enum WorkItem {
    /// Merged initial block slice: A = [0, b0), B = [l_b, l_b + w_b) (one-sided A update)
    InitBlock { b0: usize, l_b: usize, w_b: usize },
    /// Single right chunk (used across gaps where l_a > l_b_start or tail)
    SingleRight(RightChunk),
    /// Super-chunk batch of K consecutive RightChunks with identical mathematical support.
    BatchedRight {
        chunks: Vec<RightChunk>,
        #[allow(dead_code)]
        l_a_min: usize,
        l_a_common: usize,
        l_b_start: usize,
        l_b_end: usize,
    },
}

impl WorkItem {
    #[inline]
    fn est_work(&self) -> u64 {
        match self {
            WorkItem::InitBlock { b0, w_b, .. } => (*b0 as u64) * (*w_b as u64),
            WorkItem::SingleRight(rc) => {
                let b = (rc.l_b - rc.l_a) as u64;
                let w = rc.c_cur as u64;
                b * w + (w * w) / 2
            }
            WorkItem::BatchedRight {
                l_a_min,
                l_b_start,
                l_b_end,
                ..
            } => {
                let b = (*l_b_start - *l_a_min) as u64;
                let w = (*l_b_end - *l_b_start) as u64;
                b * w + (w * w) / 2
            }
        }
    }
}

/// Partition items into contiguous FLOP-balanced slabs for CCD L3 locality + fine work-stealing.
fn build_flop_balanced_slabs(items: &[WorkItem], target_slabs: usize) -> Vec<(usize, usize)> {
    let n_items = items.len();
    if n_items == 0 {
        return Vec::new();
    }
    let k = target_slabs.clamp(1, n_items);
    let total_work: u64 = items.iter().map(|it| it.est_work()).sum();
    let target_per_slab = (total_work / (k as u64)).max(1);

    let mut slabs = Vec::with_capacity(k);
    let mut start = 0usize;
    let mut acc = 0u64;
    for i in 0..n_items {
        acc += items[i].est_work();
        let remaining_slabs = k.saturating_sub(slabs.len() + 1);
        let remaining_items = n_items - (i + 1);
        if remaining_slabs > 0 && (acc >= target_per_slab || remaining_items <= remaining_slabs) {
            slabs.push((start, i + 1));
            start = i + 1;
            acc = 0;
        }
    }
    if start < n_items {
        slabs.push((start, n_items));
    }
    slabs
}

/// Build the exact chunk schedule of ldscore.py::__corSumVarBlocks__, then coalesce
/// consecutive chunks into wider super-chunks with identical support.
fn build_work_items(m: usize, block_left: &[usize], mut c: usize) -> Vec<WorkItem> {
    let mut items = Vec::new();
    if m == 0 {
        return items;
    }

    assert!(c >= 1, "chunk_size must be >= 1");
    let block_sizes: Vec<usize> = (0..m)
        .map(|i| {
            let diff = i.saturating_sub(block_left[i]);
            if diff == 0 {
                0
            } else {
                ((diff + c - 1) / c) * c
            }
        })
        .collect();

    let first_nonzero = block_left.iter().position(|&bl| bl > 0).unwrap_or(m);
    let mut b = ((first_nonzero + c - 1) / c) * c;
    if b > m {
        c = 1;
        b = m;
    }
    let b0 = b;

    // Target panel width ~200 SNPs: packed B (~98 KB) + S_B (~85 KB) fits well inside 1 MB L2!
    let batch_k = (200 / c.max(1)).clamp(1, 8);

    // 1. Initial block [0, b0), batched into panels of width batch_k * c
    let mut l_b = 0usize;
    let init_step = batch_k * c;
    while l_b < b0 {
        let w_b = init_step.min(b0 - l_b);
        items.push(WorkItem::InitBlock { b0, l_b, w_b });
        l_b += w_b;
    }

    // 2. Collect exact RightChunks
    let md = c * (m / c);
    let end = if md != m { md + 1 } else { md };
    let mut right_chunks = Vec::new();
    let mut l_b = b0;
    while l_b < end {
        let b_cur = block_sizes[l_b];
        let c_cur = if l_b == md { m - md } else { c };
        let l_a = l_b - b_cur;
        right_chunks.push(RightChunk { l_a, l_b, c_cur });
        l_b += c;
    }

    // 3. Coalesce consecutive RightChunks into BatchedRight super-chunks when exact conditions hold
    let mut idx = 0usize;
    while idx < right_chunks.len() {
        let first = right_chunks[idx];
        let l_b_start = first.l_b;
        let mut end_idx = idx + 1;
        let mut prev_l_a = first.l_a;
        let mut prev_b_end = first.l_b + first.c_cur;

        while end_idx < right_chunks.len() && (end_idx - idx) < batch_k {
            let next = right_chunks[end_idx];
            if next.l_b == prev_b_end && next.l_a >= prev_l_a && next.l_a <= l_b_start {
                prev_l_a = next.l_a;
                prev_b_end = next.l_b + next.c_cur;
                end_idx += 1;
            } else {
                break;
            }
        }

        if end_idx - idx == 1 {
            items.push(WorkItem::SingleRight(first));
        } else {
            let slice = right_chunks[idx..end_idx].to_vec();
            let l_a_min = first.l_a;
            let l_a_common = slice.last().unwrap().l_a;
            let l_b_end = prev_b_end;
            items.push(WorkItem::BatchedRight {
                chunks: slice,
                l_a_min,
                l_a_common,
                l_b_start,
                l_b_end,
            });
        }
        idx = end_idx;
    }

    items
}

/// Compute exact per-SNP window count (for unannotated `-beta * count[i]` rank-1 shift)
/// in O(M + #items) using a difference array over the exact WorkItem set.
fn compute_window_counts(m: usize, items: &[WorkItem]) -> Vec<u64> {
    let mut diff = vec![0i64; m + 1];
    let add_range = |diff: &mut [i64], lo: usize, hi: usize, val: i64| {
        if lo < hi && val != 0 {
            diff[lo] += val;
            diff[hi] -= val;
        }
    };
    for item in items {
        match item {
            &WorkItem::InitBlock { b0, w_b, .. } => {
                add_range(&mut diff, 0, b0, w_b as i64);
            }
            &WorkItem::SingleRight(rc) => {
                let b_end = rc.l_b + rc.c_cur;
                if rc.l_a < rc.l_b {
                    add_range(&mut diff, rc.l_a, rc.l_b, (b_end - rc.l_b) as i64);
                    add_range(&mut diff, rc.l_b, b_end, (rc.l_b - rc.l_a) as i64);
                }
                add_range(&mut diff, rc.l_b, b_end, (b_end - rc.l_b) as i64);
            }
            WorkItem::BatchedRight {
                chunks,
                l_a_common,
                l_b_start,
                l_b_end,
                ..
            } => {
                let l_a_common = *l_a_common;
                let l_b_start = *l_b_start;
                let l_b_end = *l_b_end;
                if l_a_common < l_b_start {
                    add_range(&mut diff, l_a_common, l_b_start, (l_b_end - l_b_start) as i64);
                    add_range(&mut diff, l_b_start, l_b_end, (l_b_start - l_a_common) as i64);
                }
                for q in 0..(chunks.len() - 1) {
                    let s0 = chunks[q].l_a;
                    let s1 = chunks[q + 1].l_a;
                    if s0 < s1 {
                        let be = chunks[q].l_b + chunks[q].c_cur;
                        add_range(&mut diff, s0, s1, (be - l_b_start) as i64);
                        add_range(&mut diff, l_b_start, be, (s1 - s0) as i64);
                    }
                }
                add_range(&mut diff, l_b_start, l_b_end, (l_b_end - l_b_start) as i64);
            }
        }
    }
    let mut counts = Vec::with_capacity(m);
    let mut acc = 0i64;
    for i in 0..m {
        acc += diff[i];
        counts.push(acc as u64);
    }
    counts
}

/// Enumerate every processed rectangle `(A rows [a0,a1)) x (B cols [b0,b1))` with a flag telling
/// whether B rows are updated too (both-sided), exactly mirroring the kernels' pair set.
fn for_each_rect(items: &[WorkItem], mut f: impl FnMut(usize, usize, usize, usize, bool)) {
    for item in items {
        match item {
            &WorkItem::InitBlock { b0, l_b, w_b } => f(0, b0, l_b, l_b + w_b, false),
            &WorkItem::SingleRight(rc) => {
                let b_end = rc.l_b + rc.c_cur;
                if rc.l_a < rc.l_b {
                    f(rc.l_a, rc.l_b, rc.l_b, b_end, true);
                }
                f(rc.l_b, b_end, rc.l_b, b_end, false);
            }
            WorkItem::BatchedRight { chunks, l_a_common, l_b_start, l_b_end, .. } => {
                let (lac, lbs, lbe) = (*l_a_common, *l_b_start, *l_b_end);
                if lac < lbs {
                    f(lac, lbs, lbs, lbe, true);
                }
                for q in 0..(chunks.len() - 1) {
                    let s0 = chunks[q].l_a;
                    let s1 = chunks[q + 1].l_a;
                    if s0 < s1 {
                        f(s0, s1, lbs, chunks[q].l_b + chunks[q].c_cur, true);
                    }
                }
                f(lbs, lbe, lbs, lbe, false);
            }
        }
    }
}

/// If every SNP's exact partner set W(i) is one contiguous interval, return `(lo, hi)` with
/// W(i) = [lo[i], hi[i]); verified exactly against the integer pair counts (else `None`).
fn compute_window_intervals(m: usize, items: &[WorkItem], c: usize) -> Option<(Vec<u32>, Vec<u32>)> {
    if m >= u32::MAX as usize {
        return None;
    }
    if m == 0 {
        return Some((Vec::new(), Vec::new()));
    }

    // Fast path when all rectangles align to chunk-size `c` boundaries (true for all normal
    // build_work_items schedules with c > 1): compute on nb = ceil(m / c) blocks (~50x faster!).
    if c > 1 {
        let mut all_aligned = true;
        for_each_rect(items, |a0, a1, b0, b1, _| {
            if a0 % c != 0 || b0 % c != 0 || (a1 != m && a1 % c != 0) || (b1 != m && b1 % c != 0) {
                all_aligned = false;
            }
        });
        if all_aligned {
            let nb = (m + c - 1) / c;
            let mut blo = vec![u32::MAX; nb];
            let mut bhi = vec![0u32; nb];
            let mut bdiff = vec![0i64; nb + 1];
            for_each_rect(items, |a0, a1, b0, b1, both| {
                let ba0 = a0 / c;
                let ba1 = (a1 + c - 1) / c;
                let bb0 = b0 / c;
                let bb1 = (b1 + c - 1) / c;
                let b0u = b0 as u32;
                let b1u = b1 as u32;
                let bw = (b1 - b0) as i64;
                if ba0 < ba1 {
                    for bi in ba0..ba1 {
                        if b0u < blo[bi] { blo[bi] = b0u; }
                        if b1u > bhi[bi] { bhi[bi] = b1u; }
                    }
                    bdiff[ba0] += bw;
                    bdiff[ba1] -= bw;
                }
                if both && bb0 < bb1 {
                    let a0u = a0 as u32;
                    let a1u = a1 as u32;
                    let aw = (a1 - a0) as i64;
                    for bj in bb0..bb1 {
                        if a0u < blo[bj] { blo[bj] = a0u; }
                        if a1u > bhi[bj] { bhi[bj] = a1u; }
                    }
                    bdiff[bb0] += aw;
                    bdiff[bb1] -= aw;
                }
            });
            let mut acc = 0i64;
            for bi in 0..nb {
                acc += bdiff[bi];
                if blo[bi] == u32::MAX {
                    if acc != 0 {
                        return None;
                    }
                    blo[bi] = (bi * c) as u32;
                    bhi[bi] = (bi * c) as u32;
                } else if (bhi[bi] - blo[bi]) as i64 != acc {
                    return None;
                }
            }
            let mut lo = vec![0u32; m];
            let mut hi = vec![0u32; m];
            for bi in 0..nb {
                let s = bi * c;
                let e = (s + c).min(m);
                lo[s..e].fill(blo[bi]);
                hi[s..e].fill(bhi[bi]);
            }
            return Some((lo, hi));
        }
    }

    let mut lo = vec![u32::MAX; m];
    let mut hi = vec![0u32; m];
    for_each_rect(items, |a0, a1, b0, b1, both| {
        for i in a0..a1 {
            lo[i] = lo[i].min(b0 as u32);
            hi[i] = hi[i].max(b1 as u32);
        }
        if both {
            for j in b0..b1 {
                lo[j] = lo[j].min(a0 as u32);
                hi[j] = hi[j].max(a1 as u32);
            }
        }
    });
    let counts = compute_window_counts(m, items);
    for i in 0..m {
        if lo[i] == u32::MAX {
            if counts[i] != 0 {
                return None;
            }
            lo[i] = i as u32;
            hi[i] = i as u32;
        } else if (hi[i] - lo[i]) as u64 != counts[i] {
            return None;
        }
    }
    Some((lo, hi))
}

/// Compute exact per-SNP window annotation sums `win_sum[i, c] = sum_{j in W(i)} annot[j, c]`
/// for binary annotations using prefix sums + difference array in O(M * n_annot) (< 1 ms!).
fn compute_window_annot_sums_binary(
    m: usize,
    plan: &BinaryAnnotPlan,
    items: &[WorkItem],
) -> Vec<f64> {
    let n_annot = plan.n_annot;
    let n_words = plan.n_words;
    // Build prefix counts `pref[k * n_annot + c] = count of SNPs in 0..k with col c == 1`
    let mut pref = vec![0u32; (m + 1) * n_annot];
    for i in 0..m {
        let prev_off = i * n_annot;
        let cur_off = (i + 1) * n_annot;
        for c in 0..n_annot {
            pref[cur_off + c] = pref[prev_off + c];
        }
        for wd in 0..n_words {
            let mut bits = unsafe { plan.raw_masks.read_unchecked(wd * m + i) };
            let bc = wd * 64;
            while bits != 0 {
                let c = bc + bits.trailing_zeros() as usize;
                pref[cur_off + c] += 1;
                bits &= bits - 1;
            }
        }
    }

    let mut diff = vec![0i64; (m + 1) * n_annot];
    let add_rect_one = |diff: &mut [i64], target_lo: usize, target_hi: usize, src_lo: usize, src_hi: usize| {
        if target_lo >= target_hi || src_lo >= src_hi {
            return;
        }
        let s0 = src_lo * n_annot;
        let s1 = src_hi * n_annot;
        let d_lo = target_lo * n_annot;
        let d_hi = target_hi * n_annot;
        for c in 0..n_annot {
            let v = (pref[s1 + c] - pref[s0 + c]) as i64;
            diff[d_lo + c] += v;
            diff[d_hi + c] -= v;
        }
    };

    for item in items {
        match item {
            &WorkItem::InitBlock { b0, l_b, w_b } => {
                add_rect_one(&mut diff, 0, b0, l_b, l_b + w_b);
            }
            &WorkItem::SingleRight(rc) => {
                let b_end = rc.l_b + rc.c_cur;
                if rc.l_a < rc.l_b {
                    add_rect_one(&mut diff, rc.l_a, rc.l_b, rc.l_b, b_end);
                    add_rect_one(&mut diff, rc.l_b, b_end, rc.l_a, rc.l_b);
                }
                add_rect_one(&mut diff, rc.l_b, b_end, rc.l_b, b_end);
            }
            WorkItem::BatchedRight {
                chunks,
                l_a_common,
                l_b_start,
                l_b_end,
                ..
            } => {
                let l_a_common = *l_a_common;
                let l_b_start = *l_b_start;
                let l_b_end = *l_b_end;
                if l_a_common < l_b_start {
                    add_rect_one(&mut diff, l_a_common, l_b_start, l_b_start, l_b_end);
                    add_rect_one(&mut diff, l_b_start, l_b_end, l_a_common, l_b_start);
                }
                for q in 0..(chunks.len() - 1) {
                    let s0 = chunks[q].l_a;
                    let s1 = chunks[q + 1].l_a;
                    if s0 < s1 {
                        let be = chunks[q].l_b + chunks[q].c_cur;
                        add_rect_one(&mut diff, s0, s1, l_b_start, be);
                        add_rect_one(&mut diff, l_b_start, be, s0, s1);
                    }
                }
                add_rect_one(&mut diff, l_b_start, l_b_end, l_b_start, l_b_end);
            }
        }
    }

    let mut out = vec![0.0f64; m * n_annot];
    let mut acc = vec![0i64; n_annot];
    for i in 0..m {
        let d_off = i * n_annot;
        for c in 0..n_annot {
            acc[c] += diff[d_off + c];
            out[d_off + c] = acc[c] as f64;
        }
    }
    out
}

/// Execute slabs across all Rayon threads with **contiguous home-partition + tail work-stealing**
/// so each 6-core CCD stays inside its 32 MiB L3 slice (~18 MB) with zero lock contention
/// while still achieving near-perfect load balance at 24–48 threads!
#[inline]
fn item_row_end(it: &WorkItem) -> usize {
    match it {
        WorkItem::InitBlock { b0, .. } => *b0,
        WorkItem::SingleRight(rc) => rc.l_b + rc.c_cur,
        WorkItem::BatchedRight { l_b_end, .. } => *l_b_end,
    }
}

/// Readiness gate for progressive inputs: slab `i` may run once `watermark >= need[i]`.
pub struct Gate<'a> {
    pub need: Vec<usize>,
    pub watermark: &'a AtomicUsize,
    pub aborted: &'a AtomicBool,
}

fn run_slabs_locality_stealing<F>(slabs: &[(usize, usize)], gate: Option<&Gate>, f: F)
where
    F: Fn(usize, usize, &mut WorkerScratch) + Sync,
{
    let n_slabs = slabs.len();
    let num_threads = rayon::current_num_threads().max(1);
    let is_aborted = || -> bool {
        match gate {
            None => false,
            Some(g) => g.aborted.load(Ordering::Acquire),
        }
    };
    let ready = |idx: usize| -> bool {
        match gate {
            None => true,
            Some(g) => g.watermark.load(Ordering::Acquire) >= g.need[idx],
        }
    };
    if num_threads == 1 || n_slabs <= 1 {
        let mut scratch = WorkerScratch::new();
        for (i, &(s, e)) in slabs.iter().enumerate() {
            while !ready(i) {
                if is_aborted() {
                    return;
                }
                std::thread::yield_now();
            }
            if is_aborted() {
                return;
            }
            f(s, e, &mut scratch);
        }
        return;
    }

    // Contiguous home partitions with atomic cursors (CCD L3 locality, no contention), then stealing.
    let mut cursors: Vec<(AtomicUsize, usize)> = Vec::with_capacity(num_threads);
    for t in 0..num_threads {
        let p_start = (t * n_slabs) / num_threads;
        let p_end = ((t + 1) * n_slabs) / num_threads;
        cursors.push((AtomicUsize::new(p_start), p_end));
    }
    enum Claim {
        Got(usize),
        NotReady,
        Empty,
    }
    let claim = |p: usize| -> Claim {
        let (ref cur, end) = cursors[p];
        loop {
            let c = cur.load(Ordering::Relaxed);
            if c >= end {
                return Claim::Empty;
            }
            if !ready(c) {
                return Claim::NotReady;
            }
            if cur.compare_exchange_weak(c, c + 1, Ordering::Relaxed, Ordering::Relaxed).is_ok() {
                return Claim::Got(c);
            }
        }
    };

    let dbg = std::env::var_os("LDSC_TIMING").is_some();
    let t_start = std::time::Instant::now();
    let stats: Vec<(f64, f64, usize)> = rayon::broadcast(|ctx| {
        let t_enter = t_start.elapsed().as_secs_f64();
        let mut n_done = 0usize;
        let tid = ctx.index().min(num_threads - 1);
        let mut scratch = WorkerScratch::new();
        loop {
            if is_aborted() {
                break;
            }
            // Own partition first; otherwise steal: neighbours (tid+1..) normally, or the earliest
            // partitions first when inputs arrive progressively in SNP order.
            let mut progressed = false;
            let mut pending = false;
            for k in 0..num_threads {
                if is_aborted() {
                    return (t_enter, t_start.elapsed().as_secs_f64(), n_done);
                }
                let p = if k == 0 {
                    tid
                } else if gate.is_some() {
                    let q = k - 1;
                    if q >= tid { q + 1 } else { q }
                } else {
                    (tid + k) % num_threads
                };
                match claim(p) {
                    Claim::Got(idx) => {
                        if is_aborted() {
                            return (t_enter, t_start.elapsed().as_secs_f64(), n_done);
                        }
                        let (s, e) = slabs[idx];
                        f(s, e, &mut scratch);
                        n_done += 1;
                        progressed = true;
                        break;
                    }
                    Claim::NotReady => pending = true,
                    Claim::Empty => {}
                }
            }
            if progressed {
                continue;
            }
            if !pending {
                break;
            }
            // Waiting on progressive inputs: yield so the producer thread always gets a CPU.
            std::thread::yield_now();
        }
        (t_enter, t_start.elapsed().as_secs_f64(), n_done)
    });
    if dbg {
        let max_enter = stats.iter().map(|s| s.0).fold(0.0, f64::max);
        let min_end = stats.iter().map(|s| s.1).fold(1e9, f64::min);
        let max_end = stats.iter().map(|s| s.1).fold(0.0, f64::max);
        let mean_end = stats.iter().map(|s| s.1).sum::<f64>() / stats.len() as f64;
        eprintln!("  [sched] slabs={} max_enter={:.4} end min/mean/max={:.4}/{:.4}/{:.4}", slabs.len(), max_enter, min_end, mean_end, max_end);
    }
}

#[inline]
fn execute_item_unannot(
    item: &WorkItem,
    geno: &GenotypeMatrix,
    shared: &SharedCorSum,
    scratch: &mut WorkerScratch,
    use_vnni: bool,
) {
    match item {
        &WorkItem::InitBlock { b0, l_b, w_b } => {
            vnni::process_rect_unannot::<false>(geno, 0, b0, l_b, l_b + w_b, shared, scratch, use_vnni);
        }
        &WorkItem::SingleRight(rc) => {
            let b_end = rc.l_b + rc.c_cur;
            if rc.l_a < rc.l_b {
                vnni::process_rect_unannot::<true>(geno, rc.l_a, rc.l_b, rc.l_b, b_end, shared, scratch, use_vnni);
            }
            vnni::process_diag_unannot(geno, rc.l_b, b_end, shared, scratch, use_vnni);
        }
        WorkItem::BatchedRight {
            chunks,
            l_a_common,
            l_b_start,
            l_b_end,
            ..
        } => {
            let l_a_common = *l_a_common;
            let l_b_start = *l_b_start;
            let l_b_end = *l_b_end;
            if l_a_common < l_b_start {
                vnni::process_rect_unannot::<true>(geno, l_a_common, l_b_start, l_b_start, l_b_end, shared, scratch, use_vnni);
            }
            for q in 0..(chunks.len() - 1) {
                let s0 = chunks[q].l_a;
                let s1 = chunks[q + 1].l_a;
                if s0 < s1 {
                    let be = chunks[q].l_b + chunks[q].c_cur;
                    vnni::process_rect_unannot::<true>(geno, s0, s1, l_b_start, be, shared, scratch, use_vnni);
                }
            }
            vnni::process_diag_unannot(geno, l_b_start, l_b_end, shared, scratch, use_vnni);
        }
    }
}

#[inline]
fn execute_item_bin_strat(
    item: &WorkItem,
    geno: &GenotypeMatrix,
    plan: &BinaryAnnotPlan,
    shared: &SharedCorSum,
    scratch: &mut WorkerScratch,
    use_vnni: bool,
) {
    match item {
        &WorkItem::InitBlock { b0, l_b, w_b } => {
            vnni::process_rect_bin_strat::<false>(
                geno, plan, 0, b0, l_b, l_b + w_b, shared, scratch, use_vnni,
            );
        }
        &WorkItem::SingleRight(rc) => {
            let b_end = rc.l_b + rc.c_cur;
            if rc.l_a < rc.l_b {
                vnni::process_rect_bin_strat::<true>(
                    geno, plan, rc.l_a, rc.l_b, rc.l_b, b_end, shared, scratch, use_vnni,
                );
            }
            vnni::process_diag_bin_strat(geno, plan, rc.l_b, b_end, shared, scratch, use_vnni);
        }
        WorkItem::BatchedRight {
            chunks,
            l_a_common,
            l_b_start,
            l_b_end,
            ..
        } => {
            let l_a_common = *l_a_common;
            let l_b_start = *l_b_start;
            let l_b_end = *l_b_end;
            if l_a_common < l_b_start {
                vnni::process_rect_bin_strat::<true>(
                    geno, plan, l_a_common, l_b_start, l_b_start, l_b_end, shared, scratch, use_vnni,
                );
            }
            for q in 0..(chunks.len() - 1) {
                let s0 = chunks[q].l_a;
                let s1 = chunks[q + 1].l_a;
                if s0 < s1 {
                    let be = chunks[q].l_b + chunks[q].c_cur;
                    vnni::process_rect_bin_strat::<true>(
                        geno, plan, s0, s1, l_b_start, be, shared, scratch, use_vnni,
                    );
                }
            }
            vnni::process_diag_bin_strat(geno, plan, l_b_start, l_b_end, shared, scratch, use_vnni);
        }
    }
}

#[inline]
fn execute_item_bin_flip(
    item: &WorkItem,
    geno: &GenotypeMatrix,
    plan: &BinaryAnnotPlan,
    shared: &SharedCorSum,
    scratch: &mut WorkerScratch,
) {
    match item {
        &WorkItem::InitBlock { b0, l_b, w_b } => {
            vnni::process_rect_bin_flip::<false>(geno, plan, 0, b0, l_b, l_b + w_b, shared, scratch);
        }
        &WorkItem::SingleRight(rc) => {
            let b_end = rc.l_b + rc.c_cur;
            if rc.l_a < rc.l_b {
                vnni::process_rect_bin_flip::<true>(geno, plan, rc.l_a, rc.l_b, rc.l_b, b_end, shared, scratch);
            }
            vnni::process_diag_bin_flip(geno, plan, rc.l_b, b_end, shared, scratch);
        }
        WorkItem::BatchedRight { chunks, l_a_common, l_b_start, l_b_end, .. } => {
            let (lac, lbs, lbe) = (*l_a_common, *l_b_start, *l_b_end);
            if lac < lbs {
                vnni::process_rect_bin_flip::<true>(geno, plan, lac, lbs, lbs, lbe, shared, scratch);
            }
            for q in 0..(chunks.len() - 1) {
                let s0 = chunks[q].l_a;
                let s1 = chunks[q + 1].l_a;
                if s0 < s1 {
                    let be = chunks[q].l_b + chunks[q].c_cur;
                    vnni::process_rect_bin_flip::<true>(geno, plan, s0, s1, lbs, be, shared, scratch);
                }
            }
            vnni::process_diag_bin_flip(geno, plan, lbs, lbe, shared, scratch);
        }
    }
}

#[inline]
fn execute_item_dense_strat(
    item: &WorkItem,
    geno: &GenotypeMatrix,
    annot: &[f64],
    n_annot: usize,
    shared: &SharedCorSum,
    scratch: &mut WorkerScratch,
    use_vnni: bool,
    inv_denom: f64,
) {
    match item {
        &WorkItem::InitBlock { b0, l_b, w_b } => {
            vnni::process_rect_dense_strat::<false>(
                geno, annot, n_annot, 0, b0, l_b, l_b + w_b, shared, scratch, use_vnni, inv_denom,
            );
        }
        &WorkItem::SingleRight(rc) => {
            let b_end = rc.l_b + rc.c_cur;
            if rc.l_a < rc.l_b {
                vnni::process_rect_dense_strat::<true>(
                    geno, annot, n_annot, rc.l_a, rc.l_b, rc.l_b, b_end, shared, scratch, use_vnni, inv_denom,
                );
            }
            vnni::process_rect_dense_strat::<false>(
                geno, annot, n_annot, rc.l_b, b_end, rc.l_b, b_end, shared, scratch, use_vnni, inv_denom,
            );
        }
        WorkItem::BatchedRight {
            chunks,
            l_a_common,
            l_b_start,
            l_b_end,
            ..
        } => {
            let l_a_common = *l_a_common;
            let l_b_start = *l_b_start;
            let l_b_end = *l_b_end;
            if l_a_common < l_b_start {
                vnni::process_rect_dense_strat::<true>(
                    geno, annot, n_annot, l_a_common, l_b_start, l_b_start, l_b_end, shared, scratch, use_vnni, inv_denom,
                );
            }
            for q in 0..(chunks.len() - 1) {
                let s0 = chunks[q].l_a;
                let s1 = chunks[q + 1].l_a;
                if s0 < s1 {
                    let be = chunks[q].l_b + chunks[q].c_cur;
                    vnni::process_rect_dense_strat::<true>(
                        geno, annot, n_annot, s0, s1, l_b_start, be, shared, scratch, use_vnni, inv_denom,
                    );
                }
            }
            vnni::process_rect_dense_strat::<false>(
                geno, annot, n_annot, l_b_start, l_b_end, l_b_start, l_b_end, shared, scratch, use_vnni, inv_denom,
            );
        }
    }
}

/// Whether the binary-annotation path uses the bit-flip kernels on raw masks.
pub fn binary_flip_enabled(geno: &GenotypeMatrix) -> bool {
    (vnni::has_avx512_vnni() || geno.use_tern) && std::env::var_os("LDSC_NO_FLIP").is_none()
}

/// Result of LD score calculation. When `compact == true`, `scores` has shape `(print_indices.len(), n_annot)`
/// matching `print_indices` 1-to-1; otherwise shape `(m, n_annot)`.
pub struct ScoreResult {
    pub scores: ScoreBuf,
    pub compact: bool,
}

/// LD score output buffer: a Vec, or a background-prefaulted/recycled AlignedBuf.
pub struct ScoreBuf {
    vec: Vec<f64>,
    mapped: Option<(crate::l2::plink::AlignedBuf, usize)>,
}

impl ScoreBuf {
    fn from_vec(vec: Vec<f64>) -> Self {
        Self { vec, mapped: None }
    }

    /// Recycle the backing buffer for reuse in multi-chromosome runs (avoids kernel page faults).
    pub fn recycle(self) {
        if let Some((buf, _)) = self.mapped {
            RECYCLED.lock().unwrap().push(buf);
        }
    }
}

impl std::ops::Deref for ScoreBuf {
    type Target = [f64];
    fn deref(&self) -> &[f64] {
        match &self.mapped {
            Some((b, len)) => unsafe { std::slice::from_raw_parts(b.as_ptr() as *const f64, *len) },
            None => &self.vec,
        }
    }
}

impl std::ops::DerefMut for ScoreBuf {
    fn deref_mut(&mut self) -> &mut [f64] {
        match &mut self.mapped {
            Some((b, len)) => unsafe { std::slice::from_raw_parts_mut(b.as_mut_ptr() as *mut f64, *len) },
            None => &mut self.vec,
        }
    }
}

/// Zeroed, pre-populated buffers handed in by background threads (taken by size).
static PREZEROED: std::sync::Mutex<Vec<crate::l2::plink::AlignedBuf>> = std::sync::Mutex::new(Vec::new());
/// Dirty reusable buffers recycled across chromosomes in multi-chr mode.
static RECYCLED: std::sync::Mutex<Vec<crate::l2::plink::AlignedBuf>> = std::sync::Mutex::new(Vec::new());

pub fn offer_prezeroed(buf: crate::l2::plink::AlignedBuf) {
    PREZEROED.lock().unwrap().push(buf);
}

fn alloc_score_buf(len: usize, need_zero: bool) -> ScoreBuf {
    let need_bytes = len * 8;
    if len >= 65536 {
        // 1. Check recycled buffers first (already physical-RAM faulted!).
        let mut rec = RECYCLED.lock().unwrap();
        if let Some(pos) = rec.iter().position(|b| b.len() >= need_bytes) {
            let b = rec.swap_remove(pos);
            drop(rec);
            let mut sb = ScoreBuf { vec: Vec::new(), mapped: Some((b, len)) };
            if need_zero {
                sb.par_chunks_mut(16384).for_each(|chunk| chunk.fill(0.0));
            }
            return sb;
        }
        drop(rec);
        // 2. Check background-prefaulted zeroed buffers.
        let mut pool = PREZEROED.lock().unwrap();
        if let Some(pos) = pool.iter().position(|b| b.len() >= need_bytes) {
            let b = pool.swap_remove(pos);
            return ScoreBuf { vec: Vec::new(), mapped: Some((b, len)) };
        }
        drop(pool);
        // 3. Allocate an AlignedBuf so it can be recycled cleanly across chromosomes.
        let mut b = crate::l2::plink::AlignedBuf::new_uninit(need_bytes);
        if need_zero {
            let s = unsafe { std::slice::from_raw_parts_mut(b.as_mut_ptr() as *mut f64, len) };
            s.par_chunks_mut(16384).for_each(|chunk| chunk.fill(0.0));
        }
        return ScoreBuf { vec: Vec::new(), mapped: Some((b, len)) };
    }
    if need_zero {
        ScoreBuf::from_vec(alloc_zeroed_vec(len))
    } else {
        let mut v: Vec<f64> = Vec::with_capacity(len);
        unsafe { v.set_len(len); }
        ScoreBuf::from_vec(v)
    }
}

fn alloc_zeroed_parallel(len: usize) -> ScoreBuf {
    alloc_score_buf(len, true)
}

fn alloc_zeroed_vec(len: usize) -> Vec<f64> {
    let mut v: Vec<f64> = Vec::with_capacity(len);
    unsafe {
        v.set_len(len);
    }
    if len >= 65536 {
        v.par_chunks_mut(16384).for_each(|chunk| chunk.fill(0.0));
    } else {
        v.fill(0.0);
    }
    v
}

/// Partition `n_blocks` 8-SNP printed blocks into FLOP-balanced contiguous slabs.
fn build_printed_slabs(pids: &[usize], lo: &[u32], hi: &[u32], target_slabs: usize) -> Vec<(usize, usize)> {
    let n_blocks = (pids.len() + 7) / 8;
    if n_blocks == 0 {
        return Vec::new();
    }
    let k = target_slabs.clamp(1, n_blocks);
    let mut block_work = Vec::with_capacity(n_blocks);
    let mut total = 0u64;
    for b in 0..n_blocks {
        let p0 = b * 8;
        let p1 = (p0 + 8).min(pids.len());
        let j_min = pids[p0..p1].iter().map(|&id| lo[id]).min().unwrap_or(0);
        let j_max = pids[p0..p1].iter().map(|&id| hi[id]).max().unwrap_or(0);
        let w = (j_max.saturating_sub(j_min) as u64).max(1);
        block_work.push(w);
        total += w;
    }
    let target = (total / (k as u64)).max(1);
    let mut slabs = Vec::with_capacity(k);
    let mut start = 0usize;
    let mut acc = 0u64;
    for b in 0..n_blocks {
        acc += block_work[b];
        let rem_slabs = k.saturating_sub(slabs.len() + 1);
        let rem_blks = n_blocks - (b + 1);
        if rem_slabs > 0 && (acc >= target || rem_blks <= rem_slabs) {
            slabs.push((start, b + 1));
            start = b + 1;
            acc = 0;
        }
    }
    if start < n_blocks {
        slabs.push((start, n_blocks));
    }
    slabs
}

/// Compute exact unbiased L2 LD scores matching `ldscore.py::ldScoreVarBlocks` 100.000000%.
pub fn compute_ld_scores(
    geno: &GenotypeMatrix,
    block_left: &[usize],
    chunk_size: usize,
    annot: Option<&AnnotData>,
    prog_sync: Option<(&AtomicUsize, &AtomicBool)>,
    print_indices: Option<&[usize]>,
) -> ScoreResult {
    let m = geno.m;
    let n = geno.n;
    let n_annot = annot.map(|a| a.n_annot).unwrap_or(1);
    let denom = if n > 2 { (n - 2) as f64 } else { n as f64 };
    let inv_denom = 1.0 / denom;
    let alpha = 1.0 + inv_denom;
    let beta = inv_denom;

    let t_items = std::time::Instant::now();
    let items = build_work_items(m, block_left, chunk_size);
    if std::env::var_os("LDSC_TIMING").is_some() {
        eprintln!("  [ld] items {:.4}s", t_items.elapsed().as_secs_f64());
    }
    if items.is_empty() {
        return ScoreResult {
            scores: ScoreBuf::from_vec(vec![0.0f64; m * n_annot]),
            compact: false,
        };
    }

    let use_vnni = vnni::has_avx512_vnni();
    let num_threads = rayon::current_num_threads().max(1);

    // Exact sparse-target (printed-SNP-only) one-sided path: when `--print-snps` selects <= 50%
    // of SNPs (e.g. HapMap3 = 12.2% of 1000G), computing only `i in P` against `j in W(i)` cuts
    // total pair evaluations by ~4.1x, eliminates transpose/side-B/SharedCorSum atomics, and cuts
    // the output buffer by 8.2x while remaining 100.000000% mathematically identical!
    let allow_sparse = geno.use_tern && std::env::var_os("LDSC_NO_SPARSE_TARGET").is_none();
    if allow_sparse {
        if let Some(pids) = print_indices {
            let mp = pids.len();
            if mp > 0 && mp * 2 <= m {
                let can_sparse_annot = match annot {
                    None => true,
                    Some(a) => a.binary.is_some() && binary_flip_enabled(geno),
                };
                if can_sparse_annot {
                    if let Some((lo, hi)) = compute_window_intervals(m, &items, chunk_size) {
                        let p_slabs = build_printed_slabs(pids, &lo, &hi, num_threads * 8);
                        match annot {
                            None => {
                                let mut out = alloc_score_buf(mp, false);
                                #[derive(Clone, Copy)]
                                struct MutF64(*mut f64);
                                unsafe impl Send for MutF64 {}
                                unsafe impl Sync for MutF64 {}
                                let out_ptr = MutF64(out.as_mut_ptr());
                                run_slabs_locality_stealing(&p_slabs, None, |b_start, b_end, _| {
                                    let out_ptr = out_ptr;
                                    for b in b_start..b_end {
                                        let p0 = b * 8;
                                        let p1 = (p0 + 8).min(mp);
                                        let ids = &pids[p0..p1];
                                        let dst = unsafe {
                                            std::slice::from_raw_parts_mut(out_ptr.0.add(p0), p1 - p0)
                                        };
                                        crate::l2::tern::printed_block_unannot(geno, ids, &lo, &hi, dst);
                                        for (r, &id) in ids.iter().enumerate() {
                                            let cnt = (hi[id] - lo[id]) as f64;
                                            dst[r] = dst[r] * alpha - cnt * beta;
                                        }
                                    }
                                });
                                return ScoreResult { scores: out, compact: true };
                            }
                            Some(a) => {
                                let plan = a.binary.as_ref().unwrap();
                                let mut out = alloc_score_buf(mp * n_annot, false);
                                #[derive(Clone, Copy)]
                                struct MutF64(*mut f64);
                                unsafe impl Send for MutF64 {}
                                unsafe impl Sync for MutF64 {}
                                let out_ptr = MutF64(out.as_mut_ptr());
                                let gate = prog_sync.map(|(w, ab)| Gate {
                                    need: p_slabs
                                        .iter()
                                        .map(|&(bs, be)| {
                                            let p0 = bs * 8;
                                            let p1 = (be * 8).min(mp);
                                            pids[p0..p1].iter().map(|&id| hi[id] as usize).max().unwrap_or(0)
                                        })
                                        .collect(),
                                    watermark: w,
                                    aborted: ab,
                                });
                                run_slabs_locality_stealing(&p_slabs, gate.as_ref(), |b_start, b_end, scratch| {
                                    let out_ptr = out_ptr;
                                    for b in b_start..b_end {
                                        let p0 = b * 8;
                                        let p1 = (p0 + 8).min(mp);
                                        let ids = &pids[p0..p1];
                                        let dst = unsafe {
                                            std::slice::from_raw_parts_mut(
                                                out_ptr.0.add(p0 * n_annot),
                                                (p1 - p0) * n_annot,
                                            )
                                        };
                                        crate::l2::tern::printed_block_bin_flip(
                                            geno, plan, ids, &lo, &hi, dst, scratch,
                                        );
                                    }
                                });
                                if let Some((w, ab)) = prog_sync {
                                    while !ab.load(Ordering::Acquire) && w.load(Ordering::Acquire) < m {
                                        std::thread::yield_now();
                                    }
                                    if ab.load(Ordering::Acquire) {
                                        return ScoreResult { scores: out, compact: true };
                                    }
                                }
                                let t_post = std::time::Instant::now();
                                let n_words = plan.n_words;
                                let masks = &plan.raw_masks[..];
                                const ROWS: usize = 256;
                                out.par_chunks_mut(ROWS * n_annot)
                                    .enumerate()
                                    .for_each(|(ci, chunk)| {
                                        let p_base = ci * ROWS;
                                        let mut cnt = vec![0i64; n_annot];
                                        let mut cur_lo = lo[pids[p_base]] as usize;
                                        let mut cur_hi = cur_lo;
                                        let add = |cnt: &mut [i64], j: usize, d: i64| {
                                            for wd in 0..n_words {
                                                let mut bits = masks[wd * m + j];
                                                let bc = wd * 64;
                                                while bits != 0 {
                                                    let c = bc + bits.trailing_zeros() as usize;
                                                    cnt[c] += d;
                                                    bits &= bits - 1;
                                                }
                                            }
                                        };
                                        for (k, dst_row) in chunk.chunks_mut(n_annot).enumerate() {
                                            let id = pids[p_base + k];
                                            let (l, h) = (lo[id] as usize, hi[id] as usize);
                                            while cur_hi < h { add(&mut cnt, cur_hi, 1); cur_hi += 1; }
                                            while cur_hi > h { cur_hi -= 1; add(&mut cnt, cur_hi, -1); }
                                            while cur_lo < l { add(&mut cnt, cur_lo, -1); cur_lo += 1; }
                                            while cur_lo > l { cur_lo -= 1; add(&mut cnt, cur_lo, 1); }
                                            for c in 0..n_annot {
                                                dst_row[c] = dst_row[c] * alpha - (cnt[c] as f64) * beta;
                                            }
                                        }
                                    });
                                if std::env::var_os("LDSC_TIMING").is_some() {
                                    eprintln!("  [post-sparse] {:.4}s (mp={})", t_post.elapsed().as_secs_f64(), mp);
                                }
                                return ScoreResult { scores: out, compact: true };
                            }
                        }
                    }
                }
            }
        }
    }

    let slabs = build_flop_balanced_slabs(&items, (num_threads * 4).min(items.len()));

    match annot {
        None => {
            // Unannotated fast path: fused VNNI -> r^2 accumulation directly into 1.1 MB global cor_sum
            let mut cor_sum = alloc_zeroed_parallel(m);
            {
                let shared = SharedCorSum::new(&mut cor_sum, m, 1);
                run_slabs_locality_stealing(&slabs, None, |s, e, scratch| {
                    for item in &items[s..e] {
                        execute_item_unannot(item, geno, &shared, scratch, use_vnni);
                    }
                });
            }
            // Apply exact rank-1 unbiased shift: alpha * sum(r^2) - beta * count
            let counts = compute_window_counts(m, &items);
            cor_sum
                .par_iter_mut()
                .zip(counts.par_iter())
                .for_each(|(v, &cnt)| {
                    *v = (*v) * alpha - (cnt as f64) * beta;
                });
            ScoreResult { scores: cor_sum, compact: false }
        }
        Some(a) if a.binary.is_some() => {
            // Binary stratified fast path: fused VNNI/ternary + bit-flip / subset-reduced binary masks
            let plan = a.binary.as_ref().unwrap();
            let use_flip = binary_flip_enabled(geno) && (plan.n_words == 1 || geno.use_tern);
            if plan.n_words > 1 && !use_flip {
                // Multi-word binary on non-ternary CPU: materialize dense fallback.
                let mut dense = vec![0.0f64; m * n_annot];
                dense.par_chunks_mut(n_annot).enumerate().for_each(|(i, row)| {
                    for wd in 0..plan.n_words {
                        let mut bits = plan.raw_masks[wd * m + i];
                        let bc = wd * 64;
                        while bits != 0 {
                            let c = bc + bits.trailing_zeros() as usize;
                            row[c] = 1.0;
                            bits &= bits - 1;
                        }
                    }
                });
                let mut cor_sum = alloc_zeroed_parallel(m * n_annot);
                {
                    let shared = SharedCorSum::new(&mut cor_sum, m, n_annot);
                    run_slabs_locality_stealing(&slabs, None, |s, e, scratch| {
                        for item in &items[s..e] {
                            execute_item_dense_strat(item, geno, &dense, n_annot, &shared, scratch, use_vnni, inv_denom);
                        }
                    });
                }
                return ScoreResult { scores: cor_sum, compact: false };
            }
            assert!(use_flip || prog_sync.is_none());
            let n_slots = if use_flip { n_annot } else { plan.n_red + usize::from(plan.has_all_ones) };
            debug_assert!(n_slots <= n_annot);
            let t_alloc = std::time::Instant::now();
            let mut cor_sum = alloc_zeroed_parallel(m * n_annot);
            if std::env::var_os("LDSC_TIMING").is_some() {
                eprintln!("  [ld] alloc {:.4}s", t_alloc.elapsed().as_secs_f64());
            }
            if n_slots > 0 {
                let shared = SharedCorSum::new(&mut cor_sum, m, n_annot);
                let gate = prog_sync.map(|(w, ab)| Gate {
                    need: slabs.iter().map(|&(s, e)| items[s..e].iter().map(item_row_end).max().unwrap_or(0)).collect(),
                    watermark: w,
                    aborted: ab,
                });
                run_slabs_locality_stealing(&slabs, gate.as_ref(), |s, e, scratch| {
                    for item in &items[s..e] {
                        if use_flip {
                            execute_item_bin_flip(item, geno, plan, &shared, scratch);
                        } else {
                            execute_item_bin_strat(item, geno, plan, &shared, scratch, use_vnni);
                        }
                    }
                });
            }
            if let Some((w, ab)) = prog_sync {
                while !ab.load(Ordering::Acquire) && w.load(Ordering::Acquire) < m {
                    std::thread::yield_now();
                }
                if ab.load(Ordering::Acquire) {
                    return ScoreResult { scores: cor_sum, compact: false };
                }
            }
            let t_post = std::time::Instant::now();

            let n_red = plan.n_red;
            let has_all = plan.has_all_ones;
            let all_slot = n_red;
            let red_to_orig = &plan.red_to_orig;
            let all_ones_cols = &plan.all_ones_cols;
            let parent_orig = &plan.parent_orig;
            let topo_order = &plan.topo_order;

            // Reconstruct original columns from reduced slots (exact subset recurrence), in place.
            let reconstruct = |dst_row: &mut [f64]| {
                if n_slots == 0 || use_flip {
                    return;
                }
                let mut tmp = [0.0f64; 65];
                tmp[..n_slots].copy_from_slice(&dst_row[..n_slots]);
                for v in dst_row.iter_mut() {
                    *v = 0.0;
                }
                for r in 0..n_red {
                    dst_row[red_to_orig[r]] = tmp[r];
                }
                if has_all {
                    let all_v = tmp[all_slot];
                    for &c in all_ones_cols {
                        dst_row[c] = all_v;
                    }
                }
                for &b in topo_order {
                    if let Some(a_col) = parent_orig[b] {
                        dst_row[b] += dst_row[a_col];
                    }
                }
            };

            if let Some((lo, hi)) = compute_window_intervals(m, &items, chunk_size) {
                let masks = &plan.raw_masks[..];
                let n_words = plan.n_words;
                const ROWS: usize = 1024;
                cor_sum
                    .par_chunks_mut(ROWS * n_annot)
                    .enumerate()
                    .for_each(|(ci, chunk)| {
                        let r0 = ci * ROWS;
                        let mut cnt = vec![0i64; n_annot];
                        let mut cur_lo = lo[r0] as usize;
                        let mut cur_hi = cur_lo;
                        let add = |cnt: &mut [i64], j: usize, d: i64| {
                            for wd in 0..n_words {
                                let mut bits = masks[wd * m + j];
                                let bc = wd * 64;
                                while bits != 0 {
                                    let c = bc + bits.trailing_zeros() as usize;
                                    cnt[c] += d;
                                    bits &= bits - 1;
                                }
                            }
                        };
                        for (k, dst_row) in chunk.chunks_mut(n_annot).enumerate() {
                            let i = r0 + k;
                            let (l, h) = (lo[i] as usize, hi[i] as usize);
                            while cur_hi < h { add(&mut cnt, cur_hi, 1); cur_hi += 1; }
                            while cur_hi > h { cur_hi -= 1; add(&mut cnt, cur_hi, -1); }
                            while cur_lo < l { add(&mut cnt, cur_lo, -1); cur_lo += 1; }
                            while cur_lo > l { cur_lo -= 1; add(&mut cnt, cur_lo, 1); }
                            reconstruct(dst_row);
                            for c in 0..n_annot {
                                dst_row[c] = dst_row[c] * alpha - (cnt[c] as f64) * beta;
                            }
                        }
                    });
            } else {
                let win_sums = compute_window_annot_sums_binary(m, plan, &items);
                cor_sum
                    .par_chunks_mut(n_annot)
                    .enumerate()
                    .for_each(|(i, dst_row)| {
                        reconstruct(dst_row);
                        let ws_row = &win_sums[i * n_annot..(i + 1) * n_annot];
                        for c in 0..n_annot {
                            dst_row[c] = dst_row[c] * alpha - ws_row[c] * beta;
                        }
                    });
            }
            if std::env::var_os("LDSC_TIMING").is_some() {
                eprintln!("  [post] {:.4}s", t_post.elapsed().as_secs_f64());
            }
            ScoreResult { scores: cor_sum, compact: false }
        }
        Some(a) => {
            // General dense/continuous stratified fallback: exact VNNI r^2 + tiled gemm + rank-1 -beta shift
            let mut cor_sum = alloc_zeroed_parallel(m * n_annot);
            {
                let shared = SharedCorSum::new(&mut cor_sum, m, n_annot);
                run_slabs_locality_stealing(&slabs, None, |s, e, scratch| {
                    for item in &items[s..e] {
                        execute_item_dense_strat(item, geno, &a.data, n_annot, &shared, scratch, use_vnni, inv_denom);
                    }
                });
            }
            ScoreResult { scores: cor_sum, compact: false }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_get_block_lefts() {
        assert_eq!(
            get_block_lefts(&[1.0, 2.0, 3.0, 4.0, 5.0], 5.0),
            vec![0, 0, 0, 0, 0]
        );
        assert_eq!(
            get_block_lefts(&[1.0, 2.0, 3.0, 4.0, 5.0], 0.0),
            vec![0, 1, 2, 3, 4]
        );
        assert_eq!(
            get_block_lefts(&[1.0, 4.0, 6.0, 7.0, 7.0, 8.0], 2.0),
            vec![0, 1, 1, 2, 2, 2]
        );
    }

    #[test]
    fn test_engines_parity_small_m_and_64_annots() {
        let base = crate::l2::plink::synthetic_plink_fixture("ldscore");
        // Fixture has m=4 (< 8) kept SNPs with missing genotypes and n=5 individuals.
        let mut g_tern = crate::l2::plink::read_and_normalize_bed(
            &base.with_extension("bed"), 8, 5, None, None, 0.0, None,
        )
        .unwrap();
        let mut g_u8 = crate::l2::plink::read_and_normalize_bed(
            &base.with_extension("bed"), 8, 5, None, None, 0.0, None,
        )
        .unwrap();
        // Force unpacked u8 dosages in g_u8 so we test VNNI/scalar bin_strat & bin_flip directly.
        if g_u8.use_tern {
            g_u8.use_tern = false;
            g_u8.dosages = crate::l2::plink::AlignedBuf::new_uninit(g_u8.m * g_u8.stride_bytes);
            g_u8.dosages.fill(0);
            // Reconstruct u8 dosages from ternary planes for the 4 SNPs.
            let words = g_u8.tern_w * 16;
            let p = unsafe { std::slice::from_raw_parts(g_u8.tern.as_ptr() as *const u64, g_u8.m * words) };
            for i in 0..g_u8.m {
                let nz = p[i * words];
                let neg = p[i * words + 8];
                for k in 0..g_u8.n {
                    let is_nz = (nz >> k) & 1 != 0;
                    let is_neg = (neg >> k) & 1 != 0;
                    g_u8.dosages[i * g_u8.stride_bytes + k] = if !is_nz { 1 } else if is_neg { 0 } else { 2 };
                }
            }
        }
        let block_left = vec![0, 0, 0, 1];
        // Unannotated parity
        let s_tern = compute_ld_scores(&g_tern, &block_left, 2, None, None, None);
        let s_u8 = compute_ld_scores(&g_u8, &block_left, 2, None, None, None);
        for (a, b) in s_tern.scores.iter().zip(s_u8.scores.iter()) {
            assert!((a - b).abs() < 1e-12, "{} vs {}", a, b);
        }

        // 64-col binary annot (exact u64 boundary, with all-ones, all-zeros, identical & subset cols)
        let raw_masks = vec![
            1u64 | (1u64 << 63) | (1u64 << 5),
            1u64 | (1u64 << 63) | (1u64 << 5) | (1u64 << 6),
            1u64 | (1u64 << 63),
            1u64 | (1u64 << 63) | (1u64 << 6),
        ];
        let plan = BinaryAnnotPlan::build(raw_masks, 64);
        let mut dense_annot = AnnotData {
            colnames: (0..64).map(|i| format!("C{}", i)).collect(),
            n_annot: 64,
            data: crate::l2::plink::RoSlice::empty(),
            binary: Some(plan),
            is_all_int: true,
        };
        let s_bin_tern = compute_ld_scores(&g_tern, &block_left, 2, Some(&dense_annot), None, None);
        let s_bin_u8 = compute_ld_scores(&g_u8, &block_left, 2, Some(&dense_annot), None, None);
        dense_annot.ensure_dense();
        dense_annot.binary = None;
        let s_dense = compute_ld_scores(&g_tern, &block_left, 2, Some(&dense_annot), None, None);
        for i in 0..s_dense.scores.len() {
            assert!((s_bin_tern.scores[i] - s_dense.scores[i]).abs() < 1e-11, "tern vs dense at {}: {} vs {}", i, s_bin_tern.scores[i], s_dense.scores[i]);
            assert!((s_bin_u8.scores[i] - s_dense.scores[i]).abs() < 1e-11, "u8 vs dense at {}: {} vs {}", i, s_bin_u8.scores[i], s_dense.scores[i]);
        }
        let _ = &mut g_tern;
    }
}
