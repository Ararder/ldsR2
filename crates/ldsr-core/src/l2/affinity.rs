//! Topology-aware thread pinning (Linux): spread worker threads evenly across L3 domains (CCDs),
//! one thread per physical core before using SMT siblings, with consecutive worker indices on the
//! same L3 so that contiguous slab partitions share an L3 slice. Disable with `LDSC_NO_PIN=1`.

#[cfg(target_os = "linux")]
mod imp {
    use std::collections::BTreeMap;

    #[repr(C)]
    struct CpuSet {
        bits: [u64; 16], // 1024 CPUs
    }

    extern "C" {
        fn sched_getaffinity(pid: i32, cpusetsize: usize, mask: *mut CpuSet) -> i32;
        fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const CpuSet) -> i32;
    }

    fn read_trim(path: &str) -> Option<String> {
        std::fs::read_to_string(path).ok().map(|s| s.trim().to_owned())
    }

    fn first_cpu_of_list(list: &str) -> Option<usize> {
        list.split(|c| c == ',' || c == '-').next()?.parse().ok()
    }

    /// Returns the ordered CPU assignment for `n_threads` workers, or `None` if pinning is not sensible.
    pub fn plan(n_threads: usize) -> Option<Vec<Vec<usize>>> {
        if std::env::var_os("LDSC_NO_PIN").is_some() || n_threads <= 1 {
            return None;
        }
        let mut set = CpuSet { bits: [0; 16] };
        if unsafe { sched_getaffinity(0, std::mem::size_of::<CpuSet>(), &mut set) } != 0 {
            return None;
        }
        let allowed: Vec<usize> = (0..1024)
            .filter(|&c| (set.bits[c / 64] >> (c % 64)) & 1 == 1)
            .collect();
        if n_threads > allowed.len() {
            return None;
        }
        // Group allowed CPUs: L3 domain -> physical core -> [logical cpus]
        let mut l3: BTreeMap<usize, BTreeMap<usize, Vec<usize>>> = BTreeMap::new();
        for &c in &allowed {
            let base = format!("/sys/devices/system/cpu/cpu{}", c);
            let l3_id = read_trim(&format!("{}/cache/index3/shared_cpu_list", base))
                .and_then(|s| first_cpu_of_list(&s))
                .unwrap_or(0);
            let core_id = read_trim(&format!("{}/topology/thread_siblings_list", base))
                .and_then(|s| first_cpu_of_list(&s))
                .unwrap_or(c);
            l3.entry(l3_id).or_default().entry(core_id).or_default().push(c);
        }
        // Per L3 domain: CPU order = first SMT thread of every core, then second, ...
        let domains: Vec<Vec<usize>> = l3
            .values()
            .map(|cores| {
                let max_smt = cores.values().map(|v| v.len()).max().unwrap_or(1);
                let mut order = Vec::new();
                for k in 0..max_smt {
                    for cpus in cores.values() {
                        if let Some(&c) = cpus.get(k) {
                            order.push(c);
                        }
                    }
                }
                order
            })
            .collect();
        let n_dom = domains.len().max(1);
        // Balanced contiguous split of thread indices over domains (respecting domain capacity).
        let mut quota = vec![0usize; n_dom];
        let mut remaining = n_threads;
        while remaining > 0 {
            let mut progressed = false;
            for d in 0..n_dom {
                if remaining == 0 {
                    break;
                }
                if quota[d] < domains[d].len() {
                    quota[d] += 1;
                    remaining -= 1;
                    progressed = true;
                }
            }
            if !progressed {
                return None;
            }
        }
        // Affinity mask per worker: when there is at most one worker per physical core, allow the
        // worker on both SMT siblings of its core (robust to other load); otherwise allow the whole
        // L3 domain. `LDSC_PIN_MODE=cpu` forces strict single-CPU pinning.
        let n_phys: usize = l3.values().map(|c| c.len()).sum();
        let mode = std::env::var("LDSC_PIN_MODE").unwrap_or_default();
        let dom_list: Vec<&BTreeMap<usize, Vec<usize>>> = l3.values().collect();
        let mut out = Vec::with_capacity(n_threads);
        for d in 0..n_dom {
            for &cpu in &domains[d][..quota[d]] {
                let mask = if mode == "cpu" {
                    vec![cpu]
                } else if n_threads <= n_phys && mode != "l3" {
                    dom_list[d]
                        .values()
                        .find(|v| v.contains(&cpu))
                        .cloned()
                        .unwrap_or_else(|| vec![cpu])
                } else {
                    domains[d].clone()
                };
                out.push(mask);
            }
        }
        Some(out)
    }

    pub fn pin_current(cpus: &[usize]) {
        let mut set = CpuSet { bits: [0; 16] };
        for &cpu in cpus {
            set.bits[cpu / 64] |= 1u64 << (cpu % 64);
        }
        unsafe {
            let _ = sched_setaffinity(0, std::mem::size_of::<CpuSet>(), &set);
        }
    }
}

#[cfg(target_os = "linux")]
pub use imp::{pin_current, plan};

#[cfg(not(target_os = "linux"))]
pub fn plan(_n: usize) -> Option<Vec<Vec<usize>>> {
    None
}

#[cfg(not(target_os = "linux"))]
pub fn pin_current(_cpus: &[usize]) {}
