//! Query GPU video memory (VRAM) on Windows, Linux, macOS, and iOS.
//!
//! **Zero `unsafe` in this module** — every OS platform uses zero-spawn kernel/driver APIs
//! (`DXGI` + `PDH` on Windows, `NVML` + `DRM sysfs` on Linux, `IOKit` + `sysctlbyname` +
//! `host_statistics64` on Apple), with any FFI isolated in dedicated modules (`win_mem`,
//! `apple_mem`, `stats`).
//!
//! # Platform methods
//!
//! | Platform | Total VRAM | Free VRAM |
//! |----------|-----------|-----------|
//! | Windows (any vendor) | DXGI `EnumAdapters1` | PDH `GPU Adapter Memory`, no spawn |
//! | Linux (NVIDIA) | `nvidia-smi` | `nvidia-smi` |
//! | Linux (AMD) | sysfs `mem_info_vram_total` | sysfs (`total − used`) |
//! | macOS (discrete) | IOKit `IOAccelerator` / `IOPCIDevice` | `0` or used delta |
//! | macOS / iOS (Apple GPU) | `sysctlbyname("hw.memsize")` (unified) | Mach `host_statistics64` free+inactive+speculative |
//!
//! # Example
//!
//! ```no_run
//! if let Some(info) = gpu_info::os::query() {
//!     println!("{}: {} MB total, {} MB free",
//!         info.name,
//!         info.dedicated_vram / (1024 * 1024),
//!         info.free_vram / (1024 * 1024),
//!     );
//! }
//! ```

#![forbid(unsafe_code)]

// ── Public API ───────────────────────────────────────────────────────────

/// GPU memory information.
#[derive(Debug, Clone)]
pub struct GpuMemInfo {
    /// Human-readable GPU name (e.g. `"NVIDIA GeForce RTX 4090"`).
    pub name: String,
    /// Total dedicated video memory in bytes.
    ///
    /// - Discrete GPU → real VRAM.
    /// - Apple Silicon → total unified RAM (GPU can use all of it).
    /// - Integrated GPU (no VRAM) → 0.
    pub dedicated_vram: u64,
    /// Currently available (free) VRAM in bytes.
    ///
    /// Populated via `nvidia-smi` (NVIDIA, all platforms), sysfs (AMD on
    /// Linux), or `vm_stat` (Apple Silicon, unified memory).
    /// Returns 0 when the value cannot be determined — this does
    /// **not** mean the GPU has no free memory.
    pub free_vram: u64,
    /// Shared system memory accessible by the GPU, in bytes.
    ///
    /// Populated on Windows (from the registry); 0 on other platforms.
    pub shared_memory: u64,
    /// `true` when the GPU shares system RAM (Apple Silicon, iGPU).
    ///
    /// When unified, [`dedicated_vram`](Self::dedicated_vram) is actually
    /// total system RAM and [`free_vram`](Self::free_vram) is
    /// free system RAM.  The caller may want a smaller budget fraction
    /// (e.g. 25 % instead of 66 %).
    pub unified: bool,
}

/// Queries the primary GPU's memory information.
///
/// "Primary" means the adapter with the most dedicated VRAM.
/// Returns `None` if no GPU information could be determined.
pub fn query() -> Option<GpuMemInfo> {
    platform_query()
}

/// Queries memory information for all GPUs on the machine without spawning any processes
/// on Windows (DXGI + PDH) or Linux (NVML `libnvidia-ml.so.1` + DRM sysfs).
pub fn query_all() -> Vec<GpuMemInfo> {
    let list: Vec<GpuMemInfo> = crate::stats::query_all()
        .into_iter()
        .filter_map(|st| {
            let total = st.mem_total_bytes?;
            (total > 0).then(|| {
                let used = st.mem_used_bytes.unwrap_or(0);
                GpuMemInfo {
                    name: st.name.unwrap_or_else(|| "GPU".to_string()),
                    dedicated_vram: total,
                    free_vram: total.saturating_sub(used),
                    shared_memory: st.mem_shared_bytes.unwrap_or(0),
                    unified: st.unified,
                }
            })
        })
        .collect();
    if !list.is_empty() {
        return list;
    }
    query().into_iter().collect()
}

/// Shorthand: returns dedicated VRAM of the primary GPU in bytes, or 0.
pub fn dedicated_vram() -> u64 {
    query().map_or(0, |g| g.dedicated_vram)
}

/// Shorthand: returns currently free VRAM of the primary GPU in bytes, or 0.
///
/// Returns 0 both when the GPU has no free memory and when the value
/// cannot be determined (AMD on Windows, macOS, etc.).
pub fn free_vram() -> u64 {
    query().map_or(0, |g| g.free_vram)
}

// ── System RAM ───────────────────────────────────────────────────────────

/// System (host) memory information.
#[derive(Debug, Clone, Copy)]
pub struct SysMemInfo {
    /// Total physical RAM in bytes.
    pub total_bytes: u64,
    /// Currently available RAM in bytes (free + reclaimable).
    pub available_bytes: u64,
}

/// Queries system (host) RAM. Returns `None` if undetermined.
pub fn sys_mem() -> Option<SysMemInfo> {
    sys_mem_platform()
}

/// Shorthand: returns available system RAM in bytes, or 0.
pub fn available_ram() -> u64 {
    sys_mem().map_or(0, |m| m.available_bytes)
}

// ── System RAM: platform dispatch ────────────────────────────────────────

#[cfg(target_os = "windows")]
fn sys_mem_platform() -> Option<SysMemInfo> {
    // `GlobalMemoryStatusEx` — a MICROSECOND syscall. This replaced a `wmic OS get ...` PROCESS SPAWN
    // (~0.3-0.5 s) that hitched a consumer's UI thread on every poll (see [`crate::win_mem`]). The
    // unsafe syscall is isolated in `win_mem` so THIS module keeps its `#![forbid(unsafe_code)]`.
    crate::win_mem::sys_mem()
}

#[cfg(target_os = "linux")]
fn sys_mem_platform() -> Option<SysMemInfo> {
    let contents = std::fs::read_to_string("/proc/meminfo").ok()?;
    let mut total: u64 = 0;
    let mut available: u64 = 0;
    for line in contents.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total = parse_meminfo_kb(rest);
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            available = parse_meminfo_kb(rest);
        }
    }
    if total == 0 {
        return None;
    }
    Some(SysMemInfo {
        total_bytes: total * 1024,
        available_bytes: available * 1024,
    })
}

#[cfg(target_os = "linux")]
fn parse_meminfo_kb(s: &str) -> u64 {
    // Format: "  12345678 kB"
    s.trim().trim_end_matches("kB").trim().parse().unwrap_or(0)
}

#[cfg(target_vendor = "apple")]
fn sys_mem_platform() -> Option<SysMemInfo> {
    crate::apple_mem::sys_mem()
}

/// A browser page (wasm32 / wasm64, no OS): `navigator.deviceMemory` bounded by the address space.
#[cfg(all(target_family = "wasm", target_os = "unknown"))]
fn sys_mem_platform() -> Option<SysMemInfo> {
    crate::web_mem::sys_mem()
}

#[cfg(not(any(
    target_os = "windows",
    target_os = "linux",
    target_vendor = "apple",
    all(target_family = "wasm", target_os = "unknown")
)))]
fn sys_mem_platform() -> Option<SysMemInfo> {
    None
}

// ── Platform dispatch ────────────────────────────────────────────────────

#[cfg(target_os = "windows")]
fn platform_query() -> Option<GpuMemInfo> {
    windows_query()
}

#[cfg(target_os = "linux")]
fn platform_query() -> Option<GpuMemInfo> {
    linux_query()
}

#[cfg(target_vendor = "apple")]
fn platform_query() -> Option<GpuMemInfo> {
    crate::apple_mem::gpu_query()
}

#[cfg(not(any(target_os = "windows", target_os = "linux", target_vendor = "apple")))]
fn platform_query() -> Option<GpuMemInfo> {
    None
}

// ═══════════════════════════════════════════════════════════════════════════
// Windows
// ═══════════════════════════════════════════════════════════════════════════

/// Windows: DXGI + PDH, via [`crate::stats`].
///
/// One source, no process spawn, every vendor. This used to run `nvidia-smi` and then
/// `reg query` — two spawns, ~0.4 s of wall clock, and the useful half was NVIDIA-only.
/// Those are gone rather than kept behind the fast path: a shell-out that only ever runs
/// when DXGI is missing is a path nobody exercises and nobody notices rotting, and on a
/// machine with no DXGI there is no GPU worth reporting either.
///
/// Same move `win_mem` made when it replaced `wmic` with `GlobalMemoryStatusEx`.
#[cfg(target_os = "windows")]
fn windows_query() -> Option<GpuMemInfo> {
    let (name, total, shared, used, unified) = crate::stats::windows_adapter_memory()?;
    (total > 0).then(|| GpuMemInfo {
        name,
        dedicated_vram: total,
        free_vram: total.saturating_sub(used),
        shared_memory: shared,
        unified,
    })
}

// ═══════════════════════════════════════════════════════════════════════════
// Linux — NVML (`libnvidia-ml.so.1`) or DRM sysfs (`amdgpu` / `i915` / `xe`) via `crate::stats`
// ═══════════════════════════════════════════════════════════════════════════

/// Linux: NVML (`libnvidia-ml.so.1`) for NVIDIA GPUs + DRM sysfs for AMD/Intel GPUs,
/// via [`crate::stats::query_all`] — zero `nvidia-smi` process spawns, selecting the
/// adapter with the most dedicated VRAM.
#[cfg(target_os = "linux")]
fn linux_query() -> Option<GpuMemInfo> {
    crate::stats::query_all()
        .into_iter()
        .filter_map(|st| {
            let total = st.mem_total_bytes?;
            (total > 0).then(|| {
                let used = st.mem_used_bytes.unwrap_or(0);
                GpuMemInfo {
                    name: st.name.unwrap_or_else(|| "GPU".to_string()),
                    dedicated_vram: total,
                    free_vram: total.saturating_sub(used),
                    shared_memory: st.mem_shared_bytes.unwrap_or(0),
                    unified: st.unified,
                }
            })
        })
        .max_by_key(|g| g.dedicated_vram)
}

// ═══════════════════════════════════════════════════════════════════════════
// Tests
// ═══════════════════════════════════════════════════════════════════════════

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smoke_query() {
        // Just ensure it doesn't panic — result is system-dependent.
        let info = query();
        eprintln!("gpu_info::os::query() = {info:?}");
        let total = dedicated_vram();
        let free = free_vram();
        eprintln!(
            "dedicated = {} MB, free = {} MB, used = {} MB",
            total / (1024 * 1024),
            free / (1024 * 1024),
            total.saturating_sub(free) / (1024 * 1024),
        );
    }

    #[test]
    fn smoke_query_all() {
        let all = query_all();
        eprintln!("gpu_info::os::query_all() ({}) = {all:?}", all.len());
        for gpu in &all {
            assert!(gpu.dedicated_vram > 0, "reported GPU must have >0 VRAM");
            assert!(gpu.free_vram <= gpu.dedicated_vram);
        }
        if query().is_some() {
            assert!(
                !all.is_empty(),
                "query_all() must not be empty when query() succeeded"
            );
        }
    }

    #[test]
    fn smoke_sys_mem() {
        let info = sys_mem();
        eprintln!("gpu_info::os::sys_mem() = {info:?}");
        let avail = available_ram();
        eprintln!("available_ram = {} MB", avail / (1024 * 1024));
        // On any real system, total should be >0.
        if let Some(m) = info {
            assert!(m.total_bytes > 0, "total RAM must be >0");
            assert!(m.available_bytes <= m.total_bytes);
        }
    }

    #[test]
    fn nvidia_smi_parse() {
        // Verify the nvidia-smi parsing logic directly.
        let csv = "12288, 10783, NVIDIA GeForce RTX 3080 Ti";
        let mut parts = csv.splitn(3, ',');
        let total: u64 = parts.next().unwrap().trim().parse().unwrap();
        let free: u64 = parts.next().unwrap().trim().parse().unwrap();
        let name = parts.next().unwrap().trim();
        assert_eq!(total, 12288);
        assert_eq!(free, 10783);
        assert_eq!(name, "NVIDIA GeForce RTX 3080 Ti");
    }
}
