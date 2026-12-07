//! Apple (macOS + iOS) system-RAM and GPU-memory queries via Darwin syscalls — zero process spawns.
//!
//! Replaces the legacy `system_profiler` / `sysctl` / `vm_stat` `Command` shells in [`crate::os`]
//! so repeated UI-thread polls (and App Sandbox / iOS bundles where child utilities are absent
//! or disallowed) execute in microseconds via `sysctlbyname` + Mach `host_statistics64` (and
//! IOKit `IOAccelerator` on macOS). Unsafe FFI is confined here so [`crate::os`] keeps
//! `#![forbid(unsafe_code)]`.

use std::ptr;

use crate::os::{GpuMemInfo, SysMemInfo};

unsafe extern "C" {
    fn mach_host_self() -> libc::mach_port_t;
    fn host_page_size(
        host: libc::mach_port_t,
        page_size: *mut libc::vm_size_t,
    ) -> libc::kern_return_t;
}

#[cfg(any(
    target_os = "ios",
    target_os = "tvos",
    target_os = "watchos",
    target_os = "visionos"
))]
unsafe extern "C" {
    fn os_proc_available_memory() -> usize;
}

/// Physical RAM installed (`hw.memsize`), in bytes.
pub(crate) fn sysctl_memsize() -> Option<u64> {
    let mut total: u64 = 0;
    let mut len = std::mem::size_of::<u64>();
    // SAFETY: `c"hw.memsize"` is NUL-terminated; `total` and `len` are valid writable buffers.
    let rc = unsafe {
        libc::sysctlbyname(
            c"hw.memsize".as_ptr(),
            (&raw mut total).cast::<libc::c_void>(),
            &raw mut len,
            ptr::null_mut(),
            0,
        )
    };
    (rc == 0 && len == std::mem::size_of::<u64>() && total > 0).then_some(total)
}

/// Kernel VM page size (matching `vm_stat`'s `page size of ... bytes` on both Apple Silicon and Intel).
fn vm_page_size_bytes(host: libc::mach_port_t) -> Option<u64> {
    let mut page_size: libc::vm_size_t = 0;
    // SAFETY: `host` is the host port from `mach_host_self()` and `page_size` is valid for writes.
    let kr = unsafe { host_page_size(host, &raw mut page_size) };
    if kr == libc::KERN_SUCCESS && page_size > 0 {
        return Some(page_size as u64);
    }
    // SAFETY: `sysconf(_SC_PAGESIZE)` is a read-only POSIX query.
    let sc = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    (sc > 0).then_some(sc as u64)
}

/// Combines device-wide reclaimable RAM (`host_available_bytes`) with iOS per-process
/// jetsam headroom (`os_proc_available_memory()`).
///
/// When `jetsam_available_bytes > 0`, caps `host_available_bytes` to the process's remaining
/// dirty-memory budget (or uses `jetsam_available_bytes` directly if `host_statistics64` failed).
/// When `jetsam_available_bytes == 0` (non-app binary such as a test runner, simulator quirk, or
/// limit already reached), falls back conservatively to half of `host_available_bytes`.
#[cfg(any(
    test,
    target_os = "ios",
    target_os = "tvos",
    target_os = "watchos",
    target_os = "visionos"
))]
fn cap_ios_available_memory(
    total_bytes: u64,
    host_available_bytes: u64,
    jetsam_available_bytes: usize,
) -> u64 {
    let jetsam = u64::try_from(jetsam_available_bytes)
        .unwrap_or(u64::MAX)
        .min(total_bytes);
    if jetsam > 0 {
        if host_available_bytes > 0 {
            host_available_bytes.min(jetsam)
        } else {
            jetsam
        }
    } else {
        (host_available_bytes / 2).min(total_bytes)
    }
}

/// Total + reclaimable/free physical RAM via `sysctlbyname("hw.memsize")` + Mach `host_statistics64`
/// (capped by `os_proc_available_memory()` jetsam headroom on iOS/tvOS/watchOS/visionOS).
///
/// Counts `(free + inactive + speculative) * page_size`, matching Apple's `vm_stat` reclaimable-RAM
/// model on unified-memory Macs, iPhones, and iPads without spawning any child processes.
pub fn sys_mem() -> Option<SysMemInfo> {
    let total_bytes = sysctl_memsize()?;
    // SAFETY: `mach_host_self()` returns the process host control port (no allocation).
    let host = unsafe { mach_host_self() };
    let page_size = vm_page_size_bytes(host).unwrap_or(0);
    let host_available = if page_size == 0 {
        0
    } else {
        // SAFETY: `vm_statistics64` is a plain C struct; zero-init is valid before kernel fill.
        let mut stats: libc::vm_statistics64 = unsafe { std::mem::zeroed() };
        let mut count = libc::HOST_VM_INFO64_COUNT;
        // SAFETY: `stats` is aligned/sized for `HOST_VM_INFO64_COUNT` `integer_t`s.
        let kr = unsafe {
            libc::host_statistics64(
                host,
                libc::HOST_VM_INFO64,
                (&raw mut stats).cast::<libc::integer_t>(),
                &raw mut count,
            )
        };
        if kr == libc::KERN_SUCCESS {
            // Read `#[repr(packed)]` fields by value (never by reference).
            let free_pages = u64::from(stats.free_count);
            let inactive_pages = u64::from(stats.inactive_count);
            let speculative_pages = u64::from(stats.speculative_count);
            free_pages
                .saturating_add(inactive_pages)
                .saturating_add(speculative_pages)
                .saturating_mul(page_size)
                .min(total_bytes)
        } else {
            0
        }
    };

    #[cfg(any(
        target_os = "ios",
        target_os = "tvos",
        target_os = "watchos",
        target_os = "visionos"
    ))]
    let available_bytes = {
        // SAFETY: `os_proc_available_memory()` is a thread-safe process-local libSystem query.
        let jetsam = unsafe { os_proc_available_memory() };
        cap_ios_available_memory(total_bytes, host_available, jetsam)
    };
    #[cfg(not(any(
        target_os = "ios",
        target_os = "tvos",
        target_os = "watchos",
        target_os = "visionos"
    )))]
    let available_bytes = host_available;

    Some(SysMemInfo {
        total_bytes,
        available_bytes,
    })
}

/// Default Metal device `(name, has_unified_memory)` when Metal is active.
fn default_metal_info() -> Option<(String, bool)> {
    use objc2_metal::MTLDevice;
    let dev = objc2_metal::MTLCreateSystemDefaultDevice()?;
    let name = dev.name().to_string();
    let unified = dev.hasUnifiedMemory();
    Some((name, unified))
}

#[cfg(any(test, target_os = "macos"))]
fn default_metal_name() -> Option<String> {
    default_metal_info().and_then(|(name, _)| (!name.is_empty()).then_some(name))
}

/// Selects macOS GPU memory info from IOKit `GpuStats` entries.
///
/// Returns `None` when `stats` has no eligible adapter (caller may fall back to Metal default
/// device), `Some(None)` when a discrete GPU's VRAM cannot be read (so callers do NOT fall
/// through to reporting system RAM as `unified: true`), or `Some(Some(info))` on success.
#[cfg(any(test, target_os = "macos"))]
fn select_macos_gpu_mem(
    stats: &[crate::stats::GpuStats],
    sys: Option<SysMemInfo>,
    fallback_name: impl FnOnce() -> Option<String>,
) -> Option<Option<GpuMemInfo>> {
    let best = stats
        .iter()
        .filter(|s| s.mem_total_bytes.unwrap_or(0) > 0 || !s.unified)
        .max_by_key(|s| {
            if s.unified {
                sys.map_or(s.mem_total_bytes.unwrap_or(0), |m| m.total_bytes)
            } else {
                s.mem_total_bytes.unwrap_or(0)
            }
        })?;

    if best.unified {
        let total = sys.map_or(best.mem_total_bytes.unwrap_or(0), |m| m.total_bytes);
        let free = sys.map_or(0, |m| m.available_bytes);
        if total > 0 {
            return Some(Some(GpuMemInfo {
                name: best
                    .name
                    .clone()
                    .or_else(fallback_name)
                    .unwrap_or_else(|| "Apple GPU".to_string()),
                dedicated_vram: total,
                free_vram: free,
                shared_memory: 0,
                unified: true,
            }));
        }
        return Some(None);
    }

    // Discrete GPU: never fall through to `unified: true` with system RAM when VRAM is unreadable.
    let Some(total) = best.mem_total_bytes.filter(|&v| v > 0) else {
        return Some(None);
    };
    let free = best
        .mem_used_bytes
        .map_or(0, |used| total.saturating_sub(used));
    Some(Some(GpuMemInfo {
        name: best
            .name
            .clone()
            .or_else(fallback_name)
            .unwrap_or_else(|| "Discrete GPU".to_string()),
        dedicated_vram: total,
        free_vram: free,
        shared_memory: 0,
        unified: false,
    }))
}

/// Spawn-free GPU memory summary on macOS (`IOAccelerator` stats + Mach RAM) and iOS (Metal + Mach RAM).
pub fn gpu_query() -> Option<GpuMemInfo> {
    let sys = sys_mem();

    #[cfg(target_os = "macos")]
    {
        let stats = crate::stats::query_all();
        if let Some(selected) = select_macos_gpu_mem(&stats, sys, default_metal_name) {
            return selected;
        }
    }

    let mem = sys?;
    let name = match default_metal_info() {
        // Preserve discrete classification: never report system RAM as `unified: true` VRAM.
        Some((_name, false)) => return None,
        Some((name, true)) if !name.is_empty() => name,
        _ => "Apple GPU".to_string(),
    };
    Some(GpuMemInfo {
        name,
        dedicated_vram: mem.total_bytes,
        free_vram: mem.available_bytes,
        shared_memory: 0,
        unified: true,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stats::GpuStats;

    #[test]
    fn sysctl_memsize_returns_positive_ram() {
        let total = sysctl_memsize().expect("hw.memsize must answer on Apple");
        assert!(total >= 1 << 30);
    }

    #[test]
    fn discrete_gpu_without_vram_returns_none_instead_of_unified_fallback() {
        let discrete_unknown = [GpuStats {
            name: Some("AMD Radeon Pro".to_string()),
            unified: false,
            mem_total_bytes: None,
            ..Default::default()
        }];
        let sys = Some(SysMemInfo {
            total_bytes: 32 << 30,
            available_bytes: 16 << 30,
        });
        assert!(matches!(
            select_macos_gpu_mem(&discrete_unknown, sys, || None),
            Some(None)
        ));

        let discrete_known = [GpuStats {
            name: Some("AMD Radeon Pro".to_string()),
            unified: false,
            mem_total_bytes: Some(8 << 30),
            mem_used_bytes: Some(2 << 30),
            ..Default::default()
        }];
        let info = select_macos_gpu_mem(&discrete_known, sys, || None)
            .flatten()
            .expect("discrete GPU with readable VRAM");
        assert!(!info.unified);
        assert_eq!(info.dedicated_vram, 8 << 30);
        assert_eq!(info.free_vram, 6 << 30);
    }

    #[test]
    fn ios_jetsam_caps_host_available_and_falls_back_conservatively() {
        let total = 8 << 30;
        let host_avail = 6 << 30;
        // Jetsam smaller than host reclaimable -> capped at jetsam.
        assert_eq!(
            cap_ios_available_memory(total, host_avail, 3 << 30),
            3 << 30
        );
        // Jetsam larger than host reclaimable -> capped at host reclaimable.
        assert_eq!(cap_ios_available_memory(total, 2 << 30, 4 << 30), 2 << 30);
        // Host query failed (0), jetsam available -> use jetsam (capped at total).
        assert_eq!(cap_ios_available_memory(total, 0, 3 << 30), 3 << 30);
        // Jetsam == 0 (non-app / limit exceeded) -> conservative half of host_avail.
        assert_eq!(cap_ios_available_memory(total, host_avail, 0), 3 << 30);
    }
}
