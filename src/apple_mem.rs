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

/// Physical RAM installed (`hw.memsize`), in bytes.
fn sysctl_memsize() -> Option<u64> {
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
    (rc == 0 && total > 0).then_some(total)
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

/// Total + reclaimable/free physical RAM via `sysctlbyname("hw.memsize")` + Mach `host_statistics64`.
///
/// Counts `(free + inactive + speculative) * page_size`, matching Apple's `vm_stat` reclaimable-RAM
/// model on unified-memory Macs, iPhones, and iPads without spawning any child processes.
pub fn sys_mem() -> Option<SysMemInfo> {
    let total_bytes = sysctl_memsize()?;
    // SAFETY: `mach_host_self()` returns the process host control port (no allocation).
    let host = unsafe { mach_host_self() };
    let page_size = vm_page_size_bytes(host).unwrap_or(0);
    if page_size == 0 {
        return Some(SysMemInfo {
            total_bytes,
            available_bytes: 0,
        });
    }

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
    let available_bytes = if kr == libc::KERN_SUCCESS {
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
    };

    Some(SysMemInfo {
        total_bytes,
        available_bytes,
    })
}

/// Default Metal device name (`"Apple M4"`, `"Apple A18 Pro GPU"`, etc.) when Metal is active.
fn default_metal_name() -> Option<String> {
    use objc2_metal::MTLDevice;
    let dev = objc2_metal::MTLCreateSystemDefaultDevice()?;
    let name = dev.name().to_string();
    (!name.is_empty()).then_some(name)
}

/// Spawn-free GPU memory summary on macOS (`IOAccelerator` stats + Mach RAM) and iOS (Metal + Mach RAM).
pub fn gpu_query() -> Option<GpuMemInfo> {
    let sys = sys_mem();

    #[cfg(target_os = "macos")]
    {
        let stats = crate::stats::query_all();
        if let Some(best) = stats
            .iter()
            .filter(|s| s.mem_total_bytes.unwrap_or(0) > 0 || !s.unified)
            .max_by_key(|s| {
                if s.unified {
                    sys.map_or(s.mem_total_bytes.unwrap_or(0), |m| m.total_bytes)
                } else {
                    s.mem_total_bytes.unwrap_or(0)
                }
            })
        {
            if best.unified {
                let total = sys.map_or(best.mem_total_bytes.unwrap_or(0), |m| m.total_bytes);
                let free = sys.map_or(0, |m| m.available_bytes);
                if total > 0 {
                    return Some(GpuMemInfo {
                        name: best
                            .name
                            .clone()
                            .or_else(default_metal_name)
                            .unwrap_or_else(|| "Apple GPU".to_string()),
                        dedicated_vram: total,
                        free_vram: free,
                        shared_memory: 0,
                        unified: true,
                    });
                }
            } else if let Some(total) = best.mem_total_bytes.filter(|&v| v > 0) {
                let free = best
                    .mem_used_bytes
                    .map_or(0, |used| total.saturating_sub(used));
                return Some(GpuMemInfo {
                    name: best
                        .name
                        .clone()
                        .or_else(default_metal_name)
                        .unwrap_or_else(|| "Discrete GPU".to_string()),
                    dedicated_vram: total,
                    free_vram: free,
                    shared_memory: 0,
                    unified: false,
                });
            }
        }
    }

    let mem = sys?;
    let name = default_metal_name().unwrap_or_else(|| "Apple GPU".to_string());
    Some(GpuMemInfo {
        name,
        dedicated_vram: mem.total_bytes,
        free_vram: mem.available_bytes,
        shared_memory: 0,
        unified: true,
    })
}
