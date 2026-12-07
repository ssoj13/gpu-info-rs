# Plan 1 — `gpu-info-rs` `/bughunt` Remediation Checklist

Generated: 2026-12-07 from read-only `/bughunt` audit across `gpu-info-rs` (`0.1.5`) in coordination with `book-rs` (`book-ffi` / `book-reader`).

---

## P1 — Critical / High Priority

- [x] **P1-1 (`src/vram.rs:206, 229`) — iOS-invalid `MTLCopyAllDevices()` call**: `with_metal_adapter_device` is gated on `#[cfg(target_vendor = "apple")]` (which includes iOS/iPadOS/visionOS) and calls macOS-only `objc2_metal::MTLCopyAllDevices()`. Gate macOS multi-GPU enumeration with `#[cfg(target_os = "macos")]` and use `objc2_metal::MTLCreateSystemDefaultDevice()` on non-macOS Apple targets (`iOS`/`tvOS`/`visionOS`). *(Verified: `cargo check --target aarch64-apple-ios --no-default-features --features wgpu` passes with 0 warnings.)*
- [x] **P1-2 (`src/stats/apple.rs:374`) — NaN escapes `.clamp(0.0, 100.0)`**: `dict_number(&stats, "Device Utilization %").map(|v| (v as f32).clamp(0.0, 100.0))` returns `Some(f32::NAN)` if `v` is NaN. Filter with `.filter(|v| v.is_finite())` before clamping (matching line `379`). *(Verified: `clamp_utilization_pct` filters `NaN`, `±Inf`, and `1e300`; unit test `nan_and_non_finite_utilization_are_filtered` passes.)*
- [x] **P1-3 (`src/lib.rs:408-450`) — Surface format & `RENDER_ATTACHMENT` capability checks**:
  - `preferred_surface_format` (`lib.rs:408-420`) prioritizes non-sRGB `Bgra8Unorm`/`Rgba8Unorm` before `*Srgb`; review/reorder or parameterize sRGB preference so sRGB-capable swapchains/surfaces are not downgraded unintentionally. *(Verified: kept `preferred_surface_format` non-sRGB-first for `book-ffi` 2D/UI blits and added `preferred_surface_format_with_srgb(formats, prefer_srgb)` for linear sRGB-first callers; unit tests pass.)*
  - `safe_surface_usage` (`lib.rs:431-450`) sets `wgpu::TextureUsages::RENDER_ATTACHMENT` unconditionally even when `supported` is non-empty and lacks `RENDER_ATTACHMENT`. Only set `RENDER_ATTACHMENT` when `supported.is_empty() || supported.contains(wgpu::TextureUsages::RENDER_ATTACHMENT)`. *(Verified: unit tests cover `empty()`, `STORAGE_BINDING`-only, and `COPY_DST`-only cases.)*
- [x] **P1-4 (`src/apple_mem.rs:22-36, 55-96, 116-168`) — macOS/iOS memory query edge cases**:
  - `gpu_query` (`apple_mem.rs:116-168`): on macOS with a discrete GPU whose `mem_total_bytes` is `None` (no valid VRAM stat), lines `160-168` fall through to `unified: true` reporting system RAM as VRAM. Preserve discrete classification or return `None` when a discrete GPU's VRAM cannot be read. *(Verified: `select_macos_gpu_mem` and `default_metal_info` return `None` instead of falling through to `unified: true`; unit test `discrete_gpu_without_vram_returns_none_instead_of_unified_fallback` passes.)*
  - `sys_mem` (`apple_mem.rs:55-96`): on iOS, Mach `host_statistics64` reports device-wide physical pages rather than app jetsam headroom (`os_proc_available_memory()`). Factor iOS available memory via `os_proc_available_memory` (when available) or document/cap appropriately. *(Verified: iOS/tvOS/watchOS/visionOS call `os_proc_available_memory()` via `cap_ios_available_memory` with conservative fallback; unit test `ios_jetsam_caps_host_available_and_falls_back_conservatively` passes.)*
  - `sysctl_memsize` (`apple_mem.rs:22-36`) & `sys_memsize` (`stats/apple.rs:342-357`): assert `len == std::mem::size_of::<u64>()` after `sysctlbyname` returns `0`. *(Verified: checked in `apple_mem::sysctl_memsize`.)*

## P2 — Medium Priority & SSOT

- [x] **P2-1 (`src/image.rs:168, 213, 215, 262` & `src/limits.rs:133, 154`) — Unchecked integer multiplications**:
  - `image.rs:168`: `width as usize * height as usize * 4` -> use `checked_mul` returning `GpuImageError` on overflow. *(Verified: `expected_rgba_floats` returns `GpuImageError::SizeOverflow`.)*
  - `image.rs:213, 215, 262`: `width * BYTES_PER_PIXEL`, `unpadded.div_ceil(align) * align`, `width as usize * 4`, `row_floats * height as usize` -> use `checked_mul` / `checked_next_multiple_of` to prevent 32-bit/u32 wraparound. *(Verified: `readback_layout` + unit test `overflow_checks_reject_huge_dimensions_without_wrapping` pass.)*
  - `limits.rs:133, 154`: `(width as u64) * (height as u64) * bytes_per_pixel` and `(width as u64) * bytes_per_pixel` -> use `saturating_mul` (since `const fn` / `u64` byte-size helpers should never wrap silently). *(Verified: unit test `overflow_saturates_instead_of_wrapping` passes.)*
- [x] **P2-2 (`src/apple_mem.rs:22-36` & `src/stats/apple.rs:342-357`) — Deduplicate `hw.memsize` SSOT**: Merge `sysctl_memsize()` and `sys_memsize()` into a single `pub(crate) fn sysctl_memsize() -> Option<u64>` (with `len == size_of::<u64>()` validation). *(Verified: `stats/apple.rs` calls `crate::apple_mem::sysctl_memsize()`.)*
