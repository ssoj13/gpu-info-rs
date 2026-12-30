//! # wgpu-info
//!
//! Portable querying of GPU capabilities through [`wgpu`], so applications can stop
//! guessing conservative limits. The classic symptom this solves: code that caps itself
//! at 8 storage buffers because it builds the device with [`wgpu::Limits::default`] and
//! never asks the adapter what it actually supports.
//!
//! ## Quick start
//!
//! ```no_run
//! # #[cfg(feature = "wgpu")] {
//! let report = gpu_info::query();
//! for adapter in &report.adapters {
//!     println!(
//!         "{} ({}): max_storage_buffers_per_shader_stage = {}",
//!         adapter.name, adapter.backend,
//!         adapter.limits.max_storage_buffers_per_shader_stage,
//!     );
//! }
//! # }
//! ```
//!
//! ## Migrating away from `Limits::default()`
//!
//! Replace the conservative default with the adapter's real maximums:
//!
//! ```no_run
//! # #[cfg(feature = "wgpu")] {
//! # async fn demo(adapter: &wgpu::Adapter) -> Result<(), wgpu::RequestDeviceError> {
//! // Before: required_limits: wgpu::Limits::default()   // caps at 8 storage buffers
//! let (device, queue) = gpu_info::request_max_device(adapter, wgpu::Features::empty()).await?;
//! # let _ = (device, queue); Ok(())
//! # }
//! # }
//! ```

#[cfg(all(
    feature = "wgpu",
    any(
        windows,
        target_os = "linux",
        target_os = "android",
        target_os = "freebsd"
    )
))]
pub mod external;
/// Canonical GPU media-image handle ([`GpuImage`]) shared by every cluster GPU consumer.
/// Lives here because this crate anchors wgpu and owns [`shared_device`] (cycle-free).
#[cfg(feature = "wgpu")]
pub mod image;
#[cfg(feature = "wgpu")]
mod model;
/// Pins the module containing this crate before [`shared_device`] creates process-lifetime state
/// in it (see the module docs: an unloaded plug-in must not leave the device's threads running
/// unmapped code).
#[cfg(feature = "wgpu")]
mod pin;
/// The persistent pipeline cache of a device ([`pipeline_cache`](fn@pipeline_cache)): compiled pipelines outlive the process.
#[cfg(feature = "wgpu")]
pub mod pipeline_cache;
#[cfg(feature = "wgpu")]
pub use pipeline_cache::{
    DiskPipelineCache, create_compute_pipeline, pipeline_cache, pipeline_cache_for,
};
/// The compute device's Vulkan opening (ofx-rs VK1): `VK_NV_optical_flow` and one optical-flow queue when the adapter
/// reports them, and the device's raw handles ([`ComputeGpu::optical_flow`], `ComputeGpu::raw`).
#[cfg(feature = "wgpu")]
pub mod compute_vk;
/// The shared device as raw Vulkan: video extensions, a decode queue, and the `ash` handles a
/// hardware decoder needs to run on the SAME device wgpu computes on.
///
/// wgpu's native Vulkan backend exists on Windows, Linux, Android, and FreeBSD. Other native
/// targets expose the same API through a backend-unavailable implementation so
/// [`SharedGpu::vulkan`] remains portable and reports `None` without pulling in Vulkan.
#[cfg(all(
    feature = "wgpu",
    any(
        windows,
        target_os = "linux",
        target_os = "android",
        target_os = "freebsd"
    )
))]
pub mod shared_vk;
#[cfg(all(
    feature = "wgpu",
    not(target_arch = "wasm32"),
    not(any(
        windows,
        target_os = "linux",
        target_os = "android",
        target_os = "freebsd"
    ))
))]
#[path = "shared_vk_unavailable.rs"]
pub mod shared_vk;
#[cfg(feature = "wgpu")]
pub use compute_vk::OpticalFlow;
#[cfg(all(
    feature = "wgpu",
    any(
        windows,
        target_os = "linux",
        target_os = "android",
        target_os = "freebsd"
    )
))]
pub use compute_vk::{VulkanHandles, optical_flow_family, wants_optical_flow};
#[cfg(feature = "wgpu")]
mod vram;
/// The one submit-and-wait of the cluster: [`submit`] + [`wait`](fn@wait) / [`wait_idle`] and [`map_read`],
/// with no blocking `Device::poll` (it held the UI's `present` behind the GPU, and its timed form
/// panics wgpu-core 30); and the future driver ([`block_on`]) plug-ins may run on host threads.
#[cfg(feature = "wgpu")]
pub mod wait;

/// Reused GPU resources: bounded per-device pools of buffers and textures (`pool`). The pool
/// and the `Gate` are wgpu-free; the buffer and texture keys and their pools need `wgpu`.
pub mod pool;
/// Context-local charged allocations, whole-operation admission and reusable staging.
#[cfg(feature = "wgpu")]
pub mod resources;
#[cfg(feature = "wgpu")]
pub use pool::{BufferKey, BufferWorkspace, BufferWorkspaceError, COMPUTE_BUFFERS, TextureKey};
pub use pool::{Gate, OwnedPermit, Permit, Pooled, ResourcePool};
#[cfg(feature = "wgpu")]
pub use resources::{
    Batch, Buffer, BufferSpec, Prepared, ResourceError, Resources, Spec, Texture, TextureSpec,
};
/// Apple (macOS + iOS) system RAM and GPU memory via Darwin syscalls (`sysctlbyname` +
/// Mach `host_statistics64` + IOKit `IOAccelerator` on macOS) — zero process spawns.
#[cfg(target_vendor = "apple")]
mod apple_mem;
/// Browser RAM (wasm32 / wasm64 page): `navigator.deviceMemory` bounded by the address space.
#[cfg(all(target_family = "wasm", target_os = "unknown"))]
mod web_mem;
/// Windows RAM via `GlobalMemoryStatusEx` (a syscall, not a `wmic` process spawn) — see [`win_mem`].
#[cfg(windows)]
mod win_mem;

/// The displays' ICC profiles from the OS (OCIO's `SystemMonitors` source), wgpu-free.
pub mod displays;

/// OS-level VRAM + system RAM query without a GPU context, no wgpu: DXGI/PDH + `GlobalMemoryStatusEx`
/// on Windows, NVML/DRM sysfs on Linux, IOKit + `sysctlbyname` + Mach `host_statistics64` on Apple.
/// `os` itself stays `#![forbid(unsafe_code)]`; FFI calls live in `win_mem`, `apple_mem`, and `stats`.
/// Complements the wgpu capability report and the DXGI/Vulkan/Metal `vram` adapter budget (`VramQuerier`, feature `wgpu`).
pub mod os;

/// THE RAM / VRAM budget formulas over [`os`] (one [`budget::Policy`] for RAM, the VRAM share and
/// the resident-path [`budget::plan_vram`]): wgpu-free, so every consumer sizes its caches alike.
pub mod budget;
pub use budget::{
    BudgetError, Policy, VramError, VramPlan, plan_vram, ram_budget, ram_budget_from, vram_budget,
};

/// Live GPU counters (utilisation, memory in use) cheap enough to poll from a UI frame loop:
/// IOKit on macOS, DRM sysfs on Linux, DXGI/PDH on Windows — wgpu-free and **spawn-free**.
pub mod stats;

/// Device caps and the single "does this fit one dispatch" question, shared by every tiling
/// consumer in the cluster. wgpu-free at the core — see the module docs for why the FACTS live
/// here while tile-sizing POLICY stays with each consumer.
pub mod limits;

pub use limits::{GpuLimits, TilingReason};

#[cfg(feature = "wgpu")]
pub use image::{GpuImage, GpuImageError};
#[cfg(feature = "wgpu")]
pub use model::{AdapterReport, DownlevelReport, GpuReport, TextureFormatReport};
#[cfg(feature = "wgpu")]
pub use vram::{
    AdapterKey, GpuVramContext, VramInfo, VramQuerier, VramWatch, vram_budget_bytes,
    vram_budget_from_context,
};
#[cfg(feature = "wgpu")]
pub use wait::{
    Checked, POLL_PERIOD, RecordedWork, SLOW_SUBMISSION, Submission, SubmitStats, WaitError,
    WorkContext, WorkLease, WorkQueue, WorkSubmitError, block_on, checked, map_read, submit,
    submit_stats, wait, wait_idle,
};

/// Re-exported so consumers spell `wgpu` types from a single, version-matched source.
#[cfg(feature = "wgpu")]
pub use wgpu;

/// Enumerate every adapter wgpu can find across all backends and report its capabilities.
///
/// Synchronous: wgpu's adapter enumeration is async internally and is driven to completion
/// here via [`pollster`].
#[must_use]
#[cfg(feature = "wgpu")]
pub fn query() -> GpuReport {
    query_backends(wgpu::Backends::all())
}

/// Like [`query`], but restricted to the given backends (e.g. `wgpu::Backends::VULKAN`).
#[must_use]
#[cfg(feature = "wgpu")]
pub fn query_backends(backends: wgpu::Backends) -> GpuReport {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = backends;
    let instance = wgpu::Instance::new(desc);
    let adapters = pollster::block_on(instance.enumerate_adapters(backends));

    GpuReport {
        wgpu_info_version: env!("CARGO_PKG_VERSION").to_string(),
        wgpu_version: WGPU_VERSION.to_string(),
        backends_requested: backends
            .iter_names()
            .map(|(name, _)| name.to_ascii_lowercase())
            .collect(),
        adapters: adapters.iter().map(AdapterReport::from_adapter).collect(),
    }
}

/// The limits an application should request to use the adapter to its fullest.
///
/// This is exactly [`wgpu::Adapter::limits`]; the named helper documents intent at the call
/// site — pass the result as `required_limits` instead of [`wgpu::Limits::default`].
#[must_use]
#[cfg(feature = "wgpu")]
pub fn recommended_limits(adapter: &wgpu::Adapter) -> wgpu::Limits {
    adapter.limits()
}

/// Supported MSAA sample counts for `format` on this adapter (always includes `1`), e.g. `[1, 4]`.
///
/// Cross-platform: the answer comes straight from `wgpu`'s backend-reported
/// [`wgpu::TextureFormatFeatureFlags`], so it is accurate on Metal / Vulkan / DX12 / GL alike
/// (no platform-specific code, no hard-coded `4`). Renderers should intersect the result across
/// EVERY attachment format a pass uses — e.g. the color target AND the depth format — because a
/// GPU may support more MSAA counts for color than for depth; committing to a level only one
/// side supports panics at texture creation.
#[must_use]
#[cfg(feature = "wgpu")]
pub fn supported_sample_counts(adapter: &wgpu::Adapter, format: wgpu::TextureFormat) -> Vec<u32> {
    model::sample_counts_from_flags(adapter.get_texture_format_features(format).flags)
}

/// A compact, multi-line summary of a chosen adapter for startup logging.
#[must_use]
#[cfg(feature = "wgpu")]
pub fn adapter_summary(adapter: &wgpu::Adapter) -> String {
    use core::fmt::Write as _;
    let r = AdapterReport::from_adapter(adapter);
    let l = &r.limits;
    let vendor = r
        .vendor_name
        .as_deref()
        .map(|v| format!("{v} (0x{:04x})", r.vendor & 0xffff))
        .unwrap_or_else(|| format!("0x{:04x}", r.vendor & 0xffff));
    let mut s = String::new();
    let _ = writeln!(s, "GPU: {}  [{}, {}]", r.name, r.backend, r.device_type);
    let _ = writeln!(
        s,
        "  vendor   : {vendor}   device 0x{:04x}",
        r.device & 0xffff
    );
    if !r.driver.is_empty() || !r.driver_info.is_empty() {
        let _ = writeln!(s, "  driver   : {} {}", r.driver, r.driver_info);
    }
    let _ = writeln!(
        s,
        "  shader   : model={}  webgpu_compliant={}  subgroup={}..{}",
        r.downlevel.shader_model,
        r.downlevel.is_webgpu_compliant,
        r.subgroup_min_size,
        r.subgroup_max_size
    );
    let _ = writeln!(
        s,
        "  buffers  : storage/stage={}  uniform/stage={}  max_storage_binding={}  max_buffer={}",
        l.max_storage_buffers_per_shader_stage,
        l.max_uniform_buffers_per_shader_stage,
        l.max_storage_buffer_binding_size,
        l.max_buffer_size
    );
    let _ = writeln!(
        s,
        "  compute  : invocations/wg={}  wg_size=[{}, {}, {}]  wg/dim={}",
        l.max_compute_invocations_per_workgroup,
        l.max_compute_workgroup_size_x,
        l.max_compute_workgroup_size_y,
        l.max_compute_workgroup_size_z,
        l.max_compute_workgroups_per_dimension
    );
    let _ = write!(
        s,
        "  binding  : bind_groups={}  sampled_textures/stage={}  samplers/stage={}",
        l.max_bind_groups, l.max_sampled_textures_per_shader_stage, l.max_samplers_per_shader_stage
    );
    s
}

/// Request a device with the adapter's **maximum** limits, plus any extra features.
///
/// `extra_features` is intersected with what the adapter supports. NOTE (wgpu 30): do NOT pass
/// [`wgpu::Features::all`] — the adapter reports EXPERIMENTAL features (ray-query, mesh-shader,
/// cooperative-matrix, …) that `request_device` REJECTS unless you flip `unsafe`
/// `ExperimentalFeatures::enabled()`. Request every *stable* feature with
/// `wgpu::Features::all() & !wgpu::Features::all_experimental_mask()` instead (this is what
/// [`shared_device`] does). The returned device's limits equal `adapter.limits()`, eliminating the
/// `Limits::default()` guessing game.
#[cfg(feature = "wgpu")]
pub async fn request_max_device(
    adapter: &wgpu::Adapter,
    extra_features: wgpu::Features,
) -> Result<(wgpu::Device, wgpu::Queue), wgpu::RequestDeviceError> {
    adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("wgpu-info max-limits device"),
            required_features: extra_features & adapter.features(),
            required_limits: adapter.limits(),
            ..Default::default()
        })
        .await
}

/// Blocking wrapper around [`request_max_device`] for non-async callers.
#[cfg(feature = "wgpu")]
pub fn request_max_device_blocking(
    adapter: &wgpu::Adapter,
    extra_features: wgpu::Features,
) -> Result<(wgpu::Device, wgpu::Queue), wgpu::RequestDeviceError> {
    pollster::block_on(request_max_device(adapter, extra_features))
}

/// The process-wide shared GPU context: ONE negotiation, ONE physical device.
///
/// `wgpu`'s [`Device`](wgpu::Device), [`Queue`](wgpu::Queue) and [`Adapter`](wgpu::Adapter) are
/// cheap `Arc`-backed handles, so a consumer `.clone()`s these fields into its own device-adoption
/// entry point (e.g. jph-wgpu's `Gpu::from_parts`, exv-gpu's `from_wgpu`) and every consumer then
/// shares ONE physical device. That is what makes zero-copy interop possible: decoded frames and
/// compute results all live on the same device instead of being split across independently
/// negotiated ones.
#[cfg(feature = "wgpu")]
pub struct SharedGpu {
    /// The shared logical device (max limits + every supported feature). Clone to adopt.
    pub device: wgpu::Device,
    /// The queue paired with [`device`](Self::device). Clone to adopt.
    pub queue: wgpu::Queue,
    /// The adapter the device was created from. Clone to adopt (some adopters want the adapter).
    pub adapter: wgpu::Adapter,
    /// The instance the adapter came from. Clone to adopt.
    ///
    /// Needed by GUI adopters: `egui_wgpu::WgpuSetupExisting` wants all four handles, and a
    /// surface must be created from the SAME instance the adapter belongs to. Without this field
    /// an egui/eframe host had to negotiate its own instance+adapter+device, which put the UI on a
    /// different physical device than every compute consumer adopting this one — exactly the split
    /// this module exists to prevent.
    pub instance: wgpu::Instance,
    /// The same device seen as raw Vulkan, when it could be created that way.
    ///
    /// `Some` means this device was opened through [`shared_vk`] with whichever optional video-decode
    /// and external-interop extensions the Vulkan adapter supports. Check [`shared_vk::VulkanShared::decode_queue`]
    /// for hardware video decode and [`Self::has_external_interop`] /
    /// [`shared_vk::VulkanShared::has_external_interop`] for zero-copy Vulkan<->CUDA interop.
    #[cfg(not(target_arch = "wasm32"))]
    pub vulkan: Option<shared_vk::VulkanShared>,
}

/// Minimum `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` heap size (256 MiB) required to treat
/// a GPU as exposing a usable PCIe Resizable BAR / direct host-visible VRAM aperture.
pub const REBAR_MIN_BYTES: u64 = 256 * 1024 * 1024;

/// Returns `true` when `device` has active zero-copy external-memory and timeline-semaphore
/// interop support compatible with CUDA/OptiX (`nv-wgpu`):
/// - On Vulkan (Windows/Linux/Android/FreeBSD): all platform external-memory (`_win32` / `_fd`),
///   external-semaphore (`_win32` / `_fd`), timeline-semaphore, and UUID capabilities are enabled
///   on `device`.
/// - On Direct3D 12 (Windows): `device` uses the DX12 HAL backend (which natively supports shared
///   NT heaps and fences).
/// - On all other backends and `wasm32`: `false`.
#[must_use]
#[cfg(feature = "wgpu")]
pub fn device_has_external_interop(device: &wgpu::Device) -> bool {
    #[cfg(not(target_arch = "wasm32"))]
    if shared_vk::vulkan_device_has_external_interop(device) {
        return true;
    }
    #[cfg(windows)]
    // SAFETY: Read-only check whether `device` is backed by the DX12 HAL.
    if unsafe { device.as_hal::<wgpu::hal::api::Dx12>() }.is_some() {
        return true;
    }
    #[cfg(target_arch = "wasm32")]
    let _ = device;
    false
}

/// Dedicated Vulkan `(family, index)` reserved for external-interop (`nv-wgpu`) barriers on
/// `device`, distinct from `wgpu`'s own queue so raw `vkQueueSubmit` never races
/// `wgpu::Queue::submit` or `SurfaceTexture::present`.
#[must_use]
#[cfg(feature = "wgpu")]
pub fn device_vulkan_interop_queue(device: &wgpu::Device) -> Option<(u32, u32)> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        shared_vk::vulkan_device_interop_queue(device)
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = device;
        None
    }
}

/// Picks a preferred presentation format from `formats`.
///
/// Prioritizes non-sRGB 8-bit formats (`Bgra8Unorm`, `Rgba8Unorm`) before `*Srgb`
/// (`Bgra8UnormSrgb`, `Rgba8UnormSrgb`), falling back to `formats.first()`. This avoids
/// unexpected hardware sRGB conversion for 2D/UI compositors (such as `book-ffi`) that upload
/// sRGB-encoded textures and branch on `format.is_srgb()`.
///
/// Call [`preferred_surface_format_with_srgb`] with `prefer_srgb = true` when rendering in
/// linear space and sRGB hardware encoding should be preferred first.
#[must_use]
#[cfg(feature = "wgpu")]
pub fn preferred_surface_format(formats: &[wgpu::TextureFormat]) -> Option<wgpu::TextureFormat> {
    preferred_surface_format_with_srgb(formats, false)
}

/// Picks a preferred presentation format from `formats`, choosing whether `*Srgb` formats
/// take priority (`prefer_srgb = true`) or non-sRGB 8-bit formats take priority (`false`).
#[must_use]
#[cfg(feature = "wgpu")]
pub fn preferred_surface_format_with_srgb(
    formats: &[wgpu::TextureFormat],
    prefer_srgb: bool,
) -> Option<wgpu::TextureFormat> {
    const PREFER_UNORM: [wgpu::TextureFormat; 4] = [
        wgpu::TextureFormat::Bgra8Unorm,
        wgpu::TextureFormat::Rgba8Unorm,
        wgpu::TextureFormat::Bgra8UnormSrgb,
        wgpu::TextureFormat::Rgba8UnormSrgb,
    ];
    const PREFER_SRGB: [wgpu::TextureFormat; 4] = [
        wgpu::TextureFormat::Bgra8UnormSrgb,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        wgpu::TextureFormat::Bgra8Unorm,
        wgpu::TextureFormat::Rgba8Unorm,
    ];
    let preferred = if prefer_srgb {
        &PREFER_SRGB
    } else {
        &PREFER_UNORM
    };
    preferred
        .iter()
        .copied()
        .find(|f| formats.contains(f))
        .or_else(|| formats.first().copied())
}

/// Computes safe [`wgpu::SurfaceConfiguration::usage`] flags for `format`.
///
/// Includes `RENDER_ATTACHMENT` only when `supported` is empty or advertises
/// `RENDER_ATTACHMENT`. Only includes `STORAGE_BINDING` when `want_storage` is true,
/// `supported` advertises it, and `format` permits storage texture views (`Rgba8Unorm`,
/// `Rgba16Float`, `Rgba32Float`). In particular, Metal `CAMetalLayer` advertises
/// `STORAGE_BINDING` at surface-capability level while `Bgra8UnormSrgb` / `Bgra8Unorm`
/// reject storage views during `create_view`.
#[must_use]
#[cfg(feature = "wgpu")]
pub fn safe_surface_usage(
    format: wgpu::TextureFormat,
    supported: wgpu::TextureUsages,
    want_storage: bool,
) -> wgpu::TextureUsages {
    let mut usage = wgpu::TextureUsages::empty();
    if supported.is_empty() || supported.contains(wgpu::TextureUsages::RENDER_ATTACHMENT) {
        usage |= wgpu::TextureUsages::RENDER_ATTACHMENT;
    }
    if want_storage
        && supported.contains(wgpu::TextureUsages::STORAGE_BINDING)
        && !format.is_srgb()
        && matches!(
            format,
            wgpu::TextureFormat::Rgba8Unorm
                | wgpu::TextureFormat::Rgba16Float
                | wgpu::TextureFormat::Rgba32Float
        )
    {
        usage |= wgpu::TextureUsages::STORAGE_BINDING;
    }
    usage
}

/// Queries `MTLDevice::hasUnifiedMemory` on Apple Metal devices (`None` for non-Metal devices).
#[cfg(all(feature = "wgpu", target_vendor = "apple"))]
fn metal_device_is_unified_memory(device: &wgpu::Device) -> Option<bool> {
    use objc2_metal::MTLDevice;
    // SAFETY: Read-only HAL inspection of the Metal device wgpu already owns.
    let hal = unsafe { device.as_hal::<wgpu::hal::api::Metal>() }?;
    Some(hal.raw_device().hasUnifiedMemory())
}

/// Largest `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` VRAM heap size (in bytes) on `adapter`
/// when it is at least [`REBAR_MIN_BYTES`] (256 MiB, indicating PCIe Resizable BAR / Smart Access
/// Memory or unified host-visible VRAM), or `0` when below threshold or unavailable on this backend.
#[must_use]
#[cfg(feature = "wgpu")]
pub fn adapter_rebar_vram_bytes(adapter: &wgpu::Adapter) -> u64 {
    #[cfg(not(target_arch = "wasm32"))]
    {
        shared_vk::vulkan_adapter_rebar_vram_bytes(adapter)
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = adapter;
        0
    }
}

/// Largest `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` VRAM heap size (in bytes) on `device`
/// when it is at least [`REBAR_MIN_BYTES`] (256 MiB), or `0` when below threshold or unavailable.
#[must_use]
#[cfg(feature = "wgpu")]
pub fn device_rebar_vram_bytes(device: &wgpu::Device) -> u64 {
    #[cfg(not(target_arch = "wasm32"))]
    {
        shared_vk::vulkan_device_rebar_vram_bytes(device)
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = device;
        0
    }
}

/// Whether `adapter` uses unified CPU/GPU memory:
/// - On Vulkan: `INTEGRATED_GPU` with a `DEVICE_LOCAL | HOST_VISIBLE` heap (e.g. Jetson Orin,
///   AMD APU, Intel iGPU) — never discrete GPUs with ReBAR.
/// - On other backends where no `wgpu::Device` is provided: falls back to
///   `adapter.get_info().device_type == wgpu::DeviceType::IntegratedGpu`. On macOS Metal prefer
///   [`SharedGpu::is_unified_memory`], [`ComputeGpu::is_unified_memory`], or
///   [`device_is_unified_memory`] so `MTLDevice::hasUnifiedMemory` is queried directly.
#[must_use]
#[cfg(feature = "wgpu")]
pub fn adapter_is_unified_memory(adapter: &wgpu::Adapter) -> bool {
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(unified) = shared_vk::vulkan_adapter_is_unified_memory(adapter) {
        return unified;
    }
    #[cfg(target_vendor = "apple")]
    if let Some(unified) = vram::metal_adapter_is_unified_memory(adapter) {
        return unified;
    }
    adapter.get_info().device_type == wgpu::DeviceType::IntegratedGpu
}

/// Whether `device` uses unified CPU/GPU memory:
/// - On Vulkan: `INTEGRATED_GPU` with a `DEVICE_LOCAL | HOST_VISIBLE` heap (e.g. Jetson Orin).
/// - On Apple Metal (macOS / iOS): `MTLDevice::hasUnifiedMemory` (Apple Silicon returns `true`,
///   Intel Mac discrete GPUs return `false`).
/// - On other backends without adapter metadata: `false` (prefer [`SharedGpu::is_unified_memory`]
///   or [`adapter_is_unified_memory`]).
#[must_use]
#[cfg(feature = "wgpu")]
pub fn device_is_unified_memory(device: &wgpu::Device) -> bool {
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(unified) = shared_vk::vulkan_device_is_unified_memory(device) {
        return unified;
    }
    #[cfg(target_vendor = "apple")]
    if let Some(unified) = metal_device_is_unified_memory(device) {
        return unified;
    }
    let _ = device;
    false
}

/// Authoritative unified-memory check combining both `adapter` and `device`:
/// Vulkan heap topology -> Apple `MTLDevice::hasUnifiedMemory` -> `DeviceType::IntegratedGpu`.
#[cfg(feature = "wgpu")]
fn context_is_unified_memory(adapter: &wgpu::Adapter, device: &wgpu::Device) -> bool {
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(unified) = shared_vk::vulkan_adapter_is_unified_memory(adapter) {
        return unified;
    }
    #[cfg(target_vendor = "apple")]
    if let Some(unified) = metal_device_is_unified_memory(device) {
        return unified;
    }
    let _ = device;
    adapter.get_info().device_type == wgpu::DeviceType::IntegratedGpu
}

#[cfg(feature = "wgpu")]
impl SharedGpu {
    /// Whether zero-copy GPU<->CUDA external memory and timeline-semaphore interop is active on
    /// [`Self::device`].
    #[must_use]
    pub fn has_external_interop(&self) -> bool {
        device_has_external_interop(&self.device)
    }

    /// Dedicated Vulkan `(family, index)` reserved for external-interop barriers, if available.
    #[must_use]
    pub fn vulkan_interop_queue(&self) -> Option<(u32, u32)> {
        device_vulkan_interop_queue(&self.device)
    }

    /// Largest `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` VRAM heap size (in bytes) when at
    /// least [`REBAR_MIN_BYTES`] (256 MiB, indicating Resizable BAR / Smart Access Memory), or `0`
    /// otherwise.
    #[must_use]
    pub fn rebar_vram_bytes(&self) -> u64 {
        adapter_rebar_vram_bytes(&self.adapter)
    }

    /// Whether this GPU uses unified CPU/GPU memory (e.g. Jetson Orin Vulkan `INTEGRATED_GPU`
    /// with `DEVICE_LOCAL | HOST_VISIBLE` heap, or Apple Silicon Metal `hasUnifiedMemory`).
    #[must_use]
    pub fn is_unified_memory(&self) -> bool {
        context_is_unified_memory(&self.adapter, &self.device)
    }
}

#[cfg(feature = "wgpu")]
impl WorkContext {
    /// Whether zero-copy GPU<->CUDA external memory and timeline-semaphore interop is active on
    /// [`Self::device`].
    #[must_use]
    pub fn has_external_interop(&self) -> bool {
        device_has_external_interop(self.device())
    }

    /// Dedicated Vulkan `(family, index)` reserved for external-interop barriers, if available.
    #[must_use]
    pub fn vulkan_interop_queue(&self) -> Option<(u32, u32)> {
        device_vulkan_interop_queue(self.device())
    }

    /// Largest `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` VRAM heap size (in bytes) when at
    /// least [`REBAR_MIN_BYTES`] (256 MiB), or `0` otherwise.
    #[must_use]
    pub fn rebar_vram_bytes(&self) -> u64 {
        device_rebar_vram_bytes(self.device())
    }

    /// Whether this device uses unified CPU/GPU memory (Vulkan unified heap or Metal
    /// `hasUnifiedMemory`).
    #[must_use]
    pub fn is_unified_memory(&self) -> bool {
        device_is_unified_memory(self.device())
    }
}

/// Held while either process-wide device ([`shared_device`], [`compute_device`]) is created: wgpu
/// creates devices of one process one at a time (wgpu issue 10234).
#[cfg(feature = "wgpu")]
static DEVICE_CREATION: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Optional capabilities requested when [`shared_device`] creates the process-wide logical GPU
/// device.
///
/// Defaults to [`Self::ALL`] so every existing consumer (`ffmpeg-rs` hardware video decode,
/// `nv-wgpu` CUDA/OptiX external interop, `render-rs` hardware ray query) keeps working unchanged.
/// Hosts that only need standard wgpu graphics and compute (for example a 2D studio viewer) can
/// call [`set_shared_device_caps`] with [`Self::GRAPHICS_COMPUTE`] before the first
/// [`shared_device`] call to skip extra Vulkan queues, video/interop extensions, and ray query
/// (~200 ms faster cold `vkCreateDevice` on Windows NVIDIA drivers).
#[cfg(feature = "wgpu")]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct SharedDeviceCaps(u32);

#[cfg(feature = "wgpu")]
impl SharedDeviceCaps {
    /// Lightweight 1-queue wgpu graphics + compute device (skips video decode, external interop,
    /// dedicated auxiliary compute queue, and experimental ray query).
    pub const GRAPHICS_COMPUTE: Self = Self(0);
    /// Request Vulkan video decode extensions (`VK_KHR_video_*`) and a dedicated decode queue.
    pub const VIDEO_DECODE: Self = Self(1 << 0);
    /// Request platform external memory / timeline-semaphore interop extensions (`nv-wgpu` / GL)
    /// and a dedicated interop barrier queue.
    pub const EXTERNAL_INTEROP: Self = Self(1 << 1);
    /// Request hardware ray query (`wgpu::Features::EXPERIMENTAL_RAY_QUERY`) when supported.
    pub const RAY_QUERY: Self = Self(1 << 2);
    /// Reserve a dedicated non-main Vulkan compute queue alongside wgpu's main queue.
    pub const DEDICATED_COMPUTE: Self = Self(1 << 3);
    /// Every optional shared-device capability enabled (the default for [`shared_device`]).
    pub const ALL: Self = Self(
        Self::VIDEO_DECODE.0
            | Self::EXTERNAL_INTEROP.0
            | Self::RAY_QUERY.0
            | Self::DEDICATED_COMPUTE.0,
    );

    /// Raw bit representation.
    #[must_use]
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// Constructs capabilities from raw bits, ignoring any unknown bits.
    #[must_use]
    pub const fn from_bits_truncate(bits: u32) -> Self {
        Self(bits & Self::ALL.0)
    }

    /// Returns `true` if all capability flags in `other` are set in `self`.
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Returns `true` when no optional Vulkan/ray-query extensions are requested
    /// ([`Self::GRAPHICS_COMPUTE`]).
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Bitwise union of two capability sets.
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Bitwise intersection of two capability sets.
    #[must_use]
    pub const fn intersection(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    /// Returns flags present in `self` and absent from `other`.
    #[must_use]
    pub const fn difference(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    /// Whether `shared_device()` needs custom Vulkan HAL device opening (`shared_vk::open_shared`)
    /// rather than the fast standard `adapter.request_device(...)` path.
    #[must_use]
    pub(crate) const fn needs_custom_vk_open(self) -> bool {
        self.contains(Self::VIDEO_DECODE)
            || self.contains(Self::EXTERNAL_INTEROP)
            || self.contains(Self::DEDICATED_COMPUTE)
    }
}

#[cfg(feature = "wgpu")]
impl Default for SharedDeviceCaps {
    fn default() -> Self {
        Self::ALL
    }
}

#[cfg(feature = "wgpu")]
impl core::ops::BitOr for SharedDeviceCaps {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self::Output {
        self.union(rhs)
    }
}

#[cfg(feature = "wgpu")]
impl core::ops::BitOrAssign for SharedDeviceCaps {
    fn bitor_assign(&mut self, rhs: Self) {
        *self = self.union(rhs);
    }
}

#[cfg(feature = "wgpu")]
impl core::ops::BitAnd for SharedDeviceCaps {
    type Output = Self;

    fn bitand(self, rhs: Self) -> Self::Output {
        self.intersection(rhs)
    }
}

#[cfg(feature = "wgpu")]
impl core::ops::BitAndAssign for SharedDeviceCaps {
    fn bitand_assign(&mut self, rhs: Self) {
        *self = self.intersection(rhs);
    }
}

#[cfg(feature = "wgpu")]
impl core::fmt::Debug for SharedDeviceCaps {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("SharedDeviceCaps(")?;
        if self.is_empty() {
            return f.write_str("GRAPHICS_COMPUTE)");
        }
        let mut first = true;
        for (flag, name) in [
            (Self::VIDEO_DECODE, "VIDEO_DECODE"),
            (Self::EXTERNAL_INTEROP, "EXTERNAL_INTEROP"),
            (Self::RAY_QUERY, "RAY_QUERY"),
            (Self::DEDICATED_COMPUTE, "DEDICATED_COMPUTE"),
        ] {
            if self.contains(flag) {
                if !first {
                    f.write_str(" | ")?;
                }
                f.write_str(name)?;
                first = false;
            }
        }
        f.write_str(")")
    }
}

#[cfg(feature = "wgpu")]
static SHARED_CAPS: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(SharedDeviceCaps::ALL.bits());

/// Configures the optional capabilities requested when [`shared_device`] initializes.
///
/// Must be called before the first [`shared_device`] call in the process. Returns `true` if `caps`
/// was applied, or `false` if [`shared_device`] has already been initialized.
#[cfg(feature = "wgpu")]
pub fn set_shared_device_caps(caps: SharedDeviceCaps) -> bool {
    let _creating = DEVICE_CREATION
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if SHARED.get().is_some() {
        return false;
    }
    SHARED_CAPS.store(caps.bits(), std::sync::atomic::Ordering::Release);
    true
}

/// Returns the active [`SharedDeviceCaps`] profile configured for [`shared_device`].
#[must_use]
#[cfg(feature = "wgpu")]
pub fn shared_device_caps() -> SharedDeviceCaps {
    SharedDeviceCaps::from_bits_truncate(SHARED_CAPS.load(std::sync::atomic::Ordering::Acquire))
}

/// Every stable feature, minus experimental ones (which need an unsafe instance opt-in) and minus
/// `MAPPABLE_PRIMARY_BUFFERS` (wgpu warns it is a "massive performance footgun" on a discrete GPU;
/// nobody in the cluster maps primary buffers), so ANY adopter's fast path is satisfied without the
/// negotiation failing. `request_max_device` intersects it with the adapter's features.
#[cfg(feature = "wgpu")]
fn stable_features() -> wgpu::Features {
    (wgpu::Features::all() & !wgpu::Features::all_experimental_mask())
        .difference(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS)
}

/// Hardware ray query as a device request: what a `wgpu::DeviceDescriptor` adds so render-rs's
/// path tracer can traverse driver BLAS/TLAS instead of its software BVH (`pt-megakernel`
/// `TraversalBackend::Auto`, 7-20x faster on RTX-class GPUs).
///
/// THE one place in the cluster that turns wgpu's experimental opt-in on for ray query: every
/// device host ([`shared_device`] and the hosts that create their own device) ORs `features` into
/// `required_features` and passes `experimental` as `experimental_features`, so the request and its
/// safety argument cannot drift between hosts.
#[cfg(feature = "wgpu")]
#[derive(Clone, Copy, Debug)]
pub struct RayQueryRequest {
    /// `EXPERIMENTAL_RAY_QUERY` when the adapter reports it, else empty.
    pub features: wgpu::Features,
    /// wgpu's experimental opt-in when `features` is non-empty, else disabled: an adapter without
    /// ray query gets no experimental surface at all.
    pub experimental: wgpu::ExperimentalFeatures,
}

/// [`RayQueryRequest`] for `adapter`.
#[cfg(feature = "wgpu")]
pub fn ray_query_request(adapter: &wgpu::Adapter) -> RayQueryRequest {
    let features = adapter.features() & wgpu::Features::EXPERIMENTAL_RAY_QUERY;
    let experimental = if features.is_empty() {
        wgpu::ExperimentalFeatures::disabled()
    } else {
        // SAFETY: wgpu's contract for the opt-in is that experimental features may carry
        // implementation bugs. Only `EXPERIMENTAL_RAY_QUERY` is requested through it here, and its
        // one consumer (render-rs `pt-megakernel` hardware traversal) builds acceleration
        // structures and ray queries strictly within wgpu's documented ray-query rules (finite ray
        // descriptions, committed hits read after traversal, confirm only on triangle candidates;
        // see that crate's `hw_accel.rs`).
        unsafe { wgpu::ExperimentalFeatures::enabled() }
    };
    RayQueryRequest {
        features,
        experimental,
    }
}

/// Request the high-performance, non-fallback adapter of `instance`: the real discrete GPU, not a
/// software rasterizer.
#[cfg(feature = "wgpu")]
fn request_high_performance_adapter(
    instance: &wgpu::Instance,
) -> Result<wgpu::Adapter, wgpu::RequestAdapterError> {
    pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface: None,
        apply_limit_buckets: false, // wgpu 30
    }))
}

/// Whether `shared_device()` / `compute_device()` may fall back to `wgpu::Backends::GL` after
/// finding no adapter on the initial instance: only when `WGPU_BACKEND` was NOT set explicitly, so
/// an explicit backend override (`WGPU_BACKEND=vulkan`, `WGPU_BACKEND=dx12`, …) never silently
/// downgrades to OpenGL.
#[cfg(feature = "wgpu")]
const fn should_fallback_to_gl(env_backends: Option<wgpu::Backends>) -> bool {
    env_backends.is_none()
}

/// Ordered backend probe stages used by [`open_shared_instance_and_adapter`].
///
/// When `env_backends` (`WGPU_BACKEND`) is set, probes ONLY that exact backend set with no silent
/// fallback. When unset:
/// - On Windows, probes `VULKAN` first (~8 ms `request_adapter`) and only initializes `DX12`
///   (~650-780 ms `D3D12CreateDevice` enumeration across DXGI adapters) if Vulkan fails or yields
///   only a software (`DeviceType::Cpu`) adapter, followed by `GL` as a last resort.
/// - On non-Windows targets, probes `PRIMARY` then `GL`.
#[cfg(feature = "wgpu")]
fn backend_probe_order(
    env_backends: Option<wgpu::Backends>,
    is_windows: bool,
) -> Vec<wgpu::Backends> {
    if !should_fallback_to_gl(env_backends) {
        return vec![env_backends.unwrap_or(wgpu::Backends::PRIMARY)];
    }
    if is_windows {
        vec![
            wgpu::Backends::VULKAN,
            wgpu::Backends::DX12,
            wgpu::Backends::GL,
        ]
    } else {
        vec![wgpu::Backends::PRIMARY, wgpu::Backends::GL]
    }
}

/// Builds an [`wgpu::InstanceDescriptor`] targeting `backends` while honoring all other wgpu
/// instance environment variables (`WGPU_DEBUG`, `WGPU_VALIDATION`, `WGPU_DX12_*`, …).
#[cfg(feature = "wgpu")]
fn shared_instance_descriptor_for(backends: wgpu::Backends) -> wgpu::InstanceDescriptor {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = backends;
    let mut desc = desc.with_env();
    if wgpu::Backends::from_env().is_none() {
        desc.backends = backends;
    }
    desc
}

/// Build the shared/compute `wgpu::Instance` and negotiate its high-performance adapter.
///
/// When `WGPU_BACKEND` is explicitly set, uses [`shared_instance_descriptor`] strictly with zero
/// silent fallback. When `WGPU_BACKEND` is unset:
/// - On Windows, tries `Backends::VULKAN` first (accepting any hardware adapter immediately in
///   ~8 ms without paying ~650-780 ms to enumerate DX12 adapters that would be discarded), falling
///   back to `Backends::DX12` and then `Backends::GL` only if Vulkan fails or yields only a
///   software (`DeviceType::Cpu`) adapter.
/// - On other platforms, tries `Backends::PRIMARY` then falls back to `Backends::GL`.
#[cfg(feature = "wgpu")]
fn open_shared_instance_and_adapter()
-> Result<(wgpu::Instance, wgpu::Adapter), wgpu::RequestAdapterError> {
    let env_backends = wgpu::Backends::from_env();
    let probe_order = backend_probe_order(env_backends, cfg!(windows));

    if env_backends.is_some() {
        let instance = wgpu::Instance::new(shared_instance_descriptor());
        let adapter = request_high_performance_adapter(&instance)?;
        return Ok((instance, adapter));
    }

    let mut software_fallback: Option<(wgpu::Instance, wgpu::Adapter)> = None;
    let mut first_err: Option<wgpu::RequestAdapterError> = None;

    for (stage_idx, backends) in probe_order.into_iter().enumerate() {
        let instance = wgpu::Instance::new(shared_instance_descriptor_for(backends));
        match request_high_performance_adapter(&instance) {
            Ok(adapter) => {
                let info = adapter.get_info();
                if info.device_type != wgpu::DeviceType::Cpu {
                    if stage_idx > 0 {
                        log::info!(
                            "gpu-info: earlier backend probe(s) yielded no hardware adapter; \
                             selected {:?} ({})",
                            info.backend,
                            info.name
                        );
                    }
                    return Ok((instance, adapter));
                }
                log::info!(
                    "gpu-info: {:?} probe returned software adapter ({}); continuing fallback probe",
                    info.backend,
                    info.name
                );
                if software_fallback.is_none() {
                    software_fallback = Some((instance, adapter));
                }
            }
            Err(err) => {
                if first_err.is_none() {
                    first_err = Some(err);
                }
            }
        }
    }

    if let Some(pair) = software_fallback {
        return Ok(pair);
    }
    Err(first_err.unwrap_or(wgpu::RequestAdapterError::NotFound {
        active_backends: wgpu::Backends::empty(),
        requested_backends: wgpu::Backends::PRIMARY,
        supported_backends: wgpu::Backends::empty(),
        no_fallback_backends: wgpu::Backends::empty(),
        no_adapter_backends: wgpu::Backends::empty(),
        incompatible_surface_backends: wgpu::Backends::empty(),
    }))
}

/// Cached result of THE single process-wide device negotiation. `None` = the negotiation ran and
/// no adapter/device was available — a cached negative, so a GPU-less machine does not re-probe
/// on every call.
#[cfg(feature = "wgpu")]
static SHARED: std::sync::OnceLock<Option<SharedGpu>> = std::sync::OnceLock::new();

/// The instance descriptor of [`shared_device`] and [`compute_device`]: starts from
/// [`wgpu::Backends::PRIMARY`] (Vulkan | DX12 | Metal | BrowserWebGpu) without a display handle,
/// then applies every instance-level wgpu environment variable (`InstanceDescriptor::with_env`),
/// so `WGPU_BACKEND` (including `WGPU_BACKEND=gl`) overrides the backend set for the process.
///
/// Excluding `GL` from the default descriptor prevents Windows from initializing WGL and spawning
/// the unused `"wgpu-hal WGL Instance Thread"` + hidden window on Vulkan/DX12 machines; machines
/// whose only usable adapter is OpenGL still fall back to `wgpu::Backends::GL` automatically inside
/// [`shared_device`] and [`compute_device`] when `WGPU_BACKEND` is unset.
#[cfg(feature = "wgpu")]
pub fn shared_instance_descriptor() -> wgpu::InstanceDescriptor {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = wgpu::Backends::PRIMARY;
    desc.with_env()
}

/// Borrow the process-wide shared GPU context, negotiating it EXACTLY ONCE.
///
/// This is THE single `Instance` / `request_adapter` / `request_device` negotiation for the whole
/// process. Every GPU consumer in the cluster should ADOPT this context — cloning the handles into
/// its own `from_parts` / `from_wgpu` adopter — rather than creating its own [`wgpu::Instance`].
/// Independent negotiations were the historical cause of test-suite hangs and split decoded/compute
/// results across two physical devices.
///
/// The device is built with the adapter's MAXIMUM limits and every supported *stable* feature
/// ([`wgpu::Features::all`] minus [`wgpu::Features::all_experimental_mask`] and minus
/// [`wgpu::Features::MAPPABLE_PRIMARY_BUFFERS`], intersected with the adapter's real feature set),
/// so an adopter that needs e.g. `TIMESTAMP_QUERY` or
/// `TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES` for its fast path finds them present, while an
/// adopter that doesn't simply ignores them. `MAPPABLE_PRIMARY_BUFFERS` is excluded because wgpu
/// treats enabling it on a discrete GPU as a performance footgun and nobody maps primary buffers.
/// Of the experimental features only hardware ray query is requested, through
/// [`ray_query_request`] (where the adapter has it): render-rs's path tracer runs its driver
/// traversal on it. Mesh shaders, cooperative matrices and the rest stay off.
///
/// **The module containing this crate is pinned first** (never unmapped for the rest of the
/// process). The shared device is process-lifetime state: it lives in a `static` that is never
/// dropped, and wgpu runs threads for it. Inside a dynamically loaded module (an OpenFX plug-in,
/// for example) that the host later unloads, those threads executed unmapped code (an access
/// violation) and every reload leaked a whole device. Pinning keeps the code mapped and makes later
/// loads reuse the image, so the negotiation stays ONE per process; the host's unload still runs
/// the plug-in's own unload actions. In an executable the pin is a no-op.
///
/// Returns `None` (cached) when the module cannot be pinned, when no adapter is available or when
/// device creation fails — never panics. A pin failure is logged as an error with its reason:
/// no device is created in a module that could be unmapped under it.
/// [`OnceLock::get_or_init`](std::sync::OnceLock::get_or_init) collapses concurrent first callers into ONE negotiation.
///
/// **The instance prefers [`wgpu::Backends::PRIMARY`] and honours wgpu's instance-level
/// environment variables** ([`shared_instance_descriptor`]), read once, at the first call:
/// without `WGPU_BACKEND`, `shared_device()` probes `PRIMARY` (Vulkan | DX12 | Metal | WebGPU)
/// first so Windows never spawns the unused `"wgpu-hal WGL Instance Thread"` and its hidden
/// window, falling back to `Backends::GL` only if no PRIMARY adapter is available. Setting
/// `WGPU_BACKEND` (for example `dx12`, `vulkan`, or `gl`) selects the exact backend set for the
/// whole process with no silent fallback; the [`wgpu::InstanceFlags`] variables (`WGPU_DEBUG`,
/// `WGPU_VALIDATION`, `WGPU_GPU_BASED_VALIDATION`, `WGPU_VALIDATION_INDIRECT_CALL`,
/// `WGPU_DISCARD_HAL_LABELS`, `WGPU_ALLOW_UNDERLYING_NONCOMPLIANT_ADAPTER`,
/// `WGPU_STRICT_WEBGPU_COMPLIANCE`) and the backend options (`WGPU_DX12_COMPILER`, `WGPU_DX12_*`,
/// `WGPU_GLES_MINOR_VERSION`, `WGPU_GL_*`, `WGPU_NOOP_BACKEND`) apply too. Unset variables change
/// nothing. The adapter choice stays high-performance, non-fallback: `WGPU_POWER_PREF` and
/// `WGPU_ADAPTER_NAME` are not read.
#[cfg(feature = "wgpu")]
pub fn shared_device() -> Option<&'static SharedGpu> {
    SHARED
        .get_or_init(|| {
            if let Err(error) = pin::pin_containing_module() {
                log::error!(
                    "gpu-info: no shared device: the module that would own it cannot be pinned \
                     ({error}); unloading it would leave the device's threads running unmapped code"
                );
                return None;
            }
            let (instance, adapter) = open_shared_instance_and_adapter().ok()?;
            let _creating = DEVICE_CREATION
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let caps = shared_device_caps();
            let ray_query = if caps.contains(SharedDeviceCaps::RAY_QUERY) {
                ray_query_request(&adapter)
            } else {
                RayQueryRequest {
                    features: wgpu::Features::empty(),
                    experimental: wgpu::ExperimentalFeatures::disabled(),
                }
            };
            let features = (stable_features() & adapter.features()) | ray_query.features;
            let limits = adapter.limits();

            // FIRST try the custom Vulkan shared device when the active capability profile asks
            // for video decode, external interop, or a dedicated compute queue. When only
            // `SharedDeviceCaps::GRAPHICS_COMPUTE` is requested, skip custom Vulkan queue/extension
            // setup and take the fast standard `request_device` path directly.
            #[cfg(not(target_arch = "wasm32"))]
            if caps.needs_custom_vk_open() {
                if let Some((device, queue, vulkan)) =
                    shared_vk::open_shared(&adapter, features, &limits, caps)
                {
                    if caps.contains(SharedDeviceCaps::VIDEO_DECODE)
                        && vulkan.decode_queue.is_none()
                    {
                        log::warn!(
                            "gpu-info: shared Vulkan device opened without video-decode queue \
                             (external_interop={}); a hardware video decoder will need its own device",
                            vulkan.has_external_interop()
                        );
                    }
                    return Some(SharedGpu {
                        device,
                        queue,
                        adapter,
                        instance,
                        vulkan: Some(vulkan),
                    });
                }
                log::warn!(
                    "gpu-info: no shared decode-capable device on the {:?} backend; a hardware decoder \
                     will need its own device and every decoded frame will be copied through host \
                     memory",
                    adapter.get_info().backend
                );
            }
            let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("gpu-info shared device"),
                required_features: features,
                required_limits: limits,
                experimental_features: ray_query.experimental,
                ..Default::default()
            }))
            .inspect_err(|e| log::error!("gpu-info: no shared device: request_device failed: {e}"))
            .ok()?;
            Some(SharedGpu {
                device,
                queue,
                adapter,
                instance,
                #[cfg(not(target_arch = "wasm32"))]
                vulkan: None,
            })
        })
        .as_ref()
}

/// A process-wide device of its own for GPU work whose results come back to host memory (the OpenFX
/// effects' CPU-site compute: ofx-rs `ofx::gpu_wgpu`, `ofx-fractal`).
///
/// **Why not [`shared_device`]:** a device has one queue, and its work runs in submission order. A
/// long dispatch on the device the UI draws and presents on holds every later UI frame behind it:
/// measured on an RTX 3080 Ti (Windows 11, 2026-09-28), a tiny dispatch waited 400 ms (median) behind
/// 425 ms dispatches on the same device, and 12 ms (median, 30 ms max) behind the same dispatches on
/// another device of the same adapter - the OS time-slices GPU contexts. Work that is read back
/// anyway gains nothing from sharing the device, so it gets its own.
///
/// **Only between workgroups:** the GPU switches contexts at workgroup boundaries, so what the
/// other device waits for is how long this device's workgroups run, not its dispatches. Same GPU,
/// dispatches of ~450 ms: 16384 groups of 64 -> 12 ms; 4096 groups -> 110 ms; 1024 groups -> 465 ms.
/// Work on this device must therefore keep each workgroup short: many groups, little work per
/// invocation (no long per-invocation sample loops).
///
/// Negotiated once, like [`shared_device`] (same instance environment, adapter choice, maximum
/// limits and stable features; no video extensions), in the module [`shared_device`] pins, and never
/// dropped. A process that uses only this one (an OpenFX plug-in in another host) creates one device.
/// Resources of one device cannot be used on the other.
#[cfg(feature = "wgpu")]
pub fn compute_device() -> Option<&'static ComputeGpu> {
    compute_device_status().ok()
}

/// The cached compute-device negotiation, including why Auto must use CPU when it failed.
/// The device and its failure are negotiated exactly once, as in [`compute_device`].
#[cfg(feature = "wgpu")]
pub fn compute_device_status() -> Result<&'static ComputeGpu, &'static str> {
    static COMPUTE: std::sync::OnceLock<Result<ComputeGpu, String>> = std::sync::OnceLock::new();
    COMPUTE
        .get_or_init(|| {
            pin::pin_containing_module().map_err(|error| {
                let reason = format!("the plug-in module cannot be pinned: {error}");
                log::error!("gpu-info: no compute device: {reason}");
                reason
            })?;
            let (instance, adapter) = open_shared_instance_and_adapter()
                .map_err(|error| format!("no high-performance compute adapter: {error}"))?;
            let _creating = DEVICE_CREATION
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let features = stable_features() & adapter.features();
            open_compute_device(adapter, instance, features)
        })
        .as_ref()
        .map_err(String::as_str)
}

/// The compute device of `adapter` with `features` (already intersected with the adapter's) and the adapter's maximum limits: through
/// [`compute_vk`] on a Vulkan adapter (the optical-flow queue and the raw handles when available), the plain
/// [`request_max_device`] elsewhere.
#[cfg(feature = "wgpu")]
fn open_compute_device(
    adapter: wgpu::Adapter,
    instance: wgpu::Instance,
    features: wgpu::Features,
) -> Result<ComputeGpu, String> {
    #[cfg(any(
        windows,
        target_os = "linux",
        target_os = "android",
        target_os = "freebsd"
    ))]
    {
        let (device, queue, optical_flow, raw) =
            compute_vk::open_compute(&adapter, features, &adapter.limits())?;
        Ok(ComputeGpu {
            device,
            queue,
            adapter,
            instance,
            optical_flow,
            raw,
        })
    }
    #[cfg(not(any(
        windows,
        target_os = "linux",
        target_os = "android",
        target_os = "freebsd"
    )))]
    {
        let (device, queue) =
            pollster::block_on(request_max_device(&adapter, features)).map_err(|error| {
                format!(
                    "cannot create compute device on {}: {error}",
                    adapter.get_info().name
                )
            })?;
        Ok(ComputeGpu {
            device,
            queue,
            adapter,
            instance,
            optical_flow: None,
        })
    }
}

/// The compute device for an **Auto** decision: [`compute_device_status`] when its adapter is hardware, else the
/// reason Auto must use the CPU.
///
/// **Why:** on a machine without a GPU (CI runners, VMs, render-farm servers, RDP sessions) the non-fallback
/// `HighPerformance` request still returns a software rasterizer (WARP on DX12, llvmpipe / lavapipe on Vulkan / GL:
/// `wgpu::DeviceType::Cpu`). Compiling the heavy shaders for it takes minutes (FXC on the 3D fractal) and a software
/// rasterizer is slower than the CPU engines anyway, so "a device exists" is not "a GPU exists". An explicit WGPU
/// choice keeps using [`compute_device`] / [`compute_device_status`], which still return that adapter.
///
/// Computed once from the one cached negotiation; the reason names the adapter and is shown in the effects' Auto label.
#[cfg(feature = "wgpu")]
pub fn auto_compute_device() -> Result<&'static ComputeGpu, &'static str> {
    static AUTO: std::sync::OnceLock<Result<&'static ComputeGpu, String>> =
        std::sync::OnceLock::new();
    AUTO.get_or_init(|| {
        let gpu = compute_device_status().map_err(str::to_owned)?;
        match software_reason(&gpu.adapter.get_info()) {
            Some(reason) => {
                log::info!("gpu-info: Auto computes on the CPU: {reason}");
                Err(reason)
            }
            None => Ok(gpu),
        }
    })
    .as_ref()
    .map(|gpu| *gpu)
    .map_err(String::as_str)
}

/// Why Auto must not compute on `info`'s adapter: `Some` for a software rasterizer
/// (`DeviceType::Cpu`), `None` for any hardware or virtualized GPU. The pure half of [`auto_compute_device`].
#[cfg(feature = "wgpu")]
fn software_reason(info: &wgpu::AdapterInfo) -> Option<String> {
    (info.device_type == wgpu::DeviceType::Cpu).then(|| {
        format!(
            "only a software adapter ({}) is available: Auto computes on the CPU",
            info.name
        )
    })
}

/// The device of [`compute_device`]: `Arc`-backed handles, clone to adopt.
#[cfg(feature = "wgpu")]
pub struct ComputeGpu {
    /// The compute device (maximum limits, every stable feature).
    pub device: wgpu::Device,
    /// Its queue.
    pub queue: wgpu::Queue,
    /// The adapter it was created from (limits, info).
    pub adapter: wgpu::Adapter,
    /// The instance the adapter came from, for a consumer that must be handed all four handles of one setup (an ML
    /// runtime that adopts an existing device, as cubecl's `WgpuSetup` does).
    pub instance: wgpu::Instance,
    /// The optical-flow queue (`VK_NV_optical_flow`) the device was opened with, when the adapter reports the extension,
    /// its feature, a family apart from wgpu's and Vulkan 1.3 ([`compute_vk`]); `None` otherwise. Its one user is
    /// ofx-rs `ofx-motion` `vk_nv`, which owns the queue's submit lock.
    pub optical_flow: Option<OpticalFlow>,
    /// The device's raw Vulkan handles, read once at opening ([`compute_vk::VulkanHandles`]); `None` on a DX12 device.
    /// Consumers take them here instead of calling `as_hal` (ofx-motion `vk_nv`, the vfx-compute Vulkan executor).
    #[cfg(any(
        windows,
        target_os = "linux",
        target_os = "android",
        target_os = "freebsd"
    ))]
    pub raw: Option<VulkanHandles>,
}

#[cfg(feature = "wgpu")]
impl ComputeGpu {
    /// Largest `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` VRAM heap size (in bytes) when at
    /// least [`REBAR_MIN_BYTES`] (256 MiB, indicating Resizable BAR / Smart Access Memory), or `0`
    /// otherwise.
    #[must_use]
    pub fn rebar_vram_bytes(&self) -> u64 {
        adapter_rebar_vram_bytes(&self.adapter)
    }

    /// Whether this GPU uses unified CPU/GPU memory (e.g. Jetson Orin Vulkan `INTEGRATED_GPU`
    /// with `DEVICE_LOCAL | HOST_VISIBLE` heap, or Apple Silicon Metal `hasUnifiedMemory`).
    #[must_use]
    pub fn is_unified_memory(&self) -> bool {
        context_is_unified_memory(&self.adapter, &self.device)
    }
}

/// Major wgpu version this crate targets. Pinned to the `wgpu = "30"` dependency in
/// `Cargo.toml`; semver keeps the major at 30 for every 30.x patch.
#[cfg(feature = "wgpu")]
const WGPU_VERSION: &str = "30";

// Gated with the half they exercise: every fixture here builds a `GpuReport`, which only exists
// when the `wgpu` feature is on. `os` is covered by its own module's tests, which stay available
// in a CPU-only build — that being the point of the split.
#[cfg(all(test, feature = "wgpu"))]
mod tests {
    use super::*;

    /// `software_reason` over every `DeviceType`: only a software rasterizer is refused, and the reason names it.
    #[test]
    fn auto_refuses_only_software_adapters() {
        let adapter = |device_type| {
            let mut info = wgpu::AdapterInfo::new(device_type, wgpu::Backend::Vulkan);
            info.name = "Test Adapter".into();
            info
        };
        let reason = software_reason(&adapter(wgpu::DeviceType::Cpu))
            .expect("a software adapter is refused");
        assert!(
            reason.contains("Test Adapter") && reason.contains("CPU"),
            "{reason}"
        );
        for hardware in [
            wgpu::DeviceType::DiscreteGpu,
            wgpu::DeviceType::IntegratedGpu,
            wgpu::DeviceType::VirtualGpu,
            wgpu::DeviceType::Other,
        ] {
            assert_eq!(software_reason(&adapter(hardware)), None, "{hardware:?}");
        }
    }

    /// A GPU-free synthetic report for testing serialization and diffing.
    fn sample() -> GpuReport {
        GpuReport {
            wgpu_info_version: "0.1.0".into(),
            wgpu_version: "29".into(),
            backends_requested: vec!["vulkan".into()],
            adapters: vec![AdapterReport {
                name: "Test GPU".into(),
                backend: "vulkan".into(),
                device_type: "DiscreteGpu".into(),
                vendor: 0x10de,
                vendor_name: Some("NVIDIA".into()),
                device: 0x1234,
                pci_bus_id: "0000:01:00.0".into(),
                driver: "test".into(),
                driver_info: "1.0".into(),
                subgroup_min_size: 32,
                subgroup_max_size: 32,
                features: vec!["TEXTURE_BINDING_ARRAY".into()],
                limits: wgpu::Limits::default(),
                downlevel: DownlevelReport {
                    is_webgpu_compliant: true,
                    shader_model: "Sm5".into(),
                    flags: vec!["COMPUTE_SHADERS".into()],
                },
                texture_formats: vec![],
            }],
        }
    }

    /// MSAA flag -> concrete counts mapping is GPU-free (synthetic flags), so it runs anywhere.
    #[test]
    fn sample_counts_from_flags_maps_msaa() {
        use wgpu::TextureFormatFeatureFlags as F;
        // No MSAA flags -> only single-sampled.
        assert_eq!(crate::model::sample_counts_from_flags(F::empty()), vec![1]);
        // 2x + 4x present, 8x/16x absent.
        let counts = crate::model::sample_counts_from_flags(F::MULTISAMPLE_X2 | F::MULTISAMPLE_X4);
        assert_eq!(counts, vec![1, 2, 4]);
    }

    #[test]
    fn json_round_trip() {
        let report = sample();
        let json = serde_json::to_string(&report).unwrap();
        let back: GpuReport = serde_json::from_str(&json).unwrap();
        assert_eq!(report, back);
    }

    #[test]
    fn diff_identical_is_empty() {
        assert!(sample().diff(&sample()).is_empty());
    }

    /// Requires a real GPU adapter; run with `cargo test -- --ignored`.
    #[test]
    #[ignore = "requires a real GPU adapter"]
    fn live_query_reports_real_limits() {
        let report = query();
        assert!(
            !report.adapters.is_empty(),
            "no adapters enumerated on this system"
        );
        assert!(
            report
                .adapters
                .iter()
                .any(|a| a.limits.max_storage_buffers_per_shader_stage >= 8),
            "expected at least one adapter at or above the baseline storage-buffer limit"
        );
    }

    /// Pins the single-negotiation guarantee: two calls return the SAME `&SharedGpu`.
    /// Requires a real GPU adapter; run with `cargo test -- --ignored`.
    #[test]
    #[ignore = "requires a GPU"]
    fn shared_device_is_singleton() {
        let a = shared_device().expect("no shared GPU device available on this system");
        let b = shared_device().expect("shared device vanished on the second call");
        assert!(
            std::ptr::eq(a, b),
            "shared_device() returned two distinct contexts — negotiation ran more than once"
        );
    }

    /// Without `WGPU_BACKEND` the shared instance starts with `Backends::PRIMARY` (excluding GL so
    /// Windows never spawns the unused WGL instance thread). A process that sets `WGPU_BACKEND`
    /// cannot check the unset default: the test says so and skips.
    #[test]
    fn shared_instance_descriptor_without_env_uses_primary_backends() {
        if let Some(value) = std::env::var_os("WGPU_BACKEND") {
            println!("SKIPPED: WGPU_BACKEND={value:?} is set in this test process");
            return;
        }
        let backends = shared_instance_descriptor().backends;
        assert_eq!(backends, wgpu::Backends::PRIMARY);
        assert!(
            !backends.contains(wgpu::Backends::GL),
            "default shared instance descriptor must exclude GL so Windows does not spawn a WGL thread"
        );
    }

    /// GL fallback runs only when `WGPU_BACKEND` was unset: an explicit backend selection must
    /// never silently downgrade to OpenGL.
    #[test]
    fn gl_fallback_policy_respects_explicit_env_override() {
        assert!(should_fallback_to_gl(None));
        for explicit in [
            wgpu::Backends::VULKAN,
            wgpu::Backends::DX12,
            wgpu::Backends::METAL,
            wgpu::Backends::GL,
            wgpu::Backends::PRIMARY,
        ] {
            assert!(
                !should_fallback_to_gl(Some(explicit)),
                "explicit WGPU_BACKEND ({explicit:?}) must not fall back to GL"
            );
        }
    }

    /// Windows auto-probe order tries Vulkan first (avoiding ~650-780 ms wasted DX12 adapter
    /// enumeration), then falls back to DX12 and GL. Explicit `WGPU_BACKEND` never falls back.
    #[test]
    fn backend_probe_order_prefers_vulkan_on_windows_and_respects_env() {
        assert_eq!(
            backend_probe_order(None, true),
            vec![
                wgpu::Backends::VULKAN,
                wgpu::Backends::DX12,
                wgpu::Backends::GL,
            ]
        );
        assert_eq!(
            backend_probe_order(None, false),
            vec![wgpu::Backends::PRIMARY, wgpu::Backends::GL]
        );
        for explicit in [
            wgpu::Backends::VULKAN,
            wgpu::Backends::DX12,
            wgpu::Backends::PRIMARY,
            wgpu::Backends::GL,
        ] {
            assert_eq!(backend_probe_order(Some(explicit), true), vec![explicit]);
            assert_eq!(backend_probe_order(Some(explicit), false), vec![explicit]);
        }
    }

    /// `SharedDeviceCaps` presets, bitmask ops, and custom-Vulkan routing invariants.
    #[test]
    fn shared_device_caps_presets_and_routing() {
        assert_eq!(SharedDeviceCaps::default(), SharedDeviceCaps::ALL);
        assert!(SharedDeviceCaps::GRAPHICS_COMPUTE.is_empty());
        assert!(!SharedDeviceCaps::GRAPHICS_COMPUTE.needs_custom_vk_open());

        assert!(SharedDeviceCaps::ALL.contains(SharedDeviceCaps::VIDEO_DECODE));
        assert!(SharedDeviceCaps::ALL.contains(SharedDeviceCaps::EXTERNAL_INTEROP));
        assert!(SharedDeviceCaps::ALL.contains(SharedDeviceCaps::RAY_QUERY));
        assert!(SharedDeviceCaps::ALL.contains(SharedDeviceCaps::DEDICATED_COMPUTE));
        assert!(SharedDeviceCaps::ALL.needs_custom_vk_open());

        // Ray query alone runs on standard `adapter.request_device`, no custom Vulkan HAL open.
        assert!(!SharedDeviceCaps::RAY_QUERY.needs_custom_vk_open());
        assert!(SharedDeviceCaps::VIDEO_DECODE.needs_custom_vk_open());
        assert!(SharedDeviceCaps::EXTERNAL_INTEROP.needs_custom_vk_open());
        assert!(SharedDeviceCaps::DEDICATED_COMPUTE.needs_custom_vk_open());

        let combo = SharedDeviceCaps::VIDEO_DECODE | SharedDeviceCaps::RAY_QUERY;
        assert!(combo.contains(SharedDeviceCaps::VIDEO_DECODE));
        assert!(combo.contains(SharedDeviceCaps::RAY_QUERY));
        assert!(!combo.contains(SharedDeviceCaps::EXTERNAL_INTEROP));
        assert_eq!(
            combo.difference(SharedDeviceCaps::VIDEO_DECODE),
            SharedDeviceCaps::RAY_QUERY
        );
        assert_eq!(
            SharedDeviceCaps::from_bits_truncate(u32::MAX),
            SharedDeviceCaps::ALL
        );
        assert_eq!(
            format!("{:?}", SharedDeviceCaps::GRAPHICS_COMPUTE),
            "SharedDeviceCaps(GRAPHICS_COMPUTE)"
        );
        assert!(format!("{:?}", SharedDeviceCaps::ALL).contains("VIDEO_DECODE"));
    }

    /// Calling `set_shared_device_caps` after `shared_device()` has initialized must return `false`
    /// without mutating the active profile.
    #[test]
    fn set_shared_device_caps_returns_false_after_init() {
        let _ = shared_device();
        let before = shared_device_caps();
        assert!(!set_shared_device_caps(SharedDeviceCaps::GRAPHICS_COMPUTE));
        assert_eq!(shared_device_caps(), before);
    }

    /// GPU-free OnceLock idempotency: repeated calls yield the same cached state (both `Some`
    /// or both `None`) and a pointer-stable `&'static`. Safe even without a GPU (returns `None`).
    #[test]
    fn shared_device_is_idempotent() {
        let first = shared_device();
        let second = shared_device();
        assert_eq!(
            first.is_some(),
            second.is_some(),
            "shared_device() Option-state changed between calls"
        );
        match (first, second) {
            (Some(a), Some(b)) => {
                assert!(std::ptr::eq(a, b), "cached context is not pointer-stable")
            }
            (None, None) => {}
            _ => unreachable!("is_some() equality already asserted above"),
        }
    }

    /// The shared device carries hardware ray query exactly when its adapter has it, and the
    /// request turns wgpu's experimental opt-in on only then. Without a GPU there is nothing to
    /// check (reported, not silently passed).
    #[test]
    fn shared_device_requests_ray_query_where_supported() {
        let Some(gpu) = shared_device() else {
            eprintln!("shared_device_requests_ray_query_where_supported: no GPU adapter; skipped");
            return;
        };
        let request = ray_query_request(&gpu.adapter);
        let supported = gpu
            .adapter
            .features()
            .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY);
        assert_eq!(
            request
                .features
                .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY),
            supported
        );
        assert_eq!(
            request.features.is_empty(),
            !supported,
            "nothing but ray query is requested"
        );
        assert_eq!(
            gpu.device
                .features()
                .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY),
            supported,
            "the shared device must carry ray query exactly when the adapter supports it"
        );
    }

    #[test]
    fn diff_detects_limit_change() {
        let a = sample();
        let mut b = sample();
        b.adapters[0].limits.max_storage_buffers_per_shader_stage = 64;
        let diff = a.diff(&b);
        assert_eq!(diff.len(), 1);
        assert!(diff[0].contains("maxStorageBuffersPerShaderStage"));
        assert!(diff[0].contains("8 -> 64"));
    }

    /// Calls `vram_budget_bytes` against live adapters; no panic.
    #[test]
    #[ignore = "requires a GPU"]
    fn live_vram_budget_no_panic() {
        let report = query();
        if report.adapters.is_empty() {
            return;
        }
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = wgpu::Backends::all();
        let instance = wgpu::Instance::new(desc);
        let adapters = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::all()));
        for adapter in &adapters {
            let budget = vram_budget_bytes(adapter);
            println!(
                "{}: vram_budget_bytes = {:?}",
                adapter.get_info().name,
                budget
            );
        }
    }

    #[test]
    fn surface_format_and_usage_reject_srgb_and_bgra_storage() {
        let caps_formats = [
            wgpu::TextureFormat::Bgra8UnormSrgb,
            wgpu::TextureFormat::Bgra8Unorm,
            wgpu::TextureFormat::Rgba16Float,
        ];
        assert_eq!(
            preferred_surface_format(&caps_formats),
            Some(wgpu::TextureFormat::Bgra8Unorm)
        );
        assert_eq!(
            preferred_surface_format_with_srgb(&caps_formats, true),
            Some(wgpu::TextureFormat::Bgra8UnormSrgb)
        );
        assert_eq!(
            preferred_surface_format_with_srgb(
                &[
                    wgpu::TextureFormat::Rgba8Unorm,
                    wgpu::TextureFormat::Rgba8UnormSrgb,
                ],
                true,
            ),
            Some(wgpu::TextureFormat::Rgba8UnormSrgb)
        );
        assert_eq!(
            preferred_surface_format(&[wgpu::TextureFormat::Rgba16Float]),
            Some(wgpu::TextureFormat::Rgba16Float)
        );
        assert_eq!(preferred_surface_format(&[]), None);

        let both = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::STORAGE_BINDING;
        assert_eq!(
            safe_surface_usage(wgpu::TextureFormat::Bgra8UnormSrgb, both, true),
            wgpu::TextureUsages::RENDER_ATTACHMENT
        );
        assert_eq!(
            safe_surface_usage(wgpu::TextureFormat::Bgra8Unorm, both, true),
            wgpu::TextureUsages::RENDER_ATTACHMENT
        );
        assert_eq!(
            safe_surface_usage(wgpu::TextureFormat::Rgba8UnormSrgb, both, true),
            wgpu::TextureUsages::RENDER_ATTACHMENT
        );
        assert_eq!(
            safe_surface_usage(wgpu::TextureFormat::Rgba8Unorm, both, true),
            both
        );
        assert_eq!(
            safe_surface_usage(wgpu::TextureFormat::Rgba16Float, both, true),
            both
        );
        assert_eq!(
            safe_surface_usage(wgpu::TextureFormat::Rgba16Float, both, false),
            wgpu::TextureUsages::RENDER_ATTACHMENT
        );
        // Empty supported usages still fall back to RENDER_ATTACHMENT only.
        assert_eq!(
            safe_surface_usage(
                wgpu::TextureFormat::Rgba8Unorm,
                wgpu::TextureUsages::empty(),
                true,
            ),
            wgpu::TextureUsages::RENDER_ATTACHMENT
        );
        // Non-empty supported usages lacking RENDER_ATTACHMENT must NOT force it.
        assert_eq!(
            safe_surface_usage(
                wgpu::TextureFormat::Rgba8Unorm,
                wgpu::TextureUsages::STORAGE_BINDING,
                true,
            ),
            wgpu::TextureUsages::STORAGE_BINDING
        );
        assert_eq!(
            safe_surface_usage(
                wgpu::TextureFormat::Bgra8Unorm,
                wgpu::TextureUsages::COPY_DST,
                true,
            ),
            wgpu::TextureUsages::empty()
        );
    }

    #[cfg(target_vendor = "apple")]
    #[test]
    fn apple_metal_adapter_budget_and_unified_match_context() {
        let Some(shared) = shared_device() else {
            return;
        };
        let adapter_budget =
            vram_budget_bytes(&shared.adapter).expect("Apple Metal adapter budget");
        let ctx_budget = vram_budget_from_context(GpuVramContext {
            adapter: &shared.adapter,
            device: &shared.device,
        })
        .expect("Apple Metal context budget");
        assert!(adapter_budget > 0);
        assert_eq!(adapter_budget, ctx_budget);
        assert_eq!(
            adapter_is_unified_memory(&shared.adapter),
            device_is_unified_memory(&shared.device)
        );
    }
}
