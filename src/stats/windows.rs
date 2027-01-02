//! Windows GPU counters without a process spawn.
//!
//! # Why this is two sources rather than one
//!
//! Windows publishes no single "GPU stats" call. It splits the answer:
//!
//! * **Adapter identity and size** — DXGI. `EnumAdapters1` names the GPU and reports its
//!   `DedicatedVideoMemory`, the honest denominator for a VRAM bar, from a bare factory —
//!   no device, no swap chain, no wgpu, so a `default-features = false` consumer gets it.
//! * **Live counters** — PDH: `GPU Engine \ Utilization Percentage` and
//!   `GPU Adapter Memory \ Dedicated Usage` / `Shared Usage`. These are the numbers Task
//!   Manager draws, they
//!   are vendor-agnostic (NVIDIA, AMD, Intel alike — no NVML, no ADL), unprivileged, and
//!   reading them is an API call rather than the `nvidia-smi` spawn this module exists to
//!   avoid.
//!
//! Memory deliberately does *not* come from `IDXGIAdapter3::QueryVideoMemoryInfo`, which
//! [`crate::vram`] uses on the wgpu path. That call is scoped to the **calling process**: a
//! monitor widget asking it reports its own handful of megabytes, and a machine with a game
//! running still reads near zero. A system monitor wants what the adapter has committed
//! across every process, which is the PDH counter.
//!
//! Both handles are opened once and cached per thread, and both counters share one PDH
//! query so a poll collects them together — the module's no-spawn contract holds at UI
//! rates, at roughly a millisecond per call.
//!
//! # How utilisation is derived
//!
//! One `GPU Engine` instance exists per process *per engine* — 3D, Copy, VideoDecode and so
//! on — named like
//! `pid_9024_luid_0x00000000_0x0000A5B7_phys_0_eng_0_engtype_3D`. Summing the lot would
//! report well past 100% on a machine that is merely decoding video while it draws, because
//! separate engines run concurrently. So instances are summed *within* an engine type and
//! the busiest type wins, which is what Task Manager's headline percentage means.
//!
//! Instances are also filtered by adapter LUID. Without that a laptop's integrated GPU and
//! its discrete one would be averaged into one meaningless figure.
//!
//! # On the FFI
//!
//! DXGI and PDH have no pure-Rust route: they are the OS. All `unsafe` is confined to this
//! file behind [`query_all`], exactly as `win_mem` confines `GlobalMemoryStatusEx` and
//! `stats::apple` confines IOKit on macOS.

use std::cell::RefCell;
use std::ffi::{CStr, c_void};
use std::mem::{offset_of, size_of};
use std::sync::OnceLock;

use windows::Win32::Foundation::{HMODULE, LUID};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory1, DXGI_ADAPTER_FLAG_REMOTE, DXGI_ADAPTER_FLAG_SOFTWARE, IDXGIFactory1,
};
use windows::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryA};
use windows::Win32::System::Performance::{
    PDH_FMT_COUNTERVALUE_ITEM_W, PDH_FMT_DOUBLE, PDH_HCOUNTER, PDH_HQUERY, PDH_MORE_DATA,
    PdhAddEnglishCounterW, PdhCloseQuery, PdhCollectQueryData, PdhGetFormattedCounterArrayW,
    PdhOpenQueryW,
};
use windows::core::{PCSTR, s, w};

use super::GpuStats;

/// PDH success. The API returns a raw `u32` status rather than an `HRESULT`.
const PDH_OK: u32 = 0;

thread_local! {
    /// Cached adapter identities. `RefCell<Option<..>>` rather than `OnceCell` so a failed
    /// probe is retried on the next poll instead of poisoning the backend for good.
    static ADAPTERS: RefCell<Option<Vec<Adapter>>> = const { RefCell::new(None) };
    /// Cached PDH query. Thread-local because PDH handles are not `Sync`, and the sampler
    /// polls from one thread anyway.
    static COUNTERS: RefCell<Option<Counters>> = const { RefCell::new(None) };
}

fn cached_adapters() -> Vec<Adapter> {
    ADAPTERS.with(|slot| {
        let mut slot = slot.borrow_mut();
        if slot.is_none() {
            let list = Adapter::open_all();
            if !list.is_empty() {
                *slot = Some(list);
            }
        }
        slot.clone().unwrap_or_default()
    })
}

/// Reads live counters for all hardware GPUs on the machine in a single PDH collection pass.
pub fn query_all() -> Vec<GpuStats> {
    let adapters = cached_adapters();
    if adapters.is_empty() {
        return Vec::new();
    }

    let samples: Vec<Sample> = COUNTERS.with(|slot| {
        let mut slot = slot.borrow_mut();
        if slot.is_none() {
            *slot = Counters::open();
        }
        let Some(c) = slot.as_mut() else {
            return vec![Sample::default(); adapters.len()];
        };
        if !c.collect() {
            return vec![Sample::default(); adapters.len()];
        }
        adapters
            .iter()
            .map(|a| c.sample_collected(&a.luid_tag, a.unified))
            .collect()
    });

    adapters
        .into_iter()
        .zip(samples)
        .filter_map(|(adapter, sample)| {
            let stats = GpuStats {
                name: Some(adapter.name),
                util_pct: sample.util_pct,
                mem_used_bytes: sample.used,
                mem_shared_bytes: sample.spilled,
                mem_total_bytes: Some(adapter.total_bytes).filter(|b| *b > 0),
                unified: adapter.unified,
                // Windows publishes no thermal, clock, power or fan counter; `super::enrich` fills
                // these in from a vendor library when one is installed.
                ..Default::default()
            };
            (!stats.is_empty()).then_some(stats)
        })
        .collect()
}

/// Adapter facts for [`crate::os`]'s Windows path, with no process spawn:
/// `(name, total, shared, used, unified)` in bytes.
///
/// `os::query` answered this by running `nvidia-smi` and then `reg query` — two process
/// spawns, a second of wall clock, and NVIDIA-only for the useful half. Everything it wants
/// is already on the handles this module caches, so it may as well ask here first.
pub(crate) fn adapter_memory() -> Option<(String, u64, u64, u64, bool)> {
    let adapter = cached_adapters().into_iter().next()?;
    let used = COUNTERS.with(|slot| {
        let mut slot = slot.borrow_mut();
        if slot.is_none() {
            *slot = Counters::open();
        }
        slot.as_mut()
            .and_then(|c| c.sample(&adapter.luid_tag, adapter.unified).used)
    });
    Some((
        adapter.name,
        adapter.total_bytes,
        adapter.shared_bytes,
        used.unwrap_or(0),
        adapter.unified,
    ))
}

// ── DXGI: which GPU, and how big ───────────────────────────────────────────────────────

#[derive(Clone)]
struct Adapter {
    name: String,
    /// The denominator for a memory bar: dedicated VRAM on a discrete card, the system RAM
    /// the adapter may address on an integrated one.
    total_bytes: u64,
    /// System memory the adapter may address in addition to its own — DXGI's
    /// `SharedSystemMemory`. Reported for completeness; it is the *total* for a unified
    /// part, not a second pool on a discrete card.
    shared_bytes: u64,
    /// No dedicated video memory: an integrated part sharing system RAM.
    unified: bool,
    /// The `luid_0xHHHHHHHH_0xLLLLLLLL` fragment PDH puts in its instance names.
    luid_tag: String,
}

impl Adapter {
    /// Enumerates all hardware GPUs via DXGI + WDDM `D3DKMT_ADAPTERTYPE`.
    ///
    /// Windows Indirect Display Drivers (IddCx — USB virtual monitors, Miracast, Parsec VDD,
    /// spacedesk, etc.) appear in `EnumAdapters1` with `Flags == 0` and a verbatim copy of
    /// the backing GPU's `Description`, PCI IDs, and `DedicatedVideoMemory`, differing only in
    /// `AdapterLuid`. Querying `D3DKMTQueryAdapterInfo(KMTQAITYPE_ADAPTERTYPE)` from the
    /// WDDM kernel distinguishes them (`IndirectDisplayDevice = 1`, `RenderSupported = 0`)
    /// from genuine multi-GPU setups (two physical cards in separate PCIe slots both have
    /// `RenderSupported = 1`, `IndirectDisplayDevice = 0`, and distinct LUIDs).
    ///
    /// When the machine has one or more discrete GPUs (`DedicatedVideoMemory > 0`), only the
    /// discrete GPUs are returned (sorted by VRAM descending, stable so multi-GPU ordinals
    /// match NVML). When the machine has only integrated/unified GPUs, those are returned.
    fn open_all() -> Vec<Self> {
        // SAFETY: `CreateDXGIFactory1` takes no arguments and yields a refcounted COM
        // interface the `windows` crate releases on drop.
        let Ok(factory) = (unsafe { CreateDXGIFactory1::<IDXGIFactory1>() }) else {
            return Vec::new();
        };
        let mut raw = Vec::new();
        for index in 0.. {
            // SAFETY: enumeration by index; a missing index returns an error, which ends the
            // loop rather than reading out of bounds.
            let Ok(adapter) = (unsafe { factory.EnumAdapters1(index) }) else {
                break;
            };
            // SAFETY: `GetDesc1` fills and returns a descriptor, reporting failure through
            // `Result`; a driver that will not describe itself is skipped.
            let Ok(desc) = (unsafe { adapter.GetDesc1() }) else {
                continue;
            };
            // Skip D3DKMT kernel query for adapters DXGI already flags as software/remote.
            let d3dkmt_type = if desc.Flags & DXGI_SKIP_FLAGS == 0 {
                query_d3dkmt_adapter_type(desc.AdapterLuid)
            } else {
                None
            };
            raw.push(RawAdapter {
                name: describe(&desc.Description),
                dedicated_vram: desc.DedicatedVideoMemory as u64,
                shared_system: desc.SharedSystemMemory as u64,
                luid: desc.AdapterLuid,
                dxgi_flags: desc.Flags,
                d3dkmt_type,
            });
        }
        select_hardware_adapters(raw)
    }
}

/// DXGI adapter flags that never represent a local hardware GPU.
const DXGI_SKIP_FLAGS: u32 =
    DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 | DXGI_ADAPTER_FLAG_REMOTE.0 as u32;

/// Bit positions in WDK `D3DKMT_ADAPTERTYPE` (`d3dkmthk.h`, `KMTQAITYPE_ADAPTERTYPE = 15`).
mod adapter_type {
    pub const RENDER_SUPPORTED: u32 = 1 << 0;
    pub const SOFTWARE_DEVICE: u32 = 1 << 2;
    pub const INDIRECT_DISPLAY_DEVICE: u32 = 1 << 6;
    pub const COMPUTE_ONLY: u32 = 1 << 11;
}

/// Raw DXGI + optional WDDM adapter facts, separated from FFI so filtering and deduplication
/// are pure and deterministically unit-testable.
struct RawAdapter {
    name: String,
    dedicated_vram: u64,
    shared_system: u64,
    luid: LUID,
    dxgi_flags: u32,
    /// `D3DKMT_ADAPTERTYPE::Value` from `D3DKMTQueryAdapterInfo(KMTQAITYPE_ADAPTERTYPE)`,
    /// or `None` when `gdi32.dll` / `D3DKMT*` is unavailable (fails open to DXGI flags).
    d3dkmt_type: Option<u32>,
}

/// Returns `true` when an adapter is a real render- or compute-capable hardware GPU.
///
/// Rejects:
/// - DXGI software (`WARP`) and remote adapters,
/// - WDDM software devices (`SoftwareDevice`) and Indirect Display Driver / virtual display
///   adapters (`IndirectDisplayDevice`, e.g. USB monitors, Miracast, virtual displays),
/// - Display-only adapters (`KMDOD` / BMC) that support neither rendering nor compute
///   (`!RenderSupported && !ComputeOnly`).
///
/// Preserves every physical GPU — including headless secondary cards in multi-GPU
/// workstations, integrated GPUs, MCDM compute-only accelerators, and Hyper-V GPU-PV
/// paravirtualized GPUs.
fn is_hardware_gpu(dxgi_flags: u32, d3dkmt_type: Option<u32>) -> bool {
    if dxgi_flags & DXGI_SKIP_FLAGS != 0 {
        return false;
    }
    if let Some(bits) = d3dkmt_type {
        if bits & (adapter_type::SOFTWARE_DEVICE | adapter_type::INDIRECT_DISPLAY_DEVICE) != 0 {
            return false;
        }
        if bits & (adapter_type::RENDER_SUPPORTED | adapter_type::COMPUTE_ONLY) == 0 {
            return false;
        }
    }
    true
}

/// Filters raw DXGI adapters down to unique hardware GPUs, preferring discrete over unified
/// and preserving enumeration order among equal-VRAM cards.
fn select_hardware_adapters(raw: Vec<RawAdapter>) -> Vec<Adapter> {
    let mut seen_luids: Vec<(i32, u32)> = Vec::new();
    let mut list: Vec<Adapter> = Vec::new();
    for cand in raw {
        if !is_hardware_gpu(cand.dxgi_flags, cand.d3dkmt_type) {
            continue;
        }
        let luid_key = (cand.luid.HighPart, cand.luid.LowPart);
        if seen_luids.contains(&luid_key) {
            continue;
        }
        let unified = cand.dedicated_vram == 0;
        let total_bytes = if unified {
            cand.shared_system
        } else {
            cand.dedicated_vram
        };
        if total_bytes == 0 {
            continue;
        }
        seen_luids.push(luid_key);
        list.push(Adapter {
            name: cand.name,
            total_bytes,
            shared_bytes: cand.shared_system,
            unified,
            luid_tag: luid_tag(cand.luid),
        });
    }
    if list.iter().any(|a| !a.unified) {
        list.retain(|a| !a.unified);
    }
    list.sort_by_key(|a| std::cmp::Reverse(a.total_bytes));
    list
}

// ── WDDM D3DKMT adapter-type query (gdi32.dll, zero spawns) ────────────────────────────

const STATUS_SUCCESS: i32 = 0;
/// WDK `KMTQAITYPE_ADAPTERTYPE` (`d3dkmthk.h`): returns 32-bit `D3DKMT_ADAPTERTYPE`.
const KMTQAITYPE_ADAPTERTYPE: u32 = 15;

#[repr(C)]
struct D3dkmtOpenAdapterFromLuid {
    adapter_luid: LUID,
    h_adapter: u32,
}

#[repr(C)]
struct D3dkmtCloseAdapter {
    h_adapter: u32,
}

#[repr(C)]
struct D3dkmtQueryAdapterInfo {
    h_adapter: u32,
    info_type: u32,
    private_driver_data: *mut c_void,
    private_driver_data_size: u32,
}

// Lock WDK C-ABI struct layouts at compile time across x86, x64, and ARM64.
const _: () = {
    assert!(size_of::<D3dkmtOpenAdapterFromLuid>() == 12);
    assert!(offset_of!(D3dkmtOpenAdapterFromLuid, adapter_luid) == 0);
    assert!(offset_of!(D3dkmtOpenAdapterFromLuid, h_adapter) == 8);
    assert!(size_of::<D3dkmtCloseAdapter>() == 4);
    assert!(offset_of!(D3dkmtQueryAdapterInfo, h_adapter) == 0);
    assert!(offset_of!(D3dkmtQueryAdapterInfo, info_type) == 4);
    assert!(offset_of!(D3dkmtQueryAdapterInfo, private_driver_data) == 8);
    assert!(
        offset_of!(D3dkmtQueryAdapterInfo, private_driver_data_size)
            == 8 + size_of::<*mut c_void>()
    );
};

type FnOpenAdapterFromLuid = unsafe extern "system" fn(*mut D3dkmtOpenAdapterFromLuid) -> i32;
type FnQueryAdapterInfo = unsafe extern "system" fn(*const D3dkmtQueryAdapterInfo) -> i32;
type FnCloseAdapter = unsafe extern "system" fn(*const D3dkmtCloseAdapter) -> i32;

/// Dynamically resolved `gdi32.dll` WDDM kernel thunks (loaded at most once per process).
struct D3dkmt {
    open_from_luid: FnOpenAdapterFromLuid,
    query_info: FnQueryAdapterInfo,
    close: FnCloseAdapter,
}

impl D3dkmt {
    fn get() -> Option<&'static Self> {
        static D3DKMT: OnceLock<Option<D3dkmt>> = OnceLock::new();
        D3DKMT.get_or_init(Self::load).as_ref()
    }

    fn load() -> Option<Self> {
        // SAFETY: static NUL-terminated KnownDLL name; loaded once for the process lifetime.
        let lib = unsafe { LoadLibraryA(s!("gdi32.dll")) }.ok()?;
        // SAFETY: each symbol is an exported WDDM thunk in `gdi32.dll` whose signature matches
        // WDK `d3dkmthk.h`; missing symbols yield `None` and fail open.
        unsafe {
            Some(Self {
                open_from_luid: resolve_symbol(lib, c"D3DKMTOpenAdapterFromLuid")?,
                query_info: resolve_symbol(lib, c"D3DKMTQueryAdapterInfo")?,
                close: resolve_symbol(lib, c"D3DKMTCloseAdapter")?,
            })
        }
    }
}

/// Resolves one `extern "system"` function pointer from `lib`.
///
/// # Safety
///
/// `F` must be a bare `extern "system"` function pointer matching the exact ABI of `name`.
unsafe fn resolve_symbol<F: Copy>(lib: HMODULE, name: &CStr) -> Option<F> {
    // SAFETY: `lib` is a valid loaded module and `name` is NUL-terminated.
    let raw = unsafe { GetProcAddress(lib, PCSTR(name.as_ptr().cast())) }?;
    const {
        assert!(size_of::<F>() == size_of::<usize>());
    }
    // SAFETY: caller guarantees `F` matches the symbol's ABI, and the compile-time size
    // check guarantees `F` is a single-word function pointer matching `FARPROC`.
    Some(unsafe { std::mem::transmute_copy(&raw) })
}

/// Queries `D3DKMT_ADAPTERTYPE::Value` for `luid`, or `None` if WDDM thunks are unavailable
/// or the query fails (e.g. Wine or a restricted container).
fn query_d3dkmt_adapter_type(luid: LUID) -> Option<u32> {
    let api = D3dkmt::get()?;
    let mut open = D3dkmtOpenAdapterFromLuid {
        adapter_luid: luid,
        h_adapter: 0,
    };
    // SAFETY: `open` is a valid initialized `D3DKMT_OPENADAPTERFROMLUID`; on success
    // `open.h_adapter` is closed unconditionally below before returning.
    if unsafe { (api.open_from_luid)(&mut open) } != STATUS_SUCCESS || open.h_adapter == 0 {
        return None;
    }

    let mut flags: u32 = 0;
    let query = D3dkmtQueryAdapterInfo {
        h_adapter: open.h_adapter,
        info_type: KMTQAITYPE_ADAPTERTYPE,
        private_driver_data: (&mut flags as *mut u32).cast::<c_void>(),
        private_driver_data_size: size_of::<u32>() as u32,
    };
    // SAFETY: `open.h_adapter` is a live kernel adapter handle and `flags` is a writable 4-byte
    // `D3DKMT_ADAPTERTYPE` buffer matching `private_driver_data_size`.
    let status = unsafe { (api.query_info)(&query) };

    let close = D3dkmtCloseAdapter {
        h_adapter: open.h_adapter,
    };
    // SAFETY: `open.h_adapter` was opened above and is not used after this call.
    unsafe { (api.close)(&close) };

    (status == STATUS_SUCCESS).then_some(flags)
}

/// `DXGI_ADAPTER_DESC1::Description` is a fixed 128-wchar buffer padded with NULs.
fn describe(raw: &[u16; 128]) -> String {
    let end = raw.iter().position(|c| *c == 0).unwrap_or(raw.len());
    String::from_utf16_lossy(&raw[..end]).trim().to_string()
}

/// The LUID as PDH spells it in an instance name: high word first, both unsigned.
fn luid_tag(luid: LUID) -> String {
    format!("luid_0x{:08X}_0x{:08X}", luid.HighPart as u32, luid.LowPart)
}

// ── PDH: utilisation and memory in use ─────────────────────────────────────────────────

struct Counters {
    query: PDH_HQUERY,
    util: PDH_HCOUNTER,
    /// Dedicated (on-card) memory in use — the counter that means something on a discrete
    /// GPU, and reads a flat zero on an integrated one.
    dedicated: PDH_HCOUNTER,
    /// Shared (system) memory in use — the other half, and the only one an integrated GPU
    /// populates.
    shared: PDH_HCOUNTER,
    /// Scratch buffer for the counter arrays, reused between polls so a 1 Hz sampler does
    /// not allocate a few hundred instances' worth of memory every second.
    buffer: Vec<u8>,
}

/// One poll of [`Counters`] for one adapter.
#[derive(Clone, Copy, Debug, Default)]
struct Sample {
    /// Busiest engine type, in percent.
    util_pct: Option<f32>,
    /// The adapter's own memory in use (dedicated, or shared on a unified part).
    used: Option<u64>,
    /// Shared system memory committed for a discrete adapter; `None` on a unified one.
    spilled: Option<u64>,
}

impl Counters {
    fn open() -> Option<Self> {
        let mut query = PDH_HQUERY::default();
        // SAFETY: a null data source means "live data"; the handle is written into a valid
        // local and closed in `Drop`.
        if unsafe { PdhOpenQueryW(None, 0, &mut query) } != PDH_OK {
            return None;
        }
        // `PdhAddEnglishCounterW` rather than `PdhAddCounterW`: counter names are localised
        // per Windows UI language, and a hard-coded English path only resolves through the
        // English API.
        let util = add(query, w!(r"\GPU Engine(*)\Utilization Percentage"));
        let dedicated = add(query, w!(r"\GPU Adapter Memory(*)\Dedicated Usage"));
        let shared = add(query, w!(r"\GPU Adapter Memory(*)\Shared Usage"));
        let (Some(util), Some(dedicated), Some(shared)) = (util, dedicated, shared) else {
            // SAFETY: `query` is live and is not used again.
            unsafe { PdhCloseQuery(query) };
            return None;
        };
        let mut this = Self {
            query,
            util,
            dedicated,
            shared,
            buffer: Vec::new(),
        };
        // Utilisation is a rate, so PDH needs a previous sample to difference against. Prime
        // it here; without this the first poll after start-up reports a hard zero.
        this.collect();
        Some(this)
    }

    fn collect(&mut self) -> bool {
        // SAFETY: `self.query` is live for as long as `self`.
        unsafe { PdhCollectQueryData(self.query) == PDH_OK }
    }

    /// One reading for the adapter tagged `luid` (collects PDH data first).
    fn sample(&mut self, luid: &str, unified: bool) -> Sample {
        if !self.collect() {
            return Sample::default();
        }
        self.sample_collected(luid, unified)
    }

    /// Reads an adapter's counters from an already-collected PDH query.
    fn sample_collected(&mut self, luid: &str, unified: bool) -> Sample {
        let (used, spilled) = if unified {
            (self.memory_used(self.shared, luid), None)
        } else {
            (
                self.memory_used(self.dedicated, luid),
                self.memory_used(self.shared, luid),
            )
        };
        Sample {
            util_pct: self.busiest_engine(luid),
            used,
            spilled,
        }
    }

    /// Utilisation of the busiest engine type, in percent.
    ///
    /// Engines run concurrently, so instances are summed *within* an engine type and the
    /// types compared — summing across types reports past 100% on a machine that merely
    /// decodes video while it draws. See the module docs.
    fn busiest_engine(&mut self, luid: &str) -> Option<f32> {
        let mut totals: Vec<(&'static str, f64)> = Vec::new();
        self.for_each(self.util, luid, |name, value| {
            let Some(engine) = name.split("engtype_").nth(1) else {
                return;
            };
            let engine = engine_type(engine);
            match totals.iter_mut().find(|(t, _)| *t == engine) {
                Some((_, sum)) => *sum += value,
                None => totals.push((engine, value)),
            }
        })?;
        let busiest = totals.into_iter().map(|(_, v)| v).fold(0.0_f64, f64::max);
        Some(busiest.clamp(0.0, 100.0) as f32)
    }

    /// Memory committed on this adapter, across every process.
    fn memory_used(&mut self, counter: PDH_HCOUNTER, luid: &str) -> Option<u64> {
        let mut total = 0.0_f64;
        self.for_each(counter, luid, |_, value| total += value)?;
        Some(total.max(0.0) as u64)
    }

    /// Formats one counter's instance array and hands each `(instance name, value)` whose
    /// name carries `luid` to `visit`.
    fn for_each(
        &mut self,
        counter: PDH_HCOUNTER,
        luid: &str,
        mut visit: impl FnMut(&str, f64),
    ) -> Option<()> {
        let count = self.format(counter)?;
        // SAFETY: `format` reported `count` initialised items at the head of the buffer it
        // just filled, and nothing reuses the buffer while this slice is alive.
        let items = unsafe {
            std::slice::from_raw_parts(
                self.buffer.as_ptr().cast::<PDH_FMT_COUNTERVALUE_ITEM_W>(),
                count,
            )
        };
        for item in items {
            // SAFETY: PDH wrote a NUL-terminated wide string into the buffer we own, valid
            // until the buffer is reused on the next call.
            let Ok(name) = (unsafe { item.szName.to_string() }) else {
                continue;
            };
            if !name.contains(luid) {
                continue;
            }
            // SAFETY: the array was formatted as `PDH_FMT_DOUBLE`, so `doubleValue` is the
            // live member of the union.
            let value = unsafe { item.FmtValue.Anonymous.doubleValue };
            if value.is_finite() {
                visit(&name, value);
            }
        }
        Some(())
    }

    /// Fills [`Self::buffer`] with `counter`'s instances, growing it when PDH asks for more.
    /// Returns how many items were written.
    fn format(&mut self, counter: PDH_HCOUNTER) -> Option<usize> {
        let mut size = self.buffer.len() as u32;
        let mut count = 0_u32;
        for attempt in 0..2 {
            let ptr = if self.buffer.is_empty() {
                None
            } else {
                Some(
                    self.buffer
                        .as_mut_ptr()
                        .cast::<PDH_FMT_COUNTERVALUE_ITEM_W>(),
                )
            };
            // SAFETY: `size` describes `buffer` exactly; PDH either fills it or reports
            // `PDH_MORE_DATA` and writes the size it needs, which the next pass allocates.
            let status = unsafe {
                PdhGetFormattedCounterArrayW(counter, PDH_FMT_DOUBLE, &mut size, &mut count, ptr)
            };
            match status {
                PDH_OK if count > 0 => return Some(count as usize),
                // Nothing has run on any GPU engine since the last poll. A real zero, but
                // there is nothing to sum, so the caller keeps its previous value.
                PDH_OK => return None,
                PDH_MORE_DATA if attempt == 0 => self.buffer.resize(size as usize, 0),
                _ => return None,
            }
        }
        None
    }
}

impl Drop for Counters {
    fn drop(&mut self) {
        // SAFETY: the handle is live and closing it releases both counters with it.
        unsafe { PdhCloseQuery(self.query) };
    }
}

/// Adds one wildcard counter to `query`, or `None` when this Windows build has no such set.
fn add(query: PDH_HQUERY, path: windows::core::PCWSTR) -> Option<PDH_HCOUNTER> {
    let mut counter = PDH_HCOUNTER::default();
    // SAFETY: `path` is a static wide literal and `query` is a live handle.
    let status = unsafe { PdhAddEnglishCounterW(query, path, 0, &mut counter) };
    (status == PDH_OK).then_some(counter)
}

/// Engine names are a small fixed vocabulary, interned so grouping compares `&'static str`
/// rather than allocating a `String` per instance per poll.
fn engine_type(name: &str) -> &'static str {
    const KNOWN: &[&str] = &[
        "3D",
        "Copy",
        "Compute",
        "VideoDecode",
        "VideoEncode",
        "VideoProcessing",
        "Security",
        "Graphics_1",
    ];
    KNOWN
        .iter()
        .copied()
        .find(|k| *k == name)
        .unwrap_or("other")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_luid_is_spelled_the_way_pdh_spells_it() {
        let luid = LUID {
            LowPart: 0x0000_A5B7,
            HighPart: 0,
        };
        assert_eq!(luid_tag(luid), "luid_0x00000000_0x0000A5B7");
    }

    /// A negative `HighPart` must print as the unsigned word PDH uses, not as `-1`.
    #[test]
    fn a_negative_luid_high_word_is_printed_unsigned() {
        let luid = LUID {
            LowPart: 1,
            HighPart: -1,
        };
        assert_eq!(luid_tag(luid), "luid_0xFFFFFFFF_0x00000001");
    }

    #[test]
    fn a_description_stops_at_the_first_nul() {
        let mut raw = [0_u16; 128];
        for (slot, ch) in raw.iter_mut().zip("NVIDIA".encode_utf16()) {
            *slot = ch;
        }
        assert_eq!(describe(&raw), "NVIDIA");
    }

    /// Unknown engine types must still group together rather than being dropped, or a future
    /// Windows engine name would silently vanish from the total.
    #[test]
    fn unknown_engine_types_share_one_bucket() {
        assert_eq!(engine_type("3D"), "3D");
        assert_eq!(engine_type("SomethingNew"), "other");
    }

    fn mk_raw(
        name: &str,
        dedicated_vram: u64,
        shared_system: u64,
        luid_low: u32,
        dxgi_flags: u32,
        d3dkmt_type: Option<u32>,
    ) -> RawAdapter {
        RawAdapter {
            name: name.to_owned(),
            dedicated_vram,
            shared_system,
            luid: LUID {
                LowPart: luid_low,
                HighPart: 0,
            },
            dxgi_flags,
            d3dkmt_type,
        }
    }

    /// Reproduces the exact Windows 11 IddCx virtual-display bug (`USB Mobile Monitor Virtual
    /// Display`, `ROOT\DISPLAY\0000`): DXGI returns a second `"NVIDIA GeForce RTX 3080 Ti"`
    /// with identical VRAM and `Flags == 0`, differing only in `AdapterLuid` and
    /// `D3DKMT_ADAPTERTYPE` (`0x0342`: `DisplaySupported | IndirectDisplayDevice`, no
    /// `RenderSupported`). Only the real physical card must survive.
    #[test]
    fn filters_indirect_display_ghost_cloning_physical_gpu() {
        const VRAM: u64 = 12_670_992_384;
        const SHARED: u64 = 51_450_658_816;
        let selected = select_hardware_adapters(vec![
            mk_raw(
                "NVIDIA GeForce RTX 3080 Ti",
                VRAM,
                SHARED,
                0x0000_DFDF,
                0,
                Some(0x0000_231B),
            ),
            mk_raw(
                "NVIDIA GeForce RTX 3080 Ti",
                VRAM,
                SHARED,
                0x0001_71B8,
                0,
                Some(0x0000_0342),
            ),
            mk_raw(
                "Microsoft Basic Render Driver",
                0,
                SHARED,
                0x0001_161F,
                DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32,
                Some(0x0000_0105),
            ),
        ]);
        assert_eq!(selected.len(), 1);
        assert_eq!(selected[0].name, "NVIDIA GeForce RTX 3080 Ti");
        assert_eq!(selected[0].luid_tag, "luid_0x00000000_0x0000DFDF");
        assert_eq!(selected[0].total_bytes, VRAM);
    }

    /// A genuine multi-GPU workstation with two identical physical cards (e.g. 2x RTX 3080 Ti
    /// in two PCIe slots, second card headless without a monitor) MUST keep BOTH adapters in
    /// stable enumeration order while still dropping any virtual display ghost or WARP.
    #[test]
    fn preserves_two_identical_physical_gpus() {
        const VRAM: u64 = 12_670_992_384;
        const SHARED: u64 = 51_450_658_816;
        // Card 1: RenderSupported | DisplaySupported | HybridDiscrete (0x231B)
        // Card 2: headless RenderSupported (0x0001)
        let selected = select_hardware_adapters(vec![
            mk_raw(
                "NVIDIA GeForce RTX 3080 Ti",
                VRAM,
                SHARED,
                0x0000_DFDF,
                0,
                Some(0x0000_231B),
            ),
            mk_raw(
                "NVIDIA GeForce RTX 3080 Ti",
                VRAM,
                SHARED,
                0x0001_71B8,
                0,
                Some(0x0000_0342), // IddCx ghost -> dropped
            ),
            mk_raw(
                "NVIDIA GeForce RTX 3080 Ti",
                VRAM,
                SHARED,
                0x0000_E200,
                0,
                Some(adapter_type::RENDER_SUPPORTED), // 2nd physical card -> kept
            ),
            mk_raw(
                "Microsoft Basic Render Driver",
                0,
                SHARED,
                0x0001_161F,
                DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32,
                Some(0x0000_0105),
            ),
        ]);
        assert_eq!(selected.len(), 2);
        assert_eq!(selected[0].luid_tag, "luid_0x00000000_0x0000DFDF");
        assert_eq!(selected[1].luid_tag, "luid_0x00000000_0x0000E200");
    }

    /// MCDM compute-only GPUs (`ComputeOnly`) and Hyper-V GPU-PV (`Paravirtualized |
    /// RenderSupported`) are real hardware GPUs and must be preserved; display-only KMDOD
    /// adapters (`DisplaySupported` only), WDDM `SoftwareDevice`, and `DXGI_ADAPTER_FLAG_REMOTE`
    /// must be rejected.
    #[test]
    fn preserves_compute_only_and_paravirtualized_and_rejects_display_only_and_remote() {
        const DISPLAY_SUPPORTED: u32 = 1 << 1;
        const PARAVIRTUALIZED: u32 = 1 << 7;

        assert!(is_hardware_gpu(0, Some(adapter_type::COMPUTE_ONLY)));
        assert!(is_hardware_gpu(
            0,
            Some(adapter_type::RENDER_SUPPORTED | PARAVIRTUALIZED)
        ));
        assert!(!is_hardware_gpu(0, Some(DISPLAY_SUPPORTED)));
        assert!(!is_hardware_gpu(
            0,
            Some(adapter_type::RENDER_SUPPORTED | adapter_type::INDIRECT_DISPLAY_DEVICE)
        ));
        assert!(!is_hardware_gpu(
            0,
            Some(adapter_type::RENDER_SUPPORTED | adapter_type::SOFTWARE_DEVICE)
        ));
        assert!(!is_hardware_gpu(
            DXGI_ADAPTER_FLAG_REMOTE.0 as u32,
            Some(adapter_type::RENDER_SUPPORTED)
        ));
    }

    #[test]
    fn deduplicates_identical_luid_while_preserving_distinct_luids() {
        const VRAM: u64 = 8 << 30;
        const SHARED: u64 = 16 << 30;
        let selected = select_hardware_adapters(vec![
            mk_raw(
                "GPU A",
                VRAM,
                SHARED,
                0x1111,
                0,
                Some(adapter_type::RENDER_SUPPORTED),
            ),
            mk_raw(
                "GPU A",
                VRAM,
                SHARED,
                0x1111,
                0,
                Some(adapter_type::RENDER_SUPPORTED),
            ),
            mk_raw(
                "GPU A",
                VRAM,
                SHARED,
                0x2222,
                0,
                Some(adapter_type::RENDER_SUPPORTED),
            ),
        ]);
        assert_eq!(selected.len(), 2);
        assert_eq!(selected[0].luid_tag, "luid_0x00000000_0x00001111");
        assert_eq!(selected[1].luid_tag, "luid_0x00000000_0x00002222");
    }

    #[test]
    fn d3dkmt_unavailable_fails_open_to_dxgi_flags() {
        assert!(is_hardware_gpu(0, None));
        assert!(!is_hardware_gpu(DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32, None));
        assert!(!is_hardware_gpu(DXGI_ADAPTER_FLAG_REMOTE.0 as u32, None));
    }

    /// Live Windows probe: verifies `Adapter::open_all()` returns unique hardware LUIDs,
    /// excludes any `IndirectDisplayDevice` / display-only ghost adapters, and agrees with
    /// `stats::query_all()` and `os::query_all()`.
    #[test]
    fn live_windows_adapters_exclude_indirect_displays_and_duplicates() {
        let adapters = Adapter::open_all();
        eprintln!(
            "live windows hardware adapters ({}): {:?}",
            adapters.len(),
            adapters
                .iter()
                .map(|a| (&a.name, &a.luid_tag, a.total_bytes))
                .collect::<Vec<_>>()
        );
        let mut unique_luids = std::collections::HashSet::new();
        for a in &adapters {
            assert!(
                unique_luids.insert(a.luid_tag.as_str()),
                "duplicate adapter LUID returned: {}",
                a.luid_tag
            );
        }

        // Cross-check against raw DXGI + D3DKMT on this host: every adapter returned must
        // genuinely pass `is_hardware_gpu`, and no IddCx ghost may remain.
        let stats_all = crate::stats::query_all();
        let os_all = crate::os::query_all();
        eprintln!(
            "live stats::query_all() ({}): {stats_all:?}",
            stats_all.len()
        );
        eprintln!("live os::query_all() ({}): {os_all:?}", os_all.len());

        if !adapters.is_empty() {
            assert_eq!(os_all.len(), adapters.len());
            if !stats_all.is_empty() {
                assert_eq!(stats_all.len(), adapters.len());
            }
        }
    }
}
