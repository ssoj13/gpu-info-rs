//! Buffers and timeline semaphores shared between wgpu devices and external GPU runtimes
//! (CUDA, ROCm/HIP, OpenGL, or a second Vulkan device) through Vulkan external memory and
//! external semaphores (`OPAQUE_WIN32` on Windows, `OPAQUE_FD` on Unix).
//!
//! **What:**
//! - [`SharedBuffer`]: one dedicated device-local allocation exposed as a `wgpu::Buffer` on the
//!   exporter ([`SharedBuffer::export`]) with an [`Export`] carrying the OS handle, allocation
//!   size, and memory type index, and adoptable on another device ([`SharedBuffer::import`] /
//!   [`SharedBuffer::import_external`]) or external runtime (`cuImportExternalMemory` /
//!   `hipImportExternalMemory`) with zero host copies.
//! - [`SharedTimelineSemaphore`]: an exportable/importable Vulkan timeline semaphore
//!   (`VK_KHR_external_semaphore_win32` on Windows, `VK_KHR_external_semaphore_fd` on Unix)
//!   enabling GPU<->GPU timeline synchronization with CUDA (`cuWaitExternalSemaphoresAsync`),
//!   ROCm/HIP (`hipWaitExternalSemaphoresAsync`), or another Vulkan device with zero host stalls.
//!
//! **Why:** a plug-in computing on [`crate::compute_device`] or a zero-copy ML dataloader
//! (`exv-dlpack`) previously had to bounce tensors/frames through host memory or stall on CPU
//! fences between Vulkan and CUDA/HIP queues.
//!
//! **Vulkan specification rules enforced once here:**
//! - An `OPAQUE_WIN32` / `OPAQUE_FD` buffer import allocates the exporter's exact size from the
//!   exporter's memory type ([`Export::memory_type`]; same physical GPU, verified via
//!   [`device_uuid`]) with `VkMemoryDedicatedAllocateInfo`.
//! - On Windows (`OPAQUE_WIN32`), Vulkan does NOT take ownership of an imported NT handle; the
//!   caller retains ownership (borrowed via `BorrowedHandle<'_>`).
//! - On Unix (`OPAQUE_FD`), a *successful* `vkAllocateMemory` or `vkImportSemaphoreFdKHR`
//!   **transfers ownership** of the POSIX file descriptor to Vulkan; on failure, ownership stays
//!   with the caller and `OwnedFd` closes it cleanly.
//! - Between devices/runtimes, the buffer transitions to/from `VK_QUEUE_FAMILY_EXTERNAL`
//!   ([`SharedBuffer::acquire`] / [`SharedBuffer::release`]).

use ash::vk;
use std::ffi::CStr;
#[cfg(unix)]
use std::os::fd::{AsFd, AsRawFd, BorrowedFd, FromRawFd, IntoRawFd, OwnedFd};
#[cfg(windows)]
use std::os::windows::io::{AsHandle, AsRawHandle, BorrowedHandle, FromRawHandle, OwnedHandle};
use std::sync::Arc;
use std::time::Duration;

/// Platform external-memory handle type (`OPAQUE_WIN32` on Windows, `OPAQUE_FD` on Unix).
#[cfg(windows)]
const MEM_HANDLE: vk::ExternalMemoryHandleTypeFlags =
    vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32;
#[cfg(unix)]
const MEM_HANDLE: vk::ExternalMemoryHandleTypeFlags = vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD;

#[cfg(windows)]
const MEM_EXT_CSTR: &CStr = ash::khr::external_memory_win32::NAME;
#[cfg(windows)]
const MEM_EXT_NAME: &str = "VK_KHR_external_memory_win32";
#[cfg(unix)]
const MEM_EXT_CSTR: &CStr = ash::khr::external_memory_fd::NAME;
#[cfg(unix)]
const MEM_EXT_NAME: &str = "VK_KHR_external_memory_fd";

/// Platform external-semaphore handle type (`OPAQUE_WIN32` on Windows, `OPAQUE_FD` on Unix).
#[cfg(windows)]
const SEM_HANDLE: vk::ExternalSemaphoreHandleTypeFlags =
    vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_WIN32;
#[cfg(unix)]
const SEM_HANDLE: vk::ExternalSemaphoreHandleTypeFlags =
    vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD;

#[cfg(windows)]
const SEM_EXT_CSTR: &CStr = ash::khr::external_semaphore_win32::NAME;
#[cfg(windows)]
const SEM_EXT_NAME: &str = "VK_KHR_external_semaphore_win32";
#[cfg(unix)]
const SEM_EXT_CSTR: &CStr = ash::khr::external_semaphore_fd::NAME;
#[cfg(unix)]
const SEM_EXT_NAME: &str = "VK_KHR_external_semaphore_fd";

/// The Vulkan usage of a shared buffer, matching [`WGPU_USAGE`].
const VK_USAGE: vk::BufferUsageFlags = vk::BufferUsageFlags::from_raw(
    vk::BufferUsageFlags::STORAGE_BUFFER.as_raw()
        | vk::BufferUsageFlags::TRANSFER_SRC.as_raw()
        | vk::BufferUsageFlags::TRANSFER_DST.as_raw(),
);

/// The wgpu usage of a shared buffer: written or read by shaders, copied either way.
pub const WGPU_USAGE: wgpu::BufferUsages = wgpu::BufferUsages::STORAGE
    .union(wgpu::BufferUsages::COPY_SRC)
    .union(wgpu::BufferUsages::COPY_DST);

/// Why a buffer or timeline semaphore could not be shared.
#[derive(Debug, thiserror::Error)]
pub enum ExternalError {
    /// The device is not a Vulkan device.
    #[error("not a Vulkan device")]
    NotVulkan,
    /// The device was created without the named extension.
    #[error("the Vulkan device lacks {0}")]
    MissingExtension(&'static str),
    /// No device-local memory type accepts the buffer.
    #[error("no device-local memory type accepts a shared buffer (type bits {0:#x})")]
    NoMemoryType(u32),
    /// A Vulkan call failed.
    #[error("{call}: {result}")]
    Vulkan {
        /// The Vulkan entry point.
        call: &'static str,
        /// What it returned.
        result: String,
    },
    /// wgpu refused the raw encoder the ownership barrier is recorded in.
    #[error("the encoder is not an open Vulkan command buffer")]
    Encoder,
}

fn vk_error(call: &'static str) -> impl FnOnce(vk::Result) -> ExternalError {
    move |result| ExternalError::Vulkan {
        call,
        result: format!("{result:?}"),
    }
}

/// Owned platform OS handle exported from Vulkan external memory or an external semaphore.
///
/// Closes the underlying NT handle (Windows) or POSIX file descriptor (Unix) on drop unless
/// ownership is transferred to an importer.
#[derive(Debug)]
pub enum ExternalHandle {
    /// Windows NT handle (`VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT` /
    /// `VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT`).
    #[cfg(windows)]
    OpaqueWin32(OwnedHandle),
    /// POSIX file descriptor (`VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT` /
    /// `VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT`).
    #[cfg(unix)]
    OpaqueFd(OwnedFd),
}

/// Borrowed view of an [`ExternalHandle`].
#[derive(Debug, Clone, Copy)]
pub enum BorrowedExternalHandle<'a> {
    /// Borrowed Windows NT handle (`OPAQUE_WIN32`).
    #[cfg(windows)]
    OpaqueWin32(BorrowedHandle<'a>),
    /// Borrowed POSIX file descriptor (`OPAQUE_FD`).
    #[cfg(unix)]
    OpaqueFd(BorrowedFd<'a>),
}

impl ExternalHandle {
    /// Borrows the underlying OS handle without duplicating or transferring it.
    #[must_use]
    pub fn as_borrowed(&self) -> BorrowedExternalHandle<'_> {
        match self {
            #[cfg(windows)]
            Self::OpaqueWin32(h) => BorrowedExternalHandle::OpaqueWin32(h.as_handle()),
            #[cfg(unix)]
            Self::OpaqueFd(fd) => BorrowedExternalHandle::OpaqueFd(fd.as_fd()),
        }
    }

    /// Duplicates the underlying OS handle (`DuplicateHandle` on Windows, `F_DUPFD_CLOEXEC` on
    /// Unix), useful when handing a fresh fd to a consuming Unix Vulkan/CUDA import while keeping
    /// the original handle open.
    pub fn try_clone(&self) -> std::io::Result<Self> {
        match self {
            #[cfg(windows)]
            Self::OpaqueWin32(h) => h.try_clone().map(Self::OpaqueWin32),
            #[cfg(unix)]
            Self::OpaqueFd(fd) => fd.try_clone().map(Self::OpaqueFd),
        }
    }

    /// Extracts the owned Windows NT handle.
    #[cfg(windows)]
    #[must_use]
    pub fn into_win32_handle(self) -> OwnedHandle {
        let Self::OpaqueWin32(h) = self;
        h
    }

    /// Extracts the owned POSIX file descriptor.
    #[cfg(unix)]
    #[must_use]
    pub fn into_fd(self) -> OwnedFd {
        let Self::OpaqueFd(fd) = self;
        fd
    }
}

#[cfg(windows)]
impl From<OwnedHandle> for ExternalHandle {
    fn from(handle: OwnedHandle) -> Self {
        Self::OpaqueWin32(handle)
    }
}

#[cfg(windows)]
impl From<ExternalHandle> for OwnedHandle {
    fn from(handle: ExternalHandle) -> Self {
        handle.into_win32_handle()
    }
}

#[cfg(windows)]
impl AsHandle for ExternalHandle {
    fn as_handle(&self) -> BorrowedHandle<'_> {
        let Self::OpaqueWin32(h) = self;
        h.as_handle()
    }
}

#[cfg(windows)]
impl AsRawHandle for ExternalHandle {
    fn as_raw_handle(&self) -> std::os::windows::io::RawHandle {
        let Self::OpaqueWin32(h) = self;
        h.as_raw_handle()
    }
}

#[cfg(unix)]
impl From<OwnedFd> for ExternalHandle {
    fn from(fd: OwnedFd) -> Self {
        Self::OpaqueFd(fd)
    }
}

#[cfg(unix)]
impl From<ExternalHandle> for OwnedFd {
    fn from(handle: ExternalHandle) -> Self {
        handle.into_fd()
    }
}

#[cfg(unix)]
impl AsFd for ExternalHandle {
    fn as_fd(&self) -> BorrowedFd<'_> {
        let Self::OpaqueFd(fd) = self;
        fd.as_fd()
    }
}

#[cfg(unix)]
impl AsRawFd for ExternalHandle {
    fn as_raw_fd(&self) -> std::os::fd::RawFd {
        let Self::OpaqueFd(fd) = self;
        fd.as_raw_fd()
    }
}

/// What the importer needs of an export: the OS handle (`OwnedHandle` on Windows,
/// [`ExternalHandle::OpaqueFd`] on Unix) and the allocation's size and memory type.
#[derive(Debug)]
pub struct Export {
    /// The NT handle of the allocation (closed when dropped; the importer does not take it).
    #[cfg(windows)]
    pub handle: OwnedHandle,
    /// The exported POSIX file descriptor (`ExternalHandle::OpaqueFd`) of the allocation
    /// (closed when dropped unless transferred to an importer).
    #[cfg(unix)]
    pub handle: ExternalHandle,
    /// The allocation's size in bytes (at least the buffer's).
    pub allocation: u64,
    /// The index of the exporter's memory type.
    pub memory_type: u32,
}

impl Export {
    /// Consumes this export and returns its handle wrapped in the cross-platform
    /// [`ExternalHandle`].
    #[must_use]
    pub fn into_external_handle(self) -> ExternalHandle {
        #[cfg(windows)]
        {
            ExternalHandle::OpaqueWin32(self.handle)
        }
        #[cfg(unix)]
        {
            self.handle
        }
    }

    /// Borrows this export's handle as a cross-platform [`BorrowedExternalHandle`].
    #[must_use]
    pub fn as_external_handle(&self) -> BorrowedExternalHandle<'_> {
        #[cfg(windows)]
        {
            BorrowedExternalHandle::OpaqueWin32(self.handle.as_handle())
        }
        #[cfg(unix)]
        {
            self.handle.as_borrowed()
        }
    }
}

/// The Vulkan objects of one side, destroyed when wgpu drops its hal buffer.
struct Owned {
    device: ash::Device,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
}

impl Drop for Owned {
    fn drop(&mut self) {
        // SAFETY: both were created on `device` (still alive: wgpu drops its hal buffer before its device) and are
        // used by nothing once wgpu has dropped the hal buffer that referenced them.
        unsafe {
            self.device.destroy_buffer(self.buffer, None);
            self.device.free_memory(self.memory, None);
        }
    }
}

/// One side's view of a shared allocation: a `wgpu::Buffer` of its device.
pub struct SharedBuffer {
    buffer: wgpu::Buffer,
    raw: vk::Buffer,
    device: ash::Device,
    /// The queue family wgpu submits to on this device.
    family: u32,
}

impl std::fmt::Debug for SharedBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SharedBuffer")
            .field("size", &self.buffer.size())
            .finish_non_exhaustive()
    }
}

/// The raw handles of a wgpu Vulkan device this module needs.
struct Raw {
    instance: ash::Instance,
    device: ash::Device,
    physical: vk::PhysicalDevice,
    family: u32,
    device_api_version: u32,
}

fn raw_memory(device: &wgpu::Device) -> Result<Raw, ExternalError> {
    // SAFETY: the hal device is only read: handles and function tables are cloned, nothing is destroyed; the objects
    // live as long as `device`, which every holder of the clones also keeps (the wgpu buffer).
    let hal =
        unsafe { device.as_hal::<wgpu::hal::api::Vulkan>() }.ok_or(ExternalError::NotVulkan)?;
    let enabled = hal.enabled_device_extensions();
    if !enabled.contains(&MEM_EXT_CSTR) {
        return Err(ExternalError::MissingExtension(MEM_EXT_NAME));
    }
    let instance = hal.shared_instance().raw_instance().clone();
    let physical = hal.raw_physical_device();
    // SAFETY: `physical` belongs to `instance`.
    let device_api_version =
        unsafe { instance.get_physical_device_properties(physical) }.api_version;
    if device_api_version < vk::API_VERSION_1_1
        && !enabled.contains(&ash::khr::external_memory::NAME)
    {
        return Err(ExternalError::MissingExtension("VK_KHR_external_memory"));
    }
    Ok(Raw {
        instance,
        device: hal.raw_device().clone(),
        physical,
        family: hal.queue_family_index(),
        device_api_version,
    })
}

/// Pure check for the Vulkan extensions required to create and export/import an external timeline
/// semaphore. Returns `Ok(use_khr_timeline)` (`true` on Vulkan < 1.2 where
/// `VK_KHR_timeline_semaphore` entry points must be used instead of 1.2 core functions).
fn check_timeline_semaphore_support(
    device_api_version: u32,
    enabled: &[&CStr],
) -> Result<bool, ExternalError> {
    if !enabled.contains(&SEM_EXT_CSTR) {
        return Err(ExternalError::MissingExtension(SEM_EXT_NAME));
    }
    if device_api_version < vk::API_VERSION_1_1
        && !enabled.contains(&ash::khr::external_semaphore::NAME)
    {
        return Err(ExternalError::MissingExtension("VK_KHR_external_semaphore"));
    }
    if device_api_version >= vk::API_VERSION_1_2 {
        Ok(false)
    } else if enabled.contains(&ash::khr::timeline_semaphore::NAME) {
        Ok(true)
    } else {
        Err(ExternalError::MissingExtension("VK_KHR_timeline_semaphore"))
    }
}

fn raw_semaphore(device: &wgpu::Device) -> Result<(Raw, bool), ExternalError> {
    // SAFETY: the hal device is only read; handles and function tables are cloned while `device`
    // remains alive (and `SharedTimelineSemaphore` retains a clone of `device`).
    let hal =
        unsafe { device.as_hal::<wgpu::hal::api::Vulkan>() }.ok_or(ExternalError::NotVulkan)?;
    let enabled = hal.enabled_device_extensions();
    let instance = hal.shared_instance().raw_instance().clone();
    let physical = hal.raw_physical_device();
    // SAFETY: `physical` belongs to `instance`.
    let device_api_version =
        unsafe { instance.get_physical_device_properties(physical) }.api_version;
    let use_khr_timeline = check_timeline_semaphore_support(device_api_version, enabled)?;
    Ok((
        Raw {
            instance,
            device: hal.raw_device().clone(),
            physical,
            family: hal.queue_family_index(),
            device_api_version,
        },
        use_khr_timeline,
    ))
}

/// `VkPhysicalDeviceIDProperties::deviceUUID` of `device`'s GPU: two devices share memory only if
/// these match.
pub fn device_uuid(device: &wgpu::Device) -> Option<[u8; 16]> {
    // SAFETY: read-only access to the hal device (see `raw_memory`).
    let hal = unsafe { device.as_hal::<wgpu::hal::api::Vulkan>() }?;
    let shared_inst = hal.shared_instance();
    if shared_inst.instance_api_version() < vk::API_VERSION_1_1 {
        return None;
    }
    let instance = shared_inst.raw_instance().clone();
    let physical = hal.raw_physical_device();
    drop(hal);
    let mut id = vk::PhysicalDeviceIDProperties::default();
    let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut id);
    // SAFETY: `physical` belongs to `instance`, and instance API version >= 1.1 was verified above.
    unsafe { instance.get_physical_device_properties2(physical, &mut properties) };
    Some(id.device_uuid)
}

impl SharedBuffer {
    /// A new `size`-byte shared buffer of `device` on a dedicated device-local allocation, and its
    /// [`Export`] (`OPAQUE_WIN32` on Windows, `OPAQUE_FD` on Unix).
    pub fn export(device: &wgpu::Device, size: u64) -> Result<(Self, Export), ExternalError> {
        if size == 0 {
            return Err(ExternalError::Vulkan {
                call: "vkCreateBuffer",
                result: "size must be non-zero".to_owned(),
            });
        }
        let raw = raw_memory(device)?;
        let buffer = create_buffer(&raw.device, size)?;
        let (requirements, memory_type) = match get_requirements(buffer, &raw) {
            Ok(found) => found,
            Err(error) => {
                // SAFETY: created above, used by nothing yet.
                unsafe { raw.device.destroy_buffer(buffer, None) };
                return Err(error);
            }
        };
        let mut export = vk::ExportMemoryAllocateInfo::default().handle_types(MEM_HANDLE);
        let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().buffer(buffer);
        let info = vk::MemoryAllocateInfo::default()
            .allocation_size(requirements.size)
            .memory_type_index(memory_type)
            .push_next(&mut export)
            .push_next(&mut dedicated);
        let memory = allocate_and_bind(&raw.device, buffer, &info)?;
        let owned = Arc::new(Owned {
            device: raw.device.clone(),
            buffer,
            memory,
        });

        #[cfg(windows)]
        let handle = {
            let win32 = ash::khr::external_memory_win32::Device::new(&raw.instance, &raw.device);
            let get = vk::MemoryGetWin32HandleInfoKHR::default()
                .memory(memory)
                .handle_type(MEM_HANDLE);
            // SAFETY: the memory was allocated exportable as OPAQUE_WIN32 and
            // `VK_KHR_external_memory_win32` is enabled (checked in `raw_memory`).
            let raw_handle = unsafe { win32.get_memory_win32_handle(&get) }
                .map_err(vk_error("vkGetMemoryWin32HandleKHR"))?;
            if raw_handle == 0 {
                return Err(ExternalError::Vulkan {
                    call: "vkGetMemoryWin32HandleKHR",
                    result: "a null handle".to_owned(),
                });
            }
            // SAFETY: an OPAQUE_WIN32 export is a new NT handle owned by the caller, closed once
            // by `OwnedHandle`.
            unsafe {
                OwnedHandle::from_raw_handle(std::ptr::without_provenance_mut(
                    raw_handle.cast_unsigned(),
                ))
            }
        };

        #[cfg(unix)]
        let handle = {
            let ext_fd = ash::khr::external_memory_fd::Device::new(&raw.instance, &raw.device);
            let get = vk::MemoryGetFdInfoKHR::default()
                .memory(memory)
                .handle_type(MEM_HANDLE);
            // SAFETY: the memory was allocated exportable as OPAQUE_FD and
            // `VK_KHR_external_memory_fd` is enabled (checked in `raw_memory`).
            let raw_fd =
                unsafe { ext_fd.get_memory_fd(&get) }.map_err(vk_error("vkGetMemoryFdKHR"))?;
            if raw_fd < 0 {
                return Err(ExternalError::Vulkan {
                    call: "vkGetMemoryFdKHR",
                    result: format!("invalid file descriptor ({raw_fd})"),
                });
            }
            // SAFETY: an OPAQUE_FD export is a new POSIX file descriptor owned by the caller,
            // closed once by `OwnedFd` unless transferred to an importer.
            ExternalHandle::OpaqueFd(unsafe { OwnedFd::from_raw_fd(raw_fd) })
        };

        let shared = Self::wrap(device, owned, &raw, size);
        Ok((
            shared,
            Export {
                handle,
                allocation: requirements.size,
                memory_type,
            },
        ))
    }

    /// The `size`-byte buffer of an [`Export`] made by another device of the same physical GPU, as
    /// a buffer of `device`. On Windows, the handle stays the caller's: borrowed, never closed (an
    /// OpenFX plug-in gets it as a bare value from `kOfxImagePropData`, and the host keeps it
    /// open).
    ///
    /// # Safety
    ///
    /// `handle`, `allocation` and `memory_type` are those of a live [`SharedBuffer::export`] (or an
    /// equivalent Vulkan `OPAQUE_WIN32` export of a dedicated buffer allocation) on a device whose
    /// [`device_uuid`] is `device`'s, and `size` is at most the exported buffer's size.
    #[cfg(windows)]
    pub unsafe fn import(
        device: &wgpu::Device,
        handle: BorrowedHandle<'_>,
        allocation: u64,
        memory_type: u32,
        size: u64,
    ) -> Result<Self, ExternalError> {
        if size == 0 {
            return Err(ExternalError::Vulkan {
                call: "vkCreateBuffer",
                result: "size must be non-zero".to_owned(),
            });
        }
        let raw = raw_memory(device)?;
        let buffer = create_buffer(&raw.device, size)?;
        let mut import = vk::ImportMemoryWin32HandleInfoKHR::default()
            .handle_type(MEM_HANDLE)
            .handle(handle.as_raw_handle() as isize);
        let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().buffer(buffer);
        let info = vk::MemoryAllocateInfo::default()
            .allocation_size(allocation)
            .memory_type_index(memory_type)
            .push_next(&mut import)
            .push_next(&mut dedicated);
        let memory = allocate_and_bind(&raw.device, buffer, &info)?;
        let owned = Arc::new(Owned {
            device: raw.device.clone(),
            buffer,
            memory,
        });
        Ok(Self::wrap(device, owned, &raw, size))
    }

    /// Imports an `OPAQUE_FD` shared buffer allocation into `device` on Unix.
    ///
    /// Per the Vulkan specification (`VUID-VkImportMemoryFdInfoKHR-fd-00668`), a successful
    /// `vkAllocateMemory` transfers ownership of `handle` to Vulkan; if allocation fails, `handle`
    /// is closed cleanly by `OwnedFd::drop`.
    ///
    /// # Safety
    ///
    /// `handle`, `allocation`, and `memory_type` must come from a live [`SharedBuffer::export`]
    /// (or an equivalent Vulkan `OPAQUE_FD` export of a dedicated buffer allocation) on a device
    /// with the same [`device_uuid`] as `device`, and `size` must be non-zero and at most the
    /// exported buffer's size.
    #[cfg(unix)]
    pub unsafe fn import(
        device: &wgpu::Device,
        handle: OwnedFd,
        allocation: u64,
        memory_type: u32,
        size: u64,
    ) -> Result<Self, ExternalError> {
        if size == 0 {
            return Err(ExternalError::Vulkan {
                call: "vkCreateBuffer",
                result: "size must be non-zero".to_owned(),
            });
        }
        let raw = raw_memory(device)?;
        let buffer = create_buffer(&raw.device, size)?;
        let mut import = vk::ImportMemoryFdInfoKHR::default()
            .handle_type(MEM_HANDLE)
            .fd(handle.as_raw_fd());
        let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().buffer(buffer);
        let info = vk::MemoryAllocateInfo::default()
            .allocation_size(allocation)
            .memory_type_index(memory_type)
            .push_next(&mut import)
            .push_next(&mut dedicated);
        // SAFETY: valid `MemoryAllocateInfo` chaining `ImportMemoryFdInfoKHR` and
        // `MemoryDedicatedAllocateInfo` on a live device with `VK_KHR_external_memory_fd`.
        let memory = match unsafe { raw.device.allocate_memory(&info, None) } {
            Ok(memory) => {
                // Ownership of the POSIX fd transferred to Vulkan on `vkAllocateMemory` success;
                // disarm `OwnedFd::drop` before `bind_buffer_memory` so a bind failure cannot
                // double-close the fd when `free_memory` releases it.
                let _ = handle.into_raw_fd();
                memory
            }
            Err(result) => {
                // SAFETY: `buffer` was created above and never bound or used.
                unsafe { raw.device.destroy_buffer(buffer, None) };
                return Err(vk_error("vkAllocateMemory")(result));
            }
        };
        // SAFETY: `buffer` and `memory` belong to `raw.device`; `memory` is dedicated to `buffer`.
        if let Err(result) = unsafe { raw.device.bind_buffer_memory(buffer, memory, 0) } {
            // SAFETY: both `buffer` and `memory` are unused on bind failure (`memory` owns the fd).
            unsafe {
                raw.device.destroy_buffer(buffer, None);
                raw.device.free_memory(memory, None);
            }
            return Err(vk_error("vkBindBufferMemory")(result));
        }
        let owned = Arc::new(Owned {
            device: raw.device.clone(),
            buffer,
            memory,
        });
        Ok(Self::wrap(device, owned, &raw, size))
    }

    /// Cross-platform import taking an [`ExternalHandle`] (`OPAQUE_WIN32` on Windows, `OPAQUE_FD`
    /// on Unix).
    ///
    /// # Safety
    ///
    /// Same requirements as [`Self::import`].
    pub unsafe fn import_external(
        device: &wgpu::Device,
        handle: ExternalHandle,
        allocation: u64,
        memory_type: u32,
        size: u64,
    ) -> Result<Self, ExternalError> {
        #[cfg(windows)]
        {
            let ExternalHandle::OpaqueWin32(owned_handle) = handle;
            // SAFETY: caller upholds `Self::import` preconditions.
            unsafe {
                Self::import(
                    device,
                    owned_handle.as_handle(),
                    allocation,
                    memory_type,
                    size,
                )
            }
        }
        #[cfg(unix)]
        {
            let ExternalHandle::OpaqueFd(fd) = handle;
            // SAFETY: caller upholds `Self::import` preconditions.
            unsafe { Self::import(device, fd, allocation, memory_type, size) }
        }
    }

    /// `owned`'s buffer as a `wgpu::Buffer` of `device`, keeping `owned` until wgpu drops it.
    fn wrap(device: &wgpu::Device, owned: Arc<Owned>, raw: &Raw, size: u64) -> Self {
        let buffer = owned.buffer;
        // SAFETY: the VkBuffer outlives the hal buffer: the callback holds `owned` until wgpu destroys its hal
        // buffer; wgpu neither destroys an externally owned buffer nor maps it (no MAP usage).
        let hal = unsafe {
            wgpu::hal::vulkan::Buffer::from_raw_externally_owned(
                buffer,
                Box::new(move || drop(owned)),
            )
        };
        // SAFETY: a buffer of `device`'s VkDevice, bound to memory, `size` bytes (non-zero, the caller's), created
        // with the Vulkan usage of WGPU_USAGE.
        let wgpu_buffer = unsafe {
            device.create_buffer_from_hal::<wgpu::hal::api::Vulkan>(
                hal,
                &wgpu::BufferDescriptor {
                    label: Some("gpu-info shared buffer"),
                    size,
                    usage: WGPU_USAGE,
                    mapped_at_creation: false,
                },
            )
        };
        Self {
            buffer: wgpu_buffer,
            raw: buffer,
            device: raw.device.clone(),
            family: raw.family,
        }
    }

    /// The buffer on this side's device.
    #[must_use]
    pub fn buffer(&self) -> &wgpu::Buffer {
        &self.buffer
    }

    /// The underlying raw `vk::Buffer` handle (owned by `self`; do not destroy it).
    #[must_use]
    pub fn raw_vk_buffer(&self) -> vk::Buffer {
        self.raw
    }

    /// The Vulkan queue family index wgpu submits to for this buffer.
    #[must_use]
    pub fn queue_family(&self) -> u32 {
        self.family
    }

    /// A command buffer taking the buffer from `VK_QUEUE_FAMILY_EXTERNAL` to this device's queue: submitted before
    /// this side touches it, it makes the other side's completed writes visible here.
    pub fn acquire(&self, device: &wgpu::Device) -> Result<wgpu::CommandBuffer, ExternalError> {
        self.ownership(device, true)
    }

    /// A command buffer handing the buffer back to `VK_QUEUE_FAMILY_EXTERNAL`: submitted after this side's last
    /// access, it makes this side's writes visible to the other.
    pub fn release(&self, device: &wgpu::Device) -> Result<wgpu::CommandBuffer, ExternalError> {
        self.ownership(device, false)
    }

    fn ownership(
        &self,
        device: &wgpu::Device,
        acquire: bool,
    ) -> Result<wgpu::CommandBuffer, ExternalError> {
        let external = vk::QUEUE_FAMILY_EXTERNAL;
        let (from, to, src_stage, src_access, dst_stage, dst_access) = if acquire {
            (
                external,
                self.family,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::AccessFlags::empty(),
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
            )
        } else {
            (
                self.family,
                external,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::AccessFlags::MEMORY_WRITE,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                vk::AccessFlags::empty(),
            )
        };
        let barrier = vk::BufferMemoryBarrier::default()
            .src_access_mask(src_access)
            .dst_access_mask(dst_access)
            .src_queue_family_index(from)
            .dst_queue_family_index(to)
            .buffer(self.raw)
            .offset(0)
            .size(vk::WHOLE_SIZE);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some(if acquire {
                "gpu-info acquire from external"
            } else {
                "gpu-info release to external"
            }),
        });
        // SAFETY: the hal encoder is wgpu's open Vulkan command buffer of `device` (this buffer's VkDevice); only a
        // pipeline barrier over the live buffer is recorded, and nothing else goes into this encoder (wgpu 30 forbids
        // mixing raw and wgpu commands in one encoder).
        let recorded = unsafe {
            encoder.as_hal_mut::<wgpu::hal::api::Vulkan, _, _>(|hal| {
                hal.map(|hal| {
                    self.device.cmd_pipeline_barrier(
                        hal.raw_handle(),
                        src_stage,
                        dst_stage,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[barrier],
                        &[],
                    );
                })
            })
        };
        recorded.ok_or(ExternalError::Encoder)?;
        Ok(encoder.finish())
    }
}

/// Exportable / importable Vulkan timeline semaphore (`VK_KHR_external_semaphore_win32` on Windows,
/// `VK_KHR_external_semaphore_fd` on Unix) for GPU<->GPU synchronization with CUDA
/// (`cuWaitExternalSemaphoresAsync` / `cuSignalExternalSemaphoresAsync`), ROCm/HIP
/// (`hipWaitExternalSemaphoresAsync`), or another Vulkan device on the same GPU.
pub struct SharedTimelineSemaphore {
    raw: vk::Semaphore,
    device: ash::Device,
    instance: ash::Instance,
    timeline_khr: Option<ash::khr::timeline_semaphore::Device>,
    exportable: bool,
    /// Retains wgpu's logical `VkDevice` so `Drop` always destroys `raw` on a live device.
    _wgpu_device: wgpu::Device,
}

impl std::fmt::Debug for SharedTimelineSemaphore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SharedTimelineSemaphore")
            .field("raw", &self.raw)
            .field("exportable", &self.exportable)
            .finish_non_exhaustive()
    }
}

impl Drop for SharedTimelineSemaphore {
    fn drop(&mut self) {
        // SAFETY: `self.raw` was created on `self.device`, and `_wgpu_device` (dropped after
        // `Drop::drop` returns) keeps the underlying `VkDevice` alive.
        unsafe {
            self.device.destroy_semaphore(self.raw, None);
        }
    }
}

impl SharedTimelineSemaphore {
    /// Creates an exportable Vulkan timeline semaphore on `device` initialized to `initial_value`,
    /// and exports its platform OS handle (`ExternalHandle::OpaqueWin32` on Windows,
    /// `ExternalHandle::OpaqueFd` on Unix).
    pub fn export(
        device: &wgpu::Device,
        initial_value: u64,
    ) -> Result<(Self, ExternalHandle), ExternalError> {
        let (raw, use_khr_timeline) = raw_semaphore(device)?;
        let mut type_info = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(initial_value);
        let mut export_info = vk::ExportSemaphoreCreateInfo::default().handle_types(SEM_HANDLE);
        let create_info = vk::SemaphoreCreateInfo::default()
            .push_next(&mut type_info)
            .push_next(&mut export_info);
        // SAFETY: valid create info chaining `SemaphoreTypeCreateInfo` + `ExportSemaphoreCreateInfo`
        // on a live device whose timeline and platform external-semaphore extensions were verified
        // in `raw_semaphore`.
        let sem = unsafe { raw.device.create_semaphore(&create_info, None) }
            .map_err(vk_error("vkCreateSemaphore"))?;
        let timeline_khr = use_khr_timeline
            .then(|| ash::khr::timeline_semaphore::Device::new(&raw.instance, &raw.device));
        let owned = Self {
            raw: sem,
            device: raw.device,
            instance: raw.instance,
            timeline_khr,
            exportable: true,
            _wgpu_device: device.clone(),
        };
        let handle = owned.export_handle()?;
        Ok((owned, handle))
    }

    /// Exports a fresh OS handle referencing this semaphore's payload.
    ///
    /// Returns an error if the semaphore was created via [`Self::import`] rather than
    /// [`Self::export`].
    pub fn export_handle(&self) -> Result<ExternalHandle, ExternalError> {
        if !self.exportable {
            return Err(ExternalError::Vulkan {
                call: "export_handle",
                result: "semaphore was not created exportable".to_owned(),
            });
        }
        #[cfg(windows)]
        {
            let win32 =
                ash::khr::external_semaphore_win32::Device::new(&self.instance, &self.device);
            let get = vk::SemaphoreGetWin32HandleInfoKHR::default()
                .semaphore(self.raw)
                .handle_type(SEM_HANDLE);
            // SAFETY: `self.raw` was created exportable as `OPAQUE_WIN32` on `self.device` and
            // `VK_KHR_external_semaphore_win32` was verified in `raw_semaphore`.
            let raw_handle = unsafe { win32.get_semaphore_win32_handle(&get) }
                .map_err(vk_error("vkGetSemaphoreWin32HandleKHR"))?;
            if raw_handle == 0 {
                return Err(ExternalError::Vulkan {
                    call: "vkGetSemaphoreWin32HandleKHR",
                    result: "a null handle".to_owned(),
                });
            }
            // SAFETY: `vkGetSemaphoreWin32HandleKHR` returns a new owned NT handle closed once
            // by `OwnedHandle`.
            let owned = unsafe {
                OwnedHandle::from_raw_handle(std::ptr::without_provenance_mut(
                    raw_handle.cast_unsigned(),
                ))
            };
            Ok(ExternalHandle::OpaqueWin32(owned))
        }
        #[cfg(unix)]
        {
            let ext_fd = ash::khr::external_semaphore_fd::Device::new(&self.instance, &self.device);
            let get = vk::SemaphoreGetFdInfoKHR::default()
                .semaphore(self.raw)
                .handle_type(SEM_HANDLE);
            // SAFETY: `self.raw` was created exportable as `OPAQUE_FD` on `self.device` and
            // `VK_KHR_external_semaphore_fd` was verified in `raw_semaphore`.
            let raw_fd = unsafe { ext_fd.get_semaphore_fd(&get) }
                .map_err(vk_error("vkGetSemaphoreFdKHR"))?;
            if raw_fd < 0 {
                return Err(ExternalError::Vulkan {
                    call: "vkGetSemaphoreFdKHR",
                    result: format!("invalid file descriptor ({raw_fd})"),
                });
            }
            // SAFETY: `vkGetSemaphoreFdKHR` returns a new POSIX file descriptor owned by the
            // caller, closed once by `OwnedFd` unless transferred.
            Ok(ExternalHandle::OpaqueFd(unsafe {
                OwnedFd::from_raw_fd(raw_fd)
            }))
        }
    }

    /// Imports an exported timeline semaphore handle into `device`.
    ///
    /// On Unix (`OPAQUE_FD`), a successful `vkImportSemaphoreFdKHR` transfers ownership of the
    /// file descriptor to Vulkan (`VUID-VkImportSemaphoreFdInfoKHR-fd-01544`); on failure the fd
    /// is closed cleanly. On Windows (`OPAQUE_WIN32`), Vulkan does not take handle ownership and
    /// `handle` is closed when dropped after import.
    ///
    /// # Safety
    ///
    /// `handle` must be a valid exported `OPAQUE_WIN32` (Windows) or `OPAQUE_FD` (Unix) handle of
    /// a live Vulkan timeline semaphore created on the same physical GPU (`device_uuid`).
    pub unsafe fn import(
        device: &wgpu::Device,
        handle: ExternalHandle,
    ) -> Result<Self, ExternalError> {
        #[cfg(windows)]
        {
            let ExternalHandle::OpaqueWin32(owned_handle) = handle;
            // SAFETY: caller upholds `import_win32` preconditions.
            unsafe { Self::import_win32(device, owned_handle.as_handle()) }
        }
        #[cfg(unix)]
        {
            let ExternalHandle::OpaqueFd(fd) = handle;
            let (raw, use_khr_timeline) = raw_semaphore(device)?;
            let owned = Self::create_empty_timeline(device, raw, use_khr_timeline)?;
            let ext_fd =
                ash::khr::external_semaphore_fd::Device::new(&owned.instance, &owned.device);
            let info = vk::ImportSemaphoreFdInfoKHR::default()
                .semaphore(owned.raw)
                .handle_type(SEM_HANDLE)
                .fd(fd.as_raw_fd());
            // SAFETY: `owned.raw` is a newly created timeline semaphore on `owned.device`,
            // `VK_KHR_external_semaphore_fd` was verified in `raw_semaphore`, and caller guarantees
            // `fd` is a valid exported `OPAQUE_FD` timeline semaphore handle.
            unsafe { ext_fd.import_semaphore_fd(&info) }
                .map_err(vk_error("vkImportSemaphoreFdKHR"))?;
            // Ownership of the POSIX fd transferred to Vulkan on success; prevent double-close.
            let _ = fd.into_raw_fd();
            Ok(owned)
        }
    }

    /// Imports a borrowed Windows `OPAQUE_WIN32` timeline semaphore handle into `device` without
    /// taking ownership of `handle`.
    ///
    /// # Safety
    ///
    /// `handle` must be a valid exported `OPAQUE_WIN32` handle of a live Vulkan timeline semaphore
    /// created on the same physical GPU (`device_uuid`).
    #[cfg(windows)]
    pub unsafe fn import_win32(
        device: &wgpu::Device,
        handle: BorrowedHandle<'_>,
    ) -> Result<Self, ExternalError> {
        let (raw, use_khr_timeline) = raw_semaphore(device)?;
        let owned = Self::create_empty_timeline(device, raw, use_khr_timeline)?;
        let win32 = ash::khr::external_semaphore_win32::Device::new(&owned.instance, &owned.device);
        let info = vk::ImportSemaphoreWin32HandleInfoKHR::default()
            .semaphore(owned.raw)
            .handle_type(SEM_HANDLE)
            .handle(handle.as_raw_handle() as isize);
        // SAFETY: `owned.raw` is a newly created timeline semaphore on `owned.device`,
        // `VK_KHR_external_semaphore_win32` was verified in `raw_semaphore`, and caller guarantees
        // `handle` is a valid exported `OPAQUE_WIN32` timeline semaphore handle.
        unsafe { win32.import_semaphore_win32_handle(&info) }
            .map_err(vk_error("vkImportSemaphoreWin32HandleKHR"))?;
        Ok(owned)
    }

    fn create_empty_timeline(
        device: &wgpu::Device,
        raw: Raw,
        use_khr_timeline: bool,
    ) -> Result<Self, ExternalError> {
        let mut type_info = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        let create_info = vk::SemaphoreCreateInfo::default().push_next(&mut type_info);
        // SAFETY: valid timeline semaphore create info on a live device verified in `raw_semaphore`.
        let sem = unsafe { raw.device.create_semaphore(&create_info, None) }
            .map_err(vk_error("vkCreateSemaphore"))?;
        let timeline_khr = use_khr_timeline
            .then(|| ash::khr::timeline_semaphore::Device::new(&raw.instance, &raw.device));
        Ok(Self {
            raw: sem,
            device: raw.device,
            instance: raw.instance,
            timeline_khr,
            exportable: false,
            _wgpu_device: device.clone(),
        })
    }

    /// The underlying raw `vk::Semaphore` handle (owned by `self`; do not destroy it).
    #[must_use]
    pub fn raw(&self) -> vk::Semaphore {
        self.raw
    }

    /// Reads the current timeline counter value (`vkGetSemaphoreCounterValue`).
    pub fn counter_value(&self) -> Result<u64, ExternalError> {
        if let Some(khr) = &self.timeline_khr {
            // SAFETY: `self.raw` is a live timeline semaphore on `self.device` and
            // `VK_KHR_timeline_semaphore` is enabled.
            unsafe { khr.get_semaphore_counter_value(self.raw) }
        } else {
            // SAFETY: `self.raw` is a live timeline semaphore on a Vulkan >= 1.2 device.
            unsafe { self.device.get_semaphore_counter_value(self.raw) }
        }
        .map_err(vk_error("vkGetSemaphoreCounterValue"))
    }

    /// Advances the timeline semaphore to `value` from the host (`vkSignalSemaphore`).
    pub fn signal_host(&self, value: u64) -> Result<(), ExternalError> {
        let info = vk::SemaphoreSignalInfo::default()
            .semaphore(self.raw)
            .value(value);
        if let Some(khr) = &self.timeline_khr {
            // SAFETY: `self.raw` is a live timeline semaphore on `self.device` and
            // `VK_KHR_timeline_semaphore` is enabled.
            unsafe { khr.signal_semaphore(&info) }
        } else {
            // SAFETY: `self.raw` is a live timeline semaphore on a Vulkan >= 1.2 device.
            unsafe { self.device.signal_semaphore(&info) }
        }
        .map_err(vk_error("vkSignalSemaphore"))
    }

    /// Waits on the host until the timeline counter reaches at least `value` or `timeout` elapses.
    ///
    /// Returns `Ok(true)` if the counter reached `value`, `Ok(false)` on `VK_TIMEOUT`.
    pub fn wait_host(&self, value: u64, timeout: Duration) -> Result<bool, ExternalError> {
        let semaphores = [self.raw];
        let values = [value];
        let info = vk::SemaphoreWaitInfo::default()
            .semaphores(&semaphores)
            .values(&values);
        let timeout_ns = u64::try_from(timeout.as_nanos()).unwrap_or(u64::MAX);
        let res = if let Some(khr) = &self.timeline_khr {
            // SAFETY: `self.raw` is a live timeline semaphore on `self.device` and
            // `VK_KHR_timeline_semaphore` is enabled; slices outlive the call.
            unsafe { khr.wait_semaphores(&info, timeout_ns) }
        } else {
            // SAFETY: `self.raw` is a live timeline semaphore on a Vulkan >= 1.2 device; slices
            // outlive the call.
            unsafe { self.device.wait_semaphores(&info, timeout_ns) }
        };
        match res {
            Ok(()) => Ok(true),
            Err(vk::Result::TIMEOUT) => Ok(false),
            Err(err) => Err(vk_error("vkWaitSemaphores")(err)),
        }
    }

    /// Enqueues a GPU-side timeline signal to `value` on raw Vulkan `queue` (`vkQueueSubmit` with
    /// `VkTimelineSemaphoreSubmitInfo`).
    ///
    /// # Safety
    ///
    /// `queue` must belong to the same `VkDevice` as this semaphore and be externally synchronized
    /// by the caller (never submit to `wgpu`'s `main_queue`; use
    /// [`crate::shared_vk::VulkanShared::interop_queue`] or
    /// [`crate::shared_vk::VulkanShared::compute_queue`]).
    pub unsafe fn signal_on_queue(
        &self,
        queue: vk::Queue,
        value: u64,
    ) -> Result<(), ExternalError> {
        let signal_values = [value];
        let signal_sems = [self.raw];
        let mut timeline =
            vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&signal_values);
        let submit = vk::SubmitInfo::default()
            .signal_semaphores(&signal_sems)
            .push_next(&mut timeline);
        // SAFETY: caller guarantees `queue` belongs to `self.device` and is externally
        // synchronized; `signal_sems`, `signal_values`, and `timeline` outlive `queue_submit`.
        unsafe {
            self.device
                .queue_submit(queue, &[submit], vk::Fence::null())
        }
        .map_err(vk_error("vkQueueSubmit"))
    }

    /// Enqueues a GPU-side timeline wait for `wait_value` at `wait_stage` on raw Vulkan `queue`
    /// (`vkQueueSubmit` with `VkTimelineSemaphoreSubmitInfo`).
    ///
    /// # Safety
    ///
    /// `queue` must belong to the same `VkDevice` as this semaphore and be externally synchronized
    /// by the caller (never submit to `wgpu`'s `main_queue`).
    pub unsafe fn wait_on_queue(
        &self,
        queue: vk::Queue,
        wait_value: u64,
        wait_stage: vk::PipelineStageFlags,
    ) -> Result<(), ExternalError> {
        let wait_values = [wait_value];
        let wait_sems = [self.raw];
        let wait_stages = [wait_stage];
        let mut timeline =
            vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&wait_values);
        let submit = vk::SubmitInfo::default()
            .wait_semaphores(&wait_sems)
            .wait_dst_stage_mask(&wait_stages)
            .push_next(&mut timeline);
        // SAFETY: caller guarantees `queue` belongs to `self.device` and is externally
        // synchronized; `wait_sems`, `wait_stages`, `wait_values`, and `timeline` outlive the call.
        unsafe {
            self.device
                .queue_submit(queue, &[submit], vk::Fence::null())
        }
        .map_err(vk_error("vkQueueSubmit"))
    }
}

/// A `size`-byte exportable/importable buffer (no memory yet).
fn create_buffer(device: &ash::Device, size: u64) -> Result<vk::Buffer, ExternalError> {
    let mut external = vk::ExternalMemoryBufferCreateInfo::default().handle_types(MEM_HANDLE);
    let info = vk::BufferCreateInfo::default()
        .size(size)
        .usage(VK_USAGE)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .push_next(&mut external);
    // SAFETY: a valid create info on a live device.
    unsafe { device.create_buffer(&info, None) }.map_err(vk_error("vkCreateBuffer"))
}

/// `buffer`'s requirements and the first device-local memory type that accepts it.
fn get_requirements(
    buffer: vk::Buffer,
    raw: &Raw,
) -> Result<(vk::MemoryRequirements, u32), ExternalError> {
    // SAFETY: `buffer` was created on this device.
    let requirements = unsafe { raw.device.get_buffer_memory_requirements(buffer) };
    // SAFETY: a physical device of this instance.
    let types = unsafe {
        raw.instance
            .get_physical_device_memory_properties(raw.physical)
    };
    let found = types
        .memory_types
        .iter()
        .take(usize::try_from(types.memory_type_count).unwrap_or(0))
        .enumerate()
        .find(|(index, kind)| {
            requirements.memory_type_bits & (1 << index) != 0
                && kind
                    .property_flags
                    .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
        })
        .and_then(|(index, _)| u32::try_from(index).ok());
    let _ = raw.device_api_version;
    found
        .map(|index| (requirements, index))
        .ok_or(ExternalError::NoMemoryType(requirements.memory_type_bits))
}

/// Allocate `info` and bind it to `buffer`, destroying the buffer (and the memory) on failure.
fn allocate_and_bind(
    device: &ash::Device,
    buffer: vk::Buffer,
    info: &vk::MemoryAllocateInfo<'_>,
) -> Result<vk::DeviceMemory, ExternalError> {
    // SAFETY: a valid allocate info on a live device.
    let memory = match unsafe { device.allocate_memory(info, None) } {
        Ok(memory) => memory,
        Err(result) => {
            // SAFETY: created by the caller, used by nothing yet.
            unsafe { device.destroy_buffer(buffer, None) };
            return Err(vk_error("vkAllocateMemory")(result));
        }
    };
    // SAFETY: buffer and memory of this device; the memory is dedicated to this buffer, offset 0.
    if let Err(result) = unsafe { device.bind_buffer_memory(buffer, memory, 0) } {
        // SAFETY: both unused.
        unsafe {
            device.destroy_buffer(buffer, None);
            device.free_memory(memory, None);
        }
        return Err(vk_error("vkBindBufferMemory")(result));
    }
    Ok(memory)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pure matrix verifying Vulkan 1.0 / 1.1 / 1.2 / 1.3 external timeline semaphore extension
    /// requirements and core-vs-KHR timeline entry-point dispatch.
    #[test]
    fn timeline_semaphore_extension_requirements_matrix() {
        // Vulkan 1.3 with platform ext -> core 1.2 timeline functions (`use_khr = false`).
        assert!(!check_timeline_semaphore_support(vk::API_VERSION_1_3, &[SEM_EXT_CSTR]).unwrap());
        // Vulkan 1.2 with platform ext -> core 1.2 timeline functions (`use_khr = false`).
        assert!(!check_timeline_semaphore_support(vk::API_VERSION_1_2, &[SEM_EXT_CSTR]).unwrap());
        // Vulkan 1.1 with platform ext + VK_KHR_timeline_semaphore -> KHR functions (`use_khr = true`).
        assert!(
            check_timeline_semaphore_support(
                vk::API_VERSION_1_1,
                &[SEM_EXT_CSTR, ash::khr::timeline_semaphore::NAME],
            )
            .unwrap()
        );
        // Vulkan 1.1 without VK_KHR_timeline_semaphore -> MissingExtension.
        assert!(matches!(
            check_timeline_semaphore_support(vk::API_VERSION_1_1, &[SEM_EXT_CSTR]),
            Err(ExternalError::MissingExtension("VK_KHR_timeline_semaphore"))
        ));
        // Vulkan 1.0 without VK_KHR_external_semaphore -> MissingExtension.
        assert!(matches!(
            check_timeline_semaphore_support(
                vk::API_VERSION_1_0,
                &[SEM_EXT_CSTR, ash::khr::timeline_semaphore::NAME],
            ),
            Err(ExternalError::MissingExtension("VK_KHR_external_semaphore"))
        ));
        // Missing platform external-semaphore extension -> MissingExtension.
        assert!(matches!(
            check_timeline_semaphore_support(vk::API_VERSION_1_3, &[]),
            Err(ExternalError::MissingExtension(ext)) if ext == SEM_EXT_NAME
        ));
    }

    /// Live hardware test on `shared_device()`: exports a timeline semaphore, verifies host
    /// wait/timeout/signal, imports its OS handle into a second semaphore handle and verifies
    /// shared payload visibility across handles, and signals it from the dedicated `interop_queue`
    /// when reserved.
    #[test]
    fn shared_timeline_semaphore_export_import_and_queue_signal() {
        let Some(shared) = crate::shared_device() else {
            eprintln!("no GPU adapter on this machine; skipped");
            return;
        };
        let Some(vk) = &shared.vulkan else {
            eprintln!("shared device is not Vulkan; skipped");
            return;
        };
        if !vk.has_external_interop() {
            eprintln!("shared Vulkan device lacks external interop extensions; skipped");
            return;
        }

        let (exported, handle) =
            SharedTimelineSemaphore::export(&shared.device, 7).expect("export timeline semaphore");
        assert_eq!(exported.counter_value().expect("initial counter"), 7);
        assert!(
            exported
                .wait_host(7, Duration::ZERO)
                .expect("wait already satisfied")
        );
        assert!(
            !exported
                .wait_host(8, Duration::ZERO)
                .expect("wait future value times out")
        );

        exported.signal_host(12).expect("signal_host(12)");
        assert_eq!(exported.counter_value().expect("counter after signal"), 12);

        // SAFETY: `handle` came from `SharedTimelineSemaphore::export` above on the same device.
        let imported = unsafe { SharedTimelineSemaphore::import(&shared.device, handle) }
            .expect("import timeline semaphore");
        assert_eq!(
            imported.counter_value().expect("imported counter"),
            12,
            "imported handle must observe the exported semaphore's payload"
        );
        imported.signal_host(20).expect("imported signal_host(20)");
        assert_eq!(
            exported
                .counter_value()
                .expect("exported observes imported signal"),
            20
        );

        if let Some(interop_q) = vk.interop_queue() {
            // SAFETY: `interop_q` belongs to `vk.device` (same as `shared.device`) and this test
            // is the sole submitter to it.
            unsafe { exported.signal_on_queue(interop_q, 25) }.expect("signal_on_queue(25)");
            assert!(
                imported
                    .wait_host(25, Duration::from_secs(2))
                    .expect("wait_host(25)"),
                "GPU interop queue timeline signal must become visible to imported handle"
            );
            assert_eq!(
                exported.counter_value().expect("counter after GPU signal"),
                25
            );
        }
    }

    /// **Two devices of one GPU share a buffer.** Exported on the shared device (Playa's), imported on the
    /// compute device (a plug-in's: another `VkInstance`, another queue); the compute device writes a pattern
    /// between acquire and release, the shared device reads it back between its own acquire and release: the
    /// bytes are the pattern. A second pattern the other way proves the direction does not matter.
    #[test]
    #[ignore = "GPU: two devices of one adapter with external memory (OPAQUE_WIN32 / OPAQUE_FD)"]
    fn two_devices_of_one_gpu_share_a_buffer() {
        let (Some(app), Some(plugin)) = (crate::shared_device(), crate::compute_device()) else {
            eprintln!("no GPU; skipped");
            return;
        };
        assert_eq!(
            device_uuid(&app.device),
            device_uuid(&plugin.device),
            "one physical GPU"
        );
        let size = 4096u64 * 16;
        let (exported, export) = SharedBuffer::export(&app.device, size).expect("export");
        #[cfg(windows)]
        // SAFETY: the export above, same GPU (asserted), the same size.
        let imported = unsafe {
            SharedBuffer::import(
                &plugin.device,
                export.handle.as_handle(),
                export.allocation,
                export.memory_type,
                size,
            )
        }
        .expect("import");
        #[cfg(unix)]
        // SAFETY: the export above, same GPU (asserted), the same size.
        let imported = unsafe {
            SharedBuffer::import_external(
                &plugin.device,
                export.handle.try_clone().expect("dup fd"),
                export.allocation,
                export.memory_type,
                size,
            )
        }
        .expect("import");
        let pattern = |seed: u32| -> Vec<u8> {
            (0..size as u32 / 4)
                .flat_map(|i| (i.wrapping_mul(2_654_435_761) ^ seed).to_ne_bytes())
                .collect()
        };
        // Write on `writer`'s side between acquire and release, then read on `reader`'s.
        let pass = |writer: (&wgpu::Device, &wgpu::Queue, &SharedBuffer),
                    reader: (&wgpu::Device, &wgpu::Queue, &SharedBuffer),
                    bytes: &[u8]| {
            let (device, queue, shared) = writer;
            queue.write_buffer(shared.buffer(), 0, bytes);
            let acquire = shared.acquire(device).expect("acquire");
            let release = shared.release(device).expect("release");
            crate::wait::wait(
                device,
                &crate::wait::submit(queue, "test write", [acquire, release]),
            )
            .expect("writer done");
            let (device, queue, shared) = reader;
            let staging = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("test readback"),
                size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut copy =
                device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            copy.copy_buffer_to_buffer(shared.buffer(), 0, &staging, 0, size);
            let acquire = shared.acquire(device).expect("acquire");
            let release = shared.release(device).expect("release");
            crate::wait::wait(
                device,
                &crate::wait::submit(queue, "test read", [acquire, copy.finish(), release]),
            )
            .expect("reader done");
            crate::wait::map_read(device, &staging.slice(..)).expect("map");
            let got = staging
                .slice(..)
                .get_mapped_range()
                .expect("mapped")
                .to_vec();
            staging.unmap();
            got
        };
        let first = pattern(0x5a5a_1234);
        let got = pass(
            (&plugin.device, &plugin.queue, &imported),
            (&app.device, &app.queue, &exported),
            &first,
        );
        assert!(
            got == first,
            "the plug-in's writes are the application's bytes"
        );
        let second = pattern(0x0bad_f00d);
        let got = pass(
            (&app.device, &app.queue, &exported),
            (&plugin.device, &plugin.queue, &imported),
            &second,
        );
        assert!(got == second, "and the other way");
    }
}
