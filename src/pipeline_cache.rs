//! Persistent Vulkan pipeline caches. Each call opens a new handle on the supplied device.
//!
//! The default file is scoped to the executable name, caller source file and adapter. This keeps a
//! renderer's expensive shaders out of unrelated UI passes. Use [`pipeline_cache_for`] for
//! an explicit, stable family shared by multiple modules or hosts. A scope is a disk key only.
//! Never reuse a GPU handle across devices, even when their adapter keys match.
//!
//! Files live under `<cache>/gpu-info/wgpu-pipelines/v2/`. Old adapter-wide files are left
//! untouched for older binaries. Their opaque contents cannot be split by shader.
//! A miss is harmless. The driver and wgpu can reject a stale seed and start empty.
//!
//! Opening and saving are synchronous. Keep the returned handle in the device owner, pass
//! its [`DiskPipelineCache::cache`] to a batch of descriptors and save once after compilation.
//! Concurrent writers publish complete snapshots. The last writer wins, without merging.

use std::ffi::OsStr;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

/// Bound the cost of seeding small passes. A larger family can opt in explicitly.
const DEFAULT_MAX_BYTES: usize = 8 * 1024 * 1024;

#[derive(Hash)]
enum Scope<'a> {
    Source(&'a OsStr, &'a str),
    Named(&'a str),
}

impl<'a> Scope<'a> {
    fn caller(file: &'a str) -> Self {
        // Relative paths like src/main.rs are common to unrelated applications.
        static EXE: OnceLock<Option<PathBuf>> = OnceLock::new();
        let program = EXE
            .get_or_init(|| std::env::current_exe().ok())
            .as_deref()
            .and_then(Path::file_name)
            .unwrap_or_default();
        Self::Source(program, file)
    }

    fn path(&self, dir: &Path, adapter_key: &str) -> PathBuf {
        // Never embed user labels or absolute source paths in file names.
        dir.join("gpu-info/wgpu-pipelines/v2")
            .join(format!("{adapter_key}-{:016x}", hash(self)))
    }
}

/// A device's pipeline cache and the file it persists to.
pub struct DiskPipelineCache {
    cache: wgpu::PipelineCache,
    file: PathBuf,
    max_bytes: usize,
    /// Content last written: rejected seeds can be larger than a fresh driver cache.
    saved: Mutex<Option<(usize, u64)>>,
}

impl std::fmt::Debug for DiskPipelineCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DiskPipelineCache")
            .field("file", &self.file)
            .finish_non_exhaustive()
    }
}

impl DiskPipelineCache {
    /// The cache to pass as `cache` of a pipeline descriptor.
    pub fn cache(&self) -> &wgpu::PipelineCache {
        &self.cache
    }

    /// The exact cache path for diagnostics, even before the first save.
    pub fn path(&self) -> &Path {
        &self.file
    }

    /// Write the cache's data when its content changed, including a smaller cache after a driver update:
    /// a sibling temporary file renamed over it, so a concurrent reader never sees half a file. A failure is logged
    /// and costs only the next process's compile.
    pub fn save(&self) {
        // Serialize snapshots with writes so an older concurrent snapshot cannot overwrite
        // a newer one. Size alone misses replacements after an incompatible seed is rejected.
        let mut saved = self
            .saved
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(data) = self.cache.get_data() else {
            return;
        };
        if data.len() > self.max_bytes {
            log::debug!(
                "gpu-info: skipping {} byte snapshot for {} (limit {})",
                data.len(),
                self.file.display(),
                self.max_bytes
            );
            return;
        }
        let current = fingerprint(&data);
        if Some(current) == *saved {
            return;
        }
        match write_atomically(&self.file, &data) {
            Ok(()) => *saved = Some(current),
            Err(error) => log::warn!(
                "gpu-info: pipeline cache {} not written: {error}",
                self.file.display()
            ),
        }
    }
}

/// Open a device-local cache for pipelines built by the calling source file.
/// The default limit is 8 MiB per file. Source path changes can cause a cold start.
/// Mark forwarding helpers with `#[track_caller]` to partition by their callers.
///
/// Returns `None` without a cache directory, backend key or `PIPELINE_CACHE` support.
/// A process-wide map keyed by `wgpu::Device` would be unsafe here. In wgpu 30
/// independent instances can assign equal device IDs to unrelated devices.
#[track_caller]
pub fn pipeline_cache(
    device: &wgpu::Device,
    adapter: &wgpu::AdapterInfo,
) -> Option<Arc<DiskPipelineCache>> {
    let scope = Scope::caller(std::panic::Location::caller().file());
    open_in(device, adapter, &cache_dir()?, scope, DEFAULT_MAX_BYTES).map(Arc::new)
}

/// Open a cache shared on disk by one logical shader family, e.g. `"renderer/pathtrace"`.
/// Choose a stable application-qualified name, never a frame ID or arbitrary user input.
/// Use the same limit for all writers. A zero limit disables caching.
///
/// `max_bytes` limits the seed read and file published, not the driver's live memory.
/// An oversized snapshot leaves the previous file intact. wgpu must still serialize
/// the live cache to discover its size, so save off the input path.
pub fn pipeline_cache_for(
    device: &wgpu::Device,
    adapter: &wgpu::AdapterInfo,
    scope: &str,
    max_bytes: usize,
) -> Option<Arc<DiskPipelineCache>> {
    if scope.is_empty() {
        return None;
    }
    open_in(
        device,
        adapter,
        &cache_dir()?,
        Scope::Named(scope),
        max_bytes,
    )
    .map(Arc::new)
}

/// Build one compute pipeline, persisting the caller's automatic cache.
/// A descriptor with its own cache goes directly to wgpu. Its owner controls when to save.
#[track_caller]
pub fn create_compute_pipeline(
    device: &wgpu::Device,
    adapter: &wgpu::AdapterInfo,
    desc: &wgpu::ComputePipelineDescriptor<'_>,
) -> wgpu::ComputePipeline {
    if desc.cache.is_some() {
        return device.create_compute_pipeline(desc);
    }
    let cache = pipeline_cache(device, adapter);
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        cache: cache.as_deref().map(DiskPipelineCache::cache),
        ..desc.clone()
    });
    if let Some(cache) = cache {
        cache.save();
    }
    pipeline
}

fn read_seed(file: &Path, max_bytes: usize) -> Option<Vec<u8>> {
    // Inspect the opened handle so a concurrent rename cannot swap in a larger seed.
    let input = std::fs::File::open(file).ok()?;
    let len = input.metadata().ok()?.len();
    if len == 0 || len > max_bytes as u64 {
        return None;
    }
    let mut data = Vec::new();
    data.try_reserve_exact(len as usize).ok()?;
    input.take(len).read_to_end(&mut data).ok()?;
    (data.len() == len as usize).then_some(data)
}

fn open_in(
    device: &wgpu::Device,
    adapter: &wgpu::AdapterInfo,
    dir: &Path,
    scope: Scope<'_>,
    max_bytes: usize,
) -> Option<DiskPipelineCache> {
    if max_bytes == 0 || !device.features().contains(wgpu::Features::PIPELINE_CACHE) {
        return None;
    }
    let key = wgpu::util::pipeline_cache_key(adapter)?;
    let file = scope.path(dir, &key);
    let data = read_seed(&file, max_bytes);
    // SAFETY: `data` is what `PipelineCache::get_data` of a device of this adapter key wrote (`save`), the only
    // contents this crate puts in that file; wgpu and the driver reject data of another wgpu version, adapter or
    // driver (`fallback: true` then starts empty), which is the documented contract of `create_pipeline_cache`.
    let cache = unsafe {
        device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor {
            label: Some("gpu-info disk pipeline cache"),
            data: data.as_deref(),
            fallback: true,
        })
    };
    Some(DiskPipelineCache {
        cache,
        file,
        max_bytes,
        saved: Mutex::new(data.as_deref().map(fingerprint)),
    })
}

/// The user's cache directory: `%LOCALAPPDATA%` on Windows, `~/Library/Caches` on macOS, `$XDG_CACHE_HOME` or
/// `~/.cache` elsewhere.
fn cache_dir() -> Option<PathBuf> {
    let var = |name: &str| std::env::var_os(name).filter(|value| !value.is_empty());
    if cfg!(windows) {
        var("LOCALAPPDATA").map(PathBuf::from)
    } else if cfg!(target_os = "macos") {
        var("HOME").map(|home| PathBuf::from(home).join("Library").join("Caches"))
    } else {
        var("XDG_CACHE_HOME")
            .map(PathBuf::from)
            .or_else(|| var("HOME").map(|home| PathBuf::from(home).join(".cache")))
    }
}

fn hash(data: &(impl std::hash::Hash + ?Sized)) -> u64 {
    use std::hash::{DefaultHasher, Hasher};
    let mut hasher = DefaultHasher::new();
    data.hash(&mut hasher);
    hasher.finish()
}

fn fingerprint(data: &[u8]) -> (usize, u64) {
    (data.len(), hash(data))
}

fn write_atomically(file: &Path, data: &[u8]) -> std::io::Result<()> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    if let Some(dir) = file.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let temp = file.with_extension(format!("{}.{seq}.tmp", std::process::id()));
    let mut output = std::fs::File::create_new(&temp)?;
    let written = output.write_all(data);
    drop(output);
    let result = written.and_then(|()| std::fs::rename(&temp, file));
    if result.is_err() {
        let _ = std::fs::remove_file(temp);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_cache(
        device: &wgpu::Device,
        info: &wgpu::AdapterInfo,
        dir: &Path,
    ) -> Option<DiskPipelineCache> {
        open_in(device, info, dir, Scope::caller(file!()), DEFAULT_MAX_BYTES)
    }

    #[test]
    fn cache_files_isolate_programs_sources_and_adapters() {
        let root = Path::new("tmp");
        let path =
            |app: &str, file: &str, key: &str| Scope::Source(OsStr::new(app), file).path(root, key);
        let first = path("viewer", "src/main.rs", "a");
        assert_eq!(first, path("viewer", "src/main.rs", "a"));
        assert_ne!(first, path("editor", "src/main.rs", "a"));
        assert_ne!(first, path("viewer", "src/flow.rs", "a"));
        assert_ne!(first, path("viewer", "src/main.rs", "b"));
        let explicit = Scope::Named("../../src/main.rs").path(root, "a");
        assert_ne!(first, explicit);
        assert_eq!(first.parent(), explicit.parent());
    }

    #[test]
    fn seed_limit_and_failed_publish_leave_no_partial_files() {
        let root = std::env::temp_dir().join(format!("gpu-info-seed-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let file = root.join("seed");
        write_atomically(&file, b"abcd").unwrap();
        assert_eq!(read_seed(&file, 4).unwrap(), b"abcd");
        assert!(read_seed(&file, 3).is_none());
        assert!(read_seed(&file, 0).is_none());
        let occupied = root.join("occupied");
        std::fs::create_dir(&occupied).unwrap();
        assert!(write_atomically(&occupied, b"changed").is_err());
        assert_eq!(std::fs::read_dir(&root).unwrap().count(), 2);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    #[ignore = "requires a Vulkan adapter with pipeline caching"]
    fn named_cache_budget_preserves_the_last_snapshot() {
        let gpu = crate::compute_device().expect("compute device");
        let info = gpu.adapter.get_info();
        let dir = std::env::temp_dir().join(format!("gpu-info-scope-{}", std::process::id()));
        let open = |name, limit| open_in(&gpu.device, &info, &dir, Scope::Named(name), limit);
        assert!(open("heavy", 0).is_none());
        let heavy = open("heavy", DEFAULT_MAX_BYTES).unwrap();
        heavy.save();
        let bytes = std::fs::read(heavy.path()).unwrap();
        assert!(bytes.len() > 1);
        let reopened = open("heavy", bytes.len()).unwrap();
        assert_eq!(*reopened.saved.lock().unwrap(), Some(fingerprint(&bytes)));
        let tiny = open("heavy", 1).unwrap();
        assert!(tiny.saved.lock().unwrap().is_none());
        tiny.save();
        assert!(tiny.saved.lock().unwrap().is_none());
        assert!(std::fs::read(tiny.path()).unwrap() == bytes);
        let separate = open("preview", DEFAULT_MAX_BYTES).unwrap();
        assert!(!separate.path().exists());
        assert!(separate.saved.lock().unwrap().is_none());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn fingerprint_detects_equal_size_replacements_and_shrinkage() {
        assert_eq!(fingerprint(b"same"), fingerprint(b"same"));
        assert_ne!(fingerprint(b"old!"), fingerprint(b"new!"));
        assert_ne!(fingerprint(b"larger rejected seed"), fingerprint(b"new"));
    }

    #[test]
    #[ignore = "requires a Vulkan adapter with pipeline caching"]
    fn legacy_adapter_blob_is_neither_imported_nor_overwritten() {
        let gpu = crate::compute_device().expect("compute device");
        let info = gpu.adapter.get_info();
        let dir = std::env::temp_dir().join(format!("gpu-info-legacy-{}", std::process::id()));
        let legacy = dir
            .join("gpu-info/wgpu-pipelines")
            .join(wgpu::util::pipeline_cache_key(&info).unwrap());
        std::fs::create_dir_all(legacy.parent().unwrap()).unwrap();
        let seed = test_cache(&gpu.device, &info, &dir).unwrap();
        let bytes = seed.cache().get_data().unwrap();
        std::fs::write(&legacy, &bytes).unwrap();
        let cache = test_cache(&gpu.device, &info, &dir).unwrap();
        assert_ne!(cache.file, legacy);
        assert!(cache.saved.lock().unwrap().is_none());
        cache.save();
        assert!(cache.file.is_file());
        assert!(std::fs::read(&legacy).unwrap() == bytes);
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// wgpu rejects the outer header before passing bytes to the driver. A larger
    /// rejected seed must be replaced by the actual fresh cache, even without growth.
    #[test]
    #[ignore = "requires a Vulkan adapter with pipeline caching"]
    fn rejected_large_seed_is_replaced() {
        let gpu = crate::compute_device().expect("compute device");
        let info = gpu.adapter.get_info();
        let dir =
            std::env::temp_dir().join(format!("gpu-info-rejected-pcache-{}", std::process::id()));
        let first = test_cache(&gpu.device, &info, &dir).expect("Vulkan cache");
        first.save();
        let mut rejected = std::fs::read(&first.file).expect("fresh cache persisted");
        rejected[0] ^= 0xff; // Invalid wgpu magic: never sent to Vulkan.
        rejected.resize(rejected.len() + 1024 * 1024, 0);
        std::fs::write(&first.file, &rejected).unwrap();
        let fresh = test_cache(&gpu.device, &info, &dir).expect("fallback opens");
        let actual = fresh.cache().get_data().unwrap();
        assert!(actual.len() < rejected.len());
        fresh.save();
        assert!(
            std::fs::read(&fresh.file).unwrap() == actual,
            "Rejected seed was not replaced by the live cache"
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// A pipeline compiled through the cache is saved, and a cache reopened from the file starts with that data
    /// (what a later process gets); a second save of an unchanged cache writes nothing.
    #[test]
    #[ignore = "requires a Vulkan adapter with pipeline caching"]
    fn a_saved_cache_seeds_the_next_one() {
        let gpu = crate::compute_device().expect("compute device");
        let info = gpu.adapter.get_info();
        let dir = std::env::temp_dir().join(format!("gpu-info-pcache-{}", std::process::id()));
        let cache = test_cache(&gpu.device, &info, &dir).expect("a Vulkan device keeps a cache");
        let module = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: None,
                source: wgpu::ShaderSource::Wgsl(
                    "@group(0) @binding(0) var<storage, read_write> v: array<f32>;
                 @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) i: vec3<u32>) {
                     v[i.x] = sqrt(v[i.x]) * 2.0 + 1.0;
                 }"
                    .into(),
                ),
            });
        let _pipeline = create_compute_pipeline(
            &gpu.device,
            &info,
            &wgpu::ComputePipelineDescriptor {
                label: None,
                layout: None,
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: Some(cache.cache()),
            },
        );
        assert!(!cache.path().exists(), "the caller owns publication");
        cache.save();
        let written = std::fs::read(&cache.file).expect("the cache file");
        assert!(!written.is_empty());
        let modified = std::fs::metadata(&cache.file).unwrap().modified().unwrap();
        cache.save();
        assert_eq!(
            std::fs::metadata(&cache.file).unwrap().modified().unwrap(),
            modified
        );
        let reopened = test_cache(&gpu.device, &info, &dir).expect("reopen");
        assert_eq!(*reopened.saved.lock().unwrap(), Some(fingerprint(&written)));
        assert!(
            reopened
                .cache()
                .get_data()
                .is_some_and(|data| !data.is_empty())
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Regression test for cross-`wgpu::Instance` `DeviceId(0, 1)` collision:
    /// two independent `wgpu::Instance`s both assign `DeviceId(0, 1)` to their first `wgpu::Device`,
    /// so `device_a == device_b` is `true` in `wgpu` 30. Calling `create_compute_pipeline` on both
    /// must never reuse `Instance A`'s `PipelineCacheId(0, 1)` on `Instance B`.
    #[test]
    fn two_wgpu_instances_do_not_collide_on_pipeline_cache_id() {
        let make_device = || -> Option<(wgpu::Device, wgpu::AdapterInfo)> {
            let instance = wgpu::Instance::default();
            let adapter =
                pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    ..Default::default()
                }))
                .ok()?;
            let info = adapter.get_info();
            let mut required_features = wgpu::Features::empty();
            if adapter.features().contains(wgpu::Features::PIPELINE_CACHE) {
                required_features |= wgpu::Features::PIPELINE_CACHE;
            }
            let (device, _queue) =
                pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                    label: Some("test-multi-instance-pcache"),
                    required_features,
                    ..Default::default()
                }))
                .ok()?;
            Some((device, info))
        };

        let Some((dev_a, info_a)) = make_device() else {
            return;
        };
        let Some((dev_b, info_b)) = make_device() else {
            return;
        };

        let wgsl = "@group(0) @binding(0) var<storage, read_write> v: array<f32>;
            @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) i: vec3<u32>) {
                v[i.x] = v[i.x] + 1.0;
            }";

        for (dev, info) in [(&dev_a, &info_a), (&dev_b, &info_b)] {
            let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: None,
                source: wgpu::ShaderSource::Wgsl(wgsl.into()),
            });
            let _pipeline = create_compute_pipeline(
                dev,
                info,
                &wgpu::ComputePipelineDescriptor {
                    label: None,
                    layout: None,
                    module: &module,
                    entry_point: Some("main"),
                    compilation_options: Default::default(),
                    cache: None,
                },
            );
        }
    }
}
