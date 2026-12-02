//! Dedicated process-isolated integration test verifying `set_shared_device_caps(GRAPHICS_COMPUTE)`
//! before `shared_device()` initialization.

#![cfg(feature = "wgpu")]

use gpu_info::{SharedDeviceCaps, set_shared_device_caps, shared_device, shared_device_caps, wgpu};

#[test]
fn graphics_compute_profile_skips_custom_vk_and_locks_after_init() {
    assert_eq!(shared_device_caps(), SharedDeviceCaps::ALL);
    assert!(set_shared_device_caps(SharedDeviceCaps::GRAPHICS_COMPUTE));
    assert_eq!(shared_device_caps(), SharedDeviceCaps::GRAPHICS_COMPUTE);

    if let Some(gpu) = shared_device() {
        #[cfg(not(target_arch = "wasm32"))]
        assert!(
            gpu.vulkan.is_none(),
            "GRAPHICS_COMPUTE profile must bypass custom shared_vk device opening"
        );
        assert!(
            !gpu.device
                .features()
                .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY),
            "GRAPHICS_COMPUTE profile must not request EXPERIMENTAL_RAY_QUERY"
        );
    }

    // Once initialized, subsequent cap changes are rejected and the recorded profile stays stable.
    assert!(!set_shared_device_caps(SharedDeviceCaps::ALL));
    assert_eq!(shared_device_caps(), SharedDeviceCaps::GRAPHICS_COMPUTE);
}
