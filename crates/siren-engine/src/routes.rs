// SPDX-License-Identifier: MIT

//! Device capability detection and route support validation.

use std::path::Path;

use siren_core::family::{Phone, Route};

/// Detects the current device's non-GPU routes (`has_cpu`, `has_npu`, `npu_arch`),
/// forwarding an optional `dsp_lib_dir` to `siren_hexagon::probe_npu_arch`.
///
/// Does NOT load or probe the Vulkan driver (`has_gpu` is always `false`).
/// GPU availability is probed lazily by `Engine` only when `Route::Gpu` is forced
/// or reached as a non-skipped `Route::Auto` candidate.
pub fn detect_phone_with(dsp_lib_dir: Option<&Path>) -> Phone {
    match siren_hexagon::probe_npu_arch(dsp_lib_dir) {
        Some(arch) => Phone {
            has_cpu: true,
            has_gpu: false,
            has_npu: true,
            npu_arch: arch as i32,
        },
        None => Phone {
            has_cpu: true,
            has_gpu: false,
            has_npu: false,
            npu_arch: 0,
        },
    }
}

/// Probes Vulkan GPU compute availability via `siren_vulkan::probe_gpu`.
///
/// Call only when the GPU route is actually going to be attempted.
pub fn probe_gpu() -> bool {
    siren_vulkan::probe_gpu()
}

/// Detects the current device's compiled-in and runtime-available routes using
/// default library search paths.
pub fn detect_phone() -> Phone {
    detect_phone_with(None)
}

/// Checks whether concrete `route` is supported on `phone`.
///
/// Returns `Err(reason)` with a short human-readable reason (matching SPEC §4.5 / §5.1).
pub fn route_supported_on_phone(route: Route, phone: &Phone) -> Result<(), &'static str> {
    match route {
        Route::Cpu => {
            if phone.has_cpu {
                Ok(())
            } else {
                Err("unavailable")
            }
        }
        Route::Gpu => {
            if phone.has_gpu {
                Ok(())
            } else {
                Err("unavailable")
            }
        }
        Route::Npu => {
            if !phone.has_npu {
                Err("unavailable")
            } else if !u32::try_from(phone.npu_arch).is_ok_and(siren_hexagon::is_supported_dsp_arch)
            {
                Err("unsupported generation")
            } else {
                Ok(())
            }
        }
        Route::Auto => Err("invalid concrete route"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn route_support_checks_npu_generation_and_availability() {
        for &arch in siren_hexagon::SUPPORTED_ARCHES {
            let full = Phone {
                has_cpu: true,
                has_gpu: true,
                has_npu: true,
                npu_arch: arch as i32,
            };
            assert_eq!(route_supported_on_phone(Route::Cpu, &full), Ok(()));
            assert_eq!(route_supported_on_phone(Route::Gpu, &full), Ok(()));
            assert_eq!(route_supported_on_phone(Route::Npu, &full), Ok(()));
            assert!(route_supported_on_phone(Route::Auto, &full).is_err());
        }

        for unsupported_arch in [-1, 0, 68, 73, 79, 81] {
            let phone = Phone {
                has_cpu: true,
                has_gpu: false,
                has_npu: true,
                npu_arch: unsupported_arch,
            };
            assert_eq!(
                route_supported_on_phone(Route::Npu, &phone),
                Err("unsupported generation")
            );
            assert_eq!(
                route_supported_on_phone(Route::Gpu, &phone),
                Err("unavailable")
            );
        }

        let opens_before = siren_vulkan::library_open_count();
        let detected = detect_phone();
        assert!(!detected.has_gpu);
        assert_eq!(route_supported_on_phone(Route::Cpu, &detected), Ok(()));
        assert_eq!(
            route_supported_on_phone(Route::Npu, &detected),
            Err("unavailable")
        );

        let with_dir = detect_phone_with(Some(Path::new("/nonexistent/dsp/dir")));
        assert_eq!(with_dir, detected);
        assert_eq!(
            siren_vulkan::library_open_count(),
            opens_before,
            "detect_phone must not open the Vulkan driver"
        );
    }
}
