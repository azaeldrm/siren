// SPDX-License-Identifier: MIT

//! Cumulative process CPU time measurement across all threads.

/// Snapshot of cumulative process CPU time across all threads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProcessCpuTime {
    nanos: u128,
}

impl ProcessCpuTime {
    /// Captures the current cumulative process CPU time (`CLOCK_PROCESS_CPUTIME_ID`).
    ///
    /// Returns `None` on platforms without a supported process CPU clock or if
    /// the OS clock query fails.
    pub fn now() -> Option<Self> {
        query_process_cpu_nanos().map(|nanos| Self { nanos })
    }

    /// Returns elapsed process CPU time in milliseconds since this snapshot.
    ///
    /// Saturates at `0.0` if the clock cannot be queried or does not advance.
    pub fn elapsed_ms(self) -> f64 {
        Self::now()
            .map(|end| end.nanos.saturating_sub(self.nanos) as f64 / 1_000_000.0)
            .unwrap_or(0.0)
    }

    /// Returns elapsed process CPU time in nanoseconds since this snapshot.
    pub fn elapsed_nanos(self) -> u128 {
        Self::now()
            .map(|end| end.nanos.saturating_sub(self.nanos))
            .unwrap_or(0)
    }
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn query_process_cpu_nanos() -> Option<u128> {
    use std::ffi::{c_int, c_long};

    // Linux & Android (Bionic) define CLOCK_PROCESS_CPUTIME_ID == 2 in <linux/time.h>.
    const CLOCK_PROCESS_CPUTIME_ID: c_int = 2;

    #[repr(C)]
    struct Timespec {
        tv_sec: c_long,
        tv_nsec: c_long,
    }

    // SAFETY: `clock_gettime` is a standard POSIX/libc function present in libc.so on
    // Linux and Android with C signature `int clock_gettime(clockid_t, struct timespec *)`.
    unsafe extern "C" {
        fn clock_gettime(clk_id: c_int, tp: *mut Timespec) -> c_int;
    }

    let mut ts = Timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };

    // SAFETY: `&mut ts` is a valid, properly aligned, writable `Timespec` for the
    // duration of the call, and `CLOCK_PROCESS_CPUTIME_ID` is a valid clock ID.
    let rc = unsafe { clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &mut ts) };
    if rc != 0 || ts.tv_sec < 0 || ts.tv_nsec < 0 {
        return None;
    }

    let secs = u128::from(ts.tv_sec as u64);
    let nanos = u128::from(ts.tv_nsec as u64);
    secs.checked_mul(1_000_000_000)?.checked_add(nanos)
}

#[cfg(not(any(target_os = "linux", target_os = "android")))]
fn query_process_cpu_nanos() -> Option<u128> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::hint::black_box;

    #[test]
    fn process_cpu_time_advances_during_cpu_work() {
        let start = ProcessCpuTime::now().expect("Linux/Android clock_gettime must succeed");
        let mut acc: u64 = 1;
        for i in 1..200_000u64 {
            acc = acc.wrapping_mul(6364136223846793005).wrapping_add(i);
        }
        black_box(acc);
        let elapsed_ns = start.elapsed_nanos();
        let elapsed_ms = start.elapsed_ms();
        assert!(elapsed_ns > 0, "expected measurable CPU time, got 0 ns");
        assert!(elapsed_ms >= 0.0 && elapsed_ms.is_finite());
    }
}
