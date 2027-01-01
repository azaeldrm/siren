// SPDX-License-Identifier: MIT

//! Thread-local error detail buffer backing `siren_last_error()`.

use std::cell::RefCell;
use std::ffi::{CString, c_char};
use std::panic::{AssertUnwindSafe, catch_unwind};

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

fn sanitize_to_cstring(msg: &str) -> CString {
    if msg.is_empty() {
        return CString::default();
    }
    if msg.contains('\0') {
        CString::new(msg.replace('\0', " ")).unwrap_or_default()
    } else {
        CString::new(msg).unwrap_or_default()
    }
}

/// Clears the current thread's last error detail.
pub fn clear_last_error() {
    LAST_ERROR.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            *guard = CString::default();
        }
    });
}

/// Replaces the current thread's last error detail with `msg`.
///
/// Embedded NUL bytes are replaced with spaces.
pub fn set_last_error(msg: &str) {
    let cstr = sanitize_to_cstring(msg);
    LAST_ERROR.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            *guard = cstr;
        }
    });
}

/// Returns a pointer to the current thread's last error detail.
///
/// The returned pointer is always non-null and NUL-terminated UTF-8, and stays
/// valid until the calling thread invokes another `siren_*` function.
pub fn last_error_ptr() -> *const c_char {
    LAST_ERROR.with(|cell| cell.borrow().as_ptr())
}

/// Return the detail string for the calling thread's last failed `siren_*` call.
///
/// Never returns null and must never be freed by the caller. Valid until the
/// calling thread's next `siren_*` call.
///
/// # Safety
/// Always safe to call. Callers must copy the string before making another
/// `siren_*` call on the same thread.
// SAFETY: Exported C ABI symbol matching `include/siren.h`.
#[unsafe(no_mangle)]
// SAFETY: Returns a non-null NUL-terminated pointer backed by thread-local `CString`.
pub unsafe extern "C" fn siren_last_error() -> *const c_char {
    catch_unwind(AssertUnwindSafe(last_error_ptr)).unwrap_or_else(|_| c"".as_ptr())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CStr;

    #[test]
    fn last_error_is_thread_local_never_null_and_sanitizes_nuls() {
        clear_last_error();
        let p = last_error_ptr();
        assert!(!p.is_null());
        // SAFETY: `last_error_ptr` returns a valid NUL-terminated string.
        assert_eq!(unsafe { CStr::from_ptr(p) }.to_str().unwrap(), "");

        set_last_error("main-thread-err");
        // SAFETY: `last_error_ptr` returns a valid NUL-terminated string.
        assert_eq!(
            unsafe { CStr::from_ptr(last_error_ptr()) }
                .to_str()
                .unwrap(),
            "main-thread-err"
        );

        let worker = std::thread::spawn(|| {
            // SAFETY: Fresh thread starts empty.
            assert_eq!(
                unsafe { CStr::from_ptr(last_error_ptr()) }
                    .to_str()
                    .unwrap(),
                ""
            );
            set_last_error("worker\0err");
            // SAFETY: `last_error_ptr` returns a valid NUL-terminated string.
            unsafe { CStr::from_ptr(last_error_ptr()) }
                .to_str()
                .unwrap()
                .to_string()
        })
        .join()
        .unwrap();
        assert_eq!(worker, "worker err");

        // Main thread's value was unaffected by worker thread.
        // SAFETY: `last_error_ptr` returns a valid NUL-terminated string.
        assert_eq!(
            unsafe { CStr::from_ptr(last_error_ptr()) }
                .to_str()
                .unwrap(),
            "main-thread-err"
        );
    }
}
