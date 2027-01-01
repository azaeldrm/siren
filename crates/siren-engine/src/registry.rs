// SPDX-License-Identifier: MIT

//! Single family registration list for the siren engine.
//!
//! This is the only file in `siren-engine` permitted to reference concrete model
//! families. Real families register here behind their Cargo features; test-only
//! families are gated behind `#[cfg(any(test, feature = "test-family"))]`.

use std::sync::Arc;
#[cfg(any(test, feature = "test-family"))]
use std::sync::Mutex;

use siren_core::family::Family;

#[cfg(any(test, feature = "test-family"))]
struct TestRegistration {
    token: u64,
    family: Arc<dyn Family>,
}

#[cfg(any(test, feature = "test-family"))]
static TEST_FAMILIES: Mutex<Vec<TestRegistration>> = Mutex::new(Vec::new());

#[cfg(any(test, feature = "test-family"))]
static NEXT_TOKEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// Returns compiled-in family implementations (one registration line per family).
#[allow(clippy::vec_init_then_push)]
fn builtin_families() -> Vec<Arc<dyn Family>> {
    #[allow(unused_mut)]
    let mut families: Vec<Arc<dyn Family>> = Vec::new();
    // Real families register here behind their Cargo features (one line each).
    #[cfg(feature = "kokoro")]
    families.push(siren_families::kokoro::family());
    #[cfg(feature = "phonon")]
    families.push(siren_families::phonon::family());
    #[cfg(feature = "soprano")]
    families.push(siren_families::soprano::family());
    #[cfg(any(test, feature = "test-family"))]
    families.push(crate::fake_family::fake_family());
    families
}

/// Looks up a registered family implementation by ID.
pub fn find_family(id: &str) -> Option<Arc<dyn Family>> {
    if id.is_empty() {
        return None;
    }

    #[cfg(any(test, feature = "test-family"))]
    {
        let guard = match TEST_FAMILIES.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        // Search newest test registration first so tests can override or add variants.
        if let Some(entry) = guard.iter().rev().find(|e| e.family.id() == id) {
            return Some(Arc::clone(&entry.family));
        }
    }

    builtin_families().into_iter().find(|f| f.id() == id)
}

/// Returns `true` if `id` is compiled into this build or registered for tests.
pub fn supports_family(id: &str) -> bool {
    if id.is_empty() {
        return false;
    }
    if siren_families::compiled_families().contains(&id) {
        return true;
    }
    find_family(id).is_some()
}

/// Returns all currently registered family implementations.
pub fn all_families() -> Vec<Arc<dyn Family>> {
    #[allow(unused_mut)]
    let mut out = builtin_families();
    #[cfg(any(test, feature = "test-family"))]
    {
        let guard = match TEST_FAMILIES.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        for entry in guard.iter() {
            if !out.iter().any(|f| f.id() == entry.family.id()) {
                out.push(Arc::clone(&entry.family));
            }
        }
    }
    out
}

/// RAII guard that unregisters a test-only family when dropped.
#[cfg(any(test, feature = "test-family"))]
pub struct ScopedTestFamily {
    token: u64,
}

#[cfg(any(test, feature = "test-family"))]
impl Drop for ScopedTestFamily {
    fn drop(&mut self) {
        let mut guard = match TEST_FAMILIES.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.retain(|e| e.token != self.token);
    }
}

/// Registers a test-only family implementation until the returned guard is dropped.
#[cfg(any(test, feature = "test-family"))]
pub fn register_test_family(family: Arc<dyn Family>) -> ScopedTestFamily {
    let token = NEXT_TOKEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let mut guard = match TEST_FAMILIES.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    guard.push(TestRegistration { token, family });
    ScopedTestFamily { token }
}
