// Adapted from Roar (MIT)

use std::sync::atomic::{AtomicI64, Ordering};

/// Thread-safe job canceller.
///
/// Job numbers are caller-assigned and never 0; only the last cancelled job id
/// is remembered so a late cancel cannot affect the next job.
#[derive(Debug, Default)]
pub struct Canceller {
    cancelled_job: AtomicI64,
}

impl Canceller {
    pub const fn new() -> Self {
        Self {
            cancelled_job: AtomicI64::new(0),
        }
    }

    pub fn cancel(&self, job: i64) {
        if job != 0 {
            self.cancelled_job.store(job, Ordering::Release);
        }
    }

    pub fn is_cancelled(&self, job: i64) -> bool {
        job != 0 && self.cancelled_job.load(Ordering::Acquire) == job
    }
}

/// Optional cancel token passed into synthesis loops.
#[derive(Default, Clone, Copy)]
pub struct CancelCheck<'a> {
    canceller: Option<&'a Canceller>,
    job: i64,
}

impl<'a> CancelCheck<'a> {
    pub const fn none() -> Self {
        Self {
            canceller: None,
            job: 0,
        }
    }

    pub const fn new(canceller: Option<&'a Canceller>, job: i64) -> Self {
        Self { canceller, job }
    }

    #[inline]
    pub fn is_cancelled(&self) -> bool {
        match self.canceller {
            Some(c) => c.is_cancelled(self.job),
            None => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canceller_remembers_last_nonzero_job() {
        let c = Canceller::new();
        assert!(!c.is_cancelled(0));
        assert!(!c.is_cancelled(1));
        c.cancel(0);
        assert!(!c.is_cancelled(0));
        c.cancel(42);
        assert!(c.is_cancelled(42));
        assert!(!c.is_cancelled(41));
        c.cancel(43);
        assert!(!c.is_cancelled(42));
        assert!(c.is_cancelled(43));
    }

    #[test]
    fn cancel_check_reflects_canceller_state() {
        let c = Canceller::new();
        assert!(!CancelCheck::none().is_cancelled());
        let tok = CancelCheck::new(Some(&c), 7);
        assert!(!tok.is_cancelled());
        c.cancel(8);
        assert!(!tok.is_cancelled());
        c.cancel(7);
        assert!(tok.is_cancelled());
    }
}
