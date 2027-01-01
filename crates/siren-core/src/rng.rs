// SPDX-License-Identifier: MIT

//! Zero-dependency deterministic pseudo-random number generation helpers.

/// Deterministic SplitMix64 generator and stateless bit mixer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Creates a new SplitMix64 generator initialized with `seed`.
    #[inline]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Stateless SplitMix64 step: adds the Weyl increment to `x` and mixes bits.
    ///
    /// Returns the exact same value as `SplitMix64::new(x).next_u64()`.
    #[inline]
    pub const fn mix(x: u64) -> u64 {
        let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Advances state and returns the next 64-bit pseudo-random output.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Advances state and returns a 24-bit uniform float in `[0.0, 1.0)`.
    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
    }

    /// Advances state and returns a 53-bit uniform float in `[0.0, 1.0)`.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splitmix64_known_vectors_and_mix_equivalence() {
        let mut rng = SplitMix64::new(0);
        let v0 = rng.next_u64();
        assert_eq!(v0, 0xE220_A839_7B1D_CDAF);
        assert_eq!(v0, SplitMix64::mix(0));
        let v1 = rng.next_u64();
        assert_eq!(v1, 0x6E78_9E6A_A1B9_65F4);
        assert_eq!(v1, SplitMix64::mix(0x9E37_79B9_7F4A_7C15));

        let mut rng_f = SplitMix64::new(42);
        for _ in 0..64 {
            let f32_v = rng_f.next_f32();
            assert!((0.0..1.0).contains(&f32_v));
            let f64_v = rng_f.next_f64();
            assert!((0.0..1.0).contains(&f64_v));
        }
    }
}
