// SPDX-License-Identifier: MIT

//! Cheap, family-agnostic PCM output sanity check for non-CPU execution routes.
//!
//! Pure safe Rust, single-pass `O(N)`, zero allocations. Detects heavy clipping,
//! sustained full-scale rail-lock, exploded RMS, and dead/all-zero segments
//! before audio is delivered to the caller.

#![forbid(unsafe_code)]

use std::fmt;

/// Absolute amplitude threshold treated as clipped (`|s| >= 32766`, catching `±32766`, `±32767`, and `i16::MIN`).
pub const CLIP_THRESHOLD_ABS: u16 = 32_766;
/// Minimum sample count required before applying the clipped-fraction check.
pub const MIN_CLIP_RATIO_SAMPLES: usize = 1_024;
/// Maximum allowed fraction of clipped samples (`5%`).
pub const MAX_CLIP_FRAC: f64 = 0.05;
/// Maximum allowed consecutive clipped samples (sustained rail-lock).
pub const MAX_CLIP_RUN: usize = 64;
/// Minimum sample count required before applying the RMS check.
pub const MIN_RMS_SAMPLES: usize = 1_024;
/// Maximum allowed normalized RMS (`rms / 32768.0`).
pub const MAX_RMS_NORM: f64 = 0.55;
/// Minimum silent segment duration required before applying the dead-output check (`200 ms`).
pub const MIN_SILENCE_MS: usize = 200;
/// Default sample rate used by [`check_pcm_sanity`] when no explicit rate is provided (`24 kHz`).
pub const DEFAULT_SANITY_SAMPLE_RATE: i32 = 24_000;
/// Minimum segment sample count required before applying the dead-output check at 24 kHz (`200 ms`).
pub const MIN_SILENCE_SAMPLES: usize = min_silence_samples_for_rate(DEFAULT_SANITY_SAMPLE_RATE);
/// Minimum required peak absolute sample value for a finished segment (`< 4` is `< -78 dBFS`).
pub const MIN_NON_SILENCE_PEAK: u16 = 4;

/// Computes the minimum silent segment length (`200 ms`) in samples for `sample_rate`.
///
/// Falls back to 24 kHz (`4800` samples) if `sample_rate <= 0`.
#[inline]
pub const fn min_silence_samples_for_rate(sample_rate: i32) -> usize {
    if sample_rate <= 0 {
        return (DEFAULT_SANITY_SAMPLE_RATE as usize * MIN_SILENCE_MS) / 1_000;
    }
    let samples = (sample_rate as usize * MIN_SILENCE_MS) / 1_000;
    if samples == 0 { 1 } else { samples }
}

/// Summary statistics computed by a single pass over PCM samples.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PcmSanityStats {
    pub sample_count: usize,
    pub clipped_count: usize,
    pub clipped_frac: f64,
    pub max_clip_run: usize,
    pub peak_abs: u16,
    pub rms_norm: f64,
}

/// Reason a PCM buffer or segment failed the output sanity check.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PcmSanityFailure {
    HeavyClipping {
        clipped_count: usize,
        sample_count: usize,
        clipped_frac: f64,
    },
    SustainedRailLock {
        max_clip_run: usize,
    },
    ExplodedRms {
        rms_norm: f64,
        sample_count: usize,
    },
    DeadOutput {
        peak_abs: u16,
        sample_count: usize,
    },
}

impl fmt::Display for PcmSanityFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::HeavyClipping {
                clipped_count,
                sample_count,
                clipped_frac,
            } => write!(
                f,
                "heavy clipping ({clipped_count}/{sample_count} = {:.1}%)",
                clipped_frac * 100.0
            ),
            Self::SustainedRailLock { max_clip_run } => {
                write!(
                    f,
                    "sustained rail-lock ({max_clip_run} consecutive clipped)"
                )
            }
            Self::ExplodedRms {
                rms_norm,
                sample_count,
            } => write!(
                f,
                "exploded rms ({rms_norm:.3} over {sample_count} samples)"
            ),
            Self::DeadOutput {
                peak_abs,
                sample_count,
            } => write!(
                f,
                "dead output (peak_abs={peak_abs} over {sample_count} samples)"
            ),
        }
    }
}

#[inline]
fn scan_pcm(samples: &[i16], initial_clip_run: usize) -> (PcmSanityStats, usize, u64) {
    let mut clipped_count: usize = 0;
    let mut cur_clip_run: usize = initial_clip_run;
    let mut max_clip_run: usize = initial_clip_run;
    let mut peak_abs: u16 = 0;
    let mut sum_sq: u64 = 0;

    for &s in samples {
        let a = s.unsigned_abs();
        if a > peak_abs {
            peak_abs = a;
        }
        let af = u64::from(a);
        sum_sq = sum_sq.saturating_add(af * af);
        if a >= CLIP_THRESHOLD_ABS {
            clipped_count += 1;
            cur_clip_run += 1;
            if cur_clip_run > max_clip_run {
                max_clip_run = cur_clip_run;
            }
        } else {
            cur_clip_run = 0;
        }
    }

    let sample_count = samples.len();
    let (clipped_frac, rms_norm) = if sample_count == 0 {
        (0.0, 0.0)
    } else {
        let n = sample_count as f64;
        (
            (clipped_count as f64) / n,
            ((sum_sq as f64) / n).sqrt() / 32_768.0,
        )
    };

    let stats = PcmSanityStats {
        sample_count,
        clipped_count,
        clipped_frac,
        max_clip_run,
        peak_abs,
        rms_norm,
    };
    (stats, cur_clip_run, sum_sq)
}

#[inline]
fn validate_stats(
    stats: PcmSanityStats,
    check_silence: bool,
    min_silence_samples: usize,
) -> Result<(), PcmSanityFailure> {
    if stats.max_clip_run >= MAX_CLIP_RUN {
        return Err(PcmSanityFailure::SustainedRailLock {
            max_clip_run: stats.max_clip_run,
        });
    }
    if stats.sample_count >= MIN_CLIP_RATIO_SAMPLES && stats.clipped_frac > MAX_CLIP_FRAC {
        return Err(PcmSanityFailure::HeavyClipping {
            clipped_count: stats.clipped_count,
            sample_count: stats.sample_count,
            clipped_frac: stats.clipped_frac,
        });
    }
    if stats.sample_count >= MIN_RMS_SAMPLES && stats.rms_norm > MAX_RMS_NORM {
        return Err(PcmSanityFailure::ExplodedRms {
            rms_norm: stats.rms_norm,
            sample_count: stats.sample_count,
        });
    }
    if check_silence
        && stats.sample_count >= min_silence_samples
        && stats.peak_abs < MIN_NON_SILENCE_PEAK
    {
        return Err(PcmSanityFailure::DeadOutput {
            peak_abs: stats.peak_abs,
            sample_count: stats.sample_count,
        });
    }
    Ok(())
}

/// Checks a single PCM buffer at `sample_rate` Hz in one pass with zero allocations.
pub fn check_pcm_sanity_for_rate(
    samples: &[i16],
    sample_rate: i32,
    check_silence: bool,
) -> Result<PcmSanityStats, PcmSanityFailure> {
    let (stats, _end_run, _sum_sq) = scan_pcm(samples, 0);
    validate_stats(
        stats,
        check_silence,
        min_silence_samples_for_rate(sample_rate),
    )?;
    Ok(stats)
}

/// Checks a single PCM buffer in one pass with zero allocations (at [`DEFAULT_SANITY_SAMPLE_RATE`]).
pub fn check_pcm_sanity(
    samples: &[i16],
    check_silence: bool,
) -> Result<PcmSanityStats, PcmSanityFailure> {
    check_pcm_sanity_for_rate(samples, DEFAULT_SANITY_SAMPLE_RATE, check_silence)
}

/// Streaming per-segment sanity tracker that guards every chunk for clipping,
/// rail-lock, and exploded RMS, while checking dead silence only once the
/// segment finishes so quiet mid-sentence pauses never false-alarm.
#[derive(Debug, Clone, Copy)]
pub struct SegmentSanityTracker {
    min_silence_samples: usize,
    sample_count: usize,
    clipped_count: usize,
    cur_clip_run: usize,
    max_clip_run: usize,
    peak_abs: u16,
    sum_sq: u64,
}

impl SegmentSanityTracker {
    pub const fn new(sample_rate: i32) -> Self {
        Self {
            min_silence_samples: min_silence_samples_for_rate(sample_rate),
            sample_count: 0,
            clipped_count: 0,
            cur_clip_run: 0,
            max_clip_run: 0,
            peak_abs: 0,
            sum_sq: 0,
        }
    }

    /// Validates `samples` (and cross-chunk segment state when `is_done` is true).
    ///
    /// Only commits the chunk's statistics if validation passes, so a rejected
    /// chunk never pollutes state before retrying on another route.
    pub fn check_chunk(&mut self, samples: &[i16], is_done: bool) -> Result<(), PcmSanityFailure> {
        let (chunk_stats, end_run, chunk_sum_sq) = scan_pcm(samples, self.cur_clip_run);

        // Guard individual chunk immediately for rail-lock, heavy clipping, and exploded RMS.
        validate_stats(chunk_stats, false, self.min_silence_samples)?;

        let next_count = self.sample_count.saturating_add(chunk_stats.sample_count);
        let next_clipped = self.clipped_count.saturating_add(chunk_stats.clipped_count);
        let next_max_run = self.max_clip_run.max(chunk_stats.max_clip_run);
        let next_peak = self.peak_abs.max(chunk_stats.peak_abs);
        let next_sum_sq = self.sum_sq.saturating_add(chunk_sum_sq);

        let (cum_clipped_frac, cum_rms_norm) = if next_count == 0 {
            (0.0, 0.0)
        } else {
            let n = next_count as f64;
            (
                (next_clipped as f64) / n,
                ((next_sum_sq as f64) / n).sqrt() / 32_768.0,
            )
        };
        let cum_stats = PcmSanityStats {
            sample_count: next_count,
            clipped_count: next_clipped,
            clipped_frac: cum_clipped_frac,
            max_clip_run: next_max_run,
            peak_abs: next_peak,
            rms_norm: cum_rms_norm,
        };
        validate_stats(cum_stats, is_done, self.min_silence_samples)?;

        self.sample_count = next_count;
        self.clipped_count = next_clipped;
        self.cur_clip_run = end_run;
        self.max_clip_run = next_max_run;
        self.peak_abs = next_peak;
        self.sum_sq = next_sum_sq;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clean_speech_like_signal_passes() {
        let mut samples = Vec::with_capacity(24_000);
        for i in 0..24_000usize {
            let t = i as f64 / 24_000.0;
            let env = (0.25 + 0.75 * (std::f64::consts::TAU * 3.0 * t).sin().abs()).min(1.0);
            let s = (0.43 * env * (std::f64::consts::TAU * 180.0 * t).sin() * 32_767.0) as i16;
            samples.push(s);
        }
        let stats = check_pcm_sanity(&samples, true).expect("clean signal must pass");
        assert_eq!(stats.clipped_count, 0);
        assert_eq!(stats.max_clip_run, 0);
        assert!(stats.rms_norm > 0.04 && stats.rms_norm < 0.35);
    }

    #[test]
    fn detects_clipping_rail_lock_rms_and_silence() {
        // Heavy clipping (>5% non-consecutive).
        let mut heavy = vec![1_000i16; 2_000];
        for (i, s) in heavy.iter_mut().enumerate() {
            if i % 10 == 0 {
                *s = 32_767;
            }
        }
        assert!(matches!(
            check_pcm_sanity(&heavy, true),
            Err(PcmSanityFailure::HeavyClipping { .. })
        ));

        // Sustained rail-lock (64 consecutive i16::MIN).
        let mut lock = vec![0i16; 500];
        lock[100..164].fill(i16::MIN);
        assert!(matches!(
            check_pcm_sanity(&lock, false),
            Err(PcmSanityFailure::SustainedRailLock { max_clip_run: 64 })
        ));

        // Exploded RMS without clipping.
        let loud = vec![25_000i16; 1_024];
        assert!(matches!(
            check_pcm_sanity(&loud, true),
            Err(PcmSanityFailure::ExplodedRms { .. })
        ));

        // Dead output over 4800 samples.
        let dead = vec![2i16; MIN_SILENCE_SAMPLES];
        assert!(matches!(
            check_pcm_sanity(&dead, true),
            Err(PcmSanityFailure::DeadOutput { .. })
        ));
        assert!(check_pcm_sanity(&dead, false).is_ok());
    }

    #[test]
    fn streaming_tracker_allows_quiet_pause_chunk_and_catches_cross_chunk_lock() {
        let mut tr = SegmentSanityTracker::new(24_000);
        // Quiet pause chunk (< 4 peak, 4800 samples) is allowed before segment end.
        let pause = vec![0i16; MIN_SILENCE_SAMPLES];
        tr.check_chunk(&pause, false)
            .expect("mid-sentence pause ok");
        // Voiced chunk saves the segment.
        let voiced = vec![8_000i16; 2_400];
        tr.check_chunk(&voiced, true).expect("voiced end ok");

        // Dead segment fails on is_done.
        let mut tr_dead = SegmentSanityTracker::new(24_000);
        tr_dead.check_chunk(&vec![0i16; 2_400], false).unwrap();
        assert!(matches!(
            tr_dead.check_chunk(&vec![1i16; 2_400], true),
            Err(PcmSanityFailure::DeadOutput { .. })
        ));

        // Rail-lock split across two chunks (40 + 24 = 64).
        let mut tr_lock = SegmentSanityTracker::new(24_000);
        tr_lock.check_chunk(&[32_766i16; 40], false).unwrap();
        assert!(matches!(
            tr_lock.check_chunk(&[-32_766i16; 24], false),
            Err(PcmSanityFailure::SustainedRailLock { max_clip_run: 64 })
        ));
    }

    #[test]
    fn silence_threshold_scales_with_model_sample_rate() {
        assert_eq!(min_silence_samples_for_rate(16_000), 3_200);
        assert_eq!(min_silence_samples_for_rate(24_000), 4_800);
        assert_eq!(min_silence_samples_for_rate(32_000), 6_400);
        assert_eq!(min_silence_samples_for_rate(48_000), 9_600);
        assert_eq!(min_silence_samples_for_rate(0), 4_800);

        // 4800 silent samples is 200 ms at 24 kHz (fails) but only 150 ms at 32 kHz (passes).
        let silence_4800 = vec![0i16; 4_800];
        assert!(matches!(
            check_pcm_sanity_for_rate(&silence_4800, 24_000, true),
            Err(PcmSanityFailure::DeadOutput { .. })
        ));
        assert!(check_pcm_sanity_for_rate(&silence_4800, 32_000, true).is_ok());

        // 6400 silent samples is 200 ms at 32 kHz (fails).
        let silence_6400 = vec![0i16; 6_400];
        assert!(matches!(
            check_pcm_sanity_for_rate(&silence_6400, 32_000, true),
            Err(PcmSanityFailure::DeadOutput { .. })
        ));

        // Streaming tracker respects 32 kHz and 16 kHz thresholds.
        let mut tr32 = SegmentSanityTracker::new(32_000);
        assert!(tr32.check_chunk(&silence_4800, true).is_ok());
        let mut tr32_dead = SegmentSanityTracker::new(32_000);
        assert!(matches!(
            tr32_dead.check_chunk(&silence_6400, true),
            Err(PcmSanityFailure::DeadOutput { .. })
        ));

        let mut tr16_dead = SegmentSanityTracker::new(16_000);
        assert!(matches!(
            tr16_dead.check_chunk(&vec![0i16; 3_200], true),
            Err(PcmSanityFailure::DeadOutput { .. })
        ));
    }
}
