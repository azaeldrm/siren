use super::*;

fn direct_dft_complex(re_in: &[f32], im_in: &[f32], inverse: bool) -> (Vec<f32>, Vec<f32>) {
    let n = re_in.len();
    let mut re_out = vec![0.0f32; n];
    let mut im_out = vec![0.0f32; n];
    let sign = if inverse { 1.0 } else { -1.0 };
    let scale = if inverse { 1.0 / n as f64 } else { 1.0 };
    let step_base = sign * 2.0 * PI / n as f64;
    for k in 0..n {
        let mut ar = 0.0f64;
        let mut ai = 0.0f64;
        let step = step_base * k as f64;
        for j in 0..n {
            let (s, c) = (step * j as f64).sin_cos();
            let xr = re_in[j] as f64;
            let xi = im_in[j] as f64;
            ar += xr * c - xi * s;
            ai += xr * s + xi * c;
        }
        re_out[k] = (ar * scale) as f32;
        im_out[k] = (ai * scale) as f32;
    }
    (re_out, im_out)
}

fn make_signal(len: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..len)
        .map(|i| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let noise = ((s >> 40) as f32 / (1u64 << 24) as f32) * 0.4 - 0.2;
            let t = i as f32 / 24000.0;
            0.5 * (2.0 * std::f32::consts::PI * 440.0 * t).sin()
                + 0.25 * (2.0 * std::f32::consts::PI * 1320.0 * t).cos()
                + noise
        })
        .collect()
}

#[test]
fn stft_fft_complex_matches_direct_dft_and_roundtrips() {
    for &n in &[1usize, 2, 8, 12, 16, 20, 30, 37, 64, 256] {
        let re0 = make_signal(n, 0x1234 + n as u64);
        let im0 = make_signal(n, 0x5678 + n as u64);

        let (ref_re, ref_im) = direct_dft_complex(&re0, &im0, false);

        let mut plain_re = re0.clone();
        let mut plain_im = im0.clone();
        fft_complex_plain(&mut plain_re, &mut plain_im, false);

        let mut fast_re = re0.clone();
        let mut fast_im = im0.clone();
        fft_complex(&mut fast_re, &mut fast_im, false);

        for k in 0..n {
            assert!(
                (plain_re[k] - ref_re[k]).abs() < 1e-4,
                "n={n} k={k} plain_re={} ref_re={}",
                plain_re[k],
                ref_re[k]
            );
            assert!(
                (plain_im[k] - ref_im[k]).abs() < 1e-4,
                "n={n} k={k} plain_im={} ref_im={}",
                plain_im[k],
                ref_im[k]
            );
            assert!(
                (fast_re[k] - plain_re[k]).abs() < 1e-5,
                "n={n} k={k} fast_re={} plain_re={}",
                fast_re[k],
                plain_re[k]
            );
            assert!(
                (fast_im[k] - plain_im[k]).abs() < 1e-5,
                "n={n} k={k} fast_im={} plain_im={}",
                fast_im[k],
                plain_im[k]
            );
        }

        // Round-trip inverse.
        fft_complex_plain(&mut plain_re, &mut plain_im, true);
        fft_complex(&mut fast_re, &mut fast_im, true);
        for k in 0..n {
            assert!(
                (plain_re[k] - re0[k]).abs() < 1e-5,
                "n={n} k={k} rt plain_re={} orig={}",
                plain_re[k],
                re0[k]
            );
            assert!(
                (fast_re[k] - re0[k]).abs() < 1e-5,
                "n={n} k={k} rt fast_re={} orig={}",
                fast_re[k],
                re0[k]
            );
            assert!(
                (fast_im[k] - im0[k]).abs() < 1e-5,
                "n={n} k={k} rt fast_im={} orig={}",
                fast_im[k],
                im0[k]
            );
        }
    }
}

#[test]
fn stft_dft_idft_real_roundtrip() {
    for &n_fft in &[1usize, 2, 7, 16, 20, 37, 64] {
        let x = make_signal(n_fft, 0xCAFE + n_fft as u64);
        let n_bins = n_fft / 2 + 1;
        let mut re = vec![0.0f32; n_bins];
        let mut im = vec![0.0f32; n_bins];
        let mut out = vec![0.0f32; n_fft];
        dft_real_plain(&x, &mut re, &mut im);
        idft_real_plain(&re, &im, n_fft, &mut out);
        for i in 0..n_fft {
            assert!(
                (out[i] - x[i]).abs() < 1e-5,
                "n_fft={n_fft} i={i} out={} orig={}",
                out[i],
                x[i]
            );
        }
    }
}

#[test]
fn stft_roundtrip_multiple_configs() {
    for &(n_fft, hop) in &[(20usize, 5usize), (64, 16), (256, 64)] {
        let plan = StftPlan::new(n_fft, hop);
        for &len in &[600usize, 2000] {
            let x = make_signal(len, 0xBEEF + n_fft as u64 + len as u64);
            let spec_plain = plan.stft_mag_phase_plain(&x);
            let spec_fast = plan.stft_mag_phase(&x);
            assert_eq!(spec_plain.len(), spec_fast.len());
            let n_frames = len / hop + 1;
            let n_bins = plan.n_bins();
            assert_eq!(spec_plain.len(), n_frames * 2 * n_bins);

            let rt_plain = plan.istft_mag_phase_plain(&spec_plain, n_frames);
            let rt_fast = plan.istft_mag_phase(&spec_fast, n_frames);
            assert_eq!(rt_plain.len(), (n_frames - 1) * hop);
            assert_eq!(rt_fast.len(), rt_plain.len());

            for i in 0..rt_plain.len() {
                let err_p = (rt_plain[i] - x[i]).abs();
                let err_f = (rt_fast[i] - x[i]).abs();
                assert!(
                    err_p < 1e-4,
                    "n_fft={n_fft} len={len} i={i} rt_plain={} x={} err={err_p}",
                    rt_plain[i],
                    x[i]
                );
                assert!(
                    err_f < 1e-4,
                    "n_fft={n_fft} len={len} i={i} rt_fast={} x={} err={err_f}",
                    rt_fast[i],
                    x[i]
                );
            }
        }
    }
}

#[test]
fn stft_fast_vs_plain_tiny_odd_large() {
    for &(n_fft, hop) in &[(20usize, 5usize), (64, 16), (256, 64)] {
        let plan = StftPlan::new(n_fft, hop);
        let n_bins = plan.n_bins();
        for &len in &[1usize, 3, 25, 37, 600, 12000] {
            let x = make_signal(len, 0xABCD + len as u64 + n_fft as u64);
            let spec_p = plan.stft_mag_phase_plain(&x);
            let spec_f = plan.stft_mag_phase(&x);
            assert_eq!(spec_p.len(), spec_f.len());
            let n_frames = len / hop + 1;
            for fr in 0..n_frames {
                let row = fr * 2 * n_bins;
                for k in 0..n_bins {
                    let mag_err = (spec_p[row + k] - spec_f[row + k]).abs();
                    assert!(
                        mag_err < 1e-5,
                        "n_fft={n_fft} len={len} fr={fr} k={k} mag_p={} mag_f={} err={mag_err}",
                        spec_p[row + k],
                        spec_f[row + k]
                    );
                    // Phase is unstable near zero magnitude; compare only when meaningful.
                    if spec_p[row + k] > 1e-3 {
                        let mut d = (spec_p[row + n_bins + k] - spec_f[row + n_bins + k]).abs();
                        if d > std::f32::consts::PI {
                            d = 2.0 * std::f32::consts::PI - d;
                        }
                        assert!(
                            d < 1e-4,
                            "n_fft={n_fft} len={len} fr={fr} k={k} mag={} ph_err={d}",
                            spec_p[row + k]
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn stft_istft_logmag_sinphase_fast_vs_plain_and_par() {
    let pool = CpuPool::new(4);
    for &(n_fft, hop) in &[(20usize, 5usize), (64, 16), (256, 64)] {
        let plan = StftPlan::new(n_fft, hop);
        let n_bins = plan.n_bins();
        let n_frames = 37usize;
        let mut spec = make_signal(n_frames * 2 * n_bins, 0x7777 + n_fft as u64);
        // Keep log-mag in realistic finite range.
        for fr in 0..n_frames {
            for k in 0..n_bins {
                spec[fr * 2 * n_bins + k] *= 2.0;
            }
        }

        let out_p = plan.istft_logmag_sinphase_plain(&spec, n_frames);
        let out_f = plan.istft_logmag_sinphase(&spec, n_frames);
        let out_par = plan.istft_logmag_sinphase_par(&pool, &spec, n_frames);
        assert_eq!(out_p.len(), (n_frames - 1) * hop);
        assert_eq!(out_f.len(), out_p.len());
        assert_eq!(out_par.len(), out_p.len());

        for i in 0..out_p.len() {
            assert!(
                (out_f[i] - out_p[i]).abs() < 1e-5,
                "n_fft={n_fft} i={i} fast={} plain={}",
                out_f[i],
                out_p[i]
            );
            assert_eq!(
                out_par[i].to_bits(),
                out_f[i].to_bits(),
                "par mismatch at i={i}"
            );
        }

        // Also verify parallel STFT matches single-threaded fast STFT exactly.
        let sig = make_signal(600, 0x9999 + n_fft as u64);
        let stft_f = plan.stft_mag_phase(&sig);
        let stft_par = plan.stft_mag_phase_par(&pool, &sig);
        assert_eq!(stft_f.len(), stft_par.len());
        for i in 0..stft_f.len() {
            assert_eq!(stft_par[i].to_bits(), stft_f[i].to_bits());
        }
    }
}

#[test]
fn stft_empty_and_single_frame_safe() {
    let plan = StftPlan::new(20, 5);
    assert!(plan.stft_mag_phase_plain(&[]).is_empty());
    assert!(plan.stft_mag_phase(&[]).is_empty());
    assert!(plan.istft_mag_phase_plain(&[], 0).is_empty());
    assert!(plan.istft_mag_phase(&[], 0).is_empty());
    assert!(plan.istft_logmag_sinphase_plain(&[], 0).is_empty());
    assert!(plan.istft_logmag_sinphase(&[], 0).is_empty());
    let one_frame = vec![0.0f32; 2 * plan.n_bins()];
    assert!(plan.istft_mag_phase(&one_frame, 1).is_empty());
    assert!(plan.istft_logmag_sinphase(&one_frame, 1).is_empty());
}
