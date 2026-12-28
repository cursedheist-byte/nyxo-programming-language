//! WAV decode/encode, linear resampling, STFT and log-mel spectrogram
//! features.  Pure Rust, no external crates.
//!
//! * WAV: RIFF/WAVE PCM 8/16/24/32-bit and IEEE float 32/64-bit, any channel
//!   count; written output is 16-bit PCM.
//! * STFT: radix-2 FFT (power-of-two `n_fft`), optional window, no padding.
//! * Mel filterbank: HTK formula `mel = 2595 * log10(1 + hz / 700)`,
//!   `n_mels + 2` equally spaced points in mel between `fmin` and `fmax`,
//!   triangular filters over FFT bins.

use crate::{MediaError, Result};
use nyx_tensor::Tensor;

/// Upper bound on frames produced by [`Wav::resample_linear`] so that a tiny
/// WAV with an extreme sample rate cannot force an enormous allocation.
pub const MAX_RESAMPLE_FRAMES: usize = 100_000_000;

/// Interleaved float32 PCM waveform.
#[derive(Clone, Debug, PartialEq)]
pub struct Wav {
    pub sample_rate: u32,
    pub channels: u16,
    /// Interleaved samples in `[-1, 1]` (float inputs may exceed this range).
    pub samples: Vec<f32>,
}

impl Wav {
    pub fn frames(&self) -> usize {
        if self.channels == 0 {
            0
        } else {
            self.samples.len() / self.channels as usize
        }
    }

    pub fn duration_secs(&self) -> f64 {
        if self.sample_rate == 0 {
            0.0
        } else {
            self.frames() as f64 / self.sample_rate as f64
        }
    }

    pub fn decode(bytes: &[u8]) -> Result<Wav> {
        decode_wav_impl(bytes)
    }

    pub fn decode_file(path: impl AsRef<std::path::Path>) -> Result<Wav> {
        let bytes = std::fs::read(path.as_ref()).map_err(|e| {
            MediaError::Io(format!("cannot read '{}': {}", path.as_ref().display(), e))
        })?;
        Wav::decode(&bytes)
    }

    /// Encode as 16-bit PCM WAV.  Samples are scaled by 32768, rounded to the
    /// nearest integer and clamped to `[-32768, 32767]` (so decoding a 16-bit
    /// WAV and re-encoding it is bit-exact).
    pub fn encode_pcm16(&self) -> Vec<u8> {
        let channels = self.channels.max(1);
        let bytes_per_sample = 2u16;
        let data_len = self.samples.len() * 2;
        let mut out = Vec::with_capacity(44 + data_len);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&((36 + data_len) as u32).to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes()); // PCM
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&self.sample_rate.to_le_bytes());
        // Header fields are 32/16-bit: saturate rather than overflow on
        // unusual sample rates or channel counts decoded from untrusted input.
        let byte_rate = self
            .sample_rate
            .saturating_mul(channels as u32)
            .saturating_mul(bytes_per_sample as u32);
        out.extend_from_slice(&byte_rate.to_le_bytes());
        out.extend_from_slice(&channels.saturating_mul(bytes_per_sample).to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&(data_len as u32).to_le_bytes());
        for &s in &self.samples {
            let v = if s.is_nan() {
                0.0
            } else {
                (s * 32768.0).round().clamp(-32768.0, 32767.0)
            };
            out.extend_from_slice(&(v as i16).to_le_bytes());
        }
        out
    }

    /// Average all channels into a mono signal.
    pub fn to_mono(&self) -> Vec<f32> {
        if self.channels <= 1 {
            return self.samples.clone();
        }
        let c = self.channels as usize;
        let frames = self.frames();
        let mut out = vec![0f32; frames];
        for f in 0..frames {
            let mut s = 0f32;
            for ch in 0..c {
                s += self.samples[f * c + ch];
            }
            out[f] = s / c as f32;
        }
        out
    }

    /// Linear-interpolation resample to `target_rate` (output frame count
    /// `round(frames * target / source)`; sample positions `i * source / target`).
    pub fn resample_linear(&self, target_rate: u32) -> Result<Wav> {
        if target_rate == 0 || self.sample_rate == 0 {
            return Err(MediaError::Format(
                "sample rates must be positive".to_string(),
            ));
        }
        if target_rate == self.sample_rate {
            return Ok(self.clone());
        }
        let c = self.channels.max(1) as usize;
        let frames = self.frames();
        if frames == 0 {
            return Ok(Wav {
                sample_rate: target_rate,
                channels: self.channels,
                samples: Vec::new(),
            });
        }
        let out_frames_f = (frames as f64) * target_rate as f64 / self.sample_rate as f64;
        if !out_frames_f.is_finite() || out_frames_f >= usize::MAX as f64 {
            return Err(MediaError::Format(
                "resampled output length is out of range".to_string(),
            ));
        }
        let out_frames = (out_frames_f.round() as usize).max(1);
        if out_frames > MAX_RESAMPLE_FRAMES {
            return Err(MediaError::Format(format!(
                "resampled output of {} frames exceeds the limit of {}",
                out_frames, MAX_RESAMPLE_FRAMES
            )));
        }
        let total = out_frames.checked_mul(c).ok_or_else(|| {
            MediaError::Format("resampled output size overflows address space".to_string())
        })?;
        let mut out: Vec<f32> = Vec::new();
        out.try_reserve_exact(total).map_err(|_| {
            MediaError::Format(format!(
                "resampled output of {} frames is too large",
                out_frames
            ))
        })?;
        out.resize(total, 0f32);
        let ratio = self.sample_rate as f64 / target_rate as f64;
        for i in 0..out_frames {
            let pos = i as f64 * ratio;
            let i0 = (pos.floor() as usize).min(frames - 1);
            let i1 = (i0 + 1).min(frames - 1);
            let frac = (pos - i0 as f64) as f32;
            for ch in 0..c {
                let a = self.samples[i0 * c + ch];
                let b = self.samples[i1 * c + ch];
                out[i * c + ch] = a * (1.0 - frac) + b * frac;
            }
        }
        Ok(Wav {
            sample_rate: target_rate,
            channels: self.channels,
            samples: out,
        })
    }
}

fn decode_wav_impl(bytes: &[u8]) -> Result<Wav> {
    if bytes.len() < 12 || &bytes[..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(MediaError::Format("not a RIFF/WAVE file".to_string()));
    }
    let mut pos = 12usize;
    let mut fmt: Option<(u16, u16, u32, u16, u16)> = None; // tag, channels, rate, block_align, bits
    let mut data: Option<&[u8]> = None;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        let body_start = pos + 8;
        let body_end = body_start
            .checked_add(size)
            .ok_or_else(|| MediaError::Format("WAV chunk size overflow".to_string()))?;
        if body_end > bytes.len() {
            return Err(MediaError::Format(format!(
                "WAV chunk '{}' is truncated",
                String::from_utf8_lossy(id)
            )));
        }
        match id {
            b"fmt " => {
                if size < 16 {
                    return Err(MediaError::Format("WAV fmt chunk is too short".to_string()));
                }
                let b = &bytes[body_start..body_end];
                let mut tag = u16::from_le_bytes([b[0], b[1]]);
                let channels = u16::from_le_bytes([b[2], b[3]]);
                let rate = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
                let block_align = u16::from_le_bytes([b[12], b[13]]);
                let bits = u16::from_le_bytes([b[14], b[15]]);
                if tag == 0xFFFE {
                    if size < 40 {
                        return Err(MediaError::Format(
                            "WAVE_FORMAT_EXTENSIBLE fmt chunk is too short".to_string(),
                        ));
                    }
                    let valid_bits = u16::from_le_bytes([b[18], b[19]]);
                    if valid_bits != 0 && valid_bits != bits {
                        return Err(MediaError::Unsupported(format!(
                            "WAVE_FORMAT_EXTENSIBLE with {} valid bits in {}-bit container is not supported",
                            valid_bits, bits
                        )));
                    }
                    tag = u16::from_le_bytes([b[24], b[25]]);
                    let guid_tail = &b[26..40];
                    const KSDATAFORMAT_SUBTYPE_TAIL: [u8; 14] = [
                        0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38,
                        0x9b, 0x71,
                    ];
                    if guid_tail != KSDATAFORMAT_SUBTYPE_TAIL {
                        return Err(MediaError::Unsupported(
                            "WAVE_FORMAT_EXTENSIBLE subformat GUID is not PCM/IEEE float"
                                .to_string(),
                        ));
                    }
                }
                fmt = Some((tag, channels, rate, block_align, bits));
            }
            b"data" => {
                data = Some(&bytes[body_start..body_end]);
                break;
            }
            _ => {}
        }
        // Chunks are word-aligned.
        pos = body_end + (size & 1);
    }
    let (tag, channels, rate, block_align, bits) =
        fmt.ok_or_else(|| MediaError::Format("WAV has no fmt chunk".to_string()))?;
    let data = data.ok_or_else(|| MediaError::Format("WAV has no data chunk".to_string()))?;
    if channels == 0 {
        return Err(MediaError::Format("WAV has zero channels".to_string()));
    }
    if rate == 0 {
        return Err(MediaError::Format("WAV has zero sample rate".to_string()));
    }
    let bytes_ps = match (tag, bits) {
        (1, 8) | (1, 16) | (1, 24) | (1, 32) => (bits / 8) as usize,
        (3, 32) | (3, 64) => (bits / 8) as usize,
        (1, other) => {
            return Err(MediaError::Unsupported(format!(
                "PCM WAV bit depth {} is not supported",
                other
            )))
        }
        (3, other) => {
            return Err(MediaError::Unsupported(format!(
                "IEEE float WAV bit depth {} is not supported",
                other
            )))
        }
        (other, _) => {
            return Err(MediaError::Unsupported(format!(
                "WAV format tag {} is not supported (PCM=1, IEEE float=3)",
                other
            )))
        }
    };
    let frame_bytes = bytes_ps * channels as usize;
    if block_align != 0 && block_align as usize != frame_bytes {
        return Err(MediaError::Format(format!(
            "WAV block align {} does not match {} channels x {} bytes",
            block_align, channels, bytes_ps
        )));
    }
    if data.len() % frame_bytes != 0 {
        return Err(MediaError::Format(
            "WAV data size is not a whole number of frames".to_string(),
        ));
    }
    let n = data.len() / bytes_ps;
    let mut samples = Vec::with_capacity(n);
    for i in 0..n {
        let b = &data[i * bytes_ps..(i + 1) * bytes_ps];
        let v = match (tag, bits) {
            (1, 8) => (b[0] as f32 - 128.0) / 128.0,
            (1, 16) => i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0,
            (1, 24) => {
                let raw = (b[0] as i32) | ((b[1] as i32) << 8) | ((b[2] as i8 as i32) << 16);
                raw as f32 / 8_388_608.0
            }
            (1, 32) => i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32 / 2_147_483_648.0,
            (3, 32) => f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            (3, 64) => {
                let d = f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
                d as f32
            }
            _ => unreachable!(),
        };
        samples.push(v);
    }
    Ok(Wav {
        sample_rate: rate,
        channels,
        samples,
    })
}

// ---------------------------------------------------------------------------
// FFT / STFT / mel
// ---------------------------------------------------------------------------

/// Iterative radix-2 Cooley-Tukey FFT (in place). `re.len() == im.len()` must
/// be a power of two.
pub fn fft(re: &mut [f32], im: &mut [f32]) -> Result<()> {
    let n = re.len();
    if n != im.len() || n < 2 || !n.is_power_of_two() {
        return Err(MediaError::Format(
            "FFT length must be a power of two and equal for real/imaginary parts".to_string(),
        ));
    }
    // Bit-reversal permutation.
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2usize;
    while len <= n {
        let angle = -2.0 * std::f32::consts::PI / len as f32;
        let (wlen_sin, wlen_cos) = angle.sin_cos();
        let half = len / 2;
        let mut i = 0usize;
        while i < n {
            let mut wr = 1.0f32;
            let mut wi = 0.0f32;
            for k in 0..half {
                let ur = re[i + k];
                let ui = im[i + k];
                let vr = re[i + k + half] * wr - im[i + k + half] * wi;
                let vi = re[i + k + half] * wi + im[i + k + half] * wr;
                re[i + k] = ur + vr;
                im[i + k] = ui + vi;
                re[i + k + half] = ur - vr;
                im[i + k + half] = ui - vi;
                let nwr = wr * wlen_cos - wi * wlen_sin;
                wi = wr * wlen_sin + wi * wlen_cos;
                wr = nwr;
            }
            i += len;
        }
        len <<= 1;
    }
    Ok(())
}

/// Symmetric Hann window `0.5 - 0.5 * cos(2*pi*n/(N-1))` (`1.0` for `N=1`).
pub fn hann_window(n: usize) -> Vec<f32> {
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![1.0];
    }
    (0..n)
        .map(|i| {
            (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / (n - 1) as f64).cos()) as f32
        })
        .collect()
}

/// Magnitude STFT without padding.  Returns a flat `[frames, bins]` buffer
/// with `frames = 1 + (samples.len() - n_fft) / hop` (0 when shorter than
/// `n_fft`) and `bins = n_fft / 2 + 1`.
pub fn stft_magnitude(
    samples: &[f32],
    n_fft: usize,
    hop: usize,
    window: Option<&[f32]>,
) -> Result<(usize, usize, Vec<f32>)> {
    if n_fft < 2 || !n_fft.is_power_of_two() {
        return Err(MediaError::Format(
            "STFT n_fft must be a power of two >= 2".to_string(),
        ));
    }
    if hop == 0 {
        return Err(MediaError::Format("STFT hop must be positive".to_string()));
    }
    if let Some(w) = window {
        if w.len() != n_fft {
            return Err(MediaError::Format(format!(
                "STFT window has {} samples but n_fft is {}",
                w.len(),
                n_fft
            )));
        }
    }
    let bins = n_fft / 2 + 1;
    if samples.len() < n_fft {
        return Ok((0, bins, Vec::new()));
    }
    let frames = 1 + (samples.len() - n_fft) / hop;
    let mut out = vec![0f32; frames * bins];
    let mut re = vec![0f32; n_fft];
    let mut im = vec![0f32; n_fft];
    for f in 0..frames {
        let start = f * hop;
        for i in 0..n_fft {
            let w = window.map(|w| w[i]).unwrap_or(1.0);
            re[i] = samples[start + i] * w;
            im[i] = 0.0;
        }
        fft(&mut re, &mut im)?;
        for k in 0..bins {
            out[f * bins + k] = (re[k] * re[k] + im[k] * im[k]).sqrt();
        }
    }
    Ok((frames, bins, out))
}

fn hz_to_mel(hz: f64) -> f64 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

fn mel_to_hz(mel: f64) -> f64 {
    700.0 * (10f64.powf(mel / 2595.0) - 1.0)
}

/// HTK mel filterbank with `n_mels + 2` points spaced linearly in mel from
/// `fmin` to `fmax` (clamped to `[0, sr/2]`).  Returns `[n_mels, bins]`.
pub fn mel_filterbank(
    sample_rate: u32,
    n_fft: usize,
    n_mels: usize,
    fmin: f32,
    fmax: f32,
) -> Result<Vec<f32>> {
    if n_fft < 2 || !n_fft.is_power_of_two() {
        return Err(MediaError::Format(
            "mel filterbank n_fft must be a power of two >= 2".to_string(),
        ));
    }
    if n_mels == 0 {
        return Err(MediaError::Format("n_mels must be positive".to_string()));
    }
    let nyquist = sample_rate as f64 / 2.0;
    let fmin = (fmin as f64).max(0.0).min(nyquist);
    let fmax = (fmax as f64).max(fmin).min(nyquist);
    let mmin = hz_to_mel(fmin);
    let mmax = hz_to_mel(fmax);
    let n_points = n_mels + 2;
    let mut hz_points = Vec::with_capacity(n_points);
    for i in 0..n_points {
        let mel = mmin + (mmax - mmin) * i as f64 / (n_points - 1) as f64;
        hz_points.push(mel_to_hz(mel));
    }
    let bins = n_fft / 2 + 1;
    let bin_hz = sample_rate as f64 / n_fft as f64;
    let mut fb = vec![0f32; n_mels * bins];
    for m in 0..n_mels {
        let left = hz_points[m];
        let center = hz_points[m + 1];
        let right = hz_points[m + 2];
        for k in 0..bins {
            let f = k as f64 * bin_hz;
            let w = if f > left && f <= center {
                if center > left {
                    (f - left) / (center - left)
                } else {
                    0.0
                }
            } else if f > center && f < right {
                if right > center {
                    (right - f) / (right - center)
                } else {
                    0.0
                }
            } else {
                0.0
            };
            fb[m * bins + k] = w as f32;
        }
    }
    Ok(fb)
}

/// Log-mel spectrogram: power STFT with a Hann window, mel filterbank and
/// natural log of `max(energy, 1e-10)`.  Returns a tensor `[n_mels, frames]`.
pub fn log_mel_spectrogram(
    samples: &[f32],
    sample_rate: u32,
    n_fft: usize,
    hop: usize,
    n_mels: usize,
    fmin: f32,
    fmax: f32,
) -> Result<Tensor> {
    let window = hann_window(n_fft);
    let (frames, bins, mag) = stft_magnitude(samples, n_fft, hop, Some(&window))?;
    let fb = mel_filterbank(sample_rate, n_fft, n_mels, fmin, fmax)?;
    let mut out = vec![0f32; n_mels * frames];
    for f in 0..frames {
        let mag_frame = &mag[f * bins..(f + 1) * bins];
        for m in 0..n_mels {
            let filt = &fb[m * bins..(m + 1) * bins];
            let mut acc = 0f64;
            for k in 0..bins {
                let p = mag_frame[k] as f64;
                acc += p * p * filt[k] as f64;
            }
            out[m * frames + f] = (acc.max(1e-10)).ln() as f32;
        }
    }
    Tensor::from_slice_f32(&[n_mels, frames], &out).map_err(MediaError::from)
}

/// Orthonormal DCT-II applied along axis 0 of a `[n_in, frames]` tensor,
/// returning `[n_out, frames]` (MFCCs when the input is a log-mel tensor).
pub fn dct_ii(input: &Tensor, n_out: usize) -> Result<Tensor> {
    let shape = input.shape();
    if shape.len() != 2 {
        return Err(MediaError::Format(
            "DCT input must be a 2-D [n_in, frames] tensor".to_string(),
        ));
    }
    let (n_in, frames) = (shape[0], shape[1]);
    if n_out == 0 || n_out > n_in {
        return Err(MediaError::Format(format!(
            "DCT n_out {} must be in 1..={}",
            n_out, n_in
        )));
    }
    let x = input.to_vec_f32();
    let mut out = vec![0f32; n_out * frames];
    let scale0 = (1.0 / n_in as f64).sqrt();
    let scale = (2.0 / n_in as f64).sqrt();
    for k in 0..n_out {
        let sk = if k == 0 { scale0 } else { scale };
        for f in 0..frames {
            let mut acc = 0f64;
            for n in 0..n_in {
                let c = (std::f64::consts::PI * k as f64 * (n as f64 + 0.5) / n_in as f64).cos();
                acc += x[n * frames + f] as f64 * c;
            }
            out[k * frames + f] = (acc * sk) as f32;
        }
    }
    Tensor::from_slice_f32(&[n_out, frames], &out).map_err(MediaError::from)
}
