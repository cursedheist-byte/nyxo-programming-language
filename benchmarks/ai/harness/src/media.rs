//! Multimodal preprocessing benchmarks (`nyx_media`): PNG decode, bilinear
//! resize, log-mel spectrogram and PNG encode.

use std::path::PathBuf;

use nyx_json::Json;
use nyx_media::{log_mel_spectrogram, Image, Wav};

use crate::common::*;

fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("fixtures")
}

fn fp_bytes(data: &[u8]) -> Fingerprint {
    let mut first = 0.0f64;
    let mut sum = 0.0f64;
    let mut abs_sum = 0.0f64;
    for (i, &b) in data.iter().enumerate() {
        let v = b as f64;
        if i == 0 {
            first = v;
        }
        sum += v;
        abs_sum += v.abs();
    }
    Fingerprint {
        numel: data.len(),
        first,
        sum,
        abs_sum,
    }
}

fn fp_f32(data: &[f32]) -> Fingerprint {
    let mut first = 0.0f64;
    let mut sum = 0.0f64;
    let mut abs_sum = 0.0f64;
    for (i, &x) in data.iter().enumerate() {
        let v = x as f64;
        if i == 0 {
            first = v;
        }
        sum += v;
        abs_sum += v.abs();
    }
    Fingerprint {
        numel: data.len(),
        first,
        sum,
        abs_sum,
    }
}

pub fn run_media() -> Result<Vec<BenchRow>, String> {
    let mut rows = Vec::new();

    // 1. PNG decode: 1024x768 RGB photo-like fixture (1.49 MB PNG).
    let png_path = fixtures_dir().join("image").join("photo_1024x768.png");
    let png_bytes = std::fs::read(&png_path)
        .map_err(|e| format!("cannot read '{}': {}", png_path.display(), e))?;
    {
        let decoded = Image::decode_png(&png_bytes).map_err(|e| e.to_string())?;
        if (decoded.width(), decoded.height(), decoded.channels()) != (1024, 768, 3) {
            return Err("media.decode fixture dimensions changed".to_string());
        }
        // Second independent decode must be identical (deterministic decoder).
        let again = Image::decode_png(&png_bytes).map_err(|e| e.to_string())?;
        if decoded.data() != again.data() {
            return Err("PNG decode is not deterministic".to_string());
        }
        let fp = fp_bytes(decoded.data());
        let (warmup, iters) = (2usize, 12usize);
        let timing = time_reps(warmup, iters, || {
            let img = Image::decode_png(std::hint::black_box(&png_bytes)).expect("decode");
            std::hint::black_box(img);
        });
        let per_iter_ms = timing.median_ms;
        let row = BenchRow {
            name: "media.image.decode_png_1024x768".to_string(),
            category: "media_image".to_string(),
            shape: "1024x768 RGB 8-bit PNG -> raw RGB bytes".to_string(),
            dtype: "u8 RGB pixels".to_string(),
            warmup,
            iters,
            total_ms: timing.total_ms,
            per_iter_ms,
            rate: png_bytes.len() as f64 / 1e6 / (per_iter_ms / 1000.0),
            rate_unit: "MB/s (compressed input)".to_string(),
            flops_per_iter: None,
            fingerprint: Some(fp),
            extra: vec![
                timing.as_extra(),
                ("compressed_bytes".to_string(), Json::int(png_bytes.len() as i64)),
                ("width".to_string(), Json::int(1024)),
                ("height".to_string(), Json::int(768)),
                ("channels".to_string(), Json::int(3)),
                ("raw_bytes".to_string(), Json::int((1024 * 768 * 3) as i64)),
            ],
            notes: "nyx_media::Image::decode_png: CRC-verified chunks, full DEFLATE inflate (PIL-generated dynamic Huffman stream), PNG unfilter, RGB expansion"
                .to_string(),
        };
        println!(
            "{:<40} {:>9.3} ms  {:>8.1} MB/s",
            row.name, row.per_iter_ms, row.rate
        );
        rows.push(row);
    }

    // 2. Bilinear resize 1024x768 -> 256x192 RGB.
    {
        let src = Image::decode_png(&png_bytes).map_err(|e| e.to_string())?;
        let out = src.resize_bilinear(256, 192).map_err(|e| e.to_string())?;
        if out.data().len() != 256 * 192 * 3 {
            return Err("resize output size changed".to_string());
        }
        let fp = fp_bytes(out.data());
        let (warmup, iters) = (3usize, 30usize);
        let timing = time_reps(warmup, iters, || {
            let r = src.resize_bilinear(256, 192).expect("resize");
            std::hint::black_box(r);
        });
        let per_iter_ms = timing.median_ms;
        let row = BenchRow {
            name: "media.image.resize_1024x768_to_256x192".to_string(),
            category: "media_image".to_string(),
            shape: "1024x768 RGB -> 256x192 RGB".to_string(),
            dtype: "u8 RGB pixels".to_string(),
            warmup,
            iters,
            total_ms: timing.total_ms,
            per_iter_ms,
            rate: (256.0 * 192.0) / 1e6 / (per_iter_ms / 1000.0),
            rate_unit: "Mpixels/s".to_string(),
            flops_per_iter: None,
            fingerprint: Some(fp),
            extra: vec![
                timing.as_extra(),
                ("out_width".to_string(), Json::int(256)),
                ("out_height".to_string(), Json::int(192)),
                ("channels".to_string(), Json::int(3)),
                (
                    "algorithm".to_string(),
                    Json::str("bilinear, half-pixel centres, clamp-to-edge, round half away from zero"),
                ),
            ],
            notes: "nyx_media::Image::resize_bilinear on a pre-decoded 1024x768 RGB image (decode excluded); single-threaded, 2x2 taps, u8 output"
                .to_string(),
        };
        println!(
            "{:<40} {:>9.3} ms  {:>8.2} Mpix/s",
            row.name, row.per_iter_ms, row.rate
        );
        rows.push(row);
    }

    // 3. Log-mel spectrogram: 10 s 16 kHz mono, n_fft=512, hop=160, 80 mels.
    {
        let wav_path = fixtures_dir().join("audio").join("tone_10s_16k.wav");
        let wav = Wav::decode_file(&wav_path).map_err(|e| e.to_string())?;
        if wav.sample_rate != 16000 || wav.channels != 1 || wav.samples.len() != 160000 {
            return Err("media.logmel fixture changed".to_string());
        }
        let mel = log_mel_spectrogram(&wav.samples, wav.sample_rate, 512, 160, 80, 0.0, 8000.0)
            .map_err(|e| e.to_string())?;
        let shape = mel.shape().to_vec();
        if shape.len() != 2 || shape[0] != 80 {
            return Err(format!("unexpected log-mel shape {:?}", shape));
        }
        let frames = shape[1];
        let fp = fp_f32(&mel.to_vec_f32());
        let (warmup, iters) = (1usize, 10usize);
        let timing = time_reps(warmup, iters, || {
            let m = log_mel_spectrogram(
                std::hint::black_box(&wav.samples),
                16000,
                512,
                160,
                80,
                0.0,
                8000.0,
            )
            .expect("logmel");
            std::hint::black_box(m);
        });
        let per_iter_ms = timing.median_ms;
        let row = BenchRow {
            name: "media.audio.logmel_10s_16k_80mel".to_string(),
            category: "media_audio".to_string(),
            shape: format!("160000 samples (10 s @ 16 kHz) -> [80, {}]", frames),
            dtype: "f32 samples -> f32 log-mel".to_string(),
            warmup,
            iters,
            total_ms: timing.total_ms,
            per_iter_ms,
            rate: frames as f64 / (per_iter_ms / 1000.0),
            rate_unit: "STFT frames/s".to_string(),
            flops_per_iter: None,
            fingerprint: Some(fp),
            extra: vec![
                timing.as_extra(),
                ("frames".to_string(), Json::int(frames as i64)),
                ("n_fft".to_string(), Json::int(512)),
                ("hop".to_string(), Json::int(160)),
                ("n_mels".to_string(), Json::int(80)),
                ("samples".to_string(), Json::int(wav.samples.len() as i64)),
                (
                    "algorithm".to_string(),
                    Json::str("symmetric Hann window, radix-2 FFT, power spectrum, HTK mel filterbank (80 filters), ln(max(E,1e-10))"),
                ),
            ],
            notes: "nyx_media::log_mel_spectrogram on a pre-decoded 10 s 16 kHz PCM16 tone mixture (decode excluded); single-threaded; no centre padding"
                .to_string(),
        };
        println!(
            "{:<40} {:>9.3} ms  {:>8.1} frames/s",
            row.name, row.per_iter_ms, row.rate
        );
        rows.push(row);
    }

    // 4. PNG encode: 256x192 RGB stored-block zlib + CRC chunks.
    {
        let src = Image::decode_png(&png_bytes)
            .map_err(|e| e.to_string())?
            .resize_bilinear(256, 192)
            .map_err(|e| e.to_string())?;
        let encoded = src.encode_png();
        let dec = Image::decode_png(&encoded).map_err(|e| e.to_string())?;
        if dec != src {
            return Err("PNG encode self-check roundtrip failed".to_string());
        }
        let fp = fp_bytes(&encoded);
        let nbytes = encoded.len();
        let (warmup, iters) = (2usize, 20usize);
        let timing = time_reps(warmup, iters, || {
            let b = std::hint::black_box(&src).encode_png();
            std::hint::black_box(b);
        });
        let per_iter_ms = timing.median_ms;
        let row = BenchRow {
            name: "media.image.encode_png_256x192".to_string(),
            category: "media_image".to_string(),
            shape: "256x192 RGB raw -> PNG bytes".to_string(),
            dtype: "u8 RGB pixels -> PNG".to_string(),
            warmup,
            iters,
            total_ms: timing.total_ms,
            per_iter_ms,
            rate: nbytes as f64 / 1e6 / (per_iter_ms / 1000.0),
            rate_unit: "MB/s (output)".to_string(),
            flops_per_iter: None,
            fingerprint: Some(fp),
            extra: vec![
                timing.as_extra(),
                ("encoded_bytes".to_string(), Json::int(nbytes as i64)),
                ("roundtrip_verified".to_string(), Json::Bool(true)),
            ],
            notes: "nyx_media::Image::encode_png: filter-0 scanlines, stored-block zlib (65,531-byte blocks, Adler-32), CRC-32 chunks; roundtrip verified"
                .to_string(),
        };
        println!(
            "{:<40} {:>9.3} ms  {:>8.1} MB/s  bytes={}",
            row.name, row.per_iter_ms, row.rate, nbytes
        );
        rows.push(row);
    }

    Ok(rows)
}
