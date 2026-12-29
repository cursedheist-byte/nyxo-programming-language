use std::path::{Path, PathBuf};

use nyx_json::Json;
use nyx_media::audio::{fft, hann_window, mel_filterbank, stft_magnitude};
use nyx_media::inflate::{adler32, zlib_compress_stored, zlib_decompress};
use nyx_media::{dct_ii, images_to_tensor, log_mel_spectrogram, Image, MediaError, Wav};

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
}

fn expected() -> Json {
    let text = std::fs::read_to_string(fixtures().join("expected.json")).unwrap();
    Json::parse(&text).unwrap()
}

fn fp_values(data: &[u8]) -> (usize, f64, f64, f64) {
    let mut first = 0.0;
    let mut sum = 0.0;
    let mut abs_sum = 0.0;
    for (i, &b) in data.iter().enumerate() {
        let v = b as f64;
        if i == 0 {
            first = v;
        }
        sum += v;
        abs_sum += v.abs();
    }
    (data.len(), first, sum, abs_sum)
}

fn fp_f32(data: &[f32]) -> (usize, f64, f64, f64) {
    let mut first = 0.0;
    let mut sum = 0.0f64;
    let mut abs_sum = 0.0f64;
    for (i, &v) in data.iter().enumerate() {
        let v = v as f64;
        if i == 0 {
            first = v;
        }
        sum += v;
        abs_sum += v.abs();
    }
    (data.len(), first, sum, abs_sum)
}

fn approx(a: f64, b: f64, rel: f64, abs: f64) -> bool {
    (a - b).abs() <= abs + rel * a.abs().max(b.abs())
}

fn assert_json_fp(actual: (usize, f64, f64, f64), fp: &Json, tol: f64) {
    assert_eq!(
        actual.0 as i64,
        fp.get("numel").unwrap().as_f64().unwrap() as i64
    );
    for (name, value) in [
        ("first", actual.1),
        ("sum", actual.2),
        ("abs_sum", actual.3),
    ] {
        let want = fp.get(name).unwrap().as_f64().unwrap();
        assert!(
            approx(value, want, tol, 1e-4),
            "{} mismatch: got {} want {} (tol {})",
            name,
            value,
            want,
            tol
        );
    }
}

#[test]
fn image_decodes_png_bmp_ppm_exactly() {
    let exp = expected();
    let cases = [
        ("rgb_64x48.png", "rgb_64x48.raw"),
        ("rgba_32x24.png", "rgba_32x24.raw"),
        ("gray_40x30.png", "gray_40x30.raw"),
        ("palette_32x24.png", "palette_32x24.raw"),
        ("palette_trns_16x16.png", "palette_trns_16x16.raw"),
        ("bmp24_40x30.bmp", "bmp24_40x30.raw"),
        ("bmp32_32x24.bmp", "bmp32_32x24.raw"),
        ("ppm_16x12.ppm", "ppm_16x12.raw"),
        ("pgm_16x12.pgm", "pgm_16x12.raw"),
    ];
    for (name, raw) in cases {
        let img = Image::decode_file(fixtures().join(name))
            .unwrap_or_else(|e| panic!("decode {} failed: {}", name, e));
        let want_raw = std::fs::read(fixtures().join(raw)).unwrap();
        assert_eq!(img.data(), &want_raw[..], "pixel mismatch for {}", name);
        let e = exp.get(name).unwrap();
        assert_eq!(
            img.width() as i64,
            e.get("width").unwrap().as_i64().unwrap()
        );
        assert_eq!(
            img.height() as i64,
            e.get("height").unwrap().as_i64().unwrap()
        );
        assert_eq!(
            img.channels() as i64,
            e.get("channels").unwrap().as_i64().unwrap()
        );
        assert_json_fp(fp_values(img.data()), e.get("fp").unwrap(), 0.0);
    }
}

#[test]
fn image_bilinear_and_nearest_match_independent_numpy() {
    let exp = expected();
    let img = Image::decode_file(fixtures().join("rgb_64x48.png")).unwrap();
    let resized = img.resize_bilinear(23, 17).unwrap();
    let want = std::fs::read(fixtures().join("resize_23x17.raw")).unwrap();
    if resized.data() != &want[..] {
        let diffs: usize = resized
            .data()
            .iter()
            .zip(want.iter())
            .filter(|(a, b)| a != b)
            .count();
        let maxd = resized
            .data()
            .iter()
            .zip(want.iter())
            .map(|(a, b)| (*a as i32 - *b as i32).abs())
            .max()
            .unwrap();
        panic!(
            "bilinear resize differs from numpy mirror in {} bytes (max diff {})",
            diffs, maxd
        );
    }
    assert_json_fp(
        fp_values(resized.data()),
        exp.get("resize_rgb_64x48_to_23x17")
            .unwrap()
            .get("fp")
            .unwrap(),
        1e-9,
    );
    let down = img.resize_bilinear(13, 9).unwrap();
    assert_json_fp(
        fp_values(down.data()),
        exp.get("resize_rgb_64x48_to_13x9")
            .unwrap()
            .get("fp")
            .unwrap(),
        1e-9,
    );
    let nearest = img.resize_nearest(13, 10).unwrap();
    let want_near = std::fs::read(fixtures().join("resize_nearest_13x10.raw")).unwrap();
    assert_eq!(nearest.data(), &want_near[..]);
    assert!(img.resize_bilinear(0, 4).is_err());
    assert!(img.resize_nearest(4, 0).is_err());
}

#[test]
fn image_rejects_unsupported_and_corrupt_inputs() {
    let png16 = std::fs::read(fixtures().join("gray16_16x8.png")).unwrap();
    match Image::decode(&png16) {
        Err(MediaError::Unsupported(m)) => assert!(m.contains("16"), "message: {}", m),
        other => panic!(
            "expected unsupported 16-bit PNG, got {:?}",
            other.map(|i| (i.width(), i.height()))
        ),
    }
    // Flip a byte inside the first chunk payload: CRC check must reject it.
    let mut bad = std::fs::read(fixtures().join("rgb_64x48.png")).unwrap();
    bad[25] ^= 0xff;
    assert!(Image::decode_png(&bad).is_err());
    // Truncated PNG.
    let png = std::fs::read(fixtures().join("rgb_64x48.png")).unwrap();
    assert!(Image::decode_png(&png[..png.len() / 2]).is_err());
    assert!(Image::decode_png(&png[..7]).is_err());
    // PPM with truncated pixel data.
    let ppm = std::fs::read(fixtures().join("ppm_16x12.ppm")).unwrap();
    assert!(Image::decode_ppm(&ppm[..ppm.len() - 5]).is_err());
    // Unknown magic.
    match Image::decode(b"GIF89a....") {
        Err(MediaError::Unsupported(_)) => {}
        other => panic!("expected unsupported, got {:?}", other.is_ok()),
    }
    // BMP with unsupported bit depth (header patched to 16 bpp).
    let mut bmp = std::fs::read(fixtures().join("bmp24_40x30.bmp")).unwrap();
    bmp[28] = 16;
    assert!(matches!(
        Image::decode_bmp(&bmp),
        Err(MediaError::Unsupported(_))
    ));
}

#[test]
fn image_encode_roundtrip_and_ops() {
    let rgb = Image::decode_file(fixtures().join("rgb_64x48.png")).unwrap();
    // PNG encode -> decode is lossless for every channel count.
    for name in [
        "rgb_64x48.png",
        "rgba_32x24.png",
        "gray_40x30.png",
        "palette_32x24.png",
    ] {
        let img = Image::decode_file(fixtures().join(name)).unwrap();
        let bytes = img.encode_png();
        let back = Image::decode_png(&bytes).unwrap();
        assert_eq!(img, back, "PNG encode/decode mismatch for {}", name);
    }
    // PPM/PGM encode -> decode.
    let ppm = std::fs::read(fixtures().join("ppm_16x12.ppm")).unwrap();
    let pimg = Image::decode_ppm(&ppm).unwrap();
    let back = Image::decode_ppm(&pimg.encode_ppm().unwrap()).unwrap();
    assert_eq!(pimg, back);
    let pgm = std::fs::read(fixtures().join("pgm_16x12.pgm")).unwrap();
    let gimg = Image::decode_ppm(&pgm).unwrap();
    assert_eq!(
        gimg,
        Image::decode_ppm(&gimg.encode_ppm().unwrap()).unwrap()
    );
    assert!(rgb.resize_bilinear(2, 2).unwrap().encode_ppm().is_ok());

    // Grayscale conversion: check a known pixel.
    let one = Image::rgb(2, 1, vec![255, 0, 0, 0, 255, 0]).unwrap();
    let gray = one.to_grayscale();
    assert_eq!(gray.channels(), 1);
    // round(0.299*255)=76, round(0.587*255)=150
    assert_eq!(gray.data(), &[76u8, 150]);
    assert_eq!(rgb.to_rgb().data(), rgb.data());

    // Tensor conversion [C, H, W] in [0, 1] and normalisation.
    let t = rgb.to_tensor().unwrap();
    assert_eq!(t.shape(), &[3, 48, 64]);
    let v = t.to_vec_f32();
    assert!((v[0] - rgb.data()[0] as f32 / 255.0).abs() < 1e-7);
    // Channel 1 first pixel is data[1].
    assert!((v[48 * 64] - rgb.data()[1] as f32 / 255.0).abs() < 1e-7);
    let norm = rgb
        .to_tensor_normalized(&[0.485, 0.456, 0.406], &[0.229, 0.224, 0.225])
        .unwrap();
    let nv = norm.to_vec_f32();
    let expect0 = (rgb.data()[0] as f32 / 255.0 - 0.485) / 0.229;
    assert!((nv[0] - expect0).abs() < 1e-6);
    assert!(rgb.to_tensor_normalized(&[0.0], &[1.0]).is_err());
    assert!(rgb
        .to_tensor_normalized(&[0.0, 0.0, 0.0], &[1.0, 0.0, 1.0])
        .is_err());

    // Center crop.
    let crop = rgb.center_crop(16, 8).unwrap();
    assert_eq!((crop.width(), crop.height(), crop.channels()), (16, 8, 3));
    let x0 = (64 - 16) / 2;
    let y0 = (48 - 8) / 2;
    let src_off = (y0 * 64 + x0) * 3;
    assert_eq!(
        &crop.data()[..16 * 3],
        &rgb.data()[src_off..src_off + 16 * 3]
    );
    assert!(rgb.center_crop(65, 8).is_err());

    // Patchify [N, C, P, P].
    let patches = rgb.patchify(16).unwrap();
    assert_eq!(patches.shape(), &[12, 3, 16, 16]);
    let pv = patches.to_vec_f32();
    // Last channel of the first patch starts at channel plane 2.
    let expect_last = rgb.data()[2] as f32 / 255.0;
    assert!((pv[2 * 256] - expect_last).abs() < 1e-7);
    // Patch (1,0) top-left pixel == image pixel (16,0).
    let patch_1 = &pv[3 * 256..];
    let expect_p1 = rgb.data()[16 * 3] as f32 / 255.0;
    assert!((patch_1[0] - expect_p1).abs() < 1e-7);
    assert!(rgb.patchify(0).is_err());
    assert!(rgb.patchify(10).is_err());

    // Batch stacking.
    let batch = images_to_tensor(&[rgb.clone(), rgb.clone()]).unwrap();
    assert_eq!(batch.shape(), &[2, 3, 48, 64]);
    let bv = batch.to_vec_f32();
    assert_eq!(bv.len(), 2 * 3 * 48 * 64);
    assert!((bv[0] - v[0]).abs() < 1e-7);
    assert!((bv[3 * 48 * 64] - v[0]).abs() < 1e-7);
    let gray_small = Image::decode_file(fixtures().join("gray_40x30.png")).unwrap();
    assert!(images_to_tensor(&[rgb.clone(), gray_small]).is_err());
    assert!(images_to_tensor(&[]).is_err());
}

#[test]
fn image_decodes_large_benchmark_fixture() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("benchmarks")
        .join("ai")
        .join("fixtures")
        .join("image");
    let refj: Json =
        Json::parse(&std::fs::read_to_string(dir.join("photo_1024x768_reference.json")).unwrap())
            .unwrap();
    let img = Image::decode_file(dir.join("photo_1024x768.png")).unwrap();
    assert_eq!((img.width(), img.height(), img.channels()), (1024, 768, 3));
    let (n, first, sum, abs_sum) = fp_values(img.data());
    let fp = refj.get("decode_fp").unwrap();
    assert_eq!(n, fp.get("numel").unwrap().as_f64().unwrap() as usize);
    for (name, value) in [("first", first), ("sum", sum), ("abs_sum", abs_sum)] {
        let want = fp.get(name).unwrap().as_f64().unwrap();
        assert!(
            approx(value, want, 1e-9, 1e-6),
            "{}: {} vs {}",
            name,
            value,
            want
        );
    }
    let resized = img.resize_bilinear(256, 192).unwrap();
    assert_eq!(resized.channels(), 3);
    let rf = refj.get("resize_256x192_fp").unwrap();
    let (rn, rfirst, rsum, rabs) = fp_values(resized.data());
    assert_eq!(rn, rf.get("numel").unwrap().as_f64().unwrap() as usize);
    for (name, value) in [("first", rfirst), ("sum", rsum), ("abs_sum", rabs)] {
        let want = rf.get(name).unwrap().as_f64().unwrap();
        assert!(
            approx(value, want, 1e-9, 1e-6),
            "{}: {} vs {}",
            name,
            value,
            want
        );
    }
}

#[test]
fn wav_decoders_match_reference() {
    let exp = expected();
    for (name, file) in [
        ("tone_16k_mono.wav", "tone_16k_mono.wav"),
        ("stereo_8k_24bit.wav", "stereo_8k_24bit.wav"),
        ("float32_16k.wav", "float32_16k.wav"),
        ("u8_8k.wav", "u8_8k.wav"),
    ] {
        let wav = Wav::decode_file(fixtures().join(file)).unwrap();
        let e = exp.get(name).unwrap();
        assert_eq!(
            wav.sample_rate as i64,
            e.get("sample_rate").unwrap().as_i64().unwrap()
        );
        assert_eq!(
            wav.channels as i64,
            e.get("channels").unwrap().as_i64().unwrap()
        );
        assert_eq!(
            wav.frames() as i64,
            e.get("frames").unwrap().as_i64().unwrap()
        );
        let firsts = e.get("first_samples").unwrap().as_array().unwrap();
        for (i, want) in firsts.iter().enumerate() {
            let want = want.as_f64().unwrap();
            assert!(
                (wav.samples[i] as f64 - want).abs() < 1e-6,
                "{} sample {}: {} vs {}",
                name,
                i,
                wav.samples[i],
                want
            );
        }
        let sum: f64 = wav.samples.iter().map(|&s| s as f64).sum();
        let want_sum = e.get("sample_sum").unwrap().as_f64().unwrap();
        assert!(
            (sum - want_sum).abs() <= 1e-4 + 1e-5 * want_sum.abs(),
            "{} sum {} vs {}",
            name,
            sum,
            want_sum
        );
    }
    // 16-bit PCM decode -> encode -> decode round-trips bit-exactly.
    let wav = Wav::decode_file(fixtures().join("tone_16k_mono.wav")).unwrap();
    let bytes = wav.encode_pcm16();
    let back = Wav::decode(&bytes).unwrap();
    assert_eq!(wav, back);
    // Mono downmix of stereo averages the channels.
    let st = Wav::decode_file(fixtures().join("stereo_8k_24bit.wav")).unwrap();
    let mono = st.to_mono();
    assert_eq!(mono.len(), 400);
    for i in 0..400 {
        let want = 0.5 * (st.samples[2 * i] + st.samples[2 * i + 1]);
        assert!((mono[i] - want).abs() < 1e-6);
    }
}

#[test]
fn wav_extensible_and_malformed_inputs() {
    // Build a WAVE_FORMAT_EXTENSIBLE wrapper around the mono 16-bit fixture.
    let orig = std::fs::read(fixtures().join("tone_16k_mono.wav")).unwrap();
    let data_chunk = 36usize; // fmt chunk is 24 bytes (8 header + 16 body), then "data"
    assert_eq!(&orig[data_chunk..data_chunk + 4], b"data");
    let data = &orig[data_chunk + 8..];
    let mut ext = Vec::new();
    ext.extend_from_slice(b"RIFF");
    ext.extend_from_slice(&(4u32 + 8 + 40 + 8 + data.len() as u32).to_le_bytes());
    ext.extend_from_slice(b"WAVE");
    ext.extend_from_slice(b"fmt ");
    ext.extend_from_slice(&40u32.to_le_bytes());
    ext.extend_from_slice(&0xFFFEu16.to_le_bytes()); // WAVE_FORMAT_EXTENSIBLE
    ext.extend_from_slice(&orig[22..36]); // channels, rate, byte rate, block align, bits
    ext.extend_from_slice(&22u16.to_le_bytes()); // cbSize
    ext.extend_from_slice(&16u16.to_le_bytes()); // valid bits
    ext.extend_from_slice(&4u32.to_le_bytes()); // channel mask
    ext.extend_from_slice(&1u16.to_le_bytes()); // subformat PCM
    ext.extend_from_slice(&[
        0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71,
    ]);
    ext.extend_from_slice(b"data");
    ext.extend_from_slice(&(data.len() as u32).to_le_bytes());
    ext.extend_from_slice(data);
    let a = Wav::decode(&orig).unwrap();
    let b = Wav::decode(&ext).unwrap();
    assert_eq!(a, b);

    // Malformed inputs must be rejected.
    assert!(Wav::decode(b"not a wav").is_err());
    assert!(Wav::decode(&orig[..20]).is_err());
    let mut bad_align = orig.clone();
    bad_align[32] = 7; // block align
    assert!(Wav::decode(&bad_align).is_err());
    let mut bad_tag = orig.clone();
    bad_tag[20] = 6; // A-law
    assert!(matches!(
        Wav::decode(&bad_tag),
        Err(MediaError::Unsupported(_))
    ));
    let mut odd_data = orig[..orig.len() - 1].to_vec();
    let n = odd_data.len() as u32 - 44;
    odd_data[40..44].copy_from_slice(&n.to_le_bytes());
    let riff = odd_data.len() as u32 - 8;
    odd_data[4..8].copy_from_slice(&riff.to_le_bytes());
    assert!(Wav::decode(&odd_data).is_err());
}

#[test]
fn resample_fft_and_window_helpers() {
    let exp = expected();
    let wav = Wav::decode_file(fixtures().join("tone_16k_mono.wav")).unwrap();
    let rs = wav.resample_linear(8000).unwrap();
    assert_eq!(rs.sample_rate, 8000);
    assert_eq!(rs.frames(), 8000);
    let fp = exp.get("resample_tone_to_8k_fp").unwrap();
    let mut sum = 0f64;
    let mut abs_sum = 0f64;
    for &s in &rs.samples {
        sum += s as f64;
        abs_sum += (s as f64).abs();
    }
    assert!(approx(
        rs.samples[0] as f64,
        fp.get("first").unwrap().as_f64().unwrap(),
        1e-4,
        1e-3
    ));
    assert!(approx(
        sum,
        fp.get("sum").unwrap().as_f64().unwrap(),
        1e-3,
        1e-2
    ));
    assert!(approx(
        abs_sum,
        fp.get("abs_sum").unwrap().as_f64().unwrap(),
        1e-3,
        1e-2
    ));
    assert_eq!(wav.resample_linear(16000).unwrap(), wav);
    assert!(wav.resample_linear(0).is_err());

    // FFT vs naive DFT.
    let n = 32usize;
    let mut re: Vec<f32> = (0..n)
        .map(|i| (i as f32 * 0.31).sin() + 0.5 * (i as f32 * 0.17).cos())
        .collect();
    let orig_re = re.clone();
    let mut im = vec![0f32; n];
    fft(&mut re, &mut im).unwrap();
    for k in 0..n {
        let mut r = 0f64;
        let mut i = 0f64;
        for t in 0..n {
            let ang = -2.0 * std::f64::consts::PI * (k * t) as f64 / n as f64;
            r += orig_re[t] as f64 * ang.cos();
            i += orig_re[t] as f64 * ang.sin();
        }
        assert!(
            (re[k] as f64 - r).abs() < 2e-3,
            "k={} real {} vs {}",
            k,
            re[k],
            r
        );
        assert!(
            (im[k] as f64 - i).abs() < 2e-3,
            "k={} imag {} vs {}",
            k,
            im[k],
            i
        );
    }
    assert!(fft(&mut [0f32; 6], &mut [0f32; 6]).is_err());
    assert!(fft(&mut [0f32; 4], &mut [0f32; 8]).is_err());

    // Hann window.
    let w = hann_window(8);
    assert_eq!(w.len(), 8);
    assert!(w[0].abs() < 1e-7);
    assert!(w[7].abs() < 1e-7);
    // Symmetric Hann has its peak at (N-1)/2: w[3] == w[4] for N=8.
    assert!((w[3] - w[4]).abs() < 1e-6);
    assert!((w[3] - 0.950_484_4).abs() < 1e-5);
    assert!((w[1] - w[6]).abs() < 1e-6);
    assert_eq!(hann_window(1), vec![1.0]);

    // STFT shapes and mel filterbank sanity.
    let samples: Vec<f32> = (0..1000).map(|i| (i as f32 * 0.05).sin()).collect();
    let (frames, bins, mag) = stft_magnitude(&samples, 256, 128, Some(&hann_window(256))).unwrap();
    assert_eq!(bins, 129);
    assert_eq!(frames, 1 + (1000 - 256) / 128);
    assert_eq!(mag.len(), frames * bins);
    assert!(mag.iter().all(|v| v.is_finite() && *v >= 0.0));
    assert!(stft_magnitude(&samples, 256, 0, None).is_err());
    assert!(stft_magnitude(&samples, 100, 10, None).is_err());
    assert!(stft_magnitude(&samples, 256, 128, Some(&[0f32; 10])).is_err());
    let (f0, b0, d0) = stft_magnitude(&samples[..10], 256, 128, None).unwrap();
    assert_eq!((f0, b0, d0.len()), (0, 129, 0));
    let fb = mel_filterbank(16000, 512, 40, 0.0, 8000.0).unwrap();
    assert_eq!(fb.len(), 40 * 257);
    for m in 0..40 {
        let row = &fb[m * 257..(m + 1) * 257];
        assert!(row.iter().any(|&v| v > 0.0), "mel filter {} is empty", m);
        assert!(row.iter().all(|&v| (0.0..=1.0).contains(&v)));
    }
    assert!(mel_filterbank(16000, 512, 0, 0.0, 8000.0).is_err());
}

#[test]
fn logmel_and_mfcc_match_reference() {
    let exp = expected();
    let wav = Wav::decode_file(fixtures().join("tone_16k_mono.wav")).unwrap();
    let params = exp.get("logmel_tone_params").unwrap();
    assert_eq!(params.get("n_fft").unwrap().as_i64().unwrap(), 512);
    let mel =
        log_mel_spectrogram(&wav.samples, wav.sample_rate, 512, 160, 40, 0.0, 8000.0).unwrap();
    let frames = exp.get("logmel_tone_frames").unwrap().as_i64().unwrap() as usize;
    assert_eq!(mel.shape(), &[40, frames]);
    let mel_values = mel.to_vec_f32();
    let fpf = fp_f32(&mel_values);
    assert_json_fp(fpf, exp.get("logmel_tone_fp").unwrap(), 5e-4);
    // DCT-II / MFCC.
    let mfcc = dct_ii(&mel, 13).unwrap();
    assert_eq!(mfcc.shape(), &[13, frames]);
    let mfcc_values = mfcc.to_vec_f32();
    assert_json_fp(fp_f32(&mfcc_values), exp.get("mfcc_tone_fp").unwrap(), 5e-4);
    assert!(dct_ii(&mel, 0).is_err());
    assert!(dct_ii(&mel, 41).is_err());
    assert!(dct_ii(&mel.reshape(&[40 * frames]).unwrap(), 13).is_err());
}

#[test]
fn zlib_and_inflate_boundaries() {
    for len in [0usize, 1, 100, 65535, 65536, 200_000] {
        let data: Vec<u8> = (0..len).map(|i| ((i * 37 + 11) % 251) as u8).collect();
        let z = zlib_compress_stored(&data);
        let back = zlib_decompress(&z, len).unwrap();
        assert_eq!(back, data, "roundtrip failed for len {}", len);
        assert_eq!(adler32(&data), adler32(&back));
        assert!(zlib_decompress(&z, len + 1).is_err());
        let mut bad = z.clone();
        let n = bad.len();
        bad[n - 1] ^= 0x01;
        assert!(zlib_decompress(&bad, len).is_err());
    }
    // Bad header check bits and truncated stream.
    assert!(zlib_decompress(&[0x78, 0x00, 0x03, 0x00, 0, 0, 0, 0, 0, 1], 0).is_err());
    assert!(zlib_decompress(&[0x78, 0x9c, 0x03], 0).is_err());
    assert!(zlib_decompress(&[], 0).is_err());
    // Stored block with wrong LEN/NLEN complement.
    let corrupt = [
        0x78u8, 0x01, 0x01, 0x02, 0x00, 0x00, 0x00, b'x', 0x00, 0x00, 0x00, 0x01,
    ];
    assert!(zlib_decompress(&corrupt, 1).is_err());
}
