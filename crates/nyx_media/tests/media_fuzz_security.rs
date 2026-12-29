//! P13 security hardening: deterministic fuzz-style regression tests for the
//! image decoders, WAV decoder/encoder/resampler and zlib/raw inflate. Seeded
//! xorshift PRNG only, bounded work per iteration, no external crates.

use std::path::{Path, PathBuf};

use nyx_media::audio::MAX_RESAMPLE_FRAMES;
use nyx_media::inflate::{inflate, zlib_compress_stored, zlib_decompress};
use nyx_media::{Image, MediaError, Wav, MAX_IMAGE_PIXELS};

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Rng {
        Rng(if seed == 0 {
            0x9e37_79b9_7f4a_7c15
        } else {
            seed
        })
    }
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
}

fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(fixtures().join(name)).unwrap_or_else(|e| panic!("read {}: {}", name, e))
}

fn mutate(rng: &mut Rng, seed: &[u8], alphabet: &[u8], max_mutations: usize) -> Vec<u8> {
    let mut bytes = seed.to_vec();
    let mutations = 1 + rng.below(max_mutations);
    for _ in 0..mutations {
        match rng.below(5) {
            0 if !bytes.is_empty() => {
                let i = rng.below(bytes.len());
                bytes[i] = alphabet[rng.below(alphabet.len())];
            }
            1 => {
                let i = rng.below(bytes.len() + 1);
                bytes.insert(i, alphabet[rng.below(alphabet.len())]);
            }
            2 if !bytes.is_empty() => {
                let i = rng.below(bytes.len());
                bytes.remove(i);
            }
            3 => {
                // Truncation frequently exposes missing end-of-data handling.
                let n = rng.below(bytes.len() + 1);
                bytes.truncate(n);
            }
            _ if !bytes.is_empty() => {
                let i = rng.below(bytes.len());
                bytes[i] = rng.next() as u8;
            }
            _ => {}
        }
    }
    bytes
}

#[test]
fn malformed_image_headers_are_rejected_without_panicking() {
    // Truncated / hostile headers for every supported container.
    let bad: &[&[u8]] = &[
        b"",
        b"\x89PNG\r\n\x1a\n",
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\x00IEND\xaeB`\x82",
        b"BM",
        b"BM\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
        b"P6",
        b"P6\n",
        b"P6\n1 1\n255\n",
        b"P6\n999999999999999999999999 1\n255\n\x00\x00\x00",
        b"P6\n0 0\n255\n",
        b"P6\n5 5\n0\n",
        b"P3\n2 2\n255\n1 2 3",
        b"P5\n2 2\n255\n\x00",
    ];
    for input in bad {
        assert!(
            Image::decode(input).is_err(),
            "malformed image decoded: {:?}",
            String::from_utf8_lossy(input)
        );
    }

    // Oversized declared dimensions must be rejected before allocating.
    let huge_ppm = b"P6\n100000 100000\n255\n\x00\x00\x00";
    let err = Image::decode(huge_ppm).unwrap_err();
    assert!(
        matches!(err, MediaError::Format(_) | MediaError::Unsupported(_)),
        "{:?}",
        err
    );
    assert!(MAX_IMAGE_PIXELS > 0);

    // Sanity: valid fixtures still decode.
    for name in [
        "rgb_64x48.png",
        "bmp24_40x30.bmp",
        "ppm_16x12.ppm",
        "palette_32x24.png",
    ] {
        let img = Image::decode(&fixture(name)).unwrap_or_else(|e| panic!("{}: {}", name, e));
        assert!(img.width() > 0 && img.height() > 0);
        assert_eq!(
            img.data().len(),
            img.width() * img.height() * img.channels() as usize
        );
    }
}

#[test]
fn seeded_image_mutations_never_panic_and_accepted_images_are_consistent() {
    let seeds: Vec<Vec<u8>> = [
        "rgb_64x48.png",
        "rgba_32x24.png",
        "gray16_16x8.png",
        "palette_32x24.png",
        "palette_trns_16x16.png",
        "gray_40x30.png",
        "bmp24_40x30.bmp",
        "bmp32_32x24.bmp",
        "ppm_16x12.ppm",
        "pgm_16x12.pgm",
    ]
    .iter()
    .map(|n| fixture(n))
    .collect();
    let alphabet = b"\x89PNG\r\n\x1a\nIHDRIDATIENDPLTEtRNSBM\x00\x00\x00\x00\xff\x10\x20\x7f\x80P6P5#\n 0123456789\x00\x01";
    let mut rng = Rng::new(0x1a4a_6e00_0000_0501);
    let mut accepted = 0usize;
    for _ in 0..3_000 {
        let seed = &seeds[rng.below(seeds.len())];
        let bytes = mutate(&mut rng, seed, alphabet, 6);
        match Image::decode(&bytes) {
            Ok(img) => {
                accepted += 1;
                assert!(
                    img.width() > 0 && img.height() > 0,
                    "zero-sized image decoded"
                );
                assert!(img.width().saturating_mul(img.height()) <= MAX_IMAGE_PIXELS);
                assert!(
                    matches!(img.channels(), 1 | 2 | 3 | 4),
                    "{}",
                    img.channels()
                );
                assert_eq!(
                    img.data().len(),
                    img.width() * img.height() * img.channels() as usize
                );
                // Encoding an accepted image must stay self-consistent.
                let png = img.encode_png();
                let back = Image::decode(&png).expect("re-encoded PNG must decode");
                assert_eq!(back.width(), img.width());
                assert_eq!(back.height(), img.height());
                // Exercise pixel accessors at boundaries.
                let _ = img.pixel(0, 0);
                let _ = img.pixel(img.width() - 1, img.height() - 1);
                let _ = img.pixel(img.width(), 0);
            }
            Err(e) => assert!(!e.to_string().is_empty()),
        }
    }
    // Mutations of valid files should mostly stay decodable for PNG/BMP/PPM
    // chunks (metadata/CRC edits may fail), so check the generator isn't inert.
    assert!(accepted > 50, "only {} mutated images decoded", accepted);
    // Deterministic mutation of an encoded PNG roundtrip.
    let img = Image::rgb(2, 2, vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]).unwrap();
    let png = img.encode_png();
    assert_eq!(png, img.encode_png(), "PNG encoding must be deterministic");
    assert!(Image::decode(&png).is_ok());
}

#[test]
fn wav_hostile_metadata_does_not_overflow_encode_or_resample() {
    // 16-bit PCM WAV with 0 frames and 65535 channels: previously
    // `channels * bytes_per_sample` overflowed u16 in `encode_pcm16`.
    let mut wav = Vec::new();
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36u32 + 16).to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
    wav.extend_from_slice(&u16::MAX.to_le_bytes()); // channels
    wav.extend_from_slice(&u32::MAX.to_le_bytes()); // sample rate
    wav.extend_from_slice(&0u32.to_le_bytes()); // byte rate (ignored)
    wav.extend_from_slice(&0u16.to_le_bytes()); // block align (0 = not checked)
    wav.extend_from_slice(&16u16.to_le_bytes()); // bits
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&0u32.to_le_bytes());
    let decoded = Wav::decode(&wav).expect("zero-frame hostile WAV decodes");
    assert_eq!(decoded.channels, u16::MAX);
    assert_eq!(decoded.sample_rate, u32::MAX);
    assert_eq!(decoded.frames(), 0);
    let encoded = decoded.encode_pcm16();
    assert_eq!(&encoded[..4], b"RIFF");
    // byte_rate saturates to u32::MAX instead of wrapping/panicking.
    assert_eq!(
        u32::from_le_bytes([encoded[28], encoded[29], encoded[30], encoded[31]]),
        u32::MAX
    );
    // block_align saturates to u16::MAX (2 * 65535 > 65535).
    assert_eq!(u16::from_le_bytes([encoded[32], encoded[33]]), u16::MAX);

    // Non-zero sample count with hostile metadata: resampling to a huge
    // target rate must fail cleanly with the stated frame limit rather than
    // attempting an enormous allocation.
    let tiny = Wav {
        sample_rate: 1,
        channels: 65535,
        samples: vec![0.5f32; 65535], // one frame across all channels
    };
    let err = tiny.resample_linear(1_000_000_000).unwrap_err();
    match err {
        MediaError::Format(msg) => {
            assert!(msg.contains("exceeds the limit"), "{}", msg);
            assert!(msg.contains(&MAX_RESAMPLE_FRAMES.to_string()), "{}", msg);
        }
        other => panic!("unexpected error: {:?}", other),
    }
    // Rate same as source is a cheap clone even for hostile metadata.
    let same = tiny.resample_linear(1).unwrap();
    assert_eq!(same, tiny);

    // Sample rate u32::MAX downsized to 1 yields a single output frame (the
    // `.max(1)` rule) and allocates channels * 1 samples only.
    let wide = Wav {
        sample_rate: u32::MAX,
        channels: u16::MAX,
        samples: vec![0.25f32; 65535],
    };
    let down = wide.resample_linear(1).unwrap();
    assert_eq!(down.sample_rate, 1);
    assert_eq!(down.samples.len(), 65535);
    assert!(down.samples.iter().all(|v| (*v - 0.25).abs() < 1e-6));

    // Errors for zero rates remain explicit.
    assert!(tiny.resample_linear(0).is_err());
    let zero_rate = Wav {
        sample_rate: 0,
        channels: 1,
        samples: vec![0.0; 4],
    };
    assert!(zero_rate.resample_linear(16_000).is_err());
}

#[test]
fn malformed_wav_headers_are_rejected_without_panicking() {
    let bad: &[&[u8]] = &[
        b"",
        b"RIFF",
        b"RIFF\x24\x00\x00\x00WAVE",
        b"RIFF\xff\xff\xff\xffWAVE",
        // fmt chunk truncated.
        b"RIFF\x1c\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00",
        // unsupported format tag / bit depth / channels=0 / rate=0
        b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x07\x00\x01\x00\x40\x1f\x00\x00\x80\x3e\x00\x00\x02\x00\x10\x00data\x00\x00\x00\x00",
        b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x00\x00\x40\x1f\x00\x00\x80\x3e\x00\x00\x00\x00\x10\x00data\x00\x00\x00\x00",
        b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x02\x00\x10\x00data\x00\x00\x00\x00",
        // data frame not whole.
        b"RIFF\x28\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x40\x1f\x00\x00\x80\x3e\x00\x00\x02\x00\x10\x00data\x02\x00\x00\x00\x00",
        // chunk size overflow.
        b"RIFF\x24\x00\x00\x00WAVEfmt \xff\xff\xff\xff\x01\x00",
    ];
    for input in bad {
        assert!(
            Wav::decode(input).is_err(),
            "malformed WAV decoded ({} bytes)",
            input.len()
        );
    }
    // Valid fixtures decode and re-encode to valid WAV.
    for name in [
        "tone_16k_mono.wav",
        "stereo_8k_24bit.wav",
        "u8_8k.wav",
        "float32_16k.wav",
    ] {
        let w = Wav::decode(&fixture(name)).unwrap_or_else(|e| panic!("{}: {}", name, e));
        assert!(w.frames() > 0);
        let enc = w.encode_pcm16();
        let back = Wav::decode(&enc).expect("encoded WAV must decode");
        assert_eq!(back.channels, w.channels);
        assert_eq!(back.sample_rate, w.sample_rate);
        assert_eq!(back.samples.len(), w.samples.len());
    }
}

#[test]
fn seeded_wav_mutations_never_panic_and_resampling_is_bounded() {
    let seeds: Vec<Vec<u8>> = [
        "tone_16k_mono.wav",
        "stereo_8k_24bit.wav",
        "u8_8k.wav",
        "float32_16k.wav",
    ]
    .iter()
    .map(|n| fixture(n))
    .collect();
    let alphabet = b"RIFFWAVEfmt data\x00\x01\x02\x03\x04\x08\x10\x20\x40\x7f\x80\xff\xff\xff\xff";
    let mut rng = Rng::new(0x5741_5600_0000_0013);
    let mut accepted = 0usize;
    for _ in 0..2_500 {
        let seed = &seeds[rng.below(seeds.len())];
        let bytes = mutate(&mut rng, seed, alphabet, 5);
        // High byte mutations can inflate sample_rate; only exercise decoding
        // and encoding here (resampling a mutated rate could legitimately be
        // large while still under the cap).
        if let Ok(w) = Wav::decode(&bytes) {
            accepted += 1;
            assert!(w.channels > 0 && w.sample_rate > 0);
            assert_eq!(w.samples.len() % w.channels as usize, 0);
            let enc = w.encode_pcm16();
            assert!(enc.len() >= 44);
            let _ = Wav::decode(&enc);
            // Resample to a modest target rate where the frame count is tiny.
            let target = 8_000u32;
            let est = (w.frames() as f64) * target as f64 / w.sample_rate as f64;
            if est.is_finite() && est < 100_000.0 {
                match w.resample_linear(target) {
                    Ok(r) => {
                        assert_eq!(r.sample_rate, target);
                        assert_eq!(r.channels, w.channels);
                        assert_eq!(r.samples.len() % r.channels.max(1) as usize, 0);
                    }
                    Err(e) => assert!(matches!(e, MediaError::Format(_))),
                }
            }
        }
    }
    assert!(accepted > 50, "only {} mutated WAVs decoded", accepted);
}

#[test]
fn zlib_and_raw_inflate_fuzz_never_panics_or_exceeds_output_cap() {
    // Hand-crafted hostile streams: bogus block type, truncated stored/fixed/
    // dynamic headers, bad Huffman tables, overflowing lengths.
    let hostile: &[&[u8]] = &[
        &[],
        &[0x00],
        &[0x78, 0x9c],
        &[0x78, 0x9c, 0x00],
        &[0x78, 0x9c, 0x06],
        &[0x78, 0x9c, 0x05, 0x00, 0x00, 0x00, 0xff, 0xff],
        &[0x78, 0x9c, 0x01, 0xff, 0xff, 0x00, 0x00, 0x00, 0x00, 0x00],
        &[0x78, 0x9c, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
        &[0x78, 0x9c, 0x04, 0xff, 0xff, 0xff],
        &[0x78, 0x9c, 0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00],
        &[0x78, 0x9c, 0xed, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff],
    ];
    for input in hostile {
        assert!(zlib_decompress(input, 4096).is_err());
    }
    // Raw inflate without zlib wrapper: btype 3 is invalid.
    assert!(inflate(&[0x06], 1024).is_err());
    assert!(inflate(&[], 1024).is_err());
    // A stored block declaring more length than available.
    assert!(inflate(&[0x01, 0x10, 0x00, 0xff, 0xef, 0x41], 1024).is_err());

    let payload: Vec<u8> = (0..2_000u32)
        .flat_map(|i| ((i * 37) % 251).to_le_bytes())
        .collect();
    let compressed = zlib_compress_stored(&payload);
    assert_eq!(
        zlib_decompress(&compressed, payload.len()).unwrap(),
        payload
    );
    // Output cap is enforced rather than silently truncating.
    assert!(zlib_decompress(&compressed, payload.len() - 1).is_err());

    let alphabet = b"\x78\x9c\x01\x00\xff\x00\x05\x06\x03\x04\xed\xc0\x80\x7f\x10\x20";
    let mut rng = Rng::new(0x2f1a_7e00_0000_0512);
    for _ in 0..1_500 {
        // Fresh valid stored stream each iteration, then mutate it. This
        // exercises both the success path (exact output + Adler-32) and the
        // rejection paths on hostile variants.
        let n = rng.below(96);
        let data: Vec<u8> = (0..n).map(|_| rng.next() as u8).collect();
        let valid = zlib_compress_stored(&data);
        assert_eq!(zlib_decompress(&valid, n).unwrap(), data);
        // Raw DEFLATE payload without the 2-byte zlib header / 4-byte Adler.
        let raw = &valid[2..valid.len() - 4];
        assert_eq!(inflate(raw, n).unwrap(), data);
        let bytes = mutate(&mut rng, &valid, alphabet, 5);
        for cap in [0usize, 1, 16, 256, 4096, n] {
            if let Ok(out) = zlib_decompress(&bytes, cap) {
                assert!(out.len() <= cap, "output {} exceeds cap {}", out.len(), cap);
            }
        }
        let raw_mut = mutate(&mut rng, raw, alphabet, 5);
        if let Ok(out) = inflate(&raw_mut, 4096) {
            assert!(out.len() <= 4096);
        }
    }

    // Random bytes with a valid zlib header never panic.
    for _ in 0..1_000 {
        let len = rng.below(64);
        let mut bytes = vec![0x78, 0x9c];
        for _ in 0..len {
            bytes.push(rng.next() as u8);
        }
        if let Ok(out) = zlib_decompress(&bytes, 1024) {
            assert!(out.len() <= 1024);
        }
    }
}
