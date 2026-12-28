#!/usr/bin/env python3
"""Generate multimodal fixtures and independent reference fingerprints.

Outputs:
  crates/nyx_media/tests/fixtures/*            small decode round-trip fixtures
  crates/nyx_media/tests/fixtures/expected.json  PIL/numpy reference data
  benchmarks/ai/fixtures/image/photo_1024x768.png   large benchmark image
  benchmarks/ai/fixtures/audio/tone_10s_16k.wav     10 s benchmark waveform

Requires Pillow + NumPy (only for fixture generation / the reference harness;
the NYXO crate itself is dependency-free Rust).  The numpy reference mirrors
the documented NYXO formulas (bilinear half-pixel resize, HTK mel filterbank)
so the comparison measures identical algorithms implemented independently.
"""
import hashlib
import json
import math
import struct
import wave
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent.parent
FIX = REPO / "crates" / "nyx_media" / "tests" / "fixtures"
BIG_IMG = ROOT / "fixtures" / "image"
BIG_AUD = ROOT / "fixtures" / "audio"
FIX.mkdir(parents=True, exist_ok=True)
BIG_IMG.mkdir(parents=True, exist_ok=True)
BIG_AUD.mkdir(parents=True, exist_ok=True)


def pattern_rgb(w, h, seed=0):
    y, x = np.mgrid[0:h, 0:w]
    r = (x * 4 + y * 3 + seed) % 256
    g = (x * 2 + y * 5 + 37 + seed) % 256
    b = ((x ^ y) * 3 + 11 + seed) % 256
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def fp(values):
    v = [float(x) for x in np.asarray(values, dtype=np.float64).ravel()]
    return {"numel": len(v), "first": v[0], "sum": float(sum(v)), "abs_sum": float(sum(abs(x) for x in v))}


expected = {}

# --- RGB / RGBA / gray PNG (PIL compressed -> dynamic Huffman) ------------
rgb = pattern_rgb(64, 48, 1)
Image.fromarray(rgb, "RGB").save(FIX / "rgb_64x48.png")
expected["rgb_64x48.png"] = {
    "width": 64, "height": 48, "channels": 3,
    "sha256": hashlib.sha256(rgb.tobytes()).hexdigest(), "fp": fp(rgb),
}
(FIX / "rgb_64x48.raw").write_bytes(rgb.tobytes())

rgba = np.concatenate([pattern_rgb(32, 24, 5), ((np.mgrid[0:24, 0:32][0] * 8 + np.mgrid[0:24, 0:32][1] * 3) % 256)[..., None].astype(np.uint8)], axis=-1)
Image.fromarray(rgba, "RGBA").save(FIX / "rgba_32x24.png")
expected["rgba_32x24.png"] = {
    "width": 32, "height": 24, "channels": 4,
    "sha256": hashlib.sha256(rgba.tobytes()).hexdigest(), "fp": fp(rgba),
}
(FIX / "rgba_32x24.raw").write_bytes(rgba.tobytes())

gray = ((np.mgrid[0:30, 0:40][1] * 5 + np.mgrid[0:30, 0:40][0] * 7) % 256).astype(np.uint8)
Image.fromarray(gray, "L").save(FIX / "gray_40x30.png")
expected["gray_40x30.png"] = {
    "width": 40, "height": 30, "channels": 1,
    "sha256": hashlib.sha256(gray.tobytes()).hexdigest(), "fp": fp(gray),
}
(FIX / "gray_40x30.raw").write_bytes(gray.tobytes())

# --- palette PNG (with and without tRNS) -----------------------------------
idx = ((np.mgrid[0:24, 0:32][1] + np.mgrid[0:24, 0:32][0]) % 8).astype(np.uint8)
pal = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 0],
                [0, 255, 255], [255, 0, 255], [128, 64, 32], [10, 20, 30]], dtype=np.uint8)
pimg = Image.fromarray(idx, "P")
pimg.putpalette(pal.flatten().tolist())
pimg.save(FIX / "palette_32x24.png")
rgb_from_pal = pal[idx]
expected["palette_32x24.png"] = {
    "width": 32, "height": 24, "channels": 3,
    "sha256": hashlib.sha256(rgb_from_pal.tobytes()).hexdigest(), "fp": fp(rgb_from_pal),
}
(FIX / "palette_32x24.raw").write_bytes(rgb_from_pal.tobytes())

idx2 = ((np.mgrid[0:16, 0:16][1] // 2 + np.mgrid[0:16, 0:16][0] // 2) % 4).astype(np.uint8)
pal2 = np.array([[10, 20, 30], [200, 100, 50], [0, 128, 255], [250, 250, 250]], dtype=np.uint8)
timg = Image.fromarray(idx2, "P")
timg.putpalette(pal2.flatten().tolist())
timg.save(FIX / "palette_trns_16x16.png", transparency=bytes([0, 128, 255, 64]))
rgba_from_pal = np.concatenate([pal2[idx2], np.array([0, 128, 255, 64], dtype=np.uint8)[idx2][..., None]], axis=-1)
expected["palette_trns_16x16.png"] = {
    "width": 16, "height": 16, "channels": 4,
    "sha256": hashlib.sha256(rgba_from_pal.tobytes()).hexdigest(), "fp": fp(rgba_from_pal),
}
(FIX / "palette_trns_16x16.raw").write_bytes(rgba_from_pal.tobytes())

# --- BMP 24/32 and PPM/PGM --------------------------------------------------
bmp_rgb = pattern_rgb(40, 30, 9)
Image.fromarray(bmp_rgb, "RGB").save(FIX / "bmp24_40x30.bmp")
expected["bmp24_40x30.bmp"] = {
    "width": 40, "height": 30, "channels": 3,
    "sha256": hashlib.sha256(bmp_rgb.tobytes()).hexdigest(), "fp": fp(bmp_rgb),
}
(FIX / "bmp24_40x30.raw").write_bytes(bmp_rgb.tobytes())
bmp32 = np.concatenate([pattern_rgb(32, 24, 11), np.full((24, 32, 1), 255, dtype=np.uint8)], axis=-1)
Image.fromarray(bmp32, "RGBA").save(FIX / "bmp32_32x24.bmp")
expected["bmp32_32x24.bmp"] = {
    "width": 32, "height": 24, "channels": 3,
    "sha256": hashlib.sha256(bmp32[..., :3].tobytes()).hexdigest(), "fp": fp(bmp32[..., :3]),
}
(FIX / "bmp32_32x24.raw").write_bytes(bmp32[..., :3].tobytes())
ppm_rgb = pattern_rgb(16, 12, 21)
Image.fromarray(ppm_rgb, "RGB").save(FIX / "ppm_16x12.ppm")
expected["ppm_16x12.ppm"] = {
    "width": 16, "height": 12, "channels": 3,
    "sha256": hashlib.sha256(ppm_rgb.tobytes()).hexdigest(), "fp": fp(ppm_rgb),
}
(FIX / "ppm_16x12.raw").write_bytes(ppm_rgb.tobytes())
pgm = ((np.mgrid[0:12, 0:16][1] * 9 + np.mgrid[0:12, 0:16][0] * 3) % 256).astype(np.uint8)
Image.fromarray(pgm, "L").save(FIX / "pgm_16x12.pgm")
expected["pgm_16x12.pgm"] = {
    "width": 16, "height": 12, "channels": 1,
    "sha256": hashlib.sha256(pgm.tobytes()).hexdigest(), "fp": fp(pgm),
}
(FIX / "pgm_16x12.raw").write_bytes(pgm.tobytes())


def bilinear_resize_np(arr, new_w, new_h):
    """NumPy mirror of nyx_media::image::Image::resize_bilinear."""
    h, w, c = arr.shape
    a = arr.astype(np.float32)
    ys = (np.arange(new_h, dtype=np.float64) + 0.5) * (h / new_h) - 0.5
    xs = (np.arange(new_w, dtype=np.float64) + 0.5) * (w / new_w) - 0.5
    y0f = np.floor(ys)
    wy = (ys - y0f).astype(np.float32)[:, None, None]
    x0f = np.floor(xs)
    wx = (xs - x0f).astype(np.float32)[None, :, None]
    y0 = np.clip(y0f, 0, h - 1).astype(np.int64)
    y1 = np.clip(y0f + 1, 0, h - 1).astype(np.int64)
    x0 = np.clip(x0f, 0, w - 1).astype(np.int64)
    x1 = np.clip(x0f + 1, 0, w - 1).astype(np.int64)
    p00 = a[y0][:, x0]
    p01 = a[y0][:, x1]
    p10 = a[y1][:, x0]
    p11 = a[y1][:, x1]
    one = np.float32(1.0)
    top = p00 * (one - wx) + p01 * wx
    bot = p10 * (one - wx) + p11 * wx
    v = top * (one - wy) + bot * wy
    out = np.clip(np.floor(v + np.float32(0.5)), 0.0, 255.0).astype(np.uint8)
    return out


resized = bilinear_resize_np(rgb, 23, 17)
expected["resize_rgb_64x48_to_23x17"] = {
    "width": 23, "height": 17, "channels": 3, "fp": fp(resized),
}
(FIX / "resize_23x17.raw").write_bytes(resized.tobytes())
resized_down = bilinear_resize_np(rgb, 13, 9)
expected["resize_rgb_64x48_to_13x9"] = {
    "width": 13, "height": 9, "channels": 3, "fp": fp(resized_down),
}
# Nearest mirror for a small case.
ny = ((np.arange(10, dtype=np.float64) + 0.5) * 48 / 10).astype(int)
nx = ((np.arange(13, dtype=np.float64) + 0.5) * 64 / 13).astype(int)
near = rgb[ny][:, nx]
expected["resize_nearest_rgb_64x48_to_13x10"] = {
    "width": 13, "height": 10, "channels": 3,
    "sha256": hashlib.sha256(near.tobytes()).hexdigest(), "fp": fp(near),
}
(FIX / "resize_nearest_13x10.raw").write_bytes(near.tobytes())

# 16-bit grayscale PNG (must be rejected as unsupported, not approximated).
g16 = (np.mgrid[0:8, 0:16][1] * 3000 + 1000).astype(np.uint16)
Image.fromarray(g16).save(FIX / "gray16_16x8.png")
expected["gray16_16x8.png"] = {"unsupported_bit_depth": 16}

# --- Audio fixtures ---------------------------------------------------------
def write_wav_pcm16(path, samples_f32, sr, channels):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(sr)
        vals = [max(-32768, min(32767, int(math.floor(s * 32768.0 + 0.5)))) for s in samples_f32]
        w.writeframes(struct.pack("<%dh" % len(vals), *vals))


def tone(frames, sr, freqs, amps):
    t = np.arange(frames, dtype=np.float64) / sr
    x = np.zeros(frames, dtype=np.float64)
    for f, a in zip(freqs, amps):
        x += a * np.sin(2 * math.pi * f * t)
    return x


sr = 16000
x = tone(sr, sr, [220.0, 440.0, 880.0], [0.4, 0.25, 0.1])
mono16 = [int(math.floor(s * 32768.0 + 0.5)) for s in x]
mono16_f = [v / 32768.0 for v in mono16]
write_wav_pcm16(FIX / "tone_16k_mono.wav", mono16_f, sr, 1)
expected["tone_16k_mono.wav"] = {
    "sample_rate": sr, "channels": 1, "frames": sr,
    "sample_sum": float(sum(mono16_f)), "first_samples": mono16_f[:8],
}

# 24-bit stereo at 8 kHz (hand-written WAV).
sr24 = 8000
frames24 = 400
vals24 = []
for i in range(frames24):
    left = int(0.6 * 8388607 * math.sin(2 * math.pi * 300 * i / sr24))
    right = int(0.3 * 8388607 * math.sin(2 * math.pi * 500 * i / sr24))
    vals24.extend([left, right])


def pcm24_bytes(v):
    if v < 0:
        v += 1 << 24
    return bytes([v & 0xff, (v >> 8) & 0xff, (v >> 16) & 0xff])


data24 = b"".join(pcm24_bytes(v) for v in vals24)
fmt24 = struct.pack("<HHIIHH", 1, 2, sr24, sr24 * 2 * 3, 2 * 3, 24)
wav24 = b"RIFF" + struct.pack("<I", 4 + 8 + len(fmt24) + 8 + len(data24)) + b"WAVE" + b"fmt " + struct.pack("<I", len(fmt24)) + fmt24 + b"data" + struct.pack("<I", len(data24)) + data24
(FIX / "stereo_8k_24bit.wav").write_bytes(wav24)
samples24 = [v / 8388608.0 for v in vals24]
expected["stereo_8k_24bit.wav"] = {
    "sample_rate": sr24, "channels": 2, "frames": frames24,
    "sample_sum": float(sum(samples24)), "first_samples": samples24[:8],
}

# float32 WAV at 16 kHz mono (hand-written, format tag 3).
f32_samples = [0.5 * math.sin(2 * math.pi * 1000 * i / 16000) for i in range(1600)]
f32_data = struct.pack("<%df" % len(f32_samples), *f32_samples)
fmtf = struct.pack("<HHIIHH", 3, 1, 16000, 16000 * 4, 4, 32)
wavf = b"RIFF" + struct.pack("<I", 4 + 8 + len(fmtf) + 8 + len(f32_data)) + b"WAVE" + b"fmt " + struct.pack("<I", len(fmtf)) + fmtf + b"data" + struct.pack("<I", len(f32_data)) + f32_data
(FIX / "float32_16k.wav").write_bytes(wavf)
expected["float32_16k.wav"] = {
    "sample_rate": 16000, "channels": 1, "frames": len(f32_samples),
    "sample_sum": float(sum(f32_samples)), "first_samples": f32_samples[:8],
}

# 8-bit PCM mono.
u8_samples = [128 + int(60 * math.sin(2 * math.pi * 440 * i / 8000)) for i in range(800)]
data8 = bytes(u8_samples)
fmt8 = struct.pack("<HHIIHH", 1, 1, 8000, 8000, 1, 8)
wav8 = b"RIFF" + struct.pack("<I", 4 + 8 + len(fmt8) + 8 + len(data8)) + b"WAVE" + b"fmt " + struct.pack("<I", len(fmt8)) + fmt8 + b"data" + struct.pack("<I", len(data8)) + data8
(FIX / "u8_8k.wav").write_bytes(wav8)
samples8 = [(b - 128) / 128.0 for b in u8_samples]
expected["u8_8k.wav"] = {
    "sample_rate": 8000, "channels": 1, "frames": 800,
    "sample_sum": float(sum(samples8)), "first_samples": samples8[:8],
}


def hann(n):
    if n == 1:
        return np.ones(1, dtype=np.float64)
    i = np.arange(n, dtype=np.float64)
    return 0.5 - 0.5 * np.cos(2 * np.pi * i / (n - 1))


def hz_to_mel(hz):
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def mel_to_hz(mel):
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def mel_filterbank(sr_, n_fft, n_mels, fmin, fmax):
    nyq = sr_ / 2.0
    fmin = min(max(fmin, 0.0), nyq)
    fmax = min(max(fmax, fmin), nyq)
    mmin, mmax = hz_to_mel(fmin), hz_to_mel(fmax)
    pts = mel_to_hz(np.linspace(mmin, mmax, n_mels + 2))
    bins = n_fft // 2 + 1
    fb = np.zeros((n_mels, bins), dtype=np.float64)
    bin_hz = sr_ / n_fft
    for m in range(n_mels):
        left, center, right = pts[m], pts[m + 1], pts[m + 2]
        for k in range(bins):
            f = k * bin_hz
            if left < f <= center and center > left:
                fb[m, k] = (f - left) / (center - left)
            elif center < f < right and right > center:
                fb[m, k] = (right - f) / (right - center)
            fb[m, k] = np.float32(fb[m, k])
    return fb


def logmel_np(samples, sr_, n_fft, hop, n_mels, fmin, fmax):
    x_ = np.asarray(samples, dtype=np.float64)
    win = hann(n_fft)
    frames = 1 + (len(x_) - n_fft) // hop
    bins = n_fft // 2 + 1
    fb = mel_filterbank(sr_, n_fft, n_mels, fmin, fmax)
    out = np.zeros((n_mels, frames), dtype=np.float64)
    for f in range(frames):
        seg = x_[f * hop: f * hop + n_fft] * win
        spec = np.fft.rfft(seg)
        power = (spec.real ** 2 + spec.imag ** 2)
        for m in range(n_mels):
            acc = float(np.sum(power * fb[m]))
            out[m, f] = math.log(max(acc, 1e-10))
    return out


mel_ref = logmel_np(mono16_f, sr, 512, 160, 40, 0.0, 8000.0)
expected["logmel_tone_params"] = {"sample_rate": sr, "n_fft": 512, "hop": 160, "n_mels": 40, "fmin": 0.0, "fmax": 8000.0}
expected["logmel_tone_fp"] = fp(mel_ref)
expected["logmel_tone_frames"] = int(mel_ref.shape[1])

# DCT-II reference for MFCC (n_out = 13) of the log-mel tensor.
def dct_ii_np(mat, n_out):
    n_in, frames_ = mat.shape
    out = np.zeros((n_out, frames_), dtype=np.float64)
    for k in range(n_out):
        sk = math.sqrt(1.0 / n_in) if k == 0 else math.sqrt(2.0 / n_in)
        for f in range(frames_):
            acc = 0.0
            for n in range(n_in):
                acc += mat[n, f] * math.cos(math.pi * k * (n + 0.5) / n_in)
            out[k, f] = acc * sk
    return out


mfcc_ref = dct_ii_np(mel_ref, 13)
expected["mfcc_tone_fp"] = fp(mfcc_ref)

# Linear resample reference: 16 kHz 1 s -> 8 kHz (8000 frames).
def resample_linear_np(samples, src_rate, dst_rate):
    n = len(samples)
    out_n = max(1, int(round(n * dst_rate / src_rate)))
    ratio = src_rate / dst_rate
    out = np.zeros(out_n, dtype=np.float64)
    for i in range(out_n):
        pos = i * ratio
        i0 = min(int(math.floor(pos)), n - 1)
        i1 = min(i0 + 1, n - 1)
        frac = pos - i0
        out[i] = samples[i0] * (1 - frac) + samples[i1] * frac
    return out


rs = resample_linear_np(mono16_f, 16000, 8000)
expected["resample_tone_to_8k_fp"] = fp(rs)

(FIX / "expected.json").write_text(json.dumps(expected, indent=2, sort_keys=True), encoding="utf-8")

# --- Large benchmark fixtures ----------------------------------------------
rng = np.random.default_rng(20261228)
w, h = 1024, 768
yy, xx = np.mgrid[0:h, 0:w]
base = np.stack([
    (np.sin(xx / 37.0) * 70 + np.cos(yy / 23.0) * 50 + 128),
    (np.sin((xx + yy) / 53.0) * 80 + 128),
    (np.cos(xx / 17.0) * 40 + np.sin(yy / 41.0) * 70 + 128),
], axis=-1)
noise = rng.integers(-12, 13, size=(h, w, 3))
big = np.clip(base + noise, 0, 255).astype(np.uint8)
# Add a few large flat regions to exercise LZ77 runs in PNG compression.
big[100:200, 100:300] = [200, 30, 60]
big[400:520, 500:800] = [10, 120, 220]
Image.fromarray(big, "RGB").save(BIG_IMG / "photo_1024x768.png", optimize=False, compress_level=6)
out_rgb = np.asarray(Image.open(BIG_IMG / "photo_1024x768.png").convert("RGB"))
assert np.array_equal(out_rgb, big), "PNG fixture did not round-trip"
resized_big = bilinear_resize_np(big, 256, 192)
resized_big_fp = fp(resized_big)
(BIG_IMG / "photo_1024x768_reference.json").write_text(json.dumps({
    "decode_fp": fp(big),
    "resize_256x192_fp": resized_big_fp,
    "width": w, "height": h,
}, indent=2, sort_keys=True), encoding="utf-8")

# 10 s 16 kHz mono tone with modulation (16-bit PCM).
sr10 = 16000
n10 = 10 * sr10
t = np.arange(n10, dtype=np.float64) / sr10
x10 = (0.35 * np.sin(2 * math.pi * 220 * t)
       + 0.2 * np.sin(2 * math.pi * (440 + 40 * np.sin(2 * math.pi * 0.5 * t)) * t)
       + 0.1 * np.sin(2 * math.pi * 1320 * t) * (1 + 0.5 * np.sin(2 * math.pi * 2 * t)))
x10i = np.floor(x10 * 32768.0 + 0.5).astype(np.int64)
x10i = np.clip(x10i, -32768, 32767)
x10f = x10i.astype(np.float64) / 32768.0
with wave.open(str(BIG_AUD / "tone_10s_16k.wav"), "wb") as wv:
    wv.setnchannels(1)
    wv.setsampwidth(2)
    wv.setframerate(sr10)
    wv.writeframes(x10i.astype("<i2").tobytes())
# Mel reference for the 10 s benchmark signal (80 mels, n_fft 512, hop 160).
mel10 = logmel_np(x10f, sr10, 512, 160, 80, 0.0, 8000.0)
(BIG_AUD / "tone_10s_16k_reference.json").write_text(json.dumps({
    "logmel_80_fp": fp(mel10),
    "n_fft": 512, "hop": 160, "n_mels": 80, "frames": int(mel10.shape[1]),
}, indent=2, sort_keys=True), encoding="utf-8")

print("fixtures written:", len(expected), "expected entries")
print("big image resized fp:", resized_big_fp)
print("big mel fp:", fp(mel10))
