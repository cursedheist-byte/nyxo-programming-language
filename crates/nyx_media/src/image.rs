//! Image decoding (PNG, BMP, PPM/PGM), encoding (PNG, PPM) and preprocessing
//! (resize, crop, grayscale, tensor conversion, patchification).
//!
//! Images are stored as 8-bit interleaved row-major pixels `[H, W, C]` with
//! `C` in `1..=4`.  PNG support covers non-interlaced 8-bit images of colour
//! types 0 (gray), 2 (RGB), 3 (palette, optional tRNS), 4 (gray+alpha) and 6
//! (RGBA).  16-bit and sub-byte PNGs, Adam7 interlacing and JPEG are rejected
//! with explicit errors rather than silently approximated.

use crate::inflate::{crc32, zlib_decompress, Adler32};
use crate::{MediaError, Result};
use nyx_tensor::{DType, Tensor};

/// Maximum accepted pixel count for a single image (100 megapixels).
pub const MAX_IMAGE_PIXELS: usize = 100_000_000;

/// 8-bit image with interleaved channels.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Image {
    width: usize,
    height: usize,
    channels: u8,
    data: Vec<u8>,
}

impl Image {
    pub fn new(width: usize, height: usize, channels: u8, data: Vec<u8>) -> Result<Image> {
        if width == 0 || height == 0 {
            return Err(MediaError::Format(
                "image dimensions must be positive".to_string(),
            ));
        }
        if channels == 0 || channels > 4 {
            return Err(MediaError::Format(format!(
                "image channels must be 1..=4, got {}",
                channels
            )));
        }
        let pixels = width
            .checked_mul(height)
            .filter(|p| *p <= MAX_IMAGE_PIXELS)
            .ok_or_else(|| MediaError::Format("image dimensions are too large".to_string()))?;
        let expect = pixels
            .checked_mul(channels as usize)
            .ok_or_else(|| MediaError::Format("image byte size overflow".to_string()))?;
        if data.len() != expect {
            return Err(MediaError::Format(format!(
                "image data has {} bytes but {}x{}x{} requires {}",
                data.len(),
                width,
                height,
                channels,
                expect
            )));
        }
        Ok(Image {
            width,
            height,
            channels,
            data,
        })
    }

    pub fn rgb(width: usize, height: usize, data: Vec<u8>) -> Result<Image> {
        Image::new(width, height, 3, data)
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn height(&self) -> usize {
        self.height
    }

    pub fn channels(&self) -> u8 {
        self.channels
    }

    pub fn data(&self) -> &[u8] {
        &self.data
    }

    pub fn data_mut(&mut self) -> &mut [u8] {
        &mut self.data
    }

    pub fn pixel(&self, x: usize, y: usize) -> Option<&[u8]> {
        if x >= self.width || y >= self.height {
            return None;
        }
        let c = self.channels as usize;
        let off = (y * self.width + x) * c;
        Some(&self.data[off..off + c])
    }

    /// Decode an image by sniffing PNG, BMP or PPM/PGM magic bytes.
    pub fn decode(bytes: &[u8]) -> Result<Image> {
        if bytes.len() >= 8 && bytes[..8] == [137, 80, 78, 71, 13, 10, 26, 10] {
            Image::decode_png(bytes)
        } else if bytes.len() >= 2 && &bytes[..2] == b"BM" {
            Image::decode_bmp(bytes)
        } else if bytes.len() >= 2 && bytes[0] == b'P' && (bytes[1] == b'6' || bytes[1] == b'5') {
            Image::decode_ppm(bytes)
        } else {
            Err(MediaError::Unsupported(
                "unrecognised image format (supported: PNG, BMP, PPM/PGM)".to_string(),
            ))
        }
    }

    pub fn decode_file(path: impl AsRef<std::path::Path>) -> Result<Image> {
        let bytes = std::fs::read(path.as_ref()).map_err(|e| {
            MediaError::Io(format!("cannot read '{}': {}", path.as_ref().display(), e))
        })?;
        Image::decode(&bytes)
    }

    pub fn decode_png(bytes: &[u8]) -> Result<Image> {
        decode_png_impl(bytes)
    }

    pub fn decode_bmp(bytes: &[u8]) -> Result<Image> {
        decode_bmp_impl(bytes)
    }

    pub fn decode_ppm(bytes: &[u8]) -> Result<Image> {
        decode_ppm_impl(bytes)
    }

    /// Encode as 8-bit PNG (stored-block zlib, filter 0 scanlines).
    pub fn encode_png(&self) -> Vec<u8> {
        encode_png_impl(self)
    }

    /// Encode as binary PPM (3 channels) or PGM (1 channel).
    pub fn encode_ppm(&self) -> Result<Vec<u8>> {
        match self.channels {
            1 => {
                let mut out = format!("P5\n{} {}\n255\n", self.width, self.height).into_bytes();
                out.extend_from_slice(&self.data);
                Ok(out)
            }
            3 => {
                let mut out = format!("P6\n{} {}\n255\n", self.width, self.height).into_bytes();
                out.extend_from_slice(&self.data);
                Ok(out)
            }
            n => Err(MediaError::Unsupported(format!(
                "PPM/PGM encoding supports 1 or 3 channels, got {}",
                n
            ))),
        }
    }

    /// Convert to 3-channel RGB (gray is replicated; alpha is dropped).
    pub fn to_rgb(&self) -> Image {
        match self.channels {
            3 => self.clone(),
            1 => {
                let mut out = Vec::with_capacity(self.data.len() * 3);
                for &v in &self.data {
                    out.extend_from_slice(&[v, v, v]);
                }
                Image::rgb(self.width, self.height, out).unwrap()
            }
            2 => {
                let mut out = Vec::with_capacity(self.width * self.height * 3);
                for px in self.data.chunks_exact(2) {
                    out.extend_from_slice(&[px[0], px[0], px[0]]);
                }
                Image::rgb(self.width, self.height, out).unwrap()
            }
            4 => {
                let mut out = Vec::with_capacity(self.width * self.height * 3);
                for px in self.data.chunks_exact(4) {
                    out.extend_from_slice(&px[..3]);
                }
                Image::rgb(self.width, self.height, out).unwrap()
            }
            n => unreachable!("channels validated to 0..=4, got {}", n),
        }
    }

    /// ITU-R BT.601 luma conversion to a single-channel 8-bit image.
    /// `Y = round(0.299 R + 0.587 G + 0.114 B)`.
    pub fn to_grayscale(&self) -> Image {
        match self.channels {
            1 => self.clone(),
            3 => {
                let mut out = Vec::with_capacity(self.width * self.height);
                for px in self.data.chunks_exact(3) {
                    let y = 0.299 * px[0] as f32 + 0.587 * px[1] as f32 + 0.114 * px[2] as f32;
                    out.push((y + 0.5).floor().clamp(0.0, 255.0) as u8);
                }
                Image::new(self.width, self.height, 1, out).unwrap()
            }
            _ => {
                let rgb = self.to_rgb();
                let mut out = Vec::with_capacity(rgb.width * rgb.height);
                for px in rgb.data.chunks_exact(3) {
                    let y = 0.299 * px[0] as f32 + 0.587 * px[1] as f32 + 0.114 * px[2] as f32;
                    out.push((y + 0.5).floor().clamp(0.0, 255.0) as u8);
                }
                Image::new(rgb.width, rgb.height, 1, out).unwrap()
            }
        }
    }

    pub fn resize_nearest(&self, new_w: usize, new_h: usize) -> Result<Image> {
        if new_w == 0 || new_h == 0 {
            return Err(MediaError::Format(
                "resize target dimensions must be positive".to_string(),
            ));
        }
        let c = self.channels as usize;
        let mut out = vec![0u8; new_w * new_h * c];
        for y in 0..new_h {
            let sy = (((y as f64 + 0.5) * self.height as f64 / new_h as f64).floor() as usize)
                .min(self.height - 1);
            for x in 0..new_w {
                let sx = (((x as f64 + 0.5) * self.width as f64 / new_w as f64).floor() as usize)
                    .min(self.width - 1);
                let src = (sy * self.width + sx) * c;
                let dst = (y * new_w + x) * c;
                out[dst..dst + c].copy_from_slice(&self.data[src..src + c]);
            }
        }
        Image::new(new_w, new_h, self.channels, out)
    }

    /// Bilinear resize with half-pixel centres:
    /// `src = (dst + 0.5) * (src_size / dst_size) - 0.5`, clamped to the image,
    /// each channel rounded to nearest with ties away from zero.
    pub fn resize_bilinear(&self, new_w: usize, new_h: usize) -> Result<Image> {
        if new_w == 0 || new_h == 0 {
            return Err(MediaError::Format(
                "resize target dimensions must be positive".to_string(),
            ));
        }
        let c = self.channels as usize;
        let w = self.width;
        let h = self.height;
        let mut out = vec![0u8; new_w * new_h * c];
        let sx_scale = w as f64 / new_w as f64;
        let sy_scale = h as f64 / new_h as f64;
        for y in 0..new_h {
            let fy = (y as f64 + 0.5) * sy_scale - 0.5;
            let y0f = fy.floor();
            let wy = (fy - y0f) as f32;
            let y0 = y0f.clamp(0.0, (h - 1) as f64) as usize;
            let y1 = (y0f + 1.0).clamp(0.0, (h - 1) as f64) as usize;
            for x in 0..new_w {
                let fx = (x as f64 + 0.5) * sx_scale - 0.5;
                let x0f = fx.floor();
                let wx = (fx - x0f) as f32;
                let x0 = x0f.clamp(0.0, (w - 1) as f64) as usize;
                let x1 = (x0f + 1.0).clamp(0.0, (w - 1) as f64) as usize;
                let p00 = (y0 * w + x0) * c;
                let p01 = (y0 * w + x1) * c;
                let p10 = (y1 * w + x0) * c;
                let p11 = (y1 * w + x1) * c;
                let dst = (y * new_w + x) * c;
                for ch in 0..c {
                    let top =
                        self.data[p00 + ch] as f32 * (1.0 - wx) + self.data[p01 + ch] as f32 * wx;
                    let bot =
                        self.data[p10 + ch] as f32 * (1.0 - wx) + self.data[p11 + ch] as f32 * wx;
                    let v = top * (1.0 - wy) + bot * wy;
                    out[dst + ch] = (v + 0.5).floor().clamp(0.0, 255.0) as u8;
                }
            }
        }
        Image::new(new_w, new_h, self.channels, out)
    }

    /// Centre crop to `crop_w x crop_h` (errors when the crop exceeds the image).
    pub fn center_crop(&self, crop_w: usize, crop_h: usize) -> Result<Image> {
        if crop_w == 0 || crop_h == 0 || crop_w > self.width || crop_h > self.height {
            return Err(MediaError::Format(format!(
                "cannot centre-crop {}x{} from {}x{}",
                crop_w, crop_h, self.width, self.height
            )));
        }
        let x0 = (self.width - crop_w) / 2;
        let y0 = (self.height - crop_h) / 2;
        let c = self.channels as usize;
        let mut out = Vec::with_capacity(crop_w * crop_h * c);
        for y in 0..crop_h {
            let start = ((y0 + y) * self.width + x0) * c;
            out.extend_from_slice(&self.data[start..start + crop_w * c]);
        }
        Image::new(crop_w, crop_h, self.channels, out)
    }

    /// Convert to a float32 tensor `[C, H, W]` in `[0, 1]` (no normalisation).
    pub fn to_tensor(&self) -> Result<Tensor> {
        let c = self.channels as usize;
        let hw = self.width * self.height;
        let mut out = vec![0f32; c * hw];
        for (i, &v) in self.data.iter().enumerate() {
            let pixel = i / c;
            let ch = i % c;
            out[ch * hw + pixel] = v as f32 / 255.0;
        }
        Tensor::from_slice_f32(&[c, self.height, self.width], &out).map_err(MediaError::from)
    }

    /// Convert to a normalised float32 tensor `[C, H, W]`:
    /// `(pixel / 255 - mean[c]) / std[c]`.
    pub fn to_tensor_normalized(&self, mean: &[f32], std: &[f32]) -> Result<Tensor> {
        let c = self.channels as usize;
        if mean.len() != c || std.len() != c {
            return Err(MediaError::Format(format!(
                "normalisation expects {} mean/std values, got {} / {}",
                c,
                mean.len(),
                std.len()
            )));
        }
        if std.iter().any(|s| *s == 0.0) {
            return Err(MediaError::Format(
                "normalisation std must be non-zero".to_string(),
            ));
        }
        let hw = self.width * self.height;
        let mut out = vec![0f32; c * hw];
        for (i, &v) in self.data.iter().enumerate() {
            let pixel = i / c;
            let ch = i % c;
            out[ch * hw + pixel] = (v as f32 / 255.0 - mean[ch]) / std[ch];
        }
        Tensor::from_slice_f32(&[c, self.height, self.width], &out).map_err(MediaError::from)
    }

    /// Split into non-overlapping `patch x patch` patches in row-major order.
    /// Returns a tensor `[num_patches, C, patch, patch]` in `[0, 1]`.
    pub fn patchify(&self, patch: usize) -> Result<Tensor> {
        if patch == 0 || self.height % patch != 0 || self.width % patch != 0 {
            return Err(MediaError::Format(format!(
                "patch size {} must divide image dimensions {}x{}",
                patch, self.width, self.height
            )));
        }
        let c = self.channels as usize;
        let gh = self.height / patch;
        let gw = self.width / patch;
        let n = gh * gw;
        let mut out = vec![0f32; n * c * patch * patch];
        let mut idx = 0usize;
        for py in 0..gh {
            for px in 0..gw {
                for ch in 0..c {
                    for dy in 0..patch {
                        for dx in 0..patch {
                            let src = ((py * patch + dy) * self.width + (px * patch + dx)) * c + ch;
                            out[idx] = self.data[src] as f32 / 255.0;
                            idx += 1;
                        }
                    }
                }
            }
        }
        Tensor::from_slice_f32(&[n, c, patch, patch], &out).map_err(MediaError::from)
    }
}

// ---------------------------------------------------------------------------
// PNG
// ---------------------------------------------------------------------------

const PNG_SIG: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];

fn be_u32(b: &[u8], off: usize) -> u32 {
    u32::from_be_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

fn decode_png_impl(bytes: &[u8]) -> Result<Image> {
    if bytes.len() < 8 || bytes[..8] != PNG_SIG {
        return Err(MediaError::Format("not a PNG file".to_string()));
    }
    struct Header {
        width: usize,
        height: usize,
        color_type: u8,
        bit_depth: u8,
        /// Bytes per complete pixel for scanline filtering (`>= 1`).
        bpp: usize,
        /// Scanline byte count excluding the filter byte.
        stride: usize,
    }
    let mut header: Option<Header> = None;
    let mut palette: Option<Vec<[u8; 3]>> = None;
    let mut trns: Option<Vec<u8>> = None;
    let mut idat: Vec<u8> = Vec::new();
    let mut saw_iend = false;
    let mut pos = 8usize;
    while pos + 12 <= bytes.len() {
        let len = be_u32(bytes, pos) as usize;
        if len > 0x7fff_ffff || pos + 12 + len > bytes.len() {
            return Err(MediaError::Format(
                "PNG chunk length exceeds file size".to_string(),
            ));
        }
        let ctype = &bytes[pos + 4..pos + 8];
        let data = &bytes[pos + 8..pos + 8 + len];
        let stored_crc = be_u32(bytes, pos + 8 + len);
        let actual_crc = crc32(&bytes[pos + 4..pos + 8 + len]);
        if stored_crc != actual_crc {
            return Err(MediaError::Format(format!(
                "PNG chunk '{}' CRC mismatch",
                String::from_utf8_lossy(ctype)
            )));
        }
        pos += 12 + len;
        match ctype {
            b"IHDR" => {
                if header.is_some() || data.len() != 13 {
                    return Err(MediaError::Format("invalid PNG IHDR chunk".to_string()));
                }
                let width = be_u32(data, 0) as usize;
                let height = be_u32(data, 4) as usize;
                if width == 0 || height == 0 {
                    return Err(MediaError::Format(
                        "PNG dimensions must be positive".to_string(),
                    ));
                }
                let pixels = width
                    .checked_mul(height)
                    .filter(|p| *p <= MAX_IMAGE_PIXELS)
                    .ok_or_else(|| {
                        MediaError::Format("PNG dimensions exceed the pixel limit".to_string())
                    })?;
                let bit_depth = data[8];
                let color_type = data[9];
                let compression = data[10];
                let filter = data[11];
                let interlace = data[12];
                if compression != 0 || filter != 0 {
                    return Err(MediaError::Unsupported(
                        "PNG compression/filter method must be 0 (deflate/adaptive)".to_string(),
                    ));
                }
                if interlace != 0 {
                    return Err(MediaError::Unsupported(
                        "interlaced (Adam7) PNG is not supported".to_string(),
                    ));
                }
                let channels: usize = match color_type {
                    0 => 1,
                    2 => 3,
                    3 => 1,
                    4 => 2,
                    6 => 4,
                    other => {
                        return Err(MediaError::Format(format!(
                            "invalid PNG colour type {}",
                            other
                        )))
                    }
                };
                let depth_ok = match color_type {
                    0 => matches!(bit_depth, 1 | 2 | 4 | 8),
                    3 => matches!(bit_depth, 1 | 2 | 4 | 8),
                    2 | 4 | 6 => bit_depth == 8,
                    _ => false,
                };
                if !depth_ok {
                    return Err(MediaError::Unsupported(format!(
                        "PNG colour type {} with bit depth {} is not supported",
                        color_type, bit_depth
                    )));
                }
                let bits_per_pixel = channels * bit_depth as usize;
                let bpp = ((bits_per_pixel + 7) / 8).max(1);
                let stride = (width * bits_per_pixel + 7) / 8;
                if stride.saturating_mul(height) > 400_000_000 {
                    return Err(MediaError::Format("PNG payload is too large".to_string()));
                }
                let _ = pixels;
                header = Some(Header {
                    width,
                    height,
                    color_type,
                    bit_depth,
                    bpp,
                    stride,
                });
            }
            b"PLTE" => {
                if data.len() % 3 != 0 || data.is_empty() || data.len() > 768 {
                    return Err(MediaError::Format("invalid PNG PLTE chunk".to_string()));
                }
                let mut pal = Vec::with_capacity(data.len() / 3);
                for px in data.chunks_exact(3) {
                    pal.push([px[0], px[1], px[2]]);
                }
                palette = Some(pal);
            }
            b"tRNS" => {
                trns = Some(data.to_vec());
            }
            b"IDAT" => {
                idat.extend_from_slice(data);
            }
            b"IEND" => {
                saw_iend = true;
                break;
            }
            _ => {
                // Unknown critical chunks must be rejected; ancillary chunks
                // (lowercase first letter) are skipped.
                if ctype[0].is_ascii_uppercase() {
                    return Err(MediaError::Unsupported(format!(
                        "unsupported critical PNG chunk '{}'",
                        String::from_utf8_lossy(ctype)
                    )));
                }
            }
        }
    }
    let hdr = header.ok_or_else(|| MediaError::Format("PNG has no IHDR chunk".to_string()))?;
    if !saw_iend {
        return Err(MediaError::Format(
            "PNG is truncated (missing IEND)".to_string(),
        ));
    }
    let stride = hdr.stride;
    let raw_len = (stride + 1)
        .checked_mul(hdr.height)
        .ok_or_else(|| MediaError::Format("PNG raw size overflow".to_string()))?;
    if idat.is_empty() {
        return Err(MediaError::Format("PNG has no IDAT data".to_string()));
    }
    if idat.len() > raw_len + raw_len / 8 + (1 << 20) {
        return Err(MediaError::Format(
            "PNG compressed data is implausibly large".to_string(),
        ));
    }
    let raw = zlib_decompress(&idat, raw_len).map_err(MediaError::Format)?;
    // Unfilter scanlines with filter-specialised row loops.
    let mut recon = vec![0u8; hdr.height * stride];
    let bpp = hdr.bpp;
    for y in 0..hdr.height {
        let src_off = y * (stride + 1);
        let filter = raw[src_off];
        let row = &raw[src_off + 1..src_off + 1 + stride];
        let (prev_rows, cur_rows) = recon.split_at_mut(y * stride);
        let prev: Option<&[u8]> = if y > 0 {
            Some(&prev_rows[(y - 1) * stride..y * stride])
        } else {
            None
        };
        let cur = &mut cur_rows[..stride];
        unfilter_row(filter, bpp, row, prev, cur)?;
    }
    // Expand to interleaved 8-bit pixels.
    let pixels = hdr.width * hdr.height;
    if trns.is_some() && hdr.color_type != 3 {
        return Err(MediaError::Unsupported(
            "PNG tRNS transparency is only supported for palette images".to_string(),
        ));
    }
    // Extract sub-byte sample `x` from a packed scanline.
    let sub_byte = |row: &[u8], x: usize, depth: u8| -> u8 {
        let bits = x * depth as usize;
        let byte = row[bits / 8];
        let shift = 8 - depth as usize - (bits % 8);
        (byte >> shift) & ((1u16 << depth) - 1) as u8
    };
    let (channels, out): (u8, Vec<u8>) = match hdr.color_type {
        0 if hdr.bit_depth == 8 => (1, recon),
        0 => {
            let depth = hdr.bit_depth;
            let max = ((1u16 << depth) - 1) as u32;
            let mut out = Vec::with_capacity(pixels);
            for y in 0..hdr.height {
                let row = &recon[y * stride..(y + 1) * stride];
                for x in 0..hdr.width {
                    let v = sub_byte(row, x, depth) as u32;
                    out.push((v * 255 / max) as u8);
                }
            }
            (1, out)
        }
        2 => (3, recon),
        4 => (2, recon),
        6 => (4, recon),
        3 => {
            let pal = palette
                .as_ref()
                .ok_or_else(|| MediaError::Format("palette PNG has no PLTE chunk".to_string()))?;
            if trns.as_ref().map(|t| t.len() > pal.len()).unwrap_or(false) {
                return Err(MediaError::Format(
                    "PNG tRNS has more entries than the palette".to_string(),
                ));
            }
            let alpha = trns.as_ref();
            let has_alpha = alpha.map(|t| !t.is_empty()).unwrap_or(false);
            let mut out = Vec::with_capacity(pixels * if has_alpha { 4 } else { 3 });
            let depth = hdr.bit_depth;
            for y in 0..hdr.height {
                let row = &recon[y * stride..(y + 1) * stride];
                for x in 0..hdr.width {
                    let idx = if depth == 8 {
                        row[x] as usize
                    } else {
                        sub_byte(row, x, depth) as usize
                    };
                    let rgb = *pal.get(idx).ok_or_else(|| {
                        MediaError::Format(format!("PNG palette index {} out of range", idx))
                    })?;
                    out.extend_from_slice(&rgb);
                    if has_alpha {
                        out.push(alpha.unwrap().get(idx).copied().unwrap_or(255));
                    }
                }
            }
            (if has_alpha { 4 } else { 3 }, out)
        }
        other => {
            return Err(MediaError::Unsupported(format!(
                "PNG colour type {} is not supported",
                other
            )))
        }
    };
    Image::new(hdr.width, hdr.height, channels, out)
}

fn unfilter_row(
    filter: u8,
    bpp: usize,
    row: &[u8],
    prev: Option<&[u8]>,
    cur: &mut [u8],
) -> Result<()> {
    let stride = row.len();
    match filter {
        0 => cur.copy_from_slice(row),
        1 => {
            // Sub: each byte lane (mod bpp) is an independent prefix sum.
            let head = bpp.min(stride);
            cur[..head].copy_from_slice(&row[..head]);
            match bpp {
                1 => {
                    let mut acc = cur[0];
                    for i in 1..stride {
                        acc = row[i].wrapping_add(acc);
                        cur[i] = acc;
                    }
                }
                2 => {
                    let mut a0 = cur[0];
                    let mut a1 = cur[1];
                    let mut i = 2;
                    while i < stride {
                        a0 = row[i].wrapping_add(a0);
                        a1 = row[i + 1].wrapping_add(a1);
                        cur[i] = a0;
                        cur[i + 1] = a1;
                        i += 2;
                    }
                }
                3 => {
                    let mut a0 = cur[0];
                    let mut a1 = cur[1];
                    let mut a2 = cur[2];
                    let mut i = 3;
                    while i < stride {
                        a0 = row[i].wrapping_add(a0);
                        a1 = row[i + 1].wrapping_add(a1);
                        a2 = row[i + 2].wrapping_add(a2);
                        cur[i] = a0;
                        cur[i + 1] = a1;
                        cur[i + 2] = a2;
                        i += 3;
                    }
                }
                4 => {
                    let mut a0 = cur[0];
                    let mut a1 = cur[1];
                    let mut a2 = cur[2];
                    let mut a3 = cur[3];
                    let mut i = 4;
                    while i < stride {
                        a0 = row[i].wrapping_add(a0);
                        a1 = row[i + 1].wrapping_add(a1);
                        a2 = row[i + 2].wrapping_add(a2);
                        a3 = row[i + 3].wrapping_add(a3);
                        cur[i] = a0;
                        cur[i + 1] = a1;
                        cur[i + 2] = a2;
                        cur[i + 3] = a3;
                        i += 4;
                    }
                }
                _ => {
                    for i in bpp..stride {
                        cur[i] = row[i].wrapping_add(cur[i - bpp]);
                    }
                }
            }
        }
        2 => match prev {
            Some(p) => {
                for i in 0..stride {
                    cur[i] = row[i].wrapping_add(p[i]);
                }
            }
            None => cur.copy_from_slice(row),
        },
        3 => match prev {
            Some(p) => {
                let head = bpp.min(stride);
                for i in 0..head {
                    cur[i] = row[i].wrapping_add(p[i] >> 1);
                }
                for i in bpp..stride {
                    let a = cur[i - bpp] as u16;
                    let b = p[i] as u16;
                    cur[i] = row[i].wrapping_add(((a + b) >> 1) as u8);
                }
            }
            None => {
                let head = bpp.min(stride);
                cur[..head].copy_from_slice(&row[..head]);
                for i in bpp..stride {
                    cur[i] = row[i].wrapping_add(cur[i - bpp] >> 1);
                }
            }
        },
        4 => match prev {
            Some(p) => {
                let head = bpp.min(stride);
                // With a = 0 and c = 0, Paeth(a, b, c) reduces to b.
                for i in 0..head {
                    cur[i] = row[i].wrapping_add(p[i]);
                }
                for i in bpp..stride {
                    let a = cur[i - bpp];
                    let b = p[i];
                    let c = p[i - bpp];
                    cur[i] = row[i].wrapping_add(paeth(a, b, c));
                }
            }
            None => {
                let head = bpp.min(stride);
                cur[..head].copy_from_slice(&row[..head]);
                for i in bpp..stride {
                    let a = cur[i - bpp];
                    cur[i] = row[i].wrapping_add(paeth(a, 0, 0));
                }
            }
        },
        other => {
            return Err(MediaError::Format(format!(
                "invalid PNG filter type {}",
                other
            )))
        }
    }
    Ok(())
}

fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let p = a as i32 + b as i32 - c as i32;
    let pa = (p - a as i32).abs();
    let pb = (p - b as i32).abs();
    let pc = (p - c as i32).abs();
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

fn encode_png_impl(img: &Image) -> Vec<u8> {
    const STORED_CHUNK: usize = 65_531;
    let color_type: u8 = match img.channels {
        1 => 0,
        2 => 4,
        3 => 2,
        4 => 6,
        _ => unreachable!(),
    };
    let c = img.channels as usize;
    let stride = img.width * c;
    let raw_len = (stride + 1) * img.height;
    let n_blocks = if raw_len == 0 {
        0
    } else {
        (raw_len + STORED_CHUNK - 1) / STORED_CHUNK
    };
    let z_len =
        2 + if raw_len == 0 {
            5
        } else {
            raw_len + n_blocks * 5
        } + 4;
    let mut out = Vec::with_capacity(8 + 25 + 12 + z_len + 12 + 32);
    out.extend_from_slice(&PNG_SIG);
    let mut ihdr = [0u8; 13];
    ihdr[..4].copy_from_slice(&(img.width as u32).to_be_bytes());
    ihdr[4..8].copy_from_slice(&(img.height as u32).to_be_bytes());
    ihdr[8] = 8;
    ihdr[9] = color_type;
    write_chunk(&mut out, b"IHDR", &ihdr);
    // Assemble the IDAT payload (zlib header, stored DEFLATE blocks, Adler-32)
    // directly in the output buffer with no intermediate scanline or zlib copy.
    out.extend_from_slice(&(z_len as u32).to_be_bytes());
    let idat_start = out.len();
    out.extend_from_slice(b"IDAT");
    out.push(0x78);
    out.push(0x01);
    if raw_len == 0 {
        out.extend_from_slice(&[0x01, 0x00, 0x00, 0xff, 0xff]);
        out.extend_from_slice(&1u32.to_be_bytes());
    } else {
        let mut adler = Adler32::new();
        let mut remaining = raw_len;
        let mut row = 0usize;
        let mut col = 0usize; // 0 = filter byte pending, 1..=stride = row bytes
        while remaining > 0 {
            let block_len = remaining.min(STORED_CHUNK);
            let last = block_len == remaining;
            out.push(if last { 1 } else { 0 });
            out.extend_from_slice(&(block_len as u16).to_le_bytes());
            out.extend_from_slice(&(!(block_len as u16)).to_le_bytes());
            let mut left = block_len;
            while left > 0 {
                if col == 0 {
                    out.push(0);
                    adler.update(&[0]);
                    col = 1;
                    left -= 1;
                } else {
                    let data_col = col - 1;
                    let take = left.min(stride - data_col);
                    let src = &img.data[row * stride + data_col..row * stride + data_col + take];
                    out.extend_from_slice(src);
                    adler.update(src);
                    left -= take;
                    col += take;
                    if col == stride + 1 {
                        col = 0;
                        row += 1;
                    }
                }
            }
            remaining -= block_len;
        }
        out.extend_from_slice(&adler.finish().to_be_bytes());
    }
    let crc = crc32(&out[idat_start..]);
    out.extend_from_slice(&crc.to_be_bytes());
    write_chunk(&mut out, b"IEND", &[]);
    out
}

fn write_chunk(out: &mut Vec<u8>, ctype: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(ctype);
    out.extend_from_slice(data);
    let crc = crc32(&out[start..]);
    out.extend_from_slice(&crc.to_be_bytes());
}

// ---------------------------------------------------------------------------
// BMP
// ---------------------------------------------------------------------------

fn decode_bmp_impl(bytes: &[u8]) -> Result<Image> {
    if bytes.len() < 54 || &bytes[..2] != b"BM" {
        return Err(MediaError::Format("not a BMP file".to_string()));
    }
    let le_u16 = |off: usize| u16::from_le_bytes([bytes[off], bytes[off + 1]]);
    let le_u32 = |off: usize| {
        u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
    };
    let le_i32 = |off: usize| {
        i32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
    };
    let data_off = le_u32(10) as usize;
    let dib_size = le_u32(14) as usize;
    if dib_size < 40 || bytes.len() < 14 + dib_size {
        return Err(MediaError::Unsupported(
            "BMP DIB header must be BITMAPINFOHEADER (>= 40 bytes)".to_string(),
        ));
    }
    let width_i = le_i32(18);
    let height_i = le_i32(22);
    if width_i <= 0 || height_i == 0 {
        return Err(MediaError::Unsupported(
            "BMP width/height must be positive (top-down or bottom-up)".to_string(),
        ));
    }
    let top_down = height_i < 0;
    let width = width_i as usize;
    let height = height_i.unsigned_abs() as usize;
    let planes = le_u16(26);
    let bpp = le_u16(28);
    let compression = le_u32(30);
    if planes != 1 {
        return Err(MediaError::Format("BMP planes must be 1".to_string()));
    }
    if compression != 0 {
        return Err(MediaError::Unsupported(format!(
            "BMP compression {} is not supported (only BI_RGB)",
            compression
        )));
    }
    if bpp != 24 && bpp != 32 {
        return Err(MediaError::Unsupported(format!(
            "BMP bit depth {} is not supported (only 24/32-bit BI_RGB)",
            bpp
        )));
    }
    let pixels = width
        .checked_mul(height)
        .filter(|p| *p <= MAX_IMAGE_PIXELS)
        .ok_or_else(|| MediaError::Format("BMP dimensions exceed the pixel limit".to_string()))?;
    let bytes_pp = (bpp / 8) as usize;
    let row_size = (width * bytes_pp + 3) & !3;
    let needed = row_size
        .checked_mul(height)
        .and_then(|n| n.checked_add(data_off))
        .ok_or_else(|| MediaError::Format("BMP size overflow".to_string()))?;
    if needed > bytes.len() {
        return Err(MediaError::Format(
            "BMP pixel data is truncated".to_string(),
        ));
    }
    let _ = pixels;
    let mut out = vec![0u8; width * height * 3];
    for y in 0..height {
        let src_row = if top_down { y } else { height - 1 - y };
        let src = data_off + src_row * row_size;
        for x in 0..width {
            let p = src + x * bytes_pp;
            let dst = (y * width + x) * 3;
            out[dst] = bytes[p + 2];
            out[dst + 1] = bytes[p + 1];
            out[dst + 2] = bytes[p];
        }
    }
    Image::rgb(width, height, out)
}

// ---------------------------------------------------------------------------
// PPM / PGM
// ---------------------------------------------------------------------------

fn decode_ppm_impl(bytes: &[u8]) -> Result<Image> {
    if bytes.len() < 2 || bytes[0] != b'P' || (bytes[1] != b'5' && bytes[1] != b'6') {
        return Err(MediaError::Format("not a PPM/PGM file".to_string()));
    }
    let channels: u8 = if bytes[1] == b'6' { 3 } else { 1 };
    let mut pos = 2usize;
    let mut tokens: Vec<usize> = Vec::with_capacity(3);
    while tokens.len() < 3 {
        // Skip whitespace and comments.
        loop {
            if pos >= bytes.len() {
                return Err(MediaError::Format("truncated PPM header".to_string()));
            }
            let b = bytes[pos];
            if b == b'#' {
                while pos < bytes.len() && bytes[pos] != b'\n' {
                    pos += 1;
                }
            } else if b.is_ascii_whitespace() {
                pos += 1;
            } else {
                break;
            }
        }
        let start = pos;
        let mut v = 0usize;
        while pos < bytes.len() && bytes[pos].is_ascii_digit() {
            v = v
                .checked_mul(10)
                .and_then(|v| v.checked_add((bytes[pos] - b'0') as usize))
                .ok_or_else(|| MediaError::Format("PPM header number overflow".to_string()))?;
            pos += 1;
        }
        if pos == start {
            return Err(MediaError::Format("invalid PPM header token".to_string()));
        }
        tokens.push(v);
    }
    if pos >= bytes.len() || !bytes[pos].is_ascii_whitespace() {
        return Err(MediaError::Format(
            "PPM header missing whitespace before pixel data".to_string(),
        ));
    }
    pos += 1; // exactly one whitespace byte after maxval
    let (width, height, maxval) = (tokens[0], tokens[1], tokens[2]);
    if width == 0 || height == 0 {
        return Err(MediaError::Format(
            "PPM dimensions must be positive".to_string(),
        ));
    }
    if maxval != 255 {
        return Err(MediaError::Unsupported(format!(
            "PPM maxval {} is not supported (only 255)",
            maxval
        )));
    }
    let pixels = width
        .checked_mul(height)
        .filter(|p| *p <= MAX_IMAGE_PIXELS)
        .ok_or_else(|| MediaError::Format("PPM dimensions exceed the pixel limit".to_string()))?;
    let need = pixels
        .checked_mul(channels as usize)
        .ok_or_else(|| MediaError::Format("PPM size overflow".to_string()))?;
    if bytes.len() - pos < need {
        return Err(MediaError::Format(
            "PPM pixel data is truncated".to_string(),
        ));
    }
    Image::new(width, height, channels, bytes[pos..pos + need].to_vec())
}

/// Map an image dtype helper used by callers that build float tensors.
pub fn tensor_f32_shape(img: &Image) -> [usize; 3] {
    [img.channels as usize, img.height, img.width]
}

/// Empty tensor helper kept public for callers that want an explicitly typed
/// buffer without importing `nyx_tensor` directly.
pub fn zeros_f32(shape: &[usize]) -> Tensor {
    Tensor::zeros(shape, DType::F32)
}
