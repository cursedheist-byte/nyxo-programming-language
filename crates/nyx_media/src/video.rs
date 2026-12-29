//! Dependency-free video support: uncompressed AVI (BI_RGB 24-bit)
//! encode/decode, temporal sampling, tensor conversion, patch embeddings and
//! audio/video duration sync.  Compressed codecs are rejected explicitly.

use crate::audio::Wav;
use crate::{MediaError, Result};
use nyx_tensor::Tensor;

/// Upper bound on decoded frames so a malformed header cannot force huge
/// allocations.
pub const MAX_VIDEO_FRAMES: usize = 200_000;

/// A sequence of RGB24 frames at a fixed frame rate.
#[derive(Clone, Debug, PartialEq)]
pub struct Video {
    pub width: usize,
    pub height: usize,
    /// Frames per second (must be finite and positive).
    pub fps: f64,
    /// Row-major RGB frames, each `width * height * 3` bytes.
    pub frames: Vec<Vec<u8>>,
}

fn u16le(b: &[u8], off: usize) -> Option<u16> {
    Some(u16::from_le_bytes([*b.get(off)?, *b.get(off + 1)?]))
}

fn u32le(b: &[u8], off: usize) -> Option<u32> {
    Some(u32::from_le_bytes([
        *b.get(off)?,
        *b.get(off + 1)?,
        *b.get(off + 2)?,
        *b.get(off + 3)?,
    ]))
}

fn fourcc(b: &[u8], off: usize) -> Option<[u8; 4]> {
    let s = b.get(off..off + 4)?;
    Some([s[0], s[1], s[2], s[3]])
}

impl Video {
    pub fn new(width: usize, height: usize, fps: f64, frames: Vec<Vec<u8>>) -> Result<Video> {
        if width == 0 || height == 0 {
            return Err(MediaError::Format(
                "video dimensions must be positive".to_string(),
            ));
        }
        if !(fps.is_finite() && fps > 0.0) {
            return Err(MediaError::Format(format!(
                "video fps must be positive and finite, got {}",
                fps
            )));
        }
        if frames.len() > MAX_VIDEO_FRAMES {
            return Err(MediaError::Format(format!(
                "video has {} frames, limit is {}",
                frames.len(),
                MAX_VIDEO_FRAMES
            )));
        }
        let expect = width
            .checked_mul(height)
            .and_then(|p| p.checked_mul(3))
            .ok_or_else(|| MediaError::Format("video frame size overflow".to_string()))?;
        if let Some((i, _)) = frames.iter().enumerate().find(|(_, f)| f.len() != expect) {
            return Err(MediaError::Format(format!(
                "frame {} has {} bytes, expected {} ({}x{}x3)",
                i,
                frames[i].len(),
                expect,
                width,
                height
            )));
        }
        Ok(Video {
            width,
            height,
            fps,
            frames,
        })
    }

    pub fn num_frames(&self) -> usize {
        self.frames.len()
    }

    pub fn duration_secs(&self) -> f64 {
        self.frames.len() as f64 / self.fps
    }

    /// Decode an uncompressed 24-bit AVI file.
    pub fn decode_avi(bytes: &[u8]) -> Result<Video> {
        decode_avi_impl(bytes)
    }

    pub fn decode_file(path: impl AsRef<std::path::Path>) -> Result<Video> {
        let bytes = std::fs::read(path.as_ref()).map_err(|e| {
            MediaError::Io(format!("cannot read '{}': {}", path.as_ref().display(), e))
        })?;
        Video::decode_avi(&bytes)
    }

    /// Encode as an uncompressed 24-bit AVI (BI_RGB, bottom-up rows).
    pub fn encode_avi(&self) -> Vec<u8> {
        let n = self.frames.len();
        let row = self.width * 3;
        let stride = (row + 1) & !1;
        let frame_bytes = stride * self.height;
        let microsec = (1_000_000.0 / self.fps).round().max(1.0) as u32;

        let mut movi_data: Vec<u8> = Vec::with_capacity(n * (8 + frame_bytes));
        let mut index: Vec<u8> = Vec::with_capacity(n * 16);
        for (i, frame) in self.frames.iter().enumerate() {
            let off = movi_data.len() as u32;
            movi_data.extend_from_slice(b"00db");
            movi_data.extend_from_slice(&(frame_bytes as u32).to_le_bytes());
            for y in (0..self.height).rev() {
                let start = y * row;
                let rgb = &frame[start..start + row];
                for px in rgb.chunks_exact(3) {
                    movi_data.push(px[2]);
                    movi_data.push(px[1]);
                    movi_data.push(px[0]);
                }
                if stride > row {
                    movi_data.push(0);
                }
            }
            index.extend_from_slice(b"00db");
            index.extend_from_slice(&0x10u32.to_le_bytes());
            index.extend_from_slice(&off.to_le_bytes());
            index.extend_from_slice(&(frame_bytes as u32).to_le_bytes());
            let _ = i;
        }

        let mut avih = Vec::with_capacity(56);
        avih.extend_from_slice(&microsec.to_le_bytes());
        avih.extend_from_slice(
            &((frame_bytes as u32).saturating_mul(microsec / 1_000_000 + 1)).to_le_bytes(),
        );
        avih.extend_from_slice(&0u32.to_le_bytes());
        avih.extend_from_slice(&0x10u32.to_le_bytes()); // AVIF_HASINDEX
        avih.extend_from_slice(&(n as u32).to_le_bytes());
        avih.extend_from_slice(&0u32.to_le_bytes()); // initial frames
        avih.extend_from_slice(&1u32.to_le_bytes()); // streams
        avih.extend_from_slice(&(frame_bytes as u32).to_le_bytes());
        avih.extend_from_slice(&(self.width as u32).to_le_bytes());
        avih.extend_from_slice(&(self.height as u32).to_le_bytes());
        avih.extend_from_slice(&[0u8; 16]);

        let mut strh = Vec::with_capacity(56);
        strh.extend_from_slice(b"vids");
        strh.extend_from_slice(b"DIB ");
        strh.extend_from_slice(&0u32.to_le_bytes());
        strh.extend_from_slice(&0u16.to_le_bytes());
        strh.extend_from_slice(&0u16.to_le_bytes());
        strh.extend_from_slice(&0u32.to_le_bytes());
        strh.extend_from_slice(&microsec.to_le_bytes()); // scale (time base)
        strh.extend_from_slice(&1_000_000u32.to_le_bytes()); // rate (units per second)
        strh.extend_from_slice(&0u32.to_le_bytes());
        strh.extend_from_slice(&(n as u32).to_le_bytes());
        strh.extend_from_slice(&(frame_bytes as u32).to_le_bytes());
        strh.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        strh.extend_from_slice(&0u32.to_le_bytes());
        strh.extend_from_slice(&0i16.to_le_bytes());
        strh.extend_from_slice(&0i16.to_le_bytes());
        strh.extend_from_slice(&(self.width as i16).to_le_bytes());
        strh.extend_from_slice(&(self.height as i16).to_le_bytes());

        let mut strf = Vec::with_capacity(40);
        strf.extend_from_slice(&40u32.to_le_bytes());
        strf.extend_from_slice(&(self.width as i32).to_le_bytes());
        strf.extend_from_slice(&(self.height as i32).to_le_bytes());
        strf.extend_from_slice(&1u16.to_le_bytes());
        strf.extend_from_slice(&24u16.to_le_bytes());
        strf.extend_from_slice(&0u32.to_le_bytes());
        strf.extend_from_slice(&(frame_bytes as u32).to_le_bytes());
        strf.extend_from_slice(&[0u8; 16]);

        let mut out: Vec<u8> = Vec::new();
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(b"AVI ");

        let mut hdrl_body: Vec<u8> = Vec::new();
        hdrl_body.extend_from_slice(b"hdrl");
        hdrl_body.extend_from_slice(b"avih");
        hdrl_body.extend_from_slice(&(avih.len() as u32).to_le_bytes());
        hdrl_body.extend_from_slice(&avih);

        let mut strl: Vec<u8> = Vec::new();
        strl.extend_from_slice(b"strl");
        strl.extend_from_slice(b"strh");
        strl.extend_from_slice(&(strh.len() as u32).to_le_bytes());
        strl.extend_from_slice(&strh);
        strl.extend_from_slice(b"strf");
        strl.extend_from_slice(&(strf.len() as u32).to_le_bytes());
        strl.extend_from_slice(&strf);
        hdrl_body.extend_from_slice(b"LIST");
        hdrl_body.extend_from_slice(&(strl.len() as u32).to_le_bytes());
        hdrl_body.extend_from_slice(&strl);
        out.extend_from_slice(b"LIST");
        out.extend_from_slice(&(hdrl_body.len() as u32).to_le_bytes());
        out.extend_from_slice(&hdrl_body);

        out.extend_from_slice(b"LIST");
        out.extend_from_slice(&((4 + movi_data.len()) as u32).to_le_bytes());
        out.extend_from_slice(b"movi");
        out.extend_from_slice(&movi_data);

        out.extend_from_slice(b"idx1");
        out.extend_from_slice(&(index.len() as u32).to_le_bytes());
        out.extend_from_slice(&index);

        let riff_len = (out.len() - 8) as u32;
        out[4..8].copy_from_slice(&riff_len.to_le_bytes());
        out
    }

    /// Uniform temporal sampling of `n` frames (endpoints included).
    pub fn sample_temporal(&self, n: usize) -> Result<Video> {
        if n == 0 {
            return Err(MediaError::Format(
                "sample_temporal needs at least one frame".to_string(),
            ));
        }
        let t = self.frames.len();
        if t == 0 {
            return Ok(Video {
                width: self.width,
                height: self.height,
                fps: self.fps,
                frames: Vec::new(),
            });
        }
        let mut frames = Vec::with_capacity(n.min(t.max(n)));
        for i in 0..n {
            let idx = if n == 1 {
                0
            } else {
                ((i * (t - 1)) as f64 / (n - 1) as f64).round() as usize
            };
            frames.push(self.frames[idx].clone());
        }
        let fps = if n > 1 {
            self.fps * (n as f64 - 1.0) / ((t as f64 - 1.0).max(1.0))
        } else {
            self.fps
        };
        Video::new(self.width, self.height, fps, frames)
    }

    /// Stack all frames into a float32 `[T, 3, H, W]` tensor in `[0, 1]`.
    pub fn to_tensor(&self) -> Result<Tensor> {
        let t = self.frames.len();
        let plane = self.width * self.height;
        let per = 3 * plane;
        let mut out = vec![0f32; t * per];
        for (n, frame) in self.frames.iter().enumerate() {
            for (i, &v) in frame.iter().enumerate() {
                let pixel = i / 3;
                let ch = i % 3;
                out[n * per + ch * plane + pixel] = v as f32 / 255.0;
            }
        }
        Tensor::from_slice_f32(&[t, 3, self.height, self.width], &out).map_err(MediaError::from)
    }

    /// Build a video from a `[T, 3, H, W]` (or `[T, H, W]`) tensor in `[0, 1]`.
    pub fn from_tensor(x: &Tensor, fps: f64) -> Result<Video> {
        let shape = x.shape().to_vec();
        let (t, c, h, w) = match shape.as_slice() {
            [t, 3, h, w] => (*t, 3usize, *h, *w),
            [t, h, w] => (*t, 1usize, *h, *w),
            other => {
                return Err(MediaError::Format(format!(
                    "video.from_tensor expects [T, 3, H, W] or [T, H, W], got {:?}",
                    other
                )))
            }
        };
        let vals = x.to_vec_f32();
        let plane = h * w;
        let per = c * plane;
        let mut frames = Vec::with_capacity(t);
        for n in 0..t {
            let mut rgb = vec![0u8; w * h * 3];
            for p in 0..plane {
                let mut px = [0u8; 3];
                for ch in 0..3 {
                    let src = if c == 3 { ch } else { 0 };
                    let v = vals[n * per + src * plane + p];
                    if !v.is_finite() {
                        return Err(MediaError::Format(
                            "video.from_tensor received a non-finite value".to_string(),
                        ));
                    }
                    px[ch] = (v.clamp(0.0, 1.0) * 255.0).round() as u8;
                }
                rgb[p * 3..p * 3 + 3].copy_from_slice(&px);
            }
            frames.push(rgb);
        }
        Video::new(w, h, fps, frames)
    }

    /// Mean-pool non-overlapping `patch x patch` patches into a float32
    /// embedding `[T, (H/p)*(W/p), 3*p*p]` per frame (row-major patches).
    pub fn patch_embedding(&self, patch: usize) -> Result<Tensor> {
        if patch == 0 || self.height % patch != 0 || self.width % patch != 0 {
            return Err(MediaError::Format(format!(
                "patch size {} must divide video dimensions {}x{}",
                patch, self.width, self.height
            )));
        }
        let gh = self.height / patch;
        let gw = self.width / patch;
        let n_patches = gh * gw;
        let dim = 3 * patch * patch;
        let t = self.frames.len();
        let mut out = vec![0f32; t * n_patches * dim];
        for (fi, frame) in self.frames.iter().enumerate() {
            for py in 0..gh {
                for px in 0..gw {
                    let base = (fi * n_patches + py * gw + px) * dim;
                    let mut idx = 0usize;
                    for ch in 0..3 {
                        for dy in 0..patch {
                            for dx in 0..patch {
                                let y = py * patch + dy;
                                let x = px * patch + dx;
                                let v = frame[(y * self.width + x) * 3 + ch];
                                out[base + idx] = v as f32 / 255.0;
                                idx += 1;
                            }
                        }
                    }
                }
            }
        }
        Tensor::from_slice_f32(&[t, n_patches, dim], &out).map_err(MediaError::from)
    }

    /// `audio_duration - video_duration` in seconds (positive: audio is
    /// longer than the video stream).
    pub fn av_duration_delta(&self, audio: &Wav) -> f64 {
        audio.duration_secs() - self.duration_secs()
    }
}

fn chunk(data: &[u8], off: usize) -> Option<([u8; 4], &[u8], usize)> {
    if off + 8 > data.len() {
        return None;
    }
    let id = fourcc(data, off)?;
    let size = u32le(data, off + 4)? as usize;
    let start = off + 8;
    let end = start.checked_add(size)?;
    if end > data.len() {
        return None;
    }
    Some((id, &data[start..end], end + (size & 1)))
}

fn decode_avi_impl(bytes: &[u8]) -> Result<Video> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"AVI " {
        return Err(MediaError::Format("not a RIFF AVI file".to_string()));
    }
    let riff_size =
        u32le(bytes, 4).ok_or_else(|| MediaError::Format("truncated RIFF header".into()))? as usize
            + 8;
    if riff_size > bytes.len() {
        return Err(MediaError::Format(
            "AVI RIFF size exceeds file length".to_string(),
        ));
    }
    let data = &bytes[..riff_size];

    let mut width = 0usize;
    let mut height = 0usize;
    let mut fps = 0.0f64;
    let mut header_frames = 0usize;
    let mut found_strf = false;
    let mut strh_rate = 0u32;
    let mut strh_scale = 0u32;
    let mut movi_frames: Vec<Vec<u8>> = Vec::new();
    let mut saw_movi = false;

    let mut off = 12usize;
    while off + 8 <= data.len() {
        let (id, body, next) = chunk(data, off)
            .ok_or_else(|| MediaError::Format("truncated AVI top-level chunk".to_string()))?;
        if &id == b"LIST" {
            if body.len() < 4 {
                return Err(MediaError::Format("empty AVI LIST".to_string()));
            }
            let kind = fourcc(body, 0).unwrap_or(*b"????");
            let inner = &body[4..];
            if &kind == b"hdrl" {
                let mut p = 0usize;
                while p + 8 <= inner.len() {
                    let (cid, cbody, cnext) = chunk(inner, p)
                        .ok_or_else(|| MediaError::Format("truncated hdrl chunk".into()))?;
                    if &cid == b"avih" {
                        if cbody.len() < 40 {
                            return Err(MediaError::Format("avih chunk too short".into()));
                        }
                        let microsec = u32le(cbody, 0).unwrap_or(0);
                        if microsec == 0 {
                            return Err(MediaError::Format("AVI frame rate is zero".into()));
                        }
                        fps = 1_000_000.0 / microsec as f64;
                        header_frames = u32le(cbody, 16).unwrap_or(0) as usize;
                        let w = u32le(cbody, 32).unwrap_or(0) as usize;
                        let h = u32le(cbody, 36).unwrap_or(0) as usize;
                        if w == 0 || h == 0 {
                            return Err(MediaError::Format("AVI dimensions are zero".into()));
                        }
                        width = w;
                        height = h;
                    } else if &cid == b"LIST" && cbody.len() >= 4 && &cbody[0..4] == b"strl" {
                        let mut q = 4usize;
                        while q + 8 <= cbody.len() {
                            let (sid, sbody, snext) = chunk(cbody, q)
                                .ok_or_else(|| MediaError::Format("truncated strl chunk".into()))?;
                            if &sid == b"strh" && sbody.len() >= 36 && &sbody[0..4] == b"vids" {
                                strh_scale = u32le(sbody, 20).unwrap_or(0);
                                strh_rate = u32le(sbody, 24).unwrap_or(0);
                            } else if &sid == b"strf" && sbody.len() >= 40 {
                                let bit_count = u16le(sbody, 14).unwrap_or(0);
                                let compression = u32le(sbody, 16).unwrap_or(u32::MAX);
                                if bit_count != 24 || compression != 0 {
                                    return Err(MediaError::Unsupported(format!(
                                        "AVI stream is not uncompressed 24-bit RGB \
                                         (bit_count={}, compression={})",
                                        bit_count, compression
                                    )));
                                }
                                found_strf = true;
                            }
                            q = snext;
                        }
                    }
                    p = cnext;
                }
            } else if &kind == b"movi" {
                saw_movi = true;
                let mut p = 0usize;
                while p + 8 <= inner.len() {
                    let (cid, cbody, cnext) = chunk(inner, p)
                        .ok_or_else(|| MediaError::Format("truncated movi chunk".into()))?;
                    if &cid == b"00db" || &cid == b"00dc" {
                        if movi_frames.len() >= MAX_VIDEO_FRAMES {
                            return Err(MediaError::Format(format!(
                                "AVI has more than {} frames",
                                MAX_VIDEO_FRAMES
                            )));
                        }
                        movi_frames.push(cbody.to_vec());
                    } else if &cid == b"LIST" {
                        // 'rec ' lists: scan their children too.
                        if cbody.len() >= 4 {
                            let mut q = 4usize;
                            while q + 8 <= cbody.len() {
                                let (rid, rbody, rnext) = chunk(cbody, q).ok_or_else(|| {
                                    MediaError::Format("truncated rec list".into())
                                })?;
                                if &rid == b"00db" || &rid == b"00dc" {
                                    if movi_frames.len() >= MAX_VIDEO_FRAMES {
                                        return Err(MediaError::Format(format!(
                                            "AVI has more than {} frames",
                                            MAX_VIDEO_FRAMES
                                        )));
                                    }
                                    movi_frames.push(rbody.to_vec());
                                }
                                q = rnext;
                            }
                        }
                    }
                    p = cnext;
                }
            }
        }
        if next <= off {
            break;
        }
        off = next;
    }

    if !saw_movi || !found_strf {
        return Err(MediaError::Format(
            "AVI is missing a video stream header or movi list".to_string(),
        ));
    }
    if strh_rate > 0 && strh_scale > 0 {
        fps = strh_rate as f64 / strh_scale as f64;
    }
    if fps <= 0.0 || !fps.is_finite() {
        return Err(MediaError::Format("AVI frame rate is invalid".to_string()));
    }
    if header_frames > 0 && header_frames < movi_frames.len() {
        movi_frames.truncate(header_frames);
    }
    let expect = width
        .checked_mul(height)
        .and_then(|p| p.checked_mul(3))
        .ok_or_else(|| MediaError::Format("AVI frame size overflow".to_string()))?;
    let stride = (width * 3 + 1) & !1;
    if stride * height != expect {
        return Err(MediaError::Format("padded frame size mismatch".to_string()));
    }
    let mut rgb_frames = Vec::with_capacity(movi_frames.len());
    for (i, raw) in movi_frames.iter().enumerate() {
        if raw.len() < expect {
            return Err(MediaError::Format(format!(
                "frame {} is truncated ({} < {})",
                i,
                raw.len(),
                expect
            )));
        }
        let mut rgb = vec![0u8; expect];
        let row = width * 3;
        for y in 0..height {
            let src_y = height - 1 - y;
            let src_row = src_y * stride;
            let dst_row = y * row;
            for x in 0..width {
                let s = src_row + x * 3;
                let d = dst_row + x * 3;
                rgb[d] = raw[s + 2];
                rgb[d + 1] = raw[s + 1];
                rgb[d + 2] = raw[s];
            }
        }
        rgb_frames.push(rgb);
    }
    Video::new(width, height, fps, rgb_frames)
}
