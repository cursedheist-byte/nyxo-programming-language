//! Dependency-free multimodal preprocessing for NYXO: image decoding
//! (PNG/BMP/PPM), resizing/cropping/tensor conversion/patchification and
//! audio decoding (WAV PCM/float), resampling, STFT, log-mel spectrograms
//! and MFCC (DCT-II) features.
//!
//! The crate depends only on `nyx_tensor` (for float32 tensor outputs) and
//! `std`.  Every decoder validates sizes and checksums and returns explicit
//! errors for unsupported variants instead of approximating silently.

pub mod audio;
pub mod image;
pub mod inflate;
pub mod video;

use std::fmt;

pub use audio::{
    dct_ii, fft, hann_window, log_mel_spectrogram, mel_filterbank, stft_magnitude, Wav,
};
pub use image::{tensor_f32_shape, Image, MAX_IMAGE_PIXELS};
pub use video::{Video, MAX_VIDEO_FRAMES};

/// Errors from media decoding, encoding and preprocessing.
#[derive(Clone, Debug, PartialEq)]
pub enum MediaError {
    Io(String),
    Format(String),
    Unsupported(String),
    Tensor(String),
}

impl fmt::Display for MediaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MediaError::Io(m) => write!(f, "media io error: {}", m),
            MediaError::Format(m) => write!(f, "media format error: {}", m),
            MediaError::Unsupported(m) => write!(f, "unsupported media: {}", m),
            MediaError::Tensor(m) => write!(f, "media tensor error: {}", m),
        }
    }
}

impl std::error::Error for MediaError {}

impl From<nyx_tensor::TensorError> for MediaError {
    fn from(e: nyx_tensor::TensorError) -> Self {
        MediaError::Tensor(e.to_string())
    }
}

pub type Result<T> = std::result::Result<T, MediaError>;

/// Stack equally-sized images into a `[N, C, H, W]` float32 tensor in `[0, 1]`.
pub fn images_to_tensor(images: &[Image]) -> Result<nyx_tensor::Tensor> {
    if images.is_empty() {
        return Err(MediaError::Format(
            "images_to_tensor needs at least one image".to_string(),
        ));
    }
    let first = &images[0];
    let (h, w, c) = (first.height(), first.width(), first.channels() as usize);
    for (i, img) in images.iter().enumerate() {
        if img.width() != w || img.height() != h || img.channels() as usize != c {
            return Err(MediaError::Format(format!(
                "image {} is {}x{}x{}, expected {}x{}x{}",
                i,
                img.width(),
                img.height(),
                img.channels(),
                w,
                h,
                c
            )));
        }
    }
    let plane = w * h;
    let per_image = c * plane;
    let mut out = vec![0f32; images.len() * per_image];
    for (n, img) in images.iter().enumerate() {
        for (i, &v) in img.data().iter().enumerate() {
            let pixel = i / c;
            let ch = i % c;
            out[n * per_image + ch * plane + pixel] = v as f32 / 255.0;
        }
    }
    Ok(
        nyx_tensor::Tensor::from_slice_f32(&[images.len(), c, h, w], &out)
            .map_err(MediaError::from)?,
    )
}
