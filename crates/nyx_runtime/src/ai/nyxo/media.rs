//! `nyxo.ai.vision`, `nyxo.ai.audio` and `nyxo.ai.video`: multimodal
//! preprocessing and feature extraction built on the native `nyx_media`
//! decoders (PNG/BMP/PPM images, WAV audio, uncompressed AVI video), plus
//! deterministic embeddings that feed ordinary `nyxo.ai` layers.

use std::cell::RefCell;
use std::rc::Rc;

use nyx_media::{Image, MediaError, Video, Wav};
use nyx_tensor::Tensor;

use super::super::tensor::wrap_tensor;
use super::super::{
    as_bool, as_f64, as_string, as_usize, kwarg, new_native, opt_arg, req_arg, terr,
};
use crate::value::{NyxError, Value};

// ---------------------------------------------------------------------------
// Wrappers
// ---------------------------------------------------------------------------

pub struct ImageObj {
    pub img: RefCell<Image>,
}

pub struct WavObj {
    pub wav: RefCell<Wav>,
}

pub struct VideoObj {
    pub video: RefCell<Video>,
}

fn merr(e: MediaError) -> NyxError {
    match e {
        MediaError::Unsupported(m) => NyxError::new("NotImplementedError", m),
        other => NyxError::value_error(other.to_string()),
    }
}

fn wrap_image(img: Image) -> Value {
    new_native(
        "nyxo.vision.Image",
        "Image",
        "nyxo.ai.vision",
        Rc::new(ImageObj {
            img: RefCell::new(img),
        }),
    )
}

fn wrap_wav(wav: Wav) -> Value {
    new_native(
        "nyxo.audio.Wav",
        "Wav",
        "nyxo.ai.audio",
        Rc::new(WavObj {
            wav: RefCell::new(wav),
        }),
    )
}

fn wrap_video(video: Video) -> Value {
    new_native(
        "nyxo.video.Video",
        "Video",
        "nyxo.ai.video",
        Rc::new(VideoObj {
            video: RefCell::new(video),
        }),
    )
}

fn image_of(v: &Value) -> Result<Rc<ImageObj>, NyxError> {
    super::native_rc::<ImageObj>(v)
        .ok_or_else(|| NyxError::type_error("expected a vision.Image, got another type"))
}

fn wav_of(v: &Value) -> Result<Rc<WavObj>, NyxError> {
    super::native_rc::<WavObj>(v)
        .ok_or_else(|| NyxError::type_error("expected an audio.Wav, got another type"))
}

fn video_of(v: &Value) -> Result<Rc<VideoObj>, NyxError> {
    super::native_rc::<VideoObj>(v)
        .ok_or_else(|| NyxError::type_error("expected a video.Video, got another type"))
}

fn tensor_of(v: &Value, what: &str) -> Result<Tensor, NyxError> {
    super::super::tensor::as_plain_tensor(v)
        .ok_or_else(|| NyxError::type_error(format!("{} must be a tensor", what)))
}

fn reject_kwargs(
    kwargs: &[(String, Value)],
    allowed: &[&str],
    fname: &str,
) -> Result<(), NyxError> {
    for (k, _) in kwargs {
        if !allowed.contains(&k.as_str()) {
            return Err(NyxError::type_error(format!(
                "{}() got an unexpected keyword argument '{}'",
                fname, k
            )));
        }
    }
    Ok(())
}

fn f32_list_arg(v: &Value, what: &str) -> Result<Vec<f32>, NyxError> {
    super::super::value_to_f64_list(v, what).map(|xs| xs.into_iter().map(|x| x as f32).collect())
}

fn u32_arg(v: &Value, what: &str, fname: &str) -> Result<u32, NyxError> {
    let n = as_usize(v, what).map_err(|_| {
        NyxError::value_error(format!(
            "{}(): {} must be a non-negative integer",
            fname, what
        ))
    })?;
    if n == 0 || n > u32::MAX as usize {
        return Err(NyxError::value_error(format!(
            "{}(): {} must be in 1..={}",
            fname,
            what,
            u32::MAX
        )));
    }
    Ok(n as u32)
}

// ---------------------------------------------------------------------------
// Module item lists
// ---------------------------------------------------------------------------

pub fn items(name: &str) -> Option<Vec<(&'static str, &'static str)>> {
    let items: Vec<(&'static str, &'static str)> = match name {
        "vision" => vec![
            ("Image", "@nyxo.vision.Image"),
            ("load_image", "vision_load_image"),
            ("save_image", "vision_save_image"),
            ("resize", "vision_resize"),
            ("grayscale", "vision_grayscale"),
            ("center_crop", "vision_center_crop"),
            ("to_tensor", "vision_to_tensor"),
            ("patchify", "vision_patchify"),
            ("patchify_tensor", "vision_patchify_tensor"),
            ("images_to_tensor", "vision_images_to_tensor"),
            ("images_from_tensor", "vision_images_from_tensor"),
            ("vit_patch_embedding", "vision_patchify_tensor"),
        ],
        "audio" => vec![
            ("Wav", "@nyxo.audio.Wav"),
            ("load_wav", "audio_load_wav"),
            ("save_wav", "audio_save_wav"),
            ("from_samples", "audio_wav_from_samples"),
            ("resample", "audio_resample"),
            ("to_mono", "audio_to_mono"),
            ("waveform", "audio_to_mono"),
            ("log_mel", "audio_log_mel"),
            ("mel_spectrogram", "audio_log_mel"),
            ("mfcc", "audio_mfcc"),
            ("summary_embedding", "audio_summary_embedding"),
            ("transcribe", "audio_transcribe"),
            ("speak", "audio_speak"),
        ],
        "video" => vec![
            ("Video", "@nyxo.video.Video"),
            ("load_avi", "video_load_avi"),
            ("save_avi", "video_save_avi"),
            ("from_tensor", "video_from_tensor"),
            ("sample_temporal", "video_sample_temporal"),
            ("to_tensor", "video_to_tensor"),
            ("patch_embedding", "video_patch_embedding"),
            ("embed", "video_embed"),
            ("av_delta", "video_av_delta"),
        ],
        _ => return None,
    };
    Some(items)
}

// ---------------------------------------------------------------------------
// Attributes
// ---------------------------------------------------------------------------

pub fn get_attr(value: &Value, name: &str) -> Option<Result<Value, NyxError>> {
    if let Some(obj) = super::native_rc::<ImageObj>(value) {
        return Some(Ok(match name {
            "width" => Value::Int(obj.img.borrow().width() as i64),
            "height" => Value::Int(obj.img.borrow().height() as i64),
            "channels" => Value::Int(obj.img.borrow().channels() as i64),
            "shape" => {
                let i = obj.img.borrow();
                Value::tuple(vec![
                    Value::Int(i.channels() as i64),
                    Value::Int(i.height() as i64),
                    Value::Int(i.width() as i64),
                ])
            }
            "__repr__" | "__str__" | "to_tensor" | "resize" | "grayscale" | "center_crop"
            | "save" | "patchify" | "set_pixel" | "pixel" => {
                super::super::method_value(value, name)
            }
            _ => {
                return Some(Err(NyxError::attribute_error(format!(
                    "'Image' object has no attribute '{}'",
                    name
                ))))
            }
        }));
    }
    if let Some(obj) = super::native_rc::<WavObj>(value) {
        return Some(Ok(match name {
            "sample_rate" => Value::Int(obj.wav.borrow().sample_rate as i64),
            "channels" => Value::Int(obj.wav.borrow().channels as i64),
            "frames" => Value::Int(obj.wav.borrow().frames() as i64),
            "duration" => Value::Float(obj.wav.borrow().duration_secs()),
            "__repr__" | "__str__" | "resample" | "to_mono" | "waveform" | "log_mel" | "mfcc"
            | "save" | "summary_embedding" => super::super::method_value(value, name),
            _ => {
                return Some(Err(NyxError::attribute_error(format!(
                    "'Wav' object has no attribute '{}'",
                    name
                ))))
            }
        }));
    }
    if let Some(obj) = super::native_rc::<VideoObj>(value) {
        return Some(Ok(match name {
            "width" => Value::Int(obj.video.borrow().width as i64),
            "height" => Value::Int(obj.video.borrow().height as i64),
            "fps" => Value::Float(obj.video.borrow().fps),
            "num_frames" => Value::Int(obj.video.borrow().num_frames() as i64),
            "duration" => Value::Float(obj.video.borrow().duration_secs()),
            "__repr__" | "__str__" | "sample_temporal" | "frame" | "to_tensor" | "save_avi"
            | "patch_embedding" | "av_delta" => super::super::method_value(value, name),
            _ => {
                return Some(Err(NyxError::attribute_error(format!(
                    "'Video' object has no attribute '{}'",
                    name
                ))))
            }
        }));
    }
    None
}

// ---------------------------------------------------------------------------
// Feature helpers shared by functions and methods
// ---------------------------------------------------------------------------

fn log_mel_from_args(
    wav: &Wav,
    args: &[Value],
    kwargs: &[(String, Value)],
    fname: &str,
    start: usize,
) -> Result<Tensor, NyxError> {
    let n_mels = match opt_arg(&args[start..], kwargs, 0, "n_mels") {
        Some(v) => as_usize(v, "n_mels")?,
        None => 40,
    };
    let n_fft = match opt_arg(&args[start..], kwargs, 1, "n_fft") {
        Some(v) => as_usize(v, "n_fft")?,
        None => 512,
    };
    let hop = match opt_arg(&args[start..], kwargs, 2, "hop") {
        Some(v) => as_usize(v, "hop")?,
        None => 128,
    };
    let mono = wav.to_mono();
    let fmin = match opt_arg(&args[start..], kwargs, 3, "fmin") {
        Some(v) => as_f64(v, "fmin")? as f32,
        None => 0.0,
    };
    let fmax = match opt_arg(&args[start..], kwargs, 4, "fmax") {
        Some(v) => as_f64(v, "fmax")? as f32,
        None => wav.sample_rate as f32 / 2.0,
    };
    if n_fft == 0 || n_fft < 2 || (n_fft & (n_fft - 1)) != 0 {
        return Err(NyxError::value_error(format!(
            "{}(): n_fft must be a power of two >= 2, got {}",
            fname, n_fft
        )));
    }
    nyx_media::log_mel_spectrogram(&mono, wav.sample_rate, n_fft, hop, n_mels, fmin, fmax)
        .map_err(merr)
}

fn mfcc_from_args(
    wav: &Wav,
    args: &[Value],
    kwargs: &[(String, Value)],
    fname: &str,
    start: usize,
) -> Result<Tensor, NyxError> {
    let n_mfcc = match opt_arg(&args[start..], kwargs, 0, "n_mfcc") {
        Some(v) => as_usize(v, "n_mfcc")?,
        None => 13,
    };
    let n_mels_v = opt_arg(&args[start..], kwargs, 1, "n_mels").cloned();
    let n_fft_v = opt_arg(&args[start..], kwargs, 2, "n_fft").cloned();
    let hop_v = opt_arg(&args[start..], kwargs, 3, "hop").cloned();
    let mut sub: Vec<Value> = Vec::new();
    sub.push(n_mels_v.unwrap_or(Value::Int(40)));
    sub.push(n_fft_v.unwrap_or(Value::Int(512)));
    sub.push(hop_v.unwrap_or(Value::Int(128)));
    let mel = log_mel_from_args(wav, &sub, &[], fname, 0)?;
    nyx_media::dct_ii(&mel, n_mfcc).map_err(merr)
}

fn summary_embedding_from_args(
    wav: &Wav,
    args: &[Value],
    kwargs: &[(String, Value)],
    fname: &str,
    start: usize,
) -> Result<Tensor, NyxError> {
    let n_mels = match opt_arg(&args[start..], kwargs, 0, "n_mels") {
        Some(v) => as_usize(v, "n_mels")?,
        None => 40,
    };
    let n_fft = match opt_arg(&args[start..], kwargs, 1, "n_fft") {
        Some(v) => as_usize(v, "n_fft")?,
        None => 512,
    };
    let hop = match opt_arg(&args[start..], kwargs, 2, "hop") {
        Some(v) => as_usize(v, "hop")?,
        None => 128,
    };
    let mut sub = vec![
        Value::Int(n_mels as i64),
        Value::Int(n_fft as i64),
        Value::Int(hop as i64),
    ];
    let mel = log_mel_from_args(wav, &sub, &[], fname, 0)?;
    let shape = mel.shape().to_vec();
    if shape.len() != 2 || shape[1] == 0 {
        return Err(NyxError::value_error(format!(
            "{}(): audio is shorter than one STFT window (at least n_fft={} samples needed)",
            fname, n_fft
        )));
    }
    let m = shape[0];
    let f = shape[1];
    let vals = mel.to_vec_f32();
    let mut out = vec![0f32; 2 * m];
    for r in 0..m {
        let row = &vals[r * f..(r + 1) * f];
        let mean = row.iter().map(|&x| x as f64).sum::<f64>() / f as f64;
        let var = row
            .iter()
            .map(|&x| {
                let d = x as f64 - mean;
                d * d
            })
            .sum::<f64>()
            / f as f64;
        out[r] = mean as f32;
        out[m + r] = var.sqrt() as f32;
    }
    Tensor::from_slice_f32(&[2 * m], &out).map_err(terr)
}

fn patchify_image(img: &Image, patch: usize) -> Result<Tensor, NyxError> {
    if patch == 0 || img.width() % patch != 0 || img.height() % patch != 0 {
        return Err(NyxError::value_error(format!(
            "patch size {} must divide image dimensions {}x{}",
            patch,
            img.width(),
            img.height()
        )));
    }
    img.patchify(patch).map_err(merr)
}

/// Split a `[N, C, H, W]` tensor into `[N, (H/p)*(W/p), C*p*p]` patches
/// (row-major patches, channel-major within a patch).  This is the linear
/// projection input of a Vision Transformer.
pub fn patchify_tensor_impl(x: &Tensor, patch: usize) -> Result<Tensor, NyxError> {
    let shape = x.shape().to_vec();
    if shape.len() != 4 {
        return Err(NyxError::value_error(format!(
            "patchify_tensor expects a 4-D [N, C, H, W] tensor, got shape {:?}",
            shape
        )));
    }
    let (n, c, h, w) = (shape[0], shape[1], shape[2], shape[3]);
    if patch == 0 || h % patch != 0 || w % patch != 0 {
        return Err(NyxError::value_error(format!(
            "patch size {} must divide spatial dimensions {}x{}",
            patch, h, w
        )));
    }
    let gh = h / patch;
    let gw = w / patch;
    let p = gh * gw;
    let dim = c * patch * patch;
    let vals = x.to_vec_f32();
    let mut out = vec![0f32; n * p * dim];
    for b in 0..n {
        for py in 0..gh {
            for px in 0..gw {
                let base = (b * p + py * gw + px) * dim;
                let mut idx = 0usize;
                for ch in 0..c {
                    for dy in 0..patch {
                        for dx in 0..patch {
                            let y = py * patch + dy;
                            let xx = px * patch + dx;
                            out[base + idx] = vals[((b * c + ch) * h + y) * w + xx];
                            idx += 1;
                        }
                    }
                }
            }
        }
    }
    Tensor::from_slice_f32(&[n, p, dim], &out).map_err(terr)
}

// ---------------------------------------------------------------------------
// Module functions
// ---------------------------------------------------------------------------

pub fn call_fn(
    name: &str,
    args: &[Value],
    kwargs: &[(String, Value)],
) -> Option<Result<Value, NyxError>> {
    let is_media =
        name.starts_with("vision_") || name.starts_with("audio_") || name.starts_with("video_");
    if !is_media {
        return None;
    }
    Some(match name {
        // ---------------- vision ----------------
        "vision_load_image" => (|| {
            reject_kwargs(kwargs, &["grayscale"], name)?;
            let path = as_string(req_arg(args, kwargs, 0, "path", name)?, "path")?;
            let img = Image::decode_file(&path).map_err(merr)?;
            let gray = match kwarg(kwargs, "grayscale") {
                Some(v) => as_bool(v, "grayscale")?,
                None => false,
            };
            Ok(wrap_image(if gray { img.to_grayscale() } else { img }))
        })(),
        "vision_save_image" => (|| {
            let img = image_of(req_arg(args, kwargs, 0, "image", name)?)?;
            let path = as_string(req_arg(args, kwargs, 1, "path", name)?, "path")?;
            let bytes = img.img.borrow().encode_png();
            std::fs::write(&path, bytes)
                .map_err(|e| NyxError::new("OSError", format!("cannot write '{}': {}", path, e)))?;
            Ok(Value::None)
        })(),
        "vision_resize" => (|| {
            reject_kwargs(kwargs, &["mode"], name)?;
            let img = image_of(req_arg(args, kwargs, 0, "image", name)?)?;
            let w = as_usize(req_arg(args, kwargs, 1, "width", name)?, "width")?;
            let h = as_usize(req_arg(args, kwargs, 2, "height", name)?, "height")?;
            let mode = match kwarg(kwargs, "mode") {
                Some(v) => as_string(v, "mode")?,
                None => "bilinear".to_string(),
            };
            let out = match mode.as_str() {
                "bilinear" => img.img.borrow().resize_bilinear(w, h),
                "nearest" => img.img.borrow().resize_nearest(w, h),
                other => {
                    return Err(NyxError::value_error(format!(
                        "resize(): mode must be 'bilinear' or 'nearest', got '{}'",
                        other
                    )))
                }
            }
            .map_err(merr)?;
            Ok(wrap_image(out))
        })(),
        "vision_grayscale" => (|| {
            let img = image_of(req_arg(args, kwargs, 0, "image", name)?)?;
            let out = img.img.borrow().to_grayscale();
            Ok(wrap_image(out))
        })(),
        "vision_center_crop" => (|| {
            let img = image_of(req_arg(args, kwargs, 0, "image", name)?)?;
            let w = as_usize(req_arg(args, kwargs, 1, "width", name)?, "width")?;
            let h = as_usize(req_arg(args, kwargs, 2, "height", name)?, "height")?;
            let out = img.img.borrow().center_crop(w, h).map_err(merr)?;
            Ok(wrap_image(out))
        })(),
        "vision_to_tensor" => (|| vision_to_tensor(args, kwargs, name))(),
        "vision_patchify" => (|| {
            let img = image_of(req_arg(args, kwargs, 0, "image", name)?)?;
            let patch = as_usize(req_arg(args, kwargs, 1, "patch", name)?, "patch")?;
            let t = {
                let im = img.img.borrow();
                patchify_image(&im, patch)?
            };
            Ok(wrap_tensor(t))
        })(),
        "vision_patchify_tensor" => (|| {
            let x = tensor_of(req_arg(args, kwargs, 0, "x", name)?, "x")?;
            let patch = as_usize(req_arg(args, kwargs, 1, "patch", name)?, "patch")?;
            Ok(wrap_tensor(patchify_tensor_impl(&x, patch)?))
        })(),
        "vision_images_to_tensor" => (|| {
            let list = match req_arg(args, kwargs, 0, "images", name)? {
                Value::List(items) => items.borrow().clone(),
                Value::Tuple(items) => items.to_vec(),
                other => {
                    return Err(NyxError::type_error(format!(
                        "images_to_tensor expects a list of Images, got '{}'",
                        other.type_name()
                    )))
                }
            };
            if list.is_empty() {
                return Err(NyxError::value_error(
                    "images_to_tensor() needs at least one image",
                ));
            }
            let mut imgs = Vec::with_capacity(list.len());
            for v in &list {
                let obj = image_of(v)?;
                imgs.push(obj.img.borrow().clone());
            }
            nyx_media::images_to_tensor(&imgs)
                .map(wrap_tensor)
                .map_err(merr)
        })(),
        "vision_images_from_tensor" => (|| {
            let x = tensor_of(req_arg(args, kwargs, 0, "x", name)?, "x")?;
            let shape = x.shape().to_vec();
            if shape.len() != 4 || shape[1] == 0 || shape[1] > 4 {
                return Err(NyxError::value_error(format!(
                    "images_from_tensor expects [N, C, H, W] with C in 1..=4, got {:?}",
                    shape
                )));
            }
            let (n, c, h, w) = (shape[0], shape[1], shape[2], shape[3]);
            let vals = x.to_vec_f32();
            let mut out = Vec::with_capacity(n);
            for b in 0..n {
                let mut data = vec![0u8; c * h * w];
                for p in 0..(h * w) {
                    for ch in 0..c {
                        let v = vals[(b * c + ch) * h * w + p];
                        if !v.is_finite() {
                            return Err(NyxError::value_error(
                                "images_from_tensor received a non-finite value",
                            ));
                        }
                        data[p * c + ch] = (v.clamp(0.0, 1.0) * 255.0).round() as u8;
                    }
                }
                out.push(wrap_image(Image::new(w, h, c as u8, data).map_err(merr)?));
            }
            Ok(Value::list(out))
        })(),

        // ---------------- audio ----------------
        "audio_load_wav" => (|| {
            let path = as_string(req_arg(args, kwargs, 0, "path", name)?, "path")?;
            Ok(wrap_wav(Wav::decode_file(&path).map_err(merr)?))
        })(),
        "audio_save_wav" => (|| {
            let wav = wav_of(req_arg(args, kwargs, 0, "wav", name)?)?;
            let path = as_string(req_arg(args, kwargs, 1, "path", name)?, "path")?;
            std::fs::write(&path, wav.wav.borrow().encode_pcm16())
                .map_err(|e| NyxError::new("OSError", format!("cannot write '{}': {}", path, e)))?;
            Ok(Value::None)
        })(),
        "audio_wav_from_samples" => (|| {
            let samples = f32_list_arg(req_arg(args, kwargs, 0, "samples", name)?, "samples")?;
            let rate = match opt_arg(args, kwargs, 1, "sample_rate") {
                Some(v) => u32_arg(v, "sample_rate", name)?,
                None => 16000,
            };
            let channels = match opt_arg(args, kwargs, 2, "channels") {
                Some(v) => {
                    let c = as_usize(v, "channels")?;
                    if c == 0 || c > u16::MAX as usize {
                        return Err(NyxError::value_error("channels must be in 1..=65535"));
                    }
                    c as u16
                }
                None => 1,
            };
            if samples.len() % channels as usize != 0 {
                return Err(NyxError::value_error(format!(
                    "from_samples(): {} samples cannot be split into {} channels",
                    samples.len(),
                    channels
                )));
            }
            Ok(wrap_wav(Wav {
                sample_rate: rate,
                channels,
                samples,
            }))
        })(),
        "audio_resample" => (|| {
            let wav = wav_of(req_arg(args, kwargs, 0, "wav", name)?)?;
            let rate = u32_arg(
                req_arg(args, kwargs, 1, "sample_rate", name)?,
                "sample_rate",
                name,
            )?;
            let out = wav.wav.borrow().resample_linear(rate).map_err(merr)?;
            Ok(wrap_wav(out))
        })(),
        "audio_to_mono" => (|| {
            let wav = wav_of(req_arg(args, kwargs, 0, "wav", name)?)?;
            let mono = wav.wav.borrow().to_mono();
            Ok(wrap_tensor(
                Tensor::from_slice_f32(&[mono.len()], &mono).map_err(terr)?,
            ))
        })(),
        "audio_log_mel" => (|| {
            let wav = wav_of(req_arg(args, kwargs, 0, "wav", name)?)?;
            let w = wav.wav.borrow();
            let t = log_mel_from_args(&w, args, kwargs, name, 1)?;
            Ok(wrap_tensor(t))
        })(),
        "audio_mfcc" => (|| {
            let wav = wav_of(req_arg(args, kwargs, 0, "wav", name)?)?;
            let w = wav.wav.borrow();
            let t = mfcc_from_args(&w, args, kwargs, name, 1)?;
            Ok(wrap_tensor(t))
        })(),
        "audio_summary_embedding" => (|| {
            let wav = wav_of(req_arg(args, kwargs, 0, "wav", name)?)?;
            let w = wav.wav.borrow();
            let t = summary_embedding_from_args(&w, args, kwargs, name, 1)?;
            Ok(wrap_tensor(t))
        })(),
        "audio_transcribe" => (|| {
            Err(NyxError::new(
                "NotImplementedError",
                "audio.transcribe requires a pretrained ASR model, which this build does not ship; \
                 the real audio stack covers WAV decoding, resampling, log-mel/MFCC features and \
                 embeddings (train a classifier with ai.Sequential on audio.summary_embedding)",
            ))
        })(),
        "audio_speak" => (|| {
            Err(NyxError::new(
                "NotImplementedError",
                "audio.speak requires a pretrained TTS model, which this build does not ship; \
                 synthesize or load WAV audio and use audio.save_wav for I/O",
            ))
        })(),

        // ---------------- video ----------------
        "video_load_avi" => (|| {
            let path = as_string(req_arg(args, kwargs, 0, "path", name)?, "path")?;
            Ok(wrap_video(Video::decode_file(&path).map_err(merr)?))
        })(),
        "video_from_tensor" => (|| video_from_tensor(args, kwargs, name))(),
        "video_save_avi" => (|| {
            let v = video_of(req_arg(args, kwargs, 0, "video", name)?)?;
            let path = as_string(req_arg(args, kwargs, 1, "path", name)?, "path")?;
            std::fs::write(&path, v.video.borrow().encode_avi())
                .map_err(|e| NyxError::new("OSError", format!("cannot write '{}': {}", path, e)))?;
            Ok(Value::None)
        })(),
        "video_sample_temporal" => (|| {
            let v = video_of(req_arg(args, kwargs, 0, "video", name)?)?;
            let n = as_usize(req_arg(args, kwargs, 1, "n", name)?, "n")?;
            let out = v.video.borrow().sample_temporal(n).map_err(merr)?;
            Ok(wrap_video(out))
        })(),
        "video_to_tensor" => (|| {
            let v = video_of(req_arg(args, kwargs, 0, "video", name)?)?;
            let t = v.video.borrow().to_tensor().map_err(merr)?;
            Ok(wrap_tensor(t))
        })(),
        "video_patch_embedding" => (|| {
            let v = video_of(req_arg(args, kwargs, 0, "video", name)?)?;
            let patch = as_usize(req_arg(args, kwargs, 1, "patch", name)?, "patch")?;
            let t = v.video.borrow().patch_embedding(patch).map_err(merr)?;
            Ok(wrap_tensor(t))
        })(),
        "video_embed" => (|| {
            let v = video_of(req_arg(args, kwargs, 0, "video", name)?)?;
            let patch = match opt_arg(args, kwargs, 1, "patch") {
                Some(x) => as_usize(x, "patch")?,
                None => 16,
            };
            let n_frames = match opt_arg(args, kwargs, 2, "num_frames") {
                Some(x) => as_usize(x, "num_frames")?,
                None => 8,
            };
            let sampled = v.video.borrow().sample_temporal(n_frames).map_err(merr)?;
            Ok(wrap_tensor(sampled.patch_embedding(patch).map_err(merr)?))
        })(),
        "video_av_delta" => (|| {
            let v = video_of(req_arg(args, kwargs, 0, "video", name)?)?;
            let w = wav_of(req_arg(args, kwargs, 1, "wav", name)?)?;
            let delta = {
                let vv = v.video.borrow();
                let ww = w.wav.borrow();
                vv.av_duration_delta(&ww)
            };
            Ok(Value::Float(delta))
        })(),
        _ => return None,
    })
}

fn vision_to_tensor(
    args: &[Value],
    kwargs: &[(String, Value)],
    fname: &str,
) -> Result<Value, NyxError> {
    let img = image_of(req_arg(args, kwargs, 0, "image", fname)?)?;
    let im = img.img.borrow();
    let normalize = match kwarg(kwargs, "normalize") {
        Some(v) => as_bool(v, "normalize")?,
        None => false,
    };
    let t = if normalize {
        let mean = match kwarg(kwargs, "mean") {
            Some(v) => f32_list_arg(v, "mean")?,
            None => vec![0.485, 0.456, 0.406],
        };
        let std = match kwarg(kwargs, "std") {
            Some(v) => f32_list_arg(v, "std")?,
            None => vec![0.229, 0.224, 0.225],
        };
        let c = im.channels() as usize;
        let mean = if mean.len() == c {
            mean
        } else if c == 1 {
            vec![0.5]
        } else {
            mean
        };
        let std = if std.len() == c {
            std
        } else if c == 1 {
            vec![0.5]
        } else {
            std
        };
        im.to_tensor_normalized(&mean, &std).map_err(merr)?
    } else {
        im.to_tensor().map_err(merr)?
    };
    Ok(wrap_tensor(t))
}

fn video_from_tensor(
    args: &[Value],
    kwargs: &[(String, Value)],
    fname: &str,
) -> Result<Value, NyxError> {
    let x = tensor_of(req_arg(args, kwargs, 0, "tensor", fname)?, "tensor")?;
    let fps = match opt_arg(args, kwargs, 1, "fps") {
        Some(v) => as_f64(v, "fps")?,
        None => 1.0,
    };
    Ok(wrap_video(Video::from_tensor(&x, fps).map_err(merr)?))
}

// ---------------------------------------------------------------------------
// Methods
// ---------------------------------------------------------------------------

pub fn call_method(
    name: &str,
    args: &[Value],
    kwargs: &[(String, Value)],
) -> Option<Result<Value, NyxError>> {
    let recv = args.first()?;
    if let Some(obj) = super::native_rc::<ImageObj>(recv) {
        let rest = &args[1..];
        let res = match name {
            "__repr__" | "__str__" => {
                let i = obj.img.borrow();
                Ok(Value::str(&format!(
                    "Image({}x{}, channels={})",
                    i.width(),
                    i.height(),
                    i.channels()
                )))
            }
            "to_tensor" => vision_to_tensor(&args.to_vec(), kwargs, "to_tensor"),
            "resize" => (|| {
                let w = as_usize(req_arg(rest, kwargs, 0, "width", "resize")?, "width")?;
                let h = as_usize(req_arg(rest, kwargs, 1, "height", "resize")?, "height")?;
                let mode = match kwarg(kwargs, "mode") {
                    Some(v) => as_string(v, "mode")?,
                    None => "bilinear".to_string(),
                };
                let out = match mode.as_str() {
                    "bilinear" => obj.img.borrow().resize_bilinear(w, h),
                    "nearest" => obj.img.borrow().resize_nearest(w, h),
                    other => {
                        return Err(NyxError::value_error(format!(
                            "resize(): mode must be 'bilinear' or 'nearest', got '{}'",
                            other
                        )))
                    }
                }
                .map_err(merr)?;
                Ok(wrap_image(out))
            })(),
            "grayscale" => Ok(wrap_image(obj.img.borrow().to_grayscale())),
            "center_crop" => (|| {
                let w = as_usize(req_arg(rest, kwargs, 0, "width", "center_crop")?, "width")?;
                let h = as_usize(req_arg(rest, kwargs, 1, "height", "center_crop")?, "height")?;
                Ok(wrap_image(
                    obj.img.borrow().center_crop(w, h).map_err(merr)?,
                ))
            })(),
            "save" => (|| {
                let path = as_string(req_arg(rest, kwargs, 0, "path", "save")?, "path")?;
                let bytes = obj.img.borrow().encode_png();
                std::fs::write(&path, bytes).map_err(|e| {
                    NyxError::new("OSError", format!("cannot write '{}': {}", path, e))
                })?;
                Ok(Value::None)
            })(),
            "patchify" => (|| {
                let patch = as_usize(req_arg(rest, kwargs, 0, "patch", "patchify")?, "patch")?;
                Ok(wrap_tensor(patchify_image(&obj.img.borrow(), patch)?))
            })(),
            "set_pixel" => (|| {
                let x = as_usize(req_arg(rest, kwargs, 0, "x", "set_pixel")?, "x")?;
                let y = as_usize(req_arg(rest, kwargs, 1, "y", "set_pixel")?, "y")?;
                let color = f32_list_arg(req_arg(rest, kwargs, 2, "color", "set_pixel")?, "color")?;
                let mut img = obj.img.borrow_mut();
                let c = img.channels() as usize;
                let width = img.width();
                let height = img.height();
                if x >= width || y >= height {
                    return Err(NyxError::index_error(format!(
                        "set_pixel(): ({}, {}) is outside {}x{}",
                        x, y, width, height
                    )));
                }
                if color.len() != c {
                    return Err(NyxError::value_error(format!(
                        "set_pixel(): expected {} channel values, got {}",
                        c,
                        color.len()
                    )));
                }
                let data = img.data_mut();
                let base = (y * width + x) * c;
                for (ch, v) in color.iter().enumerate() {
                    data[base + ch] = (v.clamp(0.0, 1.0) * 255.0).round() as u8;
                }
                Ok(Value::None)
            })(),
            "pixel" => (|| {
                let x = as_usize(req_arg(rest, kwargs, 0, "x", "pixel")?, "x")?;
                let y = as_usize(req_arg(rest, kwargs, 1, "y", "pixel")?, "y")?;
                let img = obj.img.borrow();
                let px = img.pixel(x, y).ok_or_else(|| {
                    NyxError::index_error(format!(
                        "pixel(): ({}, {}) is outside {}x{}",
                        x,
                        y,
                        img.width(),
                        img.height()
                    ))
                })?;
                Ok(Value::list(
                    px.iter().map(|&b| Value::Int(b as i64)).collect(),
                ))
            })(),
            _ => {
                return Some(Err(NyxError::attribute_error(format!(
                    "'Image' object has no method '{}'",
                    name
                ))))
            }
        };
        return Some(res);
    }

    if let Some(obj) = super::native_rc::<WavObj>(recv) {
        let rest = &args[1..];
        let res = match name {
            "__repr__" | "__str__" => {
                let w = obj.wav.borrow();
                Ok(Value::str(&format!(
                    "Wav(sample_rate={}, channels={}, frames={}, duration={:.3}s)",
                    w.sample_rate,
                    w.channels,
                    w.frames(),
                    w.duration_secs()
                )))
            }
            "resample" => (|| {
                let rate = u32_arg(
                    req_arg(rest, kwargs, 0, "sample_rate", "resample")?,
                    "sample_rate",
                    "resample",
                )?;
                Ok(wrap_wav(
                    obj.wav.borrow().resample_linear(rate).map_err(merr)?,
                ))
            })(),
            "to_mono" | "waveform" => (|| {
                let mono = obj.wav.borrow().to_mono();
                Ok(wrap_tensor(
                    Tensor::from_slice_f32(&[mono.len()], &mono).map_err(terr)?,
                ))
            })(),
            "log_mel" => (|| {
                let w = obj.wav.borrow();
                Ok(wrap_tensor(log_mel_from_args(
                    &w, rest, kwargs, "log_mel", 0,
                )?))
            })(),
            "mfcc" => (|| {
                let w = obj.wav.borrow();
                Ok(wrap_tensor(mfcc_from_args(&w, rest, kwargs, "mfcc", 0)?))
            })(),
            "summary_embedding" => (|| {
                let w = obj.wav.borrow();
                Ok(wrap_tensor(summary_embedding_from_args(
                    &w,
                    rest,
                    kwargs,
                    "summary_embedding",
                    0,
                )?))
            })(),
            "save" => (|| {
                let path = as_string(req_arg(rest, kwargs, 0, "path", "save")?, "path")?;
                std::fs::write(&path, obj.wav.borrow().encode_pcm16()).map_err(|e| {
                    NyxError::new("OSError", format!("cannot write '{}': {}", path, e))
                })?;
                Ok(Value::None)
            })(),
            _ => {
                return Some(Err(NyxError::attribute_error(format!(
                    "'Wav' object has no method '{}'",
                    name
                ))))
            }
        };
        return Some(res);
    }

    if let Some(obj) = super::native_rc::<VideoObj>(recv) {
        let rest = &args[1..];
        let res = match name {
            "__repr__" | "__str__" => {
                let v = obj.video.borrow();
                Ok(Value::str(&format!(
                    "Video({}x{}, frames={}, fps={:.3}, duration={:.3}s)",
                    v.width,
                    v.height,
                    v.num_frames(),
                    v.fps,
                    v.duration_secs()
                )))
            }
            "sample_temporal" => (|| {
                let n = as_usize(req_arg(rest, kwargs, 0, "n", "sample_temporal")?, "n")?;
                Ok(wrap_video(
                    obj.video.borrow().sample_temporal(n).map_err(merr)?,
                ))
            })(),
            "frame" => (|| {
                let i = as_usize(req_arg(rest, kwargs, 0, "index", "frame")?, "index")?;
                let v = obj.video.borrow();
                let raw = v.frames.get(i).ok_or_else(|| {
                    NyxError::index_error(format!(
                        "frame(): index {} out of range for {} frames",
                        i,
                        v.frames.len()
                    ))
                })?;
                Ok(wrap_image(
                    Image::rgb(v.width, v.height, raw.clone()).map_err(merr)?,
                ))
            })(),
            "to_tensor" => (|| Ok(wrap_tensor(obj.video.borrow().to_tensor().map_err(merr)?)))(),
            "save_avi" => (|| {
                let path = as_string(req_arg(rest, kwargs, 0, "path", "save_avi")?, "path")?;
                std::fs::write(&path, obj.video.borrow().encode_avi()).map_err(|e| {
                    NyxError::new("OSError", format!("cannot write '{}': {}", path, e))
                })?;
                Ok(Value::None)
            })(),
            "patch_embedding" => (|| {
                let patch = as_usize(
                    req_arg(rest, kwargs, 0, "patch", "patch_embedding")?,
                    "patch",
                )?;
                Ok(wrap_tensor(
                    obj.video.borrow().patch_embedding(patch).map_err(merr)?,
                ))
            })(),
            "av_delta" => (|| {
                let w = wav_of(req_arg(rest, kwargs, 0, "wav", "av_delta")?)?;
                let delta = obj.video.borrow().av_duration_delta(&w.wav.borrow());
                Ok(Value::Float(delta))
            })(),
            _ => {
                return Some(Err(NyxError::attribute_error(format!(
                    "'Video' object has no method '{}'",
                    name
                ))))
            }
        };
        return Some(res);
    }
    None
}

// ---------------------------------------------------------------------------
// Construction and static methods
// ---------------------------------------------------------------------------

pub fn construct(
    key: &str,
    args: &[Value],
    kwargs: &[(String, Value)],
) -> Option<Result<Value, NyxError>> {
    match key {
        "nyxo.vision.Image" => Some((|| {
            let w = as_usize(req_arg(args, kwargs, 0, "width", "Image")?, "width")?;
            let h = as_usize(req_arg(args, kwargs, 1, "height", "Image")?, "height")?;
            let channels = match opt_arg(args, kwargs, 2, "channels") {
                Some(v) => as_usize(v, "channels")?,
                None => 3,
            };
            if channels == 0 || channels > 4 {
                return Err(NyxError::value_error("Image channels must be in 1..=4"));
            }
            let fill = match kwarg(kwargs, "fill") {
                Some(v) => as_usize(v, "fill")?,
                None => 0,
            };
            if fill > 255 {
                return Err(NyxError::value_error("Image fill must be in 0..=255"));
            }
            let data = vec![fill as u8; w * h * channels];
            Ok(wrap_image(
                Image::new(w, h, channels as u8, data).map_err(merr)?,
            ))
        })()),
        "nyxo.audio.Wav" => Some((|| {
            let samples = f32_list_arg(req_arg(args, kwargs, 0, "samples", "Wav")?, "samples")?;
            let rate = match opt_arg(args, kwargs, 1, "sample_rate") {
                Some(v) => u32_arg(v, "sample_rate", "Wav")?,
                None => 16000,
            };
            let channels = match opt_arg(args, kwargs, 2, "channels") {
                Some(v) => as_usize(v, "channels")?,
                None => 1,
            };
            if channels == 0 || channels > u16::MAX as usize {
                return Err(NyxError::value_error("channels must be in 1..=65535"));
            }
            if samples.len() % channels != 0 {
                return Err(NyxError::value_error(format!(
                    "Wav(): {} samples cannot be split into {} channels",
                    samples.len(),
                    channels
                )));
            }
            Ok(wrap_wav(Wav {
                sample_rate: rate,
                channels: channels as u16,
                samples,
            }))
        })()),
        "nyxo.video.Video" => Some((|| {
            let x = tensor_of(req_arg(args, kwargs, 0, "tensor", "Video")?, "tensor")?;
            let fps = match opt_arg(args, kwargs, 1, "fps") {
                Some(v) => as_f64(v, "fps")?,
                None => 1.0,
            };
            Ok(wrap_video(Video::from_tensor(&x, fps).map_err(merr)?))
        })()),
        _ => None,
    }
}

pub fn static_call(
    key: &str,
    name: &str,
    args: &[Value],
    kwargs: &[(String, Value)],
) -> Option<Result<Value, NyxError>> {
    match (key, name) {
        ("nyxo.vision.Image", "open") => Some((|| {
            let path = as_string(req_arg(args, kwargs, 0, "path", "Image.open")?, "path")?;
            Ok(wrap_image(Image::decode_file(&path).map_err(merr)?))
        })()),
        ("nyxo.vision.Image", "from_tensor") => Some((|| {
            let x = tensor_of(
                req_arg(args, kwargs, 0, "tensor", "Image.from_tensor")?,
                "tensor",
            )?;
            let shape = x.shape().to_vec();
            if shape.len() != 3 {
                return Err(NyxError::value_error(format!(
                    "Image.from_tensor expects [C, H, W], got {:?}",
                    shape
                )));
            }
            let (c, h, w) = (shape[0], shape[1], shape[2]);
            if c == 0 || c > 4 {
                return Err(NyxError::value_error("Image.from_tensor needs C in 1..=4"));
            }
            let vals = x.to_vec_f32();
            let mut data = vec![0u8; c * h * w];
            for p in 0..(h * w) {
                for ch in 0..c {
                    let v = vals[ch * h * w + p];
                    if !v.is_finite() {
                        return Err(NyxError::value_error(
                            "Image.from_tensor received a non-finite value",
                        ));
                    }
                    data[p * c + ch] = (v.clamp(0.0, 1.0) * 255.0).round() as u8;
                }
            }
            Ok(wrap_image(Image::new(w, h, c as u8, data).map_err(merr)?))
        })()),
        ("nyxo.audio.Wav", "from_samples") => Some((|| {
            let samples = f32_list_arg(
                req_arg(args, kwargs, 0, "samples", "Wav.from_samples")?,
                "samples",
            )?;
            let rate = match opt_arg(args, kwargs, 1, "sample_rate") {
                Some(v) => u32_arg(v, "sample_rate", "Wav.from_samples")?,
                None => 16000,
            };
            let channels = match opt_arg(args, kwargs, 2, "channels") {
                Some(v) => as_usize(v, "channels")?,
                None => 1,
            };
            if channels == 0 || channels > u16::MAX as usize {
                return Err(NyxError::value_error("channels must be in 1..=65535"));
            }
            if samples.len() % channels != 0 {
                return Err(NyxError::value_error(
                    "Wav.from_samples(): samples length must be a multiple of channels",
                ));
            }
            Ok(wrap_wav(Wav {
                sample_rate: rate,
                channels: channels as u16,
                samples,
            }))
        })()),
        ("nyxo.audio.Wav", "open") => Some((|| {
            let path = as_string(req_arg(args, kwargs, 0, "path", "Wav.open")?, "path")?;
            Ok(wrap_wav(Wav::decode_file(&path).map_err(merr)?))
        })()),
        ("nyxo.video.Video", "from_tensor") => {
            Some(video_from_tensor(args, kwargs, "Video.from_tensor"))
        }
        ("nyxo.video.Video", "open") => Some((|| {
            let path = as_string(req_arg(args, kwargs, 0, "path", "Video.open")?, "path")?;
            Ok(wrap_video(Video::decode_file(&path).map_err(merr)?))
        })()),
        _ => None,
    }
}
