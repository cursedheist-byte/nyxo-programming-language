//! Integration tests for `nyxo.ai.vision`, `nyxo.ai.audio` and `nyxo.ai.video`
//! through real NYXO source and the native media decoders.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use nyx_frontend::source::SourceFile;
use nyx_frontend::Dialect;

static COUNTER: AtomicUsize = AtomicUsize::new(0);
static CWD_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

struct Outcome {
    ok: bool,
    output: String,
    error: String,
}

fn scratch_dir(tag: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::SeqCst);
    let dir = std::env::temp_dir().join(format!(
        "nyxo_media_{}_{}_{}",
        std::process::id(),
        tag,
        n
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("scratch dir");
    dir
}

fn run_in(dir: &Path, source: &str) -> Outcome {
    let dir = dir.to_path_buf();
    let source = source.to_string();
    std::thread::Builder::new()
        .stack_size(256 * 1024 * 1024)
        .spawn(move || {
            let _cwd_guard = CWD_LOCK.lock().unwrap_or_else(|p| p.into_inner());
            let prev = std::env::current_dir().expect("cwd");
            std::env::set_current_dir(&dir).expect("chdir");
            let file = SourceFile::new("media.nyx", source, Dialect::Nyxo);
            let exec = nyx_runtime::execute(&file);
            std::env::set_current_dir(prev).ok();
            Outcome {
                ok: exec.succeeded(),
                output: exec.output().replace("\r\n", "\n"),
                error: match &exec.error {
                    Some(e) => format!("{}: {}", e.class, e.message),
                    None => String::new(),
                },
            }
        })
        .expect("thread")
        .join()
        .expect("join")
}

fn run_ok(tag: &str, source: &str) -> String {
    let dir = scratch_dir(tag);
    let out = run_in(&dir, source);
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        out.ok,
        "program failed: {}\n--- output ---\n{}",
        out.error, out.output
    );
    out.output
}

#[test]
fn vision_images_tensors_and_patches() {
    let out = run_ok(
        "vision",
        r#"import nyxo.ai as ai
img = ai.vision.Image(8, 8, 3)
for y in range(8):
    for x in range(8):
        img.set_pixel(x, y, [x / 7.0, y / 7.0, 0.5])
print(str(img))
print(img.width, img.height, img.channels, img.shape)
print(img.pixel(3, 4))
img.save("grid.png")
im2 = ai.vision.Image.open("grid.png")
print(str(im2))
t = im2.to_tensor()
print(t.shape, round(t[0, 0, 0].item(), 4), round(t[1, 0, 0].item(), 4), round(t[2, 0, 0].item(), 4))
g = im2.grayscale()
print(g.channels, g.shape)
r = im2.resize(4, 4, mode="nearest")
print(r.shape)
p = ai.vision.patchify(im2, 4)
print(p.shape)
batch = ai.vision.images_to_tensor([im2, im2])
pt = ai.vision.patchify_tensor(batch, 4)
print(batch.shape, pt.shape)
back = ai.vision.images_from_tensor(batch)
print(len(back), back[0].shape)
print(round(ai.vision.to_tensor(im2, normalize=True)[0, 0, 0].item(), 4))
"#,
    );
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines[0], "Image(8x8, channels=3)");
    assert_eq!(lines[1], "8 8 3 (3, 8, 8)");
    assert_eq!(lines[2], "[109, 146, 128]");
    assert_eq!(lines[3], "Image(8x8, channels=3)");
    assert_eq!(lines[4], "(3, 8, 8) 0.0 0.0 0.502");
    assert_eq!(lines[5], "1 (1, 8, 8)");
    assert_eq!(lines[6], "(3, 4, 4)");
    assert_eq!(lines[7], "(4, 3, 4, 4)");
    assert_eq!(lines[8], "(2, 3, 8, 8) (2, 4, 48)");
    assert_eq!(lines[9], "2 (3, 8, 8)");
    assert_eq!(lines[10], "-2.1179");
}

#[test]
fn audio_features_roundtrip_and_honest_interfaces() {
    let out = run_ok(
        "audio",
        r#"import math
import nyxo.ai as ai
samples = [0.5 * math.sin(2.0 * math.pi * 440.0 * i / 8000.0) for i in range(4000)]
wav = ai.audio.Wav.from_samples(samples, sample_rate=8000)
print(str(wav))
print(wav.sample_rate, wav.channels, wav.frames)
up = wav.resample(16000)
print(up.frames, round(up.duration, 4))
mel = wav.log_mel(n_mels=16, n_fft=256, hop=64)
mfcc = wav.mfcc(n_mfcc=8, n_mels=16, n_fft=256, hop=64)
emb = wav.summary_embedding(n_mels=16, n_fft=256, hop=64)
print(mel.shape, mfcc.shape, emb.shape)
print(emb[0].item() == emb[0].item())
wav.save("tone.wav")
w2 = ai.audio.load_wav("tone.wav")
print(w2.frames, w2.sample_rate, round(w2.duration, 3))
mono = w2.to_mono()
print(mono.shape, round(mono[105].item(), 4))
try:
    ai.audio.transcribe(w2)
except NotImplementedError:
    print("transcribe: NotImplementedError")
try:
    w2.log_mel(n_fft=100)
except ValueError as e:
    print("bad nfft: ValueError")
try:
    ai.audio.summary_embedding(ai.audio.Wav([0.0, 0.0, 0.0, 0.0], 8000), n_fft=256)
except ValueError as e:
    print("short audio: ValueError")
"#,
    );
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(
        lines[0],
        "Wav(sample_rate=8000, channels=1, frames=4000, duration=0.500s)"
    );
    assert_eq!(lines[1], "8000 1 4000");
    assert_eq!(lines[2], "8000 0.5");
    assert_eq!(lines[3], "(16, 59) (8, 59) (32,)");
    assert_eq!(lines[4], "True");
    assert_eq!(lines[5], "4000 8000 0.5");
    assert_eq!(lines[6], "(4000,) -0.4938");
    assert_eq!(lines[7], "transcribe: NotImplementedError");
    assert_eq!(lines[8], "bad nfft: ValueError");
    assert_eq!(lines[9], "short audio: ValueError");
}

#[test]
fn video_avi_roundtrip_sampling_and_sync() {
    let out = run_ok(
        "video",
        r#"import nyxo.ai as ai
imgs = []
for k in range(4):
    im = ai.vision.Image(8, 8, 3)
    for y in range(8):
        for x in range(8):
            im.set_pixel(x, y, [k / 3.0, x / 7.0, y / 7.0])
    imgs.append(im)
batch = ai.vision.images_to_tensor(imgs)
v = ai.video.Video.from_tensor(batch, fps=4.0)
print(str(v))
v.save_avi("clip.avi")
v2 = ai.video.load_avi("clip.avi")
print(str(v2))
print(v2.width, v2.height, v2.num_frames, round(v2.fps, 3), round(v2.duration, 3))
s = v2.sample_temporal(2)
print(s.num_frames, s.width, s.height)
vt = v2.to_tensor()
print(vt.shape, round(vt[3, 0, 0, 0].item(), 3))
pe = v2.patch_embedding(4)
print(pe.shape)
ve = ai.video.embed(v2, patch=4, num_frames=2)
print(ve.shape)
f0 = v2.frame(0)
print(f0.shape, f0.channels)
wav = ai.audio.Wav([0.0] * 8000, 8000)
print(round(v2.av_delta(wav), 3))
try:
    v2.sample_temporal(0)
except ValueError:
    print("sample0: ValueError")
try:
    v2.frame(9)
except IndexError:
    print("frame: IndexError")
try:
    ai.video.load_avi("missing.avi")
except ValueError:
    print("missing: ValueError")
"#,
    );
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines[0], "Video(8x8, frames=4, fps=4.000, duration=1.000s)");
    assert_eq!(lines[1], "Video(8x8, frames=4, fps=4.000, duration=1.000s)");
    assert_eq!(lines[2], "8 8 4 4.0 1.0");
    assert_eq!(lines[3], "2 8 8");
    assert_eq!(lines[4], "(4, 3, 8, 8) 1.0");
    assert_eq!(lines[5], "(4, 4, 48)");
    assert_eq!(lines[6], "(2, 4, 48)");
    assert_eq!(lines[7], "(3, 8, 8) 3");
    assert_eq!(lines[8], "0.0");
    assert_eq!(lines[9], "sample0: ValueError");
    assert_eq!(lines[10], "frame: IndexError");
    assert_eq!(lines[11], "missing: ValueError");
}

#[test]
fn audio_classification_with_four_line_workflow() {
    let out = run_ok(
        "audio_cls",
        r#"import math
import nyxo.ai as ai

def tone(freq, amp, dur, rate):
    n = int(rate * dur)
    return [amp * math.sin(2.0 * math.pi * freq * i / rate) for i in range(n)]

xs = []
ys = []
for amp in [0.4, 0.6, 0.5, 0.7]:
    low = ai.audio.Wav.from_samples(tone(220.0, amp, 0.25, 8000), sample_rate=8000)
    high = ai.audio.Wav.from_samples(tone(1760.0, amp, 0.25, 8000), sample_rate=8000)
    xs.append(low.summary_embedding(n_mels=8, n_fft=128, hop=64).tolist())
    ys.append(0)
    xs.append(high.summary_embedding(n_mels=8, n_fft=128, hop=64).tolist())
    ys.append(1)

data = ai.Dataset.from_arrays(xs, ys)
model = ai.Sequential([ai.Dense(16, 8), ai.Tanh(), ai.Dense(8, 2)])
model.compile(optimizer=ai.Adam(lr=0.05), loss=ai.CrossEntropy())
h = model.fit(data, epochs=80, batch_size=4, shuffle=False, verbose=False)
print(round(h["loss"][0], 3) > round(h["loss"][-1], 3), h["accuracy"][-1])
print(model.predict_classes(data).tolist() == ys)
"#,
    );
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines[0], "True 1.0");
    assert_eq!(lines[1], "True");
}
