use nyx_media::{Video, Wav};

fn test_video(frames: usize) -> Video {
    // 4x2 RGB frames with an identifiable gradient and frame-dependent red.
    let mut data = Vec::new();
    for f in 0..frames {
        let mut frame = vec![0u8; 4 * 2 * 3];
        for y in 0..2 {
            for x in 0..4 {
                let i = (y * 4 + x) * 3;
                frame[i] = (f * 16) as u8;
                frame[i + 1] = (x * 60) as u8;
                frame[i + 2] = (y * 100) as u8;
            }
        }
        data.push(frame);
    }
    Video::new(4, 2, 5.0, data).unwrap()
}

#[test]
fn avi_roundtrip_and_tensor() {
    let v = test_video(6);
    let bytes = v.encode_avi();
    let back = Video::decode_avi(&bytes).unwrap();
    assert_eq!(back, v);
    assert_eq!(back.num_frames(), 6);
    assert!((back.duration_secs() - 1.2).abs() < 1e-6);
    let t = back.to_tensor().unwrap();
    assert_eq!(t.shape(), &[6, 3, 2, 4]);
    let vals = t.to_vec_f32();
    assert!((vals[4 * 3 * 2 * 4] - 64.0 / 255.0).abs() < 1e-6);
    // Rebuild from tensor and compare (values are 8-bit exact).
    let rebuilt = Video::from_tensor(&t, 5.0).unwrap();
    assert_eq!(rebuilt.frames, v.frames);
}

#[test]
fn temporal_sampling_and_patch_embedding() {
    let v = test_video(9);
    let s = v.sample_temporal(4).unwrap();
    assert_eq!(s.num_frames(), 4);
    // indices 0, 3, 5, 8
    assert_eq!(s.frames[1][0], 3 * 16);
    assert_eq!(s.frames[2][0], 5 * 16);
    assert_eq!(s.frames[3][0], 8 * 16);
    let emb = v.patch_embedding(2).unwrap();
    assert_eq!(emb.shape(), &[9, 2, 12]);
    let vals = emb.to_vec_f32();
    // First patch of frame 0 is (0, 60, 100, 0) RGB at the four pixels.
    assert_eq!(vals[0], 0.0);
    assert!((vals[5] - 60.0 / 255.0).abs() < 1e-6);
    assert!((vals[10] - 100.0 / 255.0).abs() < 1e-6);
    assert!(v.sample_temporal(0).is_err());
    assert!(v.patch_embedding(3).is_err());
}

#[test]
fn malformed_avi_is_rejected() {
    assert!(Video::decode_avi(b"not an avi").is_err());
    let v = test_video(2);
    let mut bytes = v.encode_avi();
    bytes.truncate(bytes.len() - 30);
    assert!(Video::decode_avi(&bytes).is_err());
}

#[test]
fn audio_video_sync_delta() {
    let v = test_video(5); // 1.0 s
    let wav = Wav {
        sample_rate: 8000,
        channels: 1,
        samples: vec![0.0; 12000], // 1.5 s
    };
    assert!((v.av_duration_delta(&wav) - 0.5).abs() < 1e-9);
}

