//! The screen (`video/DESIGN.md` "The model"): the video's fixed frame, cameras placed on it. A frame is a list of
//! views, each what one camera (of its own size) sees of a stage, put at a screen position over the views of lower
//! z; frames are rendered side by side, one thread a frame, unless a live render (a replay, played in order) is on
//! one of the stages.

use crate::Image;
use crate::camera::{Camera, default_threads};
use crate::stage::Stage;
use anyhow::bail;
use std::sync::{Arc, Mutex};

/// One camera on the screen at one frame: what `camera` (its width and height are its own size) sees of `stage`
/// at stage frame `t`, drawn with its top-left at screen pixel (x, y), over lower `z`.
pub struct View {
    pub stage: Arc<Stage>,
    pub camera: Camera,
    pub t: u64,
    pub x: i32,
    pub y: i32,
    pub z: i32,
}

/// Render `frames` (each a list of views) as RGB8, `width * height * 3` bytes a frame, one after another in `out`.
pub fn render(width: u32, height: u32, frames: &[Vec<View>], out: &mut [u8]) -> anyhow::Result<()> {
    let frame_bytes = width as usize * height as usize * 3;
    let need = frames.len() * frame_bytes;
    if out.len() != need {
        bail!("the output holds {} bytes, {} frames of {width} x {height} need {need}", out.len(), frames.len());
    }
    if frame_bytes == 0 {
        return Ok(());
    }
    if frames.iter().flatten().any(|v| v.stage.in_order) {
        for (views, bytes) in frames.iter().zip(out.chunks_mut(frame_bytes)) {
            frame(width, height, views, bytes, default_threads())?;
        }
        return Ok(());
    }
    let work = Mutex::new(frames.iter().zip(out.chunks_mut(frame_bytes)));
    let failed: Mutex<Option<anyhow::Error>> = Mutex::new(None);
    std::thread::scope(|scope| {
        for _ in 0..default_threads().min(frames.len()) {
            scope.spawn(|| {
                loop {
                    if failed.lock().unwrap_or_else(std::sync::PoisonError::into_inner).is_some() {
                        return;
                    }
                    let next = work.lock().unwrap_or_else(std::sync::PoisonError::into_inner).next();
                    let Some((views, bytes)) = next else { return };
                    if let Err(e) = frame(width, height, views, bytes, 1) {
                        failed.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get_or_insert(e);
                        return;
                    }
                }
            });
        }
    });
    match failed.into_inner().unwrap_or_else(std::sync::PoisonError::into_inner) {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

/// One frame: opaque black, each view by z (in the order given when equal) drawn over it, clipped to the screen;
/// `threads`: threads a picture is drawn on (1 when frames are drawn side by side).
pub fn frame(width: u32, height: u32, views: &[View], out: &mut [u8], threads: usize) -> anyhow::Result<()> {
    let mut screen = Image::new(width, height);
    for px in screen.rgba.chunks_exact_mut(4) {
        px[3] = 255;
    }
    let mut order: Vec<&View> = views.iter().collect();
    order.sort_by_key(|v| v.z);
    for view in order {
        let shot = view.stage.shoot_with(&view.camera, view.t, threads)?;
        let (w, h) = (i64::from(shot.width), i64::from(shot.height));
        let (x0, y0) = (i64::from(view.x).max(0), i64::from(view.y).max(0));
        let (x1, y1) =
            ((i64::from(view.x) + w).min(i64::from(width)), (i64::from(view.y) + h).min(i64::from(height)));
        for sy in y0..y1 {
            for sx in x0..x1 {
                let (cx, cy) = (sx - i64::from(view.x), sy - i64::from(view.y));
                let src = shot.pixel(cx as u32, cy as u32);
                let at = (sy as usize * width as usize + sx as usize) * 4;
                crate::canvas::over(&mut screen.rgba[at..at + 4], src);
            }
        }
    }
    for (rgb, rgba) in out.chunks_exact_mut(3).zip(screen.rgba.chunks_exact(4)) {
        rgb.copy_from_slice(&rgba[..3]);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stage of one picture of one opaque colour.
    fn plain(w: u32, h: u32, color: [u8; 3]) -> Arc<Stage> {
        let mut image = Image::new(w, h);
        for px in image.rgba.chunks_exact_mut(4) {
            px.copy_from_slice(&[color[0], color[1], color[2], 255]);
        }
        Arc::new(Stage::of_image(image, Vec::new()))
    }

    fn view(stage: &Arc<Stage>, size: (u32, u32), at: (i32, i32), z: i32) -> View {
        let camera = Camera { x: 0.0, y: 0.0, zoom: 1.0, width: size.0, height: size.1 };
        View { stage: Arc::clone(stage), camera, t: 0, x: at.0, y: at.1, z }
    }

    fn pixel(out: &[u8], width: u32, x: u32, y: u32) -> [u8; 3] {
        let at = ((y * width + x) * 3) as usize;
        out[at..at + 3].try_into().unwrap()
    }

    #[test]
    fn a_view_over_another_is_drawn_over_it() {
        let (red, blue) = (plain(20, 10, [200, 0, 0]), plain(4, 4, [0, 0, 200]));
        let (w, h) = (24, 12);
        for (red_z, blue_z) in [(0, 1), (1, 0)] {
            let frames = vec![vec![view(&red, (20, 10), (0, 0), red_z), view(&blue, (4, 4), (3, 2), blue_z)]];
            let mut out = vec![0; (w * h * 3) as usize];
            render(w, h, &frames, &mut out).unwrap();
            for y in 0..h {
                for x in 0..w {
                    let in_blue = (3..7).contains(&x) && (2..6).contains(&y);
                    let in_red = x < 20 && y < 10;
                    let want = if in_blue && (blue_z > red_z || !in_red) {
                        [0, 0, 200]
                    } else if in_red {
                        [200, 0, 0]
                    } else {
                        [0, 0, 0]
                    };
                    assert_eq!(pixel(&out, w, x, y), want, "z {red_z}/{blue_z} at ({x}, {y})");
                }
            }
        }
    }

    #[test]
    fn a_view_off_the_screen_is_clipped() {
        let green = plain(5, 5, [0, 150, 0]);
        let (w, h) = (6, 6);
        let mut out = vec![0; (w * h * 3) as usize];
        render(w, h, &[vec![view(&green, (5, 5), (-2, -2), 0)]], &mut out).unwrap();
        for y in 0..h {
            for x in 0..w {
                let want = if x < 3 && y < 3 { [0, 150, 0] } else { [0, 0, 0] };
                assert_eq!(pixel(&out, w, x, y), want, "({x}, {y})");
            }
        }
    }

    #[test]
    fn frames_rendered_together_are_the_frames_rendered_alone() {
        let mut image = Image::new(64, 40);
        for (i, px) in image.rgba.chunks_exact_mut(4).enumerate() {
            let v = (i as u32).wrapping_mul(2654435761);
            px.copy_from_slice(&[(v >> 8) as u8, (v >> 16) as u8, (v >> 24) as u8, 255]);
        }
        let stage = Arc::new(Stage::of_image(image, Vec::new()));
        let (w, h) = (48, 27);
        let frames: Vec<Vec<View>> = (0..40)
            .map(|i| {
                let camera = Camera { x: f64::from(i) * 0.37, y: f64::from(i) * 0.11, zoom: 1.7, width: w, height: h };
                vec![View { stage: Arc::clone(&stage), camera, t: i as u64, x: 0, y: 0, z: 0 }]
            })
            .collect();
        let bytes = (w * h * 3) as usize;
        let mut together = vec![0; frames.len() * bytes];
        render(w, h, &frames, &mut together).unwrap();
        for (i, views) in frames.iter().enumerate() {
            let alone: Vec<View> = views
                .iter()
                .map(|v| View { stage: Arc::clone(&v.stage), camera: v.camera, t: v.t, x: v.x, y: v.y, z: v.z })
                .collect();
            let mut out = vec![0; bytes];
            render(w, h, &[alone], &mut out).unwrap();
            assert!(out == together[i * bytes..(i + 1) * bytes], "frame {i}");
        }
    }

    #[test]
    fn a_wrong_output_size_is_refused() {
        let stage = plain(4, 4, [1, 2, 3]);
        let mut out = vec![0; 10];
        let error = render(4, 4, &[vec![view(&stage, (4, 4), (0, 0), 0)]], &mut out).unwrap_err();
        assert!(error.to_string().contains("the output holds 10 bytes"), "{error}");
    }
}
