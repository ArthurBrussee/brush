//! Host-side Adam for the appearance parameters. The tables are small (about
//! 9 KiB per visited view for the grid, 27 floats per frame and 81 per camera
//! for PPISP), so they stay in host memory and only one view's parameters and
//! their gradient cross the device boundary per step.

use super::parameters::{
    CAMERA_LEN, Camera, EXPOSURE, FRAME_LEN, Frame, GRID_LEN, add_grid_prior, camera_prior,
    frame_prior, identity_camera,
};

/// Peak PPISP learning rate, as in the reference release.
const ISP_RATE: f32 = 0.002;
/// Peak learning rate of the grid's affine coefficients, an eighth of
/// gsplat's. Faster grids also absorb part of the scene's own color, so the
/// coefficients only make slow, local corrections and the shared gain below
/// follows exposure.
const GRID_RATE: f32 = 0.00025;
/// Every view also has one gain per color channel that is added to the
/// diagonal of all its cells and steps this much faster (peak rate 0.02).
/// This is not part of `BilaRF` or gsplat. Exposure and white balance are a
/// global change per photo, so they do not need the grid's resolution.
const GAIN_RATE_MULTIPLIER: f32 = 80.0;
/// L1 weight pulling the gains to identity, applied as a proximal step: a
/// gain stays exactly at identity until its gradient consistently exceeds
/// this weight, so the gains of a consistently exposed capture do not drift.
const GAIN_L1_WEIGHT: f32 = 0.025;
/// Per-view parameters (a view's grid, a frame's PPISP exposure and color)
/// only receive a gradient when their view is drawn, `total / views` times
/// per run, so the distance they can travel shrinks as a capture grows. The
/// rates here were tuned with at least this many visits per view. With
/// fewer, the rates of the grid's gain and of PPISP's per-frame exposure are
/// scaled up in proportion. The grid's affine coefficients and PPISP's
/// per-frame color are not scaled: they do not need the range, and a
/// consistently exposed capture loses quality when they move faster. The
/// count is nominal: shuffling spreads a view's actual visits around it,
/// and a near-neutral PPISP frame gets no frame gradient on anchor steps.
const TUNED_VISITS: f32 = 100.0;
/// Limits on that scale, beyond which a capture with varying exposure gains
/// nothing more and a consistent one loses. PPISP's dense Adam already takes
/// larger steps the less often a frame is drawn, so its exposure gets half
/// the limit.
const MAX_GAIN_SCALE: f32 = 8.0;
const MAX_EXPOSURE_SCALE: f32 = 4.0;

fn visit_scale(views: usize, total: u32, max: f32) -> f32 {
    (TUNED_VISITS * views as f32 / total.max(1) as f32).clamp(1.0, max)
}

#[derive(Clone)]
struct Adam<const N: usize> {
    value: [f32; N],
    first: [f32; N],
    second: [f32; N],
}

impl<const N: usize> Adam<N> {
    fn new(value: [f32; N]) -> Self {
        Self {
            value,
            first: [0.0; N],
            second: [0.0; N],
        }
    }

    fn step(&mut self, grad: &[f32; N], scale: AdamScale) {
        for (i, &g) in grad.iter().enumerate() {
            self.first[i] = 0.9 * self.first[i] + 0.1 * g;
            self.second[i] = 0.999 * self.second[i] + 0.001 * g * g;
            self.value[i] -= scale.rate * self.first[i] / (self.second[i].sqrt() + scale.eps);
        }
    }
}

/// Learning rate and epsilon with Adam's bias corrections folded in.
#[derive(Clone, Copy)]
struct AdamScale {
    rate: f32,
    eps: f32,
    /// `sqrt(1 - beta2^step)`, the factor between the raw and the corrected
    /// second moment.
    second: f32,
}

impl AdamScale {
    fn new(lr: f32, step: u32) -> Self {
        let second = (1.0 - 0.999f64.powf(f64::from(step))).sqrt();
        Self {
            rate: (f64::from(lr) * second / (1.0 - 0.9f64.powf(f64::from(step)))) as f32,
            eps: (1e-15 * second) as f32,
            second: second as f32,
        }
    }

    fn scaled(self, factor: f32) -> Self {
        Self {
            rate: self.rate * factor,
            ..self
        }
    }
}

/// Learning rate at iteration `step` of a schedule of `total` iterations:
/// linear warmup from 1% (1000 steps for the grid as in gsplat, 500 for
/// PPISP as in its release), then exponential decay to 1% at the end.
/// Warmup takes at most a tenth of a short schedule (none below ten steps).
/// Steps past `total` (LOD phases) keep the final rate, which is also the
/// rate of a schedule of at most one iteration. gsplat multiplies warmup and
/// decay from step 0, and PPISP's release decays from its warmup milestone
/// over a fixed 30,000 steps; here the decay runs from the end of warmup to
/// the end of the schedule.
pub(super) fn rate(step: u32, total: u32, grid: bool) -> f32 {
    let last = total.saturating_sub(1);
    let step = step.min(last);
    let base = if grid { GRID_RATE } else { ISP_RATE };
    if last == 0 {
        return base * 0.01;
    }
    let warmup = (if grid { 1000 } else { 500 }).min(last / 10);
    if step < warmup {
        base * (0.01 + 0.99 * step as f32 / warmup as f32)
    } else {
        base * 0.01f32.powf((step - warmup) as f32 / (last - warmup).max(1) as f32)
    }
}

/// One bilateral grid per training view, allocated on its first visit.
///
/// Unlike gsplat's dense Adam over all grids, a grid's moments, bias
/// correction and smoothness prior only advance on its own visits. That keeps
/// a step independent of the number of views.
pub(super) struct Grids {
    views: Vec<Option<Box<Grid>>>,
    scratch: Box<[f32; GRID_LEN]>,
    gain_scale: f32,
}

struct Grid {
    adam: Adam<GRID_LEN>,
    gain: Adam<3>,
    visits: u32,
}

impl Grids {
    pub(super) fn new(views: usize, total: u32) -> Self {
        Self {
            views: (0..views).map(|_| None).collect(),
            scratch: Box::new([0.0; GRID_LEN]),
            gain_scale: visit_scale(views, total, MAX_GAIN_SCALE),
        }
    }

    pub(super) fn value(&self, id: usize) -> &[f32; GRID_LEN] {
        self.views[id]
            .as_ref()
            .map_or(&[0.0; GRID_LEN], |grid| &grid.adam.value)
    }

    /// Adam step for one view from the gradient of the image loss at the
    /// scheduled rate `lr`.
    pub(super) fn update(&mut self, id: usize, grad: &[f32; GRID_LEN], lr: f32) {
        let grid = self.views[id].get_or_insert_with(|| {
            Box::new(Grid {
                adam: Adam::new([0.0; GRID_LEN]),
                gain: Adam::new([0.0; 3]),
                visits: 0,
            })
        });
        self.scratch.copy_from_slice(grad);
        add_grid_prior(&grid.adam.value, &mut self.scratch);
        grid.visits += 1;
        let scale = AdamScale::new(lr, grid.visits);
        grid.adam.step(&self.scratch, scale);

        // The shared gains see the summed gradient of the diagonal. Their sum
        // with the residual is what is stored, so the kernels slice one
        // ordinary grid.
        let old = grid.gain.value;
        let mut gain_grad = [0.0; 3];
        for cell in grad.as_chunks::<12>().0 {
            for c in 0..3 {
                gain_grad[c] += cell[5 * c];
            }
        }
        let gain_rate = GAIN_RATE_MULTIPLIER * self.gain_scale;
        grid.gain.step(&gain_grad, scale.scaled(gain_rate));
        // Proximal step for the L1 penalty in Adam's diagonal metric.
        let step = lr * gain_rate * scale.second;
        for (value, second) in grid.gain.value.iter_mut().zip(grid.gain.second) {
            let shrink = step * GAIN_L1_WEIGHT / (second.sqrt() + scale.eps);
            *value = value.signum() * (value.abs() - shrink).max(0.0);
        }
        for cell in grid.adam.value.as_chunks_mut::<12>().0 {
            for c in 0..3 {
                cell[5 * c] += grid.gain.value[c] - old[c];
            }
        }
    }
}

/// PPISP parameters: nine per frame, 27 per camera.
pub(super) struct Isp {
    frames: Vec<Adam<FRAME_LEN>>,
    cameras: Vec<Adam<CAMERA_LEN>>,
    pub(super) groups: Vec<usize>,
    steps: u32,
    exposure_rate: f32,
    camera_rate: Vec<f32>,
}

impl Isp {
    pub(super) fn new(groups: Vec<usize>, cameras: usize, total: u32) -> Self {
        // A camera's vignetting and tone curve get a gradient from every one
        // of its frames, a frame's exposure and color only from itself. At
        // the reference's equal rates the shared tone curve moves first and
        // takes the scene's overall brightness with it, which leaves the
        // splats with shifted colors. Dividing the camera rate by
        // sqrt(frames) keeps that common change in the splats. Not part of
        // the reference.
        let mut counts = vec![0usize; cameras];
        for &camera in &groups {
            counts[camera] += 1;
        }
        let camera_rate = counts
            .into_iter()
            .map(|n| 1.0 / (n.max(1) as f32).sqrt())
            .collect();
        Self {
            frames: vec![Adam::new([0.0; FRAME_LEN]); groups.len()],
            cameras: vec![Adam::new(identity_camera()); cameras],
            exposure_rate: visit_scale(groups.len(), total, MAX_EXPOSURE_SCALE),
            groups,
            steps: 0,
            camera_rate,
        }
    }

    pub(super) fn frame(&self, id: usize) -> &Frame {
        &self.frames[id].value
    }

    pub(super) fn camera(&self, id: usize) -> &Camera {
        &self.cameras[id].value
    }

    /// Dense Adam step, as in the reference: the regularizers act on means
    /// over all frames and cameras, so every row moves on every step, not
    /// only the frame that was rendered. `frame_grad` and `camera_grad` are
    /// the image-loss gradients of `frame` and its camera. Each update costs
    /// O(frames + cameras) on the host.
    pub(super) fn update(
        &mut self,
        frame: usize,
        frame_grad: &Frame,
        camera_grad: &Camera,
        lr: f32,
    ) {
        let count = self.frames.len();
        let mut mean = [0.0f64; FRAME_LEN];
        for f in &self.frames {
            for (m, v) in mean.iter_mut().zip(f.value) {
                *m += f64::from(v) / count as f64;
            }
        }
        let frame_reg = frame_prior(&mean.map(|x| x as f32)).1;
        let camera = self.groups[frame];
        self.steps += 1;
        let scale = AdamScale::new(lr, self.steps);
        for (i, f) in self.frames.iter_mut().enumerate() {
            let mut g = frame_reg.map(|x| x / count as f32);
            if i == frame {
                for (v, d) in g.iter_mut().zip(frame_grad) {
                    *v += d;
                }
            }
            let exposure = f.value[EXPOSURE];
            f.step(&g, scale);
            // An Adam step is linear in its rate.
            f.value[EXPOSURE] = exposure + self.exposure_rate * (f.value[EXPOSURE] - exposure);
        }
        let cameras = self.cameras.len() as f32;
        for (i, cam) in self.cameras.iter_mut().enumerate() {
            let mut g = camera_prior(&cam.value).1.map(|x| x / cameras);
            if i == camera {
                for (v, d) in g.iter_mut().zip(camera_grad) {
                    *v += d;
                }
            }
            cam.step(&g, scale.scaled(self.camera_rate[i]));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::appearance::parameters::{ISP_LEN, unpack_gradient};

    fn isp_update(isp: &mut Isp, frame: usize, grad: &[f32; ISP_LEN], lr: f32) {
        let (df, dc) = unpack_gradient(isp.frame(frame), isp.camera(isp.groups[frame]), grad);
        isp.update(frame, &df, &dc, lr);
    }

    #[test]
    fn bias_corrected_adam_matches_the_dense_reference() {
        let mut adam = Adam::new([0.35, -0.8]);
        for (step, grad, lr) in [
            (1, [0.4, -0.7], 0.01),
            (2, [-0.1, 0.5], 0.006),
            (3, [0.0, 0.2], 0.002),
        ] {
            adam.step(&grad, AdamScale::new(lr, step));
        }
        assert!((adam.value[0] - 0.3364574).abs() < 1e-7);
        assert!((adam.value[1] + 0.7894452).abs() < 1e-7);
    }

    #[test]
    fn inactive_grids_are_lazy_and_stable_across_visits() {
        let mut grids = Grids::new(5000, 5000 * 100);
        assert!(grids.views.iter().all(Option::is_none));
        for id in [4999, 1, 4999] {
            grids.update(id, &[1.0; GRID_LEN], 0.01);
        }
        assert_eq!(grids.views.iter().flatten().count(), 2);
        assert!(grids.value(0).iter().all(|v| *v == 0.0));
        assert!((grids.value(4999)[1] + 0.02).abs() < 1e-6);
        assert!((grids.value(1)[1] + 0.01).abs() < 1e-6);
    }

    #[test]
    fn diagonal_gains_are_shared_across_nodes() {
        let mut grids = Grids::new(1, 30_000);
        let mut grad = [0.0; GRID_LEN];
        grad[0] = 1.0;
        grids.update(0, &grad, 0.00025);
        let cells = grids.value(0).as_chunks::<12>().0;
        // Gain step 0.02 less the proximal shrink 0.0005, plus the residual.
        assert!((cells[0][0] + 0.01975).abs() < 1e-6);
        assert!((cells[1][0] + 0.0195).abs() < 1e-6);
        assert_eq!(cells[1][5], 0.0);
        // A gradient below the L1 weight leaves the gain at identity.
        let mut neutral = Grids::new(1, 30_000);
        grad[0] = 0.01;
        neutral.update(0, &grad, 0.00025);
        assert_eq!(neutral.value(0)[12], 0.0);
    }

    /// A view's gain must be able to move as far over a run with 2,000 views
    /// as with 300. Under a steady gradient its travel is the summed rate
    /// over the view's own visits. The affine coefficients keep their rate
    /// and travel less.
    #[test]
    fn gain_travel_does_not_shrink_with_view_count() {
        let total = 30_000;
        let travel = |views: usize| {
            let mut grids = Grids::new(views, total);
            let mut grad = [0.0; GRID_LEN];
            for cell in grad.as_chunks_mut::<12>().0 {
                cell[0] = -1.0;
                cell[3] = -1.0;
            }
            for step in (0..total).step_by(views) {
                grids.update(0, &grad, rate(step, total, true));
            }
            (grids.value(0)[0], grids.value(0)[3])
        };
        let (gain, offset) = travel(300);
        // Enough for a one-stop exposure change in display-encoded color.
        assert!(gain > 0.4, "{gain}");
        for views in [1000, 2000] {
            let (many_gain, many_offset) = travel(views);
            assert!(
                (many_gain / gain - 1.0).abs() < 0.15,
                "{views}: {many_gain}"
            );
            assert!(many_offset < 0.5 * offset);
        }
        // Past the limit the travel falls off again, in proportion.
        assert!(travel(4800).0 < 0.6 * gain);
    }

    /// PPISP steps every frame on every iteration, so between its visits a
    /// frame's exposure coasts on its Adam moments. With the scaled rate a
    /// rarely visited frame must travel at least as far as a frame visited
    /// 100 times, and not several times further. A fifth of the usual run
    /// length with a fifth of the views gives the same visits per frame.
    #[test]
    fn exposure_travel_does_not_shrink_with_view_count() {
        let total = 6_000;
        let exposure = |views: usize| {
            let mut isp = Isp::new(vec![0; views], 1, total);
            let mut grad = [0.0; FRAME_LEN];
            grad[EXPOSURE] = -1.0;
            for step in 0..total {
                let frame = step as usize % views;
                let grad = if frame == 0 { grad } else { [0.0; FRAME_LEN] };
                isp.update(frame, &grad, &[0.0; CAMERA_LEN], rate(step, total, false));
            }
            isp.frame(0)[EXPOSURE]
        };
        let few = exposure(60);
        // A fifth of the steps also moves it less far than a full run does.
        assert!(few > 0.3, "{few}");
        for views in [200, 400] {
            let many = exposure(views);
            assert!(
                many > 0.9 * few && many < 2.5 * few,
                "{views}: {many} vs {few}"
            );
        }
    }

    /// The scale for rarely visited views, its two limits, and what it
    /// applies to.
    #[test]
    fn rare_visits_scale_only_the_gain_and_the_exposure() {
        let total = 30_000;
        assert_eq!(Grids::new(300, total).gain_scale, 1.0);
        assert_eq!(Grids::new(900, total).gain_scale, 3.0);
        assert_eq!(Grids::new(4800, total).gain_scale, 8.0);
        assert_eq!(Isp::new(vec![0; 300], 1, total).exposure_rate, 1.0);
        assert_eq!(Isp::new(vec![0; 900], 1, total).exposure_rate, 3.0);
        assert_eq!(Isp::new(vec![0; 1800], 1, total).exposure_rate, 4.0);
        // One grid step at scale 3 triples the gain's Adam step (0.02) and
        // its proximal shrink (0.0005), not the affine coefficient's step.
        let mut grids = Grids::new(900, total);
        let mut grad = [0.0; GRID_LEN];
        grad[0] = 1.0;
        grids.update(0, &grad, 0.00025);
        let cells = grids.value(0).as_chunks::<12>().0;
        assert!((cells[1][0] + 3.0 * 0.0195).abs() < 1e-6);
        assert!((cells[0][0] + 3.0 * 0.0195 + 0.00025).abs() < 1e-6);
        // Of a frame's parameters only the exposure is scaled.
        let mut isp = Isp::new(vec![0; 900], 1, total);
        let mut grad = [0.0; FRAME_LEN];
        grad[..2].fill(1.0);
        isp.update(0, &grad, &[0.0; CAMERA_LEN], 0.002);
        assert!((isp.frame(0)[0] / isp.frame(0)[1] - 3.0).abs() < 1e-3);
    }

    #[test]
    fn schedules_peak_at_the_tuned_rates() {
        assert_eq!(rate(1000, 30_000, true), 0.00025);
        assert_eq!(rate(500, 30_000, false), 0.002);
        for grid in [false, true] {
            let warm = if grid { 1000 } else { 500 };
            let total = warm + 10_001;
            let base = rate(warm, total, grid);
            for (step, fraction) in [(0, 0.01), (warm + 5000, 0.1), (total - 1, 0.01)] {
                assert!((rate(step, total, grid) / base - fraction).abs() < 1e-6);
            }
            assert!(rate(0, 30_000, grid) < rate(warm, 30_000, grid));
            assert!(rate(warm + 1, 30_000, grid) < rate(warm, 30_000, grid));
            // LOD phases run past the schedule and hold its final rate.
            assert_eq!(rate(29_999, 30_000, grid), rate(42_000, 30_000, grid));
            // Short runs warm up for a tenth of their steps.
            assert!(rate(8, 100, grid) < rate(9, 100, grid));
            assert!(rate(9, 100, grid) > rate(10, 100, grid));
            // A schedule of one iteration (a run resumed at its last one)
            // is at the final rate, also in the LOD phases that follow.
            for total in [0, 1] {
                for step in [0, 1, 5_000] {
                    assert_eq!(rate(step, total, grid), rate(29_999, 30_000, grid));
                }
            }
            assert!(rate(1, 2, grid) < 0.011 * rate(0, 2, grid));
        }
    }

    #[test]
    fn shared_camera_step_scales_with_view_count() {
        let groups = vec![0, 0, 0, 0, 1];
        let mut frequent = Isp::new(groups.clone(), 2, 30_000);
        let mut single = Isp::new(groups, 2, 30_000);
        let mut grad = [0.0; ISP_LEN];
        grad[12] = 1.0;
        isp_update(&mut frequent, 0, &grad, 0.002);
        isp_update(&mut single, 4, &grad, 0.002);
        assert!((frequent.camera(0)[2] / single.camera(1)[2] - 0.5).abs() < 1e-5);
    }

    #[test]
    fn frame_and_camera_state_have_distinct_updates() {
        let mut isp = Isp::new(vec![0, 1, 0], 2, 30_000);
        let mut d = [0.0; ISP_LEN];
        d[0] = 0.2;
        d[12] = 1.0;
        isp_update(&mut isp, 2, &d, 0.002);
        assert!(isp.frame(2)[0] < 0.0);
        assert_eq!(isp.frame(0)[0], 0.0);
        assert!(isp.camera(0)[2] < 0.0);
        assert_eq!(isp.camera(1)[2], 0.0);
        isp_update(&mut isp, 1, &[0.0; ISP_LEN], 0.002);
        // The prior on the mean exposure also moves the frame that was not rendered.
        assert!(isp.frame(0)[0] > 0.0);
    }
}
