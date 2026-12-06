//! Train-time appearance compensation: a per-view color correction between
//! the render and the loss, for captures whose exposure or white balance
//! changes from photo to photo. The splats keep the uncorrected colors. The
//! viewer, evaluation, exports and LOD pruning never apply a correction.
//!
//! The fitted parameters live on the host beside the scene, independent of
//! splat count, refine and LOD. Each step uploads the parameters of the view
//! being trained, corrects the render in one kernel, and later reads the
//! parameter gradient back for a host Adam step.
//!
//! The two models follow `BilaRF` with gsplat's `lib_bilagrid.py`, and
//! nv-tlabs/ppisp. They differ from those where the reference setting
//! changed the colors of a consistently exposed capture, or assumed a
//! trainer that steps every view's parameters on every iteration:
//!
//! - Bilateral grid: 4 x 4 x 4 cells and an eighth of gsplat's learning
//!   rate, so the cells only make slow, local corrections. One gain per
//!   color channel and image follows exposure and white balance, under an
//!   L1 penalty that keeps it at identity unless the photo differs. A grid's
//!   optimizer state only advances when its image is trained.
//! - PPISP: no controller network. A camera's learning rate is divided by
//!   the square root of its image count. After the first 1,000 steps (a
//!   tenth of shorter runs), every other step trains images whose fitted
//!   exposure and white balance are near neutral through their camera's
//!   vignetting alone. Vignetting is penalized in both directions, which in
//!   effect leaves one quadratic coefficient per color channel. Rendered
//!   colors are non-negative; defensively, any negative part of a color
//!   (rounding can leave one when a transparent render is un-premultiplied)
//!   is kept out of the chromaticity stage and the tone curve.
//! - Both: when a capture has so many images that each is trained fewer
//!   than 100 times, the grid's gain and PPISP's exposure learn faster in
//!   proportion, up to 8 and 4 times.
//!
//! Credits, all Apache-2.0. The bilateral grid follows "Bilateral Guided
//! Radiance Field Processing" (`BilaRF`) by Yuehao Wang, Chaoyi Wang,
//! Bingchen Gong and Tianfan Xue (<https://github.com/yuehaowang/bilarf>), and
//! gsplat's `examples/lib_bilagrid.py`
//! (<https://github.com/nerfstudio-project/gsplat>): Copyright 2024 the
//! Regents of the University of California, Nerfstudio Team and contributors;
//! Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES; Copyright 2024 Yuehao
//! Wang. The PPISP color model, parameter transforms and regularizers are
//! adapted from PPISP by Isaac Deutsch, Nicolas Moënne-Loccoz, Gavriel State
//! and Zan Gojcic (<https://github.com/nv-tlabs/ppisp>), Copyright (c)
//! 2025-2026 NVIDIA CORPORATION & AFFILIATES.

mod kernels;
mod ops;
mod optimizer;
mod parameters;
#[cfg(test)]
mod tests;

use crate::config::TrainConfig;
use brush_cube::bytemuck::bytes_of;
use brush_dataset::scene::Scene;
use brush_render::{camera::Camera, kernels::camera_model::CameraModel};
use burn::tensor::{Device, Gradients, Tensor, TensorData, Transaction};
use optimizer::{Grids, Isp, rate};
use parameters::{
    CRF, GRID_LEN, ISP_LEN, VIGNETTING, VIGNETTING_LEN, pack, pack_vignetting, unpack_gradient,
};
use std::collections::HashMap;

// Adapted from the lanxinger/brush fork's `camera_groups`, which builds on PR #483's grouping.
/// Views with the same key share PPISP's per-camera parameters.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum CameraKey {
    /// Camera ID from the dataset (COLMAP).
    Source(i32),
    /// Without an ID, identical intrinsics and distortion.
    Calibration {
        fov: [u64; 2],
        center: [u32; 2],
        lens: u8,
        distortion: [u32; 8],
    },
}

impl CameraKey {
    fn new(id: Option<i32>, cam: &Camera) -> Self {
        if let Some(id) = id {
            return Self::Source(id);
        }
        let (lens, bytes) = match &cam.camera_model {
            CameraModel::Pinhole => (0, &[][..]),
            CameraModel::KannalaBrandt4(p) => (1, bytes_of(p)),
            CameraModel::RadialTangential8(p) => (2, bytes_of(p)),
            CameraModel::ThinPrismFisheye(p) => (3, bytes_of(p)),
        };
        let bits = |value: f32| if value == 0.0 { 0 } else { value.to_bits() };
        let mut distortion = [0; 8];
        let (coefficients, remainder) = bytes.as_chunks::<4>();
        assert!(
            remainder.is_empty() && coefficients.len() <= distortion.len(),
            "camera calibration key must include every distortion coefficient"
        );
        for (word, &chunk) in distortion.iter_mut().zip(coefficients) {
            *word = bits(f32::from_ne_bytes(chunk));
        }
        Self::Calibration {
            fov: [cam.fov_x.to_bits(), cam.fov_y.to_bits()],
            center: cam.center_uv.to_array().map(bits),
            lens,
            distortion,
        }
    }
}

enum Model {
    Grid(Grids),
    Isp(Isp),
}

pub struct Appearance {
    model: Model,
    /// Global iteration at which the learning-rate schedule starts.
    start: u32,
    /// Length of the schedule in iterations.
    total: u32,
    /// Parameter gradients that are still on the device, oldest first.
    pending: Vec<Pending>,
}

struct Pending {
    view: usize,
    /// Iteration on the learning-rate schedule.
    step: u32,
    /// PPISP only: the step applied nothing but the camera's vignetting.
    anchor: bool,
    gradient: Tensor<1>,
}

impl Pending {
    /// A non-finite gradient, or one whose square overflows Adam's second
    /// moment, would stick in the optimizer state. Such a step is skipped.
    fn checked<'a, const N: usize>(&self, data: &'a TensorData) -> Option<&'a [f32; N]> {
        let gradient: &[f32; N] = data
            .as_slice::<f32>()
            .ok()
            .and_then(|values| values.try_into().ok())
            .expect("Unexpected appearance gradient shape");
        let usable = gradient.iter().all(|v| (v * v).is_finite());
        if !usable {
            log::warn!(
                "Skipping non-finite appearance gradient for view {} at step {}",
                self.view,
                self.step
            );
        }
        usable.then_some(gradient)
    }
}

/// The parameters of one training view on the device, for one step.
pub(crate) struct Active {
    view: usize,
    step: u32,
    anchor: bool,
    pub(crate) params: Tensor<1>,
}

/// Apply a correction to a render. `background` is the color the rasterizer
/// composited behind a view with real transparency: the correction then
/// applies to the foreground, and the background and coverage stay as
/// rendered. `None` corrects the image as rendered.
pub(crate) fn correct_image(
    image: Tensor<3>,
    params: Tensor<1>,
    background: Option<glam::Vec3>,
) -> Tensor<3> {
    ops::correct(image, params, background)
}

impl Appearance {
    /// `None` unless `--bilateral-grid` or `--ppisp` is set. The command line
    /// lets the last of the two win; a config with both set uses PPISP.
    ///
    /// The fitted parameters are not part of an export, so a run resumed at
    /// `start_iter` fits them again from identity. Its schedule therefore
    /// covers the remaining iterations instead of continuing at the decayed
    /// rate, which would leave them no room to move. A short remainder is a
    /// short schedule: warmup, peak and decay are all compressed into it.
    /// A run resumed at or past the end of its schedule (in a LOD phase)
    /// has no remainder and stays at the final rate, where the correction
    /// hardly moves from identity.
    pub fn new(config: &TrainConfig, train: &Scene, start_iter: u32) -> Option<Self> {
        let views = train.views.len();
        let start = if start_iter < config.total_train_iters {
            start_iter
        } else {
            0
        };
        let total = config.total_train_iters - start;
        let model = if config.ppisp {
            let mut cameras = HashMap::new();
            let groups: Vec<_> = train
                .views
                .iter()
                .map(|v| {
                    let next = cameras.len();
                    *cameras
                        .entry(CameraKey::new(v.camera_id, &v.camera))
                        .or_insert(next)
                })
                .collect();
            log::info!(
                "Appearance compensation: PPISP, {views} training views from {} cameras",
                cameras.len()
            );
            if views > 1 && cameras.len() >= views - views / 10 {
                log::warn!(
                    "Almost every training view has its own camera, so PPISP fits vignetting and a tone curve per image. Views share a camera when they have the same COLMAP camera ID or, when the dataset has no camera IDs, the same intrinsics and distortion. COLMAP gives every image its own camera by default (single_camera=0); reconstructing with shared intrinsics groups them."
                );
            }
            Model::Isp(Isp::new(groups, cameras.len(), total))
        } else if config.bilateral_grid {
            log::info!("Appearance compensation: bilateral grid, {views} training views");
            Model::Grid(Grids::new(views, total))
        } else {
            return None;
        };
        Some(Self {
            model,
            start,
            total,
            pending: Vec::new(),
        })
    }

    /// The correction to train `view` through at global iteration `step`.
    pub(crate) fn active(&self, view: usize, step: u32, device: &Device) -> Active {
        let step = step.saturating_sub(self.start);
        let mut anchor = false;
        let params = match &self.model {
            Model::Grid(grid) => Tensor::from_floats(grid.value(view).as_slice(), device),
            Model::Isp(isp) => {
                let camera = isp.camera(isp.groups[view]);
                // PPISP cannot tell an exposure or tone curve shared by all
                // frames from a change of the scene's own colors. After the
                // first 1,000 steps (a tenth of shorter runs), every other
                // step therefore trains frames whose fitted exposure and
                // white balance are within 10% of neutral through their
                // camera's vignetting alone, which ties the splats to those
                // photos and pulls the tone curve toward identity. Vignetting
                // stays on because it has a prior of its own and these steps
                // would otherwise undo a fitted lens falloff. Not in the
                // reference.
                anchor = step >= (self.total / 10).min(1_000)
                    && step.is_multiple_of(2)
                    && parameters::near_identity(isp.frame(view));
                let p = if anchor {
                    pack_vignetting(camera)
                } else {
                    pack(isp.frame(view), camera)
                };
                Tensor::from_floats(p.as_slice(), device)
            }
        };
        Active {
            view,
            step,
            anchor,
            params: params.require_grad(),
        }
    }

    /// Queue the parameter gradient of a finished backward pass.
    pub(crate) fn submit(&mut self, active: Active, grads: &mut Gradients) {
        let Active {
            view,
            step,
            anchor,
            params,
        } = active;
        let gradient = params
            .grad_remove(grads)
            .expect("Appearance gradients need to be calculated.")
            .without_autodiff();
        self.pending.push(Pending {
            view,
            step,
            anchor,
            gradient,
        });
    }

    /// Called before `view` is trained, while its forward pass runs. A
    /// readback stalls the GPU queue, so gradients are collected a few steps
    /// at a time: four for the grid, whose views are independent, and two
    /// for PPISP, whose dense update (shared camera, priors, momentum) then
    /// reaches the next view one step late. A view always sees the update
    /// from its own previous gradient.
    pub(crate) async fn before_view(&mut self, view: usize) {
        let group = match self.model {
            Model::Grid(_) => 4,
            Model::Isp(_) => 2,
        };
        if self.pending.len() >= group || self.pending.iter().any(|p| p.view == view) {
            self.flush().await;
        }
    }

    /// Apply every queued gradient.
    async fn flush(&mut self) {
        if self.pending.is_empty() {
            return;
        }
        let reads = self.pending.iter().fold(Transaction::default(), |t, p| {
            t.register(p.gradient.clone())
        });
        let data = reads
            .execute_async()
            .await
            .expect("Failed to read appearance gradients");
        let pending = std::mem::take(&mut self.pending);
        match &mut self.model {
            Model::Grid(grid) => {
                for (p, data) in pending.iter().zip(&data) {
                    if let Some(gradient) = p.checked::<GRID_LEN>(data) {
                        grid.update(p.view, gradient, rate(p.step, self.total, true));
                    }
                }
            }
            Model::Isp(isp) => {
                // Pull every gradient back through the parameter values that
                // produced its image, before any of them is updated.
                let updates: Vec<_> = pending
                    .iter()
                    .zip(&data)
                    .filter_map(|(p, data)| {
                        let gradient = p.checked::<ISP_LEN>(data)?;
                        if p.anchor {
                            // Only the vignetting was active and it is not
                            // reparameterized.
                            let mut camera = [0.0; parameters::CAMERA_LEN];
                            camera[..VIGNETTING_LEN].copy_from_slice(&gradient[VIGNETTING..CRF]);
                            return Some((p, ([0.0; parameters::FRAME_LEN], camera)));
                        }
                        let camera = isp.camera(isp.groups[p.view]);
                        Some((p, unpack_gradient(isp.frame(p.view), camera, gradient)))
                    })
                    .collect();
                for (p, (frame, camera)) in updates {
                    isp.update(p.view, &frame, &camera, rate(p.step, self.total, false));
                }
            }
        }
    }
}
