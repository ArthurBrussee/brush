//! Per-view appearance compensation modules (PR #483):
//! - [`BilateralGrid`]: per-view 3D bilateral grid (`16×16×8`) of `3×4` affine color transforms
//!   with total-variation smoothness regularization.
//! - [`Ppisp`]: Physically-Plausible ISP modeling per-view exposure, shared radial vignetting,
//!   per-view `3×3` color correction, and a shared C1-continuous monotonic camera response function.
//! - [`AppearanceCompensation`]: unified wrapper supporting either model standalone or both in
//!   hybrid order (`PPISP` followed by `BilateralGrid`).

use crate::{
    adam_scaled::{AdamScaled, AdamState},
    config::TrainConfig,
};
use burn::tensor::{Device, Gradients, Tensor, activation::sigmoid, s};

const GRID_W: usize = 16;
const GRID_H: usize = 16;
const GRID_L: usize = 8;
const GRID_CELLS: usize = GRID_W * GRID_H * GRID_L;

/// Step one autodiff leaf tensor using `AdamScaled` on its inner device.
fn step_tensor<const D: usize>(
    adam: &AdamScaled,
    lr: f64,
    tensor: Tensor<D>,
    state: &mut AdamState<D>,
    grads: &mut Gradients,
) -> Tensor<D> {
    let Some(grad) = tensor.grad_remove(grads) else {
        return tensor;
    };
    let stepped = adam.step(lr, tensor.inner(), &grad, None, state);
    Tensor::from_inner(stepped).require_grad()
}

/// Per-view 3D bilateral grid (`GRID_L × GRID_H × GRID_W`) storing a `3×4` affine color transform
/// per cell, initialized to identity.
pub(crate) struct BilateralGrid {
    /// `[num_views, GRID_CELLS, 12]` on the autodiff device.
    grids: Tensor<3>,
    /// `[1, 12]` identity affine transform on the inner device for anchor regularization.
    identity_row: Tensor<2>,
    num_views: usize,
    lr: f64,
    tv_weight: f32,
    optim_state: AdamState<3>,
}

impl BilateralGrid {
    pub(crate) fn new(num_views: usize, lr: f64, tv_weight: f32, device: &Device) -> Self {
        let num_views = num_views.max(1);
        let inner_dev = device.clone().inner();

        let id_cell: [f32; 12] = [
            1.0, 0.0, 0.0, 0.0, // R
            0.0, 1.0, 0.0, 0.0, // G
            0.0, 0.0, 1.0, 0.0, // B
        ];
        let mut init = Vec::with_capacity(num_views * GRID_CELLS * 12);
        for _ in 0..(num_views * GRID_CELLS) {
            init.extend_from_slice(&id_cell);
        }
        let grids_flat = Tensor::<1>::from_floats(init.as_slice(), &inner_dev);
        let grids_inner = grids_flat.reshape([num_views, GRID_CELLS, 12]);
        let grids = Tensor::from_inner(grids_inner).require_grad();
        let id_flat = Tensor::<1>::from_floats(id_cell.as_slice(), &inner_dev);
        let identity_row = id_flat.reshape([1, 12]);

        Self {
            grids,
            identity_row,
            num_views,
            lr,
            tv_weight,
            optim_state: AdamState::new(None, false),
        }
    }

    /// Apply trilinearly-interpolated per-view affine color transform to `[H, W, 3]` RGB.
    /// Returns `(adjusted_rgb, regularization_loss)`.
    ///
    /// Grid coordinates and trilinear corner weights are computed detached on the inner device so
    /// autograd only retains `[N, 1]` scalar weights per corner rather than 8 copies of `[N, 12]`,
    /// keeping peak VRAM low on 6 GB GPUs.
    pub(crate) fn apply(&self, rgb: Tensor<3>, view_idx: usize) -> (Tensor<3>, Tensor<1>) {
        let [h, w, _] = rgb.dims();
        let n = h * w;
        let device = rgb.device();
        let inner_dev = device.clone().inner();
        let v = view_idx.min(self.num_views - 1);

        let grid_v = self
            .grids
            .clone()
            .slice(s![v..v + 1, .., ..])
            .reshape([GRID_CELLS, 12]);

        // Compute detached guidance luminance and normalized grid coordinates on inner device.
        let rgb_inner = rgb.clone().inner();
        let luma = (rgb_inner.clone().slice(s![.., .., 0..1]) * 0.299
            + rgb_inner.clone().slice(s![.., .., 1..2]) * 0.587
            + rgb_inner.slice(s![.., .., 2..3]) * 0.114)
            .clamp(0.0, 1.0)
            .reshape([n]);

        let xs: Vec<f32> = (0..w)
            .map(|x| ((x as f32 + 0.5) / w.max(1) as f32) * (GRID_W - 1) as f32)
            .collect();
        let ys: Vec<f32> = (0..h)
            .map(|y| ((y as f32 + 0.5) / h.max(1) as f32) * (GRID_H - 1) as f32)
            .collect();

        let gx = Tensor::<1>::from_floats(xs.as_slice(), &inner_dev)
            .reshape([1, w])
            .repeat_dim(0, h)
            .reshape([n]);
        let gy = Tensor::<1>::from_floats(ys.as_slice(), &inner_dev)
            .reshape([h, 1])
            .repeat_dim(1, w)
            .reshape([n]);
        let gl = luma.mul_scalar((GRID_L - 1) as f32);

        let x0 = gx.clone().floor().clamp(0.0, (GRID_W - 2) as f32);
        let y0 = gy.clone().floor().clamp(0.0, (GRID_H - 2) as f32);
        let l0 = gl.clone().floor().clamp(0.0, (GRID_L - 2) as f32);

        let fx = (gx - x0.clone()).clamp(0.0, 1.0);
        let fy = (gy - y0.clone()).clamp(0.0, 1.0);
        let fl = (gl - l0.clone()).clamp(0.0, 1.0);

        let fx0 = -fx.clone() + 1.0;
        let fy0 = -fy.clone() + 1.0;
        let fl0 = -fl.clone() + 1.0;

        let x0_i = x0.int();
        let y0_i = y0.int();
        let l0_i = l0.int();
        let x1_i = x0_i.clone().add_scalar(1);
        let y1_i = y0_i.clone().add_scalar(1);
        let l1_i = l0_i.clone().add_scalar(1);

        let stride_y = GRID_W as i32;
        let stride_l = (GRID_H * GRID_W) as i32;

        let corners = [
            (&l0_i, &y0_i, &x0_i, fl0.clone() * fy0.clone() * fx0.clone()),
            (&l0_i, &y0_i, &x1_i, fl0.clone() * fy0.clone() * fx.clone()),
            (&l0_i, &y1_i, &x0_i, fl0.clone() * fy.clone() * fx0.clone()),
            (&l0_i, &y1_i, &x1_i, fl0 * fy.clone() * fx.clone()),
            (&l1_i, &y0_i, &x0_i, fl.clone() * fy0.clone() * fx0.clone()),
            (&l1_i, &y0_i, &x1_i, fl.clone() * fy0 * fx.clone()),
            (&l1_i, &y1_i, &x0_i, fl.clone() * fy.clone() * fx0),
            (&l1_i, &y1_i, &x1_i, fl * fy * fx),
        ];

        let mut affine: Option<Tensor<2>> = None;
        for (li, yi, xi, weight_inner) in corners {
            let idx_inner =
                li.clone().mul_scalar(stride_l) + yi.clone().mul_scalar(stride_y) + xi.clone();
            let flat_idx = idx_inner.to_device(&device);
            let corner_vals = grid_v.clone().select(0, flat_idx);
            let w_diff = Tensor::from_inner(weight_inner).unsqueeze_dim::<2>(1);
            let term = corner_vals * w_diff;
            affine = Some(match affine {
                Some(acc) => acc + term,
                None => term,
            });
        }
        let affine = affine.expect("bilateral grid has 8 trilinear corners");

        let rgb_flat = rgb.reshape([n, 3]);
        let r = rgb_flat.clone().slice(s![.., 0..1]);
        let g = rgb_flat.clone().slice(s![.., 1..2]);
        let b = rgb_flat.slice(s![.., 2..3]);

        let out_r = r.clone() * affine.clone().slice(s![.., 0..1])
            + g.clone() * affine.clone().slice(s![.., 1..2])
            + b.clone() * affine.clone().slice(s![.., 2..3])
            + affine.clone().slice(s![.., 3..4]);
        let out_g = r.clone() * affine.clone().slice(s![.., 4..5])
            + g.clone() * affine.clone().slice(s![.., 5..6])
            + b.clone() * affine.clone().slice(s![.., 6..7])
            + affine.clone().slice(s![.., 7..8]);
        let out_b = r * affine.clone().slice(s![.., 8..9])
            + g * affine.clone().slice(s![.., 9..10])
            + b * affine.clone().slice(s![.., 10..11])
            + affine.slice(s![.., 11..12]);

        let adjusted = Tensor::cat(vec![out_r, out_g, out_b], 1)
            .clamp(0.0, 1.0)
            .reshape([h, w, 3]);

        // Smoothness (3D TV) + mild identity anchor on the active view's grid.
        let grid_4d = grid_v.clone().reshape([GRID_L, GRID_H, GRID_W, 12]);
        let dl = grid_4d.clone().slice(s![1.., .., .., ..])
            - grid_4d.clone().slice(s![..GRID_L - 1, .., .., ..]);
        let dh = grid_4d.clone().slice(s![.., 1.., .., ..])
            - grid_4d.clone().slice(s![.., ..GRID_H - 1, .., ..]);
        let dw = grid_4d.clone().slice(s![.., .., 1.., ..])
            - grid_4d.slice(s![.., .., ..GRID_W - 1, ..]);
        let tv_loss =
            dl.powi_scalar(2).mean() + dh.powi_scalar(2).mean() + dw.powi_scalar(2).mean();

        let id_diff = Tensor::from_inner(self.identity_row.clone());
        let anchor_loss = (grid_v - id_diff).powi_scalar(2).mean();
        let reg_loss =
            tv_loss * self.tv_weight + anchor_loss * (1e-4_f32 * self.tv_weight.max(1.0));

        (adjusted, reg_loss)
    }

    pub(crate) fn step(&mut self, adam: &AdamScaled, grads: &mut Gradients) {
        let grids = self.grids.clone();
        self.grids = step_tensor(adam, self.lr, grids, &mut self.optim_state, grads);
    }
}

/// Physically-Plausible ISP (`PPISP`) camera model:
/// 1. Per-view log2 exposure gain
/// 2. Shared per-channel radial vignetting (`1 + a1*r^2 + a2*r^4 + a3*r^6`)
/// 3. Per-view `3×3` color correction residual (`I + delta`)
/// 4. Shared per-channel C1-continuous monotonic CRF (toe, shoulder, gamma, inflection center)
///
/// All parameters initialize to exact identity (`f(rgb) == rgb`).
pub(crate) struct Ppisp {
    /// `[num_views]` log2 exposure stops.
    exposure: Tensor<1>,
    /// `[3, 2]` per-channel optical center offsets `(cx, cy)`.
    vignette_center: Tensor<2>,
    /// `[3, 3]` per-channel polynomial falloff coefficients `(a1, a2, a3)`.
    vignette_alpha: Tensor<2>,
    /// `[num_views, 3, 3]` per-view residual color correction matrix.
    color_delta: Tensor<3>,
    /// `[3, 4]` per-channel `(raw_toe, raw_shoulder, raw_gamma, raw_center)`.
    crf_params: Tensor<2>,
    num_views: usize,
    lr: f64,
    reg_weight: f32,
    exposure_opt: AdamState<1>,
    vignette_center_opt: AdamState<2>,
    vignette_alpha_opt: AdamState<2>,
    color_delta_opt: AdamState<3>,
    crf_params_opt: AdamState<2>,
}

impl Ppisp {
    pub(crate) fn new(num_views: usize, lr: f64, reg_weight: f32, device: &Device) -> Self {
        let num_views = num_views.max(1);
        let inner_dev = device.clone().inner();

        let exposure =
            Tensor::from_inner(Tensor::<1>::zeros([num_views], &inner_dev)).require_grad();
        let vignette_center =
            Tensor::from_inner(Tensor::<2>::zeros([3, 2], &inner_dev)).require_grad();
        let vignette_alpha =
            Tensor::from_inner(Tensor::<2>::zeros([3, 3], &inner_dev)).require_grad();
        let color_delta =
            Tensor::from_inner(Tensor::<3>::zeros([num_views, 3, 3], &inner_dev)).require_grad();
        let crf_params = Tensor::from_inner(Tensor::<2>::zeros([3, 4], &inner_dev)).require_grad();

        Self {
            exposure,
            vignette_center,
            vignette_alpha,
            color_delta,
            crf_params,
            num_views,
            lr,
            reg_weight,
            exposure_opt: AdamState::new(None, false),
            vignette_center_opt: AdamState::new(None, false),
            vignette_alpha_opt: AdamState::new(None, false),
            color_delta_opt: AdamState::new(None, false),
            crf_params_opt: AdamState::new(None, false),
        }
    }

    /// Apply the 4-stage physical ISP pipeline to `[H, W, 3]` RGB.
    /// Returns `(adjusted_rgb, regularization_loss)`.
    pub(crate) fn apply(&self, rgb: Tensor<3>, view_idx: usize) -> (Tensor<3>, Tensor<1>) {
        let [h, w, _] = rgb.dims();
        let device = rgb.device();
        let inner_dev = device.clone().inner();
        let v = view_idx.min(self.num_views - 1);

        // 1. Per-view exposure: rgb * 2^exposure.
        let exp_v = self.exposure.clone().slice(s![v..v + 1]).clamp(-4.0, 4.0);
        let gain = (exp_v * std::f32::consts::LN_2).exp().reshape([1, 1, 1]);
        let rgb = rgb * gain;

        // 2. Shared radial vignetting in isotropic normalized image coordinates.
        let max_dim = h.max(w).max(1) as f32;
        let us: Vec<f32> = (0..w)
            .map(|x| (x as f32 + 0.5 - 0.5 * w as f32) / max_dim)
            .collect();
        let vs: Vec<f32> = (0..h)
            .map(|y| (y as f32 + 0.5 - 0.5 * h as f32) / max_dim)
            .collect();
        let u_grid = Tensor::from_inner(
            Tensor::<1>::from_floats(us.as_slice(), &inner_dev)
                .reshape([1, w, 1])
                .repeat_dim(0, h),
        );
        let v_grid = Tensor::from_inner(
            Tensor::<1>::from_floats(vs.as_slice(), &inner_dev)
                .reshape([h, 1, 1])
                .repeat_dim(1, w),
        );

        let mut vig_channels = Vec::with_capacity(3);
        for c in 0..3 {
            let cx = self
                .vignette_center
                .clone()
                .slice(s![c..c + 1, 0..1])
                .clamp(-0.5, 0.5)
                .reshape([1, 1, 1]);
            let cy = self
                .vignette_center
                .clone()
                .slice(s![c..c + 1, 1..2])
                .clamp(-0.5, 0.5)
                .reshape([1, 1, 1]);
            let a1 = self
                .vignette_alpha
                .clone()
                .slice(s![c..c + 1, 0..1])
                .reshape([1, 1, 1]);
            let a2 = self
                .vignette_alpha
                .clone()
                .slice(s![c..c + 1, 1..2])
                .reshape([1, 1, 1]);
            let a3 = self
                .vignette_alpha
                .clone()
                .slice(s![c..c + 1, 2..3])
                .reshape([1, 1, 1]);

            let du = u_grid.clone() - cx;
            let dv = v_grid.clone() - cy;
            let r2 = du.powi_scalar(2) + dv.powi_scalar(2);
            let r4 = r2.clone().powi_scalar(2);
            let r6 = r4.clone() * r2.clone();
            let falloff = (a1 * r2 + a2 * r4 + a3 * r6 + 1.0).clamp(0.1, 2.0);
            vig_channels.push(rgb.clone().slice(s![.., .., c..c + 1]) * falloff);
        }

        // 3. Per-view 3x3 color correction matrix (I + color_delta[v]).
        let ccm_delta = self
            .color_delta
            .clone()
            .slice(s![v..v + 1, .., ..])
            .reshape([3, 3]);
        let r_in = vig_channels[0].clone();
        let g_in = vig_channels[1].clone();
        let b_in = vig_channels[2].clone();

        let mut ccm_channels = Vec::with_capacity(3);
        for c in 0..3 {
            let w0 = ccm_delta
                .clone()
                .slice(s![c..c + 1, 0..1])
                .reshape([1, 1, 1])
                + if c == 0 { 1.0 } else { 0.0 };
            let w1 = ccm_delta
                .clone()
                .slice(s![c..c + 1, 1..2])
                .reshape([1, 1, 1])
                + if c == 1 { 1.0 } else { 0.0 };
            let w2 = ccm_delta
                .clone()
                .slice(s![c..c + 1, 2..3])
                .reshape([1, 1, 1])
                + if c == 2 { 1.0 } else { 0.0 };
            ccm_channels.push(r_in.clone() * w0 + g_in.clone() * w1 + b_in.clone() * w2);
        }

        // 4. Shared C1-continuous monotonic CRF per channel.
        let mut crf_channels = Vec::with_capacity(3);
        for (c, chan) in ccm_channels.into_iter().enumerate() {
            let x = chan.clamp(1e-5, 1.0 - 1e-5);
            let toe = self
                .crf_params
                .clone()
                .slice(s![c..c + 1, 0..1])
                .clamp(-2.0, 2.0)
                .exp()
                .reshape([1, 1, 1]);
            let shoulder = self
                .crf_params
                .clone()
                .slice(s![c..c + 1, 1..2])
                .clamp(-2.0, 2.0)
                .exp()
                .reshape([1, 1, 1]);
            let gamma = self
                .crf_params
                .clone()
                .slice(s![c..c + 1, 2..3])
                .clamp(-1.5, 1.5)
                .exp()
                .reshape([1, 1, 1]);
            let center = sigmoid(self.crf_params.clone().slice(s![c..c + 1, 3..4]))
                .clamp(0.05, 0.95)
                .reshape([1, 1, 1]);

            let one_minus_c = -center.clone() + 1.0;
            // C1 continuity weight at x = center: a = (s * c) / (t * (1 - c) + s * c).
            let sc = shoulder.clone() * center.clone();
            let a = sc.clone() / (toe.clone() * one_minus_c.clone() + sc).clamp_min(1e-6);

            let low_ratio = (x.clone() / center.clone()).clamp(1e-5, 1.0);
            let y_low = a.clone() * (low_ratio.log() * toe).exp();

            let high_ratio = ((-x.clone() + 1.0) / one_minus_c).clamp(1e-5, 1.0);
            let y_high = -((-a + 1.0) * (high_ratio.log() * shoulder).exp()) + 1.0;

            let is_low = Tensor::from_inner((x.inner() - center.inner()).lower_elem(0.0).float());
            let y = is_low.clone() * y_low + (-is_low + 1.0) * y_high;
            let out_c = (y.clamp(1e-5, 1.0).log() * gamma).exp().clamp(0.0, 1.0);
            crf_channels.push(out_c);
        }

        let adjusted = Tensor::cat(crf_channels, 2);

        // Regularization: zero-mean exposure + L2 identity priors.
        let exp_zero_mean = self.exposure.clone().mean().powi_scalar(2);
        let exp_l2 = self.exposure.clone().powi_scalar(2).mean();
        let vig_l2 = self.vignette_center.clone().powi_scalar(2).mean()
            + self.vignette_alpha.clone().powi_scalar(2).mean();
        let color_l2 = self.color_delta.clone().powi_scalar(2).mean();
        let crf_l2 = self.crf_params.clone().powi_scalar(2).mean();

        let reg_sum = exp_zero_mean + exp_l2 * 0.1 + vig_l2 + color_l2 + crf_l2;
        let reg_loss = reg_sum * self.reg_weight;

        (adjusted, reg_loss)
    }

    pub(crate) fn step(&mut self, adam: &AdamScaled, grads: &mut Gradients) {
        let exposure = self.exposure.clone();
        self.exposure = step_tensor(adam, self.lr, exposure, &mut self.exposure_opt, grads);

        let vignette_center = self.vignette_center.clone();
        self.vignette_center = step_tensor(
            adam,
            self.lr,
            vignette_center,
            &mut self.vignette_center_opt,
            grads,
        );

        let vignette_alpha = self.vignette_alpha.clone();
        self.vignette_alpha = step_tensor(
            adam,
            self.lr,
            vignette_alpha,
            &mut self.vignette_alpha_opt,
            grads,
        );

        let color_delta = self.color_delta.clone();
        self.color_delta = step_tensor(
            adam,
            self.lr,
            color_delta,
            &mut self.color_delta_opt,
            grads,
        );

        let crf_params = self.crf_params.clone();
        self.crf_params = step_tensor(adam, self.lr, crf_params, &mut self.crf_params_opt, grads);
    }
}

/// Combined per-view appearance compensation wrapper (PR #483).
/// Applies `PPISP` first, then `BilateralGrid` when both are active.
pub(crate) struct AppearanceCompensation {
    adam: AdamScaled,
    ppisp: Option<Ppisp>,
    bilateral_grid: Option<BilateralGrid>,
}

impl AppearanceCompensation {
    pub(crate) fn from_config(
        config: &TrainConfig,
        num_views: usize,
        device: &Device,
    ) -> Option<Self> {
        if !config.bilateral_grid && !config.ppisp {
            return None;
        }
        let ppisp = config
            .ppisp
            .then(|| Ppisp::new(num_views, config.ppisp_lr, config.ppisp_reg_weight, device));
        let bilateral_grid = config.bilateral_grid.then(|| {
            BilateralGrid::new(
                num_views,
                config.bilateral_grid_lr,
                config.bilateral_grid_tv_weight,
                device,
            )
        });
        Some(Self {
            adam: AdamScaled::new(1e-8),
            ppisp,
            bilateral_grid,
        })
    }

    pub(crate) fn apply(
        &self,
        mut rgb: Tensor<3>,
        view_idx: usize,
    ) -> (Tensor<3>, Option<Tensor<1>>) {
        let mut total_reg: Option<Tensor<1>> = None;
        if let Some(ppisp) = &self.ppisp {
            let (out, reg) = ppisp.apply(rgb, view_idx);
            rgb = out;
            total_reg = Some(reg);
        }
        if let Some(grid) = &self.bilateral_grid {
            let (out, reg) = grid.apply(rgb, view_idx);
            rgb = out;
            total_reg = Some(match total_reg {
                Some(prev) => prev + reg,
                None => reg,
            });
        }
        (rgb, total_reg)
    }

    pub(crate) fn step(&mut self, grads: &mut Gradients) {
        if let Some(ppisp) = &mut self.ppisp {
            ppisp.step(&self.adam, grads);
        }
        if let Some(grid) = &mut self.bilateral_grid {
            grid.step(&self.adam, grads);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wasm_bindgen_test::wasm_bindgen_test;

    #[wasm_bindgen_test(unsupported = tokio::test)]
    async fn bilateral_grid_and_ppisp_initialize_as_identity_and_differentiate() {
        let device = Device::from(brush_cube::test_helpers::test_device().await).autodiff();
        let (h, w) = (12, 16);
        let data: Vec<f32> = (0..h * w * 3)
            .map(|i| ((i * 19 + 7) % 233) as f32 / 255.0 + 0.04)
            .collect();
        let rgb = Tensor::<1>::from_floats(data.as_slice(), &device)
            .reshape([h, w, 3])
            .require_grad();

        let mut cfg = TrainConfig::default();
        cfg.bilateral_grid = true;
        cfg.ppisp = true;

        let mut appearance =
            AppearanceCompensation::from_config(&cfg, 4, &device).expect("appearance enabled");
        let (out, reg) = appearance.apply(rgb.clone(), 1);
        let out_vec: Vec<f32> = out
            .clone()
            .into_data_async()
            .await
            .expect("read out")
            .try_into_vec()
            .expect("vec");
        let max_diff = out_vec
            .iter()
            .zip(&data)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "Appearance compensation should initialize near identity, max_diff={max_diff}"
        );

        let target = Tensor::<3>::full([h, w, 3], 0.5, &device);
        let mut loss = (out - target).powi_scalar(2).mean();
        if let Some(reg) = reg {
            loss = loss + reg;
        }
        let mut grads = loss.backward();
        let rgb_grad: Vec<f32> = rgb
            .grad(&grads)
            .expect("rgb should receive gradient")
            .into_data_async()
            .await
            .expect("read grad")
            .try_into_vec()
            .expect("vec");
        assert!(
            rgb_grad.iter().all(|g| g.is_finite()),
            "RGB gradients through appearance compensation must be finite"
        );
        appearance.step(&mut grads);
    }
}
