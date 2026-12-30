pub use brush_loss::RgbLossType;
use brush_render::gaussian_splats::SplatRenderMode;
use clap::{Parser, ValueEnum};
use serde::{Deserialize, Serialize};

/// Decay schedule applied to `--depth-loss-weight` over training.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum DepthDecay {
    /// Keep depth loss weight constant throughout training.
    #[default]
    None,
    /// Linearly decay from `1.0` to `end_factor` over `total_train_iters`.
    Linear,
    /// Cosine annealing from `1.0` to `end_factor` over `total_train_iters`.
    Cosine,
}

impl DepthDecay {
    /// Multiplier in `[end_factor, 1.0]` at iteration `step` out of `total_steps`.
    pub fn factor(self, step: u32, total_steps: u32, end_factor: f32) -> f32 {
        let t = (step as f32 / total_steps.max(1) as f32).clamp(0.0, 1.0);
        let end = end_factor.clamp(0.0, 1.0);
        match self {
            Self::None => 1.0,
            Self::Linear => 1.0 + (end - 1.0) * t,
            Self::Cosine => end + 0.5 * (1.0 - end) * (1.0 + (std::f32::consts::PI * t).cos()),
        }
    }
}

#[derive(Clone, Parser, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub struct TrainConfig {
    /// Total number of steps to train for.
    #[arg(long, help_heading = "Training options", default_value = "30000")]
    pub total_train_iters: u32,

    #[arg(long, help_heading = "Training options")]
    pub render_mode: Option<SplatRenderMode>,

    /// Start learning rate for the mean parameters.
    #[arg(long, help_heading = "Training options", default_value = "2e-5")]
    pub lr_mean: f64,

    /// Start learning rate for the mean parameters.
    #[arg(long, help_heading = "Training options", default_value = "2e-7")]
    pub lr_mean_end: f64,

    /// How much noise to add to the mean parameters of low opacity gaussians.
    #[arg(long, help_heading = "Training options", default_value = "50.0")]
    pub mean_noise_weight: f32,

    /// Learning rate for the base SH (RGB) coefficients.
    #[arg(long, help_heading = "Training options", default_value = "2e-3")]
    pub lr_coeffs_dc: f64,

    /// How much to divide the learning rate by for higher SH orders.
    #[arg(long, help_heading = "Training options", default_value = "10.0")]
    pub lr_coeffs_sh_scale: f32,

    /// Learning rate for the opacity parameter.
    #[arg(long, help_heading = "Training options", default_value = "0.012")]
    pub lr_opac: f64,

    /// Learning rate for the scale parameters.
    #[arg(long, help_heading = "Training options", default_value = "5e-3")]
    pub lr_scale: f64,

    /// Learning rate for the rotation parameters.
    #[arg(long, help_heading = "Training options", default_value = "2e-3")]
    pub lr_rotation: f64,

    /// Max nr. of splats. This is only an upper bound, the actual final number of splats is NOT determined by this.
    #[arg(long, help_heading = "Refine options", default_value = "10000000")]
    pub max_splats: u32,

    /// Frequency of 'refinement' where gaussians are replaced and densified. This should
    /// roughly be the number of images it takes to properly "cover" your scene.
    #[arg(
        long,
        help_heading = "Refine options",
        default_value = "200",
        value_parser = clap::value_parser!(u32).range(1..)
    )]
    pub refine_every: u32,

    /// Threshold to control splat growth. Lower means faster growth.
    #[arg(long, help_heading = "Refine options", default_value = "0.0025")]
    pub growth_grad_threshold: f32,

    /// What fraction of splats that are deemed as needing to grow do actually grow.
    /// Increase this to make splats grow more aggressively.
    #[arg(long, help_heading = "Refine options", default_value = "0.25")]
    pub growth_select_fraction: f32,

    /// Iteration at which splat growth starts. Clamped to `growth_stop_iter`.
    #[arg(long, help_heading = "Refine options", default_value = "0")]
    pub growth_start_iter: u32,

    /// Period after which splat growth stops.
    #[arg(long, help_heading = "Refine options", default_value = "15000")]
    pub growth_stop_iter: u32,

    /// Split any splat whose max screen-space extent exceeds this fraction of
    /// the image dimension, shrinking the children so they land at (at most)
    /// this size on screen. 0 disables.
    #[arg(long, help_heading = "Refine options", default_value = "0.5")]
    pub split_at_screen_size: f32,

    /// Weight of SSIM loss (compared to photometric RGB loss).
    #[clap(long, help_heading = "Training options", default_value = "0.2")]
    pub ssim_weight: f32,

    /// Per-pixel photometric RGB loss function (`l1`, `charbonnier`, or `huber`).
    /// `charbonnier` and `huber` reduce sensitivity to bright dust particles and glare.
    #[arg(long, help_heading = "Training options", default_value = "l1")]
    pub rgb_loss: RgbLossType,

    /// Smoothing/transition parameter for robust RGB loss (`eps` for Charbonnier, `delta` for Huber).
    #[arg(long, help_heading = "Training options", default_value = "0.01")]
    pub rgb_loss_param: f32,

    /// Factor of the opacity decay.
    #[arg(long, help_heading = "Training options", default_value = "0.004")]
    pub opac_decay: f32,

    /// Mip-Splatting 3D-filter strength (the paper's `s`): each splat gets a
    /// per-splat world-space scale floor `sqrt(min_scale_factor) · pixel size
    /// at the nearest observing camera`, i.e. a ~0.32px std-dev floor at the
    /// default. Folded into scales/opacity at render (and baked at export),
    /// never optimized. 0 disables the filter.
    #[arg(long, help_heading = "Training options", default_value = "0.1")]
    pub min_scale_factor: f32,

    /// Weight of l1 loss on alpha if input view has transparency.
    #[arg(long, help_heading = "Refine options", default_value = "0.1")]
    pub match_alpha_weight: f32,

    #[arg(long, help_heading = "Refine options", default_value = "0.0")]
    pub lpips_loss_weight: f32,

    /// Weight of inverse-depth L1 loss when float32 depth maps are present in `depth/` (0 disables).
    #[arg(long, help_heading = "Depth options", default_value = "0.0")]
    pub depth_loss_weight: f32,

    /// Decay schedule for `--depth-loss-weight` (`none`, `linear`, or `cosine`).
    #[arg(long, help_heading = "Depth options", default_value = "none")]
    pub depth_decay: DepthDecay,

    /// Final fraction of `--depth-loss-weight` reached at `total_train_iters` when `--depth-decay` is enabled.
    #[arg(long, help_heading = "Depth options", default_value = "0.1")]
    pub depth_decay_end_factor: f32,

    /// Detach depth loss gradients from splat alpha/opacity weights so depth supervision
    /// moves splat positions without creating semi-transparent floaters.
    #[arg(
        long,
        help_heading = "Depth options",
        default_value_t = true,
        action = clap::ArgAction::Set
    )]
    pub detach_depth_weights: bool,

    /// Enable per-view 3D bilateral grid appearance compensation during training.
    #[arg(long, help_heading = "Appearance options", default_value_t = false)]
    pub bilateral_grid: bool,

    /// Learning rate for per-view bilateral grid parameters.
    #[arg(long, help_heading = "Appearance options", default_value = "2e-3")]
    pub bilateral_grid_lr: f64,

    /// Total-variation smoothness regularization weight for the bilateral grid.
    #[arg(long, help_heading = "Appearance options", default_value = "10.0")]
    pub bilateral_grid_tv_weight: f32,

    /// Enable Physically-Plausible ISP (`PPISP`) appearance compensation (exposure, vignette, color, CRF).
    #[arg(long, help_heading = "Appearance options", default_value_t = false)]
    pub ppisp: bool,

    /// Learning rate for `PPISP` appearance parameters.
    #[arg(long, help_heading = "Appearance options", default_value = "2e-3")]
    pub ppisp_lr: f64,

    /// Regularization weight for `PPISP` parameters (zero-mean exposure + identity priors).
    #[arg(long, help_heading = "Appearance options", default_value = "0.01")]
    pub ppisp_reg_weight: f32,

    /// Base background color (R,G,B) used during training.
    #[arg(
        long,
        help_heading = "Training options",
        default_value = "0,0,0",
        value_delimiter = ',',
        num_args = 3
    )]
    pub background_color: Vec<f32>,

    /// Strength of random noise added to the background color each step.
    /// Noise is uniform in [-strength, +strength], clamped to [0, 1].
    #[arg(long, help_heading = "Training options", default_value = "0.1")]
    pub background_noise_strength: f32,

    /// Number of LOD levels to generate after initial training (0 = disabled).
    #[arg(long, help_heading = "LOD options", default_value = "0")]
    pub lod_levels: u32,

    /// Number of refinement training steps per LOD level.
    #[arg(long, help_heading = "LOD options", default_value = "5000")]
    pub lod_refine_steps: u32,

    /// Percentage of gaussians to keep at each LOD level (1-100).
    #[arg(long, help_heading = "LOD options", default_value = "50")]
    pub lod_decimation_keep: u32,

    /// Percentage to scale source images at each LOD level (1-100).
    #[arg(long, help_heading = "LOD options", default_value = "50")]
    pub lod_image_scale: u32,

    /// Scene scale used for random splat initialization.
    /// When no init is provided, splats are randomly placed
    /// inside camera frustums up to this depth. By default this is
    /// estimated from the camera spacing (with a 1m minimum).
    #[arg(long, help_heading = "Training options")]
    pub random_init_scene_scale: Option<f32>,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self::parse_from([""])
    }
}

impl TrainConfig {
    pub fn total_iters(&self) -> u32 {
        self.total_train_iters + self.lod_levels * self.lod_refine_steps
    }
}

#[cfg(test)]
mod tests {
    use super::DepthDecay;

    #[test]
    fn depth_decay_schedules_behave_as_expected() {
        let check = |got: f32, exp: f32, msg: &str| {
            assert!((got - exp).abs() < 1e-6, "{msg}: got {got}, expected {exp}");
        };
        check(DepthDecay::None.factor(500, 1000, 0.1), 1.0, "None");
        check(DepthDecay::Linear.factor(0, 1000, 0.1), 1.0, "Linear start");
        check(DepthDecay::Linear.factor(500, 1000, 0.1), 0.55, "Linear mid");
        check(DepthDecay::Linear.factor(1000, 1000, 0.1), 0.1, "Linear end");
        check(DepthDecay::Cosine.factor(0, 1000, 0.1), 1.0, "Cosine start");
        check(DepthDecay::Cosine.factor(500, 1000, 0.1), 0.55, "Cosine mid");
        check(DepthDecay::Cosine.factor(1000, 1000, 0.1), 0.1, "Cosine end");
    }
}
