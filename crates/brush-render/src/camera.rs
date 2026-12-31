use crate::kernels::camera_model::CameraModel::{
    KannalaBrandt4, Pinhole, RadialTangential8, ThinPrismFisheye,
};
use crate::kernels::camera_model::kannala_brandt_4::KannalaBrandt4Params;
use crate::kernels::camera_model::pinhole::PinholeParams;
use crate::kernels::camera_model::radial_tangential_8::RadialTangential8Params;
use crate::kernels::camera_model::{CameraModel, JacobianClampLimits};
use glam::Affine3A;
use std::f64::consts::PI;

#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct Camera {
    pub fov_x: f64,
    pub fov_y: f64,
    pub center_uv: glam::Vec2,
    pub position: glam::Vec3,
    pub rotation: glam::Quat,
    pub camera_model: CameraModel,
}

impl Camera {
    pub fn new(
        position: glam::Vec3,
        rotation: glam::Quat,
        fov_x: f64,
        fov_y: f64,
        center_uv: glam::Vec2,
        camera_model: CameraModel,
    ) -> Self {
        Self {
            fov_x,
            fov_y,
            center_uv,
            position,
            rotation,
            camera_model,
        }
    }

    /// Check if the camera has valid (non-nan/inf) settings.
    pub fn is_valid(&self) -> bool {
        self.fov_x.is_finite()
            && self.fov_y.is_finite()
            && self.center_uv.is_finite()
            && self.position.is_finite()
            && self.rotation.is_finite()
            // Also catches non-finite radial distortion coefficients.
            && self.focal(glam::UVec2::ONE).is_finite()
    }

    pub fn focal(&self, img_size: glam::UVec2) -> glam::Vec2 {
        glam::vec2(
            fov_to_focal(self.fov_x, img_size.x, &self.camera_model) as f32,
            fov_to_focal(self.fov_y, img_size.y, &self.camera_model) as f32,
        )
    }

    pub fn center(&self, img_size: glam::UVec2) -> glam::Vec2 {
        glam::vec2(
            self.center_uv.x * img_size.x as f32,
            self.center_uv.y * img_size.y as f32,
        )
    }

    pub fn build_pinhole_params(&self, img_size: glam::UVec2) -> PinholeParams {
        let focal = self.focal(img_size);
        let pixel_center = self.center(img_size);

        PinholeParams {
            fx: focal.x,
            fy: focal.y,
            cx: pixel_center.x,
            cy: pixel_center.y,
        }
    }

    /// The same pose and field of view with the lens model swapped for an
    /// ideal pinhole, e.g. to render a preview without distortion.
    pub fn with_pinhole(&self) -> Self {
        Self {
            camera_model: Pinhole,
            ..*self
        }
    }

    pub fn local_to_world(&self) -> Affine3A {
        Affine3A::from_rotation_translation(self.rotation, self.position)
    }

    pub fn world_to_local(&self) -> Affine3A {
        self.local_to_world().inverse()
    }
}

// Converts field of view to focal length. The exact inverse of `focal_to_fov`
// for every positive focal, including fovs that reach past the fold of the
// distortion polynomial (see `edge_d`).
pub fn fov_to_focal(fov: f64, pixels: u32, model: &CameraModel) -> f64 {
    let half_fov = fov / 2.0;
    let r_pix = (pixels as f64) / 2.0;

    // We want focal f such that r_pix = f · projection(half_fov).
    let projected = match model {
        Pinhole => half_fov.tan(),
        KannalaBrandt4(p) => kb4_edge_d(half_fov, p),
        RadialTangential8(p) => edge_d(half_fov.tan(), rt8_fold_radius(p), |r| rt8_d(r, p)),
        ThinPrismFisheye(p) => kb4_edge_d(half_fov, &p.kb4),
    };

    r_pix / projected
}

// Converts focal length to field of view. When a lens' image edge lies past
// the fold of its distortion polynomial no angle maps to it; the result is
// then larger than twice the fold angle and only encodes the focal (see
// `edge_d`).
pub fn focal_to_fov(focal: f64, pixels: u32, model: &CameraModel) -> f64 {
    let r_pix = (pixels as f64) / 2.0;
    let r_norm = r_pix / focal; // distorted normalized radius (= d(θ) for KB4)

    let half_fov = match model {
        Pinhole => r_norm.atan(),
        KannalaBrandt4(p) => kb4_edge_theta(r_norm, p),
        RadialTangential8(p) => invert_edge_d(r_norm, rt8_fold_radius(p), |r| rt8_d(r, p)).atan(),
        ThinPrismFisheye(p) => kb4_edge_theta(r_norm, &p.kb4),
    };

    2.0 * half_fov
}

// KB4 distortion polynomial: d(θ) = θ + k1·θ³ + k2·θ⁵ + k3·θ⁷ + k4·θ⁹
#[inline]
fn kb4_d(theta: f64, p: &KannalaBrandt4Params) -> f64 {
    let t2 = theta * theta;
    let t3 = t2 * theta;
    let t5 = t3 * t2;
    let t7 = t5 * t2;
    let t9 = t7 * t2;
    theta + p.k1 as f64 * t3 + p.k2 as f64 * t5 + p.k3 as f64 * t7 + p.k4 as f64 * t9
}

// d'(θ) = 1 + 3k1·θ² + 5k2·θ⁴ + 7k3·θ⁶ + 9k4·θ⁸
#[inline]
fn kb4_dd_dtheta(theta: f64, p: &KannalaBrandt4Params) -> f64 {
    let t2 = theta * theta;
    let t4 = t2 * t2;
    let t6 = t4 * t2;
    let t8 = t6 * t2;
    1.0 + 3.0 * p.k1 as f64 * t2
        + 5.0 * p.k2 as f64 * t4
        + 7.0 * p.k3 as f64 * t6
        + 9.0 * p.k4 as f64 * t8
}

// Largest polar angle the model projects monotonically. A fitted KB4
// polynomial is only increasing up to its first stationary point, and real
// ultrawide fits fold well inside the hemisphere (a phone ultrawide peaks
// around 65° and goes negative past 80°). Past the fold, points project
// mirrored back into the image with garbage radii, so the renderer must not
// let them through the angular cull. Barrel distortion on a perspective lens
// folds the same way. Returns π for fisheyes without a fold and for pinhole,
// which is culled by depth instead.
pub fn max_render_theta(model: &CameraModel) -> f64 {
    match model {
        Pinhole => PI,
        KannalaBrandt4(p) => kb4_fold_theta(p),
        RadialTangential8(p) => rt8_fold_radius(p).atan(),
        ThinPrismFisheye(p) => kb4_fold_theta(&p.kb4),
    }
}

// First θ ∈ (0, π] where d'(θ) reaches zero, or π if d stays increasing.
fn kb4_fold_theta(p: &KannalaBrandt4Params) -> f64 {
    first_fold(PI, |theta| kb4_dd_dtheta(theta, p) > 0.0)
}

// First angle in (0, max] where `rising` stops holding, or `max` if it never does.
// Coarse scan for the first change, then bisection on that step.
fn first_fold(max: f64, rising: impl Fn(f64) -> bool) -> f64 {
    const STEPS: usize = 128;
    let step = max / STEPS as f64;

    let mut lo = 0.0;
    let mut hi = max;
    let mut found = false;
    for i in 1..=STEPS {
        let theta = i as f64 * step;
        if !rising(theta) {
            hi = theta;
            found = true;
            break;
        }
        lo = theta;
    }
    if !found {
        return max;
    }

    for _ in 0..64 {
        let mid = 0.5 * (lo + hi);
        if rising(mid) {
            lo = mid;
        } else {
            hi = mid;
        }
        if hi - lo < 1e-12 {
            break;
        }
    }
    // Not the midpoint: past a pole the distortion flips sign.
    lo
}

// Solve d(x) = target on the rising branch x ∈ [0, fold] via bisection. d is
// strictly increasing there, so this is the unique physical solution; targets
// past the fold (larger than the lens can ever produce) clamp to it.
// Newton seeded at the target could settle on the far, folded branch instead.
fn invert_rising(target: f64, fold: f64, d: impl Fn(f64) -> f64) -> f64 {
    if target <= 0.0 {
        return 0.0;
    }
    if target >= d(fold) {
        return fold;
    }

    let mut lo = 0.0;
    let mut hi = fold;
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        if d(mid) < target {
            lo = mid;
        } else {
            hi = mid;
        }
        if hi - lo < 1e-14 {
            break;
        }
    }
    0.5 * (lo + hi)
}

// The fov stored on a `Camera` is how the focal length travels from the
// dataset to the rasteriser (`Camera::focal` gets it back through
// `fov_to_focal`), so focal -> fov -> focal has to be exact for every camera
// a dataset can hold. It isn't if the fov saturates at the fold: a calibrated
// fisheye whose polynomial peaks slightly inside the image edge then comes
// back with the focal `r_pix / d(fold)`, several percent too long, and every
// one of its views is trained and rendered at the wrong scale.
//
// So when converting the image edge, continue d past the fold with unit slope
// (an equidistant lens). Up to the fold the two helpers below are exactly
// `d` and `invert_rising`. Past it the "fov" is no longer an angle the
// lens can see, only a faithful encoding of the focal. Rendering does not
// change: projection uses the real polynomial, and the angular cull stays
// capped at `max_render_theta`.
fn edge_d(x: f64, fold: f64, d: impl Fn(f64) -> f64) -> f64 {
    if x > fold { d(fold) + (x - fold) } else { d(x) }
}

// Inverse of `edge_d`.
fn invert_edge_d(target: f64, fold: f64, d: impl Fn(f64) -> f64) -> f64 {
    let d_fold = d(fold);
    if target > d_fold {
        fold + (target - d_fold)
    } else {
        invert_rising(target, fold, d)
    }
}

// Distorted normalized radius of the image edge for a half fov of `theta`.
fn kb4_edge_d(theta: f64, p: &KannalaBrandt4Params) -> f64 {
    edge_d(theta, kb4_fold_theta(p), |t| kb4_d(t, p))
}

// Inverse of `kb4_edge_d`: the half fov whose image edge sits at `r_norm`.
fn kb4_edge_theta(r_norm: f64, p: &KannalaBrandt4Params) -> f64 {
    invert_edge_d(r_norm, kb4_fold_theta(p), |t| kb4_d(t, p))
}

// RadTan8 distorted radius:
// d(r) = r · (1 + k1·r² + k2·r⁴ + k3·r⁶) / (1 + k4·r² + k5·r⁴ + k6·r⁶)
#[inline]
fn rt8_d(r: f64, p: &RadialTangential8Params) -> f64 {
    let (num, den) = rt8_polys(r, p);
    r * num / den
}

// Numerator and denominator of the RadTan8 radial factor.
#[inline]
fn rt8_polys(r: f64, p: &RadialTangential8Params) -> (f64, f64) {
    let r2 = r * r;
    let poly = |a: f32, b: f32, c: f32| 1.0 + r2 * (a as f64 + r2 * (b as f64 + r2 * c as f64));
    (poly(p.k1, p.k2, p.k3), poly(p.k4, p.k5, p.k6))
}

// Largest undistorted radius up to which d(r) keeps increasing: its first
// stationary point or pole. Capped at tan(86.4°) = 16, where a perspective
// projection is long past usable.
fn rt8_fold_radius(p: &RadialTangential8Params) -> f64 {
    let rising = |theta: f64| {
        let r = theta.tan();
        let r2 = r * r;
        let (num, den) = rt8_polys(r, p);
        // r · d/dr of each polynomial.
        let slope = |a: f32, b: f32, c: f32| {
            r2 * (2.0 * a as f64 + r2 * (4.0 * b as f64 + r2 * 6.0 * c as f64))
        };
        let (dnum, dden) = (slope(p.k1, p.k2, p.k3), slope(p.k4, p.k5, p.k6));
        // d'(r) · den², which has the sign of d'(r).
        den > 0.0 && (num + dnum) * den - num * dden > 0.0
    };
    first_fold(16f64.atan(), rising).tan()
}

pub fn calculate_jacobian_clamp_limits(
    img_size: glam::UVec2,
    pinhole_params: PinholeParams,
    camera_model: CameraModel,
) -> JacobianClampLimits {
    let PinholeParams { fx, fy, cx, cy } = pinhole_params;

    let mut lim_pos_x = 0.;
    let mut lim_neg_x = 0.;
    let mut lim_pos_y = 0.;
    let mut lim_neg_y = 0.;
    let mut lim_r = f32::MAX;

    let img_w = img_size.x as f32;
    let img_h = img_size.y as f32;

    // The clamp bounds the normalized coord x/z that feeds the projection, so
    // the EWA covariance Jacobian isn't evaluated where the perspective
    // projection blows up near the field-of-view edge. The pinhole margin
    // `1.15 * img - c` equals the canonical 3DGS limit `1.3 * tan(fov/2)`
    // (graphdeco-inria/diff-gaussian-rasterization, `computeCov2D`).
    match camera_model {
        Pinhole => {
            lim_pos_x = (1.15 * img_w - cx) / fx;
            lim_pos_y = (1.15 * img_h - cy) / fy;
            lim_neg_x = (-0.15 * img_w - cx) / fx;
            lim_neg_y = (-0.15 * img_h - cy) / fy;
        }
        RadialTangential8(p) => {
            // The clamp bounds x/z, the *undistorted* coord that `project_rt8`
            // feeds the distortion. A pixel maps to the distorted coord
            // `(px - c) / f`; invert the radial model to get the undistorted
            // bound. With the same image margin as pinhole this collapses to the
            // pinhole limit for a near-pinhole lens (so a tiny distortion no
            // longer loosens the clamp and lets wide-fov splats blow up) while
            // widening it for real barrel distortion.
            let fold = rt8_fold_radius(&p);
            let undistort_radius = |r_d: f64| invert_rising(r_d, fold, |r| rt8_d(r, &p)) as f32;
            let undistort = |edge: f32| undistort_radius((edge as f64).abs()) * edge.signum();
            let edge_pos_x = (1.15 * img_w - cx) / fx;
            let edge_pos_y = (1.15 * img_h - cy) / fy;
            lim_pos_x = undistort(edge_pos_x);
            lim_pos_y = undistort(edge_pos_y);
            let edge_neg_x = (-0.15 * img_w - cx) / fx;
            let edge_neg_y = (-0.15 * img_h - cy) / fy;
            lim_neg_x = undistort(edge_neg_x);
            lim_neg_y = undistort(edge_neg_y);

            // The per-axis box still admits its corner at hypot(lim_x, lim_y),
            // where the polynomial has left its calibrated range; splats there
            // got Jacobians orders of magnitude too large. Cap the radius at
            // the undistorted radius of the same-margin image corner instead.
            let corner_d = (edge_pos_x.abs().max(edge_neg_x.abs()) as f64)
                .hypot(edge_pos_y.abs().max(edge_neg_y.abs()) as f64);
            lim_r = undistort_radius(corner_d);
        }
        // Fisheye models project the full hemisphere without the perspective
        // singularity, so their Jacobians aren't clamped (their kernels ignore
        // these limits); leave them at zero.
        KannalaBrandt4(_) | ThinPrismFisheye(_) => {}
    }

    JacobianClampLimits {
        lim_pos_x,
        lim_pos_y,
        lim_neg_x,
        lim_neg_y,
        lim_r,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::camera_model::thin_prism_fisheye::ThinPrismFisheyeParams;

    fn kb4_invert_d(target: f64, p: &KannalaBrandt4Params) -> f64 {
        invert_rising(target, kb4_fold_theta(p), |theta| kb4_d(theta, p))
    }

    // Near-rectilinear phone ultrawide fit: d(θ) tracks tan(θ) inside the
    // image, peaks at 65° and goes negative past 80°. The Newton solver seeded
    // at the target (1.25 rad, already past the fold) used to report a 146°
    // fov for this lens.
    const ULTRAWIDE: KannalaBrandt4Params = KannalaBrandt4Params {
        k1: 0.278781,
        k2: 0.464781,
        k3: -0.148871,
        k4: -0.150010,
    };
    const ULTRAWIDE_IMG: glam::UVec2 = glam::uvec2(4032, 3024);
    const ULTRAWIDE_FOCAL: f64 = 1606.3915;
    const ULTRAWIDE_FOV_X: f64 = 103.5;

    fn deg(rad: f64) -> f64 {
        rad.to_degrees()
    }

    #[test]
    fn ultrawide_polynomial_folds_inside_hemisphere() {
        let fold = kb4_fold_theta(&ULTRAWIDE);
        assert!((deg(fold) - 65.0).abs() < 0.1, "fold at {}°", deg(fold));
        assert!(kb4_dd_dtheta(fold, &ULTRAWIDE).abs() < 1e-6);
        // Strictly increasing up to the fold, folded back and negative after.
        let mut prev = 0.0;
        for i in 1..=1000 {
            let d = kb4_d(fold * i as f64 / 1000.0, &ULTRAWIDE);
            assert!(d > prev);
            prev = d;
        }
        assert!(kb4_d(70f64.to_radians(), &ULTRAWIDE) < kb4_d(fold, &ULTRAWIDE));
        assert!(kb4_d(85f64.to_radians(), &ULTRAWIDE) < 0.0);
    }

    #[test]
    fn ultrawide_fov_from_focal_stays_on_rising_branch() {
        let model = KannalaBrandt4(ULTRAWIDE);
        let fov_x = deg(focal_to_fov(ULTRAWIDE_FOCAL, ULTRAWIDE_IMG.x, &model));
        assert!(
            (fov_x - ULTRAWIDE_FOV_X).abs() < 0.01,
            "fov_x = {fov_x}°, expected {ULTRAWIDE_FOV_X}°"
        );
        let fov_y = deg(focal_to_fov(ULTRAWIDE_FOCAL, ULTRAWIDE_IMG.y, &model));
        assert!((fov_y - 85.6).abs() < 0.1, "fov_y = {fov_y}°");

        // Thin prism shares the radial polynomial, so it must agree.
        let tpf = ThinPrismFisheye(ThinPrismFisheyeParams {
            kb4: ULTRAWIDE,
            ..Default::default()
        });
        let tpf_fov_x = deg(focal_to_fov(ULTRAWIDE_FOCAL, ULTRAWIDE_IMG.x, &tpf));
        assert!((tpf_fov_x - fov_x).abs() < 1e-9);
    }

    #[test]
    fn ultrawide_focal_round_trips() {
        let model = KannalaBrandt4(ULTRAWIDE);
        for (pixels, focal) in [
            (ULTRAWIDE_IMG.x, ULTRAWIDE_FOCAL),
            (ULTRAWIDE_IMG.y, ULTRAWIDE_FOCAL),
            (1920, 900.0),
            (640, 260.0),
        ] {
            let fov = focal_to_fov(focal, pixels, &model);
            let back = fov_to_focal(fov, pixels, &model);
            assert!(
                (back - focal).abs() < 1e-6 * focal,
                "focal {focal} -> fov {}° -> focal {back}",
                deg(fov)
            );
        }
        for fov_deg in [10.0, 60.0, 103.5, 125.0] {
            let fov = f64::to_radians(fov_deg);
            let focal = fov_to_focal(fov, ULTRAWIDE_IMG.x, &model);
            let back = focal_to_fov(focal, ULTRAWIDE_IMG.x, &model);
            assert!(
                (back - fov).abs() < 1e-9,
                "fov {fov_deg}° -> {}°",
                deg(back)
            );
        }

        // Focals so short that the image edge lies past the polynomial's peak
        // round trip too: the fov runs on past the fold instead of saturating
        // there, which would silently lengthen the focal.
        for focal in [200.0, 100.0] {
            let fov = focal_to_fov(focal, 640, &model);
            let back = fov_to_focal(fov, 640, &model);
            assert!(
                (back - focal).abs() < 1e-9 * focal,
                "focal {focal} -> fov {}° -> focal {back}",
                deg(fov)
            );
        }
        let fov = focal_to_fov(100.0, 640, &model);
        assert!(fov > 2.0 * kb4_fold_theta(&ULTRAWIDE));
    }

    #[test]
    fn targets_past_the_fold_clamp_to_it() {
        let fold = kb4_fold_theta(&ULTRAWIDE);
        let d_max = kb4_d(fold, &ULTRAWIDE);
        assert_eq!(kb4_invert_d(d_max, &ULTRAWIDE), fold);
        assert_eq!(kb4_invert_d(d_max * 10.0, &ULTRAWIDE), fold);
        assert_eq!(kb4_invert_d(0.0, &ULTRAWIDE), 0.0);
        assert_eq!(kb4_invert_d(-1.0, &ULTRAWIDE), 0.0);
    }

    #[test]
    fn render_theta_is_capped_at_the_fold() {
        let model = KannalaBrandt4(ULTRAWIDE);
        let fov_x = focal_to_fov(ULTRAWIDE_FOCAL, ULTRAWIDE_IMG.x, &model);
        let fov_y = focal_to_fov(ULTRAWIDE_FOCAL, ULTRAWIDE_IMG.y, &model);
        // The diagonal-based cull margin reaches past the fold for this lens,
        // so without the cap splats outside the lens get projected mirrored.
        let uncapped = fov_x.hypot(fov_y) * 1.05 * 0.5;
        let cap = max_render_theta(&model);
        assert!(cap < uncapped, "cap {}° vs {}°", deg(cap), deg(uncapped));
        assert!((deg(cap) - 65.0).abs() < 0.1);

        let tpf = ThinPrismFisheye(ThinPrismFisheyeParams {
            kb4: ULTRAWIDE,
            ..Default::default()
        });
        assert_eq!(max_render_theta(&tpf), cap);
        assert_eq!(max_render_theta(&Pinhole), PI);
    }

    #[test]
    fn rt8_radial_cap_matches_image_corner() {
        // Pincushion-ish rational fit: the box corner reaches further out
        // than the image corner's true undistorted radius.
        let p = RadialTangential8Params {
            k1: 0.15,
            k2: 0.08,
            k3: 0.02,
            k4: 0.03,
            k5: 0.0,
            k6: 0.0,
            p1: 0.001,
            p2: -0.002,
        };
        let img = glam::uvec2(1920, 1080);
        let pinhole = PinholeParams {
            fx: 800.0,
            fy: 800.0,
            cx: 960.0,
            cy: 540.0,
        };
        let limits = calculate_jacobian_clamp_limits(img, pinhole, RadialTangential8(p));

        // lim_r is the undistorted radius of the same-margin image corner.
        let corner_d = ((1.15 * 1920.0 - 960.0) / 800.0f64).hypot((1.15 * 1080.0 - 540.0) / 800.0);
        let lim_r = limits.lim_r as f64;
        assert!((rt8_d(lim_r, &p) - corner_d).abs() < 1e-5);
        // ... and tighter than the box corner it is meant to cut off.
        let box_corner = limits.lim_pos_x.hypot(limits.lim_pos_y);
        assert!(
            limits.lim_r < box_corner,
            "{} vs {box_corner}",
            limits.lim_r
        );
        // Per-axis limits stay inside the cap.
        assert!(limits.lim_pos_x < limits.lim_r && limits.lim_pos_y < limits.lim_r);
    }

    #[test]
    fn rt8_radial_cap_stops_at_the_fold() {
        // Strong barrel: d(r) peaks below the corner radius, at 1/√(-3·k1).
        let p = RadialTangential8Params {
            k1: -0.5,
            ..Default::default()
        };
        let img = glam::uvec2(1920, 1080);
        let pinhole = PinholeParams {
            fx: 500.0,
            fy: 500.0,
            cx: 960.0,
            cy: 540.0,
        };
        let limits = calculate_jacobian_clamp_limits(img, pinhole, RadialTangential8(p));
        let fold = (1.0f64 / 1.5).sqrt();
        assert!((rt8_fold_radius(&p) - fold).abs() < 1e-9);
        assert!((limits.lim_r as f64 - fold).abs() < 1e-6);
        assert!((max_render_theta(&RadialTangential8(p)) - fold.atan()).abs() < 1e-9);

        // Other models leave the field unused.
        for model in [Pinhole, KannalaBrandt4(ULTRAWIDE)] {
            assert_eq!(
                calculate_jacobian_clamp_limits(img, pinhole, model).lim_r,
                f32::MAX
            );
        }
    }

    #[test]
    fn rt8_focal_roundtrips_past_the_fold() {
        let model = RadialTangential8(RadialTangential8Params {
            k1: -0.2,
            ..Default::default()
        });
        for focal in [500.0, 860.0, 1000.0, 1150.0, 2000.0] {
            let back = fov_to_focal(focal_to_fov(focal, 1920, &model), 1920, &model);
            assert!((back - focal).abs() < 1e-6, "{focal} came back as {back}");
        }
    }

    #[test]
    fn rt8_folds_at_a_pole() {
        // The denominator hits zero at r = 1; d(r) rises all the way there.
        let p = RadialTangential8Params {
            k4: -1.0,
            ..Default::default()
        };
        assert!((rt8_fold_radius(&p) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn nan_distortion_is_not_a_valid_camera() {
        let model = RadialTangential8(RadialTangential8Params {
            k1: f32::NAN,
            ..Default::default()
        });
        let fov = focal_to_fov(500.0, 960, &model);
        let (pos, rot) = (glam::Vec3::ZERO, glam::Quat::IDENTITY);
        assert!(!Camera::new(pos, rot, fov, fov, glam::vec2(0.5, 0.5), model).is_valid());
    }

    #[test]
    fn with_pinhole_only_swaps_the_model() {
        let cam = Camera::new(
            glam::vec3(1.0, 2.0, 3.0),
            glam::Quat::from_rotation_y(0.3),
            1.2,
            0.9,
            glam::vec2(0.4, 0.6),
            KannalaBrandt4(ULTRAWIDE),
        );
        let pin = cam.with_pinhole();
        std::assert_matches!(pin.camera_model, Pinhole);
        assert_eq!(
            pin,
            Camera {
                camera_model: Pinhole,
                ..cam
            }
        );
    }

    #[test]
    fn equidistant_lens_has_no_fold() {
        let ident = KannalaBrandt4Params::default();
        assert_eq!(kb4_fold_theta(&ident), PI);
        assert_eq!(max_render_theta(&KannalaBrandt4(ident)), PI);
        for theta in [0.1, 1.0, 2.0, 3.0] {
            assert!((kb4_invert_d(theta, &ident) - theta).abs() < 1e-12);
        }
    }

    // One lens of a dual-fisheye 360 camera (3840x3840 per lens), as COLMAP
    // stores it for OPENCV_FISHEYE. d(θ) peaks at 101.4°, 1861 px from the
    // principal point: just inside the 1920 px half-width.
    const FISHEYE_360: KannalaBrandt4Params = KannalaBrandt4Params {
        k1: 0.06200,
        k2: -0.00535,
        k3: 0.00116,
        k4: -0.00181,
    };
    const FISHEYE_360_FOCAL: (f64, f64) = (1048.10, 1048.84);
    const FISHEYE_360_SIZE: u32 = 3840;

    #[test]
    fn fisheye_360_polynomial_folds_inside_the_image() {
        let fold = kb4_fold_theta(&FISHEYE_360);
        assert!((deg(fold) - 101.42).abs() < 0.1, "fold at {}°", deg(fold));

        let fold_px = FISHEYE_360_FOCAL.0 * kb4_d(fold, &FISHEYE_360);
        assert!((fold_px - 1860.8).abs() < 1.0, "fold radius {fold_px} px");
        assert!(fold_px < FISHEYE_360_SIZE as f64 / 2.0);
    }

    #[test]
    fn focal_survives_a_fold_inside_the_image() {
        // The image edge is past the fold, so no angle maps to it and the fov
        // is only a carrier for the focal. Saturating it at the fold brought
        // the focal back as 1920 / d(fold) = 1081.47, 3.2% too long, for
        // every view of this camera.
        let (fx, fy) = FISHEYE_360_FOCAL;
        let tpf = ThinPrismFisheye(ThinPrismFisheyeParams {
            kb4: FISHEYE_360,
            ..Default::default()
        });
        for model in [KannalaBrandt4(FISHEYE_360), tpf] {
            for (focal, pixels) in [
                (fx, FISHEYE_360_SIZE),
                (fy, FISHEYE_360_SIZE),
                (fx / 2.0, FISHEYE_360_SIZE / 2),
                // Cropped so the edge is inside the fold: the ordinary branch.
                (fx, 3552),
            ] {
                let fov = focal_to_fov(focal, pixels, &model);
                let back = fov_to_focal(fov, pixels, &model);
                assert!(
                    (back - focal).abs() < 1e-9 * focal,
                    "focal {focal} -> fov {}° -> focal {back}",
                    deg(fov)
                );
            }

            // What the rasteriser gets: `Camera::focal`, at the dataset size
            // and at a downscaled training size.
            let cam = Camera::new(
                glam::Vec3::ZERO,
                glam::Quat::IDENTITY,
                focal_to_fov(fx, FISHEYE_360_SIZE, &model),
                focal_to_fov(fy, FISHEYE_360_SIZE, &model),
                glam::vec2(0.5, 0.5),
                model,
            );
            let full = cam.focal(glam::UVec2::splat(FISHEYE_360_SIZE));
            assert!((full.x as f64 - fx).abs() < 1e-3, "fx = {}", full.x);
            assert!((full.y as f64 - fy).abs() < 1e-3, "fy = {}", full.y);
            let half = cam.focal(glam::UVec2::splat(FISHEYE_360_SIZE / 2));
            assert!((half.x as f64 - fx / 2.0).abs() < 1e-3, "fx = {}", half.x);

            // The stored fov reaches past the fold; the cull does not.
            assert!(cam.fov_x * 0.5 > max_render_theta(&model));
            assert_eq!(max_render_theta(&model), kb4_fold_theta(&FISHEYE_360));
        }
    }
}
