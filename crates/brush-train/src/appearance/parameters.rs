//! Host-side parameter transforms and regularizers. The PPISP homography and
//! constrained tone-curve parameters are constant over an image, so they and
//! their Jacobian are computed once per view on the host.
//!
//! The PPISP parameterization, constants and regularizer weights are adapted
//! from nv-tlabs/ppisp (`ppisp_math.cuh`, `ppisp_impl.cu`, `__init__.py`),
//! Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES, Apache-2.0. The
//! grid's smoothness prior follows gsplat's `lib_bilagrid.py`. The full
//! credits are in the module documentation of `appearance`.

/// Cells per image axis and along brightness. gsplat uses 16 x 16 x 8, which
/// fitted no better at Brush's rates and takes 32 times the host memory
/// (1.4 GiB instead of 44 MiB for 5,000 images).
pub(super) const GRID_SIDE: usize = 4;
pub(super) const GRID_DEPTH: usize = 4;
pub(super) const GRID_LEN: usize = GRID_SIDE * GRID_SIDE * GRID_DEPTH * 12;

/// A frame's fitted PPISP parameters: log2 exposure at [`EXPOSURE`], then
/// four whitened chromaticity offsets (blue, red, green, neutral).
pub(super) type Frame = [f32; FRAME_LEN];
pub(super) const FRAME_LEN: usize = 9;
pub(super) const EXPOSURE: usize = 0;
/// A camera's fitted PPISP parameters: [`VIGNETTING_LEN`] vignetting values
/// as the kernel reads them, then the unconstrained tone-curve values.
pub(super) type Camera = [f32; CAMERA_LEN];
pub(super) const CAMERA_LEN: usize = VIGNETTING_LEN + CRF_LEN;
pub(super) const VIGNETTING_LEN: usize = 15;
pub(super) const CRF_LEN: usize = 12;

/// Layout of the vector the PPISP kernel reads, and of its gradient.
pub(super) const ISP_LEN: usize = CRF + CRF_LEN;
/// Linear gain, `2^exposure`.
pub(super) const GAIN: usize = 0;
/// Residual of the 3 x 3 chromaticity matrix from identity, row-major.
pub(super) const HOMOGRAPHY: usize = 1;
/// Per color channel: center x, center y and the r^2, r^4, r^6 coefficients.
pub(super) const VIGNETTING: usize = HOMOGRAPHY + 9;
/// Per color channel: toe, shoulder, gamma and center of the tone curve.
/// [`pack`] gives a gamma of at least 0.1. A gamma of zero switches the
/// channel's tone curve off ([`pack_vignetting`]).
pub(super) const CRF: usize = VIGNETTING + VIGNETTING_LEN;
pub(super) const CRF_GAMMA: usize = 2;

// Blue, red, green and neutral inverse whitening blocks (symmetric 2×2).
const ZCA: [[f64; 3]; 4] = [
    [0.0480542, -0.0043631, 0.0481283],
    [0.0580570, -0.0179872, 0.0431061],
    [0.0433336, -0.0180537, 0.0580500],
    [0.0128369, -0.0034654, 0.0128158],
];

fn offsets(frame: &Frame) -> [[f64; 2]; 4] {
    std::array::from_fn(|i| {
        let [a, b, c] = ZCA[i];
        let x = f64::from(frame[1 + i * 2]);
        let y = f64::from(frame[2 + i * 2]);
        [a * x + b * y, b * x + c * y]
    })
}

fn cross(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}

/// Smallest blue weight, relative to the largest weight, that normalizes the
/// homography as it is (see [`homography`]).
const BLUE_WEIGHT_FLOOR: f64 = 0.01;

/// Homogeneous RGB matrix and one directional derivative. The signed areas
/// opposite the three target primaries are the barycentric weights of the
/// target neutral point, i.e. the null vector in the paper's four-point DLT.
fn homography(frame: &Frame, tangent: &Frame) -> ([f32; 9], [f32; 9]) {
    let (matrix, derivative) = homography_f64(frame, tangent);
    (matrix.map(|v| v as f32), derivative.map(|v| v as f32))
}

fn homography_f64(frame: &Frame, tangent: &Frame) -> ([f64; 9], [f64; 9]) {
    let mut points = offsets(frame);
    points[1][0] += 1.0;
    points[2][1] += 1.0;
    points[3][0] += 1.0 / 3.0;
    points[3][1] += 1.0 / 3.0;
    let dp = offsets(tangent);
    let relative = |p: &[[f64; 2]; 4], i: usize| [p[i][0] - p[3][0], p[i][1] - p[3][1]];
    let mut weights = [0.0; 3];
    let mut dw = [0.0; 3];
    for i in 0..3 {
        let (j, k) = ((i + 1) % 3, (i + 2) % 3);
        let (a, b) = (relative(&points, j), relative(&points, k));
        weights[i] = cross(a, b);
        dw[i] = cross(relative(&dp, j), b) + cross(a, relative(&dp, k));
    }
    let mut matrix = [0.0; 9];
    let mut derivative = [0.0; 9];
    // The blue weight fixes the homogeneous scale, which the kernel's
    // chromaticity division cancels apart from its epsilon. It passes
    // through zero where the neutral point crosses the red-green edge, so
    // its magnitude is floored at a hundredth of the largest weight: the
    // matrix stays bounded and the color mapping continuous apart from its
    // epsilon term, which steps where the blue weight changes sign. Only
    // vanishing weights (all below 1e-20) fall back to identity.
    let (largest, d_largest) = (0..3)
        .map(|i| (weights[i].abs(), dw[i] * weights[i].signum()))
        .fold((0.0, 0.0), |a, b| if b.0 > a.0 { b } else { a });
    let (norm, d_norm) = if weights[0].abs() >= BLUE_WEIGHT_FLOOR * largest {
        (weights[0], dw[0])
    } else {
        let sign = if weights[0] < 0.0 { -1.0 } else { 1.0 };
        (
            sign * BLUE_WEIGHT_FLOOR * largest,
            sign * BLUE_WEIGHT_FLOOR * d_largest,
        )
    };
    if largest > 1e-20 {
        for (col, i) in [1, 2, 0].into_iter().enumerate() {
            let scale = weights[i] / norm;
            let ds = (dw[i] - scale * d_norm) / norm;
            let [r, g] = points[i];
            let [dr, dg] = dp[i];
            for (row, (channel, dc)) in [(r, dr), (g, dg), (1.0 - r - g, -dr - dg)]
                .into_iter()
                .enumerate()
            {
                matrix[row * 3 + col] = scale * channel - f64::from(row == col);
                derivative[row * 3 + col] = ds * channel + scale * dc;
            }
        }
    }
    (matrix, derivative)
}

/// Exposure and the displacement of the neutral chromaticity vertex
/// determine the fitted gain at grey before the shared camera response.
pub(super) fn near_identity(frame: &Frame) -> bool {
    let [r, g] = offsets(frame)[3];
    let exposure = f64::from(frame[EXPOSURE]).exp2();
    [r, g, -r - g]
        .into_iter()
        .all(|offset| (exposure * (1.0 + 3.0 * offset) - 1.0).abs() <= 0.1)
}

pub(super) fn identity_camera() -> Camera {
    let mut camera = [0.0; VIGNETTING_LEN + CRF_LEN];
    for crf in camera[VIGNETTING_LEN..].as_chunks_mut::<4>().0 {
        crf.copy_from_slice(&[
            0.7f32.exp_m1().ln(),
            0.7f32.exp_m1().ln(),
            0.9f32.exp_m1().ln(),
            0.0,
        ]);
    }
    camera
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// The kernel's parameters for a frame and its camera.
pub(super) fn pack(frame: &Frame, camera: &Camera) -> [f32; ISP_LEN] {
    let mut p = [0.0; ISP_LEN];
    p[GAIN] = frame[EXPOSURE].exp2();
    p[HOMOGRAPHY..VIGNETTING].copy_from_slice(&homography(frame, &[0.0; FRAME_LEN]).0);
    p[VIGNETTING..CRF].copy_from_slice(&camera[..VIGNETTING_LEN]);
    for (i, &x) in camera[VIGNETTING_LEN..].iter().enumerate() {
        p[CRF + i] = match i % 4 {
            3 => sigmoid(x),
            k => [0.3, 0.3, 0.1][k] + x.max(0.0) + (-x.abs()).exp().ln_1p(),
        };
    }
    p
}

/// The camera's vignetting alone: neutral frame and no tone curve, which
/// unlike the identity curve does not clamp colors above one.
pub(super) fn pack_vignetting(camera: &Camera) -> [f32; ISP_LEN] {
    let mut p = [0.0; ISP_LEN];
    p[GAIN] = 1.0;
    p[VIGNETTING..CRF].copy_from_slice(&camera[..VIGNETTING_LEN]);
    p
}

pub(super) fn unpack_gradient(
    frame: &Frame,
    camera: &Camera,
    grad: &[f32; ISP_LEN],
) -> (Frame, Camera) {
    let mut gf = [0.0; FRAME_LEN];
    gf[EXPOSURE] = grad[GAIN] * frame[EXPOSURE].exp2() * std::f32::consts::LN_2;
    for (i, g) in gf.iter_mut().enumerate().skip(1) {
        let mut tangent = [0.0; FRAME_LEN];
        tangent[i] = 1.0;
        let (_, dh) = homography(frame, &tangent);
        let matrix = &grad[HOMOGRAPHY..VIGNETTING];
        *g = dh.iter().zip(matrix).map(|(a, b)| a * b).sum();
    }
    let mut gc = [0.0; VIGNETTING_LEN + CRF_LEN];
    gc[..VIGNETTING_LEN].copy_from_slice(&grad[VIGNETTING..CRF]);
    for (i, &raw) in camera[VIGNETTING_LEN..].iter().enumerate() {
        let s = sigmoid(raw);
        gc[VIGNETTING_LEN + i] = grad[CRF + i] * if i % 4 == 3 { s * (1.0 - s) } else { s };
    }
    (gf, gc)
}

/// Smooth L1 of mean exposure and mean de-whitened chromaticity offsets.
/// Returns the derivative with respect to the mean. Each frame gets 1/N.
pub(super) fn frame_prior(mean: &Frame) -> (f32, Frame) {
    let huber = |x: f32, beta: f32| {
        let d = (x / beta).clamp(-1.0, 1.0);
        (d * (x - 0.5 * beta * d), d)
    };
    let (mut loss, de) = huber(mean[EXPOSURE], 0.1);
    let mut grad = [0.0; FRAME_LEN];
    grad[EXPOSURE] = de;
    for (i, [x, y]) in offsets(mean).into_iter().enumerate() {
        let (lx, dx) = huber(x as f32, 0.005);
        let (ly, dy) = huber(y as f32, 0.005);
        loss += (lx + ly) / 8.0;
        let [a, b, c] = ZCA[i].map(|v| v as f32);
        grad[1 + i * 2] = (a * dx + b * dy) / 8.0;
        grad[2 + i * 2] = (b * dx + c * dy) / 8.0;
    }
    (loss, grad)
}

pub(super) fn camera_prior(camera: &Camera) -> (f32, Camera) {
    let mut loss = 0.0;
    let mut grad = [0.0; CAMERA_LEN];
    for (offset, width) in [(0, 5), (VIGNETTING_LEN, 4)] {
        for j in 0..width {
            let indices = [offset + j, offset + width + j, offset + 2 * width + j];
            let mean = indices.iter().map(|&idx| camera[idx]).sum::<f32>() / 3.0;
            let weight = 0.1 / (3 * width) as f32;
            for idx in indices {
                let v = camera[idx];
                loss += weight * (v - mean).powi(2);
                grad[idx] = 2.0 * weight * (v - mean);
                if offset == 0 && j < 2 {
                    loss += (0.02 / 3.0) * v * v;
                    grad[idx] += (0.04 / 3.0) * v;
                } else if offset == 0 && v != 0.0 {
                    // The reference only penalizes positive coefficients
                    // (weight 0.01). A falloff that is the same in every
                    // photo can also be explained by the scene, so without
                    // a pull to zero the coefficients drift toward dark
                    // corners on any capture. The data gradient of the r^4
                    // and r^6 coefficients rarely exceeds this weight, so
                    // in effect only the r^2 coefficient is fitted. Adam
                    // follows this pull as a subgradient: a coefficient it
                    // holds stays within about one step (the learning rate)
                    // of zero instead of at zero, which changes the falloff
                    // by at most about the rate times r^2.
                    loss += (0.02 / 9.0) * v.abs();
                    grad[idx] += (0.02 / 9.0) * v.signum();
                }
            }
        }
    }
    (loss, grad)
}

/// Squared TV, averaged over coefficients and edges separately on each axis.
pub(super) fn add_grid_prior(grid: &[f32; GRID_LEN], grad: &mut [f32; GRID_LEN]) -> f32 {
    let mut loss = 0.0;
    for (stride, axis) in [
        (12, GRID_SIDE),
        (12 * GRID_SIDE, GRID_SIDE),
        (12 * GRID_SIDE * GRID_SIDE, GRID_DEPTH),
    ] {
        let weight = 10.0 / (grid.len() / axis * (axis - 1)) as f32;
        for i in 0..grid.len() {
            if (i / stride) % axis != axis - 1 {
                let delta = grid[i + stride] - grid[i];
                loss += weight * delta * delta;
                grad[i] -= 2.0 * weight * delta;
                grad[i + stride] += 2.0 * weight * delta;
            }
        }
    }
    loss
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    #[test]
    fn neutral_frame_tolerance_includes_exposure_and_color() {
        let mut frame = [0.0; FRAME_LEN];
        assert!(near_identity(&frame));
        frame[0] = 0.2;
        assert!(!near_identity(&frame));
        frame[0] = 0.0;
        frame[7] = 10.0;
        assert!(!near_identity(&frame));
    }

    /// A frame whose neutral vertex is `t` times the way to the point with
    /// red chromaticity `red` on the segment from red to green, and the blue
    /// weight relative to the largest there.
    pub(in crate::appearance) fn toward_red_green_edge(t: f64, red: f64) -> (Frame, f64) {
        let [a, b, c] = ZCA[3];
        let (u, v) = (t * (red - 1.0 / 3.0), t * (2.0 / 3.0 - red));
        let mut frame = [0.0; FRAME_LEN];
        frame[7] = ((c * u - b * v) / (a * c - b * b)) as f32;
        frame[8] = ((a * v - b * u) / (a * c - b * b)) as f32;
        let mut p = offsets(&frame);
        p[1][0] += 1.0;
        p[2][1] += 1.0;
        p[3][0] += 1.0 / 3.0;
        p[3][1] += 1.0 / 3.0;
        let relative = |i: usize| [p[i][0] - p[3][0], p[i][1] - p[3][1]];
        let w = [
            cross(relative(1), relative(2)),
            cross(relative(2), relative(0)),
            cross(relative(0), relative(1)),
        ];
        (
            frame,
            w[0].abs() / w.iter().map(|v| v.abs()).fold(0.0, f64::max),
        )
    }

    /// The kernel's chromaticity stage in f64, for non-negative radiance.
    pub(in crate::appearance) fn chromaticity(matrix: &[f32], x: [f64; 3]) -> [f64; 3] {
        let delta: [f64; 3] =
            std::array::from_fn(|r| (0..3).map(|c| f64::from(matrix[r * 3 + c]) * x[c]).sum());
        let intensity: f64 = x.iter().sum();
        let dz: f64 = delta.iter().sum();
        std::array::from_fn(|c| x[c] + (intensity * delta[c] - dz * x[c]) / (intensity + dz + 1e-5))
    }

    /// Toward and across the red-green edge the blue weight goes through
    /// zero. The matrix stays bounded and the color mapping continuous, also
    /// where the floor starts and on the edge itself.
    #[test]
    fn neutral_across_the_red_green_edge_keeps_a_bounded_continuous_matrix() {
        let colors = [
            [0.2, 0.5, 0.3],
            [0.7, 0.1, 0.05],
            [0.05, 0.05, 0.9],
            [0.4, 0.4, 0.4],
        ];
        let mut previous: Option<Vec<[f64; 3]>> = None;
        let (mut floored, mut largest_jump) = (0, 0.0f64);
        // Steps of 1e-5 in t, with t = 1 (on the edge) exactly, toward the
        // edge's midpoint, where the red and green weights tie, and elsewhere.
        for (red, k) in [0.5, 0.6]
            .into_iter()
            .flat_map(|red| (-2_000..=2_000).map(move |k| (red, k)))
        {
            if k == -2_000 {
                previous = None;
            }
            let t = 1.0 + f64::from(k) * 1e-5;
            let (frame, ratio) = toward_red_green_edge(t, red);
            floored += usize::from(ratio < BLUE_WEIGHT_FLOOR);
            let (matrix, derivative) = homography(&frame, &[1.0; FRAME_LEN]);
            assert!(matrix.iter().chain(&derivative).all(|v| v.is_finite()));
            assert!(
                matrix
                    .iter()
                    .all(|v| v.abs() < 1.0 / BLUE_WEIGHT_FLOOR as f32 + 2.0)
            );
            let mapped: Vec<_> = colors.iter().map(|x| chromaticity(&matrix, *x)).collect();
            if let Some(previous) = previous {
                for (a, b) in mapped.iter().flatten().zip(previous.iter().flatten()) {
                    largest_jump = largest_jump.max((a - b).abs());
                }
            }
            previous = Some(mapped);
        }
        // Most of the sweep is below the floor, and no step jumps (falling
        // back to identity near the edge would move these colors by 0.1 and
        // more).
        assert!(floored > 4_000, "{floored}");
        assert!(largest_jump < 1e-3, "{largest_jump}");
    }

    /// Below the floor the derivative includes the floor's dependence on the
    /// largest weight (away from the midpoint, where two weights tie).
    #[test]
    fn floored_homography_derivative() {
        let (frame, ratio) = toward_red_green_edge(0.995, 0.6);
        assert!(ratio < BLUE_WEIGHT_FLOOR / 2.0 && ratio > 0.0, "{ratio}");
        for i in 1..FRAME_LEN {
            let mut tangent = [0.0; FRAME_LEN];
            tangent[i] = 1.0;
            let (_, derivative) = homography_f64(&frame, &tangent);
            let (mut plus, mut minus) = (frame, frame);
            plus[i] += 1e-3;
            minus[i] -= 1e-3;
            let step = f64::from(plus[i]) - f64::from(minus[i]);
            let (a, b) = (
                homography_f64(&plus, &tangent).0,
                homography_f64(&minus, &tangent).0,
            );
            for (j, d) in derivative.iter().enumerate() {
                let numerical = (a[j] - b[j]) / step;
                assert!(
                    (d - numerical).abs() < 1e-4 * (1.0 + numerical.abs()),
                    "frame value {i}, entry {j}: {d} vs {numerical}"
                );
            }
        }
    }

    #[test]
    fn reference_regularization_values() {
        // Smooth-L1 exposure and mean chromaticity (two ZCA outputs
        // per primary), plus NVIDIA's channel means and optical priors.
        let mut frame = [0.0; FRAME_LEN];
        frame[0] = 0.2;
        frame[1] = 1.0;
        let (loss, grad) = frame_prior(&frame);
        assert!((loss - 0.15593223).abs() < 1e-7);
        assert_eq!(grad[0], 1.0);
        let mut camera = [0.0; CAMERA_LEN];
        camera[0] = 0.3;
        camera[2] = 0.9;
        camera[VIGNETTING_LEN] = 0.6;
        let (loss, grad) = camera_prior(&camera);
        assert!((loss - 0.0086).abs() < 1e-7);
        assert!((grad[0] - 0.006666667).abs() < 1e-7);
        assert!((grad[2] - 0.010222222).abs() < 1e-7);
        assert!((grad[VIGNETTING_LEN] - 0.006666667).abs() < 1e-7);
        // Vignetting coefficients are pulled to zero from both sides.
        camera[2] = -0.9;
        let (negative, negative_grad) = camera_prior(&camera);
        assert!((negative - 0.0086).abs() < 1e-7 && negative_grad[2] < 0.0);
        let mut grid = [0.0; GRID_LEN];
        for (i, cell) in grid.as_chunks_mut::<12>().0.iter_mut().enumerate() {
            cell[0] = (i % GRID_SIDE) as f32;
        }
        let mut grad = [0.0; GRID_LEN];
        let tv = add_grid_prior(&grid, &mut grad);
        assert!((tv - 10.0 / 12.0).abs() < 2e-5);
    }

    fn check<const N: usize>(values: [f32; N], grad: [f32; N], loss: impl Fn(&[f32; N]) -> f32) {
        for (i, d) in grad.into_iter().enumerate() {
            let mut v = values;
            v[i] += 0.001;
            let plus = loss(&v);
            v[i] -= 0.002;
            let numerical = (plus - loss(&v)) / 0.002;
            assert!(
                (d - numerical).abs() < 0.00025,
                "coefficient {i}: {d} vs {numerical}"
            );
        }
    }

    #[test]
    fn homography_and_crf_parameter_pullback() {
        let frame = [0.17, 0.2, -0.12, 0.31, -0.23, 0.11, 0.09, -0.3, 0.25];
        let camera = std::array::from_fn(|i| (i as f32 - 13.0) / 31.0);
        let seed: [f32; ISP_LEN] = std::array::from_fn(|i| ((i * 7 % 19) as f32 - 9.0) / 17.0);
        let objective =
            |f: &Frame, c: &Camera| pack(f, c).iter().zip(seed).map(|(p, g)| p * g).sum();
        let (df, dc) = unpack_gradient(&frame, &camera, &seed);
        check(frame, df, |f| objective(f, &camera));
        check(camera, dc, |c| objective(&frame, c));
    }

    #[test]
    fn regularizer_gradients() {
        let frame = [0.03, 0.02, -0.06, 0.3, -0.21, 0.11, -0.09, -0.04, 0.2];
        let camera = std::array::from_fn(|i| (i as f32 - 13.1) / 31.0);
        check(frame, frame_prior(&frame).1, |f| frame_prior(f).0);
        check(camera, camera_prior(&camera).1, |c| camera_prior(c).0);
        let grid: [f32; GRID_LEN] = std::array::from_fn(|i| ((i * 11 % 37) as f32 - 18.0) / 100.0);
        let mut grad = [0.0; GRID_LEN];
        add_grid_prior(&grid, &mut grad);
        // Corners, an edge and an interior coefficient on different rows.
        for i in [0, 17, 165, 385, GRID_LEN - 1] {
            let mut v = grid;
            let mut scratch = [0.0; GRID_LEN];
            v[i] += 0.01;
            let plus = add_grid_prior(&v, &mut scratch);
            v[i] -= 0.02;
            let d = (plus - add_grid_prior(&v, &mut scratch)) / 0.02;
            assert!((grad[i] - d).abs() < 3e-5, "{i}: {} vs {d}", grad[i]);
        }
    }
}
