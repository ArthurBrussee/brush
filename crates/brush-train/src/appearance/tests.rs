use super::{
    Appearance, CameraKey, Model, Pending, correct_image, ops,
    optimizer::{Grids, Isp, rate},
    parameters::*,
};
use burn::tensor::{Device, Tensor, TensorData};
use wasm_bindgen_test::wasm_bindgen_test;

fn grid() -> [f32; GRID_LEN] {
    let mut p = [0.0; GRID_LEN];
    for (i, affine) in p.as_chunks_mut::<12>().0.iter_mut().enumerate() {
        let x = 3.0 * (i % GRID_SIDE) as f32 / (GRID_SIDE - 1) as f32;
        let y = 3.0 * (i / GRID_SIDE % GRID_SIDE) as f32 / (GRID_SIDE - 1) as f32;
        let z = 3.0 * (i / (GRID_SIDE * GRID_SIDE)) as f32 / (GRID_DEPTH - 1) as f32;
        affine[0] = 0.05 * x;
        affine[3] = 0.01 * (x + z);
        affine[5] = 0.03 * y;
        affine[10] = -0.04 * z;
    }
    p
}

/// Robustness inputs the references never see: sign-mixed (also very dark),
/// negative, and one ordinary pixel. Brush's rasterizer keeps rendered colors
/// non-negative, but the kernels handle negative input defensively (rounding
/// can leave some when a transparent render is un-premultiplied).
const UNUSUAL_PIXELS: [[f32; 3]; 6] = [
    [-0.1, 0.05, 0.05],
    [0.3, -0.3, 0.01],
    [-0.2, 0.1, 0.1],
    [-0.004, 0.002, 0.002],
    [-0.15, -0.15, -0.15],
    [0.4, 0.3, 0.2],
];

/// A camera with every vignetting and tone-curve term active.
const CAMERA: Camera = [
    0.03, -0.02, -0.24, -0.07, -0.02, -0.01, 0.02, -0.16, -0.09, -0.01, 0.04, 0.01, -0.18, -0.12,
    -0.03, 0.10, -0.27, 0.29, 0.14, 0.24, 0.12, 0.44, -0.18, -0.12, 0.17, 0.51, 0.08,
];

fn isp() -> [f32; ISP_LEN] {
    pack(
        &[0.17, 0.2, -0.12, 0.31, -0.23, 0.11, 0.09, -0.3, 0.25],
        &CAMERA,
    )
}

async fn read<const D: usize>(t: Tensor<D>) -> Vec<f32> {
    t.into_data_async().await.unwrap().try_into_vec().unwrap()
}

fn image(v: &[f32], shape: [usize; 3], device: &Device) -> Tensor<3> {
    Tensor::from_data(TensorData::new(v.to_vec(), shape), device)
}

fn state(model: Model, total: u32) -> Appearance {
    Appearance {
        model,
        start: 0,
        total,
        pending: Vec::new(),
    }
}

/// The correction of `x` by `q`, weighted by `seed` and summed.
async fn objective(
    x: &[f32],
    q: &[f32],
    shape: [usize; 3],
    bg: Option<glam::Vec3>,
    seed: &[f32],
    device: &Device,
) -> f64 {
    let out = correct_image(image(x, shape, device), Tensor::from_floats(q, device), bg);
    let out = read(out).await;
    out.iter()
        .zip(seed)
        .map(|(a, b)| f64::from(*a) * f64::from(*b))
        .sum()
}

/// Compares the gradients of [`objective`] with central differences on single
/// coordinates: every `stride`-th parameter and every input channel.
async fn check_gradients(
    x: &[f32],
    q: &[f32],
    shape: [usize; 3],
    bg: Option<glam::Vec3>,
    stride: usize,
    inner: &Device,
) {
    let diff = inner.clone().autodiff();
    let seed: Vec<_> = (0..x.len())
        .map(|i| ((i * 7 % 23) as f32 - 11.0) / 31.0)
        .collect();
    let rgb = image(x, shape, &diff).require_grad();
    let p = Tensor::from_floats(q, &diff).require_grad();
    let loss = (correct_image(rgb.clone(), p.clone(), bg) * image(&seed, shape, &diff)).sum();
    let grads = loss.backward();
    let gi = read(rgb.grad(&grads).unwrap()).await;
    let gp = read(p.grad(&grads).unwrap()).await;
    for (parameter, grad, stride) in [(true, &gp, stride), (false, &gi, 1)] {
        for i in (0..grad.len()).step_by(stride) {
            // A step in coverage near zero crosses the compositing clamp into
            // negative coverage; `transparent_input_matches_host_compositing`
            // covers that gradient.
            if !parameter && bg.is_some() && i % 4 == 3 && x[i] < 2e-3 {
                continue;
            }
            let mut values = [0.0; 2];
            for (value, delta) in values.iter_mut().zip([-1e-3, 1e-3]) {
                let (mut x, mut q) = (x.to_vec(), q.to_vec());
                *(if parameter { &mut q[i] } else { &mut x[i] }) += delta;
                *value = objective(&x, &q, shape, bg, &seed, inner).await;
            }
            let fd = ((values[1] - values[0]) / 2e-3) as f32;
            assert!(
                (grad[i] - fd).abs() < 6e-4 + 0.004 * fd.abs(),
                "{} parameters, {shape:?}, background {bg:?}, parameter {parameter}, coordinate {i}: {} vs {fd}",
                q.len(),
                grad[i]
            );
        }
    }
}

#[wasm_bindgen_test(unsupported = tokio::test)]
async fn identity_rgb_and_rgba() {
    let device: Device = brush_cube::test_helpers::test_device().await.into();
    for c in [3, 4] {
        for shape in [[1, 1, c], [1, 7, c], [5, 1, c], [5, 7, c]] {
            let v: Vec<_> = (0..shape.iter().product())
                .map(|i| (i % 31) as f32 / 30.0)
                .collect();
            for params in [
                &[0.0; GRID_LEN][..],
                &pack(&[0.0; FRAME_LEN], &identity_camera())[..],
            ] {
                let actual = read(ops::correct(
                    image(&v, shape, &device),
                    Tensor::from_floats(params, &device),
                    None,
                ))
                .await;
                for (a, b) in actual.iter().zip(&v) {
                    assert!((a - b).abs() < 3e-6);
                }
            }
        }
    }
}

#[wasm_bindgen_test(unsupported = tokio::test)]
async fn nearly_singular_chromaticity_preserves_radiance_and_its_gradient() {
    let inner: Device = brush_cube::test_helpers::test_device().await.into();
    let device = inner.autodiff();
    let mut p = pack(&[0.0; FRAME_LEN], &identity_camera());
    for i in [HOMOGRAPHY, HOMOGRAPHY + 4, HOMOGRAPHY + 8] {
        p[i] = -1.00001;
    }
    let values = [0.25, 0.25, 0.5];
    let x = image(&values, [1, 1, 3], &device).require_grad();
    let p = Tensor::from_floats(p.as_slice(), &device).require_grad();
    let output = ops::correct(x.clone(), p.clone(), None);
    for (a, b) in read(output.clone()).await.iter().zip(values) {
        assert!((a - b).abs() < 1e-6);
    }
    let grads = output.sum().backward();
    assert!(
        read(x.grad(&grads).unwrap())
            .await
            .iter()
            .all(|g| (g - 1.0).abs() < 1e-5)
    );
    assert!(
        read(p.grad(&grads).unwrap()).await[1..10]
            .iter()
            .all(|g| *g == 0.0)
    );
}

/// With the neutral point at and near the red-green edge, where the blue
/// weight's floor applies, the f32 kernel's chromaticity stage agrees with
/// the same matrix in f64.
#[wasm_bindgen_test(unsupported = tokio::test)]
async fn neutral_near_the_red_green_edge_maps_colors_accurately() {
    use super::parameters::tests::{chromaticity, toward_red_green_edge};
    let device: Device = brush_cube::test_helpers::test_device().await.into();
    let colors = [
        [0.2, 0.5, 0.3],
        [0.7, 0.1, 0.05],
        [0.05, 0.05, 0.9],
        [0.4, 0.4, 0.4],
        [0.9, 0.85, 0.8],
        [0.01, 0.02, 0.015],
    ];
    let values: Vec<f32> = colors.iter().flatten().map(|v| *v as f32).collect();
    // On the edge, below the floor, and where the blue weight is 1.3e-5 of
    // the largest, which normalizing by it would turn into entries near 1e5.
    for (t, red) in [(1.0, 0.5), (0.99, 0.6), (0.99998, 0.5)] {
        let (frame, ratio) = toward_red_green_edge(t, red);
        let mut p = pack(&frame, &identity_camera());
        // No tone curve, so the output is the chromaticity stage.
        for c in 0..3 {
            p[CRF + 4 * c + CRF_GAMMA] = 0.0;
        }
        assert_eq!(p[GAIN], 1.0);
        let out = read(ops::correct(
            image(&values, [1, colors.len(), 3], &device),
            Tensor::from_floats(p.as_slice(), &device),
            None,
        ))
        .await;
        for (i, x) in colors.iter().enumerate() {
            let expected = chromaticity(&p[HOMOGRAPHY..VIGNETTING], *x);
            for c in 0..3 {
                assert!(
                    (f64::from(out[i * 3 + c]) - expected[c]).abs() < 2e-5,
                    "t {t}, blue weight {ratio:e} of the largest, color {i}: {} vs {}",
                    out[i * 3 + c],
                    expected[c]
                );
            }
        }
    }
}

/// Negative and sign-mixed input, which the PPISP reference never sees and
/// the kernels handle defensively (see [`UNUSUAL_PIXELS`]), must not blow up
/// the chromaticity division or fall into a zero-gradient region. Their
/// derivatives are checked in `gradients_match_central_differences`.
#[wasm_bindgen_test(unsupported = tokio::test)]
async fn negative_channels_pass_through_the_isp() {
    let device: Device = brush_cube::test_helpers::test_device().await.into();
    let diff = device.autodiff();
    let values = UNUSUAL_PIXELS.concat();
    let shape = [1, UNUSUAL_PIXELS.len(), 3];
    let identity = pack(&[0.0; FRAME_LEN], &identity_camera());
    for params in [identity, isp()] {
        let x = image(&values, shape, &diff).require_grad();
        let p = Tensor::from_floats(params.as_slice(), &diff);
        let output = ops::correct(x.clone(), p, None);
        let out = read(output.clone()).await;
        let grad = read(x.grad(&output.sum().backward()).unwrap()).await;
        if params == identity {
            for ((o, v), g) in out.iter().zip(&values).zip(&grad) {
                assert!((o - v).abs() < 1e-6 && (g - 1.0).abs() < 1e-5);
            }
        }
        // An ordinary pixel has a gradient near one. Dividing by a channel
        // sum near zero would give a sign-mixed pixel many times that.
        assert!(grad.iter().all(|g| g.abs() < 2.5), "{grad:?}");
    }
}

/// Anchor steps supervise the splats directly, so apart from the falloff
/// their correction is the identity for every color, also above one, where
/// the identity tone curve would clamp, and its vignetting gradient matches
/// the full model's.
#[wasm_bindgen_test(unsupported = tokio::test)]
async fn vignetting_alone_does_not_clamp() {
    let device: Device = brush_cube::test_helpers::test_device().await.into();
    let device = device.autodiff();
    let values = [1.7, 0.4, -0.2, 0.9, 1.2, 0.1];
    let shape = [1, 2, 3];
    let run = |params: [f32; ISP_LEN]| {
        let x = image(&values, shape, &device).require_grad();
        let p = Tensor::from_floats(params.as_slice(), &device).require_grad();
        let out = ops::correct(x.clone(), p.clone(), None);
        let grads = out.clone().sum().backward();
        (out, x.grad(&grads).unwrap(), p.grad(&grads).unwrap())
    };
    let (out, dx, _) = run(pack_vignetting(&[0.0; CAMERA_LEN]));
    assert_eq!(read(out).await, values);
    assert!(read(dx).await.iter().all(|g| (g - 1.0).abs() < 1e-5));
    // With a falloff, in-range colors agree with the identity tone curve.
    let mut camera = identity_camera();
    for c in 0..3 {
        camera[5 * c + 2] = -0.8;
    }
    let (out, _, dp) = run(pack_vignetting(&camera));
    let (full, _, full_dp) = run(pack(&[0.0; FRAME_LEN], &camera));
    let (out, full) = (read(out).await, read(full).await);
    // Both pixels of the 1x2 image are a quarter of its width off center.
    let falloff = 1.0 - 0.8 * 0.0625;
    for (i, v) in values.iter().enumerate() {
        assert!((out[i] - v * falloff).abs() < 1e-6, "{out:?}");
        if (0.0..1.0).contains(&out[i]) {
            assert!((out[i] - full[i]).abs() < 1e-5);
        }
    }
    assert!(full[0] == 1.0 && out[0] > 1.5);
    let (dp, full_dp) = (read(dp).await, read(full_dp).await);
    // Neither blue value is clamped by the tone curve, so the gradients agree.
    for i in VIGNETTING + 10..CRF {
        assert!((dp[i] - full_dp[i]).abs() < 1e-5 && (i < VIGNETTING + 12 || dp[i] != 0.0));
    }
    assert!(dp[CRF..].iter().all(|g| *g == 0.0));
}

#[wasm_bindgen_test(unsupported = tokio::test)]
async fn reference_colors_and_alpha() {
    let device: Device = brush_cube::test_helpers::test_device().await.into();
    let mut rgb = [0.0; 60];
    for (i, color) in [
        (0, [0.11, 0.23, 0.37]),
        (7, [0.62, 0.41, 0.27]),
        (14, [0.24, 0.68, 0.78]),
    ] {
        rgb[i * 4..i * 4 + 3].copy_from_slice(&color);
        rgb[i * 4 + 3] = 0.73;
    }
    // BilaRF affine coefficients sampled at Brush's endpoint coordinates.
    // The PPISP reference solves the eight homography equations in float64.
    for (params, expected) in [
        (
            grid().to_vec(),
            [
                [0.1163024, 0.23, 0.36067245],
                [0.6952049, 0.42845, 0.2551987],
                [0.3227952, 0.7412, 0.72759897],
            ],
        ),
        (
            isp().to_vec(),
            [
                [0.11254089, 0.21353416, 0.4009989],
                [0.6544264, 0.4424842, 0.30809397],
                [0.24589705, 0.7387592, 0.8571126],
            ],
        ),
    ] {
        let out = read(ops::correct(
            image(&rgb, [3, 5, 4], &device),
            Tensor::from_floats(params.as_slice(), &device),
            None,
        ))
        .await;
        for (i, color) in [0, 7, 14].into_iter().zip(expected) {
            for c in 0..3 {
                assert!(
                    (out[i * 4 + c] - color[c]).abs() < 1.2e-5,
                    "pixel {i}, channel {c}"
                );
            }
            assert_eq!(out[i * 4 + 3], rgb[i * 4 + 3]);
        }
    }
}

#[wasm_bindgen_test(unsupported = tokio::test)]
async fn last_workgroup_contributes_spatial_and_radial_gradients() {
    let inner: Device = brush_cube::test_helpers::test_device().await.into();
    let diff = inner.clone().autodiff();
    // These pixels require a second iteration in the capped ISP dispatch
    // and multiple lanes' worth of horizontal samples in the grid adjoint.
    let size = 257;
    let shape = [size, size, 3];
    let coords = [(226, 256, 1.0), (240, 255, -0.25)];
    let mut seed = vec![0.0; size * size * 3];
    for (x, y, w) in coords {
        seed[(y * size + x) * 3] = w;
    }
    let value = [0.37, 0.25, 0.81];
    let input = value.repeat(size * size);
    let rgb = image(&input, shape, &diff);
    let upstream = image(&seed, shape, &diff);
    let gradient = async |params: &[f32]| {
        let p = Tensor::from_floats(params, &diff).require_grad();
        let loss = (ops::correct(rgb.clone(), p.clone(), None) * upstream.clone()).sum();
        read(p.grad(&loss.backward()).unwrap()).await
    };
    let finite_difference = async |params: &[f32], i: usize| {
        let mut values = [0.0; 2];
        for (value, delta) in values.iter_mut().zip([-0.003, 0.003]) {
            let mut p = params.to_vec();
            p[i] += delta;
            *value = objective(&input, &p, shape, None, &seed, &inner).await;
        }
        ((values[1] - values[0]) / 0.006) as f32
    };

    let actual = gradient(&[0.0; GRID_LEN]).await;
    let peak = (3..GRID_LEN)
        .step_by(12)
        .max_by(|&i, &j| actual[i].abs().total_cmp(&actual[j].abs()))
        .unwrap();
    let fd = finite_difference(&[0.0; GRID_LEN], peak).await;
    assert!((actual[peak] - fd).abs() < 3e-4 * fd.abs());
    let z = (0.299 * value[0] + 0.587 * value[1] + 0.114 * value[2]) * (GRID_DEPTH - 1) as f32;
    let hat = |i: usize, x: f32| (1.0 - (i as f32 - x).abs()).max(0.0);
    for (i, cell) in actual.as_chunks::<12>().0.iter().enumerate() {
        let spatial = |v: usize| v as f32 * (GRID_SIDE - 1) as f32 / (size - 1) as f32;
        let weight: f32 = coords
            .into_iter()
            .map(|(x, y, g)| {
                g * hat(i % GRID_SIDE, spatial(x))
                    * hat(i / GRID_SIDE % GRID_SIDE, spatial(y))
                    * hat(i / (GRID_SIDE * GRID_SIDE), z)
            })
            .sum();
        for (d, input) in cell[..4].iter().zip([value[0], value[1], value[2], 1.0]) {
            assert!((d - weight * input).abs() < 2e-6);
        }
        assert!(cell[4..].iter().all(|v| *v == 0.0));
    }

    let mut p = pack(&[0.0; FRAME_LEN], &identity_camera());
    p[VIGNETTING + 2..VIGNETTING + 5].copy_from_slice(&[-0.1, -0.03, -0.02]);
    let actual = gradient(&p).await;
    let mut expected = [0.0; 5];
    for (x, y, g) in coords {
        let uv = |v: usize| (v as f32 + 0.5) / size as f32 - 0.5;
        let (u, v) = (uv(x), uv(y));
        let r2 = u * u + v * v;
        let slope = p[12] + 2.0 * p[13] * r2 + 3.0 * p[14] * r2 * r2;
        for (d, term) in expected.iter_mut().zip([
            -2.0 * u * slope,
            -2.0 * v * slope,
            r2,
            r2 * r2,
            r2 * r2 * r2,
        ]) {
            *d += g * value[0] * term;
        }
    }
    for (d, reference) in actual[VIGNETTING..VIGNETTING + 5].iter().zip(expected) {
        assert!(
            (d - reference).abs() < 2e-5 * reference.abs(),
            "{d} vs {reference}"
        );
    }
    for (i, d) in actual.iter().enumerate().take(15).skip(10) {
        let fd = finite_difference(&p, i).await;
        assert!(
            (d - fd).abs() < 0.003 * fd.abs(),
            "parameter {i}: {d} vs {fd}"
        );
    }
}

#[wasm_bindgen_test(unsupported = tokio::test)]
async fn transparent_foreground_preserves_synthetic_background() {
    let device: Device = brush_cube::test_helpers::test_device().await.into();
    let bg = glam::vec3(0.4, 0.2, 0.6);
    let v = [0.4, 0.2, 0.6, 0.0, 0.45, 0.35, 0.55, 0.5];
    let mut p = [0.0; GRID_LEN];
    // A red gain and a red offset, applied to the un-premultiplied color.
    for cell in p.as_chunks_mut::<12>().0 {
        cell[0] = 0.2;
        cell[3] = 0.2;
    }
    let out = read(correct_image(
        image(&v, [1, 2, 4], &device),
        Tensor::from_floats(p.as_slice(), &device),
        Some(bg),
    ))
    .await;
    assert_eq!(&out[..4], &v[..4]);
    assert!((out[4] - 0.6).abs() < 1e-6);
    assert_eq!(&out[5..], &v[5..]);
    let device = device.autodiff();
    let image = image(&v[..4], [1, 1, 4], &device).require_grad();
    let params = Tensor::from_floats(p.as_slice(), &device).require_grad();
    let loss = correct_image(image.clone(), params.clone(), Some(bg))
        .slice(burn::tensor::s![.., .., 0..3])
        .sum();
    let grads = loss.backward();
    assert!(
        read(params.grad(&grads).unwrap())
            .await
            .iter()
            .all(|v| *v == 0.0)
    );
    let d = read(image.grad(&grads).unwrap()).await;
    assert_eq!(&d[..3], &[1.0; 3]);
    assert!((d[3] - 0.2).abs() < 1e-6);
}

/// Central differences on single coordinates: every PPISP parameter (exposure,
/// homography, vignetting, tone curve), a sample of grid coefficients, and
/// every input channel, which for the grid includes the luma guidance. With
/// opacity, and with the un-premultiplied foreground of transparent input,
/// including negative and opaque foregrounds and an empty pixel.
#[wasm_bindgen_test(unsupported = tokio::test)]
async fn gradients_match_central_differences() {
    let inner: Device = brush_cube::test_helpers::test_device().await.into();
    let background = Some(glam::vec3(0.17, 0.31, 0.46));
    for (c, bg) in [(3usize, None), (4, None), (4, background)] {
        // A partial final workgroup and a non-square image catch stride
        // errors and reductions over padding.
        let shape = [3, 13, c];
        let n: usize = shape.iter().product();
        let mut input: Vec<_> = (0..n)
            .map(|i| 0.08 + (i * 37 % 83) as f32 / 100.0)
            .collect();
        // Rendered colors can leave the guidance and tone-curve domains.
        input[..3].fill(-0.15);
        input[c..c + 3].fill(1.4);
        if c == 3 {
            input[6..6 + 3 * UNUSUAL_PIXELS.len()].copy_from_slice(&UNUSUAL_PIXELS.concat());
        }
        if let Some(bg) = bg {
            input[11] = 1.0;
            input[15] = 0.0;
            input[16..19].copy_from_slice(&[-0.3, -0.1, -0.2]);
            for pixel in input.as_chunks_mut::<4>().0 {
                let alpha = pixel[3];
                for (value, background) in pixel[..3].iter_mut().zip(bg.to_array()) {
                    *value = alpha * *value + (1.0 - alpha) * background;
                }
            }
        }
        check_gradients(&input, &grid(), shape, bg, 7, &inner).await;
        check_gradients(&input, &isp(), shape, bg, 1, &inner).await;
    }
}

/// The compositing of transparent input, done on the host around the RGB
/// kernels: correct the straight foreground, add the coverage-weighted
/// change to the render, and pull a cotangent back through both. Covers
/// coverage zero, one and below the clamp, where central differences cannot
/// reach the coverage gradient, foregrounds outside `[0, 1]`, and PPISP
/// both with tone curves and on an anchor step (vignetting alone).
#[wasm_bindgen_test(unsupported = tokio::test)]
async fn transparent_input_matches_host_compositing() {
    let inner: Device = brush_cube::test_helpers::test_device().await.into();
    let diff = inner.clone().autodiff();
    // Few significant bits, so that the render and the foreground of the
    // pixel below the clamp are exact.
    let bg = glam::vec3(0.25, 0.5, 0.375);
    let below_clamp = 2.0f32.powi(-21);
    let pixels: [([f32; 3], f32); 8] = [
        ([0.3, 0.5, 0.7], 0.0),
        ([0.3, 0.5, 0.7], 1.0),
        ([0.5, 0.25, 1.0], below_clamp),
        ([-0.2, 0.4, 1.3], 0.6),
        ([-0.3, -0.1, -0.2], 0.35),
        ([0.9, 0.2, 0.05], 0.8),
        ([1.6, 1.2, 0.8], 0.15),
        ([0.45, 0.3, 0.6], 0.5),
    ];
    let shape = [3, 13, 4];
    let n = shape[0] * shape[1];
    let mut rendered = Vec::with_capacity(4 * n);
    for i in 0..n {
        let (color, alpha) = pixels[i % pixels.len()];
        for (value, under) in color.into_iter().zip(bg.to_array()) {
            rendered.push(alpha * value + (1.0 - alpha) * under);
        }
        rendered.push(alpha);
    }
    let seed: Vec<f32> = (0..4 * n)
        .map(|i| ((i * 7 % 23) as f32 - 11.0) / 31.0)
        .collect();
    let fg: Vec<f32> = rendered
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|p| {
            std::array::from_fn::<f32, 3, _>(|c| (p[c] - (1.0 - p[3]) * bg[c]) / p[3].max(1e-6))
        })
        .collect();
    for (model, params) in [
        ("grid", grid().to_vec()),
        ("PPISP", isp().to_vec()),
        ("anchor step", pack_vignetting(&CAMERA).to_vec()),
    ] {
        // On the device.
        let x = image(&rendered, shape, &diff).require_grad();
        let p = Tensor::from_floats(params.as_slice(), &diff).require_grad();
        let out = correct_image(x.clone(), p.clone(), Some(bg));
        let grads = (out.clone() * image(&seed, shape, &diff)).sum().backward();
        let (out, dx, dp) = (
            read(out.inner()).await,
            read(x.grad(&grads).unwrap()).await,
            read(p.grad(&grads).unwrap()).await,
        );
        // On the host, around the RGB kernels.
        let x = image(&fg, [shape[0], shape[1], 3], &diff).require_grad();
        let p = Tensor::from_floats(params.as_slice(), &diff).require_grad();
        let y = correct_image(x.clone(), p.clone(), None);
        let weighted: Vec<f32> = (0..3 * n)
            .map(|i| rendered[i / 3 * 4 + 3] * seed[i / 3 * 4 + i % 3])
            .collect();
        let loss = (y.clone() * image(&weighted, [shape[0], shape[1], 3], &diff)).sum();
        let grads = loss.backward();
        let (y, w, expected_dp) = (
            read(y.inner()).await,
            read(x.grad(&grads).unwrap()).await,
            read(p.grad(&grads).unwrap()).await,
        );
        let close = |a: f32, b: f64, what: &str, i: usize| {
            assert!(
                (f64::from(a) - b).abs() < 2e-5 * (1.0 + b.abs()),
                "{model}, {what} {i}: {a} vs {b}"
            );
        };
        for i in 0..n {
            let at = |v: &[f32], c: usize| f64::from(v[i * 4 + c]);
            let alpha = at(&rendered, 3);
            let cover = alpha.max(1e-6);
            let mut d_alpha = at(&seed, 3);
            for c in 0..3 {
                let (fg, y, w) = (
                    f64::from(fg[i * 3 + c]),
                    f64::from(y[i * 3 + c]),
                    f64::from(w[i * 3 + c]),
                );
                let g = at(&seed, c);
                close(
                    out[i * 4 + c],
                    at(&rendered, c) + alpha * (y - fg),
                    "output",
                    i,
                );
                let back = (w - alpha * g) / cover;
                close(dx[i * 4 + c], g + back, "color gradient", i);
                let unclamped = if alpha >= 1e-6 { fg } else { 0.0 };
                d_alpha += g * (y - fg) + back * (f64::from(bg[c]) - unclamped);
            }
            assert_eq!(out[i * 4 + 3], rendered[i * 4 + 3]);
            close(dx[i * 4 + 3], d_alpha, "alpha gradient", i);
        }
        for (i, (a, b)) in dp.iter().zip(&expected_dp).enumerate() {
            close(*a, f64::from(*b), "parameter", i);
        }
    }
}

/// With a mask, a masked-out pixel supplies no gradient: not to the render
/// and not to the correction's parameters.
#[wasm_bindgen_test(unsupported = tokio::test)]
async fn masked_pixels_do_not_train_the_appearance() {
    use brush_loss::{ImageLossConfig, image_loss};
    use burn::tensor::Int;
    let inner: Device = brush_cube::test_helpers::test_device().await.into();
    let device = inner.clone().autodiff();
    // Two pixels, the ground truth of the first with alpha 0 (masked out).
    let packed = |alpha: [u32; 2]| {
        let values = alpha.map(|a| (a << 24) as i32).to_vec();
        Tensor::<2, Int>::from_data(TensorData::new(values, [1, 2]), &inner)
    };
    let config = ImageLossConfig {
        l1_weight: 1.0,
        ssim_weight: 0.0,
        composite_bg: None,
        mask: true,
        alpha_weight: 0.0,
    };
    let identity = pack(&[0.0; FRAME_LEN], &identity_camera());
    for params in [&[0.0; GRID_LEN][..], &identity[..]] {
        let gradients = async |alpha: [u32; 2]| {
            let rgb = image(&[0.3; 8], [1, 2, 4], &device).require_grad();
            let p = Tensor::from_floats(params, &device).require_grad();
            let loss = image_loss(
                ops::correct(rgb.clone(), p.clone(), None),
                packed(alpha),
                config,
            );
            let grads = loss.backward();
            (
                read(rgb.grad(&grads).unwrap()).await,
                read(p.grad(&grads).unwrap()).await,
            )
        };
        let (image_grad, param_grad) = gradients([0, 0xff]).await;
        assert_eq!(&image_grad[..4], &[0.0; 4], "masked pixel");
        assert!(image_grad[4] > 0.0, "visible pixel");
        assert!(param_grad.iter().any(|g| *g != 0.0), "visible pixel trains");
        if params.len() == GRID_LEN {
            // The masked pixel sits on the grid's x = 0 nodes.
            assert_eq!(param_grad[3], 0.0);
        }
        // With both pixels masked nothing reaches the parameters.
        let (image_grad, param_grad) = gradients([0, 0]).await;
        assert!(image_grad.iter().chain(&param_grad).all(|g| *g == 0.0));
    }
}

/// From 4,096 rows the grid's row reduction needs more workgroups than one
/// dispatch dimension holds, and the capped PPISP dispatch strides many times.
#[wasm_bindgen_test(unsupported = tokio::test)]
async fn tall_images_reduce_every_row() {
    let inner: Device = brush_cube::test_helpers::test_device().await.into();
    let diff = inner.autodiff();
    let (h, w) = (4200, 5);
    let shape = [h, w, 3];
    let n = h * w * 3;
    let values: Vec<_> = (0..n).map(|i| 0.1 + (i * 29 % 61) as f32 / 80.0).collect();
    let seed: Vec<_> = (0..n)
        .map(|i| ((i * 13 % 17) as f32 - 8.0) / 16.0)
        .collect();
    let gradient = async |params: &[f32]| {
        let p = Tensor::from_floats(params, &diff).require_grad();
        let out = ops::correct(image(&values, shape, &diff), p.clone(), None);
        read(
            p.grad(&(out * image(&seed, shape, &diff)).sum().backward())
                .unwrap(),
        )
        .await
    };
    // With a zero grid, the offset gradients of all nodes sum to the upstream
    // image, and the last grid row collects it with its hat weight in y.
    let grid = gradient(&[0.0; GRID_LEN]).await;
    let (mut total, mut last_row, mut scale) = (0.0f64, 0.0f64, 0.0f64);
    for (i, pixel) in seed.as_chunks::<3>().0.iter().enumerate() {
        let y = (i / w) as f64 * (GRID_SIDE - 1) as f64 / (h - 1) as f64;
        total += f64::from(pixel[0]);
        last_row += f64::from(pixel[0]) * (y - (GRID_SIDE - 2) as f64).max(0.0);
        scale += f64::from(pixel[0].abs());
    }
    let offsets: Vec<_> = grid
        .as_chunks::<12>()
        .0
        .iter()
        .map(|c| f64::from(c[3]))
        .collect();
    let rows = |keep: fn(usize) -> bool| -> f64 {
        offsets
            .iter()
            .enumerate()
            .filter(|(i, _)| keep(i / GRID_SIDE % GRID_SIDE))
            .map(|(_, v)| v)
            .sum()
    };
    assert!((rows(|_| true) - total).abs() < 1e-4 * scale);
    assert!((rows(|y| y == GRID_SIDE - 1) - last_row).abs() < 1e-4 * scale);
    // At identity the PPISP output is gain times input.
    let isp = gradient(&pack(&[0.0; FRAME_LEN], &identity_camera())).await;
    let gain: f64 = values
        .iter()
        .zip(&seed)
        .map(|(a, b)| f64::from(*a) * f64::from(*b))
        .sum();
    assert!(
        (f64::from(isp[0]) - gain).abs() < 1e-4 * scale,
        "{} vs {gain}",
        isp[0]
    );
}

/// Real trainer steps on two photos of one grey splat, the first brighter
/// than the second. The loss falls and the splat brightens, and each mode
/// fits a brighter correction to the first view than to the second.
#[wasm_bindgen_test(unsupported = tokio::test)]
async fn trainer_fits_brighter_and_darker_views_apart() {
    use crate::{config::TrainConfig, train::SplatTrainer};
    use brush_dataset::scene::{LoadImage, Scene, SceneBatch, SceneView};
    use brush_render::{
        AlphaMode,
        bounding_box::BoundingBox,
        camera::Camera,
        gaussian_splats::{SplatRenderMode, Splats},
    };
    use burn::prelude::Module;
    use std::sync::Arc;

    let device: Device = brush_cube::test_helpers::test_device().await.into();
    let camera = Camera {
        fov_x: 1.0,
        fov_y: 1.0,
        center_uv: glam::Vec2::splat(0.5),
        ..Default::default()
    };
    let vfs = Arc::new(brush_vfs::BrushVfs::empty());
    let scene = Scene::new(
        ["bright.png", "dark.png"]
            .map(|name| SceneView {
                image: LoadImage::new(vfs.clone(), name.into(), None, 32, None, false),
                camera,
                camera_id: Some(7),
            })
            .into(),
    );
    let batches = [[250, 240, 230, 255], [150, 144, 138, 255]].map(|color| SceneBatch {
        img_packed: TensorData::new(vec![i32::from_le_bytes(color); 16 * 16], [16, 16]),
        has_alpha: false,
        alpha_mode: AlphaMode::Masked,
        camera,
    });
    for grid in [true, false] {
        let cfg = TrainConfig {
            bilateral_grid: grid,
            ppisp: !grid,
            total_train_iters: 200,
            mean_noise_weight: 0.0,
            background_noise_strength: 0.0,
            ..Default::default()
        };
        let mut appearance = Appearance::new(&cfg, &scene, 0).unwrap();
        // One mid-grey splat (zero SH coefficients) in front of the camera.
        let mut splats = Splats::from_raw(
            vec![0.0, 0.0, 2.0],
            vec![1.0, 0.0, 0.0, 0.0],
            vec![-1.4; 3],
            vec![0.0; 3],
            vec![1.5],
            SplatRenderMode::Default,
            &device,
        );
        let bounds = BoundingBox::from_min_max(glam::Vec3::splat(-1.0), glam::Vec3::splat(3.0));
        let mut trainer = SplatTrainer::new(&cfg, &device, bounds);
        let mut losses = [Vec::new(), Vec::new()];
        // Each view gets odd and even iterations, past the warmup.
        for iter in 20..100 {
            let view = (iter / 2 % 2) as usize;
            let (trained, stats) = trainer
                .step_with_appearance(
                    batches[view].clone(),
                    splats.train(),
                    &mut appearance,
                    view,
                    iter,
                )
                .await;
            assert_eq!(stats.num_visible, 1);
            losses[view].push(read(stats.loss).await[0]);
            splats = trained.valid();
        }
        appearance.flush().await;
        assert!(appearance.pending.is_empty());
        for losses in &losses {
            assert!(losses.iter().all(|l| l.is_finite()));
            assert!(losses[losses.len() - 1] < losses[0], "{losses:?}");
        }
        let colors = read(splats.sh_coeffs.val()).await;
        assert!(colors[..3].iter().all(|c| *c > 0.0), "{colors:?}");
        // How much each view's fitted correction brightens mid-grey.
        let lift = |view: usize| -> f32 {
            match &appearance.model {
                Model::Grid(grids) => grids
                    .value(view)
                    .as_chunks::<12>()
                    .0
                    .iter()
                    .map(|c| 0.5 * (c[0] + c[1] + c[2]) + c[3])
                    .sum(),
                Model::Isp(isp) => isp.frame(view)[EXPOSURE],
            }
        };
        assert!(lift(0).is_finite() && lift(1).is_finite());
        assert!(lift(0) > lift(1) + 1e-3, "{} vs {}", lift(0), lift(1));
    }
}

/// In masked mode the trainer corrects the whole composited render, as for
/// opaque input; only transparent input has its foreground corrected alone.
/// So a capture with alpha whose mask keeps every pixel trains like the same
/// capture without alpha, on a background the correction would change.
#[wasm_bindgen_test(unsupported = tokio::test)]
async fn masked_alpha_corrects_the_composited_render() {
    use crate::{config::TrainConfig, train::SplatTrainer};
    use brush_dataset::scene::{LoadImage, Scene, SceneBatch, SceneView};
    use brush_render::{
        AlphaMode,
        bounding_box::BoundingBox,
        camera::Camera,
        gaussian_splats::{SplatRenderMode, Splats},
    };
    use burn::prelude::Module;
    use std::sync::Arc;

    let device: Device = brush_cube::test_helpers::test_device().await.into();
    let camera = Camera {
        fov_x: 1.0,
        fov_y: 1.0,
        center_uv: glam::Vec2::splat(0.5),
        ..Default::default()
    };
    let vfs = Arc::new(brush_vfs::BrushVfs::empty());
    let scene = Scene::new(
        ["bright.png", "dark.png"]
            .map(|name| SceneView {
                image: LoadImage::new(vfs.clone(), name.into(), None, 32, None, false),
                camera,
                camera_id: Some(7),
            })
            .into(),
    );
    for grid in [true, false] {
        let cfg = TrainConfig {
            bilateral_grid: grid,
            ppisp: !grid,
            total_train_iters: 200,
            mean_noise_weight: 0.0,
            background_color: vec![0.6, 0.3, 0.1],
            background_noise_strength: 0.0,
            // SSIM's window reads past the border, where the loss kernel
            // composites the ground truth only for images with alpha.
            ssim_weight: 0.0,
            ..Default::default()
        };
        let mut losses = Vec::new();
        for has_alpha in [false, true] {
            let batches = [[250, 240, 230, 255], [150, 144, 138, 255]].map(|color| SceneBatch {
                img_packed: TensorData::new(vec![i32::from_le_bytes(color); 16 * 16], [16, 16]),
                has_alpha,
                alpha_mode: AlphaMode::Masked,
                camera,
            });
            let mut appearance = Appearance::new(&cfg, &scene, 0).unwrap();
            let mut splats = Splats::from_raw(
                vec![0.0, 0.0, 2.0],
                vec![1.0, 0.0, 0.0, 0.0],
                vec![-1.4; 3],
                vec![0.0; 3],
                vec![1.5],
                SplatRenderMode::Default,
                &device,
            );
            let bounds = BoundingBox::from_min_max(glam::Vec3::splat(-1.0), glam::Vec3::splat(3.0));
            let mut trainer = SplatTrainer::new(&cfg, &device, bounds);
            let mut run = Vec::new();
            for iter in 20..60 {
                let view = (iter / 2 % 2) as usize;
                let (trained, stats) = trainer
                    .step_with_appearance(
                        batches[view].clone(),
                        splats.train(),
                        &mut appearance,
                        view,
                        iter,
                    )
                    .await;
                run.push(read(stats.loss).await[0]);
                splats = trained.valid();
            }
            losses.push(run);
        }
        let worst = losses[0]
            .iter()
            .zip(&losses[1])
            .map(|(a, b)| (a - b).abs() / a.abs().max(1e-6))
            .fold(0.0f32, f32::max);
        // Identical runs differ by about 2e-7 (atomic accumulation order).
        // Correcting only the foreground in masked mode changes the losses
        // here by 2e-2 (PPISP) and 2e-1 (grid).
        assert!(
            worst < 1e-4,
            "grid {grid}: relative loss difference {worst:e}"
        );
    }
}

#[wasm_bindgen_test(unsupported = test)]
fn rescaled_views_keep_their_camera_group_and_their_own_parameters() {
    use crate::config::TrainConfig;
    use brush_dataset::scene::{LoadImage, Scene, SceneView};
    use brush_render::camera::Camera;
    use std::sync::Arc;
    let vfs = Arc::new(brush_vfs::BrushVfs::empty());
    let view = |path: &str, id| SceneView {
        image: LoadImage::new(vfs.clone(), path.into(), None, 100, None, false),
        camera: Camera::default(),
        camera_id: Some(id),
    };
    let train = Scene::new(vec![
        view("a/1.png", 7),
        view("b/1.png", 9),
        view("a/2.png", 7),
    ]);
    let mut cfg = TrainConfig::default();
    assert!(
        Appearance::new(&cfg, &train, 0).is_none(),
        "off has no model"
    );
    cfg.ppisp = true;
    // A LOD phase trains on rescaled images of the same views.
    let mut state = Appearance::new(&cfg, &train.clone().with_image_scale(0.5), 0).unwrap();
    let Model::Isp(isp) = &mut state.model else {
        panic!("expected PPISP")
    };
    assert_eq!(isp.groups, [0, 1, 0]);
    let mut frame = [0.0; FRAME_LEN];
    frame[0] = 1.0;
    let mut camera = [0.0; CAMERA_LEN];
    camera[VIGNETTING_LEN + CRF_GAMMA] = 0.5;
    for id in [1, 0] {
        isp.update(id, &frame, &camera, 0.05);
    }
    let expected: Vec<_> = (0..3)
        .map(|i| pack(isp.frame(i), isp.camera(isp.groups[i])))
        .collect();
    assert_ne!(expected[0], expected[1]);
    assert_ne!(expected[0], expected[2]);
    cfg.ppisp = false;
    cfg.bilateral_grid = true;
    let mut state = Appearance::new(&cfg, &train, 0).unwrap();
    let Model::Grid(grid) = &mut state.model else {
        panic!("expected bilateral grid")
    };
    let mut gradient = [0.0; GRID_LEN];
    for cell in gradient.as_chunks_mut::<12>().0 {
        cell[3] = 1.0;
    }
    grid.update(1, &gradient, 0.05);
    assert!((grid.value(1)[3] + 0.05).abs() < 1e-6);
    for index in [0, 2] {
        assert_eq!(grid.value(index), &[0.0; GRID_LEN]);
    }
}

#[test]
fn camera_group_prefers_source_id_and_includes_distortion() {
    use brush_render::camera::Camera;
    use brush_render::kernels::camera_model::{
        CameraModel, kannala_brandt_4::KannalaBrandt4Params,
    };
    let a = Camera::default();
    let mut b = a;
    b.position.x += 1.0;
    assert!(CameraKey::new(None, &a) == CameraKey::new(None, &b));
    assert!(CameraKey::new(Some(3), &a) != CameraKey::new(Some(9), &a));
    b.camera_model = CameraModel::KannalaBrandt4(KannalaBrandt4Params {
        k3: 0.03,
        ..Default::default()
    });
    let mut c = b;
    c.camera_model = CameraModel::KannalaBrandt4(KannalaBrandt4Params {
        k3: 0.04,
        ..Default::default()
    });
    assert!(CameraKey::new(None, &b) != CameraKey::new(None, &c));
    c.camera_model = CameraModel::KannalaBrandt4(KannalaBrandt4Params {
        k1: -0.0,
        k3: 0.03,
        ..Default::default()
    });
    assert!(CameraKey::new(None, &b) == CameraKey::new(None, &c));
    assert!(CameraKey::new(Some(3), &a) == CameraKey::new(Some(3), &b));
}

fn queue(state: &mut Appearance, view: usize, step: u32, grad: &[f32], device: &Device) {
    state.pending.push(Pending {
        view,
        step,
        anchor: false,
        gradient: Tensor::from_floats(grad, device),
    });
}

#[wasm_bindgen_test(unsupported = tokio::test)]
async fn queued_grid_gradients_reach_their_views_once() {
    let device: Device = brush_cube::test_helpers::test_device().await.into();
    let total = 30_000;
    let mut state = state(Model::Grid(Grids::new(8, total)), total);
    let value = |state: &Appearance, id| match &state.model {
        Model::Grid(grid) => *grid.value(id),
        Model::Isp(_) => unreachable!(),
    };
    let gradient = |seed: usize| -> [f32; GRID_LEN] {
        std::array::from_fn(|i| ((i * 13 + seed * 7) % 29) as f32 / 29.0 - 0.4)
    };
    // Another view does not wait for the readback. The same view does.
    queue(&mut state, 1, 1_000, &gradient(1), &device);
    state.before_view(0).await;
    assert_eq!(state.pending.len(), 1);
    assert_eq!(value(&state, 1), [0.0; GRID_LEN]);
    state.before_view(1).await;
    assert!(state.pending.is_empty());
    let mut reference = Grids::new(8, total);
    reference.update(1, &gradient(1), rate(1_000, total, true));
    assert_eq!(value(&state, 1), *reference.value(1));
    state.flush().await;
    assert_eq!(value(&state, 1), *reference.value(1));
    // A full group is read in one transfer and equals one update per view,
    // in order, including a view that repeats inside the group.
    for (step, view) in [(1_001, 2), (1_002, 3), (1_003, 2), (1_004, 5)] {
        queue(&mut state, view, step, &gradient(step as usize), &device);
        reference.update(view, &gradient(step as usize), rate(step, total, true));
    }
    state.before_view(7).await;
    assert!(state.pending.is_empty());
    for view in 0..8 {
        assert_eq!(value(&state, view), *reference.value(view));
    }
    // A non-finite gradient, or one too large to square, skips only its step.
    let mut nan = gradient(9);
    nan[3] = f32::NAN;
    let mut huge = gradient(9);
    huge[700] = 1e30;
    queue(&mut state, 1, 1_005, &nan, &device);
    queue(&mut state, 0, 1_006, &gradient(4), &device);
    queue(&mut state, 3, 1_007, &huge, &device);
    reference.update(0, &gradient(4), rate(1_006, total, true));
    state.flush().await;
    for view in 0..8 {
        assert_eq!(value(&state, view), *reference.value(view));
    }
}

#[wasm_bindgen_test(unsupported = tokio::test)]
async fn queued_ppisp_gradients_use_the_parameters_that_made_their_image() {
    let device: Device = brush_cube::test_helpers::test_device().await.into();
    let total = 30_000;
    let mut state = state(Model::Isp(Isp::new(vec![0, 0, 0], 1, total)), total);
    let gradient = |seed: usize| -> [f32; ISP_LEN] {
        std::array::from_fn(|i| ((i * 5 + seed) % 11) as f32 / 11.0 - 0.45)
    };
    let mut reference = Isp::new(vec![0, 0, 0], 1, total);
    // Both images were corrected with the same shared camera parameters,
    // so both pullbacks use them, before either update.
    let pulled: Vec<_> = [(0, 1), (1, 2)]
        .into_iter()
        .map(|(view, seed)| {
            unpack_gradient(reference.frame(view), reference.camera(0), &gradient(seed))
        })
        .collect();
    for (view, (frame, camera)) in pulled.iter().enumerate() {
        reference.update(view, frame, camera, rate(600 + view as u32, total, false));
    }
    queue(&mut state, 0, 600, &gradient(1), &device);
    state.before_view(2).await;
    assert_eq!(state.pending.len(), 1);
    queue(&mut state, 1, 601, &gradient(2), &device);
    state.before_view(2).await;
    assert!(state.pending.is_empty());
    // An invalid gradient leaves the frame and the shared camera untouched.
    let mut invalid = gradient(3);
    invalid[1] = f32::INFINITY;
    queue(&mut state, 2, 602, &invalid, &device);
    state.flush().await;
    let Model::Isp(isp) = &state.model else {
        unreachable!()
    };
    for view in 0..3 {
        assert_eq!(isp.frame(view), reference.frame(view));
    }
    assert_eq!(isp.camera(0), reference.camera(0));
    assert!(isp.frame(0)[0] != 0.0 && isp.camera(0)[2] != 0.0);
}

#[wasm_bindgen_test(unsupported = tokio::test)]
async fn near_neutral_ppisp_frames_alternate_with_vignetting_only() {
    let device: Device = brush_cube::test_helpers::test_device().await.into();
    let device = device.autodiff();
    // A fitted camera (vignetting and tone curve) and a slightly bright frame.
    let fitted = |rate: f32, total: u32| {
        let mut isp = Isp::new(vec![0], 1, total);
        let mut frame = [0.0; FRAME_LEN];
        frame[0] = -1.0;
        let mut camera = [0.0; CAMERA_LEN];
        camera[2] = 1.0;
        camera[VIGNETTING_LEN + CRF_GAMMA] = 1.0;
        isp.update(0, &frame, &camera, rate);
        isp
    };
    for (total, step, anchored) in [
        (30_000, 998, false),
        (30_000, 1_000, true),
        (30_000, 1_001, false),
        (30_000, 30_000, true),
        (90, 8, false),
        (90, 10, true),
    ] {
        let isp = fitted(0.05, total);
        let (frame, camera) = (*isp.frame(0), *isp.camera(0));
        assert!(
            frame[0] > 0.0
                && camera[2] < 0.0
                && camera[VIGNETTING_LEN + CRF_GAMMA]
                    != identity_camera()[VIGNETTING_LEN + CRF_GAMMA]
        );
        let near = state(Model::Isp(isp), total);
        let active = near.active(0, step, &device);
        assert_eq!(active.anchor, anchored);
        // An anchor step keeps the camera's vignetting and nothing else.
        let expected = if anchored {
            pack_vignetting(&camera)
        } else {
            pack(&frame, &camera)
        };
        assert_eq!(read(active.params.inner()).await, expected);
        // A frame that is half a stop off always trains through its full correction.
        let far = state(Model::Isp(fitted(0.5, total)), total);
        assert!(!far.active(0, step, &device).anchor);
        let grid = state(Model::Grid(Grids::new(1, total)), total);
        assert!(!grid.active(0, step, &device).anchor);
    }
}

/// The gradient of an anchor step reaches the camera's vignetting and
/// nothing else, whatever the kernel reports for the neutral stages.
#[wasm_bindgen_test(unsupported = tokio::test)]
async fn anchor_steps_train_only_the_vignetting() {
    let device: Device = brush_cube::test_helpers::test_device().await.into();
    let total = 30_000;
    let mut state = state(Model::Isp(Isp::new(vec![0, 0], 1, total)), total);
    let gradient: [f32; ISP_LEN] = std::array::from_fn(|i| (i % 7) as f32 / 7.0 - 0.4);
    state.pending.push(Pending {
        view: 0,
        step: 2_000,
        anchor: true,
        gradient: Tensor::from_floats(gradient.as_slice(), &device),
    });
    state.flush().await;
    let mut reference = Isp::new(vec![0, 0], 1, total);
    let mut camera = [0.0; CAMERA_LEN];
    camera[..VIGNETTING_LEN].copy_from_slice(&gradient[VIGNETTING..CRF]);
    reference.update(0, &[0.0; FRAME_LEN], &camera, rate(2_000, total, false));
    let Model::Isp(isp) = &state.model else {
        unreachable!()
    };
    assert_eq!(isp.camera(0), reference.camera(0));
    assert_eq!(
        isp.camera(0)[VIGNETTING_LEN..],
        identity_camera()[VIGNETTING_LEN..]
    );
    assert_eq!(isp.frame(0), &[0.0; FRAME_LEN]);
    assert!(isp.camera(0)[..VIGNETTING_LEN].iter().any(|v| *v != 0.0));
}

/// A resumed run fits its corrections again from identity, so the schedule
/// and PPISP's warmup before anchoring cover the remaining iterations.
#[wasm_bindgen_test(unsupported = tokio::test)]
async fn a_resumed_run_schedules_over_the_remaining_steps() {
    use crate::config::TrainConfig;
    use brush_dataset::scene::{LoadImage, Scene, SceneView};
    use std::sync::Arc;
    let device: Device = brush_cube::test_helpers::test_device().await.into();
    let device = device.autodiff();
    let vfs = Arc::new(brush_vfs::BrushVfs::empty());
    let train = Scene::new(vec![SceneView {
        image: LoadImage::new(vfs, "a.png".into(), None, 100, None, false),
        camera: Default::default(),
        camera_id: None,
    }]);
    let cfg = TrainConfig {
        ppisp: true,
        total_train_iters: 30_000,
        ..Default::default()
    };
    let resumed = Appearance::new(&cfg, &train, 15_000).unwrap();
    assert_eq!((resumed.start, resumed.total), (15_000, 15_000));
    assert!(!resumed.active(0, 15_998, &device).anchor);
    let active = resumed.active(0, 16_000, &device);
    assert!(active.anchor);
    assert_eq!(active.step, 1_000);
    let rate_at =
        |state: &Appearance, step: u32| rate(step.saturating_sub(state.start), state.total, false);
    let last = rate(29_999, 30_000, false);
    // The resumed schedule warms up, peaks and ends at the final rate.
    assert_eq!(rate_at(&resumed, 15_000), last);
    assert_eq!(rate_at(&resumed, 15_500), rate(500, 30_000, false));
    assert!((rate_at(&resumed, 29_999) / last - 1.0).abs() < 1e-5);
    // A short remainder is a short schedule with the same peak.
    let short = Appearance::new(&cfg, &train, 29_000).unwrap();
    assert_eq!((short.start, short.total), (29_000, 1_000));
    assert_eq!(rate_at(&short, 29_099), rate(500, 30_000, false));
    // With one iteration left, it and the LOD phases after it are at the
    // final rate, as for a run resumed past its schedule (in a LOD phase).
    for start in [29_999, 30_000, 31_000] {
        let late = Appearance::new(&cfg, &train, start).unwrap();
        for step in [start, start + 1, 40_000] {
            assert_eq!(rate_at(&late, step), last, "{start} {step}");
        }
    }
    let late = Appearance::new(&cfg, &train, 30_000).unwrap();
    assert_eq!((late.start, late.total), (0, 30_000));
}
