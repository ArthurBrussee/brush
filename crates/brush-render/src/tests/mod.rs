use crate::camera::{focal_to_fov, fov_to_focal};
use crate::kernels::camera_model::CameraModel;
use crate::kernels::camera_model::kannala_brandt_4::KannalaBrandt4Params;
use crate::kernels::camera_model::radial_tangential_8::RadialTangential8Params;
use crate::kernels::camera_model::thin_prism_fisheye::ThinPrismFisheyeParams;
use crate::{
    TextureMode,
    camera::Camera,
    gaussian_splats::{SplatRenderMode, Splats, render_splats},
};
use assert_approx_eq::assert_approx_eq;
use burn::tensor::{Distribution, Tensor};
use glam::Vec3;
use wasm_bindgen_test::wasm_bindgen_test;

mod thin_prism_fisheye;
mod tile_intersect;

#[cfg(target_family = "wasm")]
wasm_bindgen_test::wasm_bindgen_test_configure!(run_in_browser);

#[wasm_bindgen_test(unsupported = tokio::test)]
async fn renders_at_all() {
    // Splats sit at the camera origin so they're culled by the near plane.
    // With a black background that means every pixel must read back as zero.
    let cam = Camera::new(
        glam::vec3(0.0, 0.0, 0.0),
        glam::Quat::IDENTITY,
        0.5,
        0.5,
        glam::vec2(0.5, 0.5),
        CameraModel::Pinhole,
    );
    let img_size = glam::uvec2(32, 32);
    let device: burn::tensor::Device = brush_cube::test_helpers::test_device().await.into();
    let num_points = 8;
    let means = Tensor::<2>::zeros([num_points, 3], &device);
    let log_scales = Tensor::<2>::ones([num_points, 3], &device) * 2.0;
    let quats: Tensor<2> = Tensor::<1>::from_floats(glam::Quat::IDENTITY.to_array(), &device)
        .unsqueeze_dim(0)
        .repeat_dim(0, num_points);
    let sh_coeffs = Tensor::<3>::ones([num_points, 1, 3], &device);
    let raw_opacity = Tensor::<1>::zeros([num_points], &device);

    let splats = Splats::from_tensor_data(
        means,
        quats,
        log_scales,
        sh_coeffs,
        raw_opacity,
        SplatRenderMode::Default,
    );
    let (output, _render_aux) =
        render_splats(splats, &cam, img_size, Vec3::ZERO, None, TextureMode::Float).await;

    let rgb = output.clone().slice([0..32, 0..32, 0..3]);
    let alpha = output.slice([0..32, 0..32, 3..4]);
    let rgb_mean = rgb
        .mean()
        .to_data_async()
        .await
        .expect("readback")
        .as_slice::<f32>()
        .expect("Wrong type")[0];
    let alpha_mean = alpha
        .mean()
        .to_data_async()
        .await
        .expect("readback")
        .as_slice::<f32>()
        .expect("Wrong type")[0];
    assert_approx_eq!(rgb_mean, 0.0, 1e-5);
    assert_approx_eq!(alpha_mean, 0.0);
}

#[wasm_bindgen_test(unsupported = tokio::test)]
async fn renders_many_splats() {
    // Test rendering with a ton of gaussians to verify 2D dispatch works correctly.
    // This exceeds the 1D 65535 * 256 = 16.7M limit.
    let num_splats = 30_000_000;
    let cam = Camera::new(
        glam::vec3(0.0, 0.0, -5.0),
        glam::Quat::IDENTITY,
        0.5,
        0.5,
        glam::vec2(0.5, 0.5),
        CameraModel::Pinhole,
    );
    let img_size = glam::uvec2(64, 64);
    let device: burn::tensor::Device = brush_cube::test_helpers::test_device().await.into();

    // Create random gaussians spread in front of the camera
    let means = Tensor::<2>::random([num_splats, 3], Distribution::Uniform(-2.0, 2.0), &device);
    // Small scales so they don't cover everything
    let log_scales =
        Tensor::<2>::random([num_splats, 3], Distribution::Uniform(-4.0, -2.0), &device);
    // Random rotations (will be normalized)
    let quats = Tensor::<2>::random([num_splats, 4], Distribution::Uniform(-1.0, 1.0), &device);
    // Simple SH coefficients (just base color)
    let sh_coeffs =
        Tensor::<3>::random([num_splats, 1, 3], Distribution::Uniform(0.0, 1.0), &device);
    // Some visible, some not
    let raw_opacity = Tensor::<1>::random([num_splats], Distribution::Uniform(-2.0, 2.0), &device);

    let splats = Splats::from_tensor_data(
        means,
        quats,
        log_scales,
        sh_coeffs,
        raw_opacity,
        SplatRenderMode::Default,
    );
    let (output, aux) =
        render_splats(splats, &cam, img_size, Vec3::ZERO, None, TextureMode::Float).await;

    assert!(
        aux.num_visible > 0,
        "30M splats in front of camera, none survived projection"
    );
    let pixels = read_finite(output).await;
    let any_nonbg = pixels.as_chunks::<4>().0.iter().any(|c| c[3] > 1e-3);
    assert!(any_nonbg, "30M splats rendered to an entirely empty image");
}

// ---------- Shared helpers for the stress / invariance tests ----------

// Pull pixels off device and assert no NaNs/infs.
async fn read_finite(output: Tensor<3>) -> Vec<f32> {
    let data = output
        .to_data_async()
        .await
        .expect("readback")
        .try_to_vec::<f32>()
        .expect("data vec");
    assert!(data.iter().all(|v| v.is_finite()), "NaNs or infs in output");
    data
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "shape mismatch");
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[derive(Clone)]
struct Scene {
    means: Vec<[f32; 3]>,
    quats: Vec<[f32; 4]>,
    log_scales: Vec<[f32; 3]>,
    sh_dc: Vec<[f32; 3]>,
    raw_opacity: Vec<f32>,
}

impl Scene {
    fn len(&self) -> usize {
        self.means.len()
    }

    fn push(&mut self, other: &Self) {
        self.means.extend_from_slice(&other.means);
        self.quats.extend_from_slice(&other.quats);
        self.log_scales.extend_from_slice(&other.log_scales);
        self.sh_dc.extend_from_slice(&other.sh_dc);
        self.raw_opacity.extend_from_slice(&other.raw_opacity);
    }
}

// Deterministic pseudo-random generator so tests are reproducible.
fn rng_scene(
    num_splats: usize,
    mean_range: f32,
    log_scale_range: (f32, f32),
    opacity_range: (f32, f32),
    seed: u64,
) -> Scene {
    use std::num::Wrapping;
    // SplitMix64 — tiny, no deps, deterministic.
    let mut state = Wrapping(seed);
    let mut next = || {
        state += Wrapping(0x9E3779B97F4A7C15u64);
        let mut z = state.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^= z >> 31;
        (z as f64 / u64::MAX as f64) as f32
    };
    let mut uniform = |lo: f32, hi: f32| lo + next() * (hi - lo);

    let mut means = Vec::with_capacity(num_splats);
    let mut quats = Vec::with_capacity(num_splats);
    let mut log_scales = Vec::with_capacity(num_splats);
    let mut sh_dc = Vec::with_capacity(num_splats);
    let mut raw_opacity = Vec::with_capacity(num_splats);
    for _ in 0..num_splats {
        means.push([
            uniform(-mean_range, mean_range),
            uniform(-mean_range, mean_range),
            uniform(-mean_range, mean_range),
        ]);
        // Non-normalized, will be normalized in-shader.
        let q = [
            uniform(-1.0, 1.0),
            uniform(-1.0, 1.0),
            uniform(-1.0, 1.0),
            uniform(-1.0, 1.0),
        ];
        quats.push(q);
        log_scales.push([
            uniform(log_scale_range.0, log_scale_range.1),
            uniform(log_scale_range.0, log_scale_range.1),
            uniform(log_scale_range.0, log_scale_range.1),
        ]);
        sh_dc.push([uniform(0.0, 1.0), uniform(0.0, 1.0), uniform(0.0, 1.0)]);
        raw_opacity.push(uniform(opacity_range.0, opacity_range.1));
    }
    Scene {
        means,
        quats,
        log_scales,
        sh_dc,
        raw_opacity,
    }
}

fn scene_to_splats(scene: &Scene, device: &burn::tensor::Device) -> Splats {
    let n = scene.len();
    let means = Tensor::<1>::from_floats(
        scene
            .means
            .iter()
            .flatten()
            .copied()
            .collect::<Vec<_>>()
            .as_slice(),
        device,
    )
    .reshape([n, 3]);
    let quats = Tensor::<1>::from_floats(
        scene
            .quats
            .iter()
            .flatten()
            .copied()
            .collect::<Vec<_>>()
            .as_slice(),
        device,
    )
    .reshape([n, 4]);
    let log_scales = Tensor::<1>::from_floats(
        scene
            .log_scales
            .iter()
            .flatten()
            .copied()
            .collect::<Vec<_>>()
            .as_slice(),
        device,
    )
    .reshape([n, 3]);
    let sh = Tensor::<1>::from_floats(
        scene
            .sh_dc
            .iter()
            .flatten()
            .copied()
            .collect::<Vec<_>>()
            .as_slice(),
        device,
    )
    .reshape([n, 1, 3]);
    let opac = Tensor::<1>::from_floats(scene.raw_opacity.as_slice(), device);
    Splats::from_tensor_data(means, quats, log_scales, sh, opac, SplatRenderMode::Default)
}

async fn render_scene(
    scene: &Scene,
    cam: &Camera,
    img_size: glam::UVec2,
    device: &burn::tensor::Device,
) -> Vec<f32> {
    let splats = scene_to_splats(scene, device);
    let (output, _aux) =
        render_splats(splats, cam, img_size, Vec3::ZERO, None, TextureMode::Float).await;
    read_finite(output).await
}

/// The viewer offset must match materializing adjusted log-scales, including
/// the floor's opacity compensation and all public projection auxiliaries.
#[wasm_bindgen_test(unsupported = tokio::test)]
async fn viewer_scale_matches_materialized_transforms() {
    let device: burn::tensor::Device = brush_cube::test_helpers::test_device().await.into();
    let cam = Camera::new(
        Vec3::ZERO,
        glam::Quat::IDENTITY,
        0.5,
        0.5,
        glam::vec2(0.5, 0.5),
        CameraModel::Pinhole,
    );
    // Distinct depths avoid atomic presort ties. Include a culled global ID
    // and visible IDs > 0, exercising the forward inverse-map placeholder.
    let scene = Scene {
        means: vec![[0.0, 0.0, -1.0], [-0.1, 0.0, 3.0], [0.1, 0.0, 4.0]],
        quats: vec![glam::Quat::IDENTITY.to_array(); 3],
        log_scales: vec![[-3.0, -2.5, -2.0]; 3],
        sh_dc: vec![[0.5, 0.2, 0.1]; 3],
        raw_opacity: vec![2.0; 3],
    };
    for mip in [false, true] {
        for floor in [false, true] {
            let mut splats = scene_to_splats(&scene, &device);
            splats.render_mip = mip;
            if floor {
                splats = splats.with_min_scale(Tensor::from_floats([0.1, 0.1, 0.1], &device));
            }
            for scale in [None, Some(1.0f32), Some(0.5), Some(2.0)] {
                let mut materialized = splats.clone();
                if let Some(scale) = scale {
                    let transforms = materialized.transforms.val();
                    let adjusted = transforms.clone().slice([0..3, 7..10]) + scale.ln();
                    materialized.transforms = burn::module::Param::from_tensor(
                        transforms.slice_assign([0..3, 7..10], adjusted),
                    );
                }
                for texture_mode in [TextureMode::Float, TextureMode::Packed] {
                    let (actual, aux) = render_splats(
                        splats.clone(),
                        &cam,
                        glam::uvec2(32, 32),
                        Vec3::ZERO,
                        scale,
                        texture_mode,
                    )
                    .await;
                    let (expected, expected_aux) = render_splats(
                        materialized.clone(),
                        &cam,
                        glam::uvec2(32, 32),
                        Vec3::ZERO,
                        None,
                        texture_mode,
                    )
                    .await;
                    // Packed pixels can have NaN bit patterns when viewed as f32.
                    let actual = actual
                        .into_data_async()
                        .await
                        .unwrap()
                        .try_to_vec::<f32>()
                        .unwrap();
                    let expected = expected
                        .into_data_async()
                        .await
                        .unwrap()
                        .try_to_vec::<f32>()
                        .unwrap();
                    assert_eq!(
                        actual.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    );
                    assert_eq!(aux.num_visible, 2);
                    assert_eq!(aux.num_visible, expected_aux.num_visible);
                    assert_eq!(aux.num_intersections, expected_aux.num_intersections);
                    for (actual, expected) in [
                        (aux.max_radius, expected_aux.max_radius),
                        (aux.opacities, expected_aux.opacities),
                    ] {
                        assert_eq!(
                            actual.into_data_async().await.unwrap(),
                            expected.into_data_async().await.unwrap()
                        );
                    }
                    assert_eq!(
                        aux.tile_offsets.into_data_async().await.unwrap(),
                        expected_aux.tile_offsets.into_data_async().await.unwrap()
                    );
                }
            }
        }
    }
}

// Same scene rendered twice must produce bit-identical output.
#[wasm_bindgen_test(unsupported = tokio::test)]
async fn render_is_deterministic_on_large_splats() {
    let cam = Camera::new(
        glam::vec3(0.0, 0.0, -5.0),
        glam::Quat::IDENTITY,
        0.5,
        0.5,
        glam::vec2(0.5, 0.5),
        CameraModel::Pinhole,
    );
    let img_size = glam::uvec2(256, 256);
    let device: burn::tensor::Device = brush_cube::test_helpers::test_device().await.into();

    let scene = rng_scene(20_000, 2.0, (0.5, 3.0), (-1.0, 2.0), 0xA11CE);

    let a = render_scene(&scene, &cam, img_size, &device).await;
    let b = render_scene(&scene, &cam, img_size, &device).await;

    let diff = max_abs_diff(&a, &b);
    assert_eq!(
        diff, 0.0,
        "render is nondeterministic across runs (max diff {diff})",
    );
}

// Appending culled splats (off-screen / behind camera / near-zero opacity)
// must leave the render bit-identical.
#[wasm_bindgen_test(unsupported = tokio::test)]
async fn hidden_splats_do_not_perturb_render() {
    let cam = Camera::new(
        glam::vec3(0.0, 0.0, -5.0),
        glam::Quat::IDENTITY,
        0.5,
        0.5,
        glam::vec2(0.5, 0.5),
        CameraModel::Pinhole,
    );
    let img_size = glam::uvec2(256, 256);
    let device: burn::tensor::Device = brush_cube::test_helpers::test_device().await.into();

    let visible = rng_scene(5_000, 1.5, (0.0, 2.5), (0.0, 3.0), 0xBEEF);

    // Culled batch: mix of (a) opacity way below 1/255, (b) behind camera, and
    // (c) astronomically far off-screen. All must be rejected by project_forward.
    let mut hidden = rng_scene(20_000, 1.0, (-1.0, 1.0), (-20.0, -20.0), 0xDEAD);
    for (i, m) in hidden.means.iter_mut().enumerate() {
        match i % 3 {
            0 => { /* opacity already -20 → culled */ }
            1 => {
                *m = [0.0, 0.0, 1000.0]; // behind camera after viewmat
            }
            _ => {
                *m = [1e6, 1e6, 10.0]; // way off-screen
            }
        }
    }

    let mut combined = visible.clone();
    combined.push(&hidden);

    let visible_only = render_scene(&visible, &cam, img_size, &device).await;
    let with_hidden = render_scene(&combined, &cam, img_size, &device).await;

    let diff = max_abs_diff(&visible_only, &with_hidden);
    assert!(
        diff < 1e-5,
        "hidden splats changed the render (max diff {diff})",
    );
}

// Prepending culled splats shifts every real splat's global_gid; any
// bug in the global→compact gather step would show up as a perturbation.
#[wasm_bindgen_test(unsupported = tokio::test)]
async fn culled_prefix_does_not_perturb_render() {
    let cam = Camera::new(
        glam::vec3(0.0, 0.0, -5.0),
        glam::Quat::IDENTITY,
        0.5,
        0.5,
        glam::vec2(0.5, 0.5),
        CameraModel::Pinhole,
    );
    let img_size = glam::uvec2(256, 256);
    let device: burn::tensor::Device = brush_cube::test_helpers::test_device().await.into();

    let visible = rng_scene(4_000, 1.5, (0.0, 2.5), (0.0, 3.0), 0xC0FFEE);

    // Culled prefix: opacity well below threshold (-20 → sigmoid ≈ 0).
    let prefix = rng_scene(50_000, 1.0, (-1.0, 1.0), (-20.0, -20.0), 0xF00D);

    let mut combined = prefix.clone();
    combined.push(&visible);

    let visible_only = render_scene(&visible, &cam, img_size, &device).await;
    let with_prefix = render_scene(&combined, &cam, img_size, &device).await;

    let diff = max_abs_diff(&visible_only, &with_prefix);
    assert!(
        diff < 1e-5,
        "culled prefix changed the render (max diff {diff})",
    );
}

// 120k fullscreen-sized splats stress the intersection buffer. Checks
// determinism (even after an unrelated render in between) plus "no dropped
// tiles": every tile must receive contributions.
#[wasm_bindgen_test(unsupported = tokio::test)]
async fn mega_stress_fullscreen_splats() {
    let cam = Camera::new(
        glam::vec3(0.0, 0.0, -5.0),
        glam::Quat::IDENTITY,
        0.5,
        0.5,
        glam::vec2(0.5, 0.5),
        CameraModel::Pinhole,
    );
    let img_size = glam::uvec2(512, 512);
    let device: burn::tensor::Device = brush_cube::test_helpers::test_device().await.into();

    // Force every splat to be huge: exp(3.5) ≈ 33 world units, at distance 5
    // with our focal this projects to a footprint larger than the image. Every
    // visible splat should end up hitting every tile.
    let scene = rng_scene(120_000, 0.1, (3.5, 4.0), (-3.0, -1.5), 0x5EED);
    // The same scene with every depth made unique.
    let mut untied = scene.clone();
    let n = untied.len();
    for (i, mean) in untied.means.iter_mut().enumerate() {
        // Scatter the indices so depth order is unrelated to splat order.
        mean[2] = -0.1 + 0.2 * ((i * 7919) % n) as f32 / n as f32;
    }

    // Render a small unrelated scene in between to shake any cached buffer
    // state on the device.
    let filler = rng_scene(100, 0.5, (-1.0, 0.5), (0.0, 1.0), 0xFACE);

    let a = render_scene(&scene, &cam, img_size, &device).await;
    let untied_a = render_scene(&untied, &cam, img_size, &device).await;
    let _ = render_scene(&filler, &cam, img_size, &device).await;
    let b = render_scene(&scene, &cam, img_size, &device).await;
    let untied_b = render_scene(&untied, &cam, img_size, &device).await;

    // Without depth ties the render is exactly reproducible.
    let diff = max_abs_diff(&untied_a, &untied_b);
    assert!(
        diff == 0.0,
        "mega stress render without depth ties is nondeterministic (max diff {diff})"
    );

    let diff = max_abs_diff(&a, &b);
    // With ties it is not bit-exact by design: project_forward uses
    // atomicAdd(&num_visible) to reserve compact-order slots, so tied depths
    // (plentiful with 120k splats packed into a narrow z-range) can land in
    // different presort positions run-to-run. Fixing this deterministically
    // (prefix-sum compaction or a 64-bit tie-broken depth sort) costs ~3-5%
    // on real workloads, so we tolerate a small blend-order delta instead.
    // A swap near the front of a pixel's list moves it by a few 1e-4.
    assert!(
        diff < 2e-3,
        "mega stress render is nondeterministic beyond tie-break tolerance (max diff {diff})"
    );

    // Per-tile alpha: no dropped tile. Image is [h, w, 4].
    let w = img_size.x as usize;
    let h = img_size.y as usize;
    let tile = 16usize;
    for ty in 0..(h / tile) {
        for tx in 0..(w / tile) {
            let mut sum = 0.0f32;
            for y in 0..tile {
                for x in 0..tile {
                    let pix = (ty * tile + y) * w + (tx * tile + x);
                    sum += a[pix * 4 + 3];
                }
            }
            assert!(
                sum > 1e-3,
                "dropped tile at ({tx},{ty}) in mega stress — alpha sum {sum}",
            );
        }
    }
}

#[wasm_bindgen_test(unsupported = tokio::test)]
async fn renders_large_rotated_splats() {
    let cam = Camera::new(
        glam::vec3(0.0, 0.0, -5.0),
        glam::Quat::IDENTITY,
        0.5,
        0.5,
        glam::vec2(0.5, 0.5),
        CameraModel::Pinhole,
    );
    let img_size = glam::uvec2(256, 256);
    let device: burn::tensor::Device = brush_cube::test_helpers::test_device().await.into();

    // Big anisotropic splats stacked at origin — every splat covers the
    // whole image. If PF and MG disagree on tile count for even one splat,
    // other splats' intersection records get clobbered.
    let num_splats = 2048;
    let means = Tensor::<2>::zeros([num_splats, 3], &device);
    let log_scales = Tensor::<2>::random([num_splats, 3], Distribution::Uniform(1.0, 3.0), &device);
    let quats = Tensor::<2>::random([num_splats, 4], Distribution::Uniform(-1.0, 1.0), &device);
    let sh_coeffs = Tensor::<3>::ones([num_splats, 1, 3], &device) * 0.5;
    // Low per-splat opacity so T doesn't hit the early-out for many splats.
    let raw_opacity = Tensor::<1>::ones([num_splats], &device) * -4.0;

    let splats = Splats::from_tensor_data(
        means,
        quats,
        log_scales,
        sh_coeffs,
        raw_opacity,
        SplatRenderMode::Default,
    );
    let (output, _aux) =
        render_splats(splats, &cam, img_size, Vec3::ZERO, None, TextureMode::Float).await;

    // Every tile must have nonzero alpha — a dropped tile shows up as all zeros.
    let alpha = output
        .slice([0..img_size.y as usize, 0..img_size.x as usize, 3..4])
        .to_data_async()
        .await
        .expect("readback alpha")
        .try_to_vec::<f32>()
        .expect("alpha vec");

    let tile = 16usize;
    let w = img_size.x as usize;
    let h = img_size.y as usize;
    for ty in 0..(h / tile) {
        for tx in 0..(w / tile) {
            let mut sum = 0.0f32;
            for y in 0..tile {
                for x in 0..tile {
                    sum += alpha[(ty * tile + y) * w + (tx * tile + x)];
                }
            }
            let mean = sum / ((tile * tile) as f32);
            assert!(
                mean > 1e-3,
                "tile ({tx},{ty}) has mean alpha {mean} — looks like a dropped tile",
            );
        }
    }
}

// Overlapping anisotropic splats — worst-case per-splat tile coverage.
#[wasm_bindgen_test(unsupported = tokio::test)]
async fn renders_many_large_splats_stress() {
    let cam = Camera::new(
        glam::vec3(0.0, 0.0, -5.0),
        glam::Quat::IDENTITY,
        0.5,
        0.5,
        glam::vec2(0.5, 0.5),
        CameraModel::Pinhole,
    );
    let img_size = glam::uvec2(128, 128);
    let device: burn::tensor::Device = brush_cube::test_helpers::test_device().await.into();

    let num_splats = 200_000;
    let means = Tensor::<2>::random([num_splats, 3], Distribution::Uniform(-0.5, 0.5), &device);
    let log_scales =
        Tensor::<2>::random([num_splats, 3], Distribution::Uniform(-1.0, 2.5), &device);
    let quats = Tensor::<2>::random([num_splats, 4], Distribution::Uniform(-1.0, 1.0), &device);
    let sh_coeffs =
        Tensor::<3>::random([num_splats, 1, 3], Distribution::Uniform(0.0, 1.0), &device);
    let raw_opacity = Tensor::<1>::random([num_splats], Distribution::Uniform(-2.0, 2.0), &device);

    let splats = Splats::from_tensor_data(
        means,
        quats,
        log_scales,
        sh_coeffs,
        raw_opacity,
        SplatRenderMode::Default,
    );
    let (output, _aux) =
        render_splats(splats, &cam, img_size, Vec3::ZERO, None, TextureMode::Float).await;

    // Sanity: no NaNs, alpha everywhere.
    let data = output
        .to_data_async()
        .await
        .expect("readback")
        .try_to_vec::<f32>()
        .expect("data vec");
    assert!(data.iter().all(|v| v.is_finite()), "NaNs in output");

    let alpha: Vec<f32> = data
        .chunks(4)
        .map(|chunk| *chunk.last().expect("alpha"))
        .collect();
    let tile = 16usize;
    let w = img_size.x as usize;
    let h = img_size.y as usize;
    let mut dropped_tiles = 0usize;
    for ty in 0..(h / tile) {
        for tx in 0..(w / tile) {
            let mut sum = 0.0f32;
            for y in 0..tile {
                for x in 0..tile {
                    sum += alpha[(ty * tile + y) * w + (tx * tile + x)];
                }
            }
            if sum < 1e-4 {
                dropped_tiles += 1;
            }
        }
    }
    // With 200k splats everywhere, every tile should have contributions.
    assert_eq!(dropped_tiles, 0, "detected dropped tiles in stress render");
}

#[allow(clippy::should_panic_without_expect)]
#[wasm_bindgen_test(unsupported = tokio::test)]
#[should_panic]
async fn render_panics_loudly_on_nan_positions() {
    let cam = Camera::new(
        glam::vec3(0.0, 0.0, -3.0),
        glam::Quat::IDENTITY,
        0.5,
        0.5,
        glam::vec2(0.5, 0.5),
        CameraModel::Pinhole,
    );
    let img_size = glam::uvec2(32, 32);
    let device: burn::tensor::Device = brush_cube::test_helpers::test_device().await.into();
    let n = 16;

    let mut means_vec = vec![0.0f32; n * 3];
    means_vec[3] = f32::NAN; // one NaN position
    let means = Tensor::<1>::from_floats(means_vec.as_slice(), &device).reshape([n, 3]);
    let quats: Tensor<2> = Tensor::<1>::from_floats([1.0, 0.0, 0.0, 0.0], &device)
        .unsqueeze_dim(0)
        .repeat_dim(0, n);
    let log_scales = Tensor::<2>::zeros([n, 3], &device);
    let sh_coeffs = Tensor::<3>::ones([n, 1, 3], &device);
    let raw_opacity = Tensor::<1>::zeros([n], &device);
    let splats = Splats::from_tensor_data(
        means,
        quats,
        log_scales,
        sh_coeffs,
        raw_opacity,
        SplatRenderMode::Default,
    );
    let _ = render_splats(splats, &cam, img_size, Vec3::ZERO, None, TextureMode::Float).await;
}

// Zero-splat Splats must not crash and must render every pixel as the
// background color. Reading pixels back forces fusion to flush, which is
// what catches bugs in the empty-tensor code paths.
#[wasm_bindgen_test(unsupported = tokio::test)]
#[ignore = "Needs CubeCL patch for 0 sized dispatch."]
async fn zero_splats_renders_background() {
    let cam = Camera::new(
        glam::vec3(0.0, 0.0, -3.0),
        glam::Quat::IDENTITY,
        0.5,
        0.5,
        glam::vec2(0.5, 0.5),
        CameraModel::Pinhole,
    );
    let img_size = glam::uvec2(32, 32);
    let device: burn::tensor::Device = brush_cube::test_helpers::test_device().await.into();

    let splats = Splats::from_tensor_data(
        Tensor::<2>::zeros([0, 3], &device),
        Tensor::<2>::zeros([0, 4], &device),
        Tensor::<2>::zeros([0, 3], &device),
        Tensor::<3>::zeros([0, 1, 3], &device),
        Tensor::<1>::zeros([0], &device),
        SplatRenderMode::Default,
    );
    assert_eq!(splats.num_splats(), 0);

    let bg = glam::vec3(0.7, 0.3, 0.1);
    let (output, _aux) = render_splats(splats, &cam, img_size, bg, None, TextureMode::Float).await;
    let pixels = output
        .to_data_async()
        .await
        .expect("readback")
        .try_to_vec::<f32>()
        .expect("data vec");
    let n_pixels = (img_size.x * img_size.y) as usize;
    assert_eq!(pixels.len(), n_pixels * 4);
    for (i, &[r, g, b, a]) in pixels.as_chunks::<4>().0.iter().enumerate() {
        assert!(
            (r - bg.x).abs() < 1e-5
                && (g - bg.y).abs() < 1e-5
                && (b - bg.z).abs() < 1e-5
                && a.abs() < 1e-5,
            "pixel {i} = ({r}, {g}, {b}, {a}), expected background ({}, {}, {}, 0)",
            bg.x,
            bg.y,
            bg.z,
        );
    }
}

// Zero-length quats must be culled by PF, adding them to a scene must
// not change the rendered pixels.
#[wasm_bindgen_test(unsupported = tokio::test)]
async fn zero_quaternion_splats_dont_poison_render() {
    let cam = Camera::new(
        glam::vec3(0.0, 0.0, -3.0),
        glam::Quat::IDENTITY,
        0.5,
        0.5,
        glam::vec2(0.5, 0.5),
        CameraModel::Pinhole,
    );
    let img_size = glam::uvec2(64, 64);
    let device: burn::tensor::Device = brush_cube::test_helpers::test_device().await.into();

    // Half valid splats, half with zero-length quaternion. The zero-quat ones
    // should be culled cleanly and the output should match rendering just the
    // valid half.
    let valid = rng_scene(500, 1.0, (-1.0, 1.0), (0.0, 2.0), 0xDEAD);
    let mut with_zeros = valid.clone();
    // Append 500 splats with zero quaternions at the same valid positions.
    for i in 0..500 {
        with_zeros.means.push(valid.means[i]);
        with_zeros.quats.push([0.0, 0.0, 0.0, 0.0]);
        with_zeros.log_scales.push(valid.log_scales[i]);
        with_zeros.sh_dc.push(valid.sh_dc[i]);
        with_zeros.raw_opacity.push(valid.raw_opacity[i]);
    }

    let clean = render_scene(&valid, &cam, img_size, &device).await;
    let with_zeros_px = render_scene(&with_zeros, &cam, img_size, &device).await;
    assert!(
        max_abs_diff(&clean, &with_zeros_px) < 1e-5,
        "zero-quaternion splats perturbed the render (they should have been culled)"
    );
}

#[test]
fn pinhole_focal_to_fov_and_back() {
    let model = CameraModel::Pinhole;
    let f = 800.0;
    let pixels = 1920;
    let fov = focal_to_fov(f, pixels, &model);
    let f_back = fov_to_focal(fov, pixels, &model);
    assert!((f - f_back).abs() < 1e-9);
}

#[test]
fn kb4_focal_to_fov_and_back_no_distortion() {
    let model = CameraModel::KannalaBrandt4(KannalaBrandt4Params::default());
    let f = 300.0;
    let pixels = 1024;
    let fov = focal_to_fov(f, pixels, &model);
    // Zero-distortion KB4: r_pix = f · θ, so total FOV = pixels / f
    let expected = (pixels as f64) / f;
    assert!((fov - expected).abs() < 1e-9);
    let f_back = fov_to_focal(fov, pixels, &model);
    assert!((f - f_back).abs() < 1e-9);
}

#[test]
fn kb4_focal_to_fov_and_back_with_distortion() {
    let model = CameraModel::KannalaBrandt4(KannalaBrandt4Params {
        k1: -0.01,
        k2: 0.003,
        k3: -0.0005,
        k4: 0.00002,
    });
    let f = 280.0;
    let pixels = 1024;
    let fov = focal_to_fov(f, pixels, &model);
    let f_back = fov_to_focal(fov, pixels, &model);
    assert!((f - f_back).abs() < 1e-6);
}

#[test]
fn rt8_focal_to_fov_and_back() {
    let model = CameraModel::RadialTangential8(RadialTangential8Params {
        k1: -0.2,
        k2: 0.05,
        p1: 0.0,
        p2: 0.0,
        k3: -0.001,
        k4: 0.0,
        k5: 0.0,
        k6: 0.0,
    });
    let f = 900.0;
    let pixels = 1920;
    let fov = focal_to_fov(f, pixels, &model);
    let f_back = fov_to_focal(fov, pixels, &model);
    assert!((f - f_back).abs() < 1e-6);
}

#[test]
fn tpf_focal_to_fov_and_back() {
    // ThinPrismFisheye's FOV path delegates to the KB4 radial polynomial,
    // so the roundtrip must hold regardless of the tangential / thin-prism
    // coefficients.
    let model = CameraModel::ThinPrismFisheye(ThinPrismFisheyeParams {
        kb4: KannalaBrandt4Params {
            k1: -0.01,
            k2: 0.003,
            k3: -0.0005,
            k4: 0.00002,
        },
        p1: 1e-3,
        p2: -2e-3,
        sx1: 5e-4,
        sy1: -5e-4,
    });
    let f = 280.0;
    let pixels = 1024;
    let fov = focal_to_fov(f, pixels, &model);
    let f_back = fov_to_focal(fov, pixels, &model);
    assert!((f - f_back).abs() < 1e-6);
}

/// Render a tiny scene of front-of-camera splats through `model` and
/// assert every output pixel is finite. Smoke check that each camera
/// model's projection kernel + Jacobian compiles and runs end-to-end.
async fn render_smoke_with_model(model: CameraModel) {
    let cam = Camera::new(
        glam::vec3(0.0, 0.0, -3.0),
        glam::Quat::IDENTITY,
        0.7,
        0.7,
        glam::vec2(0.5, 0.5),
        model,
    );
    let img_size = glam::uvec2(48, 48);
    let device: burn::tensor::Device = brush_cube::test_helpers::test_device().await.into();

    let num_splats = 64;
    let means = Tensor::<2>::random([num_splats, 3], Distribution::Uniform(-1.0, 1.0), &device);
    let log_scales =
        Tensor::<2>::random([num_splats, 3], Distribution::Uniform(-3.0, -1.5), &device);
    let quats = Tensor::<2>::random([num_splats, 4], Distribution::Uniform(-1.0, 1.0), &device);
    let sh_coeffs =
        Tensor::<3>::random([num_splats, 1, 3], Distribution::Uniform(0.0, 1.0), &device);
    // Most splats visible (raw opacity 1..3).
    let raw_opacity = Tensor::<1>::random([num_splats], Distribution::Uniform(1.0, 3.0), &device);

    let splats = Splats::from_tensor_data(
        means,
        quats,
        log_scales,
        sh_coeffs,
        raw_opacity,
        SplatRenderMode::Default,
    );
    let (output, _aux) =
        render_splats(splats, &cam, img_size, Vec3::ZERO, None, TextureMode::Float).await;
    read_finite(output).await;
}

#[wasm_bindgen_test(unsupported = tokio::test)]
async fn renders_kb4() {
    render_smoke_with_model(CameraModel::KannalaBrandt4(KannalaBrandt4Params {
        k1: -0.05,
        k2: 0.01,
        k3: -0.001,
        k4: 5e-5,
    }))
    .await;
}

#[wasm_bindgen_test(unsupported = tokio::test)]
async fn renders_rt8() {
    render_smoke_with_model(CameraModel::RadialTangential8(RadialTangential8Params {
        k1: -0.2,
        k2: 0.05,
        k3: -0.001,
        k4: 0.0,
        k5: 0.0,
        k6: 0.0,
        p1: 1e-3,
        p2: -1e-3,
    }))
    .await;
}

#[wasm_bindgen_test(unsupported = tokio::test)]
async fn renders_thin_prism_fisheye() {
    render_smoke_with_model(CameraModel::ThinPrismFisheye(ThinPrismFisheyeParams {
        kb4: KannalaBrandt4Params {
            k1: -0.05,
            k2: 0.01,
            k3: -0.001,
            k4: 5e-5,
        },
        p1: 1e-3,
        p2: -1e-3,
        sx1: 5e-4,
        sy1: -5e-4,
    }))
    .await;
}

/// A fisheye wider than 180° sees splats on both sides of z = 0, so depth has
/// to be the distance to the camera: the nearer splat wins on either side.
#[wasm_bindgen_test(unsupported = tokio::test)]
async fn fisheye_sorts_by_distance_across_the_horizon() {
    let device: burn::tensor::Device = brush_cube::test_helpers::test_device().await.into();
    let size = glam::uvec2(256, 256);
    let polar = |degrees: f32, distance: f32| {
        let (sin, cos) = degrees.to_radians().sin_cos();
        [distance * sin, 0.0, distance * cos]
    };
    for model in [
        CameraModel::KannalaBrandt4(KannalaBrandt4Params::default()),
        CameraModel::ThinPrismFisheye(ThinPrismFisheyeParams::default()),
    ] {
        let fov = focal_to_fov(70.0, size.x, &model);
        assert!(fov.to_degrees() > 200.0);
        let cam = Camera::new(
            Vec3::ZERO,
            glam::Quat::IDENTITY,
            fov,
            fov,
            glam::vec2(0.5, 0.5),
            model,
        );
        for (near, far) in [
            (60.0, 60.0),
            (89.0, 91.0),
            (91.0, 89.0),
            (91.0, 91.0),
            (98.0, 96.0),
        ] {
            // Same angular size; near is red, far is blue.
            let scene = Scene {
                means: vec![polar(near, 1.0), polar(far, 3.0)],
                quats: vec![glam::Quat::IDENTITY.to_array(); 2],
                log_scales: vec![[0.1f32.ln(); 3], [0.3f32.ln(); 3]],
                sh_dc: vec![[1.7, -1.7, -1.7], [-1.7, -1.7, 1.7]],
                raw_opacity: vec![8.0; 2],
            };
            let (image, _) = render_splats(
                scene_to_splats(&scene, &device),
                &cam,
                size,
                Vec3::ZERO,
                None,
                TextureMode::Float,
            )
            .await;
            let data = image.into_data_async().await.unwrap();
            let (pixels, _) = data.as_slice::<f32>().unwrap().as_chunks::<4>();
            let red: f32 = pixels.iter().map(|p| p[0]).sum();
            let blue: f32 = pixels.iter().map(|p| p[2]).sum();
            assert!(
                red > 1.2 * blue,
                "near at {near}°, far at {far}°: red {red}, blue {blue}"
            );
        }
    }
}
