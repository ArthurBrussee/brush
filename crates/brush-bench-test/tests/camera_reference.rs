//! Checks every COLMAP camera model Brush loads against COLMAP itself.
//!
//! `test_cases/camera_reference.json` holds projections computed by pycolmap
//! (see `generate_camera_reference.py`). Each lens goes through the dataset
//! loader, so parameter order, the focal -> fov -> focal round trip, the
//! projection kernel and the renderer's culling are all covered.
#![cfg(not(target_family = "wasm"))]

use brush_cube::{
    CubeDevice, MainBackendBase, Vec3A, create_tensor, create_tensor_from_slice,
    test_helpers::test_device,
};
use brush_dataset::{config::LoadDatasetConfig, load_dataset};
use brush_render::{
    TextureMode,
    camera::Camera,
    gaussian_splats::{SplatRenderMode, Splats, render_splats},
    kernels::camera_model::{CameraModel, pinhole::PinholeParams, project},
};
use brush_vfs::BrushVfs;
use burn::backend::ops::FloatTensorOps;
use burn::cubecl::{self, CubeDim, calculate_cube_count_elemwise, prelude::*};
use burn::tensor::{DType, Tensor as BurnTensor};
use glam::Vec3;
use std::collections::BTreeMap;
use std::fmt::Write;
use std::sync::Arc;

#[derive(serde::Deserialize)]
struct Lens {
    /// `MODEL WIDTH HEIGHT PARAMS[]`, as in `cameras.txt`.
    camera: String,
    focal: [f32; 2],
    /// Azimuth, and the angle off axis past which nothing is visible (degrees).
    rays: Vec<[f32; 2]>,
    /// Camera-space x, y, z and the pixel COLMAP projects it to.
    points: Vec<[f32; 5]>,
}

struct Case {
    name: String,
    lens: Lens,
    camera: Camera,
    size: glam::UVec2,
}

/// Load every reference lens through the COLMAP dataset loader.
async fn load_cases() -> Vec<Case> {
    let lenses: BTreeMap<String, Lens> =
        serde_json::from_str(include_str!("../test_cases/camera_reference.json")).unwrap();

    let dir = tempfile::tempdir().unwrap();
    let sparse = dir.path().join("sparse/0");
    std::fs::create_dir_all(&sparse).unwrap();
    std::fs::create_dir_all(dir.path().join("images")).unwrap();
    let (mut cameras, mut images) = (String::new(), String::new());
    for (i, (name, lens)) in lenses.iter().enumerate() {
        let id = i + 1;
        writeln!(cameras, "{id} {}", lens.camera).unwrap();
        writeln!(images, "{id} 1 0 0 0 0 0 0 {id} {name}.png\n").unwrap();
        std::fs::write(dir.path().join(format!("images/{name}.png")), []).unwrap();
    }
    std::fs::write(sparse.join("cameras.txt"), cameras).unwrap();
    std::fs::write(sparse.join("images.txt"), images).unwrap();
    std::fs::write(sparse.join("points3D.txt"), "").unwrap();

    let config = LoadDatasetConfig {
        max_frames: None,
        max_resolution: 1920,
        eval_split_every: None,
        subsample_frames: None,
        subsample_points: None,
        alpha_mode: None,
        invert_masks: false,
        units_per_meter: 1.0,
        max_scene_batch_cache_size: 0,
    };
    let vfs = Arc::new(BrushVfs::from_path(dir.path()).await.unwrap());
    let loaded = load_dataset(vfs, &config).await.unwrap();
    assert!(loaded.warnings.is_empty(), "{:?}", loaded.warnings);

    let views = &loaded.dataset.train.views;
    lenses
        .into_iter()
        .map(|(name, lens)| {
            let view = views
                .iter()
                .find(|v| v.image.path().ends_with(format!("{name}.png")))
                .unwrap_or_else(|| panic!("{name} was not loaded"));
            let mut parts = lens.camera.split(' ').skip(1);
            let mut dim = || parts.next().unwrap().parse().unwrap();
            Case {
                camera: view.camera,
                size: glam::uvec2(dim(), dim()),
                name,
                lens,
            }
        })
        .collect()
}

/// Run `check` on every lens and report all the failures together.
fn assert_all(failures: &[String]) {
    assert!(failures.is_empty(), "\n{}", failures.join("\n"));
}

#[tokio::test]
async fn focal_matches_colmap() {
    let mut failures = vec![];
    for case in load_cases().await {
        let expected = glam::Vec2::from(case.lens.focal);
        // Training usually runs downscaled; the focal has to follow.
        for scale in [1, 2] {
            let focal = case.camera.focal(case.size / scale) * scale as f32;
            if !focal.abs_diff_eq(expected, 1e-2) {
                failures.push(format!(
                    "{} at 1/{scale}: focal {focal}, expected {expected}",
                    case.name
                ));
            }
        }
    }
    assert_all(&failures);
}

#[cube(launch)]
fn project_points(
    points: &Tensor<f32>,
    result: &mut Tensor<f32>,
    intrinsics: PinholeParams,
    count: u32,
    #[comptime] model: CameraModel,
) {
    let i = ABSOLUTE_POS;
    if i >= count as usize {
        terminate!();
    }
    let p = Vec3A::new(points[i * 3], points[i * 3 + 1], points[i * 3 + 2]);
    let (u, v) = project(p, intrinsics, model);
    result[i * 2] = u;
    result[i * 2 + 1] = v;
}

#[tokio::test]
async fn projection_matches_colmap() {
    let device = CubeDevice::Wgpu(test_device().await);
    let client = device.client();
    let mut failures = vec![];
    for case in load_cases().await {
        let points = &case.lens.points;
        let xyz: Vec<f32> = points.iter().flat_map(|p| [p[0], p[1], p[2]]).collect();
        let out = create_tensor([points.len() * 2], &device, DType::F32);
        let dim = CubeDim::new_1d(64);
        project_points::launch(
            &client,
            calculate_cube_count_elemwise(&client, points.len(), dim),
            dim,
            create_tensor_from_slice(&xyz, &device, DType::F32).into_tensor_arg(),
            out.clone().into_tensor_arg(),
            case.camera
                .build_pinhole_params(case.size)
                .to_launch_object(),
            points.len() as u32,
            case.camera.camera_model,
        );
        let data = MainBackendBase::float_into_data(out).await.unwrap();
        let (error, point) = data
            .as_slice::<f32>()
            .unwrap()
            .as_chunks::<2>()
            .0
            .iter()
            .zip(points)
            .map(|(uv, p)| (f32::hypot(uv[0] - p[3], uv[1] - p[4]), p))
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .unwrap();
        if error.is_nan() || error > 0.02 {
            failures.push(format!("{}: {error} px off at {point:?}", case.name));
        }
    }
    assert_all(&failures);
}

/// Render opaque splats at `means`, each spanning `sigma` radians as seen from
/// the camera, and return the alpha channel.
async fn render_alpha(case: &Case, means: &[Vec3], sigma: f32) -> Vec<f32> {
    let device: burn::tensor::Device = test_device().await.into();
    let n = means.len();
    let floats = |v: &[f32]| BurnTensor::<1>::from_floats(v, &device);
    let xyz: Vec<f32> = means.iter().flat_map(|m| m.to_array()).collect();
    let scales: Vec<f32> = means
        .iter()
        .flat_map(|m| [(m.length() * sigma).ln(); 3])
        .collect();
    let splats = Splats::from_tensor_data(
        floats(&xyz).reshape([n, 3]),
        floats(&[1.0, 0.0, 0.0, 0.0].repeat(n)).reshape([n, 4]),
        floats(&scales).reshape([n, 3]),
        BurnTensor::ones([n, 1, 3], &device),
        BurnTensor::full([n], 6.0, &device),
        SplatRenderMode::Default,
    );
    let (image, _) = render_splats(
        splats,
        &case.camera,
        case.size,
        Vec3::ZERO,
        None,
        TextureMode::Float,
    )
    .await;
    let data = image.into_data_async().await.unwrap();
    let pixels = data.as_slice::<f32>().unwrap();
    pixels.iter().skip(3).step_by(4).copied().collect()
}

#[tokio::test]
async fn renders_exactly_what_the_lens_sees() {
    let mut failures = vec![];
    for case in load_cases().await {
        // Every point COLMAP puts in the image shows up at its pixel.
        let points = &case.lens.points;
        let means: Vec<_> = points
            .iter()
            .map(|p| glam::vec3(p[0], p[1], p[2]))
            .collect();
        let sigma = 1.5 / case.lens.focal[0];
        let alpha = render_alpha(&case, &means, sigma).await;
        let missing = points
            .iter()
            .filter(|p| {
                let (x, y) = (p[3] as usize, p[4] as usize);
                alpha[y * case.size.x as usize + x] < 0.5
            })
            .count();
        if missing > 0 {
            failures.push(format!(
                "{}: {missing} of {} visible splats are not at their pixel",
                case.name,
                points.len()
            ));
        }

        // Nothing past the edge of the view folds back into it. The margin
        // clears the footprint of splats just outside.
        let hidden: Vec<_> = case
            .lens
            .rays
            .iter()
            .flat_map(|&[azimuth, max_theta]| {
                let first = max_theta + 3.0;
                let steps = ((180.0 - first) / 0.25) as usize;
                (0..steps).map(move |i| {
                    let (sin_a, cos_a) = azimuth.to_radians().sin_cos();
                    let (sin_t, cos_t) = (first + i as f32 * 0.25).to_radians().sin_cos();
                    3.0 * glam::vec3(sin_t * cos_a, sin_t * sin_a, cos_t)
                })
            })
            .collect();
        let alpha = render_alpha(&case, &hidden, 1e-3).await;
        let ghosts = alpha.iter().filter(|&&a| a > 0.01).count();
        if ghosts > 0 {
            failures.push(format!(
                "{}: {ghosts} pixels covered by splats outside the view",
                case.name
            ));
        }
    }
    assert_all(&failures);
}
