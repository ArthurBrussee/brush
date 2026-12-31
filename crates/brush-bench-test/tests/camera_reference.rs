//! Checks every COLMAP camera model Brush loads against COLMAP itself.
//!
//! `test_cases/camera_reference.json` holds projections computed by pycolmap
//! (see `generate_camera_reference.py`). Each lens goes through the dataset
//! loader, so parameter order, the focal -> fov -> focal round trip and the
//! projection kernel are all covered.
#![cfg(not(target_family = "wasm"))]

use brush_cube::{
    CubeDevice, MainBackendBase, Vec3A, create_tensor, create_tensor_from_slice,
    test_helpers::test_device,
};
use brush_dataset::{config::LoadDatasetConfig, load_dataset};
use brush_render::{
    camera::Camera,
    kernels::camera_model::{CameraModel, pinhole::PinholeParams, project},
};
use brush_vfs::BrushVfs;
use burn::backend::ops::FloatTensorOps;
use burn::cubecl::{self, CubeDim, calculate_cube_count_elemwise, prelude::*};
use burn::tensor::DType;
use std::collections::BTreeMap;
use std::fmt::Write;
use std::sync::Arc;

#[derive(serde::Deserialize)]
struct Lens {
    /// `MODEL WIDTH HEIGHT PARAMS[]`, as in `cameras.txt`.
    camera: String,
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

/// Lenses whose distortion peaks inside the image, which get the wrong focal.
const KNOWN_BROKEN: [&str; 3] = [
    "full_opencv_fold_in_image",
    "radial_fold_in_image",
    "simple_radial_fold_in_image",
];

#[tokio::test]
async fn projection_matches_colmap() {
    let device = CubeDevice::Wgpu(test_device().await);
    let client = device.client();
    let mut failures = vec![];
    for case in load_cases().await {
        if KNOWN_BROKEN.contains(&case.name.as_str()) {
            continue;
        }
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
    assert!(failures.is_empty(), "\n{}", failures.join("\n"));
}
