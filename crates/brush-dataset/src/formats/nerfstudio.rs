use super::{DatasetLoadResult, FormatError, find_mask_path, opengl_c2w_to_pose};
use crate::{
    Dataset,
    config::LoadDatasetConfig,
    scene::{LoadImage, SceneView},
};
use brush_render::camera::fov_to_focal;
use brush_render::camera::{Camera, focal_to_fov};
use brush_render::kernels::camera_model::CameraModel;
use brush_render::kernels::camera_model::CameraModel::{
    KannalaBrandt4, Pinhole, RadialTangential8,
};
use brush_render::kernels::camera_model::kannala_brandt_4::KannalaBrandt4Params;
use brush_render::kernels::camera_model::radial_tangential_8::RadialTangential8Params;
use brush_serde::load_splat_from_ply;
use brush_vfs::BrushVfs;
use std::path::Path;
use std::sync::Arc;
use tokio::io::AsyncReadExt;

#[derive(serde::Deserialize, Clone)]
struct JsonScene {
    // Horizontal FOV.
    camera_angle_x: Option<f64>,
    // Vertical FOV.
    camera_angle_y: Option<f64>,

    /// Focal length x
    fl_x: Option<f64>,
    /// Focal length y
    fl_y: Option<f64>,

    /// Nerfstudio camera model: `"PINHOLE"`, `"OPENCV"`, `"OPENCV_FISHEYE"`, or unset.
    camera_model: Option<String>,
    /// instant-ngp writes this instead of a `camera_model`.
    is_fisheye: Option<bool>,
    // Nerfstudio doesn't mention this in their format? But fine to include really.
    ply_file_path: Option<String>,

    /// Principal point x
    cx: Option<f64>,
    /// Principal point y
    cy: Option<f64>,
    /// Image width
    w: Option<f64>,
    /// Image height
    h: Option<f64>,

    /// First radial distortion parameter used by `OPENCV`/`OPENCV_FISHEYE`
    k1: Option<f64>,
    /// Second radial distortion parameter used by `OPENCV`/`OPENCV_FISHEYE`
    k2: Option<f64>,
    /// Third radial distortion parameter used by `OPENCV`/`OPENCV_FISHEYE`
    k3: Option<f64>,
    /// Fourth radial distortion parameter used by `OPENCV_FISHEYE`
    k4: Option<f64>,
    /// First tangential distortion parameter used by `OPENCV`
    p1: Option<f64>,
    /// Second tangential distortion parameter used by `OPENCV`
    p2: Option<f64>,

    frames: Vec<FrameData>,
}

#[derive(serde::Deserialize, Clone)]
struct FrameData {
    /// Nerfstudio camera model override for this frame.
    camera_model: Option<String>,
    /// instant-ngp writes this instead of a `camera_model`.
    is_fisheye: Option<bool>,

    // Horizontal FOV.
    camera_angle_x: Option<f64>,
    // Vertical FOV.
    camera_angle_y: Option<f64>,

    /// Focal length x
    fl_x: Option<f64>,
    /// Focal length y
    fl_y: Option<f64>,

    /// Principal point x
    cx: Option<f64>,
    /// Principal point y
    cy: Option<f64>,
    /// Image width. Should be an integer but read as float, fine to truncate.
    w: Option<f64>,
    /// Image height. Should be an integer but read as float, fine to truncate.
    h: Option<f64>,

    /// First radial distortion parameter used by `OPENCV`/`OPENCV_FISHEYE`
    k1: Option<f64>,
    /// Second radial distortion parameter used by `OPENCV`/`OPENCV_FISHEYE`
    k2: Option<f64>,
    /// Third radial distortion parameter used by `OPENCV`/`OPENCV_FISHEYE`
    k3: Option<f64>,
    /// Fourth radial distortion parameter used by `OPENCV_FISHEYE`
    k4: Option<f64>,
    /// First tangential distortion parameter used by `OPENCV`
    p1: Option<f64>,
    /// Second tangential distortion parameter used by `OPENCV`
    p2: Option<f64>,

    transform_matrix: Vec<Vec<f32>>,
    file_path: String,
}

/// Build a `CameraModel` from a nerfstudio `camera_model` string and the
/// k/p distortion coefficients available at this scope.
fn resolve_camera_model(
    model_name: Option<&str>,
    is_fisheye: bool,
    k: [Option<f64>; 4],
    p: [Option<f64>; 2],
) -> Result<CameraModel, FormatError> {
    let [k1, k2, k3, k4] = k.map(|v| v.unwrap_or(0.0) as f32);
    let [p1, p2] = p.map(|v| v.unwrap_or(0.0) as f32);

    // Without a name (instant-ngp and older files) the coefficients still
    // apply; nerfstudio reads such a file as a perspective camera.
    let distorted = [k1, k2, k3, k4, p1, p2].iter().any(|v| *v != 0.0);
    let model_name = model_name.unwrap_or(match (is_fisheye, distorted) {
        (true, _) => "OPENCV_FISHEYE",
        (false, true) => "OPENCV",
        (false, false) => "PINHOLE",
    });

    match model_name {
        "PERSPECTIVE" | "perspective" | "PINHOLE" | "SIMPLE_PINHOLE" => Ok(Pinhole),
        // Nerfstudio's perspective k4 is an r⁸ term, which has no slot here;
        // the caller warns about it.
        "OPENCV" | "opencv" | "RADIAL" | "SIMPLE_RADIAL" => {
            Ok(RadialTangential8(RadialTangential8Params {
                k1,
                k2,
                k3,
                p1,
                p2,
                ..Default::default()
            }))
        }
        "OPENCV_FISHEYE" | "opencv_fisheye" => {
            Ok(KannalaBrandt4(KannalaBrandt4Params { k1, k2, k3, k4 }))
        }
        other => Err(FormatError::InvalidCamera(format!(
            "Unsupported nerfstudio camera_model `{other}`"
        ))),
    }
}

/// Focal length for a `camera_angle_x` / `camera_angle_y`. By convention these
/// are `2 atan(size / 2f)` whatever the distortion. That can't describe a
/// fisheye past 180°, so there the angle is taken as what the lens sees.
fn angle_to_focal(angle: f64, pixels: u32, model: &CameraModel) -> f64 {
    match model {
        KannalaBrandt4(_) => fov_to_focal(angle, pixels, model),
        _ => fov_to_focal(angle, pixels, &Pinhole),
    }
}

async fn read_transforms_file(
    scene: JsonScene,
    transforms_path: &Path,
    vfs: Arc<BrushVfs>,
    load_args: &LoadDatasetConfig,
    warnings: &mut Vec<String>,
) -> Result<Vec<SceneView>, FormatError> {
    let mut results = vec![];
    let mut ignored_k4 = false;
    for frame in scene
        .frames
        .iter()
        .step_by(load_args.subsample_frames.unwrap_or(1) as usize)
        .take(load_args.max_frames.unwrap_or(usize::MAX))
    {
        brush_async::yield_now().await;

        // NeRF 'transform_matrix' is a camera-to-world transform
        let transform_matrix: Vec<f32> = frame.transform_matrix.iter().flatten().copied().collect();
        if transform_matrix.len() != 16 {
            return Err(FormatError::InvalidFormat(format!(
                "frame '{}' has a {}-element transform_matrix, expected a 4x4 (16 elements)",
                frame.file_path,
                transform_matrix.len()
            )));
        }
        let transform = glam::Mat4::from_cols_slice(&transform_matrix).transpose();
        let (translation, rotation) = opengl_c2w_to_pose(transform);

        let mut path = transforms_path
            .parent()
            .expect("Transforms path must be a filename")
            .join(&frame.file_path);

        // Blender / NeRF-synthetic transforms reference frames without an
        // extension (`./train/r_0`); assume png before looking the file up.
        if path.extension().is_none() {
            path = path.with_extension("png");
        }

        // Check if path exists.
        if vfs.reader_at_path(&path).await.is_err() {
            warnings.push(format!(
                "Skipped '{}': image file not found",
                frame.file_path
            ));
            continue;
        }
        let mask_path = find_mask_path(&vfs, &path).map(|p| p.to_path_buf());
        let image = LoadImage::new(
            vfs.clone(),
            path,
            mask_path,
            load_args.max_resolution,
            load_args.alpha_mode,
            load_args.invert_masks,
        );

        let w = frame.w.or(scene.w);
        let h = frame.h.or(scene.h);
        // If the json omits the size, read it from the image header (cheap, no
        // full decode).
        let (w, h) = match (w, h) {
            (Some(w), Some(h)) => (w as u32, h as u32),
            _ => image.dimensions().await?,
        };

        let k4 = frame.k4.or(scene.k4);
        let camera_model = resolve_camera_model(
            frame
                .camera_model
                .as_deref()
                .or(scene.camera_model.as_deref()),
            frame.is_fisheye.or(scene.is_fisheye).unwrap_or(false),
            [
                frame.k1.or(scene.k1),
                frame.k2.or(scene.k2),
                frame.k3.or(scene.k3),
                k4,
            ],
            [frame.p1.or(scene.p1), frame.p2.or(scene.p2)],
        )?;
        if matches!(camera_model, RadialTangential8(_)) && k4.is_some_and(|k4| k4 != 0.0) {
            ignored_k4 = true;
        }

        // A frame's own intrinsics beat the scene's, and an explicit focal
        // beats an angle, which is only derived from it.
        let focal = |fl: Option<f64>, angle: Option<f64>, pixels: u32| {
            fl.or(angle.map(|a| angle_to_focal(a, pixels, &camera_model)))
        };
        let fx = focal(frame.fl_x, frame.camera_angle_x, w).or(focal(
            scene.fl_x,
            scene.camera_angle_x,
            w,
        ));
        let fy = focal(frame.fl_y, frame.camera_angle_y, h).or(focal(
            scene.fl_y,
            scene.camera_angle_y,
            h,
        ));
        // Pixels are square if only one is given.
        let (Some(fx), Some(fy)) = (fx.or(fy), fy.or(fx)) else {
            return Err(FormatError::InvalidCamera(
                "Must have some kind of focal length".to_owned(),
            ));
        };
        let fovx = focal_to_fov(fx, w, &camera_model);
        let fovy = focal_to_fov(fy, h, &camera_model);

        let cx = frame.cx.or(scene.cx);
        let cy = frame.cy.or(scene.cy);

        let cuv = glam::vec2(
            cx.map_or(0.5, |v| v / w as f64) as f32,
            cy.map_or(0.5, |v| v / h as f64) as f32,
        );

        let camera = Camera::new(translation, rotation, fovx, fovy, cuv, camera_model);

        if !camera.is_valid() {
            let msg = format!(
                "Skipped '{}': camera contains nan or inf values",
                frame.file_path
            );
            warnings.push(msg);
            continue;
        }

        let view = SceneView { image, camera };
        results.push(view);
    }
    if ignored_k4 {
        warnings.push("Perspective distortion parameter k4 is not supported, ignoring it".into());
    }
    Ok(results)
}

pub async fn read_dataset(
    vfs: Arc<BrushVfs>,
    load_args: &LoadDatasetConfig,
) -> Option<Result<DatasetLoadResult, FormatError>> {
    log::info!("Loading nerfstudio dataset");

    let json_files: Vec<_> = vfs.files_with_extension("json").collect();

    let transforms_path = if json_files.len() == 1 {
        json_files.first()?
    } else {
        // If there's multiple options, only pick files which are either exactly
        // transforms.json or end with transforms_train.json (a la transforms_train.json)
        vfs.files_ending_in("transforms.json")
            .next()
            .or_else(|| vfs.files_ending_in("transforms_train.json").next())?
    };
    let transforms_path = transforms_path.to_path_buf();
    Some(read_dataset_inner(vfs, load_args, json_files, transforms_path).await)
}

async fn read_dataset_inner(
    vfs: Arc<BrushVfs>,
    load_args: &LoadDatasetConfig,
    json_files: Vec<std::path::PathBuf>,
    transforms_path: std::path::PathBuf,
) -> Result<DatasetLoadResult, FormatError> {
    let mut warnings = Vec::new();

    let mut buf = String::new();
    vfs.reader_at_path(&transforms_path)
        .await?
        .read_to_string(&mut buf)
        .await?;
    let train_scene: JsonScene = serde_json::from_str(&buf)?;
    let train_handles = read_transforms_file(
        train_scene.clone(),
        &transforms_path,
        vfs.clone(),
        load_args,
        &mut warnings,
    )
    .await?;

    // Use transforms_val as eval, or _test if no _val is present. (Brush doesn't really have any notion of a test set).
    let eval_trans_path = json_files
        .iter()
        .find(|x| x.ends_with("transforms_val.json"))
        .or_else(|| {
            json_files
                .iter()
                .find(|x| x.ends_with("transforms_test.json"))
        });
    // If a separate eval file is specified, read it.
    let val_views = if let Some(eval_trans_path) = eval_trans_path {
        let mut json_str = String::new();
        vfs.reader_at_path(eval_trans_path)
            .await?
            .read_to_string(&mut json_str)
            .await?;
        let val_scene = serde_json::from_str(&json_str)?;
        Some(
            read_transforms_file(
                val_scene,
                eval_trans_path,
                vfs.clone(),
                load_args,
                &mut warnings,
            )
            .await?,
        )
    } else {
        None
    };

    let mut train_views = vec![];
    let mut eval_views = vec![];
    for (i, view) in train_handles.into_iter().enumerate() {
        if let Some(eval_period) = load_args.eval_split_every {
            // Include extra eval images only when the dataset doesn't have them.
            if i % eval_period == 0 && val_views.is_none() {
                eval_views.push(view);
            } else {
                train_views.push(view);
            }
        } else {
            train_views.push(view);
        }
    }

    if let Some(val_views) = val_views {
        eval_views.extend(val_views);
    }

    let dataset = Dataset::from_views(train_views, eval_views);

    let load_args = load_args.clone();

    let mut init_splat = None;

    if let Some(init_path) = train_scene.ply_file_path {
        let init_path = transforms_path
            .parent()
            .expect("Transforms path must be a filename")
            .join(init_path);

        let ply_data = vfs.reader_at_path(&init_path).await;

        if let Ok(ply_data) = ply_data {
            init_splat = Some(load_splat_from_ply(ply_data, load_args.subsample_points).await?);
        }
    }

    Ok(DatasetLoadResult {
        init_splat,
        dataset,
        warnings,
    })
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use super::*;
    use crate::config::LoadDatasetConfig;
    use std::path::Path;

    // Blender / NeRF-synthetic style transforms: no `w`/`h`, and frames
    // referenced without an extension.
    const TRANSFORMS: &str = r#"{
        "camera_angle_x": 0.6911112070083618,
        "frames": [
            {
                "file_path": "./train/r_0",
                "rotation": 0.012566370614359171,
                "transform_matrix": [
                    [-0.9999021887779236, 0.004192245192825794, -0.013345719315111637, -0.05379832163453102],
                    [-0.013988681137561798, -0.2996590733528137, 0.95394366979599, 3.845470428466797],
                    [-4.656612873077393e-10, 0.9540371894836426, 0.29968830943107605, 1.2080823183059692],
                    [0.0, 0.0, 0.0, 1.0]
                ]
            },
            {
                "file_path": "./train/r_1",
                "rotation": 0.012566370614359171,
                "transform_matrix": [
                    [-0.9999021887779236, 0.004192245192825794, -0.013345719315111637, -0.05379832163453102],
                    [-0.013988681137561798, -0.2996590733528137, 0.95394366979599, 3.845470428466797],
                    [-4.656612873077393e-10, 0.9540371894836426, 0.29968830943107605, 1.2080823183059692],
                    [0.0, 0.0, 0.0, 1.0]
                ]
            }
        ]
    }"#;

    fn test_config() -> LoadDatasetConfig {
        LoadDatasetConfig {
            max_frames: None,
            max_resolution: 1920,
            eval_split_every: None,
            subsample_frames: None,
            subsample_points: None,
            alpha_mode: None,
            invert_masks: false,
            units_per_meter: 1.0,
            max_scene_batch_cache_size: 0,
        }
    }

    #[tokio::test]
    async fn loads_extensionless_frames_as_png() {
        let dir = tempfile::tempdir().unwrap();
        let dir = dir.path();
        tokio::fs::write(dir.join("transforms.json"), TRANSFORMS)
            .await
            .unwrap();
        let train = dir.join("train");
        tokio::fs::create_dir_all(&train).await.unwrap();
        // Only r_0 exists on disk; r_1 must still be reported as missing.
        image::RgbImage::from_pixel(4, 3, image::Rgb([10, 20, 30]))
            .save(train.join("r_0.png"))
            .unwrap();

        let vfs = Arc::new(BrushVfs::from_path(dir).await.unwrap());
        let result = read_dataset(vfs, &test_config())
            .await
            .expect("transforms.json should be detected")
            .expect("dataset should load");

        let views = &result.dataset.train.views;
        assert_eq!(views.len(), 1, "warnings: {:?}", result.warnings);
        assert!(views[0].image.path().ends_with(Path::new("train/r_0.png")));
        assert_eq!(result.warnings.len(), 1);
        assert!(result.warnings[0].contains("r_1"));
    }

    #[test]
    fn resolves_nerfstudio_perspective_models() {
        let resolve = |name| {
            resolve_camera_model(
                Some(name),
                false,
                [Some(0.1), Some(0.02), Some(0.03), None],
                [Some(0.003), Some(0.004)],
            )
        };

        for name in ["PINHOLE", "SIMPLE_PINHOLE"] {
            assert!(matches!(resolve(name), Ok(Pinhole)), "{name}");
        }
        // Nerfstudio reads all of these as a perspective camera with the same distortion.
        for name in ["SIMPLE_RADIAL", "RADIAL", "OPENCV"] {
            let Ok(RadialTangential8(params)) = resolve(name) else {
                panic!("{name} should load as RadialTangential8");
            };
            assert_eq!(
                [params.k1, params.k2, params.k3, params.p1, params.p2],
                [0.1, 0.02, 0.03, 0.003, 0.004],
                "{name}"
            );
        }
        assert!(resolve("EQUIRECTANGULAR").is_err());
    }

    /// Load one 960x540 frame with `intrinsics` spliced into the scene and
    /// `frame` into the frame.
    async fn load_camera(intrinsics: &str, frame: &str) -> (Camera, Vec<String>) {
        let mut json: serde_json::Value = serde_json::from_str(TRANSFORMS).unwrap();
        let scene = json.as_object_mut().unwrap();
        scene.remove("camera_angle_x");
        scene["frames"].as_array_mut().unwrap().truncate(1);
        let parse = |s: &str| -> serde_json::Map<String, serde_json::Value> {
            serde_json::from_str(&format!("{{{s}}}")).unwrap()
        };
        let frame_json = scene["frames"][0].as_object_mut().unwrap();
        frame_json.extend(parse(frame));
        scene.extend(parse(r#""w": 960, "h": 540"#));
        scene.extend(parse(intrinsics));

        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join("train")).unwrap();
        std::fs::write(dir.path().join("train/r_0.png"), []).unwrap();
        std::fs::write(dir.path().join("transforms.json"), json.to_string()).unwrap();
        let vfs = Arc::new(BrushVfs::from_path(dir.path()).await.unwrap());
        let result = read_dataset(vfs, &test_config()).await.unwrap().unwrap();
        (result.dataset.train.views[0].camera, result.warnings)
    }

    fn assert_focal(cam: &Camera, fx: f32, fy: f32) {
        let focal = cam.focal(glam::uvec2(960, 540));
        assert!(
            focal.abs_diff_eq(glam::vec2(fx, fy), 1e-2),
            "focal {focal}, expected {fx} {fy}"
        );
    }

    #[tokio::test]
    async fn loads_instant_ngp_intrinsics() {
        // colmap2nerf.py writes angles of `2 atan(size / 2f)` next to the
        // focal, all coefficients, `is_fisheye`, and no `camera_model`.
        let intrinsics = |is_fisheye: bool, k1: f64| {
            let angle = |size: f64, f: f64| 2.0 * (size / (2.0 * f)).atan();
            format!(
                r#""camera_angle_x": {}, "camera_angle_y": {}, "fl_x": 500, "fl_y": 480,
                   "k1": {k1}, "k2": 0, "k3": 0, "k4": 0, "p1": 0, "p2": 0,
                   "is_fisheye": {is_fisheye}, "cx": 480, "cy": 270"#,
                angle(960.0, 500.0),
                angle(540.0, 480.0)
            )
        };
        let (cam, _) = load_camera(&intrinsics(false, -0.1), "").await;
        assert_focal(&cam, 500.0, 480.0);
        std::assert_matches!(cam.camera_model, RadialTangential8(p) if p.k1 == -0.1);

        let (cam, _) = load_camera(&intrinsics(true, 0.05), "").await;
        assert_focal(&cam, 500.0, 480.0);
        std::assert_matches!(cam.camera_model, KannalaBrandt4(p) if p.k1 == 0.05);

        let (cam, _) = load_camera(&intrinsics(false, 0.0), "").await;
        assert_focal(&cam, 500.0, 480.0);
        std::assert_matches!(cam.camera_model, Pinhole);
    }

    #[tokio::test]
    async fn camera_angle_ignores_distortion() {
        // 90° across 960 px is a 480 px focal, whatever the lens does.
        let angle = std::f64::consts::FRAC_PI_2;
        let scene = format!(r#""camera_angle_x": {angle}, "camera_model": "OPENCV", "k1": -0.1"#);
        let (cam, _) = load_camera(&scene, "").await;
        assert_focal(&cam, 480.0, 480.0);
    }

    #[tokio::test]
    async fn frame_intrinsics_override_the_scene() {
        let angle = std::f64::consts::FRAC_PI_2;
        let frame = format!(r#""camera_angle_x": {angle}, "camera_angle_y": {angle}"#);
        let (cam, _) = load_camera(r#""fl_x": 500, "fl_y": 500"#, &frame).await;
        assert_focal(&cam, 480.0, 270.0);
    }

    #[tokio::test]
    async fn warns_about_perspective_k4() {
        let lens =
            |k4: f64| format!(r#""fl_x": 500, "camera_model": "OPENCV", "k3": 0.01, "k4": {k4}"#);
        let (cam, warnings) = load_camera(&lens(0.02), "").await;
        std::assert_matches!(cam.camera_model, RadialTangential8(p) if p.k3 == 0.01);
        assert!(warnings.iter().any(|w| w.contains("k4")), "{warnings:?}");
        let (_, warnings) = load_camera(&lens(0.0), "").await;
        assert!(warnings.is_empty(), "{warnings:?}");
    }
}
