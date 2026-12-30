use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::Arc,
};

use super::{DatasetLoadResult, FormatError};
use crate::{
    Dataset,
    config::LoadDatasetConfig,
    formats::{
        build_depth_summary, find_depth_path, find_image_by_name, find_mask_path,
        has_depth_directory, load_depth_scale_map, lookup_depth_scale, split_eval_every,
    },
    scene::{LoadImage, SceneView},
};
use brush_render::kernels::camera_model::CameraModel;
use brush_render::kernels::camera_model::CameraModel::{
    KannalaBrandt4, Pinhole, RadialTangential8, ThinPrismFisheye,
};
use brush_render::kernels::camera_model::kannala_brandt_4::KannalaBrandt4Params;
use brush_render::kernels::camera_model::radial_tangential_8::RadialTangential8Params;
use brush_render::kernels::camera_model::thin_prism_fisheye::ThinPrismFisheyeParams;
use brush_render::{
    camera::{self, Camera},
    sh::rgb_to_sh,
};
use brush_serde::{ParseMetadata, SplatData, SplatMessage};
use brush_vfs::BrushVfs;
use colmap_reader::{ColmapCamera, ColmapCameraModel};

/// COLMAP can emit several independent sparse reconstructions (`sparse/0`,
/// `sparse/1`, ...) when the image graph is disconnected. They share no
/// coordinate frame and cannot be merged here, so we pick the one that
/// registered the most images (COLMAP's own "largest first" convention,
/// determined empirically rather than trusting directory names).
async fn select_colmap_model(vfs: &BrushVfs) -> Option<PathBuf> {
    let candidates: Vec<PathBuf> = vfs
        .files_ending_in("cameras.bin")
        .chain(vfs.files_ending_in("cameras.txt"))
        .map(Path::to_path_buf)
        .collect();

    if candidates.len() <= 1 {
        return candidates.into_iter().next();
    }

    let mut best: Option<(usize, PathBuf)> = None;
    for cam in &candidates {
        let dir = cam
            .parent()
            .expect("colmap cameras file must have a parent");
        let is_binary = cam.extension().and_then(|e| e.to_str()) == Some("bin");
        let img_path = dir.join(if is_binary {
            "images.bin"
        } else {
            "images.txt"
        });

        let Some(count) = count_registered_images(vfs, &img_path, is_binary).await else {
            log::warn!(
                "Skipping colmap model '{}': can't read images",
                dir.display()
            );
            continue;
        };
        log::info!("Colmap model '{}' registered {count} images", dir.display());

        // Tie-break on path so the choice is deterministic (VFS iteration isn't).
        let better = best
            .as_ref()
            .is_none_or(|(bc, bp)| count > *bc || (count == *bc && cam < bp));
        if better {
            best = Some((count, cam.clone()));
        }
    }

    // If every candidate failed to read, fall through to a deterministic pick
    // so the caller still surfaces a proper parse error downstream.
    let chosen = best
        .map(|(_, p)| p)
        .or_else(|| candidates.iter().min().cloned())?;
    log::info!(
        "Selected colmap model '{}'",
        chosen
            .parent()
            .expect("colmap cameras file must have a parent")
            .display()
    );
    Some(chosen)
}

async fn count_registered_images(
    vfs: &BrushVfs,
    img_path: &Path,
    is_binary: bool,
) -> Option<usize> {
    let mut file = vfs.reader_at_path(img_path).await.ok()?;
    let imgs = colmap_reader::read_images(&mut file, is_binary, false)
        .await
        .ok()?;
    Some(imgs.len())
}

pub(crate) async fn load_dataset(
    vfs: Arc<BrushVfs>,
    load_args: &LoadDatasetConfig,
) -> Option<Result<DatasetLoadResult, FormatError>> {
    log::info!("Loading colmap dataset");

    let cam_path = select_colmap_model(&vfs).await?;
    let dir = cam_path
        .parent()
        .expect("colmap cameras file must have a parent");
    let is_binary = cam_path.extension().and_then(|e| e.to_str()) == Some("bin");
    let img_path = dir.join(if is_binary {
        "images.bin"
    } else {
        "images.txt"
    });

    Some(load_dataset_inner(vfs, load_args, cam_path, img_path).await)
}

async fn load_dataset_inner(
    vfs: Arc<BrushVfs>,
    load_args: &LoadDatasetConfig,
    cam_path: PathBuf,
    img_path: PathBuf,
) -> Result<DatasetLoadResult, FormatError> {
    let is_binary = cam_path.ends_with("cameras.bin");

    log::info!("Parsing colmap camera info");

    let load_args = load_args.clone();
    let vfs = vfs.clone();

    let vfs_init = vfs.clone();

    // Resolve points3d from the same reconstruction as the chosen cameras,
    // not an arbitrary one elsewhere in the VFS.
    let points_dir = cam_path
        .parent()
        .expect("colmap cameras file must have a parent")
        .to_path_buf();

    let has_depth_dir = has_depth_directory(&vfs);

    // One actor for both halves of the colmap load — the camera/image
    // parse and the points3d parse run concurrently on the same thread
    // (no cross-stream GPU concerns; this is pure CPU/I/O).
    let actor = brush_async::Actor::new("colmap-loader");
    let dataset = actor.run(move || async move {
        let mut cam_file = vfs.reader_at_path(&cam_path).await?;
        let cam_model_data = colmap_reader::read_cameras(&mut cam_file, is_binary).await?;
        let cam_model_data = cam_model_data
            .into_iter()
            .map(|cam| (cam.id, cam))
            .collect::<HashMap<_, _>>();
        let mut img_file = vfs.reader_at_path(&img_path).await?;
        let img_infos = colmap_reader::read_images(&mut img_file, is_binary, has_depth_dir).await?;
        let mut img_info_list = img_infos.into_iter().collect::<Vec<_>>();
        img_info_list.sort_by(|img_a, img_b| img_a.name.cmp(&img_b.name));

        let depth_scale_map = if has_depth_dir {
            load_depth_scale_map(&vfs).await
        } else {
            HashMap::new()
        };

        log::info!("Loading {} images for colmap dataset", img_info_list.len());

        let mut views = Vec::new();
        let mut calibs = Vec::new();
        let mut warnings = Vec::new();

        for img_info in img_info_list
            .into_iter()
            .step_by(load_args.subsample_frames.unwrap_or(1) as usize)
            .take(load_args.max_frames.unwrap_or(usize::MAX))
        {
            let colmap_camera = cam_model_data
                .get(&img_info.camera_id)
                .ok_or_else(|| {
                    FormatError::InvalidFormat(format!(
                        "Image '{}' references camera ID {} which doesn't exist in camera data",
                        img_info.name, img_info.camera_id
                    ))
                })?
                .clone();

            // Create a future to handle loading the image.
            let camera_model = build_camera_model(&colmap_camera);
            let focal = colmap_camera.focal();
            let fovx = camera::focal_to_fov(focal.0, colmap_camera.width as u32, &camera_model);
            let fovy = camera::focal_to_fov(focal.1, colmap_camera.height as u32, &camera_model);
            let center = colmap_camera.principal_point();
            let center_uv =
                center / glam::vec2(colmap_camera.width as f32, colmap_camera.height as f32);

            let Some(path) = find_image_by_name(&vfs, &img_info.name) else {
                warnings.push(format!("Skipped '{}': image file not found", img_info.name));
                continue;
            };

            let mask_path = find_mask_path(&vfs, path);
            let depth_path = find_depth_path(&vfs, path).map(Path::to_path_buf);

            // Convert w2c to c2w.
            let world_to_cam =
                glam::Affine3A::from_rotation_translation(img_info.quat, img_info.tvec);
            let cam_to_world = world_to_cam.inverse();
            let (_, quat, translation) = cam_to_world.to_scale_rotation_translation();

            let camera = Camera::new(translation, quat, fovx, fovy, center_uv, camera_model);

            if !camera.is_valid() {
                warnings.push(format!(
                    "Skipped '{}': camera contains nan or inf values",
                    img_info.name
                ));
                continue;
            }

            let depth_entry = lookup_depth_scale(&depth_scale_map, depth_path.as_deref(), path);
            let (depth_scale, depth_offset, explicit_scale) =
                depth_entry.map_or((1.0, 0.0, false), |e| (e.scale, e.offset, true));
            let image = LoadImage::new(
                vfs.clone(),
                path.to_path_buf(),
                mask_path.map(Path::to_path_buf),
                load_args.max_resolution,
                load_args.alpha_mode,
                load_args.invert_masks,
            )
            .with_depth_affine(depth_path, depth_scale, depth_offset, explicit_scale);

            if has_depth_dir {
                calibs.push(ViewDepthCalibration {
                    world_to_cam,
                    cam_width: colmap_camera.width as f32,
                    cam_height: colmap_camera.height as f32,
                    points: img_info.points,
                });
            }
            views.push(SceneView { camera, image });
        }

        Result::<_, FormatError>::Ok((views, calibs, warnings))
    });

    let load_args_init = load_args.clone();

    let init = actor.run(move || async move {
        let Some(points_path) = vfs_init
            .files_ending_in("points3d.txt")
            .chain(vfs_init.files_ending_in("points3d.bin"))
            .find(|p| p.parent() == Some(points_dir.as_path()))
        else {
            return (None, HashMap::new());
        };
        let is_binary = matches!(
            points_path.extension().and_then(|p| p.to_str()),
            Some("bin")
        );
        // At this point the VFS has said this file exists so just unwrap.
        let mut points_file = vfs_init
            .reader_at_path(points_path)
            .await
            .expect("unreachable");

        let step = load_args_init.subsample_points.unwrap_or(1) as usize;
        let Ok(points_data) = colmap_reader::read_points3d(&mut points_file, is_binary, false)
            .await
        else {
            return (None, HashMap::new());
        };

        if points_data.is_empty() {
            return (None, HashMap::new());
        }

        let points_map: HashMap<i64, glam::Vec3> = if has_depth_dir {
            points_data.iter().map(|p| (p.id, p.xyz)).collect()
        } else {
            HashMap::new()
        };

        let positions: Vec<f32> = points_data
            .iter()
            .step_by(step)
            .flat_map(|p| p.xyz.to_array())
            .collect();
        let colors: Vec<f32> = points_data
            .iter()
            .step_by(step)
            .flat_map(|p| {
                let sh = rgb_to_sh(glam::vec3(
                    p.rgb[0] as f32 / 255.0,
                    p.rgb[1] as f32 / 255.0,
                    p.rgb[2] as f32 / 255.0,
                ));
                [sh.x, sh.y, sh.z]
            })
            .collect();

        let n_splats = positions.len() / 3;
        log::info!("Starting from colmap points: {n_splats}");
        let data = SplatData {
            means: positions,
            rotations: None,
            log_scales: None,
            sh_coeffs: Some(colors),
            raw_opacities: None,
        };

        let splat_msg = SplatMessage {
            meta: ParseMetadata {
                up_axis: None,
                render_mode: None,
                total_splats: n_splats as u32,
                progress: 1.0,
            },
            data,
        };
        (Some(splat_msg), points_map)
    });

    // Wait for both halves.
    let (dataset_res, (init_splat, points_map)) = tokio::join!(dataset, init);
    let (mut views, calibs, warnings) = dataset_res?;

    let (calibrated_count, global_scale) =
        if has_depth_dir && !points_map.is_empty() && views.iter().any(|v| v.image.has_depth()) {
            estimate_colmap_depth_scales(&mut views, &calibs, &points_map).await
        } else {
            (0, None)
        };
    let depth_summary =
        build_depth_summary(&views, has_depth_dir, calibrated_count > 0, global_scale);

    let (train_views, eval_views) = split_eval_every(views, load_args.eval_split_every);
    let dataset = Dataset::from_views(train_views, eval_views);

    Ok(DatasetLoadResult {
        init_splat,
        dataset,
        warnings,
        depth_summary,
    })
}

struct ViewDepthCalibration {
    world_to_cam: glam::Affine3A,
    cam_width: f32,
    cam_height: f32,
    points: Option<colmap_reader::ImagePointData>,
}

fn robust_median(vals: &mut [f32]) -> Option<f32> {
    if vals.is_empty() {
        return None;
    }
    vals.sort_by(f32::total_cmp);
    let med = vals[vals.len() / 2];
    if !med.is_finite() || med <= 0.0 {
        return None;
    }
    let mut inliers: Vec<f32> = vals
        .iter()
        .copied()
        .filter(|&v| v >= med * 0.25 && v <= med * 4.0)
        .collect();
    if inliers.is_empty() {
        return Some(med);
    }
    inliers.sort_by(f32::total_cmp);
    Some(inliers[inliers.len() / 2])
}

/// Robust Theil-Sen affine estimator fitting `colmap_z ≈ scale * map_z + offset`
/// for uncalibrated normalized `[0, 1]` PNG depth maps.
fn robust_affine_fit(pairs: &[(f32, f32)]) -> Option<(f32, f32)> {
    if pairs.len() < 8 {
        return None;
    }
    // Deterministically cap pairwise slope samples so calibration stays fast.
    let stride = (pairs.len() / 96).max(1);
    let sub: Vec<(f32, f32)> = pairs.iter().step_by(stride).copied().collect();
    let mut slopes = Vec::new();
    for i in 0..sub.len() {
        let (x0, y0) = sub[i];
        for &(x1, y1) in &sub[i + 1..] {
            let dx = x1 - x0;
            if dx.abs() > 1e-3 {
                let s = (y1 - y0) / dx;
                if s.is_finite() && s > 0.0 {
                    slopes.push(s);
                }
            }
        }
    }
    let scale = robust_median(&mut slopes)?;
    let mut offsets: Vec<f32> = pairs
        .iter()
        .map(|&(x, y)| y - scale * x)
        .filter(|o| o.is_finite())
        .collect();
    if offsets.is_empty() {
        return None;
    }
    offsets.sort_by(f32::total_cmp);
    let offset = offsets[offsets.len() / 2];
    if !offset.is_finite() {
        return None;
    }
    // Reject degenerate fits that would drive a large fraction of valid samples <= 0.
    let positive_preds = pairs
        .iter()
        .filter(|&&(x, _)| scale * x + offset > 1e-4)
        .count();
    if positive_preds * 4 < pairs.len() * 3 {
        return None;
    }
    Some((scale, offset))
}

/// Align depth maps to COLMAP scene units using 2D-3D sparse correspondences.
/// - For EXR/TIFF and `depth_scale.json`-calibrated PNGs, estimates a robust
///   median multiplicative ratio `colmap_z / map_z` (per-view if >= 8 points,
///   else global median if >= 5, else keeps `1.0`).
/// - For uncalibrated normalized 16-bit PNGs, estimates a robust affine
///   `(scale, offset)` transform (`map_z * scale + offset ≈ colmap_z`) when
///   `>= 8` correspondences exist, falling back to scale-only alignment.
async fn estimate_colmap_depth_scales(
    views: &mut [SceneView],
    calibs: &[ViewDepthCalibration],
    points3d: &HashMap<i64, glam::Vec3>,
) -> (usize, Option<f32>) {
    let mut per_view_scales: Vec<Option<f32>> = vec![None; views.len()];
    let mut per_view_affines: Vec<Option<(f32, f32)>> = vec![None; views.len()];
    let mut all_ratios = Vec::new();

    for (idx, (view, calib)) in views.iter().zip(calibs).enumerate() {
        if !view.image.has_depth() || calib.cam_width <= 0.0 || calib.cam_height <= 0.0 {
            continue;
        }
        let Some(pts) = &calib.points else {
            continue;
        };
        if pts.xys.is_empty() {
            continue;
        }
        let Ok(Some((dw, dh, depth_data))) = view.image.load_depth_raw().await else {
            continue;
        };
        if dw == 0 || dh == 0 {
            continue;
        }

        let explicit = view.image.has_explicit_depth_scale();
        let uncalibrated_png = view.image.is_png_depth() && !explicit;
        let pre_scale = view.image.depth_scale();
        let pre_offset = view.image.depth_offset();

        let mut ratios = Vec::new();
        let mut pairs = Vec::new();
        for (&xy, &pt_id) in pts.xys.iter().zip(&pts.point3d_ids) {
            if pt_id < 0 {
                continue;
            }
            let Some(&xyz) = points3d.get(&pt_id) else {
                continue;
            };
            let cam_pt = calib.world_to_cam.transform_point3(xyz);
            if !cam_pt.z.is_finite() || cam_pt.z <= 1e-4 {
                continue;
            }
            let u = xy.x / calib.cam_width;
            let v = xy.y / calib.cam_height;
            if !(0.0..1.0).contains(&u) || !(0.0..1.0).contains(&v) {
                continue;
            }
            let px = ((u * dw as f32) as usize).min(dw as usize - 1);
            let py = ((v * dh as f32) as usize).min(dh as usize - 1);
            let raw_z = depth_data[py * dw as usize + px];
            if !raw_z.is_finite() || raw_z <= 1e-4 {
                continue;
            }
            let map_z = if explicit {
                raw_z * pre_scale + pre_offset
            } else {
                raw_z
            };
            if !map_z.is_finite() || map_z <= 1e-4 {
                continue;
            }
            if uncalibrated_png {
                pairs.push((raw_z, cam_pt.z));
            }
            let ratio = cam_pt.z / map_z;
            if ratio.is_finite() && ratio > 0.0 {
                ratios.push(ratio);
            }
        }

        if uncalibrated_png && pairs.len() >= 8 {
            per_view_affines[idx] = robust_affine_fit(&pairs);
        }
        if ratios.len() >= 8 {
            let mut local = ratios.clone();
            per_view_scales[idx] = robust_median(&mut local);
        }
        all_ratios.extend(ratios);
    }

    let global_scale = if all_ratios.len() >= 5 {
        robust_median(&mut all_ratios)
    } else {
        None
    };

    let mut calibrated = 0usize;
    for (idx, view) in views.iter_mut().enumerate() {
        if !view.image.has_depth() {
            continue;
        }
        if let Some((scale, offset)) = per_view_affines[idx] {
            view.image.set_depth_affine(scale, offset);
            calibrated += 1;
        } else if let Some(scale) = per_view_scales[idx].or(global_scale)
            && scale.is_finite()
            && scale > 0.0
        {
            view.image.scale_depth(scale);
            calibrated += 1;
        }
    }

    if calibrated > 0 {
        log::info!(
            "Calibrated depth scale from COLMAP sparse points for {calibrated} views (global median={:.4})",
            global_scale.unwrap_or(1.0)
        );
    }
    (calibrated, global_scale)
}

fn build_camera_model(colmap_camera: &ColmapCamera) -> CameraModel {
    let p = &colmap_camera.params;
    // Param layouts follow COLMAP's `src/colmap/sensor/models.h`. Indices
    // are 0-based positions into `p` after the intrinsics (fx, fy, cx, cy
    // or f, cx, cy depending on the model).
    match colmap_camera.model {
        // No distortion.
        ColmapCameraModel::SimplePinhole | ColmapCameraModel::Pinhole => Pinhole,
        // Pure-radial perspective models → RT8 with the higher-order /
        // tangential coefficients zeroed.
        // SIMPLE_RADIAL: f cx cy k1
        ColmapCameraModel::SimpleRadial => RadialTangential8(RadialTangential8Params {
            k1: p[3] as f32,
            ..Default::default()
        }),
        // RADIAL: f cx cy k1 k2
        ColmapCameraModel::Radial => RadialTangential8(RadialTangential8Params {
            k1: p[3] as f32,
            k2: p[4] as f32,
            ..Default::default()
        }),
        // OPENCV: fx fy cx cy k1 k2 p1 p2 (Brown-Conrady, 4 distortion coefficients).
        ColmapCameraModel::OpenCV => RadialTangential8(RadialTangential8Params {
            k1: p[4] as f32,
            k2: p[5] as f32,
            p1: p[6] as f32,
            p2: p[7] as f32,
            ..Default::default()
        }),
        // FULL_OPENCV: fx fy cx cy k1 k2 p1 p2 k3 k4 k5 k6.
        ColmapCameraModel::FullOpenCV => RadialTangential8(RadialTangential8Params {
            k1: p[4] as f32,
            k2: p[5] as f32,
            k3: p[8] as f32,
            k4: p[9] as f32,
            k5: p[10] as f32,
            k6: p[11] as f32,
            p1: p[6] as f32,
            p2: p[7] as f32,
        }),
        // Fisheye variants → KB4 with unused k's zeroed.
        // SIMPLE_RADIAL_FISHEYE: f cx cy k1
        ColmapCameraModel::SimpleRadialFisheye => KannalaBrandt4(KannalaBrandt4Params {
            k1: p[3] as f32,
            ..Default::default()
        }),
        // RADIAL_FISHEYE: f cx cy k1 k2
        ColmapCameraModel::RadialFisheye => KannalaBrandt4(KannalaBrandt4Params {
            k1: p[3] as f32,
            k2: p[4] as f32,
            ..Default::default()
        }),
        // OPENCV_FISHEYE: fx fy cx cy k1 k2 k3 k4
        ColmapCameraModel::OpenCvFishEye => KannalaBrandt4(KannalaBrandt4Params {
            k1: p[4] as f32,
            k2: p[5] as f32,
            k3: p[6] as f32,
            k4: p[7] as f32,
        }),
        // THIN_PRISM_FISHEYE: fx fy cx cy k1 k2 p1 p2 k3 k4 sx1 sy1
        ColmapCameraModel::ThinPrismFisheye => ThinPrismFisheye(ThinPrismFisheyeParams {
            kb4: KannalaBrandt4Params {
                k1: p[4] as f32,
                k2: p[5] as f32,
                k3: p[8] as f32,
                k4: p[9] as f32,
            },
            p1: p[6] as f32,
            p2: p[7] as f32,
            sx1: p[10] as f32,
            sy1: p[11] as f32,
        }),
        // FOV uses a tan(ω r) / ω model that doesn't fit either of our
        // distortion polynomials. Fall back to pinhole — rare in practice.
        ColmapCameraModel::Fov => {
            log::warn!("COLMAP `FOV` model is not directly supported; falling back to pinhole.");
            Pinhole
        }
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use crate::config::LoadDatasetConfig;
    use crate::formats::{DatasetLoadResult, load_dataset};
    use brush_render::camera::focal_to_fov;
    use brush_render::kernels::camera_model::CameraModel;
    use brush_render::sh::rgb_to_sh;
    use brush_vfs::BrushVfs;
    use std::path::Path;
    use std::sync::Arc;

    const IMG_W: u32 = 64;
    const IMG_H: u32 = 48;
    const FX: f64 = 80.0;
    const FY: f64 = 70.0;
    const CX: f64 = 30.0;
    const CY: f64 = 20.0;

    /// World-to-cam pose written to images.txt for `img1.png`: a 90° rotation
    /// about Y plus a translation.
    fn img1_w2c() -> (glam::Quat, glam::Vec3) {
        (
            glam::Quat::from_rotation_y(std::f32::consts::FRAC_PI_2),
            glam::vec3(1.0, 0.0, 2.0),
        )
    }

    /// Write a minimal COLMAP text-format model plus tiny PNG files to `dir`.
    /// `missing.png` is referenced in images.txt but has no image file, so the
    /// loader should skip it with a warning.
    async fn write_test_dataset(dir: &Path) {
        let sparse = dir.join("sparse/0");
        tokio::fs::create_dir_all(&sparse).await.unwrap();

        let cameras = format!(
            "# Camera list with one line of data per camera:\n\
             #   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n\
             1 PINHOLE {IMG_W} {IMG_H} {FX} {FY} {CX} {CY}\n"
        );
        tokio::fs::write(sparse.join("cameras.txt"), cameras)
            .await
            .unwrap();

        let (q, t) = img1_w2c();
        let images = format!(
            "# Image list with two lines of data per image:\n\
             #   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n\
             #   POINTS2D[] as (X, Y, POINT3D_ID)\n\
             1 1.0 0.0 0.0 0.0 1.0 2.0 3.0 1 img0.png\n\
             \n\
             2 {} {} {} {} {} {} {} 1 img1.png\n\
             10.0 20.0 1 30.0 40.0 -1\n\
             3 1.0 0.0 0.0 0.0 0.0 0.0 0.0 1 img2.png\n\
             \n\
             4 1.0 0.0 0.0 0.0 5.0 5.0 5.0 1 missing.png\n\
             \n",
            q.w, q.x, q.y, q.z, t.x, t.y, t.z
        );
        tokio::fs::write(sparse.join("images.txt"), images)
            .await
            .unwrap();

        let points = "# 3D point list with one line of data per point:\n\
                      #   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n\
                      1 1.5 2.5 3.5 255 0 0 0.5 1 0\n\
                      2 -1.0 0.0 1.0 0 255 0 0.5 2 1\n\
                      3 0.0 1.0 0.0 0 0 255 0.5 3 0\n\
                      4 2.0 2.0 2.0 128 128 128 0.5 1 1\n";
        tokio::fs::write(sparse.join("points3D.txt"), points)
            .await
            .unwrap();

        let images_dir = dir.join("images");
        tokio::fs::create_dir_all(&images_dir).await.unwrap();
        for name in ["img0.png", "img1.png", "img2.png"] {
            let img = image::RgbImage::from_pixel(4, 3, image::Rgb([10, 20, 30]));
            img.save(images_dir.join(name)).unwrap();
        }
    }

    fn test_config(eval_split_every: Option<usize>) -> LoadDatasetConfig {
        LoadDatasetConfig {
            max_frames: None,
            max_resolution: 1920,
            eval_split_every,
            subsample_frames: None,
            subsample_points: None,
            alpha_mode: None,
            invert_masks: false,
            units_per_meter: 1.0,
            max_scene_batch_cache_size: 0,
        }
    }

    async fn load_test_dataset(dir: &Path, eval_split_every: Option<usize>) -> DatasetLoadResult {
        let vfs = Arc::new(BrushVfs::from_path(dir).await.unwrap());
        load_dataset(vfs, &test_config(eval_split_every))
            .await
            .unwrap()
    }

    fn assert_vec3_close(a: glam::Vec3, b: glam::Vec3) {
        assert!((a - b).length() < 1e-4, "expected {b:?}, got {a:?}");
    }

    #[tokio::test]
    async fn loads_text_model() {
        let dir = tempfile::tempdir().unwrap();
        write_test_dataset(dir.path()).await;
        let result = load_test_dataset(dir.path(), None).await;

        // All three found images are train views; the missing one is skipped
        // with a warning instead of failing the load.
        let views = &result.dataset.train.views;
        assert_eq!(views.len(), 3);
        assert!(result.dataset.eval.is_none());
        assert_eq!(result.warnings.len(), 1);
        assert!(result.warnings[0].contains("missing.png"));

        // Intrinsics: fov derives from the written focal, and roundtrips back.
        let cam = &views[0].camera;
        std::assert_matches!(cam.camera_model, CameraModel::Pinhole);
        let expected_fov_x = focal_to_fov(FX, IMG_W, &CameraModel::Pinhole);
        let expected_fov_y = focal_to_fov(FY, IMG_H, &CameraModel::Pinhole);
        assert!((cam.fov_x - expected_fov_x).abs() < 1e-6);
        assert!((cam.fov_y - expected_fov_y).abs() < 1e-6);
        let focal = cam.focal(glam::uvec2(IMG_W, IMG_H));
        assert!((focal.x - FX as f32).abs() < 1e-3);
        assert!((focal.y - FY as f32).abs() < 1e-3);
        let center = cam.center(glam::uvec2(IMG_W, IMG_H));
        assert!((center.x - CX as f32).abs() < 1e-3);
        assert!((center.y - CY as f32).abs() < 1e-3);

        // Views are sorted by image name. img0 has identity rotation and
        // translation (1, 2, 3) in world-to-cam, so cam-to-world is just the
        // negated translation.
        assert_vec3_close(views[0].camera.position, glam::vec3(-1.0, -2.0, -3.0));
        // Note: angle_between amplifies ulp-level differences (acos near 1),
        // so 1e-3 rad (~0.06 degrees) is as tight as is meaningful here.
        assert!(views[0].camera.rotation.angle_between(glam::Quat::IDENTITY) < 1e-3);
        // img2 sits at the origin.
        assert_vec3_close(views[2].camera.position, glam::Vec3::ZERO);

        // img1 has a non-trivial pose: compare against inverting the same
        // world-to-cam transform that was written to images.txt.
        let (q, t) = img1_w2c();
        let cam_to_world = glam::Affine3A::from_rotation_translation(q, t).inverse();
        let (_, expected_rot, expected_pos) = cam_to_world.to_scale_rotation_translation();
        assert_vec3_close(views[1].camera.position, expected_pos);
        assert!(
            views[1].camera.rotation.angle_between(expected_rot) < 1e-3,
            "expected {expected_rot:?}, got {:?}",
            views[1].camera.rotation
        );
        // Sanity-check the hand-derived value too: -R^T * (1, 0, 2).
        assert_vec3_close(views[1].camera.position, glam::vec3(2.0, 0.0, -1.0));

        // Initial point cloud comes from points3D.txt.
        let init = result.init_splat.expect("expected an initial point cloud");
        assert_eq!(init.meta.total_splats, 4);
        assert_eq!(init.data.means.len(), 4 * 3);
        assert_eq!(&init.data.means[0..3], &[1.5, 2.5, 3.5]);
        let sh_coeffs = init.data.sh_coeffs.expect("expected sh coefficients");
        assert_eq!(sh_coeffs.len(), 4 * 3);
        let expected_sh = rgb_to_sh(glam::vec3(1.0, 0.0, 0.0));
        assert_eq!(&sh_coeffs[0..3], expected_sh.to_array().as_slice());
    }

    #[tokio::test]
    async fn units_per_meter_scales_cameras_and_init_points() {
        let dir = tempfile::tempdir().unwrap();
        write_test_dataset(dir.path()).await;
        let vfs = Arc::new(BrushVfs::from_path(dir.path()).await.unwrap());
        let base = load_test_dataset(dir.path(), Some(2)).await;
        let config = LoadDatasetConfig {
            units_per_meter: 100.0,
            ..test_config(Some(2))
        };
        let scaled = load_dataset(vfs, &config).await.unwrap();

        // Train and eval camera positions shrink; orientation and intrinsics don't.
        let scenes = |r: &DatasetLoadResult| {
            let mut v = r.dataset.train.views.as_ref().clone();
            v.extend(r.dataset.eval.as_ref().unwrap().views.iter().cloned());
            v
        };
        for (a, b) in scenes(&base).into_iter().zip(scenes(&scaled)) {
            assert_vec3_close(b.camera.position, a.camera.position / 100.0);
            assert_eq!(b.camera.rotation, a.camera.rotation);
            assert_eq!(b.camera.fov_x, a.camera.fov_x);
        }

        // Initial point cloud shrinks along with it.
        let init = scaled.init_splat.expect("expected an initial point cloud");
        assert_vec3_close(
            glam::Vec3::from_slice(&init.data.means[0..3]),
            glam::vec3(0.015, 0.025, 0.035),
        );
        if let Some(log_scales) = init.data.log_scales {
            let base_scales = base.init_splat.unwrap().data.log_scales.unwrap();
            for (a, b) in base_scales.iter().zip(&log_scales) {
                assert!((b - (a - 100f32.ln())).abs() < 1e-5);
            }
        }

        // A non-positive factor is rejected instead of producing NaNs.
        let vfs = Arc::new(BrushVfs::from_path(dir.path()).await.unwrap());
        let bad = LoadDatasetConfig {
            units_per_meter: 0.0,
            ..test_config(None)
        };
        assert!(load_dataset(vfs, &bad).await.is_err());
    }

    #[tokio::test]
    async fn splits_eval_views() {
        let dir = tempfile::tempdir().unwrap();
        write_test_dataset(dir.path()).await;
        let result = load_test_dataset(dir.path(), Some(2)).await;

        // Every 2nd view (indices 0 and 2) goes to eval, the rest to train.
        let train = &result.dataset.train.views;
        let eval = &result
            .dataset
            .eval
            .as_ref()
            .expect("expected eval split")
            .views;
        assert_eq!(train.len(), 1);
        assert_eq!(eval.len(), 2);

        // Identify views by their distinct camera positions: img1 (the
        // rotated view) trains, img0 and img2 evaluate.
        let (q, t) = img1_w2c();
        let expected_train_pos = glam::Affine3A::from_rotation_translation(q, t)
            .inverse()
            .translation
            .into();
        assert_vec3_close(train[0].camera.position, expected_train_pos);
        assert_vec3_close(eval[0].camera.position, glam::vec3(-1.0, -2.0, -3.0));
        assert_vec3_close(eval[1].camera.position, glam::Vec3::ZERO);
    }

    #[test]
    fn robust_affine_fit_recovers_scale_and_offset() {
        let mut pairs: Vec<(f32, f32)> = (1..=12)
            .map(|i| {
                let x = i as f32 / 15.0;
                (x, 8.0 * x + 1.25)
            })
            .collect();
        // Inject an outlier correspondence.
        pairs.push((0.5, 99.0));
        let (scale, offset) = super::robust_affine_fit(&pairs).expect("affine fit should succeed");
        assert!(
            (scale - 8.0).abs() < 1e-3,
            "expected scale ~8.0, got {scale}"
        );
        assert!(
            (offset - 1.25).abs() < 1e-3,
            "expected offset ~1.25, got {offset}"
        );
    }
}
