use crate::{
    Dataset,
    config::LoadDatasetConfig,
    scene::{Scene, SceneView},
};
use brush_serde::{DeserializeError, SplatMessage, load_splat_from_ply};

use brush_vfs::BrushVfs;
use image::ImageError;
use itertools::{Either, Itertools};
use std::{
    collections::{BTreeMap, HashMap},
    path::Path,
    sync::Arc,
};
use tokio::io::AsyncReadExt;

pub mod colmap;
pub mod nerfstudio;
pub mod realitycapture;

use thiserror::Error;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DepthLoadSummary {
    /// Number of loaded views (train + eval) that matched a depth file.
    pub matched: usize,
    /// Total number of loaded views (train + eval).
    pub total_views: usize,
    /// True if a `depth/` (or `depths/`) directory with at least one file exists in the dataset.
    pub depth_dir_present: bool,
    /// True if depth scale/affine calibration ran (COLMAP sparse alignment or `depth_scale.json`).
    pub calibrated: bool,
    /// Representative positive depth scale factor (`1.0` when uncalibrated/metric).
    pub scale: f32,
}

pub struct DatasetLoadResult {
    pub init_splat: Option<SplatMessage>,
    pub dataset: Dataset,
    pub warnings: Vec<String>,
    pub depth_summary: DepthLoadSummary,
}

#[derive(Error, Debug)]
pub enum FormatError {
    #[error("I/O error while loading dataset: {0}")]
    Io(#[from] std::io::Error),

    #[error("Error decoding JSON: {0}")]
    Json(#[from] serde_json::Error),

    #[error("Error decoding camera parameters: {0}")]
    InvalidCamera(String),

    #[error("Error when decoding format: {0}")]
    InvalidFormat(String),

    #[error("Error loading splat data: {0}")]
    PlyError(#[from] DeserializeError),

    #[error("Error loading image in data: {0}")]
    ImageError(#[from] ImageError),
}

#[derive(Debug, Error)]
pub enum DatasetError {
    #[error(transparent)]
    FormatError(#[from] FormatError),

    #[error("Failed to load initial point cloud: {0}")]
    InitialPointCloudError(#[from] DeserializeError),

    #[error(
        "Format not recognized: only colmap, nerfstudio json and RealityCapture csv are supported"
    )]
    FormatNotSupported,
}

pub async fn load_dataset(
    vfs: Arc<BrushVfs>,
    load_args: &LoadDatasetConfig,
) -> Result<DatasetLoadResult, DatasetError> {
    let mut dataset = colmap::load_dataset(vfs.clone(), load_args).await;

    if dataset.is_none() {
        dataset = nerfstudio::read_dataset(vfs.clone(), load_args).await;
    }

    if dataset.is_none() {
        dataset = realitycapture::read_dataset(vfs.clone(), load_args).await;
    }

    let Some(dataset) = dataset else {
        return Err(DatasetError::FormatNotSupported);
    };

    let result = dataset?;

    // A dataset that parsed but has no usable training views (e.g. every image
    // was missing or filtered out) would otherwise "load" and then crash on the
    // first training batch. Reject it here with a typed error instead.
    if result.dataset.train.views.is_empty() {
        return Err(FormatError::InvalidFormat(
            "dataset contains no usable training views (all images missing or filtered out)"
                .to_owned(),
        )
        .into());
    }

    // If there's an initial ply file, override the init stream with that.
    let mut ply_paths: Vec<_> = vfs.files_with_extension("ply").collect();
    ply_paths.sort();

    let main_ply = ply_paths
        .iter()
        .find(|p| p.file_name().is_some_and(|n| n == "init.ply"))
        .or_else(|| ply_paths.last());

    let init_splat = if let Some(main_ply) = main_ply {
        log::info!("Using ply {main_ply:?} as initial point cloud.");
        let reader = vfs
            .reader_at_path(main_ply)
            .await
            .map_err(DeserializeError)?;
        Some(load_splat_from_ply(reader, load_args.subsample_points).await?)
    } else {
        result.init_splat
    };

    let result = DatasetLoadResult {
        init_splat,
        dataset: result.dataset,
        warnings: result.warnings,
        depth_summary: result.depth_summary,
    };
    scale_to_meters(result, load_args.units_per_meter)
}

/// Convert a dataset from its own units to metres by dividing every position
/// by `units_per_meter`. Training then runs in metres, so metric thresholds
/// mean the same thing on a millimetre scan as on a COLMAP scene; exports
/// multiply back (see `Splats::scaled`).
fn scale_to_meters(
    mut result: DatasetLoadResult,
    units_per_meter: f32,
) -> Result<DatasetLoadResult, DatasetError> {
    if !(units_per_meter.is_finite() && units_per_meter > 0.0) {
        return Err(FormatError::InvalidFormat(format!(
            "units_per_meter must be a positive number, got {units_per_meter}"
        ))
        .into());
    }
    if units_per_meter == 1.0 {
        return Ok(result);
    }
    let to_meters = 1.0 / units_per_meter;

    let scale_scene = |scene: &mut Scene| {
        let views = scene
            .views
            .iter()
            .cloned()
            .map(|mut view| {
                view.camera.position *= to_meters;
                view.image.scale_depth(to_meters);
                view
            })
            .collect();
        scene.views = Arc::new(views);
    };
    scale_scene(&mut result.dataset.train);
    if let Some(eval) = result.dataset.eval.as_mut() {
        scale_scene(eval);
    }
    if result.depth_summary.matched > 0 {
        result.depth_summary.scale *= to_meters;
    }

    if let Some(init) = result.init_splat.as_mut() {
        for m in &mut init.data.means {
            *m *= to_meters;
        }
        if let Some(log_scales) = init.data.log_scales.as_mut() {
            let shift = to_meters.ln();
            for s in log_scales {
                *s += shift;
            }
        }
    }
    Ok(result)
}

/// Resolve a bare image name (as stored by colmap / `RealityCapture`, which only
/// record a filename) to a path in the VFS by brute-force suffix search. Masks
/// and depth maps are skipped so an image never resolves to its own mask/depth.
fn find_image_by_name<'a>(vfs: &'a BrushVfs, name: &str) -> Option<&'a Path> {
    vfs.files_ending_in(name)
        .filter(|p| {
            !p.iter().any(|f| {
                f.eq_ignore_ascii_case("masks")
                    || f.eq_ignore_ascii_case("depth")
                    || f.eq_ignore_ascii_case("depths")
            })
        })
        .min()
}

/// Convert an OpenGL/Blender camera-to-world matrix (the nerfstudio
/// `transform_matrix` convention: +X right, +Y up, +Z back) into brush's
/// camera pose (+X right, +Y down, +Z forward).
fn opengl_c2w_to_pose(mut c2w: glam::Mat4) -> (glam::Vec3, glam::Quat) {
    c2w.y_axis *= -1.0;
    c2w.z_axis *= -1.0;
    let (_, rotation, translation) = c2w.to_scale_rotation_translation();
    (translation, rotation)
}

/// Split views into (train, eval) by selecting every `eval_split_every`-th view
/// for eval. With `None`, every view is a train view.
fn split_eval_every(
    views: Vec<SceneView>,
    eval_split_every: Option<usize>,
) -> (Vec<SceneView>, Vec<SceneView>) {
    views.into_iter().enumerate().partition_map(|(i, v)| {
        if let Some(split) = eval_split_every
            && i % split == 0
        {
            Either::Right(v)
        } else {
            Either::Left(v)
        }
    })
}

fn find_mask_path<'a>(vfs: &'a BrushVfs, path: &'a Path) -> Option<&'a Path> {
    let search_name = path.file_name().expect("File must have a name");
    let search_stem = path.file_stem().expect("File must have a name");
    let mut search_mask = search_stem.to_owned();
    search_mask.push(".mask");
    let search_mask = &search_mask;

    vfs.iter_files().find(|candidate| {
        // For the target, we don't care about its actual extension. Lets see if either the name or stem matches.
        let Some(stem) = candidate.file_stem() else {
            return false;
        };

        // We have the name of the file a la img.png, and the stem a la img.
        // We now want to accept any of img.png.*, img.*, img.mask.*.
        if stem.eq_ignore_ascii_case(search_name)
            || stem.eq_ignore_ascii_case(search_stem)
            || stem.eq_ignore_ascii_case(search_mask)
        {
            // Find "masks" directory in candidate path
            let masks_idx = candidate
                .components()
                .position(|c| c.as_os_str().eq_ignore_ascii_case("masks"));

            // Check if the image directory path ends with the directory subpath after "masks/"
            // e.g., masks/foo/bar/bla.png should match images/foo/bar/bla.jpeg
            masks_idx.is_some_and(|idx| {
                let candidate_components: Vec<_> = candidate.components().collect();

                // Get directory components only (excluding filename)
                let path_dir_components: Vec<_> = path.parent().unwrap().components().collect();
                let mask_dir_subpath =
                    &candidate_components[idx + 1..candidate_components.len() - 1];
                path_dir_components.ends_with(mask_dir_subpath)
            })
        } else {
            false
        }
    })
}

pub(crate) fn has_depth_directory(vfs: &BrushVfs) -> bool {
    vfs.iter_files().any(|p| {
        p.components().any(|c| {
            c.as_os_str().eq_ignore_ascii_case("depth")
                || c.as_os_str().eq_ignore_ascii_case("depths")
        })
    })
}

pub(crate) fn build_depth_summary(
    views: &[SceneView],
    depth_dir_present: bool,
    calibrated_by_colmap: bool,
    colmap_global_scale: Option<f32>,
) -> DepthLoadSummary {
    let total_views = views.len();
    let mut matched = 0usize;
    let mut explicit_any = false;
    let mut scales = Vec::new();
    for view in views {
        if view.image.has_depth() {
            matched += 1;
            if view.image.has_explicit_depth_scale() {
                explicit_any = true;
            }
            let s = view.image.depth_scale();
            if s.is_finite() && s > 0.0 {
                scales.push(s);
            }
        }
    }
    let median_scale = if scales.is_empty() {
        1.0
    } else {
        scales.sort_by(f32::total_cmp);
        let mid = scales.len() / 2;
        if scales.len().is_multiple_of(2) {
            0.5 * (scales[mid - 1] + scales[mid])
        } else {
            scales[mid]
        }
    };
    let scale = colmap_global_scale
        .filter(|s| s.is_finite() && *s > 0.0)
        .unwrap_or(median_scale);
    DepthLoadSummary {
        matched,
        total_views,
        depth_dir_present,
        calibrated: calibrated_by_colmap || explicit_any,
        scale,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, serde::Deserialize)]
pub(crate) struct DepthScaleEntry {
    pub scale: f32,
    #[serde(default)]
    pub offset: f32,
}

fn depth_ext_priority(path: &Path) -> Option<u8> {
    match path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("exr") => Some(0),
        Some("png") => Some(1),
        Some("tiff" | "tif") => Some(2),
        _ => None,
    }
}

/// Locate a depth map in `depth/` (or `depths/`) matching `path`'s stem and
/// relative subfolder. Priority: `.exr`, then `.png`, then `.tiff` / `.tif`.
fn find_depth_path<'a>(vfs: &'a BrushVfs, path: &'a Path) -> Option<&'a Path> {
    let search_name = path.file_name()?;
    let search_stem = path.file_stem()?;
    let mut search_depth = search_stem.to_owned();
    search_depth.push(".depth");
    let search_depth = &search_depth;
    let path_dir_components: Vec<_> = path
        .parent()
        .map_or_else(Vec::new, |p| p.components().collect());

    vfs.iter_files()
        .filter_map(|candidate| {
            let ext_prio = depth_ext_priority(candidate)?;
            let stem = candidate.file_stem()?;
            if !(stem.eq_ignore_ascii_case(search_name)
                || stem.eq_ignore_ascii_case(search_stem)
                || stem.eq_ignore_ascii_case(search_depth))
            {
                return None;
            }
            let depth_idx = candidate.components().position(|c| {
                c.as_os_str().eq_ignore_ascii_case("depth")
                    || c.as_os_str().eq_ignore_ascii_case("depths")
            })?;
            let candidate_components: Vec<_> = candidate.components().collect();
            let depth_dir_subpath =
                &candidate_components[depth_idx + 1..candidate_components.len() - 1];
            path_dir_components
                .ends_with(depth_dir_subpath)
                .then_some((depth_dir_subpath.len(), ext_prio, candidate))
        })
        .min_by_key(|(subpath_len, ext_prio, p)| (std::cmp::Reverse(*subpath_len), *ext_prio, *p))
        .map(|(_, _, p)| p)
}

fn normalize_scale_key(key: &str) -> String {
    key.trim()
        .replace('\\', "/")
        .trim_start_matches("./")
        .to_ascii_lowercase()
}

/// Load optional `depth/depth_scale.json` mapping filename stem (or relative stem)
/// to `{"scale": f32, "offset": f32}` for 16-bit PNG depth dequantization.
pub(crate) async fn load_depth_scale_map(vfs: &BrushVfs) -> HashMap<String, DepthScaleEntry> {
    let scale_path = vfs
        .iter_files()
        .filter(|p| {
            p.file_name()
                .is_some_and(|n| n.eq_ignore_ascii_case("depth_scale.json"))
                && p.components().any(|c| {
                    c.as_os_str().eq_ignore_ascii_case("depth")
                        || c.as_os_str().eq_ignore_ascii_case("depths")
                })
        })
        .min()
        .map(Path::to_path_buf);

    let Some(scale_path) = scale_path else {
        return HashMap::new();
    };

    let Ok(mut reader) = vfs.reader_at_path(&scale_path).await else {
        return HashMap::new();
    };
    let mut content = String::new();
    if let Err(e) = reader.read_to_string(&mut content).await {
        log::warn!("Failed to read depth scale file {scale_path:?}: {e}");
        return HashMap::new();
    }

    match serde_json::from_str::<BTreeMap<String, DepthScaleEntry>>(&content) {
        Ok(raw) => {
            let mut normalized = HashMap::with_capacity(raw.len());
            for (k, v) in raw {
                if v.scale.is_finite() && v.offset.is_finite() && v.scale > 0.0 {
                    normalized.insert(normalize_scale_key(&k), v);
                }
            }
            log::info!(
                "Loaded {} depth scale entries from {scale_path:?}",
                normalized.len()
            );
            normalized
        }
        Err(e) => {
            log::warn!("Failed to parse depth scale JSON {scale_path:?}: {e}");
            HashMap::new()
        }
    }
}

/// Look up a `depth_scale.json` entry by relative stem under `depth/`, bare
/// depth filename stem, or RGB image stem/name (case-insensitive).
pub(crate) fn lookup_depth_scale(
    scale_map: &HashMap<String, DepthScaleEntry>,
    depth_path: Option<&Path>,
    image_path: &Path,
) -> Option<DepthScaleEntry> {
    if scale_map.is_empty() {
        return None;
    }

    if let Some(dp) = depth_path {
        // 1. Relative path without extension under depth/ (e.g. "cam0/frame_001")
        let comps: Vec<_> = dp.components().collect();
        if let Some(depth_idx) = comps.iter().position(|c| {
            c.as_os_str().eq_ignore_ascii_case("depth")
                || c.as_os_str().eq_ignore_ascii_case("depths")
        }) && depth_idx + 1 < comps.len()
        {
            let mut rel = std::path::PathBuf::new();
            for c in &comps[depth_idx + 1..] {
                rel.push(c.as_os_str());
            }
            let rel_no_ext = rel.with_extension("");
            if let Some(s) = rel_no_ext.to_str()
                && let Some(&entry) = scale_map.get(&normalize_scale_key(s))
            {
                return Some(entry);
            }
            if let Some(s) = rel.to_str()
                && let Some(&entry) = scale_map.get(&normalize_scale_key(s))
            {
                return Some(entry);
            }
        }
        // 2. Bare depth filename stem & filename
        if let Some(stem) = dp.file_stem().and_then(|s| s.to_str())
            && let Some(&entry) = scale_map.get(&normalize_scale_key(stem))
        {
            return Some(entry);
        }
        if let Some(name) = dp.file_name().and_then(|s| s.to_str())
            && let Some(&entry) = scale_map.get(&normalize_scale_key(name))
        {
            return Some(entry);
        }
    }

    // 3. Fallback: RGB image stem / filename
    if let Some(stem) = image_path.file_stem().and_then(|s| s.to_str())
        && let Some(&entry) = scale_map.get(&normalize_scale_key(stem))
    {
        return Some(entry);
    }
    if let Some(name) = image_path.file_name().and_then(|s| s.to_str())
        && let Some(&entry) = scale_map.get(&normalize_scale_key(name))
    {
        return Some(entry);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::{Path, PathBuf};
    use wasm_bindgen_test::wasm_bindgen_test;

    #[wasm_bindgen_test(unsupported = test)]
    fn test_find_mask() {
        // Basic matching with same extension
        let vfs = BrushVfs::create_test_vfs(vec![
            PathBuf::from("images/img.png"),
            PathBuf::from("masks/img.png"),
        ]);
        assert_eq!(
            find_mask_path(&vfs, Path::new("images/img.png")),
            Some(Path::new("masks/img.png"))
        );
        // Different extensions are ok.
        let vfs = BrushVfs::create_test_vfs(vec![
            PathBuf::from("images/img.jpeg"),
            PathBuf::from("masks/img.png"),
        ]);
        assert_eq!(
            find_mask_path(&vfs, Path::new("images/img.jpeg")),
            Some(Path::new("masks/img.png"))
        );
    }

    #[wasm_bindgen_test(unsupported = test)]
    fn test_find_mask_formats() {
        // Test img.png.mask format
        let vfs = BrushVfs::create_test_vfs(vec![
            PathBuf::from("images/foo.png"),
            PathBuf::from("masks/foo.png.mask"),
        ]);
        assert_eq!(
            find_mask_path(&vfs, Path::new("images/foo.png")),
            Some(Path::new("masks/foo.png.mask"))
        );

        // Test img.mask.png format
        let vfs = BrushVfs::create_test_vfs(vec![
            PathBuf::from("images/bar.jpeg"),
            PathBuf::from("masks/bar.mask.png"),
        ]);
        assert_eq!(
            find_mask_path(&vfs, Path::new("images/bar.jpeg")),
            Some(Path::new("masks/bar.mask.png"))
        );
    }

    #[wasm_bindgen_test(unsupported = test)]
    fn test_find_nested_dirs() {
        // Nested directories must match
        let vfs = BrushVfs::create_test_vfs(vec![
            PathBuf::from("images/foo/bar/img.png"),
            PathBuf::from("masks/foo/bar/img.png"),
        ]);
        assert_eq!(
            find_mask_path(&vfs, Path::new("images/foo/bar/img.png")),
            Some(Path::new("masks/foo/bar/img.png"))
        );
        // Should not match wrong subpath
        let vfs = BrushVfs::create_test_vfs(vec![
            PathBuf::from("images/baz/img.png"),
            PathBuf::from("masks/foo/img.png"),
        ]);
        assert_eq!(find_mask_path(&vfs, Path::new("images/baz/img.png")), None);
    }

    #[wasm_bindgen_test(unsupported = test)]
    fn test_find_case_insensitive() {
        let vfs = BrushVfs::create_test_vfs(vec![
            PathBuf::from("images/IMG.PNG"),
            PathBuf::from("masks/img.png"),
        ]);
        assert_eq!(
            find_mask_path(&vfs, Path::new("images/IMG.PNG")),
            Some(Path::new("masks/img.png"))
        );
    }

    #[wasm_bindgen_test(unsupported = test)]
    fn test_find_depth_priority_and_subfolders() {
        // Priority: .exr > .png > .tiff / .tif
        let vfs = BrushVfs::create_test_vfs(vec![
            PathBuf::from("images/frame_001.jpg"),
            PathBuf::from("depth/frame_001.tiff"),
            PathBuf::from("depth/frame_001.png"),
            PathBuf::from("depth/frame_001.exr"),
            PathBuf::from("depth/depth_scale.json"),
        ]);
        assert_eq!(
            find_depth_path(&vfs, Path::new("images/frame_001.jpg")),
            Some(Path::new("depth/frame_001.exr")),
            "EXR depth map should have highest priority"
        );

        let vfs_png_vs_tiff = BrushVfs::create_test_vfs(vec![
            PathBuf::from("images/frame_001.jpg"),
            PathBuf::from("depth/frame_001.tiff"),
            PathBuf::from("depth/frame_001.png"),
        ]);
        assert_eq!(
            find_depth_path(&vfs_png_vs_tiff, Path::new("images/frame_001.jpg")),
            Some(Path::new("depth/frame_001.png")),
            "PNG depth map should be preferred over TIFF"
        );

        // Subfolder matching and ignoring JSON metadata
        let vfs_nested = BrushVfs::create_test_vfs(vec![
            PathBuf::from("images/cam0/frame_001.png"),
            PathBuf::from("images/depth_scale.jpg"),
            PathBuf::from("depth/cam0/frame_001.tif"),
            PathBuf::from("depth/depth_scale.json"),
        ]);
        assert_eq!(
            find_depth_path(&vfs_nested, Path::new("images/cam0/frame_001.png")),
            Some(Path::new("depth/cam0/frame_001.tif")),
            "Nested subfolder TIFF depth map should resolve cleanly"
        );
        assert_eq!(
            find_depth_path(&vfs_nested, Path::new("images/depth_scale.jpg")),
            None,
            "depth_scale.json should never match as a depth image"
        );
    }

    #[wasm_bindgen_test(unsupported = test)]
    fn test_lookup_depth_scale_keys() {
        let mut map = HashMap::new();
        map.insert(
            "cam0/frame_001".to_owned(),
            DepthScaleEntry {
                scale: 12.5,
                offset: 0.25,
            },
        );
        map.insert(
            "frame_002".to_owned(),
            DepthScaleEntry {
                scale: 8.0,
                offset: 0.5,
            },
        );

        assert_eq!(
            lookup_depth_scale(
                &map,
                Some(Path::new("depth/cam0/frame_001.png")),
                Path::new("images/cam0/frame_001.jpg"),
            ),
            Some(DepthScaleEntry {
                scale: 12.5,
                offset: 0.25,
            }),
            "Relative subfolder stem should match in depth_scale.json"
        );
        assert_eq!(
            lookup_depth_scale(
                &map,
                Some(Path::new("depth/FRAME_002.PNG")),
                Path::new("images/FRAME_002.JPG"),
            ),
            Some(DepthScaleEntry {
                scale: 8.0,
                offset: 0.5,
            }),
            "Bare stem lookup should be case-insensitive"
        );
    }
}
