use std::path::PathBuf;

use brush_vfs::DataSource;
use glam::Vec3;

use crate::config::TrainStreamConfig;

pub enum TrainMessage {
    /// Training configuration - sent at the start of training.
    TrainConfig {
        config: Box<TrainStreamConfig>,
    },
    /// Loaded a dataset to train on.
    Dataset {
        dataset: brush_dataset::Dataset,
    },
    /// Some number of training steps are done.
    #[allow(unused)]
    TrainStep {
        iter: u32,
        total_elapsed: web_time::Duration,
        /// If in LOD phase: `(current_lod_1_based, total_lod_levels)`.
        lod_progress: Option<(u32, u32)>,
    },
    /// Some number of training steps are done.
    #[allow(unused)]
    RefineStep {
        cur_splat_count: u32,
        iter: u32,
    },
    /// Depth map discovery & calibration summary emitted after dataset loading.
    #[allow(unused)]
    DepthSummary {
        matched: usize,
        total_views: usize,
        calibrated: bool,
        scale: f32,
    },
    /// Structured training progress snapshot (emitted when `--json-progress` is enabled).
    #[allow(unused)]
    Progress {
        iter: u32,
        total_iters: u32,
        splats: usize,
        loss: f32,
        rgb_loss: f32,
        depth_loss: f32,
        elapsed: web_time::Duration,
    },
    /// A `.ply` checkpoint or final export was written to disk.
    #[allow(unused)]
    Exported {
        iter: u32,
        path: PathBuf,
    },
    /// Eval was run successfully with these results.
    #[allow(unused)]
    EvalResult {
        iter: u32,
        avg_psnr: f32,
        avg_ssim: f32,
    },
    DoneTraining,
}

pub enum ProcessMessage {
    /// A new process is starting (before we know what type)
    NewProcess,
    /// Source has been loaded, contains the display name and type
    StartLoading {
        name: String,
        source: DataSource,
        training: bool,
        /// The base directory path if available.
        base_path: Option<PathBuf>,
    },
    /// Notification that splats have been updated.
    SplatsUpdated {
        up_axis: Option<Vec3>,
        frame: u32,
        total_frames: u32,
        num_splats: u32,
        sh_degree: u32,
        /// Rough size of the scene in world units: the median extent of the
        /// percentile bounding box around the splats. Scales viewer movement.
        scene_scale: f32,
    },
    TrainMessage(TrainMessage),
    /// Some warning occurred during the process, but the process can continue.
    Warning {
        error: anyhow::Error,
    },
    /// Splat, or dataset and initial splat, are done loading.
    #[allow(unused)]
    DoneLoading,
}
