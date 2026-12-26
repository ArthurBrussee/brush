pub use brush_train::config::{DepthDecay, RgbLossType};
use clap::{Args, Parser};
use serde::{Deserialize, Serialize};

#[derive(Clone, Args, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub struct ProcessConfig {
    /// Random seed.
    #[arg(long, help_heading = "Process options", default_value = "42")]
    pub seed: u64,
    /// Iteration to resume from
    #[arg(long, help_heading = "Process options", default_value = "0")]
    pub start_iter: u32,
    /// Eval every this many steps.
    #[arg(
        long,
        help_heading = "Process options",
        default_value = "1000",
        value_parser = clap::value_parser!(u32).range(1..)
    )]
    pub eval_every: u32,
    /// Save the rendered eval images to disk. Uses export-path for the file location.
    #[arg(long, help_heading = "Process options", default_value = "false")]
    pub eval_save_to_disk: bool,
    /// Export every this many steps.
    #[arg(
        long,
        help_heading = "Process options",
        default_value = "5000",
        value_parser = clap::value_parser!(u32).range(1..)
    )]
    pub export_every: u32,
    /// Location to put exported files. Supports {dataset} interpolation for the dataset
    /// folder name. Path is relative to the dataset's parent directory (or CWD if unavailable).
    /// Use "./{dataset}/" to export inside the dataset folder.
    #[arg(
        long,
        help_heading = "Process options",
        default_value = "./{dataset}_exports/"
    )]
    pub export_path: String,
    /// Filename of exported ply file
    #[arg(
        long,
        help_heading = "Process options",
        default_value = "export_{iter}.ply"
    )]
    pub export_name: String,
    /// Optional GPU VRAM budget in MiB (e.g. 5200 for a 6GB GPU or 10500 for a 12GB GPU).
    /// Automatically clamps `max_resolution`, `max_splats`, `sh_degree`, and
    /// `max_scene_batch_cache_size` to safe thresholds while preserving stricter user values.
    #[arg(
        long,
        help_heading = "Process options",
        value_parser = clap::value_parser!(u32).range(1..)
    )]
    pub vram_budget_mb: Option<u32>,
    /// Emit structured single-line NDJSON progress events on stdout (redirecting human logs to stderr).
    #[arg(long, help_heading = "Process options", default_value = "false")]
    pub json_progress: bool,
    /// Emit a JSON `progress` event every N training iterations when `--json-progress` is enabled.
    #[arg(
        long,
        help_heading = "Process options",
        default_value = "50",
        value_parser = parse_nonzero_usize
    )]
    pub json_progress_every: usize,
}

fn parse_nonzero_usize(s: &str) -> Result<usize, String> {
    let val: usize = s
        .parse()
        .map_err(|e| format!("invalid positive integer '{s}': {e}"))?;
    if val == 0 {
        return Err("value must be at least 1".to_owned());
    }
    Ok(val)
}

#[derive(Parser, Clone, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub struct TrainStreamConfig {
    #[clap(flatten)]
    #[serde(flatten)]
    pub train_config: brush_train::config::TrainConfig,
    #[clap(flatten)]
    #[serde(flatten)]
    pub model_config: brush_dataset::config::ModelConfig,
    #[clap(flatten)]
    #[serde(flatten)]
    pub load_config: brush_dataset::config::LoadDatasetConfig,
    #[clap(flatten)]
    #[serde(flatten)]
    pub process_config: ProcessConfig,
    #[clap(flatten)]
    #[serde(flatten)]
    pub rerun_config: brush_rerun::RerunConfig,
}

impl Default for TrainStreamConfig {
    fn default() -> Self {
        Self::parse_from([""])
    }
}

impl TrainStreamConfig {
    /// Apply automatic VRAM safety caps based on `--vram-budget-mb`.
    /// Never raises values above what the user explicitly requested.
    pub fn apply_vram_budget(&mut self) {
        const GIB: u64 = 1024 * 1024 * 1024;
        let Some(budget_mb) = self.process_config.vram_budget_mb else {
            return;
        };

        let (prev_res, prev_splats, prev_sh, prev_cache) = (
            self.load_config.max_resolution,
            self.train_config.max_splats,
            self.model_config.sh_degree,
            self.load_config.max_scene_batch_cache_size,
        );

        if budget_mb <= 6500 {
            self.load_config.max_resolution = self.load_config.max_resolution.min(1280);
            self.train_config.max_splats = self.train_config.max_splats.min(1_500_000);
            self.model_config.sh_degree = self.model_config.sh_degree.min(2);
            self.load_config.max_scene_batch_cache_size =
                self.load_config.max_scene_batch_cache_size.min(2 * GIB);
        } else if budget_mb <= 12500 {
            self.load_config.max_resolution = self.load_config.max_resolution.min(1920);
            self.train_config.max_splats = self.train_config.max_splats.min(3_800_000);
            self.load_config.max_scene_batch_cache_size =
                self.load_config.max_scene_batch_cache_size.min(4 * GIB);
        }

        let clamped = prev_res != self.load_config.max_resolution
            || prev_splats != self.train_config.max_splats
            || prev_sh != self.model_config.sh_degree
            || prev_cache != self.load_config.max_scene_batch_cache_size;

        if clamped {
            log::info!(
                "VRAM guard ({budget_mb} MiB): clamped max_resolution={}, max_splats={}, sh_degree={}, cache={} MiB",
                self.load_config.max_resolution,
                self.train_config.max_splats,
                self.model_config.sh_degree,
                self.load_config.max_scene_batch_cache_size / (1024 * 1024),
            );
        } else {
            log::info!(
                "VRAM guard ({budget_mb} MiB): active limits within budget (max_resolution={}, max_splats={}, sh_degree={}, cache={} MiB)",
                self.load_config.max_resolution,
                self.train_config.max_splats,
                self.model_config.sh_degree,
                self.load_config.max_scene_batch_cache_size / (1024 * 1024),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::TrainStreamConfig;
    use clap::Parser;

    #[test]
    fn vram_budget_6gb_tier_clamps_defaults_and_respects_stricter_values() {
        const GIB: u64 = 1024 * 1024 * 1024;
        let mut cfg = TrainStreamConfig::try_parse_from([
            "brush",
            "--vram-budget-mb",
            "5200",
            "--max-resolution",
            "2048",
            "--max-splats",
            "5000000",
            "--sh-degree",
            "3",
        ])
        .unwrap();
        cfg.apply_vram_budget();
        assert_eq!(cfg.load_config.max_resolution, 1280);
        assert_eq!(cfg.train_config.max_splats, 1_500_000);
        assert_eq!(cfg.model_config.sh_degree, 2);
        assert!(cfg.load_config.max_scene_batch_cache_size <= 2 * GIB);

        // Stricter user values must never be raised.
        let mut strict = TrainStreamConfig::try_parse_from([
            "brush",
            "--vram-budget-mb",
            "5200",
            "--max-resolution",
            "960",
            "--max-splats",
            "800000",
            "--sh-degree",
            "1",
            "--max-scene-batch-cache-size",
            "512MiB",
        ])
        .unwrap();
        strict.apply_vram_budget();
        assert_eq!(strict.load_config.max_resolution, 960);
        assert_eq!(strict.train_config.max_splats, 800_000);
        assert_eq!(strict.model_config.sh_degree, 1);
        assert_eq!(strict.load_config.max_scene_batch_cache_size, 512 * 1024 * 1024);
    }

    #[test]
    fn vram_budget_12gb_tier_clamps_appropriately() {
        const GIB: u64 = 1024 * 1024 * 1024;
        let mut cfg = TrainStreamConfig::try_parse_from([
            "brush",
            "--vram-budget-mb",
            "10500",
            "--max-resolution",
            "3840",
            "--max-splats",
            "8000000",
            "--sh-degree",
            "3",
        ])
        .unwrap();
        cfg.apply_vram_budget();
        assert_eq!(cfg.load_config.max_resolution, 1920);
        assert_eq!(cfg.train_config.max_splats, 3_800_000);
        assert_eq!(cfg.model_config.sh_degree, 3);
        assert!(cfg.load_config.max_scene_batch_cache_size <= 4 * GIB);
    }
}
