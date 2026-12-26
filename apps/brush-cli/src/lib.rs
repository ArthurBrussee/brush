#![recursion_limit = "256"]
#![cfg(not(target_family = "wasm"))]

use brush_async::Actor;
use brush_process::DataSource;
use brush_process::RunningProcess;
use brush_process::config::TrainStreamConfig;
use brush_process::create_process;
use brush_process::message::ProcessMessage;
use brush_process::message::TrainMessage;

use clap::{Error, Parser, builder::ArgPredicate, error::ErrorKind};
use indicatif::{MultiProgress, ProgressBar, ProgressStyle};
use indicatif_log_bridge::LogWrapper;
use serde::Serialize;
use std::io::Write;
use std::time::Duration;
use tokio::sync::mpsc;
use tokio_stream::StreamExt;
use tracing::trace_span;

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum JsonEvent {
    Config {
        vram_budget_mb: Option<u32>,
        max_resolution: u32,
        max_splats: u32,
        sh_degree: u32,
        depth_enabled: bool,
    },
    DepthInit {
        matched: usize,
        total_views: usize,
        calibrated: bool,
        scale: f32,
    },
    Progress {
        iter: u32,
        total_iters: u32,
        splats: usize,
        loss: f32,
        rgb_loss: f32,
        depth_loss: f32,
        elapsed_sec: f64,
    },
    Export {
        iter: u32,
        path: String,
    },
    Done {
        total_iters: u32,
        final_splats: usize,
        elapsed_sec: f64,
    },
}

fn emit_json_event(event: &JsonEvent) {
    if let Ok(line) = serde_json::to_string(event) {
        let mut stdout = std::io::stdout().lock();
        let _ = writeln!(stdout, "{line}");
        let _ = stdout.flush();
    }
}

#[derive(Parser)]
#[command(
    author,
    version,
    arg_required_else_help = false,
    about = "Brush - universal splats"
)]
pub struct Cli {
    /// Source to load from (path or URL).
    #[arg(value_name = "PATH_OR_URL")]
    pub source: Option<DataSource>,

    #[arg(
        long,
        default_value = "true",
        default_value_if("source", ArgPredicate::IsPresent, "false"),
        help = "Spawn a viewer to visualize the training"
    )]
    pub with_viewer: bool,

    #[clap(flatten)]
    pub train_stream: TrainStreamConfig,
}

impl Cli {
    pub fn validate(self) -> Result<Self, Error> {
        if !self.with_viewer && self.source.is_none() {
            return Err(Error::raw(
                ErrorKind::MissingRequiredArgument,
                "When --with-viewer is false, --source must be provided",
            ));
        }
        Ok(self)
    }
}

/// Build the training process described by `args`, or `None` if no source was
/// given. Shared by the standalone CLI binary and brush-app's headless path.
pub fn build_process(args: &Cli) -> Option<RunningProcess> {
    let source = args.source.clone()?;
    let cli_config = args.train_stream.clone();
    Some(create_process(source, async move |init| {
        Some(brush_process::args_file::merge_configs(&init, &cli_config))
    }))
}

/// Initialize the backend, then drive `process` to completion on the CLI UI.
pub async fn run_headless(
    process: RunningProcess,
    train_stream_config: TrainStreamConfig,
) -> Result<(), anyhow::Error> {
    brush_process::burn_init_setup().await;
    run_cli_ui(process, train_stream_config).await
}

/// Ends the process with the outcome of a headless run, skipping the exit
/// handlers. The GPU device and its instance live in statics for the life of
/// the process, so the driver's exit handler would tear the driver down under
/// its own worker threads, which crashes some NVIDIA drivers.
#[cfg(not(target_family = "wasm"))]
pub fn exit_headless(result: Result<(), anyhow::Error>) -> ! {
    let code = match result {
        Ok(()) => 0,
        Err(error) => {
            let _ = writeln!(std::io::stderr(), "Error: {error:?}");
            1
        }
    };
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();
    // SAFETY: `_exit` only ends the process.
    unsafe { libc::_exit(code) }
}

/// Run the CLI: pin the trainer stream to a dedicated [`Actor`] thread,
/// drive either NDJSON progress streaming or the indicatif UI on the main task.
pub async fn run_cli_ui(
    mut process: RunningProcess,
    train_stream_config: TrainStreamConfig,
) -> Result<(), anyhow::Error> {
    if train_stream_config.process_config.json_progress {
        return run_json_cli(process, &train_stream_config).await;
    }

    // Pump the trainer stream from a dedicated Actor thread; the
    // indicatif UI loop below consumes its output on the main task.
    let (tx, mut messages) = mpsc::unbounded_channel();
    let trainer = Actor::new("cli-trainer");
    let training = trainer.run(move || async move {
        while let Some(msg) = process.stream.next().await {
            if tx.send(msg).is_err() {
                break;
            }
        }
    });

    // Hold the actor for the lifetime of the UI loop; dropping it
    // would kill the pump.
    let _trainer = trainer;

    // Initialize the logger with indicatif integration to prevent
    // progress bars from clobbering log output.
    let sp = {
        let mut builder = env_logger::builder();
        builder.target(env_logger::Target::Stdout);
        let logger = builder.build();
        let level = logger.filter();
        let multi = MultiProgress::new();

        LogWrapper::new(multi.clone(), logger)
            .try_init()
            .expect("Failed to initialize logger");
        log::set_max_level(level);

        multi
    };

    log::info!("Compute backend: {:?}", process.device);

    let main_spinner = ProgressBar::new_spinner().with_style(
        ProgressStyle::with_template("{spinner:.blue} {msg}")
            .expect("Invalid indacitif config")
            .tick_strings(&[
                "🖌️      ",
                "█🖌️     ",
                "▓█🖌️    ",
                "░▓█🖌️   ",
                "•░▓█🖌️  ",
                "·•░▓█🖌️ ",
                " ·•░▓🖌️ ",
                "  ·•░🖌️ ",
                "   ·•🖌️ ",
                "    ·🖌️ ",
                "     🖌️ ",
                "    🖌️ █",
                "   🖌️ █▓",
                "  🖌️ █▓░",
                " 🖌️ █▓░•",
                "🖌️ █▓░•·",
                "🖌️ ▓░•· ",
                "🖌️ ░•·  ",
                "🖌️ •·   ",
                "🖌️ ·    ",
                "🖌️      ",
            ]),
    );

    let stats_spinner = ProgressBar::new_spinner().with_style(
        ProgressStyle::with_template("{spinner:.blue} {msg}")
            .expect("Invalid indicatif config")
            .tick_strings(&["ℹ️", "ℹ️"]),
    );

    // Sized once the process emits its final config: the CLI args alone are
    // wrong when a dataset's args.txt is merged in.
    let train_progress = {
        let bar = ProgressBar::new(0)
        .with_style(
            ProgressStyle::with_template(
                "[{elapsed}] {bar:40.cyan/blue} {pos:>7}/{len:7} {msg} ({per_sec}, {eta} remaining)",
            )
            .expect("Invalid indicatif config").progress_chars("◍○○"),
        )
        .with_message("Steps");
        sp.add(bar)
    };

    let main_spinner = sp.add(main_spinner);
    main_spinner.enable_steady_tick(Duration::from_millis(120));

    let eval_spinner = sp.add(
        ProgressBar::new_spinner().with_style(
            ProgressStyle::with_template("{spinner:.blue} {msg}")
                .expect("Invalid indicatif config")
                .tick_strings(&["✅", "✅"]),
        ),
    );

    eval_spinner.set_message("waiting for dataset...");

    let stats_spinner = sp.add(stats_spinner);
    stats_spinner.set_message("Starting up");
    log::info!("Starting up");

    if cfg!(debug_assertions) {
        let _ =
            sp.println("ℹ️  running in debug mode, compile with --release for best performance");
    }

    #[allow(unused_mut)]
    let mut duration = Duration::from_secs(0);
    let mut eval_every = train_stream_config.process_config.eval_every;

    while let Some(msg) = messages.recv().await {
        let _span = trace_span!("CLI UI").entered();

        let msg = match msg {
            Ok(msg) => msg,
            Err(error) => {
                // Don't print the error here. It'll bubble up and be printed as output.
                let _ = sp.println("❌ Encountered an error");
                return Err(error);
            }
        };

        match msg {
            ProcessMessage::NewProcess => {
                main_spinner.set_message("Starting process...");
            }
            ProcessMessage::StartLoading { name, training, .. } => {
                if !training {
                    // Display a big warning saying viewing splats from the CLI doesn't make sense.
                    let _ = sp.println("❌ Only training is supported in the CLI (try passing --with-viewer to view a splat)");
                    break;
                }
                main_spinner.set_message(format!("Loading {name}..."));
            }
            ProcessMessage::SplatsUpdated { .. } => {}
            ProcessMessage::TrainMessage(train) => match train {
                TrainMessage::TrainConfig { config } => {
                    train_progress.set_length(config.train_config.total_iters() as u64);
                    eval_every = config.process_config.eval_every;
                }
                TrainMessage::Dataset { dataset } => {
                    let train_views = dataset.train.views.len();
                    let eval_views = dataset.eval.as_ref().map_or(0, |v| v.views.len());
                    log::info!(
                        "Loaded dataset with {train_views} training, {eval_views} eval views",
                    );
                    main_spinner.set_message(format!(
                        "Loading dataset with {train_views} training, {eval_views} eval views",
                    ));
                    if eval_views > 0 {
                        eval_spinner.set_message(format!(
                            "evaluating {eval_views} views every {eval_every} steps",
                        ));
                    } else {
                        eval_spinner.finish_and_clear();
                    }
                }
                TrainMessage::TrainStep {
                    iter,
                    total_elapsed,
                    lod_progress,
                    ..
                } => {
                    if let Some((lod, total_lods)) = lod_progress {
                        main_spinner.set_message(format!("LOD {lod}/{total_lods}"));
                    } else {
                        main_spinner.set_message("Training");
                    }
                    train_progress.set_position(iter as u64);
                    duration = total_elapsed;
                }
                TrainMessage::RefineStep {
                    cur_splat_count,
                    iter,
                    ..
                } => {
                    stats_spinner.set_message(format!("Current splat count {cur_splat_count}"));
                    log::info!("Refine iter {iter}, {cur_splat_count} splats.");
                }
                TrainMessage::EvalResult {
                    iter,
                    avg_psnr,
                    avg_ssim,
                } => {
                    log::info!("Eval iter {iter}: PSNR {avg_psnr}, ssim {avg_ssim}");

                    eval_spinner.set_message(format!(
                        "Eval iter {iter}: PSNR {avg_psnr}, ssim {avg_ssim}"
                    ));
                }
                TrainMessage::DepthSummary { .. } | TrainMessage::Progress { .. } => {}
                TrainMessage::Exported { iter, path } => {
                    log::info!("Exported iter {iter} to {}", path.display());
                }
                TrainMessage::DoneTraining => {}
            },
            ProcessMessage::DoneLoading => {
                log::info!("Completed loading.");
                main_spinner.set_message("Completed loading");
                stats_spinner.set_message("Completed loading");
            }
            ProcessMessage::Warning { error } => {
                // Alternate form prints the whole anyhow context chain.
                log::warn!("{error:#}");
                sp.println(format!("⚠️: {error:#}"))?;
            }
            #[allow(unreachable_patterns)]
            _ => {}
        }
    }

    // A trainer panic also closes the channel; awaiting the handle re-raises it.
    // Dropping the receiver first ends a pump that is still running.
    drop(messages);
    training.await;

    let duration_secs = Duration::from_secs(duration.as_secs());
    let _ = sp.println(format!(
        "Training took {}",
        humantime::format_duration(duration_secs)
    ));

    log::info!(
        "Done training! Took {:?}.",
        humantime::format_duration(duration_secs)
    );

    Ok(())
}

/// Machine-readable NDJSON progress driver for sidecar orchestration (e.g. Tauri).
/// Routes all human logs strictly to `stderr` so `stdout` carries only valid NDJSON lines.
async fn run_json_cli(
    mut process: RunningProcess,
    train_stream_config: &TrainStreamConfig,
) -> Result<(), anyhow::Error> {
    let mut builder = env_logger::builder();
    builder.target(env_logger::Target::Stderr);
    let _ = builder.try_init();

    let (tx, mut messages) = mpsc::unbounded_channel();
    let trainer = Actor::new("cli-trainer");
    let training = trainer.run(move || async move {
        while let Some(msg) = process.stream.next().await {
            if tx.send(msg).is_err() {
                break;
            }
        }
    });
    let _trainer = trainer;

    log::info!("Compute backend: {:?}", process.device);

    let mut total_iters = train_stream_config.train_config.total_iters();
    let mut final_splats = 0usize;
    let mut duration = Duration::from_secs(0);
    let mut done_emitted = false;

    while let Some(msg) = messages.recv().await {
        let msg = msg?;

        match msg {
            ProcessMessage::StartLoading { training, .. } => {
                if !training {
                    anyhow::bail!(
                        "Only training is supported in headless CLI mode (pass --with-viewer to view a splat)"
                    );
                }
            }
            ProcessMessage::SplatsUpdated { num_splats, .. } => {
                final_splats = num_splats as usize;
            }
            ProcessMessage::TrainMessage(train) => match train {
                TrainMessage::TrainConfig { config } => {
                    total_iters = config.train_config.total_iters();
                    emit_json_event(&JsonEvent::Config {
                        vram_budget_mb: config.process_config.vram_budget_mb,
                        max_resolution: config.load_config.max_resolution,
                        max_splats: config.train_config.max_splats,
                        sh_degree: config.model_config.sh_degree,
                        depth_enabled: config.train_config.depth_loss_weight > 0.0,
                    });
                }
                TrainMessage::DepthSummary {
                    matched,
                    total_views,
                    calibrated,
                    scale,
                } => {
                    emit_json_event(&JsonEvent::DepthInit {
                        matched,
                        total_views,
                        calibrated,
                        scale: if scale.is_finite() { scale } else { 1.0 },
                    });
                }
                TrainMessage::Progress {
                    iter,
                    total_iters: msg_total,
                    splats,
                    loss,
                    rgb_loss,
                    depth_loss,
                    elapsed,
                } => {
                    total_iters = msg_total;
                    final_splats = splats;
                    duration = elapsed;
                    emit_json_event(&JsonEvent::Progress {
                        iter,
                        total_iters: msg_total,
                        splats,
                        loss,
                        rgb_loss,
                        depth_loss,
                        elapsed_sec: elapsed.as_secs_f64(),
                    });
                }
                TrainMessage::TrainStep { total_elapsed, .. } => {
                    duration = total_elapsed;
                }
                TrainMessage::RefineStep {
                    cur_splat_count,
                    iter,
                } => {
                    final_splats = cur_splat_count as usize;
                    log::info!("Refine iter {iter}, {cur_splat_count} splats.");
                }
                TrainMessage::Exported { iter, path } => {
                    emit_json_event(&JsonEvent::Export {
                        iter,
                        path: path.to_string_lossy().into_owned(),
                    });
                }
                TrainMessage::EvalResult {
                    iter,
                    avg_psnr,
                    avg_ssim,
                } => {
                    log::info!("Eval iter {iter}: PSNR {avg_psnr}, ssim {avg_ssim}");
                }
                TrainMessage::DoneTraining => {
                    emit_json_event(&JsonEvent::Done {
                        total_iters,
                        final_splats,
                        elapsed_sec: duration.as_secs_f64(),
                    });
                    done_emitted = true;
                }
                TrainMessage::Dataset { dataset } => {
                    let train_views = dataset.train.views.len();
                    let eval_views = dataset.eval.as_ref().map_or(0, |v| v.views.len());
                    log::info!(
                        "Loaded dataset with {train_views} training, {eval_views} eval views"
                    );
                }
            },
            ProcessMessage::Warning { error } => {
                log::warn!("{error:#}");
            }
            ProcessMessage::NewProcess | ProcessMessage::DoneLoading => {}
        }
    }

    drop(messages);
    training.await;

    if !done_emitted {
        emit_json_event(&JsonEvent::Done {
            total_iters,
            final_splats,
            elapsed_sec: duration.as_secs_f64(),
        });
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[test]
    fn parses_source_and_overrides() {
        let cli = Cli::try_parse_from([
            "brush-cli",
            "some/dataset/path",
            "--total-train-iters",
            "50",
            "--eval-split-every",
            "2",
            "--max-resolution",
            "512",
            "--sh-degree",
            "2",
            "--seed",
            "7",
        ])
        .unwrap();

        std::assert_matches!(
            &cli.source,
            Some(DataSource::Path(p)) if p == "some/dataset/path");
        // Passing a source flips the viewer default off.
        assert!(!cli.with_viewer);

        let ts = &cli.train_stream;
        assert_eq!(ts.train_config.total_train_iters, 50);
        assert_eq!(ts.train_config.total_iters(), 50); // No LOD levels by default.
        assert_eq!(ts.load_config.eval_split_every, Some(2));
        assert_eq!(ts.load_config.max_resolution, 512);
        assert_eq!(ts.model_config.sh_degree, 2);
        assert_eq!(ts.process_config.seed, 7);

        // A source without a viewer is a valid combination.
        assert!(cli.validate().is_ok());
    }

    #[test]
    fn parses_url_source() {
        let cli = Cli::try_parse_from(["brush-cli", "https://example.com/data.zip"]).unwrap();
        std::assert_matches!(
            &cli.source,
            Some(DataSource::Url(u)) if u == "https://example.com/data.zip");
    }

    #[test]
    fn defaults_to_viewer_without_source() {
        let cli = Cli::try_parse_from(["brush-cli"]).unwrap();
        assert!(cli.source.is_none());
        assert!(cli.with_viewer);
        // Viewer without a source is valid (brush-app's default mode).
        assert!(cli.validate().is_ok());
    }

    #[test]
    fn viewer_flag_with_source() {
        let cli = Cli::try_parse_from(["brush-cli", "some/path", "--with-viewer"]).unwrap();
        assert!(cli.with_viewer);
        assert!(cli.source.is_some());
        assert!(cli.validate().is_ok());
    }

    #[test]
    fn validate_rejects_headless_without_source() {
        let mut cli = Cli::try_parse_from(["brush-cli"]).unwrap();
        cli.with_viewer = false;
        let Err(err) = cli.validate() else {
            panic!("expected validation error")
        };
        assert_eq!(err.kind(), ErrorKind::MissingRequiredArgument);
    }

    #[test]
    fn rejects_unknown_flag() {
        assert!(Cli::try_parse_from(["brush-cli", "--not-a-real-flag"]).is_err());
    }

    #[test]
    fn parses_json_progress_and_vram_budget_flags() {
        let cli = Cli::try_parse_from([
            "brush-cli",
            "some/dataset",
            "--json-progress",
            "--json-progress-every",
            "25",
            "--vram-budget-mb",
            "5200",
        ])
        .unwrap();
        assert!(cli.train_stream.process_config.json_progress);
        assert_eq!(cli.train_stream.process_config.json_progress_every, 25);
        assert_eq!(cli.train_stream.process_config.vram_budget_mb, Some(5200));

        // Zero cadence or zero VRAM budget must be rejected.
        assert!(
            Cli::try_parse_from(["brush-cli", "some/dataset", "--json-progress-every", "0"])
                .is_err()
        );
        assert!(
            Cli::try_parse_from(["brush-cli", "some/dataset", "--vram-budget-mb", "0"]).is_err()
        );
    }

    #[test]
    fn json_events_match_expected_ndjson_schema() {
        let cfg = serde_json::to_string(&JsonEvent::Config {
            vram_budget_mb: Some(5200),
            max_resolution: 1280,
            max_splats: 1_500_000,
            sh_degree: 2,
            depth_enabled: true,
        })
        .unwrap();
        assert_eq!(
            cfg,
            r#"{"type":"config","vram_budget_mb":5200,"max_resolution":1280,"max_splats":1500000,"sh_degree":2,"depth_enabled":true}"#
        );

        let depth = serde_json::to_string(&JsonEvent::DepthInit {
            matched: 40,
            total_views: 42,
            calibrated: true,
            scale: 1.5,
        })
        .unwrap();
        assert_eq!(
            depth,
            r#"{"type":"depth_init","matched":40,"total_views":42,"calibrated":true,"scale":1.5}"#
        );

        let prog = serde_json::to_string(&JsonEvent::Progress {
            iter: 50,
            total_iters: 1000,
            splats: 12000,
            loss: 0.25,
            rgb_loss: 0.2,
            depth_loss: 0.5,
            elapsed_sec: 1.25,
        })
        .unwrap();
        assert_eq!(
            prog,
            r#"{"type":"progress","iter":50,"total_iters":1000,"splats":12000,"loss":0.25,"rgb_loss":0.2,"depth_loss":0.5,"elapsed_sec":1.25}"#
        );

        let exp = serde_json::to_string(&JsonEvent::Export {
            iter: 1000,
            path: "out/export_1000.ply".to_owned(),
        })
        .unwrap();
        assert_eq!(exp, r#"{"type":"export","iter":1000,"path":"out/export_1000.ply"}"#);

        let done = serde_json::to_string(&JsonEvent::Done {
            total_iters: 1000,
            final_splats: 45000,
            elapsed_sec: 42.5,
        })
        .unwrap();
        assert_eq!(
            done,
            r#"{"type":"done","total_iters":1000,"final_splats":45000,"elapsed_sec":42.5}"#
        );
    }
}
