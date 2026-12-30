use anyhow::Error;
use brush_async::Actor;
use brush_process::config::TrainStreamConfig;
use brush_process::message::{ProcessMessage, TrainMessage};
use brush_render::gaussian_splats::Splats;
use egui::RichText;
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender};
use web_time::Duration;

use crate::ui::UiMode;
use crate::ui::panels::AppPane;
use crate::ui::ui_process::UiProcess;

pub struct TrainingPanel {
    train_progress: Option<u32>,
    last_train_step: Option<(Duration, u32)>,
    train_iter_per_s: f32,
    iter_per_s_samples: u32,
    train_config: Option<TrainStreamConfig>,
    manual_export_iters: Vec<u32>,
    export_channel: (UnboundedSender<Error>, UnboundedReceiver<Error>),
    training_done: bool,
    lod_progress: Option<(u32, u32)>,
    // Owns the export worker thread. One Actor for the whole panel
    // lifetime; export clicks just queue more work on it.
    export_actor: Actor,
}

impl Default for TrainingPanel {
    fn default() -> Self {
        Self {
            train_progress: None,
            last_train_step: None,
            train_iter_per_s: 0.0,
            iter_per_s_samples: 0,
            train_config: None,
            manual_export_iters: Vec::new(),
            export_channel: tokio::sync::mpsc::unbounded_channel(),
            training_done: false,
            lod_progress: None,
            export_actor: Actor::new("training-panel-export"),
        }
    }
}

impl TrainingPanel {
    fn reset(&mut self) {
        self.train_progress = None;
        self.last_train_step = None;
        self.train_iter_per_s = 0.0;
        self.iter_per_s_samples = 0;
        self.train_config = None;
        self.manual_export_iters.clear();
        self.training_done = false;
        self.lod_progress = None;
    }

    fn on_train_message(&mut self, message: &TrainMessage) {
        match message {
            TrainMessage::TrainConfig { config } => {
                self.train_config = Some(*config.clone());
            }
            TrainMessage::TrainStep {
                iter,
                total_elapsed,
                lod_progress,
            } => {
                self.train_progress = Some(*iter);
                self.lod_progress = *lod_progress;

                if let Some((last_elapsed, last_iter)) = self.last_train_step
                    && let Some(elapsed_diff) = total_elapsed.checked_sub(last_elapsed)
                {
                    let iter_diff = iter - last_iter;
                    if iter_diff > 0 && elapsed_diff.as_secs_f32() > 0.0 {
                        let current_iter_per_s = iter_diff as f32 / elapsed_diff.as_secs_f32();
                        let smoothing = (self.iter_per_s_samples as f32 / 20.0).min(1.0) * 0.95;
                        self.train_iter_per_s = smoothing * self.train_iter_per_s
                            + (1.0 - smoothing) * current_iter_per_s;
                        self.iter_per_s_samples += 1;
                    }
                }
                self.last_train_step = Some((*total_elapsed, *iter));
            }
            TrainMessage::DoneTraining => {
                self.training_done = true;
                self.lod_progress = None;
            }
            _ => {}
        }
    }
}

async fn export(
    splat: Splats,
    up_axis: Option<glam::Vec3>,
    units_per_meter: f32,
) -> Result<(), Error> {
    // Training runs in metres; write the file back in the dataset's units.
    let data = brush_serde::splat_to_ply(splat.scaled(units_per_meter), up_axis).await?;
    rrfd::save_file("export.ply", data).await?;
    Ok(())
}

const PIN_STEM: f32 = 5.0;
const PIN_RADIUS: f32 = 3.5;
const PIN_HOVER_RADIUS: f32 = 4.5;

fn draw_pin(
    ui: &egui::Ui,
    x: f32,
    row_top: f32,
    color: egui::Color32,
    filled: bool,
    tooltip: &str,
) {
    let pin_total_height = PIN_STEM + PIN_RADIUS * 2.0;
    let hit_rect = egui::Rect::from_min_max(
        egui::pos2(x - 6.0, row_top),
        egui::pos2(x + 6.0, row_top + pin_total_height + 2.0),
    );
    let response = ui.interact(hit_rect, ui.scope_id().with(tooltip), egui::Sense::hover());
    let radius = if response.hovered() {
        PIN_HOVER_RADIUS
    } else {
        PIN_RADIUS
    };

    let stem_bottom = row_top + PIN_STEM;
    ui.painter().line_segment(
        [egui::pos2(x, row_top), egui::pos2(x, stem_bottom)],
        egui::Stroke::new(1.5, color),
    );

    let circle_center = egui::pos2(x, stem_bottom + radius);
    ui.painter()
        .circle_stroke(circle_center, radius, egui::Stroke::new(1.5, color));
    if filled {
        ui.painter()
            .circle_filled(circle_center, radius * 0.5, color);
    }

    response.on_hover_text(tooltip);
}

impl AppPane for TrainingPanel {
    fn title(&self) -> egui::WidgetText {
        "Training".into()
    }

    fn is_visible(&self, process: &UiProcess) -> bool {
        process.ui_mode() == UiMode::Default && process.is_training()
    }

    fn on_message(&mut self, message: &ProcessMessage, _process: &UiProcess) {
        match message {
            ProcessMessage::NewProcess => {
                self.reset();
            }
            ProcessMessage::TrainMessage(msg) => {
                self.on_train_message(msg);
            }
            _ => {}
        }
    }

    fn inner_margin(&self) -> f32 {
        6.0
    }

    fn top_bar_right_ui(&mut self, ui: &mut egui::Ui, _process: &UiProcess) {
        let text_color = ui.visuals().strong_text_color();

        // Show iter/s and ETA
        if self.train_iter_per_s > 0.0
            && let Some(iter) = self.train_progress
            && let Some(tc) = self.train_config.as_ref()
        {
            let remaining_iters = tc.train_config.total_iters().saturating_sub(iter);
            let remaining_secs = (remaining_iters as f32 / self.train_iter_per_s) as u64;
            let remaining = Duration::from_secs(remaining_secs);

            ui.label(
                RichText::new(format!(
                    "{:.0} it/s  ETA {}",
                    self.train_iter_per_s,
                    humantime::format_duration(remaining)
                ))
                .size(12.0)
                .color(text_color),
            );
            ui.add_space(8.0);
        }

        // Show training elapsed time
        if let Some((elapsed, _)) = self.last_train_step {
            // Truncate to seconds for human-friendly display
            let elapsed_secs = Duration::from_secs(elapsed.as_secs());
            ui.label(
                RichText::new(format!(
                    "{} elapsed",
                    humantime::format_duration(elapsed_secs)
                ))
                .size(12.0)
                .color(text_color),
            );
            ui.add_space(4.0);
        }
    }

    fn ui(&mut self, ui: &mut egui::Ui, process: &UiProcess) {
        // Show progress bar as soon as settings are available, even before first train step
        let iter = self.train_progress.unwrap_or(0);
        let total = self
            .train_config
            .as_ref()
            .map_or(0, |tc| tc.train_config.total_iters());

        if iter == 0 && total == 0 {
            ui.centered_and_justified(|ui| {
                ui.label(
                    RichText::new("Waiting for training to start")
                        .size(14.0)
                        .color(egui::Color32::from_rgb(140, 140, 140))
                        .italics(),
                );
            });
            return;
        };

        let progress = iter as f32 / total as f32;
        let is_complete = self.training_done;
        let padding = 8.0;

        // Buttons row above progress bar
        ui.horizontal(|ui| {
            if !is_complete {
                let paused = process.is_train_paused();
                let icon = if paused { "⏵" } else { "⏸" };
                let btn_color = if paused {
                    egui::Color32::from_rgb(70, 70, 75)
                } else {
                    egui::Color32::from_rgb(70, 130, 180)
                };

                if ui
                    .add(
                        egui::Button::new(
                            RichText::new(icon).size(14.0).color(egui::Color32::WHITE),
                        )
                        .min_size(egui::vec2(28.0, 20.0))
                        .corner_radius(6.0)
                        .fill(btn_color),
                    )
                    .on_hover_text(if paused {
                        "Resume training"
                    } else {
                        "Pause training"
                    })
                    .clicked()
                {
                    process.set_train_paused(!paused);
                }
            }

            if process.is_training() {
                // Right-align export button
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    // Make export button more prominent when training is complete
                    let (button_text, button_color) = if is_complete {
                        ("Export", egui::Color32::from_rgb(60, 160, 60))
                    } else {
                        ("Export", egui::Color32::from_rgb(80, 140, 80))
                    };
                    if ui
                        .add(
                            egui::Button::new(
                                RichText::new(button_text)
                                    .size(12.0)
                                    .color(egui::Color32::WHITE),
                            )
                            .min_size(egui::vec2(55.0, 20.0))
                            .corner_radius(6.0)
                            .fill(button_color),
                        )
                        .on_hover_text(if is_complete {
                            "Export trained model"
                        } else {
                            "Export current model"
                        })
                        .clicked()
                    {
                        if !is_complete {
                            self.manual_export_iters.push(iter);
                        }
                        let sender = self.export_channel.0.clone();
                        let ctx = ui.ctx().clone();
                        let Some(splats) = process.current_splats().latest() else {
                            return;
                        };
                        let up_axis = process.up_axis();
                        let units_per_meter = self
                            .train_config
                            .as_ref()
                            .map_or(1.0, |c| c.load_config.units_per_meter);

                        self.export_actor
                            .run(move || async move {
                                if let Err(e) = export(splats, up_axis, units_per_meter).await {
                                    let _ = sender.send(e);
                                    ctx.request_repaint();
                                }
                            })
                            .detach();
                    }
                });
            }
        });

        ui.add_space(4.0);

        // Progress bar
        let bar_rect = ui
            .add(
                egui::ProgressBar::new(progress)
                    .desired_width(ui.available_width().max(1.0))
                    .desired_height(20.0)
                    .fill(if is_complete {
                        egui::Color32::from_rgb(100, 200, 100)
                    } else {
                        ui.visuals().selection.bg_fill
                    }),
            )
            .rect;

        // Draw export pins on the progress bar
        if let Some(config) = &self.train_config {
            let export_every = config.process_config.export_every;
            let export_color = egui::Color32::from_rgb(100, 150, 255);
            let manual_export_color = egui::Color32::from_rgb(100, 200, 100);
            let next_export = ((iter / export_every) + 1) * export_every;
            let row_top = bar_rect.bottom() - 3.0;

            let tc = &config.train_config;
            let training_steps = tc.total_train_iters;
            let lod_levels = tc.lod_levels;
            let lod_refine_steps = tc.lod_refine_steps;

            let mut export_iter = export_every;
            while export_iter <= training_steps {
                let x = bar_rect.left() + (export_iter as f32 / total as f32) * bar_rect.width();
                let completed = iter >= export_iter;
                let is_next = export_iter == next_export;
                let alpha = if completed || is_next { 1.0 } else { 0.4 };

                draw_pin(
                    ui,
                    x,
                    row_top,
                    export_color.gamma_multiply(alpha),
                    completed,
                    &format!("Auto-save at iteration {export_iter}"),
                );
                export_iter += export_every;
            }

            if lod_levels > 0 {
                let lod_color = egui::Color32::from_rgb(220, 160, 60);
                for lod in 1..=lod_levels {
                    let boundary = training_steps + lod * lod_refine_steps;
                    if boundary == 0
                        || boundary > tc.total_iters()
                        || boundary % export_every == 0 && boundary <= training_steps
                    {
                        continue;
                    }
                    let x = bar_rect.left() + (boundary as f32 / total as f32) * bar_rect.width();
                    let completed = iter >= boundary;
                    let alpha = if completed { 1.0 } else { 0.4 };
                    let label = format!("LOD {lod} export at iteration {boundary}");
                    draw_pin(
                        ui,
                        x,
                        row_top,
                        lod_color.gamma_multiply(alpha),
                        completed,
                        &label,
                    );
                }
            }

            for &manual_iter in &self.manual_export_iters {
                let x = bar_rect.left() + (manual_iter as f32 / total as f32) * bar_rect.width();
                draw_pin(
                    ui,
                    x,
                    row_top,
                    manual_export_color,
                    true,
                    &format!("Manual save at iteration {manual_iter}"),
                );
            }
        }

        // Progress text overlay - right aligned
        let text_color = egui::Color32::WHITE;

        let bar_text = if is_complete {
            "Complete!".to_owned()
        } else if let Some((lod, total_lods)) = self.lod_progress {
            format!("{iter}/{total} (LOD {lod}/{total_lods})")
        } else {
            format!("{iter}/{total}")
        };
        ui.painter().text(
            egui::pos2(bar_rect.right() - padding, bar_rect.center().y),
            egui::Align2::RIGHT_CENTER,
            bar_text,
            egui::FontId::new(12.0, egui::FontFamily::Proportional),
            text_color,
        );
    }
}
