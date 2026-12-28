// © Copyright 2026 Topher Cawlfield
// SPDX-License-Identifier: Apache-2.0

//! The egui front end: controls on the left, results and ballots on the
//! right, the issue space in the middle. The election is re-run every frame; even at 200
//! voters that's far cheaper than the drawing. A Yee map takes thousands, so
//! it may be filled in over several frames.

use eframe::egui::{self, Color32, ColorImage, TextureHandle, TextureOptions};

use crate::canvas::issue_space;
use crate::controls;
use crate::counts;
use crate::scene::{Outcome, Scene};
use crate::symbols::{COLORS, chip};
use crate::voter_tables::{Hover, ballot_table, utility_window};
use crate::yee::{self, YeeMap, YeeTarget};

/// The width of the controls' panel, on the left.
const CONTROLS_WIDTH: f32 = 268.0;
/// How long each frame may spend filling in a Yee map.
const YEE_BUDGET: web_time::Duration = web_time::Duration::from_millis(12);
/// How strongly a Yee map colors the space behind the dots.
const YEE_OPACITY: f32 = 0.3;

pub struct App {
    scene: Scene,
    hover: Option<Hover>,
    /// What the Yee map moves, if one is wanted.
    yee_target: Option<YeeTarget>,
    /// The latest map, possibly unfinished, and its picture.
    yee: Option<(YeeMap, TextureHandle)>,
    /// Whether the utility matrix's window is open.
    show_utilities: bool,
}

impl App {
    pub fn new(_cc: &eframe::CreationContext<'_>) -> Self {
        App {
            scene: Scene::default(),
            hover: None,
            yee_target: None,
            yee: None,
            show_utilities: false,
        }
    }

    /// Start, continue or drop the Yee map. It's redrawn from scratch
    /// whenever the scene changes, even in the middle of a drag. The old
    /// picture stays until the new map covers the space, so a drag that
    /// interrupts it every frame doesn't make it flicker.
    fn update_yee(&mut self, ctx: &egui::Context) {
        let Some(target) = self.yee_target.filter(|_| self.scene.can_run()) else {
            self.yee = None;
            return;
        };
        let (map, texture) = self.yee.get_or_insert_with(|| {
            let map = YeeMap::new(&self.scene, target);
            let texture = ctx.load_texture("yee", yee_image(&map), TextureOptions::LINEAR);
            (map, texture)
        });
        if !map.is_of(&self.scene, target) {
            *map = YeeMap::new(&self.scene, target);
        }
        if map.is_done() {
            return;
        }
        let start = web_time::Instant::now();
        map.refine(|| start.elapsed() < YEE_BUDGET);
        if map.is_covered() {
            texture.set(yee_image(map), TextureOptions::LINEAR);
        }
        // To show what's new, and to go on if there's more to do.
        ctx.request_repaint();
    }
}

/// A Yee map as a picture, a pixel per lattice point: the winner's color,
/// faded, or nothing where the map isn't filled in yet.
fn yee_image(map: &YeeMap) -> ColorImage {
    let mut image = ColorImage::filled([yee::SIDE, yee::SIDE], Color32::TRANSPARENT);
    for row in 0..yee::SIDE {
        for col in 0..yee::SIDE {
            if let Some(winner) = map.winner_at(col, row) {
                image[(col, row)] = COLORS[winner].gamma_multiply(YEE_OPACITY);
            }
        }
    }
    image
}

/// How far the Yee map has got, for showing below its menu.
fn yee_status(map: &YeeMap) -> String {
    let state = if map.is_done() { "" } else { ", computing..." };
    format!("{} elections{state}", map.elections())
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let before = self.scene.clone();
        egui::Panel::left("controls")
            .resizable(false)
            .default_size(CONTROLS_WIDTH)
            .show(ui, |ui| {
                // First, at the bottom, so the controls get the height left.
                egui::Panel::bottom("about")
                    .resizable(false)
                    .show(ui, controls::about);
                let status = self.yee.as_ref().map(|(map, _)| yee_status(map));
                egui::ScrollArea::vertical().show(ui, |ui| {
                    controls::show(
                        ui,
                        &mut self.scene,
                        &mut self.yee_target,
                        status,
                        &mut self.show_utilities,
                    );
                });
            });

        let outcome = self.scene.can_run().then(|| self.scene.run());
        let mut hover = None;
        egui::Panel::right("results")
            .default_size(380.0)
            .show(ui, |ui| {
                match &outcome {
                    Some(outcome) => {
                        results(ui, outcome);
                        ui.separator();
                        // The counts first, at the bottom, so the ballot table
                        // can take whatever height is left.
                        let method = self.scene.method;
                        if !outcome.rounds.is_empty() || outcome.pairwise.is_some() {
                            // At most a little over half the height, so the
                            // ballots keep the rest.
                            let max_height = 0.55 * ui.available_height();
                            egui::Panel::bottom("counts")
                                .resizable(false)
                                .show(ui, |ui| {
                                    egui::ScrollArea::vertical()
                                        .id_salt("counts")
                                        .max_height(max_height)
                                        .min_scrolled_height(max_height)
                                        .show(ui, |ui| {
                                            counts::show(ui, outcome, method, self.hover);
                                        });
                                });
                        }
                        hover = ballot_table(ui, outcome, self.scene.method, self.hover);
                    }
                    None => {
                        ui.label("Give some faction a nonzero popularity to hold an election.");
                    }
                }
            });
        // Before the canvas, so that it knows of a voter hovered here.
        if let Some(outcome) = &outcome {
            let open = &mut self.show_utilities;
            hover = hover.or(utility_window(ui.ctx(), open, outcome, self.hover));
        }
        egui::CentralPanel::default().show(ui, |ui| {
            let texture = self.yee.as_ref().map(|(_, texture)| texture);
            let yee = self.yee_target.zip(texture);
            let canvas_hover = issue_space(
                ui,
                &mut self.scene,
                outcome.as_ref(),
                hover,
                yee,
                self.show_utilities,
            );
            hover = hover.or(canvas_hover);
        });

        self.update_yee(ui.ctx());

        // Drags and hovers show up in the next frame; ask for it.
        if self.scene != before || hover != self.hover {
            ui.ctx().request_repaint();
        }
        self.hover = hover;
    }
}

fn results(ui: &mut egui::Ui, outcome: &Outcome) {
    ui.horizontal(|ui| {
        ui.heading("Winner:");
        ui.heading(chip(outcome.winner()));
    });
    match &outcome.totals {
        // The counts below say how it was decided.
        _ if !outcome.rounds.is_empty() || outcome.pairwise.is_some() => {}
        Some(totals) => {
            let top = totals.iter().max();
            if totals.iter().filter(|&t| Some(t) == top).count() > 1 {
                ui.label("Tied for the most; a coin toss decided.");
            }
        }
        None => {
            ui.horizontal_wrapped(|ui| {
                for &(ifac, score) in &outcome.standings {
                    ui.label(chip(ifac));
                    ui.label(format!("{score}"));
                    ui.add_space(8.0);
                }
            });
        }
    }
}
