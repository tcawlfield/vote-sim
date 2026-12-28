// © Copyright 2026 Topher Cawlfield
// SPDX-License-Identifier: Apache-2.0

//! The egui front end: controls on top, results and ballots on the right, the
//! issue space in the middle. The election is re-run every frame; even at 200
//! voters that's far cheaper than the drawing. A Yee map takes thousands, so
//! it may be filled in over several frames.

use eframe::egui::{self, Atoms, Color32, ColorImage, IntoAtoms, TextureHandle, TextureOptions};

use crate::canvas::issue_space;
use crate::counts;
use crate::scene::{Faction, MAX_VOTERS, MethodChoice, Outcome, Scene};
use crate::symbols::{self, COLORS, MAX_CANDIDATES, NAMES, chip};
use crate::voter_tables::{Hover, ballot_table, utility_window};
use crate::yee::{self, YeeMap, YeeTarget};

/// Where a new candidate (and its faction's center) goes when one is added.
const NEW_FACTION_SPOTS: [[f64; 2]; MAX_CANDIDATES] = [
    [-0.5, 0.2],
    [0.1, -0.1],
    [0.6, 0.4],
    [-0.3, -0.6],
    [0.5, -0.5],
    [0.0, 0.7],
];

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

/// A Yee map choice as its menu shows it.
fn yee_label(target: Option<YeeTarget>) -> Atoms<'static> {
    match target {
        None => "Off".into_atoms(),
        Some(YeeTarget::Voters(ifac)) => (symbols::atom(ifac), "voters").into_atoms(),
        Some(YeeTarget::Candidate(ifac)) => format!("Candidate {}", NAMES[ifac]).into_atoms(),
    }
}

/// How far the Yee map has got, for showing beside its menu.
fn yee_status(map: &YeeMap) -> String {
    let state = if map.is_done() { "" } else { ", computing..." };
    format!("{} elections{state}", map.elections())
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let before = self.scene.clone();
        egui::Panel::top("controls").show(ui, |ui| {
            let status = self.yee.as_ref().map(|(map, _)| yee_status(map));
            controls(
                ui,
                &mut self.scene,
                &mut self.yee_target,
                status,
                &mut self.show_utilities,
            );
        });

        let outcome = self.scene.can_run().then(|| self.scene.run());
        let mut hover = None;
        egui::Panel::right("results")
            .default_size(380.0)
            .show(ui, |ui| {
                factions_editor(ui, &mut self.scene);
                ui.separator();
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

fn controls(
    ui: &mut egui::Ui,
    scene: &mut Scene,
    yee_target: &mut Option<YeeTarget>,
    yee_status: Option<String>,
    show_utilities: &mut bool,
) {
    ui.horizontal_wrapped(|ui| {
        egui::ComboBox::from_label("Method")
            .selected_text(scene.method.label())
            .show_ui(ui, |ui| {
                for method in MethodChoice::ALL {
                    ui.selectable_value(&mut scene.method, method, method.label());
                }
            });
        ui.separator();

        let mut ncand = scene.factions.len();
        ui.add(egui::Slider::new(&mut ncand, 2..=MAX_CANDIDATES).text("candidates"));
        scene.factions.truncate(ncand);
        while scene.factions.len() < ncand {
            let spot = NEW_FACTION_SPOTS[scene.factions.len()];
            scene.factions.push(Faction {
                candidate: spot,
                voter_center: spot,
                popularity: 0.0,
            });
        }
        ui.separator();

        ui.add(
            egui::Slider::new(&mut scene.nvtr, 2..=MAX_VOTERS)
                .logarithmic(true)
                .text("voters"),
        );
        ui.add(egui::Slider::new(&mut scene.voter_spread, 0.0..=0.8).text("spread"));
        ui.checkbox(&mut scene.symmetric_voters, "symmetric");
        if ui.button("New voters").clicked() {
            scene.seed += 1;
        }
        ui.separator();

        let choices = YeeTarget::choices(scene);
        *yee_target = yee_target.filter(|target| choices.contains(target));
        egui::ComboBox::from_label("Yee map")
            .selected_text(yee_label(*yee_target))
            .show_ui(ui, |ui| {
                for choice in std::iter::once(None).chain(choices.into_iter().map(Some)) {
                    ui.selectable_value(yee_target, choice, yee_label(choice));
                }
            })
            .response
            .on_hover_text(
                "Color the space by who would win if this moved there, \
                 everything else staying put.",
            );
        if let Some(status) = yee_status {
            ui.weak(status);
        }
        ui.separator();

        ui.checkbox(show_utilities, "Utilities")
            .on_hover_text("Show how much each voter likes each candidate.");
    });
}

fn factions_editor(ui: &mut egui::Ui, scene: &mut Scene) {
    ui.heading("Voter factions");
    ui.label("Drag a faction's center (a ringed symbol) or a candidate (a letter).");
    egui::Grid::new("factions").show(ui, |ui| {
        for (ifac, faction) in scene.factions.iter_mut().enumerate() {
            symbols::show(ui, ifac);
            ui.add(egui::Slider::new(&mut faction.popularity, 0.0..=3.0).text("popularity"));
            ui.end_row();
        }
    });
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
