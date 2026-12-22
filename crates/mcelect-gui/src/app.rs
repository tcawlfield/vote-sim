// © Copyright 2026 Topher Cawlfield
// SPDX-License-Identifier: Apache-2.0

//! The egui front end: controls on top, results and ballots on the right, the
//! issue space in the middle. The election is re-run every frame; at 64 voters
//! that's far cheaper than the drawing.

use eframe::egui::{self, Align, Color32, Pos2, Rect, RichText, Sense, Stroke, Vec2};
use egui_extras::{Column, TableBuilder};

use crate::scene::{Faction, MAX_VOTERS, MethodChoice, Outcome, Scene};

/// One color and letter per candidate (and its faction).
const COLORS: [Color32; 6] = [
    Color32::from_rgb(0x1f, 0x77, 0xb4),
    Color32::from_rgb(0xd6, 0x27, 0x28),
    Color32::from_rgb(0x2c, 0xa0, 0x2c),
    Color32::from_rgb(0x94, 0x67, 0xbd),
    Color32::from_rgb(0xff, 0x7f, 0x0e),
    Color32::from_rgb(0x8c, 0x56, 0x4b),
];
const NAMES: [&str; 6] = ["A", "B", "C", "D", "E", "F"];
const MAX_CANDIDATES: usize = COLORS.len();

/// Where a new candidate (and its voters) goes when one is added.
const NEW_FACTION_SPOTS: [[f64; 2]; MAX_CANDIDATES] = [
    [-0.5, 0.2],
    [0.1, -0.1],
    [0.6, 0.4],
    [-0.3, -0.6],
    [0.5, -0.5],
    [0.0, 0.7],
];

const VOTER_RADIUS: f32 = 3.5;
const CANDIDATE_RADIUS: f32 = 10.0;
const CENTER_RADIUS: f32 = 7.0;

/// A voter under the pointer, on the canvas or in the ballot table.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Hover {
    voter: usize,
    /// Hovered on the canvas, so the table should scroll to it.
    from_canvas: bool,
}

pub struct App {
    scene: Scene,
    hover: Option<Hover>,
}

impl App {
    pub fn new(_cc: &eframe::CreationContext<'_>) -> Self {
        App {
            scene: Scene::default(),
            hover: None,
        }
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let before = self.scene.clone();
        egui::Panel::top("controls").show(ui, |ui| controls(ui, &mut self.scene));

        let outcome = self.scene.can_run().then(|| self.scene.run());
        let mut hover = None;
        egui::Panel::right("results")
            .default_size(320.0)
            .show(ui, |ui| {
                factions_editor(ui, &mut self.scene);
                ui.separator();
                match &outcome {
                    Some(outcome) => {
                        results(ui, outcome);
                        ui.separator();
                        hover = ballot_table(ui, outcome, self.hover);
                    }
                    None => {
                        ui.label("Give some faction a nonzero popularity to hold an election.");
                    }
                }
            });
        egui::CentralPanel::default().show(ui, |ui| {
            let canvas_hover = issue_space(ui, &mut self.scene, outcome.as_ref(), hover);
            hover = hover.or(canvas_hover);
        });

        // Drags and hovers show up in the next frame; ask for it.
        if self.scene != before || hover != self.hover {
            ui.ctx().request_repaint();
        }
        self.hover = hover;
    }
}

fn controls(ui: &mut egui::Ui, scene: &mut Scene) {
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
                popularity: 1.0,
            });
        }
        ui.separator();

        ui.add(egui::Slider::new(&mut scene.nvtr, 2..=MAX_VOTERS).text("voters"));
        ui.add(egui::Slider::new(&mut scene.voter_spread, 0.0..=0.8).text("spread"));
        ui.checkbox(&mut scene.symmetric_voters, "symmetric");
        if ui.button("New voters").clicked() {
            scene.seed += 1;
        }
    });
}

fn factions_editor(ui: &mut egui::Ui, scene: &mut Scene) {
    ui.heading("Factions");
    ui.label("Drag a candidate (filled) or its voters' center (ring).");
    egui::Grid::new("factions").show(ui, |ui| {
        for (ifac, faction) in scene.factions.iter_mut().enumerate() {
            ui.label(chip(ifac));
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
    ui.horizontal_wrapped(|ui| {
        for &(ifac, score) in &outcome.standings {
            ui.label(chip(ifac));
            ui.label(format!("{score}"));
            ui.add_space(8.0);
        }
    });
}

/// The ballot table, highlighting (and, for a canvas hover, scrolling to) the
/// hovered voter. Returns the voter whose row the pointer is over.
fn ballot_table(ui: &mut egui::Ui, outcome: &Outcome, hover: Option<Hover>) -> Option<Hover> {
    ui.heading("Ballots");
    ui.label("Each voter's honest preference order, best first.");
    let mut table = TableBuilder::new(ui)
        .striped(true)
        .sense(Sense::hover())
        .column(Column::auto())
        .column(Column::auto())
        .column(Column::remainder());
    if let Some(Hover {
        voter,
        from_canvas: true,
    }) = hover
    {
        table = table.scroll_to_row(voter, Some(Align::Center));
    }

    let mut row_hover = None;
    table
        .header(20.0, |mut header| {
            header.col(|ui| {
                ui.strong("Voter");
            });
            header.col(|ui| {
                ui.strong("Faction");
            });
            header.col(|ui| {
                ui.strong("Preference");
            });
        })
        .body(|body| {
            body.rows(20.0, outcome.rankings.len(), |mut row| {
                let ivtr = row.index();
                row.set_selected(hover.is_some_and(|h| h.voter == ivtr));
                row.col(|ui| {
                    ui.label(format!("{}", ivtr + 1));
                });
                row.col(|ui| {
                    ui.label(chip(outcome.voter_factions[ivtr]));
                });
                row.col(|ui| {
                    ui.horizontal(|ui| {
                        for &ifac in &outcome.rankings[ivtr] {
                            ui.label(chip(ifac));
                        }
                    });
                });
                if row.response().hovered() {
                    row_hover = Some(Hover {
                        voter: ivtr,
                        from_canvas: false,
                    });
                }
            });
        });
    row_hover
}

/// Draw the issue space and handle dragging. `hover` is a voter hovered in the
/// table; returns the voter hovered here, if any.
fn issue_space(
    ui: &mut egui::Ui,
    scene: &mut Scene,
    outcome: Option<&Outcome>,
    hover: Option<Hover>,
) -> Option<Hover> {
    let side = ui.available_size().min_elem();
    let (response, painter) = ui.allocate_painter(Vec2::splat(side), Sense::hover());
    let painter = painter.with_clip_rect(response.rect);
    let view = View::new(response.rect);
    painter.rect_filled(response.rect, 4.0, ui.visuals().extreme_bg_color);
    let axis = Stroke::new(1.0, ui.visuals().weak_text_color());
    painter.line_segment(
        [view.to_screen([-1.0, 0.0]), view.to_screen([1.0, 0.0])],
        axis,
    );
    painter.line_segment(
        [view.to_screen([0.0, -1.0]), view.to_screen([0.0, 1.0])],
        axis,
    );

    // Drag handles: voter centers first, so candidates sit on top of them.
    for (ifac, faction) in scene.factions.iter_mut().enumerate() {
        drag_handle(ui, &view, ("center", ifac), &mut faction.voter_center);
    }
    for (ifac, faction) in scene.factions.iter_mut().enumerate() {
        drag_handle(ui, &view, ("candidate", ifac), &mut faction.candidate);
    }

    let mut canvas_hover = None;
    if let Some(outcome) = outcome {
        if let Some(pointer) = response.hover_pos() {
            canvas_hover = nearest_voter(&view, outcome, pointer).map(|voter| Hover {
                voter,
                from_canvas: true,
            });
        }
        let highlighted = hover.or(canvas_hover).map(|h| h.voter);
        for (ivtr, &pos) in outcome.voter_positions.iter().enumerate() {
            let color = COLORS[outcome.voter_factions[ivtr]];
            painter.circle_filled(view.to_screen(pos), VOTER_RADIUS, color.gamma_multiply(0.7));
        }
        if let Some(ivtr) = highlighted {
            let pos = view.to_screen(outcome.voter_positions[ivtr]);
            let first_choice = outcome.rankings[ivtr][0];
            let target = view.to_screen(scene.factions[first_choice].candidate);
            painter.line_segment([pos, target], Stroke::new(1.5, COLORS[first_choice]));
            painter.circle(
                pos,
                VOTER_RADIUS + 2.0,
                COLORS[outcome.voter_factions[ivtr]],
                Stroke::new(2.0, ui.visuals().strong_text_color()),
            );
        }
    }

    for (ifac, faction) in scene.factions.iter().enumerate() {
        let center = view.to_screen(faction.voter_center);
        painter.circle_stroke(center, CENTER_RADIUS, Stroke::new(2.0, COLORS[ifac]));
    }
    for (ifac, faction) in scene.factions.iter().enumerate() {
        let pos = view.to_screen(faction.candidate);
        if outcome.is_some_and(|o| o.winner() == ifac) {
            painter.circle_stroke(pos, CANDIDATE_RADIUS + 4.0, Stroke::new(3.0, Color32::GOLD));
        }
        painter.circle_filled(pos, CANDIDATE_RADIUS, COLORS[ifac]);
        painter.text(
            pos,
            egui::Align2::CENTER_CENTER,
            NAMES[ifac],
            egui::FontId::proportional(13.0),
            Color32::WHITE,
        );
    }
    canvas_hover
}

/// Let the user drag `pos` around, keeping it in the unit square.
fn drag_handle(ui: &egui::Ui, view: &View, id: (&str, usize), pos: &mut [f64; 2]) {
    let rect = Rect::from_center_size(view.to_screen(*pos), Vec2::splat(2.0 * CANDIDATE_RADIUS));
    let response = ui.interact(rect, ui.make_persistent_id(id), Sense::drag());
    if response.dragged() {
        let delta = response.drag_delta();
        pos[0] = (pos[0] + f64::from(delta.x) / view.half).clamp(-1.0, 1.0);
        pos[1] = (pos[1] - f64::from(delta.y) / view.half).clamp(-1.0, 1.0);
    }
    if response.hovered() || response.dragged() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::Grab);
    }
}

/// The voter drawn under `pointer`, if any.
fn nearest_voter(view: &View, outcome: &Outcome, pointer: Pos2) -> Option<usize> {
    outcome
        .voter_positions
        .iter()
        .map(|&pos| view.to_screen(pos).distance(pointer))
        .enumerate()
        .filter(|&(_, dist)| dist <= VOTER_RADIUS + 2.0)
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(ivtr, _)| ivtr)
}

/// A candidate's letter on its color.
fn chip(ifac: usize) -> RichText {
    RichText::new(format!(" {} ", NAMES[ifac]))
        .strong()
        .color(Color32::WHITE)
        .background_color(COLORS[ifac])
}

/// Maps the issue space, the square [-1, 1]², onto a square on screen, y up.
struct View {
    rect: Rect,
    /// Points per issue-space unit.
    half: f64,
}

impl View {
    fn new(rect: Rect) -> Self {
        let rect = rect.shrink(CANDIDATE_RADIUS + 4.0);
        View {
            half: f64::from(rect.width()) / 2.0,
            rect,
        }
    }

    fn to_screen(&self, pos: [f64; 2]) -> Pos2 {
        let center = self.rect.center();
        Pos2::new(
            center.x + (pos[0] * self.half) as f32,
            center.y - (pos[1] * self.half) as f32,
        )
    }
}
