// © Copyright 2026 Topher Cawlfield
// SPDX-License-Identifier: Apache-2.0

//! The egui front end: controls on top, results and ballots on the right, the
//! issue space in the middle. The election is re-run every frame; even at 200
//! voters that's far cheaper than the drawing. A Yee map takes thousands, so
//! it may be filled in over several frames.
//!
//! Candidates are colored letters and voter factions gray symbols, so as not to
//! suggest that a faction's voters favor any one candidate.

use eframe::egui::epaint::CubicBezierShape;
use eframe::egui::{
    self, Align, Atoms, Color32, ColorImage, IntoAtoms, Pos2, Rect, RichText, Sense, Shape, Stroke,
    TextureHandle, TextureOptions, Vec2,
};
use egui_extras::{Column, TableBuilder, TableRow};

use mcelect::methods::{Ballots, Lock, Round};

use crate::scene::{Faction, MAX_VOTERS, MethodChoice, Outcome, Scene};
use crate::symbols;
use crate::yee::{self, YeeMap, YeeTarget};

/// One color and letter per candidate.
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

/// Where a new candidate (and its faction's center) goes when one is added.
const NEW_FACTION_SPOTS: [[f64; 2]; MAX_CANDIDATES] = [
    [-0.5, 0.2],
    [0.1, -0.1],
    [0.6, 0.4],
    [-0.3, -0.6],
    [0.5, -0.5],
    [0.0, 0.7],
];

const VOTER_RADIUS: f32 = 3.5;
const ROW_HEIGHT: f32 = 20.0;
/// Table columns: voter, faction or round labels, and one per candidate.
const LABEL_WIDTH: f32 = 44.0;
const CANDIDATE_WIDTH: f32 = 28.0;
const SILVER: Color32 = Color32::from_rgb(0xc0, 0xc0, 0xc0);
/// Behind a candidate's votes in the round they go out, or their worst
/// head-to-head result.
const ELIMINATED: Color32 = Color32::from_rgb(0x8b, 0x1a, 0x1a);
const CANDIDATE_RADIUS: f32 = 10.0;
const CENTER_RADIUS: f32 = 9.0;
/// Between neighbors in the Ranked Pairs graph, center to center.
const GRAPH_SPACING: f32 = 40.0;
const ARROW_LENGTH: f32 = 7.0;
/// How long each frame may spend filling in a Yee map.
const YEE_BUDGET: web_time::Duration = web_time::Duration::from_millis(12);
/// How strongly a Yee map colors the space behind the dots.
const YEE_OPACITY: f32 = 0.3;

/// A voter under the pointer. Tables other than the one it's `over` scroll to
/// it.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Hover {
    voter: usize,
    over: Place,
}

/// Where voters can be hovered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Place {
    Canvas,
    Ballots,
    Utilities,
}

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
                                            if !outcome.rounds.is_empty() {
                                                rounds_table(ui, outcome, method, self.hover);
                                            }
                                            pairwise_table(ui, outcome, method, self.hover);
                                            lock_list(ui, outcome);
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

/// What a row of the ballot table shows, for each method.
fn ballot_caption(method: MethodChoice) -> &'static str {
    match method {
        MethodChoice::Plurality => "Each voter marks their favorite.",
        MethodChoice::Approval => {
            "Each voter approves the candidates in the better half of their range."
        }
        MethodChoice::Range | MethodChoice::Star => {
            "Each voter scores their favorite 5 and their least favorite 0."
        }
        MethodChoice::Borda => "Points for each voter's ranking: last place 1, then 2, and so on.",
        MethodChoice::Multivote => "Each voter spreads 3 votes over the candidates they like most.",
        MethodChoice::InstantRunoff
        | MethodChoice::BtrIrv
        | MethodChoice::Minimax
        | MethodChoice::RankedPairs => "Each voter ranks the candidates, favorite first.",
    }
}

/// The ballot table, with any totals in a footer underneath. Returns the voter
/// whose row the pointer is over.
fn ballot_table(
    ui: &mut egui::Ui,
    outcome: &Outcome,
    method: MethodChoice,
    hover: Option<Hover>,
) -> Option<Hover> {
    ui.heading("Ballots");
    ui.label(ballot_caption(method));
    let ncand = outcome.standings.len();
    let by_candidate = !matches!(outcome.ballots, Ballots::Ranked(_));
    // Room below the scrolling rows for the header and any totals.
    let below = if outcome.totals.is_some() { 3.0 } else { 1.5 } * ROW_HEIGHT;
    let scroll_height = ui.available_height() - below;

    let table = ballot_columns(
        TableBuilder::new(ui).id_salt("ballots"),
        ncand,
        by_candidate,
    )
    .striped(true)
    .sense(Sense::hover())
    .min_scrolled_height(3.0 * ROW_HEIGHT)
    .max_scroll_height(scroll_height);

    let mut row_hover = None;
    scroll_to_hover(table, hover, Place::Ballots)
        .header(ROW_HEIGHT, |mut header| {
            header.col(|ui| {
                ui.strong("Voter");
            });
            header.col(|ui| {
                ui.strong("Faction");
            });
            if by_candidate {
                for ifac in 0..ncand {
                    header.col(|ui| {
                        ui.centered_and_justified(|ui| ui.label(chip(ifac)));
                    });
                }
            } else {
                header.col(|ui| {
                    ui.strong("Preference");
                });
            }
        })
        .body(|body| {
            body.rows(ROW_HEIGHT, outcome.voter_factions.len(), |mut row| {
                let ivtr = row.index();
                voter_cells(&mut row, outcome, hover);
                match &outcome.ballots {
                    Ballots::Ranked(ranks) => {
                        row.col(|ui| {
                            ui.horizontal(|ui| {
                                for &ifac in ranks.row(ivtr) {
                                    ui.label(chip(ifac));
                                }
                            });
                        });
                    }
                    Ballots::Marks(marks) => {
                        for &votes in marks.row(ivtr) {
                            row.col(|ui| mark(ui, method, votes));
                        }
                    }
                    Ballots::Scores(scores) => {
                        for &score in scores.row(ivtr) {
                            row.col(|ui| {
                                ui.centered_and_justified(|ui| ui.label(score.to_string()));
                            });
                        }
                    }
                }
                if row.response().hovered() {
                    row_hover = Some(Hover {
                        voter: ivtr,
                        over: Place::Ballots,
                    });
                }
            });
        });

    if let Some(totals) = &outcome.totals {
        ui.add_space(ui.spacing().item_spacing.y);
        ballot_columns(TableBuilder::new(ui).id_salt("totals"), ncand, true)
            .vscroll(false)
            .body(|mut body| {
                body.row(ROW_HEIGHT, |mut row| {
                    row.col(|ui| {
                        ui.strong("Total");
                    });
                    row.col(|_| {});
                    // STAR's top two go to a runoff: gold for its winner, silver
                    // for the other.
                    let runner_up = (method == MethodChoice::Star).then(|| outcome.standings[1].0);
                    for (ifac, total) in totals.iter().enumerate() {
                        let mut text = RichText::new(total.to_string()).strong();
                        if ifac == outcome.winner() {
                            text = text.color(Color32::BLACK).background_color(Color32::GOLD);
                        } else if Some(ifac) == runner_up {
                            text = text.color(Color32::BLACK).background_color(SILVER);
                        }
                        row.col(|ui| {
                            ui.centered_and_justified(|ui| ui.label(text));
                        });
                    }
                });
            });
    }
    row_hover
}

/// Scroll a table of voters to the hovered one, unless it's this table the
/// pointer is over.
fn scroll_to_hover(table: TableBuilder<'_>, hover: Option<Hover>, own: Place) -> TableBuilder<'_> {
    match hover {
        Some(Hover { voter, over }) if over != own => {
            table.scroll_to_row(voter, Some(Align::Center))
        }
        _ => table,
    }
}

/// The first two cells of a voter's row, their number and faction. Highlights
/// the row if the voter is hovered.
fn voter_cells(row: &mut TableRow<'_, '_>, outcome: &Outcome, hover: Option<Hover>) {
    let ivtr = row.index();
    row.set_selected(hover.is_some_and(|h| h.voter == ivtr));
    row.col(|ui| {
        ui.label(format!("{}", ivtr + 1));
    });
    row.col(|ui| {
        let ifac = outcome.voter_factions[ivtr];
        ui.centered_and_justified(|ui| symbols::show(ui, ifac));
    });
}

/// A floating window with the utility matrix, a row per voter. Each cell is
/// tinted by where it falls between the voter's least and most liked
/// candidates, as Range scores them. Returns the
/// voter whose row the pointer is over.
fn utility_window(
    ctx: &egui::Context,
    open: &mut bool,
    outcome: &Outcome,
    hover: Option<Hover>,
) -> Option<Hover> {
    let ncand = outcome.standings.len();
    let mut row_hover = None;
    egui::Window::new("Utilities")
        .open(open)
        .default_pos([24.0, 400.0])
        .default_size([300.0, 260.0])
        .show(ctx, |ui| {
            ui.label(
                "How much each voter likes each candidate: minus the distance \
                 between them. The stronger the color, the closer to the voter's \
                 favorite. Each row becomes a ballot.",
            );
            let table = TableBuilder::new(ui)
                .id_salt("utilities")
                .striped(true)
                .sense(Sense::hover())
                .auto_shrink([true, false])
                .columns(Column::exact(LABEL_WIDTH), 2 + ncand);
            scroll_to_hover(table, hover, Place::Utilities)
                .header(ROW_HEIGHT, |mut header| {
                    header.col(|ui| {
                        ui.strong("Voter");
                    });
                    header.col(|ui| {
                        ui.strong("Faction");
                    });
                    for ifac in 0..ncand {
                        header.col(|ui| {
                            ui.centered_and_justified(|ui| ui.label(chip(ifac)));
                        });
                    }
                })
                .body(|body| {
                    body.rows(ROW_HEIGHT, outcome.voter_factions.len(), |mut row| {
                        voter_cells(&mut row, outcome, hover);
                        let voter = row.index();
                        let utilities = outcome.utilities.row(voter);
                        let least = utilities.iter().copied().fold(f64::INFINITY, f64::min);
                        let most = utilities.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        for (ifac, &utility) in utilities.iter().enumerate() {
                            // No tint if the voter likes everyone equally.
                            let range = (most - least).max(f64::MIN_POSITIVE);
                            let liking = (utility - least) / range;
                            row.col(|ui| {
                                let tint = COLORS[ifac].gamma_multiply(0.7 * liking as f32);
                                ui.painter().rect_filled(ui.max_rect(), 0.0, tint);
                                ui.centered_and_justified(|ui| ui.strong(utility_text(utility)));
                            });
                        }
                        if row.response().hovered() {
                            row_hover = Some(Hover {
                                voter,
                                over: Place::Utilities,
                            });
                        }
                    });
                });
        });
    row_hover
}

/// A utility as the matrix and the canvas both show it.
fn utility_text(utility: f64) -> String {
    format!("{utility:.2}")
}

/// An elimination count, a row per round: each candidate's votes, blank once
/// out, and who goes out. The candidate the hovered voter's ballot counts for
/// is outlined in every round.
fn rounds_table(ui: &mut egui::Ui, outcome: &Outcome, method: MethodChoice, hover: Option<Hover>) {
    let caption = match method {
        MethodChoice::BtrIrv => {
            "Each ballot counts for its favorite still standing. Of the bottom two, \
             the one who loses head-to-head goes out: X > Y means X beats Y."
        }
        _ => "Each ballot counts for its favorite still standing. The last goes out.",
    };
    let ncand = outcome.standings.len();
    egui::CollapsingHeader::new(RichText::new("Rounds").heading())
        .default_open(true)
        .show(ui, |ui| {
            ui.label(caption);
            TableBuilder::new(ui)
                .id_salt("rounds")
                .vscroll(false)
                .column(Column::exact(LABEL_WIDTH))
                .columns(Column::exact(CANDIDATE_WIDTH), ncand)
                .column(Column::remainder())
                .header(ROW_HEIGHT, |mut header| {
                    header.col(|ui| {
                        ui.strong("Round");
                    });
                    for ifac in 0..ncand {
                        header.col(|ui| {
                            ui.centered_and_justified(|ui| ui.label(chip(ifac)));
                        });
                    }
                    header.col(|_| {});
                })
                .body(|mut body| {
                    for (iround, round) in outcome.rounds.iter().enumerate() {
                        body.row(ROW_HEIGHT, |mut row| {
                            row.col(|ui| {
                                ui.label(format!("{}", iround + 1));
                            });
                            let counted = hover.map(|h| round.vote_of[h.voter]);
                            for (ifac, tally) in round.tallies.iter().enumerate() {
                                row.col(|ui| {
                                    round_cell(ui, outcome, round, ifac, *tally, counted);
                                });
                            }
                            row.col(|ui| {
                                ui.horizontal(|ui| match (round.eliminated, round.bottom_two) {
                                    (Some(out), Some((kept, _))) => {
                                        ui.label(chip(kept));
                                        ui.label(">");
                                        ui.label(chip(out));
                                    }
                                    (Some(out), None) => {
                                        ui.label(chip(out));
                                        ui.label("out");
                                    }
                                    (None, _) => {
                                        ui.label(chip(outcome.winner()));
                                        ui.label("wins");
                                    }
                                });
                            });
                        });
                    }
                });
        });
}

/// One candidate's votes in a round: blank once out, marked when they go out
/// or win, and outlined when they hold the hovered voter's ballot.
fn round_cell(
    ui: &mut egui::Ui,
    outcome: &Outcome,
    round: &Round,
    ifac: usize,
    tally: Option<i32>,
    counted: Option<usize>,
) {
    let Some(votes) = tally else {
        return;
    };
    let mut text = RichText::new(votes.to_string());
    if round.eliminated == Some(ifac) {
        text = text.color(Color32::WHITE).background_color(ELIMINATED);
    } else if round.eliminated.is_none() && ifac == outcome.winner() {
        text = text
            .strong()
            .color(Color32::BLACK)
            .background_color(Color32::GOLD);
    }
    if counted == Some(ifac) {
        outline(ui);
    }
    ui.centered_and_justified(|ui| ui.label(text));
}

/// The head-to-head counts: how many voters prefer each row's candidate to
/// each column's. The hovered voter's ballot adds one to every outlined cell.
/// STAR highlights its runoff; Minimax lists the candidates by their worst
/// margin and marks where it comes from.
fn pairwise_table(
    ui: &mut egui::Ui,
    outcome: &Outcome,
    method: MethodChoice,
    hover: Option<Hover>,
) {
    let Some(pairwise) = &outcome.pairwise else {
        return;
    };
    let ncand = outcome.standings.len();
    let minimax = method == MethodChoice::Minimax;
    let caption = match method {
        MethodChoice::Star => {
            "Voters scoring the row's candidate above the column's. The two \
             highest totals go to a runoff, decided here."
        }
        MethodChoice::Minimax => {
            "Voters preferring the row's candidate to the column's. Worst: a \
             candidate's worst margin, votes for less against. The best worst wins."
        }
        _ => "Voters preferring the row's candidate to the column's.",
    };
    let rows: Vec<usize> = if minimax {
        outcome.standings.iter().map(|&(ifac, _)| ifac).collect()
    } else {
        (0..ncand).collect()
    };
    let margin = |i: usize, j: usize| pairwise[(i, j)] - pairwise[(j, i)];
    let worst = |i: usize| (0..ncand).filter(|&j| j != i).map(|j| margin(i, j)).min();
    let runoff =
        (method == MethodChoice::Star).then(|| (outcome.standings[0].0, outcome.standings[1].0));

    egui::CollapsingHeader::new(RichText::new("Head to head").heading())
        .default_open(true)
        .show(ui, |ui| {
            ui.label(caption);
            let mut table = TableBuilder::new(ui)
                .id_salt("pairwise")
                .vscroll(false)
                .column(Column::exact(LABEL_WIDTH))
                .columns(Column::exact(CANDIDATE_WIDTH), ncand);
            if minimax {
                table = table.column(Column::exact(LABEL_WIDTH));
            }
            table
                .header(ROW_HEIGHT, |mut header| {
                    header.col(|ui| {
                        ui.strong("Over");
                    });
                    for ifac in 0..ncand {
                        header.col(|ui| {
                            ui.centered_and_justified(|ui| ui.label(chip(ifac)));
                        });
                    }
                    if minimax {
                        header.col(|ui| {
                            ui.strong("Worst");
                        });
                    }
                })
                .body(|mut body| {
                    for &i in &rows {
                        body.row(ROW_HEIGHT, |mut row| {
                            row.col(|ui| {
                                ui.label(chip(i));
                            });
                            for j in 0..ncand {
                                row.col(|ui| {
                                    if i == j {
                                        ui.painter().rect_filled(
                                            ui.max_rect(),
                                            0.0,
                                            ui.visuals().faint_bg_color,
                                        );
                                        return;
                                    }
                                    let mut text = RichText::new(pairwise[(i, j)].to_string());
                                    if let Some((winner, other)) = runoff {
                                        if (i, j) == (winner, other) {
                                            text = text
                                                .strong()
                                                .color(Color32::BLACK)
                                                .background_color(Color32::GOLD);
                                        } else if (i, j) == (other, winner) {
                                            text =
                                                text.color(Color32::BLACK).background_color(SILVER);
                                        }
                                    }
                                    if minimax && Some(margin(i, j)) == worst(i) {
                                        text =
                                            text.color(Color32::WHITE).background_color(ELIMINATED);
                                    }
                                    if hover.is_some_and(|h| outcome.ballots.prefers(h.voter, i, j))
                                    {
                                        outline(ui);
                                    }
                                    ui.centered_and_justified(|ui| ui.label(text));
                                });
                            }
                            if minimax {
                                row.col(|ui| {
                                    let worst = worst(i).unwrap_or(0);
                                    let mut text = RichText::new(format!("{worst:+}"));
                                    if i == outcome.winner() {
                                        text = text
                                            .strong()
                                            .color(Color32::BLACK)
                                            .background_color(Color32::GOLD);
                                    }
                                    ui.centered_and_justified(|ui| ui.label(text));
                                });
                            }
                        });
                    }
                });
        });
}

/// Ranked Pairs' pairs, strongest first: each is locked in unless it's a tie
/// or would close a cycle among those locked so far. Beside the list, the
/// same pairs as a graph.
fn lock_list(ui: &mut egui::Ui, outcome: &Outcome) {
    if outcome.locks.is_empty() {
        return;
    }
    egui::CollapsingHeader::new(RichText::new("Pairs, strongest first").heading())
        .default_open(true)
        .show(ui, |ui| {
            ui.label(
                "Each pair is locked in unless it's a tie or would close a cycle. \
                 The winner is unbeaten among the locked pairs. Solid arrows \
                 are locked in, dashed ones skipped.",
            );
            ui.horizontal_top(|ui| {
                lock_grid(ui, outcome);
                lock_graph(ui, outcome);
            });
        });
}

fn lock_grid(ui: &mut egui::Ui, outcome: &Outcome) {
    egui::Grid::new("lock_grid").striped(true).show(ui, |ui| {
        for &Lock {
            winner,
            loser,
            margin,
            locked,
        } in &outcome.locks
        {
            ui.horizontal(|ui| {
                ui.label(chip(winner));
                ui.label(">");
                ui.label(chip(loser));
            });
            ui.label(format!("by {margin}"));
            if locked {
                ui.label("locked");
            } else {
                let why = if margin == 0 { "tie" } else { "cycle" };
                ui.label(RichText::new(why).color(ui.visuals().warn_fg_color));
            }
            ui.end_row();
        }
    });
}

/// Ranked Pairs' pairs as arrows from winner to loser, in the winner's color.
/// The candidates stand in finishing order, so every locked pair points down;
/// those go on the right. Skipped pairs go on the left, dashed: a cycle's
/// points back up, and a tie has no arrowhead.
fn lock_graph(ui: &mut egui::Ui, outcome: &Outcome) {
    let place_of = |ifac: usize| {
        let place = outcome.standings.iter().position(|s| s.0 == ifac);
        place.expect("everyone has a place")
    };
    // Room for the longest arrow on either side, and for the winner's ring.
    let margin = CANDIDATE_RADIUS + 6.0;
    let width = |locked: bool| {
        let side = outcome.locks.iter().filter(|lock| lock.locked == locked);
        let nplaces = side.map(|lock| place_of(lock.winner).abs_diff(place_of(lock.loser)));
        margin.max(14.0 * nplaces.max().unwrap_or(0) as f32 + 4.0)
    };
    let left = width(false);
    let height = (outcome.standings.len() - 1) as f32 * GRAPH_SPACING + 2.0 * margin;
    let size = Vec2::new(left + width(true), height);
    let (response, painter) = ui.allocate_painter(size, Sense::hover());
    let top = response.rect.left_top() + Vec2::new(left, margin);
    let at_place = |place: usize| top + Vec2::new(0.0, place as f32 * GRAPH_SPACING);
    // Where arrows meet a candidate: the winner's ring takes more room.
    let edge = |place: usize| CANDIDATE_RADIUS + if place == 0 { 7.0 } else { 2.0 };

    for lock in &outcome.locks {
        let (from, to) = (place_of(lock.winner), place_of(lock.loser));
        let side = if lock.locked { 1.0 } else { -1.0 };
        let down = if from < to { 1.0 } else { -1.0 };
        // Neighbors get a straight arrow. The further apart the places, the
        // more sideways the arrow leaves and arrives, so that those meeting at
        // a candidate spread out.
        let nplaces = from.abs_diff(to) as f32;
        let angle = match nplaces {
            1.0 => 0.0,
            n => (35.0 + 17.0 * (n - 2.0)).to_radians(),
        };
        let leave = Vec2::new(side * angle.sin(), down * angle.cos());
        let arrive = Vec2::new(leave.x, -leave.y); // from the loser, outward
        let handle = 0.34 * nplaces * GRAPH_SPACING;
        let tie = lock.margin == 0;
        let tip = at_place(to) + edge(to) * arrive;
        let start = at_place(from) + edge(from) * leave;
        let end = if tie {
            tip
        } else {
            tip + ARROW_LENGTH * arrive
        };
        let points = [start, start + handle * leave, end + handle * arrive, end];

        let color = COLORS[lock.winner];
        let stroke = Stroke::new(2.0, color);
        let curve =
            CubicBezierShape::from_points_stroke(points, false, Color32::TRANSPARENT, stroke);
        if lock.locked {
            painter.add(curve);
        } else {
            painter.extend(Shape::dashed_line(
                &curve.flatten(Some(0.1)),
                stroke,
                4.0,
                3.0,
            ));
        }
        if !tie {
            arrowhead(&painter, end, -ARROW_LENGTH * arrive, color);
        }
    }
    for (place, &(ifac, _)) in outcome.standings.iter().enumerate() {
        candidate(&painter, at_place(place), ifac, place == 0);
    }
}

/// Outline the cell being drawn: it holds the hovered voter's ballot.
fn outline(ui: &egui::Ui) {
    let stroke = Stroke::new(1.5, ui.visuals().strong_text_color());
    ui.painter().rect_stroke(
        ui.max_rect().shrink(1.0),
        3.0,
        stroke,
        egui::StrokeKind::Inside,
    );
}

/// The ballot table's columns: voter, faction, then a column per candidate,
/// or one for a preference order. The totals footer shares them, so its
/// numbers sit under their candidates.
fn ballot_columns(table: TableBuilder<'_>, ncand: usize, by_candidate: bool) -> TableBuilder<'_> {
    let table = table
        .column(Column::exact(LABEL_WIDTH))
        .column(Column::exact(LABEL_WIDTH));
    if by_candidate {
        table.columns(Column::exact(CANDIDATE_WIDTH), ncand)
    } else {
        table.column(Column::remainder())
    }
}

/// A Marks ballot's cell: blank for no votes, a check for Plurality's vote or
/// an approval, else the number of votes. The check is drawn: egui's text font
/// lacks it.
fn mark(ui: &mut egui::Ui, method: MethodChoice, votes: i32) {
    let center = ui.max_rect().center();
    let stroke = Stroke::new(2.0, ui.visuals().strong_text_color());
    match (method, votes) {
        (_, 0) => {}
        (MethodChoice::Plurality | MethodChoice::Approval, _) => {
            let at = |x: f32, y: f32| center + Vec2::new(x, y);
            ui.painter()
                .line(vec![at(-5.0, 0.0), at(-1.5, 4.0), at(5.0, -4.5)], stroke);
        }
        _ => {
            ui.centered_and_justified(|ui| ui.label(votes.to_string()));
        }
    }
}

/// Draw the issue space and handle dragging. `hover` is a voter hovered in the
/// table; returns the voter hovered here, if any. `yee` is a map to show
/// behind it all, and what the map moves. With `show_utilities`, the hovered
/// voter's lines go to every candidate, each with its utility.
fn issue_space(
    ui: &mut egui::Ui,
    scene: &mut Scene,
    outcome: Option<&Outcome>,
    hover: Option<Hover>,
    yee: Option<(YeeTarget, &TextureHandle)>,
    show_utilities: bool,
) -> Option<Hover> {
    let side = ui.available_size().min_elem();
    let (response, painter) = ui.allocate_painter(Vec2::splat(side), Sense::hover());
    let painter = painter.with_clip_rect(response.rect);
    let view = View::new(response.rect);
    painter.rect_filled(response.rect, 4.0, ui.visuals().extreme_bg_color);
    if let Some((_, texture)) = yee {
        // Each pixel is centered on its lattice point, so the picture reaches
        // half a pixel past the square.
        let half_pixel = 1.0 / (yee::SIDE - 1) as f64;
        let (lo, hi) = (-1.0 - half_pixel, 1.0 + half_pixel);
        let rect = Rect::from_two_pos(view.to_screen([lo, hi]), view.to_screen([hi, lo]));
        let uv = Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0));
        painter.image(texture.id(), rect, uv, Color32::WHITE);
    }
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
        if faction.popularity > 0.0 {
            drag_handle(ui, &view, ("center", ifac), &mut faction.voter_center);
        }
    }
    for (ifac, faction) in scene.factions.iter_mut().enumerate() {
        drag_handle(ui, &view, ("candidate", ifac), &mut faction.candidate);
    }

    let mut canvas_hover = None;
    if let Some(outcome) = outcome {
        if let Some(pointer) = response.hover_pos() {
            canvas_hover = nearest_voter(&view, outcome, pointer).map(|voter| Hover {
                voter,
                over: Place::Canvas,
            });
        }
        let highlighted = hover.or(canvas_hover).map(|h| h.voter);
        for (ivtr, &pos) in outcome.voter_positions.iter().enumerate() {
            let color = ui.visuals().text_color();
            let ifac = outcome.voter_factions[ivtr];
            symbols::paint(&painter, ifac, view.to_screen(pos), VOTER_RADIUS, color);
        }
        if let Some(ivtr) = highlighted {
            let pos = view.to_screen(outcome.voter_positions[ivtr]);
            // Lines to the candidates a voter marked, or else to their favorite.
            let marked: Vec<usize> = match &outcome.ballots {
                Ballots::Marks(marks) => marks
                    .row(ivtr)
                    .iter()
                    .enumerate()
                    .filter(|&(_, &votes)| votes > 0)
                    .map(|(ifac, _)| ifac)
                    .collect(),
                _ => vec![outcome.rankings[ivtr][0]],
            };
            for ifac in marked {
                let target = view.to_screen(scene.factions[ifac].candidate);
                painter.line_segment([pos, target], Stroke::new(1.5, COLORS[ifac]));
            }
            if show_utilities {
                for (ifac, &utility) in outcome.utilities.row(ivtr).iter().enumerate() {
                    let target = view.to_screen(scene.factions[ifac].candidate);
                    painter.line_segment([pos, target], Stroke::new(1.0, COLORS[ifac]));
                    let font = egui::FontId::proportional(12.0);
                    let color = ui.visuals().strong_text_color();
                    let text = painter.layout_no_wrap(utility_text(utility), font, color);
                    let rect = Rect::from_center_size(pos.lerp(target, 0.5), text.size());
                    painter.rect_filled(rect.expand(2.0), 3.0, ui.visuals().extreme_bg_color);
                    painter.galley(rect.min, text, color);
                }
            }
            let color = ui.visuals().strong_text_color();
            painter.circle(
                pos,
                VOTER_RADIUS + 5.0,
                ui.visuals().extreme_bg_color,
                Stroke::new(2.0, color),
            );
            let ifac = outcome.voter_factions[ivtr];
            symbols::paint(&painter, ifac, pos, VOTER_RADIUS + 0.5, color);
        }
    }

    for (ifac, faction) in scene.factions.iter().enumerate() {
        if faction.popularity > 0.0 {
            let center = view.to_screen(faction.voter_center);
            let color = ui.visuals().strong_text_color();
            let background = ui.visuals().extreme_bg_color;
            painter.circle(center, CENTER_RADIUS, background, Stroke::new(2.0, color));
            symbols::paint(&painter, ifac, center, 4.5, color);
        }
    }
    for (ifac, faction) in scene.factions.iter().enumerate() {
        let wins = outcome.is_some_and(|o| o.winner() == ifac);
        candidate(&painter, view.to_screen(faction.candidate), ifac, wins);
    }
    if let Some((target, _)) = yee {
        let (pos, radius) = match target {
            YeeTarget::Voters(ifac) => (scene.factions[ifac].voter_center, CENTER_RADIUS),
            // Clear of the winner's ring.
            YeeTarget::Candidate(ifac) => (scene.factions[ifac].candidate, CANDIDATE_RADIUS + 5.0),
        };
        let color = ui.visuals().strong_text_color();
        move_arrows(&painter, view.to_screen(pos), radius + 4.0, color);
    }
    canvas_hover
}

/// Arrowheads pointing up, down, left and right from a circle around `center`:
/// the Yee map is about moving what's there.
fn move_arrows(painter: &egui::Painter, center: Pos2, radius: f32, color: Color32) {
    for out in [Vec2::UP, Vec2::DOWN, Vec2::LEFT, Vec2::RIGHT] {
        arrowhead(painter, center + radius * out, ARROW_LENGTH * out, color);
    }
}

/// An arrowhead from the middle of its base to its tip, `length` away.
fn arrowhead(painter: &egui::Painter, base: Pos2, length: Vec2, color: Color32) {
    let side = 0.7 * length.rot90();
    let corners = vec![base + side, base + length, base - side];
    painter.add(Shape::convex_polygon(corners, color, Stroke::NONE));
}

/// A candidate's lettered dot, in a gold ring if they win.
fn candidate(painter: &egui::Painter, pos: Pos2, ifac: usize, wins: bool) {
    if wins {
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
