// © Copyright 2026 Topher Cawlfield
// SPDX-License-Identifier: Apache-2.0

//! The tables with a row per voter: their ballots and their utilities. Both
//! highlight the hovered voter, wherever the pointer is.

use eframe::egui::{self, Align, Color32, RichText, Sense, Stroke, Vec2};
use egui_extras::{Column, TableBuilder, TableRow};

use mcelect::methods::Ballots;

use crate::scene::{MethodChoice, Outcome};
use crate::symbols::{self, COLORS, chip};

pub const ROW_HEIGHT: f32 = 20.0;
/// Table columns, here and in the counts: voter, faction or round labels, and
/// one per candidate.
pub const LABEL_WIDTH: f32 = 44.0;
pub const CANDIDATE_WIDTH: f32 = 28.0;
pub const SILVER: Color32 = Color32::from_rgb(0xc0, 0xc0, 0xc0);

/// A voter under the pointer. Tables other than the one it's `over` scroll to
/// it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hover {
    pub voter: usize,
    pub over: Place,
}

/// Where voters can be hovered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Place {
    Canvas,
    Ballots,
    Utilities,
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
pub fn ballot_table(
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

/// A floating window with the utility matrix, a row per voter. Each cell is
/// tinted by where it falls between the voter's least and most liked
/// candidates, as Range scores them. Returns the
/// voter whose row the pointer is over.
pub fn utility_window(
    ctx: &egui::Context,
    open: &mut bool,
    outcome: &Outcome,
    hover: Option<Hover>,
) -> Option<Hover> {
    let ncand = outcome.standings.len();
    let mut row_hover = None;
    egui::Window::new("Utilities")
        .open(open)
        .default_pos([290.0, 400.0])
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
pub fn utility_text(utility: f64) -> String {
    format!("{utility:.2}")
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
