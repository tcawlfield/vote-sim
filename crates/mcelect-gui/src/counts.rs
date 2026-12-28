// © Copyright 2026 Topher Cawlfield
// SPDX-License-Identifier: Apache-2.0

//! How a method counts the ballots to find the winner, for those that do more
//! than add them up: elimination rounds, head-to-head counts, and Ranked
//! Pairs' list and graph.

use eframe::egui::epaint::CubicBezierShape;
use eframe::egui::{self, Color32, RichText, Sense, Shape, Stroke, Vec2};
use egui_extras::{Column, TableBuilder};

use mcelect::methods::{Lock, Round};
use ndarray::Array2;

use crate::scene::{MethodChoice, Outcome};
use crate::symbols::{ARROW_LENGTH, CANDIDATE_RADIUS, COLORS, arrowhead, candidate, chip};
use crate::voter_tables::{CANDIDATE_WIDTH, Hover, LABEL_WIDTH, ROW_HEIGHT, SILVER};

/// Behind a candidate's votes in the round they go out, or their worst
/// head-to-head result.
const ELIMINATED: Color32 = Color32::from_rgb(0x8b, 0x1a, 0x1a);
/// Between neighbors in the Ranked Pairs graph, center to center.
const GRAPH_SPACING: f32 = 40.0;

/// How the ballots decided the winner, in collapsible sections: whichever of
/// the rounds, head-to-head counts and pairs the method has. The hovered
/// voter's ballot is marked in them.
pub fn show(ui: &mut egui::Ui, outcome: &Outcome, method: MethodChoice, hover: Option<Hover>) {
    if !outcome.rounds.is_empty() {
        rounds_table(ui, outcome, method, hover);
    }
    pairwise_table(ui, outcome, method, hover);
    lock_list(ui, outcome);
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
/// each column's, with the margin in a cell's tooltip. The hovered voter's
/// ballot adds one to every outlined cell.
/// STAR highlights its runoff; Minimax adds each candidate's worst margin and
/// marks where it comes from.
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
             candidate's worst margin, votes for less against. The highest Worst wins."
        }
        _ => "Voters preferring the row's candidate to the column's.",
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
                    for i in 0..ncand {
                        body.row(ROW_HEIGHT, |mut row| {
                            row.col(|ui| {
                                ui.label(chip(i));
                            });
                            for j in 0..ncand {
                                let (_, cell) = row.col(|ui| {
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
                                    // Selectable text would take the pointer
                                    // from the cell.
                                    let label = egui::Label::new(text).selectable(false);
                                    ui.centered_and_justified(|ui| ui.add(label));
                                });
                                // Right away: `on_hover_ui` would wait for the
                                // pointer to be perfectly still for a while.
                                if i != j && cell.hovered() {
                                    egui::Tooltip::for_widget(&cell)
                                        .show(|ui| matchup(ui, pairwise, i, j));
                                }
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

/// Two candidates' votes against each other, and the first one's margin.
fn matchup(ui: &mut egui::Ui, pairwise: &Array2<i32>, i: usize, j: usize) {
    let (votes, against) = (pairwise[(i, j)], pairwise[(j, i)]);
    ui.horizontal(|ui| {
        ui.label(chip(i));
        ui.label(format!("{votes}"));
        ui.label(chip(j));
        ui.label(format!("{against}"));
        ui.label(format!("margin {:+}", votes - against));
    });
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
