// © Copyright 2026 Topher Cawlfield
// SPDX-License-Identifier: Apache-2.0

//! The issue space: voters and candidates to hover and drag, over a Yee map.

use eframe::egui::{self, Color32, Pos2, Rect, Sense, Stroke, TextureHandle, Vec2};

use mcelect::methods::Ballots;
use ndarray::ArrayView1;

use crate::scene::{Outcome, Scene};
use crate::symbols::{self, ARROW_LENGTH, CANDIDATE_RADIUS, COLORS, arrowhead, candidate};
use crate::voter_tables::{Hover, Place, utility_text};
use crate::yee::{self, YeeTarget};

const VOTER_RADIUS: f32 = 3.5;
const CENTER_RADIUS: f32 = 9.0;
/// The gap between the parallel lines of a voter's several votes.
const VOTE_SPACING: f32 = 4.0;

/// Draw the issue space and handle dragging. `hover` is a voter hovered in the
/// table; returns the voter hovered here, if any. `yee` is a map to show
/// behind it all, and what the map moves. With `show_utilities`, the hovered
/// voter's lines go to every candidate, each with its utility.
pub fn issue_space(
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
        // Beneath the dots.
        if let Some(ivtr) = highlighted {
            let voter = outcome.voter_positions[ivtr];
            if let Some(distances) = &outcome.score_distances {
                score_rings(ui, &painter, &view, voter, distances.row(ivtr));
            } else if !matches!(outcome.ballots, Ballots::Marks(_)) {
                // Borda's points say no more than a ranking does.
                rank_rings(&painter, &view, scene, voter);
            }
        }
        for (ivtr, &pos) in outcome.voter_positions.iter().enumerate() {
            let color = ui.visuals().text_color();
            let ifac = outcome.voter_factions[ivtr];
            symbols::paint(&painter, ifac, view.to_screen(pos), VOTER_RADIUS, color);
        }
        if let Some(ivtr) = highlighted {
            let pos = view.to_screen(outcome.voter_positions[ivtr]);
            let votes = vote_lines(outcome, ivtr);
            for (ifac, &votes) in votes.iter().enumerate() {
                let target = view.to_screen(scene.factions[ifac].candidate);
                parallel_lines(&painter, pos, target, votes, COLORS[ifac]);
            }
            if show_utilities {
                for (ifac, &utility) in outcome.utilities.row(ivtr).iter().enumerate() {
                    let target = view.to_screen(scene.factions[ifac].candidate);
                    // Not among a candidate's vote lines, where it would look
                    // like one more vote.
                    if votes[ifac] == 0 {
                        painter.line_segment([pos, target], Stroke::new(1.0, COLORS[ifac]));
                    }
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

/// A ring around the voter at `voter` through each candidate, in its color:
/// the innermost is the voter's first choice, the next their second, and so on.
fn rank_rings(painter: &egui::Painter, view: &View, scene: &Scene, voter: [f64; 2]) {
    let center = view.to_screen(voter);
    for (faction, &color) in scene.factions.iter().zip(&COLORS) {
        let radius = center.distance(view.to_screen(faction.candidate));
        painter.circle_stroke(center, radius, Stroke::new(1.5, color));
    }
}

/// Gray rings around the voter at `voter`, one at each of the `distances`
/// where the score they give drops by one.
fn score_rings(
    ui: &egui::Ui,
    painter: &egui::Painter,
    view: &View,
    voter: [f64; 2],
    distances: ArrayView1<f64>,
) {
    let stroke = Stroke::new(1.0, ui.visuals().text_color());
    // A voter just as far from every candidate has none, given as infinite.
    for distance in distances.iter().filter(|d| d.is_finite()) {
        let radius = (distance * view.half) as f32;
        painter.circle_stroke(view.to_screen(voter), radius, stroke);
    }
}

/// How many lines to draw from voter `ivtr` to each candidate: one per vote,
/// and none for ballots that only rings show.
fn vote_lines(outcome: &Outcome, ivtr: usize) -> Vec<i32> {
    match &outcome.ballots {
        Ballots::Marks(marks) => marks.row(ivtr).to_vec(),
        Ballots::Ranked(_) | Ballots::Scores(_) => vec![0; outcome.standings.len()],
    }
}

/// `count` lines side by side, centered on the line between two points.
fn parallel_lines(painter: &egui::Painter, from: Pos2, to: Pos2, count: i32, color: Color32) {
    let across = (to - from).normalized().rot90() * VOTE_SPACING;
    for i in 0..count {
        let offset = across * (i as f32 - (count - 1) as f32 / 2.0);
        painter.line_segment([from + offset, to + offset], Stroke::new(1.5, color));
    }
}

/// Arrowheads pointing up, down, left and right from a circle around `center`:
/// the Yee map is about moving what's there.
fn move_arrows(painter: &egui::Painter, center: Pos2, radius: f32, color: Color32) {
    for out in [Vec2::UP, Vec2::DOWN, Vec2::LEFT, Vec2::RIGHT] {
        arrowhead(painter, center + radius * out, ARROW_LENGTH * out, color);
    }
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
