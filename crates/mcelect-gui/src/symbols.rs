// © Copyright 2026 Topher Cawlfield
// SPDX-License-Identifier: Apache-2.0

//! How candidates and voter factions look, wherever they're shown.
//!
//! Candidates are colored letters and voter factions gray symbols, so as not to
//! suggest that a faction's voters favor any one candidate. The symbols are
//! drawn rather than typed: egui's default fonts have them only between them,
//! at different sizes and heights.

use std::f32::consts::TAU;

use eframe::egui::{self, Atom, Color32, Painter, Pos2, RichText, Sense, Shape, Stroke, Ui, Vec2};

/// One color and letter per candidate.
pub const COLORS: [Color32; 6] = [
    Color32::from_rgb(0x1f, 0x77, 0xb4),
    Color32::from_rgb(0xd6, 0x27, 0x28),
    Color32::from_rgb(0x2c, 0xa0, 0x2c),
    Color32::from_rgb(0x94, 0x67, 0xbd),
    Color32::from_rgb(0xff, 0x7f, 0x0e),
    Color32::from_rgb(0x8c, 0x56, 0x4b),
];

pub const NAMES: [&str; 6] = ["A", "B", "C", "D", "E", "F"];
pub const MAX_CANDIDATES: usize = COLORS.len();
pub const CANDIDATE_RADIUS: f32 = 10.0;
pub const ARROW_LENGTH: f32 = 7.0;

/// Draw a faction's symbol: dot, triangle, square, diamond, star or x. The
/// radius is the dot's; the others are sized to look about as big.
pub fn paint(painter: &Painter, ifac: usize, center: Pos2, radius: f32, color: Color32) {
    // Points evenly spaced around the center, clockwise from the top.
    let ring = |npoints: usize, turn: f32, scales: &[f32]| -> Vec<Pos2> {
        (0..npoints)
            .map(|i| {
                let angle = TAU * ((i as f32 + turn) / npoints as f32 - 0.25);
                center + radius * scales[i % scales.len()] * Vec2::angled(angle)
            })
            .collect()
    };
    let polygon = |points| painter.add(Shape::convex_polygon(points, color, Stroke::NONE));
    match ifac {
        0 => {
            painter.circle_filled(center, radius, color);
        }
        1 => {
            polygon(ring(3, 0.0, &[1.35]));
        }
        2 => {
            polygon(ring(4, 0.5, &[1.25]));
        }
        3 => {
            polygon(ring(4, 0.0, &[1.35]));
        }
        4 => {
            // Not convex, but egui fills a polygon with triangles that all
            // share its first point, and an inner corner sees the whole star.
            polygon(ring(10, 1.0, &[0.65, 1.5]));
        }
        5 => {
            let corners = ring(4, 0.5, &[1.3]);
            let stroke = Stroke::new(0.55 * radius, color);
            painter.line_segment([corners[0], corners[2]], stroke);
            painter.line_segment([corners[1], corners[3]], stroke);
        }
        _ => unreachable!("no symbol for faction {ifac}"),
    }
}

/// The size of a symbol among text, and the radius to draw it with.
const TEXT_SIZE: Vec2 = Vec2::splat(14.0);
const TEXT_RADIUS: f32 = 4.5;

/// A faction's symbol as a widget of its own.
pub fn show(ui: &mut Ui, ifac: usize) {
    let (rect, _) = ui.allocate_exact_size(TEXT_SIZE, Sense::hover());
    let color = ui.visuals().text_color();
    paint(ui.painter(), ifac, rect.center(), TEXT_RADIUS, color);
}

/// A faction's symbol as part of a widget's text, in the text's color.
pub fn atom(ifac: usize) -> Atom<'static> {
    Atom::paint(TEXT_SIZE, move |ui, args| {
        let color = args.fallback_text_color;
        paint(ui.painter(), ifac, args.rect.center(), TEXT_RADIUS, color);
    })
}

/// A candidate's letter on its color.
pub fn chip(ifac: usize) -> RichText {
    RichText::new(format!(" {} ", NAMES[ifac]))
        .strong()
        .color(Color32::WHITE)
        .background_color(COLORS[ifac])
}

/// A candidate's lettered dot, in a gold ring if they win.
pub fn candidate(painter: &egui::Painter, pos: Pos2, ifac: usize, wins: bool) {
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

/// An arrowhead from the middle of its base to its tip, `length` away.
pub fn arrowhead(painter: &egui::Painter, base: Pos2, length: Vec2, color: Color32) {
    let side = 0.7 * length.rot90();
    let corners = vec![base + side, base + length, base - side];
    painter.add(Shape::convex_polygon(corners, color, Stroke::NONE));
}
