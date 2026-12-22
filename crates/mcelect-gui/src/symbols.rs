// © Copyright 2026 Topher Cawlfield
// SPDX-License-Identifier: Apache-2.0

//! The voter factions' symbols. They're drawn rather than typed: egui's
//! default fonts have them only between them, at different sizes and heights.

use std::f32::consts::TAU;

use eframe::egui::{Atom, Color32, Painter, Pos2, Sense, Shape, Stroke, Ui, Vec2};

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
