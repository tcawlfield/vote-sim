// © Copyright 2026 Topher Cawlfield
// SPDX-License-Identifier: Apache-2.0

//! The controls: a column of sections, each a grid with a setting's name on
//! the left and its slider or menu on the right.

use eframe::egui::{self, Atoms, IntoAtoms, Slider};

use crate::scene::{Faction, MAX_VOTERS, MethodChoice, Scene};
use crate::symbols::{self, MAX_CANDIDATES, NAMES};
use crate::yee::YeeTarget;

/// Where a new candidate (and its faction's center) goes when one is added.
const NEW_FACTION_SPOTS: [[f64; 2]; MAX_CANDIDATES] = [
    [-0.5, 0.2],
    [0.1, -0.1],
    [0.6, 0.4],
    [-0.3, -0.6],
    [0.5, -0.5],
    [0.0, 0.7],
];

/// The width of the column of names, the same in every section so that the
/// sliders line up.
const NAME_WIDTH: f32 = 84.0;
const SOURCE_URL: &str = "https://github.com/tcawlfield/vote-sim";

/// Show every control. `yee_status` is how far the Yee map has got, if there
/// is one.
pub fn show(
    ui: &mut egui::Ui,
    scene: &mut Scene,
    yee_target: &mut Option<YeeTarget>,
    yee_status: Option<String>,
    show_utilities: &mut bool,
) {
    ui.label("See how voting methods turn the same voters into different winners.");
    ui.separator();
    section(ui, "Election", |ui| election(ui, scene));
    ui.separator();
    section(ui, "Voters", |ui| voters(ui, scene));
    ui.separator();
    section(ui, "Faction popularity", |ui| popularities(ui, scene));
    ui.weak("Drag a faction's center (a ringed symbol) or a candidate (a letter).");
    ui.separator();
    section(ui, "Show", |ui| {
        views(ui, scene, yee_target, show_utilities);
    });
    // Last, so that nothing moves when it comes and goes.
    if let Some(status) = yee_status {
        ui.weak(status);
    }
}

/// What this is and where it comes from.
pub fn about(ui: &mut egui::Ui) {
    ui.horizontal(|ui| {
        ui.weak(concat!("mcelect ", env!("CARGO_PKG_VERSION")));
        ui.add(egui::Hyperlink::from_label_and_url("Source", SOURCE_URL).open_in_new_tab(true));
    });
}

/// A heading and a two-column grid for `rows` to fill.
fn section(ui: &mut egui::Ui, title: &str, rows: impl FnOnce(&mut egui::Ui)) {
    ui.heading(title);
    egui::Grid::new(title)
        .num_columns(2)
        .min_col_width(NAME_WIDTH)
        .show(ui, rows);
}

/// A row of a section's grid: a name and the slider it belongs to.
fn slider(ui: &mut egui::Ui, name: &str, slider: Slider<'_>) {
    let label = ui.label(name);
    ui.add(slider).labelled_by(label.id);
    ui.end_row();
}

fn election(ui: &mut egui::Ui, scene: &mut Scene) {
    ui.label("Method");
    egui::ComboBox::from_id_salt("method")
        .selected_text(scene.method.label())
        .show_ui(ui, |ui| {
            for method in MethodChoice::ALL {
                ui.selectable_value(&mut scene.method, method, method.label());
            }
        });
    ui.end_row();

    let mut ncand = scene.factions.len();
    slider(
        ui,
        "Candidates",
        Slider::new(&mut ncand, 2..=MAX_CANDIDATES),
    );
    scene.factions.truncate(ncand);
    while scene.factions.len() < ncand {
        let spot = NEW_FACTION_SPOTS[scene.factions.len()];
        scene.factions.push(Faction {
            candidate: spot,
            voter_center: spot,
            popularity: 0.0,
        });
    }
}

fn voters(ui: &mut egui::Ui, scene: &mut Scene) {
    let number = Slider::new(&mut scene.nvtr, 2..=MAX_VOTERS).logarithmic(true);
    slider(ui, "Number", number);
    slider(
        ui,
        "Spread",
        Slider::new(&mut scene.voter_spread, 0.0..=0.8),
    );

    ui.checkbox(&mut scene.symmetric_voters, "Symmetric");
    if ui.button("New voters").clicked() {
        scene.seed += 1;
    }
    ui.end_row();
}

fn popularities(ui: &mut egui::Ui, scene: &mut Scene) {
    for (ifac, faction) in scene.factions.iter_mut().enumerate() {
        symbols::show(ui, ifac);
        ui.add(Slider::new(&mut faction.popularity, 0.0..=3.0));
        ui.end_row();
    }
}

fn views(
    ui: &mut egui::Ui,
    scene: &Scene,
    yee_target: &mut Option<YeeTarget>,
    show_utilities: &mut bool,
) {
    ui.checkbox(show_utilities, "Utilities")
        .on_hover_text("Show how much each voter likes each candidate.");
    ui.end_row();

    let choices = YeeTarget::choices(scene);
    *yee_target = yee_target.filter(|target| choices.contains(target));
    ui.label("Yee map");
    egui::ComboBox::from_id_salt("yee")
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
    ui.end_row();
}

/// A Yee map choice as its menu shows it.
fn yee_label(target: Option<YeeTarget>) -> Atoms<'static> {
    match target {
        None => "Off".into_atoms(),
        Some(YeeTarget::Voters(ifac)) => (symbols::atom(ifac), "voters").into_atoms(),
        Some(YeeTarget::Candidate(ifac)) => format!("Candidate {}", NAMES[ifac]).into_atoms(),
    }
}
