// © Copyright 2026 Topher Cawlfield
// SPDX-License-Identifier: Apache-2.0

//! An interactive view of single elections on a 2-D issue space. Runs natively
//! (`cargo run -p mcelect-gui`) or in the browser (`trunk serve`, from this
//! crate's directory).

mod app;
mod canvas;
mod controls;
mod counts;
mod scene;
mod symbols;
mod voter_tables;
mod yee;

#[cfg(not(target_arch = "wasm32"))]
fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default().with_inner_size([1360.0, 720.0]),
        ..Default::default()
    };
    eframe::run_native(
        "mcelect",
        options,
        Box::new(|cc| Ok(Box::new(app::App::new(cc)))),
    )
}

#[cfg(target_arch = "wasm32")]
fn main() {
    use eframe::wasm_bindgen::JsCast as _;

    eframe::WebLogger::init(log::LevelFilter::Warn).ok();
    wasm_bindgen_futures::spawn_local(async {
        let document = web_sys::window()
            .and_then(|window| window.document())
            .expect("a browser window with a document");
        let canvas = document
            .get_element_by_id("mcelect_canvas")
            .and_then(|element| element.dyn_into::<web_sys::HtmlCanvasElement>().ok())
            .expect("index.html has a canvas with id mcelect_canvas");
        let started = eframe::WebRunner::new()
            .start(
                canvas,
                eframe::WebOptions::default(),
                Box::new(|cc| Ok(Box::new(app::App::new(cc)))),
            )
            .await;
        // Say why on the page, rather than leaving it blank.
        if let Err(err) = started {
            log::error!("failed to start eframe: {err:?}");
            if let Some(message) = document.get_element_by_id("start_error") {
                message.set_text_content(Some(&format!(
                    "The app couldn't start: {err:?}. It needs WebGL; \
                     see chrome://gpu or about:support."
                )));
            }
        }
    });
}
