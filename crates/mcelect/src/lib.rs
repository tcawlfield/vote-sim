// © Copyright 2026 Topher Cawlfield
// SPDX-License-Identifier: Apache-2.0

pub mod committee_welfare;
pub mod config;
pub mod considerations;
#[cfg(feature = "batch")]
mod cov_matrix;
#[cfg(feature = "batch")]
mod method_tracker;
pub mod methods;
pub mod out_types;
#[cfg(feature = "batch")]
mod run;
#[cfg(feature = "batch")]
mod run_multi;
#[cfg(feature = "batch")]
mod runner;
pub mod sim;

pub use config::Config;
#[cfg(feature = "batch")]
pub use run::{run_sims, simulate};
