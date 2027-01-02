// © Copyright 2026 Topher Cawlfield
// SPDX-License-Identifier: Apache-2.0

//! Plain-data structs for the per-trial output of the simulation.
//!
//! The simulation loop fills a `Vec<ExperimentResult>` (one entry per election
//! trial); with the `batch` feature, `ExperimentResult::to_record_batch`
//! serializes a slice of them into the Arrow `RecordBatch` that gets written to
//! parquet, via `serde_arrow` (see the `arrow` submodule).

use std::collections::BTreeMap;

#[cfg(feature = "batch")]
mod arrow;

/// This type defines a row of our Parquet output, one per trial.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[non_exhaustive]
pub struct ExperimentResult {
    /// Regret-rank of the utilitarian-ideal candidate. Always 0: candidates are
    /// reported in increasing-regret order, so the ideal one is first.
    pub ideal_cand: u32,
    /// Per-candidate regret, in increasing-regret order (length `ncand`).
    pub cand_regret: Vec<f64>,
    /// Candidate likability scores in the same order, when the config has a
    /// Likability consideration (length `ncand`).
    pub likability: Option<Vec<f64>>,
    /// Candidate positions in issue space in the same order, when the config has
    /// an Issues consideration (`ncand` rows of `dim` coordinates).
    pub issues: Option<Vec<Vec<f64>>>,
    /// Candidate positions in faction-issue space in the same order, when the config
    /// has an electorate consideration (`ncand` rows of `dim` coordinates).
    pub electorate: Option<ElectorateInfo>,
    /// Each faction's mean utility for each candidate, in increasing-regret
    /// order (a row of `ncand` per faction): how well every possible winner
    /// suits them. NaN for a faction with no voters this trial. Factions are
    /// the Electorate's, or else an Irrational's camps. Only when there's more
    /// than one; otherwise the column is left out.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub faction_utility: Option<Vec<Vec<f64>>>,
    /// Lower-triangular candidate/candidate utility covariance, reordered by
    /// increasing regret (row `i` has `i + 1` entries).
    pub cov_matrix: Vec<Vec<f64>>,
    /// Number of candidates in the Smith set.
    pub num_smith: u32,
    /// Whether each candidate (increasing-regret order) is in the Smith set.
    pub in_smith: Vec<bool>,
    /// One entry per voting method, keyed by the method's column name. Becomes an
    /// Arrow struct column with one field per method (BTreeMap => stable field
    /// order); the field set is discovered from the data, not the type.
    pub methods: BTreeMap<String, MethodResult>,
}

/// Represents the winner of the election according to the given method.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[non_exhaustive]
pub struct MethodResult {
    /// Regret-rank of the method's winner (0 == utilitarian-ideal winner).
    pub winner: u32,
    /// Regret of the method's winner.
    pub regret: f64,
}

/// Electorate info for candidates
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[non_exhaustive]
pub struct ElectorateInfo {
    /// The positions of each candidate in the electorate's issue space.
    pub positions: Vec<Vec<f64>>,
    /// The faction to which each candidate belongs.
    pub faction: Vec<u32>,
    /// The likability of each candidate within their faction.
    pub in_group_likability: Vec<f64>,
    /// How many voters were drawn into each faction this trial, by faction
    /// number (as in `faction`). Each faction's share of the voters, the
    /// baseline for its fair share of a committee.
    pub faction_voters: Vec<u32>,
}

/// One row of multi-winner ("committee") election output, one per trial.
///
/// The candidate-level fields mirror [`ExperimentResult`] (regret order,
/// consideration positions, covariance, Smith set) -- none of that depends on
/// how many winners get chosen. There's no `ideal_cand` here: the reference
/// committee used to judge a method's `regret` is implicitly
/// `cand_regret[0..committee_size]`, the individually-lowest-regret
/// candidates. That standard is majoritarian; the optional `welfare` columns
/// judge committees by other standards, including proportional ones (see
/// [`crate::committee_welfare`]).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[non_exhaustive]
pub struct CommitteeResult {
    /// Per-candidate regret, in increasing-regret order (length `ncand`).
    pub cand_regret: Vec<f64>,
    /// Candidate likability scores in the same order, when the config has a
    /// Likability consideration (length `ncand`).
    pub likability: Option<Vec<f64>>,
    /// Candidate positions in issue space in the same order, when the config has
    /// an Issues consideration (`ncand` rows of `dim` coordinates).
    pub issues: Option<Vec<Vec<f64>>>,
    /// Candidate positions in faction-issue space in the same order, when the
    /// config has an Electorate consideration (`ncand` rows of `dim`
    /// coordinates).
    pub electorate: Option<ElectorateInfo>,
    /// Each faction's mean utility for each candidate, in increasing-regret
    /// order (a row of `ncand` per faction): how well every possible winner
    /// suits them. NaN for a faction with no voters this trial. Factions are
    /// the Electorate's, or else an Irrational's camps. Only when there's more
    /// than one; otherwise the column is left out.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub faction_utility: Option<Vec<Vec<f64>>>,
    /// Lower-triangular candidate/candidate utility covariance, reordered by
    /// increasing regret (row `i` has `i + 1` entries).
    pub cov_matrix: Vec<Vec<f64>>,
    /// Number of candidates in the Smith set.
    pub num_smith: u32,
    /// Whether each candidate (increasing-regret order) is in the Smith set.
    pub in_smith: Vec<bool>,
    /// One entry per committee method, keyed by the method's column name.
    pub methods: BTreeMap<String, CommitteeMethodResult>,
    /// The best and mean welfare over every possible committee, per configured
    /// welfare function (keyed by its column name). Only when the config has
    /// `committee_welfare`; otherwise the column is left out.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub welfare: Option<BTreeMap<String, WelfareBounds>>,
}

/// One welfare function's best and mean over every possible committee in a
/// trial: the yardsticks for [`MethodWelfare::regret`].
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[non_exhaustive]
pub struct WelfareBounds {
    pub best: f64,
    pub mean: f64,
}

/// One method's committee under one welfare function.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[non_exhaustive]
pub struct MethodWelfare {
    /// The committee's welfare, in [0, 1].
    pub value: f64,
    /// `(best - value) / (best - mean)`: 0 for the best committee, 1 for an
    /// average one.
    pub regret: f64,
}

/// One multi-winner method's elected committee for a trial.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[non_exhaustive]
pub struct CommitteeMethodResult {
    /// Regret-ranks of the elected committee (length `committee_size`), in the
    /// order the method returned them.
    pub winners: Vec<u32>,
    /// Mean regret of the committee's members. See [`CommitteeResult`]'s docs
    /// for the reference committee this is naturally compared against.
    pub regret: f64,
    /// The committee under each configured welfare function, keyed by its
    /// column name. Only when the config has `committee_welfare`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub welfare: Option<BTreeMap<String, MethodWelfare>>,
}
