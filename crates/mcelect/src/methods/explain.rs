// © Copyright 2026 Topher Cawlfield
// SPDX-License-Identifier: Apache-2.0

//! How one election went, for showing rather than for running many trials.
//!
//! [`MethodSim::explain`](super::MethodSim::explain) holds the election with
//! [`elect`](super::MethodSim::elect), so its result can't differ from the
//! batch runner's, then adds what `elect` doesn't keep: every ballot as cast,
//! and the counts that decided the winner. It allocates freely; the runner
//! never calls it.

use ndarray::Array2;

use super::Standings;

/// One election, step by step: the ballots, then the counts that decided it.
#[derive(Clone, Debug, PartialEq)]
pub struct Explanation {
    /// The result, exactly as [`elect`](super::MethodSim::elect) gave it.
    pub standings: Standings,
    pub ballots: Ballots,
    /// Each candidate's total over every ballot, for methods that add them
    /// up: the column sums of [`Ballots::Marks`] or [`Ballots::Scores`].
    pub totals: Option<Vec<i32>>,
}

/// Every voter's ballot, one row per voter, in the form the method reads.
#[derive(Clone, Debug, PartialEq)]
pub enum Ballots {
    /// Each voter's candidates, favorite first.
    Ranked(Array2<usize>),
    /// How many votes each voter gives each candidate, by candidate: one vote
    /// in all (Plurality), at most one each (Approval), or several to share
    /// (Multivote).
    Marks(Array2<i32>),
    /// The score or points each voter gives each candidate, by candidate:
    /// Range's scores, or Borda's points for each place in a ranking.
    Scores(Array2<i32>),
}

/// A voter × candidate table filled one voter's row at a time.
pub(crate) fn by_voter(
    nvtr: usize,
    ncand: usize,
    mut fill: impl FnMut(usize, &mut [i32]),
) -> Array2<i32> {
    let mut table = Array2::zeros((nvtr, ncand));
    for (ivtr, mut row) in table.rows_mut().into_iter().enumerate() {
        fill(ivtr, row.as_slice_mut().expect("a standard-layout row"));
    }
    table
}
