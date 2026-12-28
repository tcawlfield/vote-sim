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

use super::tallies::favorites_remaining;
use super::{ElectResult, Standings};
use crate::sim::Sim;

/// One election, step by step: the ballots, then the counts that decided it.
#[derive(Clone, Debug, PartialEq)]
pub struct Explanation {
    /// The result, exactly as [`elect`](super::MethodSim::elect) gave it.
    pub standings: Standings,
    pub ballots: Ballots,
    /// Each candidate's total over every ballot, for methods that add them
    /// up: the column sums of [`Ballots::Marks`] or [`Ballots::Scores`].
    pub totals: Option<Vec<i32>>,
    /// `[(ivtr, s)]` is the lowest utility that earns a candidate a score of
    /// `s + 1` from voter `ivtr`, for methods that score by utility (Range,
    /// Approval, STAR). Never decreasing along a row; strategic voters can skip
    /// scores, whose thresholds then equal the next one's. Infinite for a
    /// voter who likes everyone equally, and so scores them all 0.
    pub thresholds: Option<Array2<f64>>,
    /// The rounds of an elimination count (IRV, BTR-IRV), first to last;
    /// empty for other methods.
    pub rounds: Vec<Round>,
    /// `[(i, j)]` counts the voters who prefer candidate `i` to `j`, for
    /// methods that compare candidates head to head (STAR's runoff, Minimax,
    /// Ranked Pairs, BTR-IRV). A voter who likes two equally counts for
    /// neither.
    pub pairwise: Option<Array2<i32>>,
    /// Ranked Pairs' pairs, strongest first, and whether each was locked in,
    /// in the pass that found the winner; empty for other methods.
    pub locks: Vec<Lock>,
}

impl Explanation {
    /// The result and ballots, with no counts yet.
    pub(crate) fn new(standings: Standings, ballots: Ballots) -> Explanation {
        Explanation {
            standings,
            ballots,
            totals: None,
            thresholds: None,
            rounds: Vec::new(),
            pairwise: None,
            locks: Vec::new(),
        }
    }
}

/// One round of an elimination count: every ballot counts for its voter's
/// favorite among the candidates still standing.
#[derive(Clone, Debug, PartialEq)]
pub struct Round {
    /// Each candidate's votes this round, `None` once eliminated.
    pub tallies: Vec<Option<i32>>,
    /// The candidate each voter's ballot counts for this round.
    pub vote_of: Vec<usize>,
    /// BTR-IRV's bottom two, the one kept first: it beats the other
    /// head-to-head (or ties, and has more votes).
    pub bottom_two: Option<(usize, usize)>,
    /// The candidate who goes out after this round; `None` in the last.
    pub eliminated: Option<usize>,
}

/// One pair in Ranked Pairs' lock list: `winner` beats `loser` head-to-head
/// by `margin` votes, and the pair is `locked` in unless it's a tie (margin
/// 0) or would close a cycle among the pairs locked so far.
#[derive(Clone, Debug, PartialEq)]
pub struct Lock {
    pub winner: usize,
    pub loser: usize,
    pub margin: i32,
    pub locked: bool,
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

impl Ballots {
    /// Whether voter `ivtr`'s ballot puts candidate `i` above `j`: the ballots
    /// a pairwise count adds up. (For a ranking, the method counts from the
    /// utilities, so a voter who likes `i` and `j` exactly equally counts for
    /// neither, though their ranking has to put one first.)
    pub fn prefers(&self, ivtr: usize, i: usize, j: usize) -> bool {
        match self {
            Ballots::Ranked(ranks) => {
                let place = |icand| ranks.row(ivtr).iter().position(|&c| c == icand);
                place(i) < place(j)
            }
            Ballots::Marks(table) | Ballots::Scores(table) => table[(ivtr, i)] > table[(ivtr, j)],
        }
    }
}

/// `[(i, j)]` counts the voters who like candidate `i` better than `j`: the
/// counts behind `Sim::i_beats_j_by`'s margins.
pub(crate) fn pairwise_preferences(sim: &Sim) -> Array2<i32> {
    let mut prefer = Array2::zeros((sim.ncand, sim.ncand));
    for vscores in sim.scores.rows() {
        for (i, &si) in vscores.iter().enumerate() {
            for (j, &sj) in vscores.iter().enumerate() {
                if si > sj {
                    prefer[(i, j)] += 1;
                }
            }
        }
    }
    prefer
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

/// Recount an elimination count round by round, given who went out in each
/// (`out_order`, from `elect`). The last round is the one after the last
/// elimination.
pub(crate) fn elimination_rounds(sim: &Sim, out_order: &[ElectResult]) -> Vec<Round> {
    let mut eliminated = vec![false; sim.ncand];
    let mut rounds = Vec::with_capacity(out_order.len() + 1);
    for iround in 0..=out_order.len() {
        let vote_of: Vec<usize> = favorites_remaining(sim, &eliminated).collect();
        let mut tallies: Vec<Option<i32>> =
            eliminated.iter().map(|&out| (!out).then_some(0)).collect();
        for &icand in &vote_of {
            *tallies[icand].as_mut().expect("votes go to those standing") += 1;
        }
        let out = out_order.get(iround).map(|r| r.cand);
        if let Some(icand) = out {
            eliminated[icand] = true;
        }
        rounds.push(Round {
            tallies,
            vote_of,
            bottom_two: None,
            eliminated: out,
        });
    }
    rounds
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn a_ballot_prefers_what_it_ranks_or_scores_higher() {
        let ranked = Ballots::Ranked(array![[2, 0, 1]]);
        assert!(ranked.prefers(0, 2, 1));
        assert!(ranked.prefers(0, 0, 1));
        assert!(!ranked.prefers(0, 1, 2));
        let scored = Ballots::Scores(array![[3, 3, 0]]);
        assert!(scored.prefers(0, 0, 2));
        assert!(!scored.prefers(0, 0, 1), "an equal score prefers neither");
        assert!(!scored.prefers(0, 1, 0));
    }
}
