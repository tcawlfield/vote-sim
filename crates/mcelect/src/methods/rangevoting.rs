// © Copyright 2026 Topher Cawlfield
// SPDX-License-Identifier: Apache-2.0

use ndarray::{ArrayView, ArrayView1, Ix1};
use serde::{Deserialize, Serialize};

use super::ColName;
use super::explain::by_voter;
use super::results::{Standings, Strategy};
use super::tallies::{Tallies, tally_votes, tie_rng};
use super::{Ballots, Explanation, MethodSim};
use crate::sim::Sim;
use rand::rngs::StdRng;

#[derive(Debug, Serialize, Deserialize, Clone, PartialEq)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct RangeVoting {
    pub strat: Strategy,
    pub nranks: i32,
    #[serde(default = "default_stretch")]
    strategic_stretch_factor: f64,
    /// Replaces the default output column name; see [`ColName`].
    #[serde(default, skip_serializing_if = "ColName::is_default")]
    pub colname: ColName,
}

fn default_stretch() -> f64 {
    4.0
}

#[derive(Debug)]
pub struct RangeVotingSim {
    params: RangeVoting,
    tallies: Tallies,
    standings: Standings,
    /// Settles ties for first; see [`tie_rng`].
    tie_rng: StdRng,
    ballot: Tallies,
}

impl RangeVoting {
    /// Check the parameters: a ballot needs at least two scores to choose
    /// between (`fill_range_ballot` divides by `nranks - 1`).
    pub fn validate(&self) -> Result<(), String> {
        if self.nranks < 2 {
            return Err(format!("Range needs nranks >= 2, not {}", self.nranks));
        }
        Ok(())
    }

    /// The output column name for this method's results: the configured
    /// `colname`, or else the method's default.
    pub fn colname(&self) -> String {
        self.colname.or_else(|| {
            if self.nranks == 2 {
                match self.strat {
                    Strategy::Honest => "aprv_h".to_string(),
                    Strategy::Strategic => "aprv_s".to_string(),
                }
            } else {
                match self.strat {
                    Strategy::Honest => format!("range_{}_h", self.nranks),
                    Strategy::Strategic => format!("range_{}_s", self.nranks),
                }
            }
        })
    }

    /// When strategic, the honest `RangeVoting` whose result serves as this
    /// method's pre-election poll. `strategic_stretch_factor` doesn't affect
    /// honest ballots, so it's reset to its default: the poll then compares
    /// equal to an honest `RangeVoting` configured the ordinary way.
    pub fn honest_poll(&self) -> Option<Self> {
        matches!(self.strat, Strategy::Strategic).then(|| Self {
            strat: Strategy::Honest,
            strategic_stretch_factor: default_stretch(),
            colname: ColName::default(),
            ..self.clone()
        })
    }

    pub fn new_sim(&self, sim: &Sim) -> RangeVotingSim {
        RangeVotingSim {
            params: self.clone(),
            tallies: vec![0; sim.ncand],
            standings: Standings::with_capacity(sim.ncand),
            tie_rng: tie_rng(&self.colname()),
            ballot: vec![0; sim.ncand],
        }
    }
}

impl MethodSim for RangeVotingSim {
    fn elect(&mut self, sim: &Sim, honest_rslt: Option<&Standings>) -> &Standings {
        self.tallies.fill(0);
        for vscores in sim.scores.outer_iter() {
            let p = &self.params;
            fill_scored_ballot(
                p.strat,
                p.nranks,
                p.strategic_stretch_factor,
                &vscores,
                honest_rslt,
                &mut self.ballot,
            );
            for (tally, ballot) in self.tallies.iter_mut().zip(&self.ballot) {
                *tally += ballot;
            }
        }
        log::debug!("{} tallies: {:?}", self.name(), self.tallies);
        tally_votes(&self.tallies, &mut self.standings, &mut self.tie_rng);
        &self.standings
    }

    fn explain(&mut self, sim: &Sim, poll: Option<&Standings>) -> Explanation {
        let standings = self.elect(sim, poll).clone();
        let scores = by_voter(sim.nvtr, sim.ncand, |ivtr, ballot| {
            let p = &self.params;
            fill_scored_ballot(
                p.strat,
                p.nranks,
                p.strategic_stretch_factor,
                &sim.scores.row(ivtr),
                poll,
                ballot,
            );
        });
        // Approval's scores are 0 or 1: marks, not numbers.
        let ballots = if self.params.nranks == 2 {
            Ballots::Marks(scores)
        } else {
            Ballots::Scores(scores)
        };
        Explanation {
            totals: Some(self.tallies.clone()),
            ..Explanation::new(standings, ballots)
        }
    }

    fn name(&self) -> String {
        if self.params.nranks == 2 {
            format!("Approval, {:?}", self.params.strat)
        } else {
            format!("Range 1-{}, {:?}", self.params.nranks, self.params.strat)
        }
    }

    fn colname(&self) -> String {
        self.params.colname()
    }
}

/// Fill `ballot` with a voter's scores from 0 to `nranks - 1`, given their
/// utilities `vscores`: Range's and STAR's ballots. Strategic voters stretch
/// the scores of every candidate they like at least as well as the poll's
/// front-runners on average, by `stretch_factor`.
pub(super) fn fill_scored_ballot(
    strat: Strategy,
    nranks: i32,
    stretch_factor: f64,
    vscores: &ArrayView1<f64>,
    poll: Option<&Standings>,
    ballot: &mut [i32],
) {
    match strat {
        Strategy::Honest => fill_range_ballot(vscores, nranks, ballot),
        Strategy::Strategic => {
            let poll = poll.expect("a strategic scored ballot needs an honest poll");
            let score_break = (vscores[poll.winner().cand] + vscores[poll.runnerup().cand]) / 2.0;
            fill_range_ballot_strat(vscores, nranks, ballot, score_break, stretch_factor);
        }
    }
}

pub fn fill_range_ballot(scores: &ArrayView<f64, Ix1>, ranks: i32, ballot: &mut [i32]) {
    let min_score = scores.iter().copied().reduce(f64::min).unwrap();
    let max_score = scores.iter().copied().reduce(f64::max).unwrap();
    // "ranks - 1" -- we give half a ranksz to the max and min score regions,
    // making our max and min score more likely to be given to only one candidate.
    let ranksz = (max_score - min_score) / ((ranks - 1) as f64);
    for (icand, score) in scores.iter().enumerate() {
        // We use a half rank size for scores of 0 and nranks-1.
        let r = ((score - min_score) / ranksz + 0.5).floor() as i32;
        ballot[icand] = r;
    }
}

pub fn fill_range_ballot_strat(
    scores: &ArrayView<f64, Ix1>,
    ranks: i32,
    ballot: &mut [i32],
    score_break: f64,
    stretch_factor: f64,
) {
    let min_score = scores.iter().copied().reduce(f64::min).unwrap();
    let max_score = scores.iter().copied().reduce(f64::max).unwrap();
    let score_range = max_score - min_score;
    let stretched_max = min_score + score_range * stretch_factor;
    let ranksz = score_range * stretch_factor / ((ranks - 1) as f64);
    for (icand, &score) in scores.iter().enumerate() {
        let mod_score = if score < score_break {
            score
        } else {
            stretched_max - (max_score - score)
        };
        let r = ((mod_score - min_score) / ranksz + 0.5).floor() as i32;
        ballot[icand] = r;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::Sim;

    #[test]
    fn test_fill_range() {
        let scores = ndarray::Array::from_iter((0..100).map(|i| -9.111 + i as f64));
        let mut ballot = vec![0; 100];
        fill_range_ballot(&scores.view(), 100, &mut ballot);
        for (i, &b) in ballot.iter().enumerate() {
            assert_eq!(i as i32, b);
        }

        let scores = ndarray::array![10., 10.9, 12.7, 18.1, 19.0];
        // With a range of 0-9, 10 equal steps are 0.9 each.
        let mut ballot = vec![999; 5]; // fill value gets overwritten (prove this)
        fill_range_ballot_strat(&scores.view(), 100, &mut ballot, 11.5, 10.0);
        assert_eq!(ballot, &[0, 1, 92, 98, 99]);
    }

    #[test]
    fn test_range_voting() {
        let mut sim = Sim::new(3, 6);
        sim.scores = ndarray::array![
            [0., 5., 9.], // with strategy: 0., 9., 9.
            [0., 5., 9.], //                0., 9., 9.
            [1., 0., 9.], //                0., 0., 9.
            [9., 0., 2.], //                9., 0., 0.
            [9., 5., 0.], //                9., 9., 0.
            [9., 5., 0.], //                9., 9., 0.
                          // ttls: 28, 20, 29            27, 36, 27
        ];
        let mut method = RangeVoting {
            strat: Strategy::Honest,
            nranks: 10,
            strategic_stretch_factor: 2.0,
            colname: ColName::default(),
        }
        .new_sim(&sim);
        let honest_results = method.elect(&sim, None).clone();
        assert_eq!(honest_results.winner().cand, 2);
        assert_eq!(honest_results.runnerup().cand, 0);

        let mut method2 = RangeVoting {
            strat: Strategy::Strategic,
            nranks: 10,
            strategic_stretch_factor: 1000., // votes become 0's and 10's
            colname: ColName::default(),
        }
        .new_sim(&sim);
        let strat_results = method2.elect(&sim, Some(&honest_results)).clone();
        assert_eq!(strat_results.winner().cand, 1);
    }

    #[test]
    fn explain_shows_scores_or_approval_marks() {
        let mut sim = Sim::new(3, 2);
        sim.scores = ndarray::array![[0., 5., 9.], [9., 0., 2.]];
        let range = |nranks| {
            RangeVoting {
                strat: Strategy::Honest,
                nranks,
                strategic_stretch_factor: default_stretch(),
                colname: ColName::default(),
            }
            .new_sim(&sim)
        };

        let scores = range(10).explain(&sim, None);
        assert_eq!(
            scores.ballots,
            Ballots::Scores(ndarray::array![[0, 5, 9], [9, 0, 2]])
        );
        assert_eq!(scores.totals, Some(vec![9, 5, 11]));

        let approval = range(2).explain(&sim, None);
        assert_eq!(
            approval.ballots,
            Ballots::Marks(ndarray::array![[0, 1, 1], [1, 0, 0]])
        );
        assert_eq!(approval.totals, Some(vec![1, 1, 1]));
    }
}
