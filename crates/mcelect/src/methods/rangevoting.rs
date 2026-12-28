// © Copyright 2026 Topher Cawlfield
// SPDX-License-Identifier: Apache-2.0

use ndarray::{Array2, ArrayView, ArrayView1, Ix1};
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
    /// How far strategic voters exaggerate, at least 1: they stretch their
    /// scale by this much in between the two front-runners,
    /// so their preferred leading candidate gets additional score separation.
    /// 1.0 is the same as honest. Doesn't affect honest ballots.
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
    /// between (`fill_range_ballot` divides by `nranks - 1`), and a stretch
    /// below 1 would squeeze scores together, or even swap them.
    pub fn validate(&self) -> Result<(), String> {
        if self.nranks < 2 {
            return Err(format!("Range needs nranks >= 2, not {}", self.nranks));
        }
        if self.strategic_stretch_factor.is_nan() || self.strategic_stretch_factor < 1.0 {
            return Err(format!(
                "Range needs strategic_stretch_factor >= 1, not {}",
                self.strategic_stretch_factor
            ));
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
        let p = &self.params;
        let thresholds = score_thresholds(p.strat, p.nranks, p.strategic_stretch_factor, sim, poll);
        Explanation {
            totals: Some(self.tallies.clone()),
            thresholds: Some(thresholds),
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
            let score_break = strategic_break(vscores, poll);
            fill_range_ballot_strat(vscores, nranks, ballot, score_break, stretch_factor);
        }
    }
}

/// The utility from which strategic voters stretch their scores: halfway
/// between the poll's front-runners.
fn strategic_break(vscores: &ArrayView1<f64>, poll: Option<&Standings>) -> f64 {
    let poll = poll.expect("a strategic scored ballot needs an honest poll");
    (vscores[poll.winner().cand] + vscores[poll.runnerup().cand]) / 2.0
}

/// [`Explanation::thresholds`] for the ballots [`fill_scored_ballot`] fills:
/// the utilities at which each voter's score goes up. Relies on
/// `stretch_factor` being at least 1, as `validate` requires; less could score
/// a candidate below another the voter likes less.
pub(super) fn score_thresholds(
    strat: Strategy,
    nranks: i32,
    stretch_factor: f64,
    sim: &Sim,
    poll: Option<&Standings>,
) -> Array2<f64> {
    let mut thresholds = Array2::zeros((sim.nvtr, (nranks - 1) as usize));
    for (vscores, mut row) in sim.scores.rows().into_iter().zip(thresholds.rows_mut()) {
        let min_score = vscores.iter().copied().reduce(f64::min).unwrap();
        let max_score = vscores.iter().copied().reduce(f64::max).unwrap();
        let score_range = max_score - min_score;
        if score_range == 0.0 {
            row.fill(f64::INFINITY);
            continue;
        }
        let (score_break, stretch) = match strat {
            Strategy::Honest => (f64::INFINITY, 1.0),
            Strategy::Strategic => (strategic_break(&vscores, poll), stretch_factor),
        };
        let ranksz = score_range * stretch / ((nranks - 1) as f64);
        // How much a utility from the break up is raised before it's scored.
        let raise = score_range * (stretch - 1.0);
        for (i, threshold) in row.iter_mut().enumerate() {
            // The lowest score takes only half a step; see `fill_range_ballot`.
            let needed = min_score + (i as f64 + 0.5) * ranksz;
            *threshold = if needed < score_break {
                needed
            } else {
                (needed - raise).max(score_break)
            };
        }
    }
    thresholds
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

    #[test]
    fn honest_thresholds_are_evenly_spaced() {
        let mut sim = Sim::new(3, 2);
        sim.scores = ndarray::array![[0., 5., 10.], [3., 3., 3.]];
        let thresholds = score_thresholds(Strategy::Honest, 6, 4.0, &sim, None);
        let never = f64::INFINITY;
        assert_eq!(
            thresholds,
            ndarray::array![[1., 3., 5., 7., 9.], [never, never, never, never, never]]
        );
        let approval = score_thresholds(Strategy::Honest, 2, 4.0, &sim, None);
        assert_eq!(approval, ndarray::array![[5.], [never]]);
    }

    /// Scores 1 to 4 are all skipped: a strategic voter jumps from 0 to 5
    /// halfway between the front-runners.
    #[test]
    fn strategic_thresholds_meet_between_the_front_runners() {
        let mut sim = Sim::new(3, 1);
        sim.scores = ndarray::array![[0., 4., 10.]];
        let mut poll = Standings::with_capacity(3);
        for (cand, score) in [(2, 9.0), (1, 5.0), (0, 0.0)] {
            poll.push(cand, score);
        }
        let thresholds = score_thresholds(Strategy::Strategic, 6, 100.0, &sim, Some(&poll));
        assert_eq!(thresholds, ndarray::array![[7., 7., 7., 7., 7.]]);
    }
}
