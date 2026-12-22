// © Copyright 2026 Topher Cawlfield
// SPDX-License-Identifier: Apache-2.0

use log::debug;
use serde::{Deserialize, Serialize};

use super::ColName;
use super::explain::elimination_rounds;
use super::results::{ElectResult, Standings};
use super::tallies::{Tallies, favorites_remaining, standings_after_elimination};
use super::{Ballots, Explanation, MethodSim};
use crate::sim::Sim;

#[derive(Debug, Serialize, Deserialize, Clone, PartialEq, Default)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct InstantRunoff {
    // pub strat: Strategy,
    /// Replaces the default output column name; see [`ColName`].
    #[serde(default, skip_serializing_if = "ColName::is_default")]
    pub colname: ColName,
}

#[derive(Debug)]
pub struct IRVSim {
    _p: InstantRunoff,
    tallies: Tallies,
    eliminated: Vec<bool>,
    /// The eliminated, in the order they went out, with their votes then.
    out_order: Vec<ElectResult>,
    standings: Standings,
}

impl InstantRunoff {
    /// The output column name for this method's results: the configured
    /// `colname`, or else the method's default.
    pub fn colname(&self) -> String {
        self.colname.or_else(|| "IRV_h".to_string())
        // TODO: Implement strategic variant
        // match self.p.strat {
        //     Strategy::Honest => "IRV_h".to_string(),
        //     Strategy::Strategic => "IRV_s".to_string(),
        // }
    }

    pub fn new_sim(&self, sim: &Sim) -> IRVSim {
        IRVSim {
            _p: self.clone(),
            tallies: vec![0; sim.ncand],
            eliminated: vec![false; sim.ncand],
            out_order: Vec::with_capacity(sim.ncand),
            standings: Standings::with_capacity(sim.ncand),
        }
    }
}

impl MethodSim for IRVSim {
    fn elect(&mut self, sim: &Sim, _honest_rslt: Option<&Standings>) -> &Standings {
        self.eliminated.fill(false);
        self.out_order.clear();
        loop {
            debug!("IRV round: eliminated = {:?}", self.eliminated);
            // Tally up the votes -- each voter's favorite non-eliminated candidate gets a tally.
            self.tallies.fill(0);
            for icand in favorites_remaining(sim, &self.eliminated) {
                self.tallies[icand] += 1;
            }
            debug!("  tallies are: {:?}", self.tallies);

            // Find top and bottom candidates
            let mut top_cand = sim.ncand; // invalid index
            let mut bot_cand = sim.ncand;
            let mut top_votes = 0;
            let mut bot_votes = sim.nvtr as i32;
            let mut runner_up = sim.ncand;
            let mut runup_votes = 0;
            for (icand, &votes) in self.tallies.iter().enumerate() {
                if self.eliminated[icand] {
                    continue;
                }
                if votes >= top_votes {
                    runner_up = top_cand; // First trip, runner-up still invalid. That's okay.
                    runup_votes = top_votes;
                    top_cand = icand;
                    top_votes = votes;
                } else if votes > runup_votes {
                    runner_up = icand;
                    runup_votes = votes;
                }
                if votes < bot_votes {
                    bot_cand = icand;
                    bot_votes = votes;
                }
            }

            debug!(
                "top_cand = {}, runner_up = {}, bot_cand = {}",
                top_cand, runner_up, bot_cand
            );
            // Do we have an election, or not?
            if top_votes >= (sim.nvtr as i32 + 1) / 2 || runner_up == bot_cand {
                // The runner-up is unset when no other candidate has a vote.
                let runner_up = (runner_up < sim.ncand).then_some(ElectResult {
                    cand: runner_up,
                    score: runup_votes as f64,
                });
                standings_after_elimination(
                    &mut self.standings,
                    ElectResult {
                        cand: top_cand,
                        score: top_votes as f64,
                    },
                    runner_up,
                    &self.tallies,
                    &self.eliminated,
                    &self.out_order,
                );
                return &self.standings;
            } else {
                self.eliminated[bot_cand] = true;
                self.out_order.push(ElectResult {
                    cand: bot_cand,
                    score: bot_votes as f64,
                });
            }
        }
    }

    fn explain(&mut self, sim: &Sim, poll: Option<&Standings>) -> Explanation {
        let standings = self.elect(sim, poll).clone();
        Explanation {
            rounds: elimination_rounds(sim, &self.out_order),
            ..Explanation::new(standings, Ballots::Ranked(sim.ranks.clone()))
        }
    }

    fn name(&self) -> String {
        format!("IRV, {}", "Honest")
    }

    fn colname(&self) -> String {
        self._p.colname()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::methods::Round;
    use crate::sim::Sim;

    #[test]
    fn test_irv_honest() {
        let mut sim = Sim::new(4, 5);
        sim.scores = ndarray::array![
            [4., 3., 2., 1.],
            [1., 4., 2., 3.],
            [3., 4., 2., 1.],
            [3., 2., 1., 4.],
            [4., 2., 3., 1.],
        ];
        /* Round 1 tallies: 2, 2, 0, 1 -- eliminate cand 2
         * Round 2 tallies: 2, 2, -, 1 -- eliminate cand 3
         * Round 3 tallies: 3, 2, -, - -- winner is 0, runnerup is 1
         */
        let mut method = InstantRunoff::default().new_sim(&sim);
        sim.rank_candidates();
        let honest_results = method.elect(&sim, None).clone();
        assert_eq!(honest_results.winner().cand, 0);
        assert_eq!(honest_results.winner().score, 3.);
        assert_eq!(honest_results.runnerup().cand, 1);
        assert_eq!(honest_results.runnerup().score, 2.);
    }

    /// After the winner and runner-up, the eliminated follow, last out first.
    #[test]
    fn irv_places_the_eliminated_last_out_first() {
        let mut sim = Sim::new(4, 5);
        sim.scores = ndarray::array![
            [4., 3., 2., 1.],
            [1., 4., 2., 3.],
            [3., 4., 2., 1.],
            [3., 2., 1., 4.],
            [4., 2., 3., 1.],
        ];
        sim.rank_candidates();
        // As in `test_irv_honest`: 2 goes out (0 votes), then 3 (1 vote).
        let mut method = InstantRunoff::default().new_sim(&sim);
        let standings = method.elect(&sim, None);
        let places: Vec<(usize, f64)> = standings
            .order()
            .iter()
            .map(|r| (r.cand, r.score))
            .collect();
        assert_eq!(places, [(0, 3.0), (1, 2.0), (3, 1.0), (2, 0.0)]);
    }

    /// When the winner takes every vote, no other candidate is a runner-up by
    /// votes; the rest still get a place, in candidate order.
    #[test]
    fn irv_places_everyone_when_the_winner_takes_every_vote() {
        let mut sim = Sim::new(3, 3);
        sim.scores = ndarray::array![[3., 2., 1.], [3., 1., 2.], [3., 2., 1.]];
        sim.rank_candidates();
        let mut method = InstantRunoff::default().new_sim(&sim);
        let standings = method.elect(&sim, None);
        let order: Vec<usize> = standings.order().iter().map(|r| r.cand).collect();
        assert_eq!(order, [0, 1, 2]);
    }

    #[test]
    fn explain_recounts_every_round() {
        let mut sim = Sim::new(4, 5);
        // As in `test_irv_honest`.
        sim.scores = ndarray::array![
            [4., 3., 2., 1.], // 0 > 1 > 2 > 3
            [1., 4., 2., 3.], // 1 > 3 > 2 > 0
            [3., 4., 2., 1.], // 1 > 0 > 2 > 3
            [3., 2., 1., 4.], // 3 > 0 > 1 > 2
            [4., 2., 3., 1.], // 0 > 2 > 1 > 3
        ];
        sim.rank_candidates();
        let rounds = InstantRunoff::default()
            .new_sim(&sim)
            .explain(&sim, None)
            .rounds;
        let round = |tallies: [Option<i32>; 4], vote_of: [usize; 5], eliminated| Round {
            tallies: tallies.to_vec(),
            vote_of: vote_of.to_vec(),
            bottom_two: None,
            eliminated,
        };
        assert_eq!(
            rounds,
            [
                round(
                    [Some(2), Some(2), Some(0), Some(1)],
                    [0, 1, 1, 3, 0],
                    Some(2)
                ),
                round([Some(2), Some(2), None, Some(1)], [0, 1, 1, 3, 0], Some(3)),
                // Voter 3's ballot moves to 0, who then has a majority.
                round([Some(3), Some(2), None, None], [0, 1, 1, 0, 0], None),
            ]
        );
    }
}
