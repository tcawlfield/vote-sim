// © Copyright 2026 Topher Cawlfield
// SPDX-License-Identifier: Apache-2.0

use serde::{Deserialize, Serialize};

use super::ColName;
use super::explain::{elimination_rounds, pairwise_preferences};
use super::results::{ElectResult, Standings};
use super::tallies::{Tallies, favorites_remaining, standings_after_elimination};
use super::{Ballots, Explanation, MethodSim};
use crate::sim::Sim;

#[derive(Debug, Serialize, Deserialize, Clone, PartialEq, Default)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct BtrIrv {
    // pub strat: Strategy,
    /// Replaces the default output column name; see [`ColName`].
    #[serde(default, skip_serializing_if = "ColName::is_default")]
    pub colname: ColName,
}

#[derive(Debug)]
pub struct BtrIrvSim {
    _p: BtrIrv,
    tallies: Tallies,
    eliminated: Vec<bool>,
    candidates: Vec<usize>,
    /// The eliminated, in the order they went out, with their votes then.
    out_order: Vec<ElectResult>,
    /// Each round's bottom two, the one kept first.
    bottom_two: Vec<(usize, usize)>,
    standings: Standings,
}

impl BtrIrv {
    /// The output column name for this method's results: the configured
    /// `colname`, or else the method's default.
    pub fn colname(&self) -> String {
        self.colname.or_else(|| "BTR-IRV_h".to_string())
    }

    pub fn new_sim(&self, sim: &Sim) -> BtrIrvSim {
        BtrIrvSim {
            _p: self.clone(),
            tallies: vec![0; sim.ncand],
            eliminated: vec![false; sim.ncand],
            candidates: Vec::with_capacity(sim.ncand),
            out_order: Vec::with_capacity(sim.ncand),
            bottom_two: Vec::with_capacity(sim.ncand),
            standings: Standings::with_capacity(sim.ncand),
        }
    }
}

impl MethodSim for BtrIrvSim {
    fn elect(&mut self, sim: &Sim, _honest_rslt: Option<&Standings>) -> &Standings {
        self.eliminated.fill(false);
        self.out_order.clear();
        self.bottom_two.clear();
        loop {
            log::debug!("IRV round: eliminated = {:?}", self.eliminated);
            // Tally up the votes -- each voter's favorite non-eliminated candidate gets a tally.
            self.tallies.fill(0);
            for icand in favorites_remaining(sim, &self.eliminated) {
                self.tallies[icand] += 1;
            }
            log::debug!("  tallies are: {:?}", self.tallies);

            self.candidates.clear();
            self.candidates.extend(
                self.eliminated
                    .iter()
                    .enumerate()
                    .filter(|&(_, &elim)| !elim)
                    .map(|(icand, _)| icand),
            );
            // Sort from low to high tallies
            self.candidates.sort_by_key(|&icand| self.tallies[icand]);
            let top_cand = self.candidates[self.candidates.len() - 1];
            let top_votes = self.tallies[top_cand];
            if self.candidates.len() <= 2 || top_votes >= (sim.nvtr as i32 + 1) / 2 {
                let runner_up = self.candidates[self.candidates.len() - 2];
                standings_after_elimination(
                    &mut self.standings,
                    ElectResult {
                        cand: top_cand,
                        score: top_votes as f64,
                    },
                    Some(ElectResult {
                        cand: runner_up,
                        score: self.tallies[runner_up] as f64,
                    }),
                    &self.tallies,
                    &self.eliminated,
                    &self.out_order,
                );
                return &self.standings;
            }

            // Eliminate one of the bottom two candidates
            let mut bot_cand = self.candidates[0];
            let mut kept = self.candidates[1];
            if sim.i_beats_j_by[(bot_cand, kept)] > 0 {
                // Bottom candidate beats the next-lowest in pairwise votes,
                // So we eliminate that one instead. This satisfies both the
                // Condorcet criterion (not eliminating a Condorcet loser) and
                // (possibly?) the Smith criterion (eliminating candidates not in Smith set first).
                (bot_cand, kept) = (kept, bot_cand);
            }
            log::debug!("top_cand = {}, bot_cand = {}", top_cand, bot_cand);
            self.bottom_two.push((kept, bot_cand));
            self.eliminated[bot_cand] = true;
            self.out_order.push(ElectResult {
                cand: bot_cand,
                score: self.tallies[bot_cand] as f64,
            });
        }
    }

    fn explain(&mut self, sim: &Sim, poll: Option<&Standings>) -> Explanation {
        let standings = self.elect(sim, poll).clone();
        let mut rounds = elimination_rounds(sim, &self.out_order);
        for (round, &pair) in rounds.iter_mut().zip(&self.bottom_two) {
            round.bottom_two = Some(pair);
        }
        Explanation {
            rounds,
            pairwise: Some(pairwise_preferences(sim)),
            ..Explanation::new(standings, Ballots::Ranked(sim.ranks.clone()))
        }
    }

    fn name(&self) -> String {
        format!("BRT-IRV, {}", "Honest")
    }

    fn colname(&self) -> String {
        self._p.colname()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::methods::test_utils::sim_from_scores;

    #[test]
    fn test_btr_irv_honest() {
        let mut sim = sim_from_scores(&[
            (&[-1., -2., -3., -4.], 42),
            (&[-4., -1., -2., -3.], 26),
            (&[-4., -3., -1., -2.], 15),
            (&[-4., -3., -2., -1.], 17),
        ]);
        /* Round 1 tallies: 2, 2, 0, 1 -- eliminate cand 2
         * Round 2 tallies: 2, 2, -, 1 -- eliminate cand 3
         * Round 3 tallies: 3, 2, -, - -- winner is 0, runnerup is 1
         */
        let mut method = BtrIrv::default().new_sim(&sim);
        sim.rank_candidates();
        let honest_results = method.elect(&sim, None).clone();
        assert_eq!(honest_results.winner().cand, 1);
        assert_eq!(honest_results.winner().score, 58.);
        assert_eq!(honest_results.runnerup().cand, 0);
        assert_eq!(honest_results.runnerup().score, 42.);
    }

    #[test]
    fn explain_shows_each_rounds_bottom_two() {
        let mut sim = sim_from_scores(&[
            (&[-1., -2., -3., -4.], 42), // 0 > 1 > 2 > 3
            (&[-4., -1., -2., -3.], 26), // 1 > 2 > 3 > 0
            (&[-4., -3., -1., -2.], 15), // 2 > 3 > 1 > 0
            (&[-4., -3., -2., -1.], 17), // 3 > 2 > 1 > 0
        ]);
        sim.rank_candidates();
        let rounds = BtrIrv::default().new_sim(&sim).explain(&sim, None).rounds;
        let summary: Vec<_> = rounds
            .iter()
            .map(|r| (r.tallies.clone(), r.bottom_two, r.eliminated))
            .collect();
        assert_eq!(
            summary,
            [
                // 2 and 3 are last; 2 beats 3 head-to-head, 83 to 17.
                (
                    vec![Some(42), Some(26), Some(15), Some(17)],
                    Some((2, 3)),
                    Some(3)
                ),
                // 1 and 2 are last; 1 beats 2, 68 to 32.
                (
                    vec![Some(42), Some(26), Some(32), None],
                    Some((1, 2)),
                    Some(2)
                ),
                (vec![Some(42), Some(58), None, None], None, None),
            ]
        );
    }
}
