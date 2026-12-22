// © Copyright 2026 Topher Cawlfield
// SPDX-License-Identifier: Apache-2.0

use log::*;
use ndarray::Array2;
use serde::{Deserialize, Serialize};

use super::ColName;
use super::condorcet_util::{CandPair, find_candidate_pairoffs, find_locked_in_winner, lock_in};
use super::explain::{Lock, pairwise_preferences};
use super::results::{Standings, Strategy};
use super::{Ballots, Explanation, MethodSim};
use crate::sim::Sim;

#[derive(Debug, Serialize, Deserialize, Clone, PartialEq)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct RP {
    pub strat: Strategy,
    /// Replaces the default output column name; see [`ColName`].
    #[serde(default, skip_serializing_if = "ColName::is_default")]
    pub colname: ColName,
}

#[derive(Debug)]
pub struct RPSim {
    params: RP,
    pairs: Vec<CandPair>,
    locked_in: Array2<bool>,
    /// Whether each candidate has been given a place yet.
    placed: Vec<bool>,
    standings: Standings,
}

impl RP {
    /// The output column name for this method's results: the configured
    /// `colname`, or else the method's default.
    pub fn colname(&self) -> String {
        self.colname.or_else(|| match self.strat {
            Strategy::Honest => "rp_h".to_string(),
            Strategy::Strategic => "rp_s".to_string(),
        })
    }

    pub fn new_sim(&self, sim: &Sim) -> RPSim {
        RPSim {
            params: self.clone(),
            pairs: Vec::with_capacity(sim.ncand * (sim.ncand - 1) / 2),
            locked_in: Array2::default((sim.ncand, sim.ncand)),
            placed: vec![false; sim.ncand],
            standings: Standings::with_capacity(sim.ncand),
        }
    }
}

impl MethodSim for RPSim {
    fn elect(&mut self, sim: &Sim, _honest_rslt: Option<&Standings>) -> &Standings {
        find_candidate_pairoffs(&mut self.pairs, sim);
        // Sort by decreasing margin of victory -- first element is the highest-ranked pair.
        self.pairs.sort_by_key(|p| -p.margin);

        // Each place goes to the winner among those not yet placed: drop the
        // placed candidates' pairs and lock in the rest again. Each scores the
        // number of candidates placed below them.
        self.standings.clear();
        self.placed.fill(false);
        for place in 0..sim.ncand - 1 {
            let winner = self.find_winner(sim, None);
            self.standings.push(winner, (sim.ncand - 1 - place) as f64);
            self.placed[winner] = true;
            self.pairs
                .retain(|p| p.winner != winner && p.loser != winner);
        }
        let last = self.placed.iter().position(|&placed| !placed).unwrap();
        self.standings.push(last, 0.0);
        &self.standings
    }

    fn explain(&mut self, sim: &Sim, poll: Option<&Standings>) -> Explanation {
        let standings = self.elect(sim, poll).clone();
        // Replay the first place's pass, the one that found the winner.
        find_candidate_pairoffs(&mut self.pairs, sim);
        self.pairs.sort_by_key(|p| -p.margin);
        let mut locks = Vec::with_capacity(self.pairs.len());
        self.find_winner(sim, Some(&mut locks));
        Explanation {
            pairwise: Some(pairwise_preferences(sim)),
            locks,
            ..Explanation::new(standings, Ballots::Ranked(sim.ranks.clone()))
        }
    }

    fn name(&self) -> String {
        format!("RP, {:?}", self.params.strat)
    }

    fn colname(&self) -> String {
        self.params.colname()
    }
}

impl RPSim {
    /// The winner among the candidates in `self.pairs`, which must be sorted
    /// strongest first. Records each pair's fate in `locks`, if given.
    fn find_winner(&mut self, sim: &Sim, mut locks: Option<&mut Vec<Lock>>) -> usize {
        debug!("Pairs: {:?}", self.pairs);
        self.locked_in.fill(false);
        for (ipair, p) in self.pairs.iter().enumerate() {
            lock_in(&mut self.locked_in, p, true);
            // The first two pairs can't make a cycle. Later ones stay locked in
            // only if someone is still unbeaten.
            let locked = ipair < 2 || find_locked_in_winner(&mut self.locked_in, sim).is_some();
            if locked {
                log::trace!("Locked in {:?}", p);
            } else {
                lock_in(&mut self.locked_in, p, false);
                log::trace!("Won't lock in {:?} -- creates Condorcet cycle", p);
            }
            if let Some(locks) = locks.as_deref_mut() {
                locks.push(Lock {
                    winner: p.winner,
                    loser: p.loser,
                    margin: p.margin,
                    locked,
                });
            }
        }
        // Unlocking a pair restores the graph as it was, so this is the
        // winner as of the last pair locked in.
        find_locked_in_winner(&mut self.locked_in, sim).expect("a locked-in winner")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::methods::Lock;
    use crate::sim::Sim;

    #[test]
    fn test_rp() {
        // Example from https://electowiki.org/wiki/Ranked_Pairs#Notes
        let mut sim = Sim::new(3, 12);
        sim.scores = ndarray::array![
            [-1., -2., -3.], // 4x A>B>C
            [-1., -2., -3.],
            [-1., -2., -3.],
            [-1., -2., -3.],
            [-3., -1., -2.], // 3x B>C>A
            [-3., -1., -2.],
            [-3., -1., -2.],
            [-2., -3., -1.], // 5x C>A>B
            [-2., -3., -1.],
            [-2., -3., -1.],
            [-2., -3., -1.],
            [-2., -3., -1.],
        ];
        let mut method = RP {
            strat: Strategy::Honest,
            colname: ColName::default(),
        }
        .new_sim(&sim);
        sim.rank_candidates(); // Creates the i_beats_j matrix in sim
        assert_eq!(
            sim.i_beats_j_by,
            ndarray::array![
                [0, 6, -4], // i goes down, j goes across. j > i.
                [-6, 0, 2],
                [4, -2, 0],
            ]
        );

        let honest_results = method.elect(&sim, None).clone();
        assert_eq!(honest_results.winner().cand, 2);
    }

    /// Each place goes to the winner once those above are set aside: C wins,
    /// then A beats B. Each scores the number placed below them.
    #[test]
    fn rp_ranks_every_candidate() {
        let mut sim = Sim::new(3, 12);
        let rows: Vec<[f64; 3]> = [
            [[-1., -2., -3.]; 4].as_slice(), // 4x A>B>C
            [[-3., -1., -2.]; 3].as_slice(), // 3x B>C>A
            [[-2., -3., -1.]; 5].as_slice(), // 5x C>A>B
        ]
        .concat();
        sim.scores = ndarray::Array2::from_shape_fn((12, 3), |(v, c)| rows[v][c]);
        sim.rank_candidates();
        let mut method = RP {
            strat: Strategy::Honest,
            colname: ColName::default(),
        }
        .new_sim(&sim);
        let standings = method.elect(&sim, None);
        let places: Vec<(usize, f64)> = standings
            .order()
            .iter()
            .map(|r| (r.cand, r.score))
            .collect();
        assert_eq!(places, [(2, 2.0), (0, 1.0), (1, 0.0)]);
    }

    /// The electowiki example again: A > B and C > A lock in, and B > C
    /// would close the cycle.
    #[test]
    fn explain_lists_each_pair_and_whether_it_locked() {
        let mut sim = Sim::new(3, 12);
        let rows: Vec<[f64; 3]> = [
            [[-1., -2., -3.]; 4].as_slice(), // 4x A>B>C
            [[-3., -1., -2.]; 3].as_slice(), // 3x B>C>A
            [[-2., -3., -1.]; 5].as_slice(), // 5x C>A>B
        ]
        .concat();
        sim.scores = ndarray::Array2::from_shape_fn((12, 3), |(v, c)| rows[v][c]);
        sim.rank_candidates();
        let explanation = RP {
            strat: Strategy::Honest,
            colname: ColName::default(),
        }
        .new_sim(&sim)
        .explain(&sim, None);
        assert_eq!(
            explanation.pairwise,
            Some(ndarray::array![[0, 9, 4], [3, 0, 7], [8, 5, 0]])
        );
        let lock = |winner, loser, margin, locked| Lock {
            winner,
            loser,
            margin,
            locked,
        };
        assert_eq!(
            explanation.locks,
            [
                lock(0, 1, 6, true),
                lock(2, 0, 4, true),
                lock(1, 2, 2, false)
            ]
        );
    }
}
