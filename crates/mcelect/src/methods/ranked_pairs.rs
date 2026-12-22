// © Copyright 2026 Topher Cawlfield
// SPDX-License-Identifier: Apache-2.0

use log::*;
use ndarray::Array2;
use serde::{Deserialize, Serialize};

use super::ColName;
use super::condorcet_util::{CandPair, find_candidate_pairoffs};
use super::explain::{Lock, pairwise_preferences};
use super::results::{Standings, Strategy};
use super::tallies::tie_rng;
use super::{Ballots, Explanation, MethodSim};
use crate::sim::Sim;
use rand::RngExt as _;
use rand::rngs::StdRng;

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
    /// `[(w, l)]`: the pair "w beats l" is locked in.
    beats: Array2<bool>,
    /// Whether each candidate has been given a place yet.
    placed: Vec<bool>,
    /// Scratch space for following locked pairs.
    stack: Vec<usize>,
    seen: Vec<bool>,
    /// Settles ties for first; see [`tie_rng`].
    tie_rng: StdRng,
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
            beats: Array2::default((sim.ncand, sim.ncand)),
            placed: vec![false; sim.ncand],
            stack: Vec::with_capacity(sim.ncand),
            seen: vec![false; sim.ncand],
            tie_rng: tie_rng(&self.colname()),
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
            self.lock_pairs(None);
            // Ties can leave several unbeaten. As in the tally methods, a coin
            // settles a tie for first; lower places go in candidate order.
            let nunbeaten = self.unbeaten().count();
            let pick = if place == 0 && nunbeaten > 1 {
                self.tie_rng.random_range(0..nunbeaten)
            } else {
                0
            };
            let winner = self.unbeaten().nth(pick).expect("someone unbeaten");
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
        self.placed.fill(false);
        find_candidate_pairoffs(&mut self.pairs, sim);
        self.pairs.sort_by_key(|p| -p.margin);
        let mut locks = Vec::with_capacity(self.pairs.len());
        self.lock_pairs(Some(&mut locks));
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
    /// Lock in `self.pairs` (those of the candidates not yet placed, sorted
    /// strongest first) into `self.beats`: each pair unless it's a tie or would
    /// close a cycle. Records each pair's fate in `locks`, if given.
    fn lock_pairs(&mut self, mut locks: Option<&mut Vec<Lock>>) {
        debug!("Pairs: {:?}", self.pairs);
        self.beats.fill(false);
        for p in &self.pairs {
            // A pair closes a cycle if its loser already beats its winner
            // through pairs locked in so far.
            let locked = p.margin > 0
                && !reaches(
                    &self.beats,
                    p.loser,
                    p.winner,
                    &mut self.stack,
                    &mut self.seen,
                );
            if locked {
                self.beats[(p.winner, p.loser)] = true;
                trace!("Locked in {:?}", p);
            } else {
                trace!("Won't lock in {:?}: a tie or a cycle", p);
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
    }

    /// The candidates not yet placed whom no locked pair beats, in candidate
    /// order. The locked pairs make no cycle, so there's at least one.
    fn unbeaten(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.placed.len())
            .filter(|&icand| !self.placed[icand] && !self.beats.column(icand).iter().any(|&b| b))
    }
}

/// Whether candidate `from` beats `to` through a chain of locked pairs in
/// `beats`. `stack` and `seen` are scratch space.
fn reaches(
    beats: &Array2<bool>,
    from: usize,
    to: usize,
    stack: &mut Vec<usize>,
    seen: &mut [bool],
) -> bool {
    seen.fill(false);
    stack.clear();
    stack.push(from);
    seen[from] = true;
    while let Some(icand) = stack.pop() {
        if icand == to {
            return true;
        }
        for (next, &locked) in beats.row(icand).iter().enumerate() {
            if locked && !seen[next] {
                seen[next] = true;
                stack.push(next);
            }
        }
    }
    false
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

    /// A sim whose only data is its head-to-head margins: `(w, l, m)` means
    /// `w` beats `l` by `m`. Ranked Pairs reads nothing else.
    fn sim_from_margins(ncand: usize, margins: &[(usize, usize, i32)]) -> Sim {
        let mut sim = Sim::new(ncand, 1);
        for &(w, l, m) in margins {
            sim.i_beats_j_by[(w, l)] = m;
            sim.i_beats_j_by[(l, w)] = -m;
        }
        sim
    }

    fn rp(sim: &Sim) -> RPSim {
        RP {
            strat: Strategy::Honest,
            colname: ColName::default(),
        }
        .new_sim(sim)
    }

    /// 1 > 3 closes the cycle 1 > 3 > 0 > 1, below the leader 4, so it's
    /// skipped; that leaves 3 unbeaten once 3 > 4 locks in. (Locking a pair
    /// whenever someone was still unbeaten kept 1 > 3 and elected 4.)
    #[test]
    fn a_cycle_below_the_leader_is_not_locked_in() {
        let sim = sim_from_margins(
            5,
            &[
                (4, 0, 3),
                (0, 1, 1),
                (2, 0, 1),
                (3, 0, 1),
                (2, 1, 1),
                (1, 3, 1),
                (4, 1, 1),
                (3, 2, 1),
                (4, 2, 1),
                (3, 4, 1),
            ],
        );
        let explanation = rp(&sim).explain(&sim, None);
        let skipped: Vec<(usize, usize)> = explanation
            .locks
            .iter()
            .filter(|l| !l.locked)
            .map(|l| (l.winner, l.loser))
            .collect();
        assert_eq!(skipped, [(1, 3)]);
        let order: Vec<usize> = explanation
            .standings
            .order()
            .iter()
            .map(|r| r.cand)
            .collect();
        assert_eq!(order[0], 3);
    }

    /// A tie locks nothing in. With A and B tied and both beating C, both are
    /// unbeaten: a coin picks the winner, and the other comes second.
    #[test]
    fn tied_pairs_are_never_locked_in() {
        let sim = sim_from_margins(3, &[(0, 2, 2), (1, 2, 2)]);
        let mut method = rp(&sim);
        let explanation = method.explain(&sim, None);
        let fates: Vec<(usize, usize, bool)> = explanation
            .locks
            .iter()
            .map(|l| (l.winner, l.loser, l.locked))
            .collect();
        assert_eq!(fates, [(0, 2, true), (1, 2, true), (0, 1, false)]);

        let orders: Vec<Vec<usize>> = (0..40)
            .map(|_| {
                method
                    .elect(&sim, None)
                    .order()
                    .iter()
                    .map(|r| r.cand)
                    .collect()
            })
            .collect();
        assert!(orders.contains(&vec![0, 1, 2]));
        assert!(orders.contains(&vec![1, 0, 2]));
        assert!(orders.iter().all(|o| o == &[0, 1, 2] || o == &[1, 0, 2]));
    }

    /// With every pair tied, nothing locks in and anyone can win; the rest
    /// follow in candidate order.
    #[test]
    fn when_every_pair_ties_a_coin_picks_the_winner() {
        let sim = sim_from_margins(3, &[]);
        let mut method = rp(&sim);
        assert!(method.explain(&sim, None).locks.iter().all(|l| !l.locked));
        let mut winners: Vec<usize> = (0..60)
            .map(|_| {
                let standings = method.elect(&sim, None);
                let order: Vec<usize> = standings.order().iter().map(|r| r.cand).collect();
                let mut rest = order[1..].to_vec();
                rest.sort_unstable();
                assert_eq!(order[1..], rest, "after the winner, candidate order");
                order[0]
            })
            .collect();
        winners.sort_unstable();
        winners.dedup();
        assert_eq!(winners, [0, 1, 2]);
    }
}
