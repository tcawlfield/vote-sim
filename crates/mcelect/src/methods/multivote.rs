// © Copyright 2026 Topher Cawlfield
// SPDX-License-Identifier: Apache-2.0

use ndarray::ArrayView1;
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
pub struct Multivote {
    pub strat: Strategy,
    pub votes: i32,
    pub spread_fact: f64,
    /// Replaces the default output column name; see [`ColName`].
    #[serde(default, skip_serializing_if = "ColName::is_default")]
    pub colname: ColName,
}

#[derive(Debug)]
pub struct MultivoteSim {
    p: Multivote,
    tallies: Tallies,
    standings: Standings,
    /// Settles ties for first; see [`tie_rng`].
    tie_rng: StdRng,
    cand_scores: Vec<f64>,
    ballot: Tallies,
}

impl Multivote {
    /// Check the parameters: each voter must cast at least one vote.
    pub fn validate(&self) -> Result<(), String> {
        if self.votes < 1 {
            return Err(format!("Multivote needs votes >= 1, not {}", self.votes));
        }
        Ok(())
    }

    /// The output column name for this method's results: the configured
    /// `colname`, or else the method's default.
    pub fn colname(&self) -> String {
        self.colname.or_else(|| match self.strat {
            Strategy::Honest => format!("multi_h_{}v", self.votes),
            Strategy::Strategic => format!("multi_s_{}v", self.votes),
        })
    }

    /// Fill `votes` with how many votes a voter gives each candidate, given
    /// their `ranking` (favorite first) and `utilities`. Strategic voters give
    /// them all to their favorite. Honest ones give each vote to the candidate
    /// they like best, then like that candidate a little less (by a share of
    /// their utility range, set by `spread_fact`), until the votes run out.
    /// `cand_scores` is scratch space, one per candidate.
    fn fill_ballot(
        &self,
        ranking: ArrayView1<usize>,
        utilities: ArrayView1<f64>,
        cand_scores: &mut [f64],
        votes: &mut [i32],
    ) {
        votes.fill(0);
        if let Strategy::Strategic = self.strat {
            votes[ranking[0]] = self.votes;
            return;
        }
        let ncand = utilities.len();
        let min_score = utilities.iter().copied().reduce(f64::min).unwrap();
        let ttl_score: f64 = utilities.iter().copied().sum();
        cand_scores.clone_from_slice(utilities.as_slice().unwrap());

        let reduction =
            self.spread_fact * (ttl_score - min_score * ncand as f64) / (self.votes as f64);
        for _ in 0..self.votes {
            let mut max_score = cand_scores[0];
            let mut best_cand = 0;
            for (i, &score) in cand_scores.iter().enumerate().skip(1) {
                if score > max_score {
                    best_cand = i;
                    max_score = score;
                }
            }
            votes[best_cand] += 1;
            cand_scores[best_cand] -= reduction;
            log::trace!("votes for {best_cand}, scores are now {cand_scores:?}");
        }
    }

    pub fn new_sim(&self, sim: &Sim) -> MultivoteSim {
        MultivoteSim {
            p: self.clone(),
            tallies: vec![0; sim.ncand],
            standings: Standings::with_capacity(sim.ncand),
            tie_rng: tie_rng(&self.colname()),
            cand_scores: vec![0.0; sim.ncand],
            ballot: vec![0; sim.ncand],
        }
    }
}

impl MethodSim for MultivoteSim {
    fn elect(&mut self, sim: &Sim, _honest_rslt: Option<&Standings>) -> &Standings {
        self.tallies.fill(0);
        for (ranking, utilities) in sim.ranks.rows().into_iter().zip(sim.scores.rows()) {
            self.p
                .fill_ballot(ranking, utilities, &mut self.cand_scores, &mut self.ballot);
            for (tally, votes) in self.tallies.iter_mut().zip(&self.ballot) {
                *tally += votes;
            }
        }
        log::debug!("Multivote tallies are: {:?}", self.tallies);
        tally_votes(&self.tallies, &mut self.standings, &mut self.tie_rng);
        &self.standings
    }

    fn explain(&mut self, sim: &Sim, poll: Option<&Standings>) -> Explanation {
        let standings = self.elect(sim, poll).clone();
        let marks = by_voter(sim.nvtr, sim.ncand, |ivtr, ballot| {
            self.p.fill_ballot(
                sim.ranks.row(ivtr),
                sim.scores.row(ivtr),
                &mut self.cand_scores,
                ballot,
            );
        });
        Explanation {
            standings,
            ballots: Ballots::Marks(marks),
            totals: Some(self.tallies.clone()),
        }
    }

    fn name(&self) -> String {
        format!("Multivote, {:?}, {} votes", self.p.strat, self.p.votes)
    }

    fn colname(&self) -> String {
        self.p.colname()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::Sim;

    #[test]
    fn test_multivoting() {
        let mut sim = Sim::new(4, 5);
        // min_score is 1, ttl_pts is 14, ttl - min*ncand = 10
        sim.scores = ndarray::array![
            [1.0, 2.0, 4.0, 7.0], // votes 0 1 1 2
            [1.0, 4.0, 2.0, 7.0], //       0 1 1 2
            [7.0, 1.0, 2.0, 4.0], //       2 0 1 1
            [2.0, 1.0, 7.0, 4.0], //       1 0 2 1
            [2.0, 7.0, 1.0, 4.0], //       1 2 0 1
        ];
        // Tallies: 4 4 5 7
        let mut method = Multivote {
            strat: Strategy::Honest,
            votes: 4,
            spread_fact: 1.1,
            colname: ColName::default(),
        }
        .new_sim(&sim);
        // For initial scores of 1., 2., 4.,   7.   -- reduction = 10/4 * 1.1 = 2.75. First vote to 3
        // Next point scores:    1., 2., 4.,   4.25 -- next vote to 3
        // Next scores:          1., 2., 4.,   1.5  -- cand 2 gets the vote
        // Next scores:          1., 2., 1.25, 1.5  -- cand 1 gets the vote
        // Tallies:
        sim.rank_candidates();
        let honest_results = method.elect(&sim, None).clone();
        assert_eq!(honest_results.winner().cand, 3);
        assert_eq!(honest_results.winner().score, 7.);
        assert_eq!(honest_results.runnerup().cand, 2);
        assert_eq!(honest_results.runnerup().score, 5.);

        let mut smethod = Multivote {
            strat: Strategy::Strategic,
            votes: 4,
            spread_fact: 1.1,
            colname: ColName::default(),
        }
        .new_sim(&sim);
        // tallies: 4, 4, 4, 8
        let strat_results = smethod.elect(&sim, Some(&honest_results)).clone();
        assert_eq!(strat_results.winner().cand, 3);
        assert_eq!(strat_results.winner().score, 8.);
    }

    #[test]
    fn explain_shows_how_each_voter_shares_their_votes() {
        let mut sim = Sim::new(4, 2);
        // As in test_multivoting: the reduction is 2.75, so 1 1 2 to the top three.
        sim.scores = ndarray::array![[1.0, 2.0, 4.0, 7.0], [7.0, 1.0, 2.0, 4.0]];
        sim.rank_candidates();
        let multivote = |strat| {
            Multivote {
                strat,
                votes: 4,
                spread_fact: 1.1,
                colname: ColName::default(),
            }
            .new_sim(&sim)
        };

        let honest = multivote(Strategy::Honest).explain(&sim, None);
        assert_eq!(
            honest.ballots,
            Ballots::Marks(ndarray::array![[0, 1, 1, 2], [2, 0, 1, 1]])
        );
        assert_eq!(honest.totals, Some(vec![2, 1, 2, 3]));

        let strategic = multivote(Strategy::Strategic).explain(&sim, None);
        assert_eq!(
            strategic.ballots,
            Ballots::Marks(ndarray::array![[0, 0, 0, 4], [4, 0, 0, 0]])
        );
    }
}
