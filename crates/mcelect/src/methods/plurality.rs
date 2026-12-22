// © Copyright 2026 Topher Cawlfield
// SPDX-License-Identifier: Apache-2.0

use super::explain::by_voter;
use super::results::{Standings, Strategy};
use super::tallies::{Tallies, tally_votes, tie_rng};
use super::{Ballots, Explanation, MethodSim};
use crate::sim::Sim;
use ndarray::ArrayView1;
use rand::rngs::StdRng;
use serde::{Deserialize, Serialize};

use super::ColName;
/// In Plurality voting, a.k.a First Past the Post, voters mark exactly one candidate on
/// their ballots to indicate that candidate as their top preference. The candidate
/// with the must number of "votes" wins the election.
///
/// Although this method is very simple and intuitive, and by far the most widely used,
/// it performs much worse than all other methods in almost every way, regardless of
/// the details of the candidates-voter consideration model.
///
/// The poor performance of Plurality voting is counterintuitive, but there are at least
/// three major problems identified with it, which can help to understand it more
/// intuitively.
///
/// 1. Very little information is expressed on the ballot. A voter is unable to communicate
///    anything beyond their preference for one candidate.
/// 2. There is a strong spoiler effect. If a candidate enters an election who is
///    relatively unpopular, they "steal" a small number of votes from the popular candidates.
///    Most of these votes are from voters that would otherwise prefer the popular
///    candidate nearest the "spoiler" candidate, and thus lower the chance of that
///    popular candidate winning. This tends to drive a political system into a
///    two-party equilibrium, as decribed by Duverger's law.
/// 3. Related to (2), Plurality has a "center-squeeze" effect, that supresses the
///    ability for centrist candidates to win an election. This effect increases
///    with the number of candidates, which makes open primary elections likely to
///    favor outlying candidates, or extremists.

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Plurality {
    /// Honest voters will vote for the candidate with the highest score, or
    /// perceived utility. Strategic voters will instead limit their choice to
    /// one of the two front-runners in a pre-election poll.
    pub strat: Strategy,
    /// Replaces the default output column name; see [`ColName`].
    #[serde(default, skip_serializing_if = "ColName::is_default")]
    pub colname: ColName,
}

#[derive(Debug)]
pub struct PluralitySim {
    params: Plurality,
    tallies: Tallies,
    standings: Standings,
    /// Settles ties for first; see [`tie_rng`].
    tie_rng: StdRng,
}

impl Plurality {
    /// The output column name for this method's results: the configured
    /// `colname`, or else the method's default.
    pub fn colname(&self) -> String {
        self.colname.or_else(|| match self.strat {
            Strategy::Honest => "pl_h".to_string(),
            Strategy::Strategic => "pl_s".to_string(),
        })
    }

    /// When strategic, the honest `Plurality` whose result serves as this
    /// method's pre-election poll.
    pub fn honest_poll(&self) -> Option<Self> {
        matches!(self.strat, Strategy::Strategic).then_some(Self {
            strat: Strategy::Honest,
            colname: ColName::default(),
        })
    }

    /// The candidate a voter votes for, given their `ranking` (favorite
    /// first): their favorite if honest, else whichever of the poll's top two
    /// they rank higher.
    fn vote(&self, ranking: ArrayView1<usize>, poll: Option<&Standings>) -> usize {
        match self.strat {
            Strategy::Honest => ranking[0],
            Strategy::Strategic => {
                let poll = poll.expect("strategic Plurality needs an honest poll");
                let front_runners = [poll.winner().cand, poll.runnerup().cand];
                *ranking
                    .iter()
                    .find(|icand| front_runners.contains(icand))
                    .expect("every candidate is ranked")
            }
        }
    }

    pub fn new_sim(&self, sim: &Sim) -> PluralitySim {
        PluralitySim {
            params: self.clone(),
            tallies: vec![0; sim.ncand],
            standings: Standings::with_capacity(sim.ncand),
            tie_rng: tie_rng(&self.colname()),
        }
    }
}

impl MethodSim for PluralitySim {
    fn elect(&mut self, sim: &Sim, honest_rslt: Option<&Standings>) -> &Standings {
        self.tallies.fill(0);
        for ranking in sim.ranks.rows() {
            let choice = self.params.vote(ranking, honest_rslt);
            self.tallies[choice] += 1;
        }
        log::debug!(
            "Plurality votes ({:?}): {:?}",
            self.params.strat,
            self.tallies
        );
        tally_votes(&self.tallies, &mut self.standings, &mut self.tie_rng);
        &self.standings
    }

    fn explain(&mut self, sim: &Sim, poll: Option<&Standings>) -> Explanation {
        let standings = self.elect(sim, poll).clone();
        let marks = by_voter(sim.nvtr, sim.ncand, |ivtr, marks| {
            marks[self.params.vote(sim.ranks.row(ivtr), poll)] = 1;
        });
        Explanation {
            standings,
            ballots: Ballots::Marks(marks),
            totals: Some(self.tallies.clone()),
        }
    }

    fn name(&self) -> String {
        format!("Plurality, {:?}", self.params.strat)
    }

    fn colname(&self) -> String {
        self.params.colname()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::methods::test_utils::sim_from_scores;
    use crate::sim::Sim;

    fn honest(sim: &Sim) -> PluralitySim {
        Plurality {
            strat: Strategy::Honest,
            colname: ColName::default(),
        }
        .new_sim(sim)
    }

    fn strategic(sim: &Sim) -> PluralitySim {
        Plurality {
            strat: Strategy::Strategic,
            colname: ColName::default(),
        }
        .new_sim(sim)
    }

    #[test]
    fn honest_plurality_counts_first_choices() {
        let mut sim = sim_from_scores(&[
            (&[3., 1., 0.], 5), // 5 voters rank candidate 0 first
            (&[1., 3., 0.], 3), // 3 rank candidate 1 first
            (&[0., 1., 3.], 2), // 2 rank candidate 2 first
        ]);
        sim.rank_candidates();

        let mut method = honest(&sim);
        let result = method.elect(&sim, None).clone();

        assert_eq!(method.tallies, vec![5, 3, 2]);
        assert_eq!(result.winner().cand, 0);
        assert_eq!(result.winner().score, 5.0);
        assert_eq!(result.runnerup().cand, 1);
        assert_eq!(result.runnerup().score, 3.0);
    }

    #[test]
    fn honest_plurality_ignores_honest_rslt_argument() {
        let mut sim =
            sim_from_scores(&[(&[3., 1., 0.], 5), (&[1., 3., 0.], 3), (&[0., 1., 3.], 2)]);
        sim.rank_candidates();

        let mut bogus = Standings::default();
        bogus.push(2, 99.0);
        bogus.push(2, 99.0);
        let with_hint = honest(&sim).elect(&sim, Some(&bogus)).clone();
        let without_hint = honest(&sim).elect(&sim, None).clone();
        assert_eq!(with_hint.winner().cand, without_hint.winner().cand);
        assert_eq!(with_hint.winner().cand, 0);
    }

    #[test]
    fn honest_plurality_elects_a_polarizing_candidate_over_a_consensus_one() {
        // Candidate 2 is every voter's 2nd choice (a Condorcet winner) yet gets
        // no first-choice votes, so Plurality never considers it.
        let mut sim = sim_from_scores(&[
            (&[3., 0., 2.], 5), // 0 > 2 > 1
            (&[0., 3., 2.], 4), // 1 > 2 > 0
        ]);
        sim.rank_candidates();

        let mut method = honest(&sim);
        let result = method.elect(&sim, None).clone();

        assert_eq!(method.tallies, vec![5, 4, 0]);
        assert_eq!(result.winner().cand, 0);
    }

    #[test]
    fn strategic_plurality_defects_to_the_preferred_frontrunner() {
        let mut sim = sim_from_scores(&[
            (&[3., 2., 0.], 4), // 0 > 1 > 2
            (&[0., 3., 1.], 3), // 1 > 2 > 0
            (&[0., 2., 3.], 2), // 2 > 1 > 0
        ]);
        sim.rank_candidates();

        let honest_result = honest(&sim).elect(&sim, None).clone();
        assert_eq!(honest_result.winner().cand, 0);
        assert_eq!(honest_result.runnerup().cand, 1);

        let mut method = strategic(&sim);
        let result = method.elect(&sim, Some(&honest_result)).clone();

        // Frontrunners are 0 and 1. The 2 candidate-2 voters prefer 1 to 0, so
        // they abandon 2 and vote 1, which overtakes 0.
        assert_eq!(method.tallies, vec![4, 5, 0]);
        assert_eq!(result.winner().cand, 1);
    }

    #[test]
    #[should_panic(expected = "needs an honest poll")]
    fn strategic_plurality_requires_an_honest_poll() {
        // The runner always supplies one (see `Method::honest_poll`).
        let mut sim =
            sim_from_scores(&[(&[3., 2., 0.], 4), (&[0., 3., 1.], 3), (&[0., 2., 3.], 2)]);
        sim.rank_candidates();
        strategic(&sim).elect(&sim, None);
    }

    #[test]
    fn only_strategic_plurality_has_an_honest_poll() {
        let honest = Plurality {
            strat: Strategy::Honest,
            colname: ColName::default(),
        };
        let strategic = Plurality {
            strat: Strategy::Strategic,
            colname: ColName::default(),
        };
        assert!(honest.honest_poll().is_none());
        assert_eq!(strategic.honest_poll().unwrap().colname(), "pl_h");
    }

    #[test]
    fn method_metadata() {
        let sim = Sim::new(3, 1);

        let h = honest(&sim);
        assert_eq!(h.colname(), "pl_h");
        assert_eq!(h.name(), "Plurality, Honest");

        let s = strategic(&sim);
        assert_eq!(s.colname(), "pl_s");
        assert_eq!(s.name(), "Plurality, Strategic");
    }

    #[test]
    fn explain_marks_the_candidate_each_voter_votes_for() {
        let mut sim = sim_from_scores(&[
            (&[3., 1., 0.], 2), // 0 > 1 > 2
            (&[1., 3., 0.], 1), // 1 > 0 > 2
            (&[0., 1., 3.], 1), // 2 > 1 > 0
        ]);
        sim.rank_candidates();

        let honest = honest(&sim).explain(&sim, None);
        assert_eq!(
            honest.ballots,
            Ballots::Marks(ndarray::array![[1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
        );
        assert_eq!(honest.totals, Some(vec![2, 1, 1]));

        // The poll's top two are 0 and 1: the last voter settles for 1.
        let strategic = strategic(&sim).explain(&sim, Some(&honest.standings));
        assert_eq!(
            strategic.ballots,
            Ballots::Marks(ndarray::array![[1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 1, 0]])
        );
        assert_eq!(strategic.totals, Some(vec![2, 2, 0]));
    }
}
