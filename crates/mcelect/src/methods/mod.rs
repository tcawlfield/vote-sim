// © Copyright 2026 Topher Cawlfield
// SPDX-License-Identifier: Apache-2.0

mod borda;
mod btr_irv;
mod colname;
pub mod condorcet_util;
mod explain;
mod harmonic;
mod instant_runoff;
mod minimax;
mod multivote;
mod plurality;
mod plurality_top_n;
mod rangevoting;
mod ranked_pairs;
mod results;
mod reweighted_range;
mod sequential;
mod standalone;
mod star;
mod tallies;
mod test_utils;
mod top_standings;

pub use borda::Borda;
pub use colname::ColName;
pub use explain::{Ballots, Explanation, Lock, Round};
pub use harmonic::Harmonic;
pub use instant_runoff::InstantRunoff;
pub use multivote::Multivote;
pub use plurality::Plurality;
pub use plurality_top_n::PluralityTopN;
pub use rangevoting::RangeVoting;
pub use ranked_pairs::RP;
pub use results::{ElectResult, Standings, Strategy};
pub use reweighted_range::RRV;
pub use sequential::Sequential;
pub use star::STAR;
pub use top_standings::TopStandings;

use crate::sim::Sim;
use serde::{Deserialize, Serialize};

/// A single-winner voting method and its parameters, as configured.
///
/// `PartialEq` means "elects the same way": it's how the runner finds a
/// strategic method's honest poll among the configured methods.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum Method {
    Plurality(Plurality),
    Range(RangeVoting),
    InstantRunoff(InstantRunoff),
    Borda(Borda),
    Multivote(Multivote),
    STAR(STAR),
    RP(RP),
    BtrIrv(btr_irv::BtrIrv),
    MM(minimax::Minimax),
}

impl Method {
    pub fn new_sim(&self, sim: &Sim) -> Box<dyn MethodSim> {
        match self {
            Method::Plurality(m) => Box::new(m.new_sim(sim)),
            Method::Range(m) => Box::new(m.new_sim(sim)),
            Method::InstantRunoff(m) => Box::new(m.new_sim(sim)),
            Method::Borda(m) => Box::new(m.new_sim(sim)),
            Method::Multivote(m) => Box::new(m.new_sim(sim)),
            Method::STAR(m) => Box::new(m.new_sim(sim)),
            Method::RP(m) => Box::new(m.new_sim(sim)),
            Method::BtrIrv(m) => Box::new(m.new_sim(sim)),
            Method::MM(m) => Box::new(m.new_sim(sim)),
        }
    }

    /// The output column name for this method's results. Also serves as the
    /// method's identity: two configured methods with the same column name
    /// would overwrite each other in the output.
    pub fn colname(&self) -> String {
        match self {
            Method::Plurality(m) => m.colname(),
            Method::Range(m) => m.colname(),
            Method::InstantRunoff(m) => m.colname(),
            Method::Borda(m) => m.colname(),
            Method::Multivote(m) => m.colname(),
            Method::STAR(m) => m.colname(),
            Method::RP(m) => m.colname(),
            Method::BtrIrv(m) => m.colname(),
            Method::MM(m) => m.colname(),
        }
    }

    /// Check the method's parameters; `Config::validate` reports any error
    /// before a simulation starts.
    pub fn validate(&self) -> Result<(), String> {
        match self {
            Method::Range(m) => m.validate(),
            Method::Multivote(m) => m.validate(),
            Method::STAR(m) => m.validate(),
            Method::Borda(m) => m.validate(),
            Method::Plurality(_)
            | Method::InstantRunoff(_)
            | Method::RP(_)
            | Method::BtrIrv(_)
            | Method::MM(_) => Ok(()),
        }
    }

    /// The honest method whose result this one takes as its pre-election poll,
    /// for strategic methods whose voters react to the front-runners. `None`
    /// for honest methods and for strategic methods that don't use a poll.
    pub fn honest_poll(&self) -> Option<Method> {
        match self {
            Method::Plurality(m) => m.honest_poll().map(Method::Plurality),
            Method::Range(m) => m.honest_poll().map(Method::Range),
            Method::Borda(m) => m.honest_poll().map(Method::Borda),
            Method::STAR(m) => m.honest_poll().map(Method::STAR),
            Method::InstantRunoff(_)
            | Method::Multivote(_)
            | Method::RP(_)
            | Method::BtrIrv(_)
            | Method::MM(_) => None,
        }
    }
}

pub trait MethodSim {
    /// Run this trial's election, returning every candidate's place. `poll` is
    /// the standings of the method's [`Method::honest_poll`] this trial, and is
    /// `Some` exactly when that is.
    fn elect(&mut self, sim: &Sim, poll: Option<&Standings>) -> &Standings;

    /// Hold this trial's election as [`Self::elect`] does, and record how it
    /// went: the ballots and the counts behind the standings. For showing a
    /// single election; it allocates, and the batch runner never calls it.
    fn explain(&mut self, sim: &Sim, poll: Option<&Standings>) -> Explanation;

    fn name(&self) -> String;
    fn colname(&self) -> String;
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum MultiWinMethod {
    RRV(RRV),
    PluralityTopN(PluralityTopN),
    TopStandings(TopStandings),
    Sequential(Sequential),
    Harmonic(Harmonic),
}

impl MultiWinMethod {
    pub fn new_sim(&self, sim: &Sim) -> Box<dyn MWMethodSim> {
        match self {
            MultiWinMethod::RRV(m) => Box::new(m.new_sim(sim)),
            MultiWinMethod::PluralityTopN(m) => Box::new(m.new_sim(sim)),
            MultiWinMethod::TopStandings(m) => Box::new(m.new_sim(sim)),
            MultiWinMethod::Sequential(m) => Box::new(m.new_sim(sim)),
            MultiWinMethod::Harmonic(m) => Box::new(m.new_sim(sim)),
        }
    }

    /// Check the method's parameters; `Config::validate` reports any error
    /// before a simulation starts.
    pub fn validate(&self) -> Result<(), String> {
        match self {
            MultiWinMethod::RRV(m) => m.validate(),
            MultiWinMethod::PluralityTopN(_) => Ok(()),
            MultiWinMethod::TopStandings(m) => m.validate(),
            MultiWinMethod::Sequential(m) => m.validate(),
            MultiWinMethod::Harmonic(m) => m.validate(),
        }
    }

    /// The output column name for this method's results.
    pub fn colname(&self) -> String {
        match self {
            MultiWinMethod::RRV(m) => m.colname(),
            MultiWinMethod::PluralityTopN(m) => m.colname(),
            MultiWinMethod::TopStandings(m) => m.colname(),
            MultiWinMethod::Sequential(m) => m.colname(),
            MultiWinMethod::Harmonic(m) => m.colname(),
        }
    }
}

pub trait MWMethodSim {
    fn multi_elect(&mut self, sim: &Sim, nwinners: usize) -> &Vec<ElectResult>;
    fn name(&self) -> String;
    fn colname(&self) -> String;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::considerations::{Consideration, ConsiderationSimKind};
    use crate::methods::test_utils::random_elections;
    use ndarray::Axis;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    pub(super) fn every_method() -> Vec<Method> {
        [
            r#"{"Plurality": {"strat": "Honest"}}"#,
            r#"{"Plurality": {"strat": "Strategic"}}"#,
            r#"{"Range": {"strat": "Honest", "nranks": 5}}"#,
            r#"{"Range": {"strat": "Strategic", "nranks": 5}}"#,
            r#"{"Range": {"strat": "Strategic", "nranks": 2}}"#,
            r#"{"InstantRunoff": {}}"#,
            r#"{"Borda": {"strat": "Honest"}}"#,
            r#"{"Borda": {"strat": "Strategic"}}"#,
            r#"{"Multivote": {"strat": "Honest", "votes": 3, "spread_fact": 1.0}}"#,
            r#"{"Multivote": {"strat": "Strategic", "votes": 3, "spread_fact": 1.0}}"#,
            r#"{"STAR": {"strat": "Honest"}}"#,
            r#"{"STAR": {"strat": "Strategic"}}"#,
            r#"{"RP": {"strat": "Honest"}}"#,
            r#"{"BtrIrv": {}}"#,
            r#"{"MM": {}}"#,
        ]
        .iter()
        .map(|json| serde_json::from_str(json).unwrap())
        .collect()
    }

    /// Every method's standings place every candidate exactly once, across
    /// field sizes and electorates small enough to tie.
    #[test]
    fn every_method_places_every_candidate_once() {
        let considerations: Vec<Consideration> = serde_json::from_str(
            r#"[{"Likability": {"mean": 0.3}}, {"Issues": [{"sigma": 1.0, "halfcsep": 0.5}]}]"#,
        )
        .unwrap();
        let mut rng = StdRng::seed_from_u64(9);
        for ncand in [2, 3, 6] {
            for nvtr in [2, 5, 51] {
                let mut sim = Sim::new(ncand, nvtr);
                let mut axes: Vec<ConsiderationSimKind> =
                    considerations.iter().map(|c| c.new_sim(&sim)).collect();
                for _ in 0..20 {
                    sim.election(&mut axes, &mut rng);
                    for method in every_method() {
                        let poll = method
                            .honest_poll()
                            .map(|honest| honest.new_sim(&sim).elect(&sim, None).clone());
                        let mut method_sim = method.new_sim(&sim);
                        let standings = method_sim.elect(&sim, poll.as_ref());
                        let mut placed: Vec<usize> =
                            standings.order().iter().map(|r| r.cand).collect();
                        placed.sort_unstable();
                        assert_eq!(
                            placed,
                            (0..ncand).collect::<Vec<_>>(),
                            "{method:?}, {ncand} candidates, {nvtr} voters: {standings:?}"
                        );
                    }
                }
            }
        }
    }

    /// `explain` holds the same election as `elect`, with a ballot for every
    /// voter, and any totals are those ballots added up.
    #[test]
    fn every_explanation_matches_its_election() {
        random_elections(|sim| {
            for method in every_method() {
                let poll = method
                    .honest_poll()
                    .map(|honest| honest.new_sim(sim).elect(sim, None).clone());
                let standings = method.new_sim(sim).elect(sim, poll.as_ref()).clone();
                let explanation = method.new_sim(sim).explain(sim, poll.as_ref());
                assert_eq!(explanation.standings, standings, "{method:?}");
                check_rounds(&explanation, &method);
                check_pairwise(&explanation, &method, sim);
                check_locks(&explanation, &method);
                check_thresholds(&explanation, &method, sim);
                match &explanation.ballots {
                    Ballots::Ranked(ranks) => {
                        assert_eq!(ranks.nrows(), sim.nvtr, "{method:?}");
                    }
                    Ballots::Marks(ballots) | Ballots::Scores(ballots) => {
                        assert_eq!(ballots.dim(), (sim.nvtr, sim.ncand), "{method:?}");
                        let sums = ballots.sum_axis(Axis(0)).to_vec();
                        assert_eq!(explanation.totals, Some(sums), "{method:?}");
                    }
                }
            }
        });
    }

    /// Methods that score by utility: a candidate's score is how many of the
    /// voter's thresholds their utility reaches.
    fn check_thresholds(explanation: &Explanation, method: &Method, sim: &Sim) {
        let scores = matches!(method, Method::Range(_) | Method::STAR(_));
        assert_eq!(explanation.thresholds.is_some(), scores, "{method:?}");
        let Some(thresholds) = &explanation.thresholds else {
            return;
        };
        let (Ballots::Marks(ballots) | Ballots::Scores(ballots)) = &explanation.ballots else {
            panic!("{method:?} has no scores");
        };
        for ((ivtr, icand), &score) in ballots.indexed_iter() {
            let row = thresholds.row(ivtr);
            assert!(row.iter().is_sorted(), "{method:?}: {row}");
            let utility = sim.scores[(ivtr, icand)];
            let reached = row.iter().filter(|&&t| utility >= t).count() as i32;
            assert_eq!(reached, score, "{method:?}: {utility} against {row}");
        }
    }

    /// An elimination count's rounds, one per candidate out plus the last,
    /// each counting every ballot for a candidate still standing.
    fn check_rounds(explanation: &Explanation, method: &Method) {
        let rounds = &explanation.rounds;
        let eliminates = matches!(method, Method::InstantRunoff(_) | Method::BtrIrv(_));
        assert_eq!(!rounds.is_empty(), eliminates, "{method:?}");
        let Some((last, earlier)) = rounds.split_last() else {
            return;
        };
        assert_eq!(last.eliminated, None, "{method:?}");
        assert!(earlier.iter().all(|r| r.eliminated.is_some()), "{method:?}");

        let mut out = vec![false; explanation.standings.order().len()];
        for round in rounds {
            for (icand, &tally) in round.tallies.iter().enumerate() {
                let votes = round.vote_of.iter().filter(|&&c| c == icand).count() as i32;
                let expected = (!out[icand]).then_some(votes);
                assert_eq!(tally, expected, "{method:?}, candidate {icand}: {round:?}");
            }
            if let Some(icand) = round.eliminated {
                // Its place in the standings carries its votes when it went out.
                let place = explanation
                    .standings
                    .order()
                    .iter()
                    .find(|r| r.cand == icand);
                assert_eq!(
                    round.tallies[icand].map(f64::from),
                    place.map(|r| r.score),
                    "{method:?}"
                );
                if let Some((_, lost)) = round.bottom_two {
                    assert_eq!(lost, icand, "{method:?}");
                }
                out[icand] = true;
            }
        }
    }

    /// Head-to-head methods count every ballot that puts one candidate over
    /// another; for ranked ballots, the counts give the sim's margins.
    fn check_pairwise(explanation: &Explanation, method: &Method, sim: &Sim) {
        let head_to_head = matches!(
            method,
            Method::STAR(_) | Method::MM(_) | Method::RP(_) | Method::BtrIrv(_)
        );
        assert_eq!(explanation.pairwise.is_some(), head_to_head, "{method:?}");
        let Some(pairwise) = &explanation.pairwise else {
            return;
        };
        for i in 0..sim.ncand {
            for j in 0..sim.ncand {
                // These utilities never tie, so every ranking's order counts.
                let prefer = (0..sim.nvtr)
                    .filter(|&ivtr| explanation.ballots.prefers(ivtr, i, j))
                    .count() as i32;
                assert_eq!(pairwise[(i, j)], prefer, "{method:?}, {i} over {j}");
                if let Ballots::Ranked(_) = explanation.ballots {
                    let margin = pairwise[(i, j)] - pairwise[(j, i)];
                    assert_eq!(margin, sim.i_beats_j_by[(i, j)], "{method:?}");
                }
            }
        }
    }

    /// Ranked Pairs considers every pair once, strongest first.
    fn check_locks(explanation: &Explanation, method: &Method) {
        let locks = &explanation.locks;
        assert_eq!(
            !locks.is_empty(),
            matches!(method, Method::RP(_)),
            "{method:?}"
        );
        let ncand = explanation.standings.order().len();
        if locks.is_empty() {
            return;
        }
        assert_eq!(locks.len(), ncand * (ncand - 1) / 2);
        assert!(locks.windows(2).all(|w| w[0].margin >= w[1].margin));
        let mut pairs: Vec<_> = locks
            .iter()
            .map(|l| (l.winner.min(l.loser), l.winner.max(l.loser)))
            .collect();
        pairs.sort_unstable();
        pairs.dedup();
        assert_eq!(pairs.len(), locks.len());
    }
}
