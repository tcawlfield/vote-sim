// © Copyright 2026 Topher Cawlfield
// SPDX-License-Identifier: Apache-2.0

//! What the GUI shows, kept apart from how it draws it.
//!
//! A [`Scene`] is a 2-D [`Electorate`] with one faction per candidate: each
//! [`Faction`] pairs a candidate with the cloud of voters around a center of its
//! own. [`Scene::run`] holds one election on it and reports the result as an
//! [`Outcome`], indexed by faction throughout. Candidates are dealt to factions
//! from a random start, so the mapping back from mcelect's candidate indices
//! happens here, once.

use mcelect::considerations::{
    Consideration, ConsiderationSimKind, DistanceFunction, Electorate, PositionDistribution,
};
use mcelect::methods::{Ballots, Lock, Method, Round};
use mcelect::sim::Sim;
use ndarray::Array2;
use rand::SeedableRng;
use rand::rngs::StdRng;

/// The most voters a scene can have: enough to see a distribution, few enough
/// that each still has a visible dot and a row in the ballot table.
pub const MAX_VOTERS: usize = 200;

/// One candidate and the cloud of voters around a center of its own.
#[derive(Debug, Clone, PartialEq)]
pub struct Faction {
    /// The candidate's position in issue space.
    pub candidate: [f64; 2],
    /// The center of this faction's voters.
    pub voter_center: [f64; 2],
    /// Relative share of the voters; 0 leaves the candidate without a faction.
    pub popularity: f64,
}

/// The voting methods the GUI offers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MethodChoice {
    Plurality,
    Approval,
    Range,
    Borda,
    Multivote,
    InstantRunoff,
    BtrIrv,
    Star,
    Minimax,
    RankedPairs,
}

impl MethodChoice {
    pub const ALL: [MethodChoice; 10] = [
        MethodChoice::Plurality,
        MethodChoice::Approval,
        MethodChoice::Range,
        MethodChoice::Borda,
        MethodChoice::Multivote,
        MethodChoice::InstantRunoff,
        MethodChoice::BtrIrv,
        MethodChoice::Star,
        MethodChoice::Minimax,
        MethodChoice::RankedPairs,
    ];

    pub fn label(self) -> &'static str {
        match self {
            MethodChoice::Plurality => "Plurality",
            MethodChoice::Approval => "Approval",
            MethodChoice::Range => "Range (0-5)",
            MethodChoice::Borda => "Borda",
            MethodChoice::Multivote => "Multivote (3 votes)",
            MethodChoice::InstantRunoff => "Instant runoff",
            MethodChoice::BtrIrv => "BTR-IRV",
            MethodChoice::Star => "STAR (0-5)",
            MethodChoice::Minimax => "Minimax",
            MethodChoice::RankedPairs => "Ranked Pairs",
        }
    }

    /// The honest mcelect method, written as it would be in a config.
    fn method(self) -> Method {
        let json = match self {
            MethodChoice::Plurality => r#"{"Plurality": {"strat": "Honest"}}"#,
            MethodChoice::Approval => r#"{"Range": {"strat": "Honest", "nranks": 2}}"#,
            MethodChoice::Range => r#"{"Range": {"strat": "Honest", "nranks": 6}}"#,
            MethodChoice::Borda => r#"{"Borda": {"strat": "Honest"}}"#,
            MethodChoice::Multivote => {
                r#"{"Multivote": {"strat": "Honest", "votes": 3, "spread_fact": 1.0}}"#
            }
            MethodChoice::InstantRunoff => r#"{"InstantRunoff": {}}"#,
            MethodChoice::BtrIrv => r#"{"BtrIrv": {}}"#,
            MethodChoice::Star => r#"{"STAR": {"strat": "Honest", "nranks": 6}}"#,
            MethodChoice::Minimax => r#"{"MM": {}}"#,
            MethodChoice::RankedPairs => r#"{"RP": {"strat": "Honest"}}"#,
        };
        serde_json::from_str(json).expect("a valid method")
    }
}

/// Everything the user can change.
#[derive(Debug, Clone, PartialEq)]
pub struct Scene {
    pub factions: Vec<Faction>,
    pub nvtr: usize,
    /// Standard deviation of every faction's voters around its center.
    pub voter_spread: f64,
    pub symmetric_voters: bool,
    /// Fixes the voters' draws, so dragging a center moves its voters rigidly.
    pub seed: u64,
    pub method: MethodChoice,
}

/// One election's result, every candidate given by its faction index.
#[derive(Debug, Clone, PartialEq)]
pub struct Outcome {
    pub voter_positions: Vec<[f64; 2]>,
    pub voter_factions: Vec<usize>,
    /// `[(ivtr, ifac)]` is how much a voter likes a candidate: minus the
    /// distance between them.
    pub utilities: Array2<f64>,
    /// Each voter's honest preference order, best first.
    pub rankings: Vec<Vec<usize>>,
    /// Every voter's ballot as the method read it.
    pub ballots: Ballots,
    /// Each candidate's total over all ballots, for methods that add them up.
    pub totals: Option<Vec<i32>>,
    /// `[(ivtr, s)]` is how near a candidate must be for voter `ivtr` to score
    /// it above `s`, for methods that score by utility (Approval, Range,
    /// STAR). Minus infinity for a voter just as far from every candidate.
    pub score_distances: Option<Array2<f64>>,
    /// The rounds of an elimination count, first to last; else empty.
    pub rounds: Vec<Round>,
    /// `[(i, j)]` counts the voters preferring `i` to `j`, for head-to-head
    /// methods.
    pub pairwise: Option<Array2<i32>>,
    /// Ranked Pairs' pairs, strongest first; else empty.
    pub locks: Vec<Lock>,
    /// Every candidate with the method's score for it, winner first.
    pub standings: Vec<(usize, f64)>,
}

impl Outcome {
    pub fn winner(&self) -> usize {
        self.standings[0].0
    }
}

impl Default for Scene {
    fn default() -> Self {
        let faction = |candidate, voter_center, popularity| Faction {
            candidate,
            voter_center,
            popularity,
        };
        Scene {
            factions: vec![
                faction([-0.5, 0.2], [0.0, 0.0], 1.0),
                faction([0.1, -0.1], [0.0, -0.2], 0.0),
                faction([0.6, 0.4], [0.5, 0.3], 0.0),
            ],
            nvtr: 60,
            voter_spread: 0.25,
            symmetric_voters: true,
            seed: 1,
            method: MethodChoice::Plurality,
        }
    }
}

impl Scene {
    /// The scene as an mcelect consideration. Candidates sit exactly on their
    /// positions (`candidate_spread` 0) and carry no in-group bonus.
    pub fn electorate(&self) -> Electorate {
        let factions = self
            .factions
            .iter()
            .map(|f| mcelect::considerations::Faction {
                popularity: f.popularity,
                voter_center: f.voter_center.to_vec(),
                candidate_center: Some(f.candidate.to_vec()),
                voter_spread: self.voter_spread,
                candidate_spread: Some(0.0),
                in_group_likability_ceiling: 0.0,
            })
            .collect();
        Electorate {
            dimensions: 2,
            distance_function: DistanceFunction::NegativeEuclidean,
            candidate_distribution: PositionDistribution::Gaussian,
            symmetric_voters: self.symmetric_voters,
            factions,
        }
    }

    /// Whether there are voters to hold an election with: some faction needs a
    /// positive popularity.
    pub fn can_run(&self) -> bool {
        self.factions.iter().any(|f| f.popularity > 0.0)
    }

    /// The utilities and rankings of this scene's voters, and the
    /// consideration that drew them. Panics unless [`Self::can_run`].
    fn draw_voters(&self) -> (Sim, ConsiderationSimKind) {
        let mut sim = Sim::new(self.factions.len(), self.nvtr);
        let mut axes = [Consideration::Electorate(self.electorate()).new_sim(&sim)];
        sim.election(&mut axes, &mut StdRng::seed_from_u64(self.seed));
        let [axis] = axes;
        (sim, axis)
    }

    /// Just the winner, by faction: what a Yee map needs, without the rest
    /// of [`Self::run`]'s report. Panics unless [`Self::can_run`].
    pub fn winner(&self) -> usize {
        let (sim, axis) = self.draw_voters();
        let ConsiderationSimKind::Electorate(esim) = &axis else {
            unreachable!("built from an Electorate")
        };
        let winner = self
            .method
            .method()
            .new_sim(&sim)
            .elect(&sim, None)
            .winner();
        esim.candidate_factions()[winner.cand]
    }

    /// Hold the election. Panics unless [`Self::can_run`].
    pub fn run(&self) -> Outcome {
        let (sim, axis) = self.draw_voters();
        let ConsiderationSimKind::Electorate(esim) = &axis else {
            unreachable!("built from an Electorate")
        };
        let faction_of = esim.candidate_factions();

        let voter_positions = esim
            .voter_positions()
            .rows()
            .into_iter()
            .map(|row| [row[0], row[1]])
            .collect();
        let rankings = sim
            .ranks
            .rows()
            .into_iter()
            .map(|ranking| ranking.iter().map(|&icand| faction_of[icand]).collect())
            .collect();
        let mut method = self.method.method().new_sim(&sim);
        let explanation = method.explain(&sim, None);
        let standings = explanation
            .standings
            .order()
            .iter()
            .map(|r| (faction_of[r.cand], r.score))
            .collect();
        let ballots = match explanation.ballots {
            Ballots::Ranked(ranks) => Ballots::Ranked(ranks.mapv(|icand| faction_of[icand])),
            Ballots::Marks(marks) => Ballots::Marks(columns_by_faction(&marks, faction_of)),
            Ballots::Scores(scores) => Ballots::Scores(columns_by_faction(&scores, faction_of)),
        };
        let totals = explanation
            .totals
            .map(|totals| by_faction(&totals, faction_of));
        // Utilities are minus distances; see `Self::electorate`.
        let score_distances = explanation.thresholds.map(|utilities| -utilities);
        let rounds = explanation
            .rounds
            .into_iter()
            .map(|round| Round {
                tallies: by_faction(&round.tallies, faction_of),
                vote_of: round.vote_of.iter().map(|&c| faction_of[c]).collect(),
                bottom_two: round
                    .bottom_two
                    .map(|(kept, out)| (faction_of[kept], faction_of[out])),
                eliminated: round.eliminated.map(|c| faction_of[c]),
            })
            .collect();
        let pairwise = explanation.pairwise.map(|by_cand| {
            let mut by_fac = Array2::zeros(by_cand.dim());
            for ((i, j), &count) in by_cand.indexed_iter() {
                by_fac[(faction_of[i], faction_of[j])] = count;
            }
            by_fac
        });
        let locks = explanation
            .locks
            .into_iter()
            .map(|lock| Lock {
                winner: faction_of[lock.winner],
                loser: faction_of[lock.loser],
                ..lock
            })
            .collect();

        Outcome {
            voter_positions,
            voter_factions: esim.voter_factions().to_vec(),
            utilities: columns_by_faction(&sim.scores, faction_of),
            rankings,
            ballots,
            totals,
            score_distances,
            rounds,
            pairwise,
            locks,
            standings,
        }
    }
}

/// A list by candidate, rearranged by faction.
fn by_faction<T: Clone>(by_cand: &[T], faction_of: &[usize]) -> Vec<T> {
    let mut by_fac = by_cand.to_vec();
    for (icand, item) in by_cand.iter().enumerate() {
        by_fac[faction_of[icand]] = item.clone();
    }
    by_fac
}

/// A table with a column per candidate, rearranged to one per faction.
fn columns_by_faction<T: Clone>(by_cand: &Array2<T>, faction_of: &[usize]) -> Array2<T> {
    let mut by_fac = by_cand.clone();
    for (icand, column) in by_cand.columns().into_iter().enumerate() {
        by_fac.column_mut(faction_of[icand]).assign(&column);
    }
    by_fac
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_voter_ranks_every_candidate() {
        let scene = Scene::default();
        let outcome = scene.run();
        assert_eq!(outcome.voter_positions.len(), scene.nvtr);
        assert_eq!(outcome.voter_factions.len(), scene.nvtr);
        for ranking in &outcome.rankings {
            let mut sorted = ranking.clone();
            sorted.sort();
            assert_eq!(sorted, [0, 1, 2]);
        }
        let mut standing = outcome.standings.iter().map(|s| s.0).collect::<Vec<_>>();
        standing.sort();
        assert_eq!(standing, [0, 1, 2]);
    }

    /// Whatever order the candidates were dealt in, results come back by
    /// faction: voters sitting on faction 2's candidate elect faction 2.
    #[test]
    fn results_are_indexed_by_faction() {
        for method in MethodChoice::ALL {
            for seed in 0..12 {
                let mut scene = Scene {
                    seed,
                    method,
                    voter_spread: 0.0,
                    ..Scene::default()
                };
                let target = scene.factions[2].candidate;
                for f in &mut scene.factions {
                    f.voter_center = target;
                }
                let outcome = scene.run();
                assert_eq!(outcome.winner(), 2, "{method:?}, seed {seed}");
                assert!(outcome.rankings.iter().all(|r| r[0] == 2));
                // The winner's count, whichever kind the method has.
                let counts = match (&outcome.totals, outcome.rounds.last()) {
                    (Some(totals), _) => totals.clone(),
                    (None, Some(last)) => last.tallies.iter().map(|t| t.unwrap_or(0)).collect(),
                    (None, None) => {
                        // Everyone prefers 2 to each other candidate.
                        let pairwise = outcome.pairwise.as_ref().expect("some count");
                        let expected = [scene.nvtr as i32, scene.nvtr as i32, 0];
                        assert_eq!(pairwise.row(2).to_vec(), expected, "{method:?}");
                        continue;
                    }
                };
                assert!(
                    counts
                        .iter()
                        .enumerate()
                        .all(|(i, &t)| i == 2 || t < counts[2]),
                    "{method:?}, seed {seed}: {counts:?}"
                );
            }
        }
    }

    /// The seeds deal the candidates to factions in different orders.
    #[test]
    fn utilities_are_minus_the_distance_to_each_candidate() {
        for seed in 0..12 {
            let scene = Scene {
                seed,
                ..Scene::default()
            };
            let outcome = scene.run();
            for ((ivtr, ifac), &utility) in outcome.utilities.indexed_iter() {
                let [vx, vy] = outcome.voter_positions[ivtr];
                let [cx, cy] = scene.factions[ifac].candidate;
                let distance = (vx - cx).hypot(vy - cy);
                assert!((utility + distance).abs() < 1e-12, "seed {seed}");
            }
        }
    }

    /// The canvas draws these as rings around a voter.
    #[test]
    fn a_score_is_how_many_rings_a_candidate_is_inside() {
        for method in MethodChoice::ALL {
            let scene = Scene {
                method,
                ..Scene::default()
            };
            let outcome = scene.run();
            let Some(distances) = &outcome.score_distances else {
                continue;
            };
            let (Ballots::Marks(ballots) | Ballots::Scores(ballots)) = &outcome.ballots else {
                panic!("{method:?} has no scores");
            };
            for ((ivtr, ifac), &score) in ballots.indexed_iter() {
                let [vx, vy] = outcome.voter_positions[ivtr];
                let [cx, cy] = scene.factions[ifac].candidate;
                let distance = (vx - cx).hypot(vy - cy);
                let rings = distances.row(ivtr);
                let inside = rings.iter().filter(|&&d| distance <= d).count();
                assert_eq!(inside as i32, score, "{method:?}, voter {ivtr}");
            }
        }
    }

    /// The Ranked Pairs graph lists candidates in finishing order and counts
    /// on this for its arrows' directions.
    #[test]
    fn locked_pairs_point_down_the_standings_and_cycles_back_up() {
        let mut ncycles = 0;
        for seed in 0..300 {
            let mut scene = Scene {
                seed,
                nvtr: 9,
                method: MethodChoice::RankedPairs,
                symmetric_voters: false,
                ..Scene::default()
            };
            scene.factions.push(Faction {
                candidate: [0.1, 0.3],
                voter_center: [0.0, 0.0],
                popularity: 0.0,
            });
            let outcome = scene.run();
            let place = |ifac| outcome.standings.iter().position(|s| s.0 == ifac);
            for lock in &outcome.locks {
                let down = place(lock.winner) < place(lock.loser);
                if lock.margin > 0 {
                    assert_eq!(down, lock.locked, "seed {seed}: {lock:?}");
                    ncycles += usize::from(!lock.locked);
                }
            }
        }
        assert!(ncycles > 0, "no cycles to test with");
    }

    #[test]
    fn a_faction_with_no_popularity_has_no_voters() {
        let mut scene = Scene::default();
        scene.factions[2].popularity = 1.0;
        let outcome = scene.run();
        let has_voters = [0, 1, 2].map(|ifac| outcome.voter_factions.contains(&ifac));
        assert_eq!(has_voters, [true, false, true]);
    }

    #[test]
    fn the_same_scene_gives_the_same_outcome() {
        let scene = Scene::default();
        assert_eq!(scene.run(), scene.run());
    }

    /// A classic center squeeze: the middle candidate is everyone's second
    /// choice, so Plurality loses it, but Approval elects it.
    #[test]
    fn approval_rescues_a_squeezed_center() {
        let mut scene = Scene {
            voter_spread: 0.0,
            symmetric_voters: false,
            ..Scene::default()
        };
        let line = [[-0.6, 0.0], [0.0, 0.0], [0.6, 0.0]];
        let voters = [[-0.5, 0.0], [0.05, 0.0], [0.5, 0.0]];
        let shares = [0.4, 0.2, 0.4];
        for (f, ((&c, &v), &p)) in scene
            .factions
            .iter_mut()
            .zip(line.iter().zip(&voters).zip(&shares))
        {
            *f = Faction {
                candidate: c,
                voter_center: v,
                popularity: p,
            };
        }
        scene.nvtr = 50;
        let plurality = scene.run();
        assert_ne!(plurality.winner(), 1, "{:?}", plurality.standings);
        scene.method = MethodChoice::Approval;
        let approval = scene.run();
        assert_eq!(approval.winner(), 1, "{:?}", approval.standings);
    }
}
