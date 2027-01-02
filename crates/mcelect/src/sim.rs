// © Copyright 2026 Topher Cawlfield
// SPDX-License-Identifier: Apache-2.0

use crate::considerations::*;
use crate::methods::condorcet_util::mark_smith_candidates;
use crate::methods::{ElectResult, Standings};
use ndarray::{Array2, Axis};
use rand::Rng;

pub struct Sim {
    pub ncand: usize,
    pub nvtr: usize,
    pub scores: Array2<f64>,
    pub ranks: Array2<usize>,
    pub i_beats_j_by: Array2<i32>,
    pub regrets: Vec<f64>,
    pub cand_by_regret: Vec<usize>, // map from regret rank to icand
    pub regret_rank: Vec<usize>,    // map icand to regret-ranked pos'n
    pub in_smith_set: Vec<bool>,
    /// Each voter's faction, from 0 to `nfactions - 1`.
    pub factions: Vec<usize>,
    /// How many factions the voters are divided into: 1 when no consideration
    /// divides them. A faction can have no voters in some elections.
    pub nfactions: usize,
    scratch_ranks: Vec<usize>,
}

impl Sim {
    pub fn new(ncand: usize, nvtr: usize) -> Sim {
        Sim {
            ncand,
            nvtr,
            scores: Array2::zeros((nvtr, ncand)),
            i_beats_j_by: Array2::zeros((ncand, ncand)),
            ranks: Array2::zeros((nvtr, ncand)),
            regrets: vec![0.0; ncand],
            cand_by_regret: (0..ncand).collect(),
            regret_rank: (0..ncand).collect(),
            in_smith_set: vec![false; ncand],
            factions: vec![0; nvtr],
            nfactions: 1,
            scratch_ranks: (0..ncand).collect(),
        }
    }

    pub fn election<R: Rng + ?Sized>(&mut self, axes: &mut [ConsiderationSimKind], rng: &mut R) {
        self.get_scores(axes, rng);
        self.find_factions(axes);
        self.compute_regrets();
        self.rank_candidates();
        self.find_smith_set();
    }

    pub fn take_from_primary(&mut self, primary: &Sim, winners: &[ElectResult]) {
        assert!(primary.nvtr == self.nvtr);
        assert!(winners.len() == self.ncand);
        for (icand, winner) in winners.iter().enumerate() {
            self.scores
                .column_mut(icand)
                .assign(&primary.scores.column(winner.cand));
        }
        self.factions.clone_from(&primary.factions);
        self.nfactions = primary.nfactions;
        self.compute_regrets();
        self.rank_candidates();
        self.find_smith_set();
    }

    fn get_scores<R: Rng + ?Sized>(&mut self, axes: &mut [ConsiderationSimKind], rng: &mut R) {
        self.scores.fill(0.0);
        for ax in axes.iter_mut() {
            ax.add_to_scores(&mut self.scores, rng);
        }
        log::debug!("Voter utilities:\n{}", self.scores);
    }

    /// Divide the voters into factions as the Electorate does, if there is one,
    /// or else the first consideration that divides them (an Irrational with
    /// camps). With neither, they're all in one faction.
    fn find_factions(&mut self, axes: &[ConsiderationSimKind]) {
        let is_electorate =
            |ax: &&ConsiderationSimKind| matches!(ax, ConsiderationSimKind::Electorate(_));
        let mut electorate_first = axes.iter().filter(is_electorate).chain(axes);
        self.nfactions = electorate_first
            .find_map(|ax| ax.fill_factions(&mut self.factions))
            .unwrap_or_else(|| {
                self.factions.fill(0);
                1
            });
    }

    /// Each faction's mean utility for each candidate (`nfactions` x `ncand`),
    /// NaN for a faction with no voters. Weighted by faction size, they average
    /// to the whole electorate's mean utilities, which `regrets` come from.
    pub fn faction_utilities(&self) -> Array2<f64> {
        let mut means = Array2::zeros((self.nfactions, self.ncand));
        let mut nvtrs = vec![0; self.nfactions];
        for (&faction, utilities) in self.factions.iter().zip(self.scores.rows()) {
            nvtrs[faction] += 1;
            let mut total = means.row_mut(faction);
            total += &utilities;
        }
        for (mut total, &nvtr) in means.rows_mut().into_iter().zip(&nvtrs) {
            total /= nvtr as f64; // 0 / 0 is NaN
        }
        means
    }

    // Side-effects: compute self.regrets and self.cand_by_regret
    pub fn compute_regrets(&mut self) {
        // Total each candidate's utility across all voters, accumulating into the
        // reused self.regrets buffer (contiguous traversal, no allocation).
        self.regrets.fill(0.0);
        for voter_scores in self.scores.rows() {
            for (regret, s) in self.regrets.iter_mut().zip(voter_scores) {
                *regret += s;
            }
        }
        let max_util = self.regrets.iter().copied().fold(f64::MIN, f64::max);
        let avg_util = self.regrets.iter().sum::<f64>() / self.ncand as f64;
        // Turn into regrets
        for u in self.regrets.iter_mut() {
            *u = (max_util - *u) / (max_util - avg_util);
        }
        self.cand_by_regret.sort_by(|&a, &b| {
            self.regrets[a]
                .partial_cmp(&self.regrets[b])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        for (irr, &icand) in self.cand_by_regret.iter().enumerate() {
            self.regret_rank[icand] = irr;
        }
        log::debug!("Regrets: {:?}", self.regrets);
        log::debug!("Regret ranks: {:?}", self.regret_rank);
    }

    /// rank_candidates uses the score table to fix the table of
    /// candidate rankings (Sim.ranks), and also fills in the i_beats_j_by matrix.
    pub fn rank_candidates(&mut self) {
        self.i_beats_j_by.fill(0);
        for (ivtr, vtr_scores) in self.scores.axis_iter(Axis(0)).enumerate() {
            self.scratch_ranks
                .sort_by(|&a, &b| vtr_scores[b].partial_cmp(&vtr_scores[a]).unwrap());
            for icand in 0..self.ncand {
                self.ranks[(ivtr, icand)] = self.scratch_ranks[icand];
                for jcand in 0..icand {
                    if vtr_scores[icand] > vtr_scores[jcand] {
                        self.i_beats_j_by[(icand, jcand)] += 1;
                    } else if vtr_scores[icand] < vtr_scores[jcand] {
                        // This is a slowdown, but handles equal-score cases (which should be nearly nonexistent)
                        self.i_beats_j_by[(jcand, icand)] += 1;
                    }
                }
            }
        }

        // i_beats_j_by is misnamed until we convert to a margin of victory
        for i in 1..self.ncand {
            for j in 0..i {
                let ibj = self.i_beats_j_by[(i, j)];
                self.i_beats_j_by[(i, j)] -= self.i_beats_j_by[(j, i)];
                self.i_beats_j_by[(j, i)] -= ibj;
            }
        }
    }

    /// find_smith_set fills in in_smith_set array.
    /// Requires rank_candidates to have been called.
    pub fn find_smith_set(&mut self) {
        mark_smith_candidates(self);
        log::debug!("In smith set? {:?}", self.in_smith_set);
    }

    /// Returns the size of the Smith set.
    /// Requires find_smith_set to have been called.
    pub fn smith_set_size(&self) -> usize {
        self.in_smith_set.iter().filter(|b| **b).count()
    }

    /// If the winner and runner-up have the same score, break_tie_with_plurality
    /// puts the runner-up first if they would win a plurality vote between the two.
    pub fn break_tie_with_plurality(&self, standings: &mut Standings) {
        if !standings.is_tied() {
            return;
        }
        let (winner, runnerup) = (standings.winner().cand, standings.runnerup().cand);
        let mut runup_votes = 0;
        let mut winner_votes = 0;
        for utilities in self.scores.axis_iter(Axis(0)) {
            if utilities[winner] > utilities[runnerup] {
                winner_votes += 1;
            } else if utilities[winner] < utilities[runnerup] {
                runup_votes += 1;
            }
            // Equal scores don't count. But we don't usually get exactly equal scores.
        }
        if runup_votes > winner_votes {
            standings.swap_top_two();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use ndarray::array;

    #[test]
    fn test_ranks_beats_and_smith() {
        // Example from https://electowiki.org/wiki/Ranked_Pairs#Notes
        let mut sim = Sim::new(6, 5);
        sim.scores = array![
            [-1., -2., -3., -4., -5., -6.],
            [-1., -2., -3., -4., -5., -6.],
            [-2., -3., -1., -5., -6., -4.],
            [-3., -1., -2., -6., -4., -5.],
            [-1., -2., -1., -4., -5., -4.],
        ];
        sim.rank_candidates(); // Creates the i_beats_j matrix in sim
        #[rustfmt::skip]
        assert_eq!(sim.ranks, array![
            [0, 1, 2, 3, 4, 5],
            [0, 1, 2, 3, 4, 5],
            [2, 0, 1, 5, 3, 4], // cand 2 is ranked 1st, etc.
            [1, 2, 0, 4, 5, 3],
            [2, 0, 1, 5, 3, 4], // stable sort of 0, 1, 3, 4 from row above
        ]);
        #[rustfmt::skip]
        assert_eq!(sim.i_beats_j_by, array![
            [ 0,  3,  0,  5,  5,  5], // i goes down, j goes across. j > i.
            [-3,  0,  1,  5,  5,  5],
            [ 0, -1,  0,  5,  5,  5],
            [-5, -5, -5,  0,  3,  0],
            [-5, -5, -5, -3,  0,  1],
            [-5, -5, -5,  0, -1,  0],
        ]);
        sim.find_smith_set();
        assert_eq!(
            sim.in_smith_set,
            vec![true, true, true, false, false, false]
        );
    }

    #[test]
    fn new_sim_has_expected_shapes_and_identity_orderings() {
        let sim = Sim::new(3, 5);
        assert_eq!(sim.scores.dim(), (5, 3));
        assert_eq!(sim.ranks.dim(), (5, 3));
        assert_eq!(sim.i_beats_j_by.dim(), (3, 3));
        assert_eq!(sim.regrets, vec![0.0; 3]);
        assert_eq!(sim.cand_by_regret, vec![0, 1, 2]);
        assert_eq!(sim.regret_rank, vec![0, 1, 2]);
        assert_eq!(sim.in_smith_set, vec![false; 3]);
    }

    #[test]
    fn compute_regrets_normalizes_best_to_zero_and_average_to_one() {
        let mut sim = Sim::new(3, 4);
        // Per-candidate utility totals: A = 12, B = 6, C = 0  ->  average = 6.
        sim.scores = array![[3., 2., 0.], [3., 1., 0.], [3., 2., 0.], [3., 1., 0.]];
        sim.compute_regrets();
        // regret = (max - total) / (max - avg) = (12 - total) / 6
        assert_abs_diff_eq!(sim.regrets[0], 0.0, epsilon = 1e-12);
        assert_abs_diff_eq!(sim.regrets[1], 1.0, epsilon = 1e-12); // the average candidate
        assert_abs_diff_eq!(sim.regrets[2], 2.0, epsilon = 1e-12);
    }

    #[test]
    fn compute_regrets_orders_candidates_by_ascending_regret() {
        let mut sim = Sim::new(4, 3);
        // Totals: cand0 = 6, cand1 = 3, cand2 = 9, cand3 = 0.
        sim.scores = array![[2., 1., 3., 0.], [2., 1., 3., 0.], [2., 1., 3., 0.]];
        sim.compute_regrets();

        assert_eq!(sim.cand_by_regret, vec![2, 0, 1, 3]);
        assert_abs_diff_eq!(sim.regrets[2], 0.0, epsilon = 1e-12); // best candidate has zero regret

        // regret_rank is the inverse permutation of cand_by_regret
        for (rank, &icand) in sim.cand_by_regret.iter().enumerate() {
            assert_eq!(sim.regret_rank[icand], rank);
        }
        // regrets are non-decreasing when walked in cand_by_regret order
        let ordered: Vec<f64> = sim.cand_by_regret.iter().map(|&c| sim.regrets[c]).collect();
        assert!(ordered.windows(2).all(|w| w[0] <= w[1]));
    }

    #[test]
    fn take_from_primary_copies_winner_columns_and_recomputes() {
        let mut primary = Sim::new(4, 3);
        primary.scores = array![
            [10., 20., 30., 40.],
            [11., 21., 31., 41.],
            [12., 22., 32., 42.],
        ];
        // A 2-candidate final field: primary winners are candidates 3 and 1.
        let mut sim = Sim::new(2, 3);
        let winners = [
            ElectResult {
                cand: 3,
                score: 0.0,
            },
            ElectResult {
                cand: 1,
                score: 0.0,
            },
        ];
        sim.take_from_primary(&primary, &winners);

        assert_eq!(sim.scores, array![[40., 20.], [41., 21.], [42., 22.]]);
        // Totals 123 and 63, avg 93 -> regrets (123 - total) / 30.
        assert_abs_diff_eq!(sim.regrets[0], 0.0, epsilon = 1e-12);
        assert_abs_diff_eq!(sim.regrets[1], 2.0, epsilon = 1e-12);
        assert_eq!(sim.cand_by_regret, vec![0, 1]);
    }

    #[test]
    #[should_panic]
    fn take_from_primary_rejects_voter_count_mismatch() {
        let primary = Sim::new(3, 5);
        let mut sim = Sim::new(2, 4);
        sim.take_from_primary(
            &primary,
            &[
                ElectResult { cand: 0, score: 0. },
                ElectResult { cand: 1, score: 0. },
            ],
        );
    }

    #[test]
    #[should_panic]
    fn take_from_primary_rejects_wrong_winner_count() {
        let primary = Sim::new(3, 4);
        let mut sim = Sim::new(2, 4);
        sim.take_from_primary(&primary, &[ElectResult { cand: 0, score: 0. }]);
    }

    #[test]
    fn rank_candidates_unanimous_preference_gives_antisymmetric_full_margins() {
        let mut sim = Sim::new(3, 4);
        // Every voter ranks cand 2 > cand 0 > cand 1.
        sim.scores = array![[2., 1., 3.], [2., 1., 3.], [2., 1., 3.], [2., 1., 3.]];
        sim.rank_candidates();

        for row in sim.ranks.rows() {
            assert_eq!(row.to_vec(), vec![2, 0, 1]);
        }
        // Margins are antisymmetric, and unanimous pairings are +/- nvtr.
        for i in 0..3 {
            for j in 0..3 {
                assert_eq!(sim.i_beats_j_by[(i, j)], -sim.i_beats_j_by[(j, i)]);
            }
        }
        assert_eq!(sim.i_beats_j_by[(2, 0)], 4);
        assert_eq!(sim.i_beats_j_by[(2, 1)], 4);
        assert_eq!(sim.i_beats_j_by[(0, 1)], 4);
    }

    fn standings(places: &[(usize, f64)]) -> Standings {
        let mut s = Standings::default();
        for &(cand, score) in places {
            s.push(cand, score);
        }
        s
    }

    fn order(s: &Standings) -> Vec<usize> {
        s.order().iter().map(|r| r.cand).collect()
    }

    fn tied(winner: usize, runnerup: usize) -> Standings {
        standings(&[(winner, 9.0), (runnerup, 9.0)])
    }

    #[test]
    fn break_tie_returns_untied_result_unchanged() {
        let sim = Sim::new(3, 2);
        let mut s = standings(&[(0, 5.0), (1, 3.0), (2, 3.0)]);
        sim.break_tie_with_plurality(&mut s);
        assert_eq!(order(&s), [0, 1, 2]);
    }

    #[test]
    fn break_tie_swaps_when_runnerup_wins_the_head_to_head() {
        let mut sim = Sim::new(2, 3);
        // 2 of 3 voters score candidate 1 above candidate 0.
        sim.scores = array![[1., 5.], [1., 5.], [5., 1.]];
        let mut s = tied(0, 1);
        sim.break_tie_with_plurality(&mut s);
        assert_eq!(order(&s), [1, 0]);
    }

    #[test]
    fn break_tie_keeps_order_when_winner_wins_the_head_to_head() {
        let mut sim = Sim::new(2, 3);
        sim.scores = array![[5., 1.], [5., 1.], [1., 5.]];
        let mut s = tied(0, 1);
        sim.break_tie_with_plurality(&mut s);
        assert_eq!(order(&s), [0, 1]);
    }

    #[test]
    fn break_tie_keeps_order_on_a_head_to_head_tie() {
        let mut sim = Sim::new(2, 2);
        sim.scores = array![[5., 1.], [1., 5.]];
        let mut s = tied(0, 1);
        sim.break_tie_with_plurality(&mut s);
        assert_eq!(order(&s), [0, 1]); // swap needs runnerup strictly ahead
    }

    #[test]
    fn election_with_likability_only_is_unanimous() {
        use crate::considerations::{Consideration, Likability};

        let mut sim = Sim::new(4, 20);
        let mut axes = vec![Consideration::Likability(Likability { mean: 1.0 }).new_sim(&sim)];
        sim.election(&mut axes, &mut rand::rng());

        // Likability is shared by all voters, so there is a strict Condorcet
        // winner and the Smith set holds exactly one candidate.
        assert_eq!(sim.smith_set_size(), 1);
        let best = sim.cand_by_regret[0];
        assert!(sim.in_smith_set[best]);
        assert_abs_diff_eq!(sim.regrets[best], 0.0, epsilon = 1e-12);

        // Unanimous: every voter produces the same ranking.
        let first = sim.ranks.row(0).to_vec();
        for row in sim.ranks.rows() {
            assert_eq!(row.to_vec(), first);
        }
    }

    /// A seeded election of 5 candidates and 7 voters.
    fn election_with(considerations: &str) -> Sim {
        use crate::considerations::Consideration;
        use rand::SeedableRng;

        let considerations: Vec<Consideration> = serde_json::from_str(considerations).unwrap();
        let mut sim = Sim::new(5, 7);
        let mut axes: Vec<_> = considerations.iter().map(|c| c.new_sim(&sim)).collect();
        sim.election(&mut axes, &mut rand::rngs::StdRng::seed_from_u64(3));
        sim
    }

    const CAMPS: &str = r#"{"Irrational": {"sigma": 1.0, "camps": 3, "individualism_deg": 20.0}}"#;
    const NO_CAMPS: &str =
        r#"{"Irrational": {"sigma": 1.0, "camps": 1, "individualism_deg": 20.0}}"#;
    /// Everyone is in the second of two factions.
    const ELECTORATE: &str = r#"{"Electorate": {"dimensions": 1, "factions": [
        {"popularity": 0.0, "voter_center": [-1.0], "voter_spread": 0.5},
        {"popularity": 1.0, "voter_center": [1.0], "voter_spread": 0.5}]}}"#;

    #[test]
    fn voters_are_in_one_faction_unless_a_consideration_divides_them() {
        let sim = election_with(&format!("[{NO_CAMPS}]"));
        assert_eq!((sim.nfactions, sim.factions), (1, vec![0; 7]));
    }

    #[test]
    fn camps_are_factions_when_there_is_no_electorate() {
        let sim = election_with(&format!("[{NO_CAMPS}, {CAMPS}]"));
        assert_eq!(sim.nfactions, 3);
        assert_eq!(sim.factions, [0, 1, 2, 0, 1, 2, 0]);
    }

    #[test]
    fn an_electorates_factions_come_before_camps_in_either_order() {
        for both in [
            format!("[{CAMPS}, {ELECTORATE}]"),
            format!("[{ELECTORATE}, {CAMPS}]"),
        ] {
            let sim = election_with(&both);
            assert_eq!((sim.nfactions, sim.factions), (2, vec![1; 7]), "{both}");
        }
    }

    #[test]
    fn faction_utilities_are_means_over_each_factions_voters() {
        let mut sim = Sim::new(2, 3);
        sim.scores = array![[1., 2.], [10., 20.], [3., 6.]];
        sim.factions = vec![2, 0, 2];
        sim.nfactions = 3;
        let means = sim.faction_utilities();
        assert_eq!(means.row(0), array![10., 20.]);
        assert!(means.row(1).iter().all(|u| u.is_nan())); // nobody there
        assert_eq!(means.row(2), array![2., 4.]);
    }

    #[test]
    fn take_from_primary_keeps_the_voters_factions() {
        let primary = election_with(&format!("[{CAMPS}]"));
        let winners = [4, 1].map(|cand| ElectResult { cand, score: 0.0 });
        let mut sim = Sim::new(2, 7);
        sim.take_from_primary(&primary, &winners);
        assert_eq!(sim.factions, primary.factions);
        // The same voters, so the finalists' means carry over.
        let (means, primary_means) = (sim.faction_utilities(), primary.faction_utilities());
        for (icand, winner) in winners.iter().enumerate() {
            assert_eq!(means.column(icand), primary_means.column(winner.cand));
        }
    }
}
