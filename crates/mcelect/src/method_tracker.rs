// © Copyright 2026 Topher Cawlfield
// SPDX-License-Identifier: Apache-2.0

use average::{Estimate, Merge, Variance};

use crate::committee_welfare::{Welfare, WelfareEval};
use crate::methods::{MWMethodSim, Method, MethodSim, MultiWinMethod, Standings};
use crate::out_types::{CommitteeMethodResult, MethodResult, MethodWelfare};
use crate::sim::Sim;

/// Tracks one single-winner method across trials, recording the mean and standard deviation
/// of the regret of the elected winner, and the fraction of trials where the winner
/// was sub-optimal.
pub struct MethodTracker {
    pub method: Box<dyn MethodSim>,
    /// False for an honest method that isn't in the config, and runs only to
    /// supply the pre-election poll for a strategic one. Such a method gets no
    /// output column and no summary report.
    pub reported: bool,
    /// Index, in the runner's list of trackers, of the method whose result this
    /// one takes as its pre-election poll. Always an earlier entry.
    pub poll: Option<usize>,
    /// The number of trials run so far.
    ntrials: usize,
    /// The number of trials where the winner was not the one with highest utility.
    ntrials_subopt: usize,
    /// The mean and standard deviation of the regret of the winner.
    mean_regret: Variance,
    /// The mean and standard deviation of the regret of the winner
    /// on trials where the winner was sub-optimal.
    mean_subopt_regret: Variance,
    /// This trial's standings, ties for first broken.
    standings: Standings,
}

impl MethodTracker {
    pub fn new(method: &Method, sim: &Sim, reported: bool, poll: Option<usize>) -> MethodTracker {
        MethodTracker {
            method: method.new_sim(sim),
            reported,
            poll,
            ntrials: 0,
            ntrials_subopt: 0,
            mean_regret: Variance::new(),
            mean_subopt_regret: Variance::new(),
            standings: Standings::with_capacity(sim.ncand),
        }
    }

    /// Run the method for one trial, given its honest `poll`'s standings if it
    /// has one. Returns the per-trial [`MethodResult`] destined for the output;
    /// the full result is then [`standings`](Self::standings).
    pub fn elect(&mut self, sim: &Sim, poll: Option<&Standings>) -> MethodResult {
        self.standings.clone_from(self.method.elect(sim, poll));
        sim.break_tie_with_plurality(&mut self.standings);

        self.ntrials += 1;
        let winner = self.standings.winner().cand;
        let regret = sim.regrets[winner];
        self.mean_regret.add(regret);
        if regret > 0.0 {
            self.ntrials_subopt += 1;
            self.mean_subopt_regret.add(regret);
        }

        MethodResult {
            winner: sim.regret_rank[winner] as u32,
            regret,
        }
    }

    /// This trial's standings, after [`elect`](Self::elect): the poll that
    /// strategic methods read.
    pub fn standings(&self) -> &Standings {
        &self.standings
    }

    pub fn colname(&self) -> String {
        self.method.colname()
    }

    #[allow(dead_code)]
    pub fn report(&self) {
        let frac_suboptimal = self.ntrials_subopt as f64 / self.ntrials as f64;
        println!(
            "Method {} [{}]: Avg Regret: {}, σ: {}, Frac suboptimal winner: {}, avg subopt regret: {}",
            self.method.name(),
            self.colname(),
            self.mean_regret.mean(),
            self.mean_regret.sample_variance().sqrt(),
            frac_suboptimal,
            self.mean_subopt_regret.mean(),
        )
    }

    pub fn sendable_report(&self) -> SendableMethodReport {
        SendableMethodReport {
            name: self.method.name(),
            colname: self.colname(),
            ntrials: self.ntrials,
            ntrials_subopt: self.ntrials_subopt,
            mean_regret: self.mean_regret.clone(),
            mean_subopt_regret: self.mean_subopt_regret.clone(),
            welfare_regret: Vec::new(),
        }
    }
}

/// Tracks one multi-winner ("committee") method across trials, the multi-winner
/// counterpart to [`MethodTracker`].
///
/// Regret here is the mean regret of the elected committee's members. It's a
/// simple utilitarian measure -- it does not reward a method for proportionally
/// representing a minority faction -- but it stays on the same scale as
/// single-winner regret and costs nothing extra to compute. The configured
/// `committee_welfare` functions, when there are any, judge the committee by
/// other standards too.
pub struct CommitteeTracker {
    pub method: Box<dyn MWMethodSim>,
    committee_size: usize,
    ntrials: usize,
    ntrials_subopt: usize,
    mean_regret: Variance,
    mean_subopt_regret: Variance,
    /// Regret under each configured welfare function, by column name.
    welfare_regret: Vec<(String, Variance)>,
    /// The elected committee's candidate indices (scratch, `committee_size`).
    committee: Vec<usize>,
    /// The committee's welfare per welfare function (scratch).
    welfare_values: Vec<f64>,
}

impl CommitteeTracker {
    pub fn new(
        method: &MultiWinMethod,
        sim: &Sim,
        committee_size: usize,
        welfare: &[Welfare],
    ) -> CommitteeTracker {
        CommitteeTracker {
            method: method.new_sim(sim),
            committee_size,
            ntrials: 0,
            ntrials_subopt: 0,
            mean_regret: Variance::new(),
            mean_subopt_regret: Variance::new(),
            welfare_regret: welfare
                .iter()
                .map(|w| (w.colname(), Variance::new()))
                .collect(),
            committee: Vec::with_capacity(committee_size),
            welfare_values: vec![0.0; welfare.len()],
        }
    }

    /// Run the method for one trial, electing `committee_size` winners.
    /// `welfare`, when the config has welfare functions, must already be
    /// prepared for this trial.
    pub fn elect(&mut self, sim: &Sim, welfare: Option<&mut WelfareEval>) -> CommitteeMethodResult {
        // Cloned (cheap: committee_size is small) so the tracker's own fields
        // can be updated afterward without fighting the borrow on self.method.
        let winners = self.method.multi_elect(sim, self.committee_size).clone();

        let regret =
            winners.iter().map(|w| sim.regrets[w.cand]).sum::<f64>() / winners.len() as f64;
        self.ntrials += 1;
        self.mean_regret.add(regret);
        if regret > 0.0 {
            self.ntrials_subopt += 1;
            self.mean_subopt_regret.add(regret);
        }

        let welfare = welfare.map(|eval| {
            self.committee.clear();
            self.committee.extend(winners.iter().map(|w| w.cand));
            eval.score(&self.committee, &mut self.welfare_values);
            self.welfare_values
                .iter()
                .zip(self.welfare_regret.iter_mut())
                .enumerate()
                .map(|(i, (&value, (colname, stats)))| {
                    let regret = eval.regret(i, value);
                    stats.add(regret);
                    (colname.clone(), MethodWelfare { value, regret })
                })
                .collect()
        });

        CommitteeMethodResult {
            winners: winners
                .iter()
                .map(|w| sim.regret_rank[w.cand] as u32)
                .collect(),
            regret,
            welfare,
        }
    }

    pub fn colname(&self) -> String {
        self.method.colname()
    }

    #[allow(dead_code)]
    pub fn report(&self) {
        let frac_suboptimal = self.ntrials_subopt as f64 / self.ntrials as f64;
        println!(
            "Committee {} [{}]: Avg Regret: {}, σ: {}, Frac suboptimal winner: {}, avg subopt regret: {}",
            self.method.name(),
            self.colname(),
            self.mean_regret.mean(),
            self.mean_regret.sample_variance().sqrt(),
            frac_suboptimal,
            self.mean_subopt_regret.mean(),
        )
    }

    pub fn sendable_report(&self) -> SendableMethodReport {
        SendableMethodReport {
            name: self.method.name(),
            colname: self.colname(),
            ntrials: self.ntrials,
            ntrials_subopt: self.ntrials_subopt,
            mean_regret: self.mean_regret.clone(),
            mean_subopt_regret: self.mean_subopt_regret.clone(),
            welfare_regret: self.welfare_regret.clone(),
        }
    }
}

/// The multi-winner counterpart to [`SendableMethodReport`].
pub struct SendableMethodReport {
    pub name: String,
    /// The method's output column name, which tells apart methods whose
    /// `name` is the same (a parameter sweep, say).
    pub colname: String,
    pub ntrials: usize,
    pub ntrials_subopt: usize,
    pub mean_regret: Variance,
    pub mean_subopt_regret: Variance,
    /// Regret under each `committee_welfare` function, by column name. Empty
    /// for single-winner methods and when no welfare is configured.
    pub welfare_regret: Vec<(String, Variance)>,
}

impl SendableMethodReport {
    pub fn combine(&mut self, other: &Self) {
        assert!(self.name == other.name && self.colname == other.colname);
        self.ntrials += other.ntrials;
        self.ntrials_subopt += other.ntrials_subopt;
        self.mean_regret.merge(&other.mean_regret);
        self.mean_subopt_regret.merge(&other.mean_subopt_regret);
        for ((name, stats), (other_name, other_stats)) in
            self.welfare_regret.iter_mut().zip(&other.welfare_regret)
        {
            assert_eq!(name, other_name);
            stats.merge(other_stats);
        }
    }

    pub fn report(&self) {
        let frac_suboptimal = self.ntrials_subopt as f64 / self.ntrials as f64;
        println!(
            "Method {} [{}]: Avg Regret: {}, σ: {}, Frac suboptimal winner: {}, avg subopt regret: {}, {} elections",
            self.name,
            self.colname,
            self.mean_regret.mean(),
            self.mean_regret.sample_variance().sqrt(),
            frac_suboptimal,
            self.mean_subopt_regret.mean(),
            self.ntrials,
        );
        for (name, stats) in &self.welfare_regret {
            println!(
                "    {name} welfare regret: {}, σ: {}",
                stats.mean(),
                stats.sample_variance().sqrt()
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    /// A report on trials with these regrets, as one worker would send it.
    fn report(regrets: &[f64]) -> SendableMethodReport {
        let stats = |values: &mut dyn Iterator<Item = f64>| {
            let mut v = Variance::new();
            values.for_each(|x| v.add(x));
            v
        };
        let all = stats(&mut regrets.iter().copied());
        SendableMethodReport {
            name: "method".to_string(),
            colname: "col".to_string(),
            ntrials: regrets.len(),
            ntrials_subopt: regrets.iter().filter(|&&r| r > 0.0).count(),
            mean_regret: all.clone(),
            mean_subopt_regret: stats(&mut regrets.iter().copied().filter(|&r| r > 0.0)),
            welfare_regret: vec![("pav".to_string(), all)],
        }
    }

    fn assert_same_stats(got: &Variance, want: &Variance) {
        assert_eq!(got.len(), want.len());
        assert_abs_diff_eq!(got.mean(), want.mean(), epsilon = 1e-12);
        assert_abs_diff_eq!(
            got.sample_variance(),
            want.sample_variance(),
            epsilon = 1e-12
        );
    }

    /// Combining the reports of separate batches gives the statistics of all
    /// their trials at once, which is how the worker threads' results add up.
    #[test]
    fn combining_reports_matches_one_report_over_every_trial() {
        let all = [0.0, 0.3, 1.2, 0.0, 0.7, 2.5, 0.1, 0.0, 0.9];
        let whole = report(&all);
        let mut combined = report(&all[..2]);
        for batch in [&all[2..6], &all[6..]] {
            combined.combine(&report(batch));
        }
        assert_eq!(combined.ntrials, whole.ntrials);
        assert_eq!(combined.ntrials_subopt, whole.ntrials_subopt);
        assert_same_stats(&combined.mean_regret, &whole.mean_regret);
        assert_same_stats(&combined.mean_subopt_regret, &whole.mean_subopt_regret);
        assert_same_stats(&combined.welfare_regret[0].1, &whole.welfare_regret[0].1);
    }

    #[test]
    fn combining_with_an_empty_report_changes_nothing() {
        let regrets = [0.4, 0.0, 1.5];
        let mut combined = report(&regrets);
        combined.combine(&report(&[]));
        assert_same_stats(&combined.mean_regret, &report(&regrets).mean_regret);
    }

    /// With fewer than two samples there's no standard deviation, and with
    /// none no mean: the summaries print NaN rather than a misleading 0.
    #[test]
    fn too_few_samples_give_nan() {
        let one = report(&[0.5]);
        assert_eq!(one.mean_regret.mean(), 0.5);
        assert!(one.mean_regret.sample_variance().is_nan());
        let none = report(&[0.0]); // optimal, so no suboptimal regrets at all
        assert!(none.mean_subopt_regret.mean().is_nan());
    }
}
