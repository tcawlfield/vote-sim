// © Copyright 2026 Topher Cawlfield
// SPDX-License-Identifier: Apache-2.0

//! Yee maps: who would win if one thing in the scene moved to each point of
//! the issue space, everything else staying put.
//!
//! A map is a lattice of points over [-1, 1]². It's filled coarse to fine: a
//! coarse lattice first, then at each finer spacing only the points whose
//! surrounding coarser corners disagree get an election of their own; the
//! rest take the corners' shared winner. A small island wholly inside one
//! coarse cell can be missed. [`YeeMap::refine`] holds as many elections as
//! its caller allows and picks up where it left off, so the GUI can spread a
//! map over several frames.

use crate::scene::Scene;

/// Points per side. `SIDE - 1` must be a multiple of [`COARSE`].
pub const SIDE: usize = 257;
/// The spacing, in lattice steps, of the first and coarsest pass. Passes
/// halve it down to 1, so it must be a power of 2.
const COARSE: usize = 16;
const _: () = assert!((SIDE - 1).is_multiple_of(COARSE) && COARSE.is_power_of_two());

/// What a Yee map moves around.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum YeeTarget {
    /// A faction's voter center (its voters move with it).
    Voters(usize),
    /// A candidate.
    Candidate(usize),
}

impl YeeTarget {
    /// Everything there is to move: the centers of the factions that have
    /// voters, then the candidates.
    pub fn choices(scene: &Scene) -> Vec<YeeTarget> {
        let factions = scene.factions.iter().enumerate();
        let voters = factions
            .filter(|(_, faction)| faction.popularity > 0.0)
            .map(|(ifac, _)| YeeTarget::Voters(ifac));
        let candidates = (0..scene.factions.len()).map(YeeTarget::Candidate);
        voters.chain(candidates).collect()
    }
}

/// The winner at each point of the lattice, filled in coarse to fine.
#[derive(Debug, Clone)]
pub struct YeeMap {
    scene: Scene,
    target: YeeTarget,
    /// By row (top, y = 1, first), then column (left, x = -1, first).
    winners: Vec<Option<usize>>,
    /// The spacing of the pass under way; 0 once done.
    spacing: usize,
    /// The next point the pass will look at.
    next: usize,
    elections: usize,
}

impl YeeMap {
    /// An empty map of `scene` moving `target`. The scene must be able to
    /// hold an election ([`Scene::can_run`]).
    pub fn new(scene: &Scene, target: YeeTarget) -> YeeMap {
        YeeMap {
            scene: scene.clone(),
            target,
            winners: vec![None; SIDE * SIDE],
            spacing: COARSE,
            next: 0,
            elections: 0,
        }
    }

    /// Whether this is the map of `scene` moving `target`.
    pub fn is_of(&self, scene: &Scene, target: YeeTarget) -> bool {
        self.target == target && &self.scene == scene
    }

    pub fn is_done(&self) -> bool {
        self.spacing == 0
    }

    /// Whether every point has a winner to show: the first pass is done.
    pub fn is_covered(&self) -> bool {
        self.spacing < COARSE
    }

    /// How many elections the map has held so far.
    pub fn elections(&self) -> usize {
        self.elections
    }

    /// Fill in more of the map. After each election, `more` says whether to
    /// hold another. Returns whether anything changed.
    pub fn refine(&mut self, mut more: impl FnMut() -> bool) -> bool {
        let mut changed = false;
        while self.spacing > 0 {
            while self.next < SIDE * SIDE {
                let ipoint = self.next;
                self.next += 1;
                let (col, row) = (ipoint % SIDE, ipoint / SIDE);
                if !self.in_pass(col, row) {
                    continue;
                }
                changed = true;
                let winner = match self.corners_agree(col, row) {
                    Some(winner) => winner,
                    None => {
                        let winner = self.hold_election(col, row);
                        self.winners[ipoint] = Some(winner);
                        if !more() {
                            return true;
                        }
                        continue;
                    }
                };
                self.winners[ipoint] = Some(winner);
            }
            self.spacing /= 2;
            self.next = 0;
        }
        changed
    }

    /// The winner to show at a lattice point: its own, or until it has one,
    /// that of the corner of the coarser cell it's in. `None` until the
    /// first pass reaches it.
    pub fn winner_at(&self, col: usize, row: usize) -> Option<usize> {
        let own = self.winners[row * SIDE + col];
        if own.is_some() || self.spacing == COARSE || self.is_done() {
            return own;
        }
        let cell = 2 * self.spacing;
        self.winners[(row - row % cell) * SIDE + (col - col % cell)]
    }

    /// Where a lattice point is in the issue space.
    pub fn position(col: usize, row: usize) -> [f64; 2] {
        let step = 2.0 / (SIDE - 1) as f64;
        [-1.0 + col as f64 * step, 1.0 - row as f64 * step]
    }

    /// Whether the pass under way fills this point: it's on the pass's
    /// lattice and not on a coarser one already filled.
    fn in_pass(&self, col: usize, row: usize) -> bool {
        let s = self.spacing;
        let on_lattice = col.is_multiple_of(s) && row.is_multiple_of(s);
        let on_coarser = col.is_multiple_of(2 * s) && row.is_multiple_of(2 * s);
        on_lattice && (s == COARSE || !on_coarser)
    }

    /// The winner at all four corners of the coarser cell around a point,
    /// if they agree. The first pass has no coarser cells.
    fn corners_agree(&self, col: usize, row: usize) -> Option<usize> {
        if self.spacing == COARSE {
            return None;
        }
        let cell = 2 * self.spacing;
        let (col0, row0) = (col - col % cell, row - row % cell);
        let (col1, row1) = ((col0 + cell).min(SIDE - 1), (row0 + cell).min(SIDE - 1));
        let corners = [(col0, row0), (col1, row0), (col0, row1), (col1, row1)]
            .map(|(c, r)| self.winners[r * SIDE + c].expect("coarser passes are done"));
        corners
            .iter()
            .all(|&w| w == corners[0])
            .then_some(corners[0])
    }

    fn hold_election(&mut self, col: usize, row: usize) -> usize {
        self.elections += 1;
        let pos = YeeMap::position(col, row);
        let mut scene = self.scene.clone();
        match self.target {
            YeeTarget::Voters(ifac) => scene.factions[ifac].voter_center = pos,
            YeeTarget::Candidate(ifac) => scene.factions[ifac].candidate = pos,
        }
        scene.winner()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::{Faction, MethodChoice};

    /// A classic Yee setup: two candidates on the x axis, and one faction of
    /// voters all at its center. Wherever the voters go, the nearer
    /// candidate wins.
    fn two_candidates(method: MethodChoice) -> Scene {
        let faction = |x: f64, popularity| Faction {
            candidate: [x, 0.0],
            voter_center: [x, 0.0],
            popularity,
        };
        Scene {
            factions: vec![faction(-0.5, 1.0), faction(0.5, 0.0)],
            nvtr: 9,
            voter_spread: 0.0,
            symmetric_voters: false,
            method,
            ..Scene::default()
        }
    }

    #[test]
    fn only_factions_with_voters_can_be_moved() {
        assert_eq!(
            YeeTarget::choices(&two_candidates(MethodChoice::Plurality)),
            [
                YeeTarget::Voters(0),
                YeeTarget::Candidate(0),
                YeeTarget::Candidate(1)
            ]
        );
    }

    fn finish(map: &mut YeeMap) {
        map.refine(|| true);
        assert!(map.is_done());
    }

    #[test]
    fn voters_elect_the_nearer_candidate_everywhere() {
        for method in MethodChoice::ALL {
            let mut map = YeeMap::new(&two_candidates(method), YeeTarget::Voters(0));
            finish(&mut map);
            for row in 0..SIDE {
                for col in 0..SIDE {
                    let x = YeeMap::position(col, row)[0];
                    let expected = match x {
                        x if x < 0.0 => Some(0),
                        x if x > 0.0 => Some(1),
                        _ => continue, // equidistant: a tie
                    };
                    assert_eq!(
                        map.winner_at(col, row),
                        expected,
                        "{method:?} at {col}, {row}"
                    );
                }
            }
            // Only the points near the boundary needed elections of their own.
            assert!(map.elections() < SIDE * SIDE / 10, "{}", map.elections());
        }
    }

    /// Moving a candidate instead: B wins wherever it's nearer the voters,
    /// who sit at A's spot, than A is.
    #[test]
    fn a_candidate_wins_wherever_it_is_nearer_the_voters() {
        let mut scene = two_candidates(MethodChoice::Plurality);
        scene.factions[0].voter_center = [-0.5, 0.0];
        scene.factions[0].candidate = [0.0, 0.0];
        let mut map = YeeMap::new(&scene, YeeTarget::Candidate(1));
        finish(&mut map);
        let (col, row) = (SIDE / 4, SIDE / 2); // x = -0.5, on the voters
        assert_eq!(YeeMap::position(col, row), [-0.5, 0.0]);
        assert_eq!(map.winner_at(col, row), Some(1));
        assert_eq!(map.winner_at(SIDE - 1, 0), Some(0)); // far corner
    }

    /// `refine` stops when told and resumes where it left off, showing the
    /// coarser pass's winners until then.
    #[test]
    fn refine_resumes_where_it_stopped() {
        let scene = two_candidates(MethodChoice::Plurality);
        let mut map = YeeMap::new(&scene, YeeTarget::Voters(0));
        assert!(map.refine(|| false));
        assert_eq!(map.elections(), 1);
        assert!(!map.is_covered());
        assert_eq!(map.winner_at(0, 0), Some(0));
        assert_eq!(map.winner_at(SIDE - 1, 0), None, "not reached yet");

        // The rest of the first pass, and one more election.
        let first_pass = ((SIDE - 1) / COARSE + 1).pow(2);
        let mut budget = first_pass + 1;
        map.refine(|| {
            budget -= 1;
            budget > 1
        });
        assert_eq!(map.elections(), first_pass + 1);
        assert!(map.is_covered());
        // The second pass has started; its points show their cell's corner.
        assert_eq!(map.winner_at(SIDE - 2, 1), Some(1));

        let mut whole = YeeMap::new(&scene, YeeTarget::Voters(0));
        finish(&mut map);
        finish(&mut whole);
        assert_eq!(map.winners, whole.winners);
        assert!(!map.refine(|| true), "nothing left to do");
    }
}
