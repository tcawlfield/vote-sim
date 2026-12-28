# Educational GUI

Status: in progress. Steps 1–6 done.

## Goals

Two mostly separate goals:

1. **How voting methods work.** Candidates and voters are dots in a 2-D issue
   space (the `Electorate` consideration, like a political compass). A ballot
   table sits beside the space; hovering a voter highlights and scrolls to their
   ballot. A panel shows how the method turns ballots into a winner. Users drag
   candidates and voter factions around and watch the ballots and winner change.
   Yee diagrams extend this: pick a faction or a candidate and color the space
   behind the dots by who would win if that thing moved there.
2. **How the simulation works.** Show the (perceived) utility matrix with the
   hovered voter's row and the candidates' columns highlighted, and how each row
   becomes a ballot.

Single-winner only, to start.

Prior art: Nicky Case's "To Build a Better Ballot" (2-D drag, ballots, tallies);
Ka-Ping Yee's diagrams. This app adds more methods, real utilities, Yee regions
per method, and the "behind the scenes" view.

## Decisions

- **egui/eframe compiled to WASM, served as a static page.** mcelect runs in the
  page directly; immediate mode suits "recompute on every drag". Costs: a few MB
  download, canvas text, weak accessibility, awkward long prose. If this grows
  into an essay with interactive figures, an HTML/JS page with mcelect as its
  WASM engine is the fallback; the library work below serves either.
- **A crate in this workspace** (`crates/mcelect-gui`), outside
  `default-members` like `mcelect-py`, so the library and its first GUI
  consumer change in the same PRs and plain `cargo test` stays fast. Move it
  to its own repo only if mcelect gets a stable published API or the GUI gets
  its own contributors or releases.
- **mcelect's `batch` feature** (default on) holds the threaded runner and
  Arrow/Parquet output. The GUI depends on mcelect with
  `default-features = false`.
- Scenario state in the URL fragment, so a link reproduces a setup.
- **The GUI's scene is an `Electorate`** with as many factions as
  candidates: each faction pairs one candidate (`candidate_center`,
  `candidate_spread` 0) with a voter cloud (`voter_center`, `voter_spread`,
  `popularity`, possibly 0). Dragging a candidate edits its
  `candidate_center`; dragging a cloud edits `voter_center`; the seed stays
  put. Candidates are dealt to factions from a random start, so the GUI maps
  candidate to faction (and so to color) with `candidate_factions()`.
- **A classic Yee diagram** has one faction with nonzero popularity, and
  scans that faction's `voter_center` with its `candidate_center` held
  fixed.
- **At most 200 voters** (60 to start, on a logarithmic slider), so each
  still has a visible dot and a row in the ballot table, and a Yee map stays
  live while dragging.
- **Voter factions look nothing like candidates.** Candidates are colored
  letters; factions are gray symbols (dot, triangle, square, diamond, star,
  x). A faction's voters have no tie to the candidate it's paired with in the
  `Electorate`, so nothing should suggest one. Every faction brings a
  candidate, so there can't be more factions than candidates. Only the first
  faction starts with voters, as in a classic Yee diagram; one with no
  popularity has no center on the canvas and isn't in the Yee map menu. The
  symbols are drawn (`symbols.rs`): egui's fonts have them only between them,
  at different sizes.

## Steps

1. [x] Build mcelect for `wasm32-unknown-unknown`: `batch` feature gating
   `run`, `run_multi`, `runner`, `method_tracker`, `cov_matrix` and
   `out_types::arrow`; `rand` without `thread_rng` (no getrandom) outside
   `batch`. CI job `wasm` checks it.
2. [x] Fixed-layout elections, through `Electorate` itself rather than a new
   API. A seeded `Sim::election` draws the same offsets each time, so moving
   a center only translates its dots (tested). `ElectorateSim` now reports
   `voter_positions`, `voter_factions`, `candidate_positions` and
   `candidate_factions`. New option `symmetric_voters` draws voters in
   mirrored pairs, so each faction's voters average exactly to its center.
3. [x] Bare eframe app, `crates/mcelect-gui`: draggable candidates and voter
   centers, Plurality and Approval, per-faction popularity, a ballot table
   with hover-to-highlight both ways, the winner and scores. The table shows
   each voter's preference order (`Sim::ranks`); method-specific ballots
   (which candidates a voter approves) wait for step 4, so the GUI never
   re-implements a method. Web build via trunk (`index.html`). Renders with
   glow, not eframe's default wgpu: on the web wgpu needs WebGL2, which
   Chrome on Linux often withholds, while glow falls back to WebGL1. Release
   `.wasm` 4.4 MB, 1.8 MB gzipped, before any size tuning. Without WebGL the
   page says why instead of staying blank.
4. `MethodSim::explain`: an election as `elect` holds it, plus what `elect`
   doesn't keep, as an `Explanation` (`methods/explain.rs`). `elect` is
   unchanged, so the batch path costs nothing; `explain` calls it first, so
   the two can't disagree. Each method's ballot-filling moved into a function
   both call. A property test over `every_method()` checks the standings
   match and the totals add up the ballots. The GUI shows one row per ballot
   and the counts in collapsible sections below the table (which needs only
   about three rows: the scroll-to-voter does the rest).
   - [x] 4a. `Ballots` (Ranked; Marks for Plurality, Approval and Multivote;
     Scores for Range and Borda) and `totals`, for Plurality, Approval/Range,
     Borda and Multivote. A default `explain` (preference order only) covers
     the rest for now. GUI: per-candidate ballot columns (Plurality's dot and
     Approval's check are painted; egui's fonts lack the glyphs), a totals
     footer under them with the winner highlighted.
   - [x] 4b. Elimination rounds for IRV and BTR-IRV (`Explanation::rounds`):
     per round, the tallies (blank once out), whom each ballot counts for
     (outlined on hover), the eliminated, and BTR-IRV's bottom two, the one
     kept first. `explain` recounts each round from `elect`'s elimination
     order, with the same `favorites_remaining` that `elect` counts with;
     BTR-IRV's `elect` records the bottom two. GUI: a collapsible rounds
     table in a bottom panel, so the ballot table takes the height left.
     The right panel is 380 px wide by default, to fit six candidates.
   - [x] 4c. `Explanation::pairwise` (voters preferring row to column) for
     STAR, Minimax, Ranked Pairs and BTR-IRV, and `Explanation::locks`,
     Ranked Pairs' lock list from its first-place pass (`find_winner`
     records it). `Ballots::prefers` tells the GUI which cells the hovered
     ballot adds to. STAR and Range now share `fill_scored_ballot`. Every
     method implements `explain`; the default is gone. GUI: a "Head to
     head" table (STAR's runoff in gold and silver; Minimax's rows by worst
     margin, a Worst column, and each row's worst cells marked) and the lock
     list, below the ballots in a scroll area capped at 55% of the height.
   - [x] Ranked Pairs' lock test is now the textbook one: a pair is locked
     in unless it would close a cycle (its loser already beats its winner
     through locked pairs), and tied pairs are never locked. A tie for first
     among several unbeaten candidates goes to `tie_rng`, as in the tally
     methods; lower places go in candidate order. Before, a pair
     stayed locked whenever someone was still unbeaten, which let cycles form
     below the leader and elected a different winner in about 2% of random
     elections. Checked against an independent implementation on 40,000
     random elections.
   - [x] A digraph for Ranked Pairs, beside its lock list, without a layout
     algorithm: candidates in a column in finishing order, locked pairs as
     solid arrows on the right, skipped ones dashed on the left. Locked pairs
     all point down and skipped cycles back up (tested in `scene.rs`); ties
     have no arrowhead.
   - What the hovered voter's ballot looks like on the canvas. Rings are
     beneath the dots.
     - [x] Ranked methods and Borda: a ring through each candidate, in its
       color, so the innermost is the first choice. Multivote: a line per
       vote, side by side. Neither needs anything new from mcelect.
     - [x] `Explanation::thresholds` for Range (so Approval) and STAR: per
       voter, the lowest utility that earns each score above 0. In utilities,
       not distances, so mcelect needn't know about the canvas. A property
       test: the thresholds reproduce every ballot, honest or strategic.
     - [x] Those thresholds as thin gray rings between candidates, one for
       Approval and five for 0-5 Range and STAR.
5. [x] Yee regions for a selected faction or candidate (`yee.rs`): the
   "Yee map" menu picks a faction's voter center or a candidate, and each
   point of a 257 × 257 lattice is colored by who would win if it moved
   there, the seed and everything else staying put. Coarse to fine: a
   17 × 17 pass, then at each finer spacing only points whose coarser corners
   disagree get an election (an island inside one coarse cell can be
   missed). That's about 2,000 elections instead of 66,049: natively 12-18 ms
   at 60 voters and 29-47 ms at 200, so no web worker. `YeeMap::refine` runs
   for up to 12 ms a frame and resumes in the next. The map is live: any
   change to the scene, even mid-drag, restarts it, and the old picture stays
   until the new first pass is done (at most 7 ms at 200 voters). Drawn as
   a texture behind the dots; four arrowheads, like a "move" cursor, mark
   what the map moves.
6. "Behind the scenes" view: how the simulation gets from the issue space to
   the ballots.
   - [x] 6a. The utility matrix (`Outcome::utilities`), in a floating window
     that a checkbox opens; once the idea is clear there's little to study in
     it, so it gets no room in the layout. A row per voter, each cell tinted
     by where it falls in that voter's range. Hovering a voter on the canvas,
     in the ballots or in the matrix highlights them in all three, and while
     the window is open the canvas draws the voter's line to every candidate,
     labeled with the utility.
   - 6b, noise (`Irrational`) and other considerations, is out of scope. The
     app is about how voting methods work, and it relies on a ballot
     following from distances in the issue space: with noise, the rings
     around a voter would be wrong and the Yee maps harder to read. How
     mcelect builds an electorate suits a notebook or an article better.
     `QGaussian2` is left out too: it changes no honest ranking, only scores
     and how votes are split.

## Open questions

- **Yee diagram cost** (settled in step 5): coarse to fine over a few
  frames is fast enough; a web worker isn't needed. WASM threads would need
  COOP/COEP headers, which GitHub Pages can't set.
- **Ties** are settled by `tie_rng`, seeded from the column name, so redraws
  are stable; tie regions may look speckled. Explain in a tooltip?
- **Strategic methods** need a poll: run the honest pre-poll on the same
  layout, as the runner does.
- **Layout**: controls on the left, the space in the middle, ballots above the
  explanation on the right. Plan for at least 900 px of height. A phone in
  landscape might want three columns: space, ballots, explanation.
- Should the GUI ever run many trials (VSE for a configuration)? That would
  mean exposing `TrialRunner` outside `batch`.
