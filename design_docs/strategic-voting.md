# Strategic voting

Status: in progress. Step 1 done.

## Goals

Questions the simulation should be able to answer:

1. **Share.** What does regret (or VSE) look like as a function of the fraction
   of voters who are strategic, method by method?
2. **Reward.** What does a faction gain by being strategic, and what does that
   cost everyone else? What if the others answer in kind?
3. **Tactics.** Which simple tactics work in which methods, and which backfire?
4. **Honest variety.** Honest voters can fill in a scored ballot in many ways.
   Does approval voting get better when voters differ in how generous they are?
5. **Learned tactics.** Can a faction do better by choosing its tactic from
   what the poll says?

Not a goal: finding the best possible ballot for a faction. At least one other
simulator does that already.

## Where things stood

Strategic voters knew only the winner and runner-up of the method's honest
poll, and a method was all honest or all strategic. `Standings` has the whole
finishing order, but no strategy read past second place. `strat = "Strategic"`
on `RP` and `RRV` was accepted and ignored: honest results under an `rp_s` or
`rrv_*_s` column.

## Decisions

- **A strategy is a *who* and a *how*.**
  - *Who* votes strategically belongs to the electorate and means the same for
    every method. It's what `strat` says: `"Honest"`, `"Strategic"` (everyone),
    and, new, `{ Share = 0.3 }` or `{ ByFaction = [1.0, 0.0] }`.
  - *How* belongs to the ballot, so it stays a parameter of the method:
    `tactic`. With one enum per kind of ballot (mark one, scored, ranked), a
    method can only be given tactics that fit it.

  ```toml
  [[methods]]
  Borda = { strat = "Strategic" }          # everyone, today's tactic

  [[methods]]
  [methods.Borda]
  strat = { ByFaction = [1.0, 0.0] }
  tactic = "Bury"                          # spelling to be settled in step 3
  colname = "borda_bury_A"
  ```

  A separate table of voter models, crossed with the methods, was the
  alternative. It would break every config, and has no natural place for
  tactics that suit only some ballots. A sweep is a loop in Python.
- **Plain `"Strategic"` keeps its present tactic**, even for Borda, where it's
  weak. New tactics are opt-in, so old configs give the results they always did.
- **Choosing the strategic voters takes no random numbers.** Within a faction,
  voters are interchangeable, so each gets a fixed place in line,
  `(position in faction + 0.5) / faction size`, and is strategic when the share
  is greater. So shares are as exact as head counts allow, a larger share
  includes everyone in a smaller one (smoother curves), every method faces the
  same strategic voters, and the elections themselves don't change. The place
  in line lives on `Sim`, so `MethodSim::elect` keeps its signature.
- **Factions belong to `Sim`**: the `Electorate`'s if there is one, else the
  first `Irrational`'s camps, else everyone in one faction.
- **mcelect reports utilities; analysis does the measuring.** All the methods
  in a run face the same elections, so an honest and a strategic entry are
  already a paired experiment.

## Measuring the reward

`faction_utility[f][c]` is faction `f`'s mean utility for candidate `c`, in the
same increasing-regret order as `cand_regret`. A method's `winner` is an index
into that order, so for an honest entry electing `h` and a strategic one
electing `s`, in the same trial:

    gain[f] = (faction_utility[f][s] - faction_utility[f][h]) / (best - average)

where `best` and `average` are over the candidates' mean utilities for the whole
electorate: the scale that regret uses. Weighted by faction size, the gains add
up to `regret[h] - regret[s]`. So a tactic that gains for its faction but not
overall shows directly as a transfer from the others.

Beware of the scale: when opposed factions nearly cancel, `best - average` is
small and the gains are large (several units on average in
`spoilers_with_electorate.toml`), so a few close elections can dominate a mean.
Dividing by the spread of the faction's own utilities is steadier, but those
gains no longer add up to the change in regret.

For retaliation, four entries per method make a 2 x 2 table: the faction honest
or strategic, against the others honest or strategic.

## Steps

1. [x] Factions on `Sim` and the `faction_utility` column, left out when voters
   are undivided. No election changes.
2. [ ] Who: `Share` and `ByFaction` for Plurality, Range/Approval, STAR, Borda
   and Multivote, with their present tactics. Validate that shares are in
   [0, 1], with one per faction. Each entry in a sweep needs a `colname`, since
   default names leave out floating-point parameters. Reject strategic `RP` and
   `RRV` until they have a tactic. An example sweep in `configs/`. Answers goals
   1 and 2.
3. [ ] Tactics from the full standings.
   - Plurality and Multivote: `hopefuls = k`, the top `k` of the poll (2 by
     default), among which voters pick their favorite.
   - Scored ballots: Laslier's leader rule. Approve everyone you prefer to the
     poll's leader, and the leader too if you prefer them to the runner-up.
   - Borda: `Bury`. A champion first, then everyone else in reverse poll order.
     The champion is the voter's favorite (uncompromising) or their favorite
     front-runner (compromising on top, burying below). Strategic `rank_top_n`
     is settled at the same time.
4. [ ] Ranked methods. IRV, BTR-IRV, Minimax and Ranked Pairs read honest
   rankings and margins straight from `Sim`; give them rankings as voted.
   Borda's tactics then apply to all of them, along with `Compromise`: raise
   the favorite front-runner to first and change nothing else, the classic IRV
   tactic. Answers goal 3.
5. [ ] Honest variety. A `generosity` curve on each voter's normalized utilities
   for scored ballots, with a spread across voters, drawn from a private seeded
   RNG like `tie_rng`. Doesn't depend on steps 2-4.

   A prediction to test: varied approval thresholds work like dithering. Totals
   come closer to Range's on average, with more noise. So variety should help
   when there are many voters and hurt when there are few: sweep the spread
   against `voters`. Answers goal 4.
6. [ ] Learned tactics, in Python. With every tactic listed as a method entry,
   each trial records how *all* of them turned out for the faction, so a random
   forest can learn which to choose, and be scored on fresh trials, with no
   machine learning in Rust. Its inputs should be what a faction could know: the
   poll's standings and scores, its own utilities, its size. Regrets and
   covariance are hidden from real voters; using them shows at most what perfect
   information would be worth. Needs full standings in the output, as an option.
   Answers goal 5.

## Open questions

- **Should camps follow factions?** `Electorate` and `Irrational` still divide
  voters separately. An `Irrational` could take its camps from the
  `Electorate`'s factions, giving each faction shared tastes beyond its
  position.
- **How good is the poll?** It's now a perfect count of everyone's honest
  ballot, which flatters every tactic. A poll of a sample would show which
  tactics are fragile.
- **More than one poll?** Voters could react to a poll that already includes
  strategic voters, and so on. Does it settle?
- **Different tactics per faction?** `ByFaction` could take a tactic along with
  each share.
- **Hopefuls by score** ("within 20% of the leader") rather than by place.
  Scores aren't comparable between methods, or for IRV and STAR even within one
  set of standings.
- **Ties** are settled by a coin seeded from the column name, so two entries
  that fill in identical ballots can still differ in a tied election. Does it
  add noticeable noise with few voters?
- **Strategic methods in the GUI** (see `educational-gui.md`).
