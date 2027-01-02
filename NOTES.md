# Project notes

## To-Do

* Voting educational GUI
  * Add VSE and a bar: horizontal line from worst to best, tick marks at each end, tick mark at the average, and a yellow, thicker tick for the current winner.
    * Add "Show VSE" button
    * Reality check: Do I really want this layer of complexity?
  * Strategic methods (but fix Borda to invert the total order beyond favorite): Range,
    Approval, Plurality, Borda
  * Add Explain Method button for longer method text. About a paragraph.
  * Add a How to use this button (another popup) -- Explain dragging
  * Allow click wherever we activate on hover for mobile

* Strategic voting improvements
  * Use the full ranking for strategies. Fix Borda's strategy issue with rank_top_n at the same time.
  * Allow a fraction of the population to be strategic.
  * Allow a political faction to be more strategic than another.
    * Under different methods, how much are strategic voters wrongly rewarded?
    * Should Electorate and Irrational collaborate on their factions? These
      are fairly different in how they handle factions. Specifically, irrational
      currently does not have user-defined popularities.
    * Another electorate concept is a spring model of cluster centers, as well as
      max-radius (uniform within a radius) faction issue-space distributions such
      that all candidates within a faction will be the closest to that faction's mean
      position.
* Add a Virtues consideration.
  * Intent is to uncork the idea of perceived versus actual utility.
    (Normally this distinction is understood to be beyond the scope of voting.)
    Do different voting methods differ in terms of realizing collective intelligence
    or collective stupidity?
  * Each voter or maybe voter faction has a vector of weights for how each virtue
    affects their perceived utility. Maybe there needs to be weights for "true"
    utility? IDK. Can voter-utility weights go negative? Maybe so but averages
    across all voters must be positive if there's to be any hope of collective
    intelligence. Or maybe that virtue is really a curse, therefore a negative
    true-utility weight.
* Multi-winner methods:
  * Iterative reweighted range voting ---- loop through winners, removing them
    and adding another in their place. Keep cycling through winners until either
    the winner list becomes stable (needs better definition) or a maximum cycle
    count is reached. Research prior art here, and consider repeating stability
    patterns.
* Explicit (conditional) output of the voter-candidate utility matrix and actual
  ballots. This may help to generate examples of intriguing elections.
  * Follow-up, compact ballot info to report counts of unique ballots. That would
    break any correspondence with the utility matrix. Yep nope. Handle this at
    the analysis stage instead.

## Coverage

```bash
cargo watch -d 2 -x 'llvm-cov nextest --lcov --output-path=./target/lcov.info' -x 'llvm-cov report'
```
