# Camber 1.0 run record

Written and committed before the test was scored.

| Field | Value |
| --- | --- |
| User and job | A person who builds a wing, a hydrofoil or a rudder and needs a section for known speeds, lift and drag limits. Today they try sections by hand in XFLR5 or XFoil. |
| Tool | A stored table of NeuralFoil polars for 2,127 published sections picks 5 starts. The exact checker tests them. If none passes, a local search changes them. No trained network of our own. |
| Checker | NeuralFoil 0.3.2 "large", AeroSandbox 4.2.9, pinned. |
| Frozen test | `benchmark/goals-v4.json`, seed 20270115, SHA-256 `2e5d5d25124f06c4fc8ccf0348885cf4107bce8bee8f71b9d39f9d3a8645082c`. 120 normal air, 120 hard air, 120 water, 40 impossible. |
| Limit | 2,180 checker calls per goal, for every method. |
| Hardware | Apple M4, 16 GB, one process. |

## Claim (approved 2026-12-30)

> Give Camber a foil goal, and it returns a section file checked by NeuralFoil. On 360 new goals that have a known
> solution, it solves at least 95%, with a median time below 0.1 seconds on an Apple M4. It uses a stored airfoil table
> and an optimizer. In our tests, this was faster than our trained model and solved slightly more goals.

## Pass bar

1. The mean over 3 search seeds is at least 95.0% of the 360 feasible goals.
2. The median time per goal, from goal to section file, is below 100 ms. Loading Python and the table is not included.
3. The last sentence of the claim is checked here too. If this test does not support a part of it, that part is changed to what
   was measured, and the change is shown.

If 1 or 2 fails, the claim fails and is reported as a failure. The test is scored once.

## Changes made before the lock

- Earlier test sets took some goals directly from published sections, which the table holds. In this set every known solution
  is a changed or optimized shape, at least 0.2% of the chord away from every published section.
- The method `camber_hidden` also hides the source section and everything near it.
- The search was chosen on 90 practice goals (`benchmark/goals-dev.json`). The first version solved 96.7%, and on the
  33 goals that needed a long search the chosen version solved 65 of 66 runs against 61.

## Known limits of the test

- We made the goals. They are not requests from real users.
- Every feasible goal has a known solution. A real request can be impossible, and then the tool returns its closest section.
- The trained model saw many of the source sections in training. This can only help the model.

## Result (scored once, 2026-12-30)

**The claim passes bars 1 and 2. The last sentence needed a correction.** Raw rows: `benchmark/results/`.

| Method | Solved | Normal air | Hard air | Water | Solved in 5 calls | Mean calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `camber` | 99.3 ± 0.2% | 100.0 ± 0.0% | 99.7 ± 0.5% | 98.1 ± 0.5% | 61.7 ± 0.0% | 82 |
| `camber_hidden` | 99.2 ± 0.3% | 100.0 ± 0.0% | 99.7 ± 0.5% | 97.8 ± 1.0% | 61.1 ± 0.0% | 86 |
| `random` | 98.2 ± 0.6% | 100.0 ± 0.0% | 99.4 ± 1.0% | 95.3 ± 1.0% | 15.4 ± 0.4% | 247 |
| `optimizer` | 93.2 ± 0.8% | 99.7 ± 0.5% | 95.3 ± 0.5% | 84.7 ± 2.5% | 18.2 ± 1.3% | 329 |
| `model` | 99.8 ± 0.2% | 100.0 ± 0.0% | 99.7 ± 0.5% | 99.7 ± 0.5% | 52.4 ± 1.3% | 105 |

Impossible goals that the tool claims to solve: 0 of 40.
Answers of the tool that are a published section with no change: 62%.

| One goal at a time | Median | Mean | 95th percentile | Longest |
| --- | ---: | ---: | ---: | ---: |
| The tool | 19 ms | 732 ms | 2442 ms | 23.0 s |
| Trained model | 137 ms | 936 ms | 4842 ms | 12.1 s |

| Bar | Needed | Measured | |
| --- | ---: | ---: | --- |
| Solved, mean of 3 seeds | 95.0% | 99.3% (357, 357 and 358 of 360) | Pass |
| Median time | below 100 ms | 19 ms | Pass |

### Corrected claim

> Give Camber a foil goal, and it returns a section file checked by NeuralFoil. On 360 new goals that have a known
> solution, it solves 99.3%, with a median time of 19 ms on an Apple M4. It uses a stored airfoil table and an
> optimizer. In our tests it was faster than our trained model, and the two solved about the same number of goals.

The approved claim said that the tool "solved slightly more goals" than the trained model. That came from an earlier test with a limit
of 500 calls. Here the model solved 99.8% and the tool 99.3%. The gap is -0.6 points, and a 95% bootstrap interval over goals
is -1.4 to +0.1, so this test shows no clear difference.

### What must be said with the claim

- **The median hides slow cases.** 66% of the goals took less than 100 ms and 84% less than 1 s. The mean was 0.7 s, the longest 23 s.
  An impossible goal always uses the whole limit, so it is as slow as the slowest cases.
- **A second simulation is stricter.** In XFoil 6.99, 90 of 120 passing sections meet every limit, and 118 of 120 are close. Most misses
  are drag. Hard air is the weakest: 24 of 40.
- **The starts matter less than the search.** Five random published sections with the same search solve 98.2%. The table
  makes it quicker (82 calls against 247).
- 62% of the answers are a published section with no change. The tool names that section.
- Nothing was built or tested in air or water.

## Independent review (2026-12-30)

A reviewer agent that did not build the tool reproduced the goal file, 3,280 result rows and the timing from a clean clone. Its own
checker, written without Camber's code, found no wrong pass in the tool's answers. It is the same AI model as the builder, so this is
no substitute for a review by a person. Decision: **pass with a smaller claim**. It found these points, and each one is now corrected here or in the code:

1. **99.3% and 19 ms came from different runs, and this record did not say so.** The 99.3% is the mean of three search seeds. The timing run
   uses the default seed, as a user does, and there the tool solved **354 of 360 (98.3%)** and the model 360. Both are above the bar of 95%.
2. **"Faster" is shown for the median only.** For the mean time the difference is 207 ms with a 95% interval of -25 to +420 ms. The model's
   code was not tuned: it has no key-value cache, and sampling is about 100 ms of its 137 ms. With sampling at zero, its median would be 28 ms.
3. **A full `camber` command takes about 3 s,** most of it to load Python packages. The 19 ms is after loading.
4. **Changed sections do worse in XFoil.** All 357 passing sections of seed 0, in the author's 120 and the reviewer's 237
   (`results/xfoil.json`, `results/xfoil-review.json`):

   | Sections | Checked | Meet every limit | Close |
   | --- | ---: | ---: | ---: |
   | All | 357 | 283 (79%) | 346 (97%) |
   | Published section, no change | 222 | 207 (93%) | 220 |
   | Changed by the search | 135 | 76 (56%) | 126 |
   | Normal air | 120 | 114 | 120 |
   | Hard air | 119 | 85 | 118 |
   | Water | 118 | 84 | 108 |

   70 miss the drag limit, 12 pitching moment, 9 cavitation and 1 lift. One did not converge.
5. **Normal air goals are easy.** The table with no search solves 119 of 120 there, 50 of 120 in hard air and 55 of 120 in water.
6. **Wrong PASS answers for faulty goals.** Unknown field names, `NaN`, and a cavitation check without a speed were ignored without a message.
   The tool now refuses such goals, with tests. The checker and the search did not change, and a rerun of all 1,120 rows of the tool gave the same rows.

### Claim after the review

> Give Camber a foil goal, and it returns a section file checked by NeuralFoil. On 360 goals that we made, each with a known solution, it
> solved 98.3% with its default settings and 99.3% on average over three other search seeds. The median time was 19 ms on an Apple M4 after
> loading, and the slowest goal took 23 s. It uses a stored airfoil table and an optimizer. Its median time was shorter than that of our
> trained model, which we did not tune for speed. The model solved about the same number of goals. In XFoil, a second simulation, 79% of the
> passing sections meet every limit.
