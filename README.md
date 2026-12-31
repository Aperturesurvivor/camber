# Camber

Say how a wing, hydrofoil or rudder section must perform. Camber gives you a section file that meets every limit in
NeuralFoil, or tells you which limits it could not meet.

```
pip install .
camber efoil --out efoil.dat
```

```
PASS: every limit holds in NeuralFoil.
Section: the published section vr7b, with no change. 1 checks.
Thickness 12.0%, camber 3.04%, trailing edge 0.52% of the chord.

point               Re   alpha      CL       CD      CM
takeoff       5.85e+05    5.00   0.805  0.00892  -0.031
cruise        1.04e+06    1.50   0.400  0.00663  -0.027
top            1.5e+06   -0.10   0.200  0.00722  -0.022
```

The first run builds a lookup table on your computer, which takes about a minute. The `.dat` file opens in XFLR5, XFoil and most CAD tools.

> **Before you build:** every check is a simulation. No Camber section has been tested in air or water. Camber works on 2D sections. It
> does not check strength, ventilation or the full 3D wing. Do not let people depend on a section that you have not tested.

## Write your own goal

`camber efoil --print-goal > my-goal.json` gives you a file to change. Then run `camber my-goal.json --out my-foil.dat`.

A goal has 1 to 6 operating points. Each has a speed (or a Reynolds number), a lift coefficient (`cl`, or `cl_min` for "at least") and a drag
limit (`cd_max`). Thickness is a fraction of the chord, 0.12 for 12%. You can also limit thickness, trailing edge thickness, pitching moment (`cm_min`) and, in water, cavitation. Camber refuses a goal with a wrong field name or a value that the checker does not support.

In Python:

```python
from camber import Goal, OperatingPoint, ThicknessSpec, design

goal = Goal(
    medium="air",
    chord_m=0.2,
    points=(
        OperatingPoint(name="climb", speed_mps=12, cl_min=0.9, cd_max=0.018),
        OperatingPoint(name="cruise", speed_mps=20, cl=0.4, cd_max=0.010),
    ),
    thickness=ThicknessSpec(min=0.10),
)
d = design(goal)
print(d.passed, d.start, d.changed)
print(d.dat())
```

There is also a web page: [josiahwilson.me/camber](https://josiahwilson.me/camber/). It runs this package in your browser, and it stops a search after 1,000 checks.
`demo/web/` holds the code that packs it. With that limit, the browser gave the same answer as native Python on all 400 benchmark goals (`demo/web/check.mjs`).

## How it works

1. A table holds NeuralFoil polars for 2,127 published sections. Camber looks up the 5 that come closest to the goal.
2. The full checker tests them. If one passes, that is the answer. In the benchmark this was the case for 62% of the answers.
3. If none passes, a search changes the 5 sections in small random steps, keeps the best half, and repeats. It stops at the first pass or after 2,180 checks.

## Benchmark

360 new goals that have a known solution, and 40 impossible ones. The known solutions are never published sections, so the table cannot hold
the answer. Every method has the same checker, search and limit of checks. Three runs each.

| Method | Goals solved | Solved in 5 checks | Mean checks |
| --- | ---: | ---: | ---: |
| **Camber** | 99.3 ± 0.2% | 61.7 ± 0.0% | 82 |
| 5 random published sections, same search | 98.2 ± 0.6% | 15.4 ± 0.4% | 247 |
| 1 random published section, same search | 93.2 ± 0.8% | 18.2 ± 1.3% | 329 |
| Our trained neural network, same search | 99.8 ± 0.2% | 52.4 ± 1.3% | 105 |

| One goal at a time | Median | Mean | 95th percentile | Longest |
| --- | ---: | ---: | ---: | ---: |
| The tool | 19 ms | 732 ms | 2442 ms | 23.0 s |
| Trained model | 137 ms | 936 ms | 4842 ms | 12.1 s |

- With its default settings the tool solved 354 of the 360 goals (98.3%). The table above gives the mean of three other search seeds.
- The median is not the whole story. 84% of the goals took less than a second, and the slowest took 23 seconds. Loading Python adds about 3 seconds
  to each `camber` command.
- **We trained a neural network for this job first. The lookup table replaced it.** The network solves about the same number of goals. Its median time is
  longer, but we did not tune its code for speed.
- Most of the work is done by the search: it solves 98.2% of the goals from random published sections.
- **XFoil, a second simulation, is stricter.** There 283 of 357 passing sections (79%) meet every limit: 93% of the unchanged published sections
  and 56% of the ones that the search changed. Most misses are too much drag. Check your section in XFoil, most of all if Camber changed it.
- We made the goals. They are not requests from real users.

Run it: `python benchmark/score.py solve`, then `time`, then `table`. The [run record](docs/run-1.0.md) has the claim and the pass bar, which were
written before the test was scored.

## Credits and license

Camber was conceived and directed by Josiah Wilson. It is one of his solution cores: a goal goes in, a separate checker tests every design, and
only checked designs come out. Claude Code wrote the code and ran the tests under his direction.

"Published section" means Camber's 18-number fit of the published coordinates. For most sections the fit is within 0.2% of the chord.

Published sections come from the [UIUC Airfoil Coordinates Database](https://m-selig.ae.illinois.edu/ads/coord_database.html) (Michael Selig and
contributors), through [AeroSandbox](https://github.com/peterdsharpe/AeroSandbox). The checker is
[NeuralFoil](https://github.com/peterdsharpe/NeuralFoil). Both are by Peter Sharpe.

Code: Apache-2.0. Benchmark goals and results (`benchmark/*.json*`, `benchmark/results/`) and `docs/`: CC BY 4.0. If you publish a design made with
Camber, a mention is welcome.
