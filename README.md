# mowersim: mowing a real lawn with a car-like robot

Which path should a robot mower follow to cut a whole lawn, if it steers like a
car? It cannot turn on the spot: its tightest turn has a radius of 1.43 m, but
the next strip of grass is only 0.92 m away. This repository answers with

* **a course** ([PDF](https://github.com/CL-BZH/mowersim/releases/download/latest/Mowersim_Course.pdf)) that builds such a path
  step by step, from the geometry of the mower to a path that it can follow,
  with the proofs, many drawings and worked examples;
* **a short version**, the Essentials ([PDF](https://github.com/CL-BZH/mowersim/releases/download/latest/Mowersim_Essentials.pdf)): what to
  retain from each chapter;
* **a program**, the Python package `mowersim`, that does what the course
  derives: it plans the path on a lawn given as a polygon with holes (trees,
  flower beds, buildings), simulates the mower and measures the result.

![the complete planner on the three example lawns](course/figures/final.png)

*Left: the planned path (blue forward, red reverse, grey blades off). Right: the
grass cut (green once, orange twice or more, red missed).*

| lawn | grass cut | time | collisions |
|---|---|---|---|
| rectangle, 20 m × 12 m | 89.3% | 5.6 min | 0 |
| L-shape | 89.7% | 8.3 min | 0 |
| garden with a tree and a flower bed | 86.7% | 15.2 min | 0 |

What is left uncut is mostly a strip along the boundary, out of reach of the blades
(the job of a string trimmer), and the corners. The strip is 23 cm wide along the
borders of the first two lawns, because the planner keeps the mower at least 15 cm
away from the boundary; it is wider on the garden, whose sharp tip needs more room.
This margin covers the errors of the position; the course says how to choose it
(Section 11.6). The default mower is a
typical tractor-style ride-on: 1.20 m wheelbase, 40° maximum steering angle, two
blades that cut a band of 0.97 m.

## Install and run

Python 3.10 or later. From the root of the repository:

```bash
pip install -e ".[gif,test,figures]"
python -m mowersim plan lawns/garden.json --png garden.png    # plan, measure, draw
```

The other commands:

```bash
python -m mowersim plan lawns/garden.json --smooth --follow 0.02 --png driven.png
python -m mowersim mower                       # the mower seen from above
python -m mowersim show lawns/garden.json      # a lawn and the mower at its start
python -m mowersim path 0 0.92 180 --compare   # turn into the next strip, with and without reverse
python -m mowersim evaluate lawns/rectangle.json my_trajectory.json
python -m pytest
```

Options of `plan`:

| option | effect |
|---|---|
| `--pattern adjacent\|skip\|best` | order of the passes: neighbours, with jumps, or the faster of the two |
| `--order optimal\|greedy` | order of the cells |
| `--directions estimate\|search` | direction of the passes: by a quick estimate, or by planning each candidate |
| `--margin M` | distance in metres kept between the mower and the boundary (default 0.15; how to choose it: Section 11.6 of the course) |
| `--smooth` | ramps of curvature, for a steering that turns at a limited speed |
| `--follow SIGMA` | drive the plan with a simulated controller, SIGMA metres of error on the position and 1° on the heading (`--follow-heading DEG` to change it) |
| `--save traj.json`, `--png`, `--gif` | save the trajectory, a picture, an animation |

**Another lawn or mower.** Lawns and trajectories are JSON files: a lawn is a
list of vertices in metres (`outer`, optional `holes` and `start`), a trajectory a
start pose and a list of segments, each with a curvature, a length, a direction
and whether the blades are on. The mower is
described in `mower.json`: every command reads this file in the current directory
(without it, the same default values are used). For another mower, change the
values in the file, or keep several files and choose one with
`--mower my_mower.json`, before or after the command name. Appendix C of the
course says what to measure on the machine.

## What the course covers

First-year calculus, vectors, matrices and trigonometry are enough; the other
mathematics is in an appendix.

1. **Introduction**: the question, and how to read the book.
2. **The lawn**: a polygon with holes, its area, and the fine grid on which the
   cut grass is measured.
3. **The mower**: its dimensions, its motion when the wheels do not slip, and the
   area its blades sweep in a turn.
4. **Shortest paths**: Dubins (forward only) and Reeds–Shepp (with reverse)
   paths. Turning into the next strip: a 4.5 m three-point turn instead of a
   9.3 m loop.
5. **Measuring a path**: grass cut, collisions, time, and the least length that
   any path needs.
6. **Headlands**: the passes along the boundary, and how to get round a corner
   without leaving the lawn.
7. **Swaths and turns**: the parallel passes, the turns between them, their order
   and their direction.
8. **Splitting complex lawns**: the boustrophedon decomposition into cells that
   parallel passes can mow.
9. **Order and transfers**: the best order of the cells (Held–Karp), paths around
   obstacles (Hybrid A*), and the complete planner.
10. **Smooth steering**: paths for a steering that needs time to turn (clothoids).
11. **Following the path**: feedback control and pure pursuit with an imperfect
    position, and the grass that the errors leave.
12. **Search and learning**: how good the quick estimates are, what planning every
    option or a learned estimate gains, and what is left to do.

## Layout

```
mowersim/
  geometry.py     lawns: polygons with holes, area, point-in-polygon
  mower.py        the mower's dimensions, deck and blades, speeds, steering rate
  kinematics.py   bicycle model, exact arcs, trajectories
  paths.py        Dubins and Reeds-Shepp shortest paths, time of a path
  coverage.py     raster, cut area and passes, collisions, lower bound: evaluate()
  smooth.py       curvature ramps (clothoids) for a steering of limited speed
  follow.py       a simulated controller driving a plan, with localisation noise
  viz.py          top views of the lawn, the mower, trajectories and coverage
  demo.py         back and forth on the bounding box (an experiment, not a planner)
  planning/
    common.py     collision checker for the mower's footprint, fastest connection of two poses
    headland.py   headland rings: offsets, fillets, corners, joining the rings
    swaths.py     parallel passes, turns, order and direction of the passes
    cells.py      boustrophedon decomposition into monotone cells
    search.py     Hybrid A* for paths around obstacles
    planner.py    the complete planner: cells, their order, transfers
    learn.py      estimates, a learned model and search for the direction of a cell
lawns/            example lawns (JSON)
course/           the course and its short version (LaTeX), the figures
tools/            scripts that write the example lawns and the figures of the course
tests/            tests (rsplan, if installed, serves as an independent oracle)
```

## Building the course

```bash
python tools/course_figures.py          # all figures drawn by the code (slow)
python tools/course_figures.py ch9      # or one group: defaults, ch2-5, ch6 ... ch12
python tools/check_numbers.py           # every number the text quotes is computed
cd course && latexmk -pdf main.tex
latexmk -pdf essentials.tex             # the Essentials volume (after main.tex)
```

The Essentials volume reads its numbers and pages from `main.aux`, so build the
course first. On every push to `main` the workflow `.github/workflows/build.yml`
compiles both volumes and publishes the PDFs linked at the top of this page; it
also runs the tests.

The numbers that the course quotes are not typed: `tools/course_figures.py`
writes them, with the figures, to `course/figures/numbers-<group>.tex`, and
the text prints them with `\cnum{key}`. The group `defaults`
(`tools/course_numbers.py`, a few seconds) computes the worked examples from the
default mower; the chapter groups take the results of plans and simulations.
Rerun the groups after changing the code or the mower, and the text follows.

## License

MIT, see [LICENSE](LICENSE).
