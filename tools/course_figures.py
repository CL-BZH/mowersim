"""Draw the figures of the course that come from the code (course/figures/*.pdf).

    python tools/course_figures.py

The schematic drawings (the mower's dimensions, the bicycle model, the
construction of the paths) are TikZ, in the course itself.
"""
from __future__ import annotations

import math
import sys
from contextlib import contextmanager
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402
from shapely import wkb as shapely_wkb  # noqa: E402
from shapely.geometry import Point  # noqa: E402
from shapely.geometry import Polygon as ShPolygon  # noqa: E402
from shapely.ops import unary_union  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mowersim import Lawn, Mower, Pose, Trajectory, evaluate, example_lawns  # noqa: E402
from mowersim.coverage import Raster, effective_width  # noqa: E402
from mowersim.demo import back_and_forth  # noqa: E402
from mowersim.planning.common import lateral_half_width  # noqa: E402
from mowersim.geometry import rectangle, signed_area  # noqa: E402
from mowersim.mower import MARGIN  # noqa: E402
from mowersim.paths import candidates, path_time  # noqa: E402
from mowersim.viz import C, draw_coverage, draw_lawn, draw_mower, draw_trajectory  # noqa: E402

OUT = ROOT / "course" / "figures"
M = Mower()
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9,
                     "pdf.fonttype": 42,
                     "figure.dpi": 150, "savefig.bbox": "tight", "savefig.pad_inches": 0.03})


# Numbers quoted in the text, written as LaTeX macros: \cnum{key} in the course reads
# them from course/figures/numbers-<group>.tex (one file per group of chapters, so that
# redrawing one group rewrites only its numbers).
NUMS: dict[str, dict[str, str]] = {}
_GROUP = ["misc"]


def nice(name: str) -> str:
    """The name of an example lawn as the text writes it."""
    return {"l_shape": "L-shape"}.get(name, name)


def put(key: str, value, fmt: str = "{:.2f}") -> None:
    r"""Record a number for the text: ``\cnum{key}`` prints it."""
    text = value if isinstance(value, str) else fmt.format(value)
    old = NUMS.setdefault(_GROUP[0], {}).get(key)
    if old is not None and old != text:
        print(f"warning: {key} = {old}, now {text}", file=sys.stderr)
    NUMS[_GROUP[0]][key] = text


def save_numbers(group: str) -> None:
    table = NUMS.get(group, {})
    lines = [f"% numbers of {group}, written by tools/course_figures.py: do not edit"]
    lines += [f"\\expandafter\\def\\csname cnum@{k}\\endcsname{{{v}}}"
              for k, v in sorted(table.items())]
    (OUT / f"numbers-{group}.tex").write_text("\n".join(lines) + "\n")
    print("wrote", OUT / f"numbers-{group}.tex", flush=True)


def written(group: str, key: str) -> float:
    """A number that another group of figures has written."""
    import re
    text = (OUT / f"numbers-{group}.tex").read_text()
    return float(re.search(rf"cnum@{key}\\endcsname\{{(.*)\}}", text).group(1))


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    print("wrote", OUT / name)


def fig_lawns():
    lawns = example_lawns()
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6),
                             gridspec_kw={"width_ratios": [20, 24, 34]})
    # where the zoom on the start pose goes, in axes fractions (an empty part of the lawn)
    insets = {"rectangle": [0.45, 0.45, 0.5, 0.5], "l_shape": [0.54, 0.56, 0.44, 0.38],
              "garden": [0.62, 0.52, 0.34, 0.4]}
    for ax, name in zip(axes, ("rectangle", "l_shape", "garden")):
        lawn = lawns[name]
        draw_lawn(ax, lawn)
        draw_mower(ax, M, lawn.start)
        ax.set_title(f"{nice(name)}: {lawn.area:.0f} m²")
        ax.tick_params(labelsize=7)
        # zoom on the mower at its start pose, so that its parts can be seen
        x, y, _ = lawn.start
        z = ax.inset_axes(insets[name])
        draw_lawn(z, lawn)
        draw_mower(z, M, lawn.start)
        z.set_xlim(x - 0.9, x + 2.1)
        z.set_ylim(y - 1.0, y + 1.0)
        z.set_aspect("equal")
        z.set_xticks([])
        z.set_yticks([])
        ax.indicate_inset_zoom(z, edgecolor="#455a64")
    save(fig, "lawns.pdf")


def fig_raster():
    lawn = example_lawns()["garden"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5))
    # (a) cells of a curved border, at a coarse resolution so that they are visible
    res = 0.25
    r = Raster.of(lawn, res)
    ax = axes[0]
    ny, nx = r.shape
    from matplotlib.colors import ListedColormap
    xs = r.x0 + np.arange(nx + 1) * res
    ys = r.y0 + np.arange(ny + 1) * res
    ax.pcolormesh(xs, ys, np.where(r.mask, 1, 0),
                  cmap=ListedColormap(["#c5e8b7", "#2e7d32"]), vmin=0, vmax=1,
                  edgecolors="white", linewidth=0.3)
    ax.plot(*np.r_[lawn.outer, lawn.outer[:1]].T, color="#263238", lw=1.2)
    ax.set_xlim(0, 6)
    ax.set_ylim(7, 13)
    ax.set_xticks(np.arange(0, 6.01, 1))
    ax.set_aspect("equal")
    ax.set_title(f"(a) lawn cells: centre on the lawn\n"
                 f"({res * 100:.0f} cm cells, for visibility)", fontsize=8)
    # (b), (c) a straight band on the grid: aligned and at 17 degrees
    for ax, deg, tag in ((axes[1], 0, "(b)"), (axes[2], 17, "(c)")):
        res = 0.1
        sq = Lawn.make(rectangle(-1, -1.5, 3, 1.5))
        t = Trajectory(Pose(0, 0, math.radians(deg))).then(0, 2.0)
        result = evaluate(sq, M, t, res=res, check_collisions=False)
        draw_coverage(ax, result)
        a = math.radians(deg)
        for side in (-1, 1):                              # exact edges of the band
            off = side * M.cutting_width / 2 * np.array([-math.sin(a), math.cos(a)])
            p0 = off + M.deck_offset * np.array([math.cos(a), math.sin(a)])
            p1 = p0 + 2.0 * np.array([math.cos(a), math.sin(a)])
            ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color="black", lw=1)
        ax.set_xlim(0, 3.2)
        ax.set_ylim(-1, 1.6)
        # exact area: a rectangle of width w and length 2 m, plus the union of the
        # blade discs (back halves at the start, front halves at the end)
        discs = unary_union([Point(c).buffer(M.blade_radius, 256) for c in M.blade_centres])
        band = M.cutting_width * 2.0 + discs.area
        put(f"band{deg}", result.cut_area)
        put("bandexact", band)
        ax.set_title(f"{tag} band at {deg}°, {res * 100:.0f} cm cells\n"
                     f"cut {result.cut_area:.2f} m², exact {band:.2f} m²",
                     fontsize=8)
        ax.tick_params(labelsize=7)
    fig.subplots_adjust(wspace=0.32)        # the tick labels clear of the panel before
    save(fig, "raster.pdf")


def fig_turning_circle():
    R = M.min_radius
    lawn = Lawn.make(rectangle(-3.5, -1.5, 3.5, 5))
    t = Trajectory(Pose(0, 0, 0)).then(M.max_curvature, 2 * math.pi * R)
    res = evaluate(lawn, M, t, check_collisions=False)
    put("annulussim", res.cut_area)
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    draw_coverage(ax, res)
    icr = (0.0, R)
    c = M.blade_centres
    d = np.linalg.norm(c - np.array(icr), axis=1)
    rho_in, rho_out = d.min() - M.blade_radius, d.max() + M.blade_radius
    for rad, style, label in ((R, "-", f"rear axle, R = {R:.2f} m"),
                              (rho_in, "--", rf"$\rho_{{\rm in}}$ = {rho_in:.2f} m"),
                              (rho_out, ":", rf"$\rho_{{\rm out}}$ = {rho_out:.2f} m")):
        ax.add_patch(Circle(icr, rad, fill=False, ls=style, lw=1.2, ec="black", label=label))
    ax.plot(*icr, "k+", ms=10)
    ax.annotate("C", icr, xytext=(4, 4), textcoords="offset points")
    for a in (0, 2 * math.pi / 3, 4 * math.pi / 3):
        th = a
        pose = Pose(R * math.sin(th), R - R * math.cos(th), th)
        draw_mower(ax, M, pose, curvature=M.max_curvature, alpha=0.85)
    ax.set_xlim(-2.6, 2.6)
    ax.set_ylim(-1.1, 4.1)
    ax.set_aspect("equal")
    # the legend goes in the empty top-left corner, outside the annulus
    ax.legend(loc="upper left", fontsize=7, ncol=1, framealpha=0.9,
              handlelength=2.2, borderpad=0.4)
    fig.tight_layout(pad=0.2)
    save(fig, "turning_circle.pdf")


def fig_effective_width():
    ks = np.linspace(0, M.max_curvature, 100)
    fig, ax = plt.subplots(figsize=(4.0, 2.4))
    ax.plot(ks, [effective_width(M, k) for k in ks], color=C["forward"])
    ax.axhline(M.cutting_width, color="grey", ls="--", lw=1)
    ax.text(0.02, M.cutting_width + 0.002, "w (straight)", fontsize=7, va="bottom")
    ax.set_xlabel("curvature κ (1/m)")
    ax.set_ylabel(r"$w_{\rm eff}(\kappa)$ (m)")
    ax.set_title("area swept per metre driven by the rear axle")
    ax.grid(alpha=0.3)
    save(fig, "effective_width.pdf")


def _arrow(ax, pose, color, label=None):
    L = 0.6
    tip = (pose.x + L * math.cos(pose.theta), pose.y + L * math.sin(pose.theta))
    ax.annotate("", xy=tip, xytext=(pose.x, pose.y), annotation_clip=False,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.6), zorder=8)
    ax.update_datalim([tip])                        # so that autoscale keeps the head
    ax.plot(pose.x, pose.y, "o", color=color, ms=4, zorder=8)
    if label:
        ax.annotate(label, (pose.x, pose.y), xytext=(-10, -10), textcoords="offset points",
                    fontsize=7, color=color)


def _draw_path(ax, segs, start, goal, title, mowers=True, labels=True):
    """Rear-axle path (blue forward, red reverse), start and goal as heading
    arrows, and the mower drawn where it changes direction (black triangle)."""
    from mowersim.kinematics import advance
    segs = [type(s)(s.curvature, s.length, s.reverse, True) for s in segs]
    traj = Trajectory(start).extend(segs)
    draw_trajectory(ax, traj, lw=1.8)
    _arrow(ax, start, "#2e7d32", "start" if labels else None)
    _arrow(ax, goal, "#6a1b9a", "goal" if labels else None)
    pose = start
    for i, seg in enumerate(segs[:-1]):
        pose = advance(pose, seg.curvature, seg.signed_length)
        if seg.reverse != segs[i + 1].reverse:
            if mowers:
                draw_mower(ax, M, pose, curvature=seg.curvature, alpha=0.3, blades=False,
                           ref_point=False, zorder=2)
            ax.plot(pose.x, pose.y, "k^", ms=5, zorder=7)
    ax.set_aspect("equal")
    ax.autoscale()
    ax.margins(0.12)
    ax.set_title(title)
    ax.tick_params(labelsize=7)


def fig_next_pass():
    R = M.min_radius
    spacing = M.cutting_width - 0.05
    a, b = Pose(0, 0, 0), Pose(0, spacing, math.pi)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for ax, rev, name in ((axes[0], False, "Dubins (forward only)"),
                          (axes[1], True, "Reeds–Shepp (with reverse)")):
        w = candidates(a, b, R, reverse=rev)[0]
        segs = w.segments(R)
        t = path_time(segs, M.v_mow, M.v_turn, M.v_reverse, M.t_shift)
        sm = Trajectory(a, segs).sample(0.005)
        put("reach" + ("rs" if rev else "dubins"), float(sm.x.max()), "{:.1f}")
        _draw_path(ax, segs, a, b, f"{name}: {w.letters}\n{w.length * R:.2f} m, {t:.1f} s")
    save(fig, "next_pass.pdf")


def fig_ties():
    R = M.min_radius
    spacing = M.cutting_width - 0.05
    a, b = Pose(0, 0, 0), Pose(0, spacing, math.pi)
    words = [w for w in candidates(a, b, R) if abs(w.length - candidates(a, b, R)[0].length)
             < 1e-6]
    fig, axes = plt.subplots(1, 4, figsize=(10.0, 3.1))
    for ax, w in zip(axes.flat, words):
        segs = w.segments(R)
        t = path_time(segs, M.v_mow, M.v_turn, M.v_reverse, M.t_shift)
        sig = " ".join(f"{c}{'+' if x > 0 else '−'}" for c, x in zip(w.letters, w.lengths))
        _draw_path(ax, segs, a, b, f"{sig}\n{w.length * R:.2f} m, {t:.2f} s")
        ax.set_xlim(-2.7, 2.7)
        ax.set_ylim(-2.3, 3.1)
    fig.tight_layout()
    save(fig, "ties.pdf")


def fig_rs_examples():
    rng = np.random.default_rng(7)
    R = M.min_radius
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.8))
    wanted = ["LSL", "LSR", "LRL", "LRLR", "LRSL", "LRSLR"]
    found = {}
    while len(found) < len(wanted):
        a = Pose(0, 0, 0)
        b = Pose(*rng.uniform(-5, 5, 2), rng.uniform(-math.pi, math.pi))
        w = candidates(a, b, R)[0]
        key = w.letters if w.letters in wanted else w.letters.translate(str.maketrans("LR", "RL"))
        visible = min(abs(t) for t in w.lengths) > 0.35 and w.lengths[0] > 0
        # every segment visible, and starting forward (the time-flipped words are the
        # same shapes driven backwards)
        if key in wanted and key not in found and 2.0 < math.hypot(b.x, b.y) and visible:
            found[key] = (b, w)
    for ax, key in zip(axes.ravel(), wanted):
        b, w = found[key]
        sig = " ".join(f"{c}{'+' if x > 0 else '−'}" for c, x in zip(w.letters, w.lengths))
        _draw_path(ax, w.segments(R), Pose(0, 0, 0), b, f"{sig}   ({w.length * R:.2f} m)",
                   mowers=False)
        lo, hi = ax.get_xlim()
        ax.xaxis.set_major_locator(plt.MultipleLocator(1.0) if hi - lo < 2
                                   else plt.MaxNLocator(3, prune="lower"))
        ax.tick_params(axis="x", labelsize=6)
        ax.yaxis.set_major_locator(plt.MaxNLocator(4))
    fig.tight_layout()
    save(fig, "rs_examples.pdf")


def fig_demo():
    lawn = example_lawns()["rectangle"]
    fig, axes = plt.subplots(2, 2, figsize=(6.3, 4.4))      # drawn at the size it is printed
    for row, room in enumerate((False, True)):
        traj = back_and_forth(lawn, M, room_for_turns=room)
        res = evaluate(lawn, M, traj)
        k = "demoroom" if room else "demoedge"
        put(k + "cut", 100 * res.coverage, "{:.1f}")
        put(k + "missed", res.missed_area, "{:.1f}")
        put(k + "twice", res.overlap_area, "{:.1f}")
        put(k + "coll", res.collisions, "{:d}")
        put(k + "len", res.length, "{:.1f}")
        put(k + "rev", res.length_reverse, "{:.1f}")
        put(k + "time", res.time / 60, "{:.2f}")
        put(k + "eta", res.efficiency, "{:.3f}")
        put(k + "eng", res.engagements, "{:d}")
        put(k + "kA", res.engagement_area, "{:.2f}")
        put(k + "cutA", res.cut_area, "{:.1f}")
        put(k + "mow", res.length_mowing, "{:.1f}")
        draw_lawn(axes[row, 0], lawn)
        draw_trajectory(axes[row, 0], traj, lw=1)
        draw_mower(axes[row, 0], M, traj.start)
        draw_coverage(axes[row, 1], res, lawn)
        axes[row, 0].set_title("room for the turns" if room else "passes to the edge")
        axes[row, 1].set_title(f"coverage {100 * res.coverage:.1f}%")
        for ax in axes[row]:
            ax.set_xticks(range(0, 21, 5))
            ax.set_yticks(range(0, 13, 4))
            ax.tick_params(labelsize=8, labelbottom=room, labelleft=ax is axes[row, 0])
    fig.tight_layout(h_pad=0.6, w_pad=1.0)
    save(fig, "demo.pdf")


# ------------------------------------------------------------- chapter 6
def _headland(name):
    from mowersim.planning.common import Checker
    from mowersim.planning.headland import link_rings, plan_headland
    lawn = example_lawns()[name]
    ck = Checker(lawn, M, MARGIN)
    h = plan_headland(lawn, M, passes=2, checker=ck)
    return lawn, h, link_rings(h.rings, M, ck)


def fig_offsets():
    from shapely.geometry import Polygon as SPolygon  # noqa: F401
    from mowersim.planning.common import lawn_polygon, polygons
    lawn = example_lawns()["garden"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4))
    for ax, c in zip(axes, (0.6, 1.8, 3.0)):
        draw_lawn(ax, lawn, alpha=0.6)
        for poly in polygons(lawn_polygon(lawn).buffer(-c, join_style="mitre",
                                                        mitre_limit=10)):
            for ring in [poly.exterior, *poly.interiors]:
                xy = np.asarray(ring.coords)
                ax.plot(xy[:, 0], xy[:, 1], color=C["forward"], lw=1.4)
        ax.set_title(f"offset by $\\zeta$ = {c} m")
        ax.tick_params(labelsize=7)
    save(fig, "offsets.pdf")


def fig_swing():
    from mowersim.kinematics import advance
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    R = M.min_radius
    start = Pose(0, 0, 0)
    pts = M.footprint_points(0.02)
    t = Trajectory(start).then(0, 1.5).then(M.max_curvature, R * math.pi / 2)
    smp = t.sample(0.02)
    for x, y, th in zip(smp.x[::4], smp.y[::4], smp.theta[::4]):
        w = np.c_[x + np.cos(th) * pts[:, 0] - np.sin(th) * pts[:, 1],
                  y + np.sin(th) * pts[:, 0] + np.cos(th) * pts[:, 1]]
        ax.plot(w[:, 0], w[:, 1], ",", color="#d84315", alpha=0.25)
    ax.plot(smp.x, smp.y, color=C["forward"], lw=1.8, label="rear axle")
    h = 0.515
    ax.axvline(1.5 + R + h, color="black", ls="--", lw=1)
    ax.text(1.5 + R + h - 0.05, 3.1, "right side at the\nend of the turn",
            fontsize=7, va="top", ha="right",
            bbox=dict(facecolor="white", edgecolor="none", pad=1))
    # the farthest point reached to the right
    xs = []
    for x, y, th in zip(smp.x, smp.y, smp.theta):
        xs.append((x + np.cos(th) * pts[:, 0] - np.sin(th) * pts[:, 1]).max())
    ax.axvline(max(xs), color="#c62828", lw=1)
    ax.annotate("", xy=(max(xs), 1.6), xytext=(1.5 + R + h, 1.6),
                arrowprops=dict(arrowstyle="<->", color="#c62828"))
    put("swingfig", max(xs) - (1.5 + R + h))
    ax.text(max(xs) + 0.05, 1.6, f"{max(xs) - (1.5 + R + h):.2f} m",
            color="#c62828", ha="left", va="center", fontsize=8)
    draw_mower(ax, M, advance(advance(start, 0, 1.5), M.max_curvature, R * 0.6),
               curvature=M.max_curvature, alpha=0.9)
    ax.set_aspect("equal")
    ax.set_xlim(-0.8, 5.0)
    ax.set_ylim(-0.8, 3.2)
    ax.set_title("quarter turn at full lock: the front corner swings out")
    ax.tick_params(labelsize=7)
    save(fig, "swing.pdf")


def fig_corner():
    from mowersim.planning.common import Checker
    from mowersim.planning.headland import corner_path, unit
    lawn = example_lawns()["rectangle"]
    ck = Checker(lawn, M, MARGIN)
    c1 = lateral_half_width(M) + MARGIN + 0.05        # margin and the usual slack
    V = np.array([20 - c1, c1])
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4))
    cases = ((0.0, M.min_radius, 2 * M.min_radius,
              f"no shift: Δy = 0, ρ = {M.min_radius:.2f} m"),
             None)
    # the solution the planner finds
    from mowersim.planning.headland import Vertex, solve_corner, solve_corner_shift
    vx = Vertex(V, math.pi / 2)
    rooms = ((20 - 2 * c1) / 2, (12 - 2 * c1) / 2)
    how = "shift then turn"
    if not solve_corner_shift(vx, 0.0, math.pi / 2, *rooms, M, ck):
        solve_corner(vx, 0.0, math.pi / 2, *rooms, M, ck, False)
        how = f"manoeuvre with reverse, $g_b$ = {vx.t_in:.1f} m"
        put("cornergb", vx.t_in, "{:.0f}" if abs(vx.t_in - round(vx.t_in)) < 1e-9
            else "{:.1f}")
        put("cornertries", round(vx.t_in / 0.2) + 1, "{:d}")
        # forward left, reverse right, reverse left: a stop between the first two, and
        # one more on the next edge, which is driven forward
        assert [(sg.curvature > 0, sg.reverse) for sg in vx.move] == [
            (True, False), (False, True), (True, True)]
        for key, sg in zip(("one", "two", "three"), vx.move):
            put(f"cornerl{key}", sg.length)
            put(f"cornera{key}", math.degrees(sg.length * M.max_curvature), "{:.0f}")
        put("cornertime", path_time(vx.move, M.v_mow, M.v_turn, M.v_reverse, M.t_shift,
                                    False, False), "{:.0f}")
    found = vx
    for ax, case in zip(axes, (cases[0], "found")):
        draw_lawn(ax, lawn)
        if case == "found":
            segs, b_in = found.move, found.t_in
            title = f"planner's choice: {how}"
        else:
            delta, rho, rs, title = case
            segs, b_in, _ = corner_path(V, 0.0, math.pi / 2, math.pi / 2, delta, rho, rs)
        start = Pose(*(V - b_in * unit(0.0)), 0.0)
        traj = Trajectory(start).extend(segs)
        smp = traj.sample(0.02)
        ok = ck.free_poses(smp.x, smp.y, smp.theta)
        draw_trajectory(ax, Trajectory(start, [type(sg)(sg.curvature, sg.length, sg.reverse,
                                                        True) for sg in segs]), lw=1.6)
        if (~ok).any():
            ax.plot(smp.x[~ok], smp.y[~ok], ".", color="#c62828", ms=2)
        for f in (0.0, 0.35, 0.7, 1.0):
            i = min(int(f * (len(smp.x) - 1)), len(smp.x) - 1)
            draw_mower(ax, M, Pose(smp.x[i], smp.y[i], smp.theta[i]), smp.curvature[i],
                       alpha=0.55, blades=False, ref_point=False)
        ax.plot([V[0] - 9, V[0]], [V[1], V[1]], ":", color="black", lw=1)
        ax.plot([V[0], V[0]], [V[1], V[1] + 9], ":", color="black", lw=1)
        ax.set_xlim(11.5, 20.3)
        ax.set_ylim(-0.3, 8.2)
        ax.set_title(title + ("\ncollision (red)" if (~ok).any() else
                              "\nthe mower stays on the lawn"))
        ax.tick_params(labelsize=7)
    save(fig, "corner.pdf")


def slack_totals(lawn, name, rows):
    """The totals of the slack rule on a lawn, slack by slack (ex:slackrun): breaks,
    length trimmed off the first ring, areas, number of pieces that still collide. The
    keys of the rows printed end with the slack in centimetres. For the garden, also
    the least slack with which every corner of the first ring fits. A slack with
    which a piece of the ring collides is refused."""
    from mowersim.planning.common import Checker, lawn_polygon
    from mowersim.planning.headland import rings_at
    ck, base = Checker(lawn, M, MARGIN), lateral_half_width(M) + MARGIN
    border, s = lawn_polygon(lawn).boundary.length, M.cutting_width - 0.05
    for slack in np.arange(0, 0.501, 0.05):
        c = base + float(slack)
        rings = rings_at(lawn, c, M, ck, c, False)
        hits = sum(not ck.free(*p) for r in rings for p in r.pieces)
        breaks = sum(r.failed for r in rings)
        trimmed = sum(r.trimmed for r in rings)
        total = slack * border + 4 * breaks + s * trimmed
        cm = round(100 * slack)
        if cm in rows:
            key = f"sl{name}"
            put(f"{key}F{cm}", breaks, "{:d}")
            put(f"{key}T{cm}", trimmed, "{:.3f}")
            put(f"{key}strip{cm}", slack * border)
            put(f"{key}patch{cm}", 4 * breaks, "{:d}")
            put(f"{key}trim{cm}", s * trimmed)
            put(f"{key}total{cm}", total)
            put(f"{key}hits{cm}", hits, "{:d}")
        if hits:
            continue
        if breaks == 0:
            if name == "garden":
                put("hlgardenfit", slack)
            return


def swept_share(lawn, traj, step=0.05):
    """Share of the lawn (%) under the exact discs of the blades, moved in a straight
    line from each sample to the next (no raster)."""
    from shapely import LineString, union_all
    from mowersim.planning.common import lawn_polygon
    smp, bands = traj.sample(step), []
    first = np.r_[0, np.cumsum([sg.length for sg in traj.segments])]
    on = [traj.segments[min(np.searchsorted(first, s, side="right"), len(first) - 1) - 1].mow
          for s in smp.s[:-1] + np.diff(smp.s) / 2]
    for a, b in M.blade_centres:
        x = smp.x + a * np.cos(smp.theta) - b * np.sin(smp.theta)
        y = smp.y + a * np.sin(smp.theta) + b * np.cos(smp.theta)
        bands += [LineString([(x[i], y[i]), (x[i + 1], y[i + 1])]).buffer(M.blade_radius)
                  for i in np.flatnonzero(on)]
    return 100 * union_all(bands).intersection(lawn_polygon(lawn)).area / lawn.area


# the slacks (cm) printed in the table of ex:slackrun
SLACK_ROWS = {"rectangle": (0, 5), "garden": (0, 5, 10, 15, 20, 25, 45)}


def fig_tip_fold():
    """The first ring at the sharp tip of the garden for two slacks, before and after
    its close corners are merged, with the corners where it is cut (sec:corners)."""
    from unittest import mock

    import mowersim.planning.headland as H
    from mowersim.planning.common import Checker
    lawn = example_lawns()["garden"]
    ck, base = Checker(lawn, M, MARGIN), lateral_half_width(M) + MARGIN
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6))
    for ax, slack, wanted in ((axes[0], 0.10, 3), (axes[1], 0.20, 2)):
        rings, cuts = [], []
        merge, solve = H.merge_close_corners, H.solve_corner

        def spy_merge(pts, *a, **k):
            out = merge(pts, *a, **k)
            rings.append((np.array(pts), np.array(out)))
            return out

        def spy_solve(vx, *a, **k):
            found = solve(vx, *a, **k)
            if not found:
                cuts.append(np.array(vx.p))
            return found
        with mock.patch.object(H, "merge_close_corners", spy_merge), \
                mock.patch.object(H, "solve_corner", spy_solve):
            H.rings_at(lawn, base + slack, M, ck, base + slack, False)
        assert len(cuts) == wanted and all(p[0] < 6 for p in cuts)
        draw_lawn(ax, lawn, alpha=0.5)
        pushed, merged = max(rings, key=lambda r: np.ptp(r[0][:, 0]))   # the border's ring
        for pts, col, lw, z in ((pushed, "#ef6c00", 2.6, 4), (merged, "#1565c0", 1.0, 5)):
            pts = np.vstack([pts, pts[:1]])
            ax.plot(pts[:, 0], pts[:, 1], "-", color=col, lw=lw, zorder=z)
            ax.plot(pts[:, 0], pts[:, 1], "o", color=col, ms=lw + 1.2, zorder=z)
        for p in cuts:
            ax.plot(*p, "o", color="#c62828", ms=6, zorder=6)
        ax.set_xlim(0, 7.5)
        ax.set_ylim(7, 15)
        ax.set_aspect("equal")
        ax.tick_params(labelsize=7)
        ax.set_title(f"ε = {slack:.2f} m: {len(cuts)} breaks")
    fig.tight_layout(w_pad=3)
    save(fig, "tip_fold.pdf")


def numbers_shift_room():
    """sec:corners: the least distance before a right angle to the right at which a turn
    with a shift can start, over the search of the planner, and half of the short edges
    of the garden's first ring round the flower bed."""
    from mowersim.planning.headland import corner_path
    R = M.min_radius
    room = min(max(corner_path(np.zeros(2), 0.0, -math.pi / 2, -math.pi / 2, float(dy), rho,
                               k * R)[1:])
               for dy in np.arange(0.1, 1.51, 0.1) for rho in (R, R + 0.5, R + 1, R + 2)
               for k in (2, 4, 8))
    half = 1.5 + float(NUMS[_GROUP[0]]["hlgardenc"])
    assert half < room
    put("shiftroom", room, "{:.3f}")
    put("bedhalf", half, "{:.3f}")


def fig_headlands():
    ratios = [np.ptp(example_lawns()[n].outer, axis=0) for n in ("rectangle", "l_shape",
                                                                   "garden")]
    ratios = [e[1] / e[0] for e in ratios]          # height / width of each lawn
    fig, axes = plt.subplots(3, 2, figsize=(7.2, 3.6 * sum(ratios) + 1.2),
                             gridspec_kw={"height_ratios": ratios})
    for row, name in enumerate(("rectangle", "l_shape", "garden")):
        lawn, h, traj = _headland(name)
        res = evaluate(lawn, M, traj)
        d = res.as_dict()
        put(f"hl{name}c", h.first_offset, "{:.3f}")
        put(f"hl{name}slack", h.first_offset - lateral_half_width(M) - MARGIN)
        put(f"hl{name}cut", 100 * res.coverage, "{:.1f}")
        put(f"hl{name}swept", swept_share(lawn, traj), "{:.1f}")
        put(f"hl{name}coll", res.collisions, "{:d}")
        put(f"hl{name}time", res.time / 60)
        put(f"hl{name}cutrings", sum(r.failed for r in h.rings), "{:d}")
        if name in SLACK_ROWS:
            slack_totals(lawn, name, SLACK_ROWS[name])
        draw_lawn(axes[row, 0], lawn)
        draw_trajectory(axes[row, 0], traj, lw=1)
        draw_coverage(axes[row, 1], res, lawn)
        axes[row, 0].set_title(f"{nice(name)}: two headland passes, ζ₁ = {h.first_offset:.3f} m")
        axes[row, 1].set_title(f"cut {d['coverage_%']}%, {d['collisions']} collisions, "
                               f"{d['time_min']} min")
        for ax in axes[row]:
            ax.tick_params(labelsize=7)
    fig.tight_layout(h_pad=1.5)
    save(fig, "headlands.pdf")


# ----------------------------------------------------------------- chapter 7

_PLANS = {}


def _plan(name, pattern):
    from mowersim.planning.swaths import plan_simple
    if (name, pattern) not in _PLANS:
        lawn = example_lawns()[name]
        traj, info = plan_simple(lawn, M, pattern=pattern)
        _PLANS[name, pattern] = (lawn, traj, info, evaluate(lawn, M, traj))
    return _PLANS[name, pattern]


def _outline_reach(segs, start):
    from mowersim.planning.common import footprint_samples
    smp = Trajectory(start).extend(segs).sample(0.02)
    pts = footprint_samples(M, 0.05)
    return max(float((x + math.cos(t) * pts[:, 0] - math.sin(t) * pts[:, 1]).max())
               for x, t in zip(smp.x, smp.theta))


def fig_shift():
    """End of a pass and start of the next: the rear axle moves out by 2d."""
    from mowersim.paths import fastest
    d, s = M.deck_offset, M.cutting_width - 0.05
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4),
                             gridspec_kw={"width_ratios": [1, 1]})
    for ax, jump, title in ((axes[0], 1, "next pass: three-point turn"),
                            (axes[1], 4, "four passes over: forward turn")):
        a, b = Pose(-d, 0.0, 0.0), Pose(d, jump * s, math.pi)
        segs = fastest(a, b, M, before=False, after=False)
        t = path_time(segs, M.v_mow, M.v_turn, M.v_reverse, M.t_shift, False, False)
        for q in (0.0, jump * s):
            ax.plot([-4.5, 0], [q, q], color="#1565c0", lw=1.0, ls=":")
            ax.add_patch(plt.Rectangle((-4.5, q - M.cutting_width / 2), 4.5, M.cutting_width,
                                       color="#a5d6a7", alpha=0.5, lw=0, zorder=0))
        ax.axvline(0, color="#2e7d32", lw=1.2)
        reach = _outline_reach(segs, a)
        ax.axvline(reach, color="#c62828", lw=1.0, ls="--")
        ax.annotate("", xy=(reach, -1.05), xytext=(a.x, -1.05),
                    arrowprops=dict(arrowstyle="<->", color="#c62828", lw=0.9))
        label = rf"$a_{{\mathrm{{turn}}}}$ = {reach - a.x:.2f} m"
        ax.text((a.x + reach) / 2, -1.25, label, color="#c62828", ha="center", va="top",
                fontsize=7)
        _draw_path(ax, segs, a, b, f"{title}\n{t:.2f} s", mowers=False, labels=False)
        ax.text(-2.6, -0.7, "start", color="#2e7d32", fontsize=7, va="top")
        ax.text(-2.6, jump * s + 0.62, "goal", color="#6a1b9a", fontsize=7, va="bottom")
        draw_mower(ax, M, a, alpha=0.3, ref_point=False, zorder=3)
        draw_mower(ax, M, b, alpha=0.3, ref_point=False, zorder=3)
        ax.annotate("", xy=(b.x, jump * s + 0.75), xytext=(a.x, jump * s + 0.75),
                    arrowprops=dict(arrowstyle="<->", color="k", lw=0.8))
        ax.text(0, jump * s + 0.85, "$2d$", ha="center", va="bottom", fontsize=8)
        top = jump * s + 1.5
        ax.set_xlim(-4.5, reach + 0.6)
        ax.set_ylim(-1.6, top)
    fig.tight_layout()
    save(fig, "shift.pdf")


def fig_turn_times():
    from mowersim.planning.swaths import turn_ahead, turn_time
    s = M.cutting_width - 0.05
    j = np.arange(1, 11)
    rs = [turn_time(M, k * s) for k in j]
    db = [turn_time(M, k * s, reverse=False) for k in j]
    ah = [turn_ahead(M, k * s) for k in j]
    ahd = [turn_ahead(M, k * s, reverse=False) for k in j]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    axes[0].plot(j, db, "o-", color="#ef6c00", ms=3.5, label="forward only (Dubins)")
    axes[0].plot(j, rs, "s-", color="#1565c0", ms=3.5, label="reverse allowed")
    axes[0].set_ylabel("time of the turn (s)")
    axes[1].plot(j, ahd, "o-", color="#ef6c00", ms=3.5, label="forward only (Dubins)")
    axes[1].plot(j, ah, "s-", color="#1565c0", ms=3.5, label="reverse allowed")
    axes[1].set_ylabel(r"$a_{\mathrm{turn}}$: reach beyond the axle (m)")
    for ax in axes:
        ax.set_xlabel(f"jump (passes, $\\lambda$ = {s:.2f} m)")
        ax.set_xticks(j)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    save(fig, "turn_times.pdf")


def fig_direction():
    from mowersim.planning.swaths import estimate_time, turn_time
    s = M.cutting_width - 0.05
    turn = turn_time(M, s)
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    th = np.radians(np.arange(0, 180.1, 2.5))
    for name, color in (("rectangle", "#1565c0"), ("l_shape", "#ef6c00")):
        lawn, h, _ = _headland(name)
        tt = [estimate_time(h.interior, x, M, 0.05, turn) / 60 for x in th]
        ax.plot(np.degrees(th), tt, color=color, label=f"{nice(name)} (interior)")
        k = int(np.argmin(tt))
        ax.plot(np.degrees(th[k]), tt[k], "o", color=color, ms=4)
    ax.set_xlabel("direction of the passes θ (degrees)")
    ax.set_ylabel("estimated time (min)")
    ax.set_xticks(range(0, 181, 15))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    save(fig, "direction.pdf")


def _ordinal(n: int) -> str:
    return f"{n}{ {1: 'st', 2: 'nd', 3: 'rd'}.get(n, 'th')}"


def _turn_times(pp):
    """The turns of a PassPlan without shortened passes: (rank of the pass before it in
    the order driven, from 1; has a reverse leg; time between the two passes)."""
    assert pp.turns_backed_off == 0 and pp.turn_failures == 0
    lengths = [float(np.linalg.norm(x.b - x.a)) for x in (pp.swaths[j] for j in pp.order)]
    segs, out, i = pp.trajectory.segments, [], len(pp.transfer.segments)
    for rank, length in enumerate(lengths[1:], 1):
        k = i + 1
        while not (segs[k].curvature == 0 and abs(segs[k].length - length) < 1e-6):
            k += 1
        turn = segs[i + 1:k]
        out.append((rank, any(sg.reverse for sg in turn),
                    path_time(turn, M.v_mow, M.v_turn, M.v_reverse, M.t_shift, False, False)))
        i = k
    return out


def fig_patterns():
    for name in ("rectangle", "l_shape"):          # the table of section 7.7
        for pattern in ("adjacent", "skip"):
            lawn, traj, info, res = _plan(name, pattern)
            k = f"pat{name}{pattern}"
            put(k + "hl", info["headland_passes"], "{:d}")
            put(k + "passes", info["passes"], "{:d}")
            put(k + "cut", 100 * res.coverage, "{:.1f}")
            put(k + "changes", res.direction_changes, "{:d}")
            put(k + "time", res.time / 60)
    ta, ts = _plan("rectangle", "adjacent")[3].time, _plan("rectangle", "skip")[3].time
    ta, ts = round(ta / 60, 2), round(ts / 60, 2)   # the times the text shows
    put("patsaving", 100 * (ta - ts) / ta, "{:.1f}")
    # the turn that the plan of the rectangle with jumps makes over the short jump: the
    # only one with a reverse leg
    pp = _plan("rectangle", "skip")[2]["passes_plan"]
    slow = [t for t in _turn_times(pp) if t[1]]
    assert len(slow) == 1 and abs(pp.swaths[pp.order[slow[0][0]]].q
                                  - pp.swaths[pp.order[slow[0][0] - 1]].q) < 3 * 0.92 - 0.01
    put("shortjumpplan", slow[0][2])
    # by how many centimetres both passes must be shortened for the loop to fit
    from mowersim.paths import by_time
    from mowersim.planning.common import Checker
    from mowersim.planning.swaths import _pass_poses
    ck = Checker(example_lawns()["rectangle"], M, MARGIN)
    first = Trajectory(pp.trajectory.start, pp.transfer.segments).end.theta
    x, y = (pp.swaths[pp.order[slow[0][0] + k]] for k in (-1, 0))
    fwd = (slow[0][0] % 2 == 1) == (math.cos(first - pp.theta) > 0)
    _, b, h, e, _ = _pass_poses(x, pp.theta, fwd, M.deck_offset)
    a, _, h2, e2, _ = _pass_poses(y, pp.theta, not fwd, M.deck_offset)

    def loop_fits(g):
        p, q = Pose(*(b - g * e), h), Pose(*(a + g * e2), h2)
        t, w = by_time(p, q, M, before=False, after=False)[0]
        assert w.letters in ("LRL", "RLR") and all(v > 0 for v in w.lengths)
        return ck.free(p, w.segments(M.min_radius))
    assert not loop_fits(0.0)
    put("loopshort", next(g for g in range(1, 60) if loop_fits(g / 100)), "{:d}")
    put("shortjumprank", f"{_ordinal(slow[0][0])} to the {_ordinal(slow[0][0] + 1)}")
    cuts = [_plan(n, p)[3].coverage for n in ("rectangle", "l_shape") for p in ("adjacent", "skip")]
    put("patuncutmin", 100 - 100 * max(cuts), "{:.0f}")
    put("patuncutmax", 100 - 100 * min(cuts), "{:.0f}")
    rows = (("rectangle", "adjacent"), ("rectangle", "skip"), ("l_shape", "adjacent"))
    fig, axes = plt.subplots(3, 2, figsize=(7.2, 9.0),
                             gridspec_kw={"height_ratios": [12, 12, 20]})
    for row, (name, pattern) in enumerate(rows):
        lawn, traj, info, res = _plan(name, pattern)
        d = res.as_dict()
        pp = info["passes_plan"]
        draw_lawn(axes[row, 0], lawn)
        draw_trajectory(axes[row, 0], traj, lw=0.9)
        for rank, j in enumerate(pp.order):
            m = (pp.swaths[j].a + pp.swaths[j].b) / 2
            axes[row, 0].text(m[0] + (rank % 2) * 1.2, m[1], str(rank + 1), fontsize=6,
                              ha="center", va="center", zorder=9,
                              bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none"))
        draw_coverage(axes[row, 1], res, lawn)
        axes[row, 0].set_title(f"{nice(name)}, {pattern}: {info['headland_passes']} headland "
                               f"+ {info['passes']} passes")
        axes[row, 1].set_title(f"cut {d['coverage_%']}%, {d['direction_changes']} changes "
                               f"of direction, {d['time_min']} min")
        for ax in axes[row]:
            ax.tick_params(labelsize=7)
    fig.tight_layout(h_pad=1.5)
    save(fig, "patterns.pdf")


def fig_short_jump():
    """The turn over the short jump of the rectangle (three rings): the loop, the
    fastest word, reaches beyond the room; the three-point turn stays inside."""
    from mowersim.planning.common import footprint_samples
    from mowersim.planning.swaths import turn_ahead
    jump = written("defaults", "shortjump")
    c1, s = lateral_half_width(M) + MARGIN + 0.05, M.cutting_width - 0.05
    border = c1 + 2 * s + M.cutting_width / 2 - 0.05 + M.deck_offset + M.blade_radius
    room = border - MARGIN
    a, b = Pose(0, 0, 0), Pose(2 * M.deck_offset, jump, math.pi)
    v = (M.v_mow, M.v_turn, M.v_reverse, M.t_shift, False, False)
    ws = {rev: min((w.segments(M.min_radius) for w in candidates(a, b, M.min_radius, reverse=rev)),
                   key=lambda g: path_time(g, *v)) for rev in (False, True)}
    pts = footprint_samples(M, 0.01)

    def farthest(segs):
        smp = Trajectory(a).extend(segs).sample(0.005)
        r = [float((x + math.cos(t) * pts[:, 0] - math.sin(t) * pts[:, 1]).max())
             for x, t in zip(smp.x, smp.theta)]
        i = int(np.argmax(r))
        return r[i], Pose(smp.x[i], smp.y[i], smp.theta[i])
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6),
                             gridspec_kw={"width_ratios": [5.1, 2.1, 5.1]})
    red, grey = "#c62828", "#616161"
    for ax, rev in ((axes[0], False), (axes[2], True)):
        segs = ws[rev]
        reach, q = farthest(segs)
        if not rev:
            assert abs(reach - turn_ahead(M, jump)) < 5e-3 and reach > room
        else:
            assert reach < room
            put("shortjumprsahead", reach)
        name = "three-point turn" if rev else "loop, driven forward"
        _draw_path(ax, segs, a, b, f"{name}\n{path_time(segs, *v):.2f} s, reach {reach:.3f} m",
                   mowers=False, labels=False)
        draw_mower(ax, M, q, alpha=0.35, ref_point=False, zorder=3)
        ax.axvspan(border, border + 1, color="#bdbdbd", lw=0, zorder=0)
        ax.axvline(border, color="k", lw=1.2)
        ax.axvline(room, color=red, lw=1.0, ls="--")
        ax.text(-0.95, 0.12, "end of the pass", fontsize=6.5, color="#2e7d32", va="bottom")
        ax.text(-0.95, jump + 0.12, "next pass", fontsize=6.5, color="#6a1b9a", va="bottom")
        ax.set_xlim(-1.0, border + 0.35)
        ax.set_ylim(-0.6, 3.1)
        ax.set_yticks(range(4) if not rev else [])
        ax.tick_params(labelsize=7)
    reach, q = farthest(ws[False])
    ax = axes[1]
    c, sn = math.cos(q.theta), math.sin(q.theta)
    X = q.x + c * pts[:, 0] - sn * pts[:, 1]
    Y = q.y + sn * pts[:, 0] + c * pts[:, 1]
    k = int(np.argmax(X))
    draw_mower(ax, M, q, alpha=0.35, ref_point=False, zorder=3)
    ax.axvspan(border, border + 1, color="#bdbdbd", lw=0, zorder=0)
    ax.axvline(border, color="k", lw=1.2)
    ax.axvline(room, color=red, lw=1.0, ls="--")
    ax.axvline(reach, color="#1565c0", lw=0.9, ls=":")
    ax.plot([X[k]], [Y[k]], "o", color="#1565c0", ms=3.5, zorder=9)
    w = reach - room + 0.14
    h = 1.6 * w
    ax.set_xlim(room - 0.07, room - 0.07 + w)
    ax.set_ylim(Y[k] - h / 2, Y[k] + h / 2)
    ax.set_aspect("equal")
    ax.annotate("", xy=(reach, Y[k] + 0.3 * h), xytext=(room, Y[k] + 0.3 * h),
                arrowprops=dict(arrowstyle="<->", color="k", lw=0.8, shrinkA=0, shrinkB=0,
                                mutation_scale=6))
    ax.text((room + reach) / 2, Y[k] + 0.35 * h, f"{100 * (reach - room):.1f} cm", fontsize=7,
            ha="center", va="bottom", zorder=10,
            bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.8))
    ax.set_xticks([round(room, 2), round(border, 2)])
    ax.tick_params(labelsize=7)
    ax.set_yticks([])
    ax.set_title("zoom", fontsize=8)
    box = plt.Rectangle((room - 0.07, Y[k] - h / 2), w, h, fill=False, ec=grey, lw=0.9,
                        zorder=10)
    axes[0].add_patch(box)
    fig.tight_layout(w_pad=0.6)
    save(fig, "short_jump.pdf")


def numbers_l_turns():
    """sec:plan: the turns of the L-shape in the order with jumps. Those from the short
    passes to the long ones, at their right ends, are much slower than the others."""
    pp = _plan("l_shape", "skip")[2]["passes_plan"]
    length = [float(np.linalg.norm(x.b - x.a)) for x in (pp.swaths[j] for j in pp.order)]
    turns = _turn_times(pp)
    slow = [(i, t) for i, _, t in turns if t > 15]
    assert all(abs(length[i] - length[i - 1]) > 5 for i, _ in slow) and len(slow) == 3
    rest = [t for _, back, t in turns if t <= 15 and not back]
    assert len(rest) == len(turns) - 4              # one turn over the last gap
    put("lslowmin", min(t for _, t in slow), "{:.0f}")
    put("lslowmax", max(t for _, t in slow), "{:.0f}")
    put("lfastmax", max(rest), "{:.1f}")
    ta, ts = (float(NUMS[_GROUP[0]][f"patl_shape{p}time"]) for p in ("adjacent", "skip"))
    put("patsavingl", 100 * (ta - ts) / ta, "{:.1f}")


def numbers_loop_plan():
    """sec:plan: the plan of the rectangle with jumps, with the loop over the short jump
    in place of the three-point turn, both passes shortened by ``loopshort``."""
    from dataclasses import replace

    from mowersim.paths import by_time
    lawn, traj, info, res = _plan("rectangle", "skip")
    pp, segs = info["passes_plan"], traj.segments
    g = float(NUMS[_GROUP[0]]["loopshort"]) / 100
    lengths = [float(np.linalg.norm(x.b - x.a)) for x in (pp.swaths[j] for j in pp.order)]
    i = len(segs) - len(pp.trajectory.segments) + len(pp.transfer.segments)
    for length in lengths[1:]:                  # the passes before and after the turn: i, k
        k = i + 1
        while not (segs[k].curvature == 0 and abs(segs[k].length - length) < 1e-6):
            k += 1
        if any(sg.reverse for sg in segs[i + 1:k]):
            break
        i = k
    before = [*segs[:i], replace(segs[i], length=segs[i].length - g)]
    p, q = Trajectory(traj.start, before).end, Trajectory(traj.start, segs[:k]).end
    q = Pose(q.x + g * math.cos(q.theta), q.y + g * math.sin(q.theta), q.theta)
    word = by_time(p, q, M, before=False, after=False)[0][1]
    assert word.letters in ("LRL", "RLR") and all(v > 0 for v in word.lengths)
    r = evaluate(lawn, M, Trajectory(traj.start, [
        *before, *(replace(sg, mow=True) for sg in word.segments(M.min_radius)),
        replace(segs[k], length=segs[k].length - g), *segs[k + 1:]]))
    assert r.collisions == 0 and not ((res.passes > 0) & (r.passes == 0)).any()
    put("loopsaved", res.time - r.time, "{:.1f}")


def numbers_passes():
    """sec:passorder: the order of the seven passes of the rectangle when the last gap is
    counted as it is; sec:noturn: a lawn on which one pass must be shortened."""
    from itertools import permutations
    from unittest import mock

    import mowersim.planning.swaths as S
    s = M.cutting_width - 0.05
    lawn, traj, info, res = _plan("rectangle", "skip")
    pp = info["passes_plan"]
    turns = [round(t[2], 2) for t in _turn_times(pp)]
    put("realplanturns", sum(t[2] for t in _turn_times(pp)))
    order = list(pp.order)
    model = S.pass_order(len(order), "skip", M, s)
    assert order in (model, model[::-1])
    put("sevenorder", ", ".join(map(str, model)))
    T = {j: S.turn_time(M, j * s) for j in range(1, len(order))}
    # the turn times with the real gaps: the turn that the planner makes over the short
    # jump, the fastest turn over every other one
    q = [x.q for x in pp.swaths]
    short = next(t[2] for t in _turn_times(pp) if t[1])

    def real(i, j):
        gap = abs(q[i] - q[j])
        return short if {i, j} == {3, 6} else S.turn_time(M, gap)
    C = {(i, j): real(i, j) for i in range(7) for j in range(7) if i != j}

    def cost(o):
        return sum(C[e] for e in zip(o, o[1:]))
    assert abs(cost(order) - sum(t[2] for t in _turn_times(pp))) < 0.01, turns
    best = min(permutations(range(7)), key=cost)
    put("sevenbest", ", ".join(map(str, best)))
    put("sevenbestcost", cost(best))
    Tr = {j: round(t, 2) for j, t in T.items()}
    put("sevenmodel", S.order_cost(model, Tr))
    put("sevenbestmodel", S.order_cost(list(best), Tr))
    put("sevenlastjump", abs(q[2] - q[6]))
    with mock.patch.object(S, "pass_order", lambda *a, **k: list(best)):
        t2, i2 = S.plan_simple(lawn, M, pattern="skip")
    r2 = evaluate(lawn, M, t2)
    assert i2["backed_off"] == 0 and i2["failures"] == 0 and r2.collisions == 0
    put("sevenbesttime", r2.time / 60)
    put("sevenbestchanges", r2.direction_changes, "{:d}")
    print("seven passes", model, cost(model), best, cost(best), res.time, r2.time)
    # a lawn with an oblique side: one turn needs shortened passes
    obl = Lawn.make([(0, 0), (22, 0), (8, 12), (0, 12)])
    joined = []
    join = S.join

    def spy(*a, **k):
        r = join(*a, **k)
        joined.append(r)
        return r
    with mock.patch.object(S, "join", spy):
        t3, i3 = S.plan_simple(obl, M, pattern="adjacent")
    r3 = evaluate(obl, M, t3)
    assert i3["failures"] == 0 and r3.collisions == 0 and abs(i3["theta"]) < 1e-9
    backed = [k for k, r in enumerate(joined, 1) if r[1] or r[2]]
    assert backed == [8]                        # "the first seven turns fit"
    conn, gp, gn = joined[backed[0] - 1]
    assert gp == 0
    grid = [0.25 * k for k in range(13)]
    pairs = sorted(((x, y) for x in grid for y in grid), key=lambda z: (z[0] + z[1], z[0]))
    assert pairs.index((gp, gn)) == 6           # the text lists the pairs tried
    put("oblpasses", i3["passes"], "{:d}")
    put("oblturn", _ordinal(backed[0]))
    put("oblgn", gn)
    put("obltry", _ordinal(pairs.index((gp, gn)) + 1))
    put("obltime", conn.time)
    put("oblmin", min(r[0].time for k, r in enumerate(joined, 1) if k != backed[0]))
    put("oblmax", max(r[0].time for k, r in enumerate(joined, 1) if k != backed[0]))
    print("oblique", i3["passes"], backed, gp, gn, [round(r[0].time, 2) for r in joined],
          [(x.curvature, x.length) for x in conn.segments])


# ----------------------------------------------------------------- chapter 8

def _pond():
    from shapely.geometry import Polygon, box
    return box(0, 0, 20, 14).difference(Polygon([(7, 5), (12, 4), (13, 9), (8, 10)]))


def _fill_cells(ax, cells, labels=True, swath_lines=False):
    from mowersim.planning.common import polygons
    from mowersim.planning.swaths import swaths
    colors = ["#90caf9", "#ffcc80", "#a5d6a7", "#ef9a9a", "#ce93d8", "#fff59d", "#80cbc4"]
    for k, c in enumerate(cells):
        for p in polygons(c.polygon):
            x, y = p.exterior.xy
            ax.fill(x, y, color=colors[k % len(colors)], alpha=0.75, lw=0)
            ax.plot(x, y, color="k", lw=0.7)
            for h in p.interiors:
                hx, hy = h.xy
                ax.fill(hx, hy, color="white")
                ax.plot(hx, hy, color="k", lw=0.7)
        if swath_lines:
            for sw in swaths(c.polygon, c.theta, M):
                ax.plot([sw.a[0], sw.b[0]], [sw.a[1], sw.b[1]], color="#1565c0", lw=0.6)
        if labels:
            q = c.polygon.representative_point()
            txt = f"{k + 1}" + (f"\n{math.degrees(c.theta):.0f}°" if swath_lines else "")
            ax.text(q.x, q.y, txt, ha="center", va="center", fontsize=7,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
    ax.set_aspect("equal")
    ax.tick_params(labelsize=7)


def fig_decomposition():
    """The region with a pond: the pieces a to h between the vertex lines, and the
    cells that the merge makes of them (ex:pondsweep)."""
    from mowersim.planning.cells import decompose, slices
    pond = _pond()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    ax = axes[0]
    class _C:
        def __init__(self, p):
            self.polygon, self.theta = p, 0.0
    # in each strip, the pieces from left to right
    pieces = [_C(p) for strip in slices(pond, 0.0)
              for p in sorted(strip, key=lambda p: p.centroid.x)]
    _fill_cells(ax, pieces, labels=False)
    ys = sorted({y for _, y in pond.exterior.coords} | {y for _, y in pond.interiors[0].coords})
    for y in ys:
        ax.axhline(y, color="#c62828", lw=0.6, ls="--")
    for k, c in enumerate(pieces):                  # letters away from the pond
        q = c.polygon.centroid
        x = 10 if c.polygon.bounds[2] - c.polygon.bounds[0] == 20 else 3 if q.x < 10 else 17
        ax.text(x, q.y, "abcdefgh"[k], ha="center", va="center", fontsize=8, style="italic")
    ax.set_yticks(ys)
    ax.set_title(f"cut at every vertex: {len(pieces)} pieces")
    ax = axes[1]
    cells = decompose(pond, 0.0)
    _fill_cells(ax, cells)
    hole = np.asarray(pond.interiors[0].coords)[:-1]
    for k in (int(np.argmin(hole[:, 1])), int(np.argmax(hole[:, 1]))):
        ax.plot(*hole[k], "o", color="#c62828", ms=5, zorder=5)
    ax.set_yticks(ys)
    ax.set_title(f"merged one to one: {len(cells)} cells")
    fig.tight_layout(w_pad=3)
    save(fig, "decomposition.pdf")


def fig_lshape_cells():
    """The interior of the L-shape with one set of passes and in two cells, and the
    numbers of ex:lsplit and ex:lcut, each line from the rounded one before."""
    from course_numbers import rnd
    from mowersim.planning.cells import Cell, best_decomposition, decompose
    from mowersim.planning.swaths import swaths
    _, h, _ = _headland("l_shape")
    s = M.cutting_width - 0.05
    turn = rnd(turn_time_next(), 2)
    best = best_decomposition(h.interior, M)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3))
    one = [Cell(h.interior, 0.0, 0)]
    for ax, cells, title in ((axes[0], one, "one direction: "), (axes[1], best, "two cells: ")):
        n = [len(swaths(c.polygon, c.theta, M)) for c in cells]
        _fill_cells(ax, cells, swath_lines=True, labels=len(cells) > 1)
        ax.set_title(f"{title}{sum(n)} passes, {sum(n) - len(n)} turns")
    fig.tight_layout(w_pad=3)
    save(fig, "lshape_cells.pdf")

    def estimate(key, poly, theta, wanted):
        """Width, passes, lengths and time of one direction of one cell; records the
        numbers in ``wanted``."""
        sw = swaths(poly, theta, M)
        lengths = [float(np.linalg.norm(x.b - x.a)) for x in sw]
        n, total = len(sw), rnd(sum(lengths), 2)
        q = [float(np.dot(p, (-math.sin(theta), math.cos(theta))))
             for p in poly.exterior.coords]
        width = rnd(max(q) - min(q), 2)
        assert n == 1 + math.ceil((width - M.cutting_width + 0.1) / s)
        mow, turns = rnd(total / M.v_mow, 2), rnd((n - 1) * turn, 2)
        values = dict(W=f"{width:.2f}", q=f"{(width - M.cutting_width + 0.1) / s:.2f}",
                      N=str(n), Nt=str(n - 1), len=f"{max(lengths):.2f}", sum=f"{total:.2f}",
                      mow=f"{mow:.2f}", turns=f"{turns:.2f}", time=f"{rnd(mow + turns, 2):.2f}")
        for suffix in wanted.split():
            put(f"lc{key}{suffix}", values[suffix])
        return lengths, rnd(mow + turns, 2)

    x, y = (sorted({rnd(v, 2) for v in vs}) for vs in h.interior.exterior.xy)
    for key, v in (("xa", x[0]), ("xb", x[1]), ("xc", x[2]), ("lowL", x[2] - x[0]),
                   ("upL", y[2] - y[1])):
        put(f"lc{key}", v)
    lengths, t_one = estimate("one", h.interior, 0.0, "N Nt sum")
    short = min(lengths)
    put("lcshort", short)
    put("lcnshort", sum(abs(x - short) < 0.01 for x in lengths), "{:d}")
    put("lcshortt", short / M.v_mow, "{:.1f}")
    put("lconetotal", t_one + 30)
    right, left = sorted(best, key=lambda c: c.polygon.area)
    put("dechoriz", right.polygon.area, "{:.1f}")
    put("decvert", left.polygon.area, "{:.1f}")
    t = []
    for key, c in (("right", right), ("left", left)):
        t.append(estimate(key, c.polygon, c.theta, "W N Nt len sum time"
                          + (" q mow turns" if key == "right" else ""))[1])
        estimate(key + "x", c.polygon, c.theta + math.pi / 2 if c.theta < 1 else 0.0,
                 "W N len sum time")
    two = sum(len(swaths(c.polygon, c.theta, M)) for c in best)
    put("lctwoN", two, "{:d}")
    put("lctwoNt", two - 2, "{:d}")
    total = t[0] + t[1] + 60
    put("lctotal", total)
    put("lcgain", t_one + 30 - total, "{:.1f}")
    put("lcgainturns", 5 * turn)
    assert len(lengths) - 1 - (two - 2) == 5        # the five turns saved
    low, up = decompose(h.interior, 0.0)            # the horizontal cut instead
    other = 60 + (estimate("low", low.polygon, 0.0, "W N")[1]
                  + estimate("up", up.polygon, math.pi / 2, "W N")[1])
    put("lcother", other)
    put("lcothermore", other - total, "{:.1f}")


def turn_time_next() -> float:
    """Time of the turn to the next pass."""
    from mowersim.planning.swaths import turn_time
    return turn_time(M, M.cutting_width - 0.05)


def fig_garden_cells():
    from mowersim.planning.cells import best_decomposition
    from mowersim.planning.common import Checker
    from mowersim.planning.headland import plan_headland
    lawn = example_lawns()["garden"]
    h = plan_headland(lawn, M, passes=2, checker=Checker(lawn, M, MARGIN))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for ax, own in ((axes[0], False), (axes[1], True)):
        draw_lawn(ax, lawn, alpha=0.5)
        cells = best_decomposition(h.interior, M, own_directions=own)
        _fill_cells(ax, cells, swath_lines=True)
        ax.set_title(("one direction" if not own else "a direction per cell")
                     + f": {len(cells)} cells")
    fig.tight_layout()
    save(fig, "garden_cells.pdf")


_CELLPLANS = {}


def _cell_plan(name, pattern):
    from mowersim.planning.cells import plan_cells
    if (name, pattern) not in _CELLPLANS:
        lawn = example_lawns()[name]
        traj, info = plan_cells(lawn, M, pattern=pattern)
        _CELLPLANS[name, pattern] = (lawn, traj, info, evaluate(lawn, M, traj))
    return _CELLPLANS[name, pattern]


def fig_cell_plans():
    for name in ("l_shape", "garden"):              # the table of sec:cellbycell
        for pattern in ("adjacent", "skip"):
            lawn, traj, info, res = _cell_plan(name, pattern)
            k = f"cp{name}{pattern}"
            put(k + "cells", len(info["cells"]), "{:d}")
            put(k + "passes", info["passes"], "{:d}")
            put(k + "cut", 100 * res.coverage, "{:.1f}")
            put(k + "missed", 100 - 100 * res.coverage, "{:.0f}")
            put(k + "changes", res.direction_changes, "{:d}")
            put(k + "time", res.time / 60)
            put(k + "coll", res.collisions, "{:d}")
    for pattern in ("adjacent", "skip"):            # against one cell (chapter 7)
        one, two = (round(p("l_shape", pattern)[3].time / 60, 2) for p in (_plan, _cell_plan))
        put(f"cpsaving{pattern}", one - two)        # of the times the text shows
    # ex:greedy: the end of the headland, the nearest end of an outermost swath of each
    # cell of the L-shape (lateral order), and the time of each transfer
    from mowersim.planning.common import Checker
    from mowersim.planning.headland import link_rings
    from mowersim.planning.swaths import swaths
    lawn, traj, info, _ = _cell_plan("l_shape", "adjacent")
    end = link_rings(info["headland"].rings, M, Checker(lawn, M, MARGIN)).end
    put("cpendx", end.x)
    put("cpendy", end.y)
    for key, (c, pp) in zip(("right", "left"), info["plans"]):
        assert (key == "right") == (c.polygon.centroid.x > 11)
        sw = swaths(c.polygon, c.theta, M)
        put(f"cpgap{key}", min(math.hypot(e[0] - end.x, e[1] - end.y)
                               for x in (sw[0], sw[-1]) for e in (x.a, x.b)))
        n = next(i for i, x in enumerate(pp.trajectory.segments) if x.mow)
        put(f"cptransfer{key}", evaluate(lawn, M, Trajectory(
            pp.trajectory.start, pp.trajectory.segments[:n])).time, "{:.1f}")
    rows = (("l_shape", "skip"), ("garden", "adjacent"))
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.6), gridspec_kw={"height_ratios": [20, 21]})
    for row, (name, pattern) in enumerate(rows):
        lawn, traj, info, res = _cell_plan(name, pattern)
        d = res.as_dict()
        draw_lawn(axes[row, 0], lawn)
        draw_trajectory(axes[row, 0], traj, lw=0.8)
        draw_coverage(axes[row, 1], res, lawn)
        axes[row, 0].set_title(f"{nice(name)}, {pattern}: {len(info['cells'])} cells, "
                               f"{info['passes']} passes")
        axes[row, 1].set_title(f"cut {d['coverage_%']}%, {d['collisions']} collisions, "
                               f"{d['time_min']} min")
        for ax in axes[row]:
            ax.tick_params(labelsize=7)
    fig.tight_layout(h_pad=1.5)
    save(fig, "cell_plans.pdf")


def numbers_neck():
    """sec:cellbycell: the grass left between the flower bed and the border, where the
    third rings do not fit, in the plan with jumps: its area and the largest width of a
    band of it (the longest run of missed cells in a column of the raster)."""
    _, traj, info, res = _cell_plan("garden", "skip")
    r = res.raster
    ny, nx = r.shape
    x, y = (o + (np.arange(n) + 0.5) * r.res for o, n in ((r.x0, nx), (r.y0, ny)))
    left = r.mask & (res.passes == 0) & ((x > 17) & (x < 25)) & ((y > 2.5) & (y < 5))[:, None]
    put("cpneckarea", left.sum() * r.res ** 2, "{:.1f}")
    run, best = np.zeros(nx, int), 0
    for row in left:
        run = (run + 1) * row
        best = max(best, int(run.max()))
    put("cpneckwidth", best * r.res, "{:.1f}")


# ----------------------------------------------------------------- chapter 9

def _small_grid(high=3):
    """The grid worked out by hand in sections 9.3 and 9.4: 8 columns and 5 rows of squares of
    1 m, a wall in column 4 up to the row ``high``, the start (3, 1) and the goal (6, 1)."""
    wall = {(4, r) for r in range(1, high + 1)}
    free = {(c, r) for c in range(1, 9) for r in range(1, 6)} - wall

    def steps(q):
        for dc in (-1, 0, 1):
            for dr in (-1, 0, 1):
                if (dc or dr) and (q[0] + dc, q[1] + dr) in free:
                    yield (q[0] + dc, q[1] + dr), math.hypot(dc, dr)
    return wall, free, steps, (3, 1), (6, 1)


def _small_astar(steps, start, goal, h):
    """A* by hand: expand the waiting square with the least T0 + H, the least H among equal
    sums (the first reached if H is equal too). Returns the costs T0 and the expansions."""
    cost, waiting, runs, n = {start: 0.0}, {start: 0}, [], 0
    while waiting:
        q = min(waiting, key=lambda x: (round(cost[x] + h(x), 9), round(h(x), 9), waiting[x]))
        del waiting[q]
        new = []
        if q != goal:
            for x, c in sorted(steps(q)):
                if cost[q] + c < cost.get(x, math.inf) - 1e-9:
                    cost[x], n = cost[q] + c, n + 1
                    waiting[x] = n
                    new.append(x)
        runs.append((q, cost[q], h(q), new))
        if q == goal:
            break
    return cost, runs


def fig_small_grid():
    """Dijkstra's algorithm (ex:gridhand) and A* (ex:astarhand) on a small grid."""
    from course_numbers import rnd
    from mowersim.paths import by_time
    wall, free, steps, start, goal = _small_grid()

    def distances(steps, source, squares):
        return {q: _small_astar(steps, source, q, lambda x: 0.0)[0][q] for q in squares}

    def octile(q):
        a, b = sorted((abs(q[0] - goal[0]), abs(q[1] - goal[1])))
        return b + (math.sqrt(2) - 1) * a

    def board(ax):
        for c in range(1, 9):
            for r in range(1, 6):
                col = ("#a1887f" if (c, r) in wall else "#a5d6a7" if (c, r) == start
                       else "#ce93d8" if (c, r) == goal else "white")
                ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, fc=col, ec="#9e9e9e", lw=0.6))
        ax.set_xlim(0.45, 8.55)
        ax.set_ylim(0.45, 5.55)
        ax.set_aspect("equal")
        ax.set_xticks(range(1, 9))
        ax.set_yticks(range(1, 6))
        ax.tick_params(labelsize=7, length=0)
        for side in ax.spines.values():
            side.set_visible(False)

    dist = distances(steps, goal, free)
    d = dist[start]
    fig, ax = plt.subplots(figsize=(3.7, 2.4))
    board(ax)
    for q, x in dist.items():
        ax.text(*q, f"{x:.2f}", ha="center", va="center", fontsize=7)
    fig.tight_layout()
    save(fig, "small_grid.pdf")
    put("sgdist", d)
    put("sgtime", d / M.v_mow, "{:.1f}")
    # the transfer of ex:gridhand: 3 m to the side, from north to south; no wall, then a
    # wall one square higher
    R = M.min_radius
    put("sgturn", math.pi * R, "{:.3f}")
    put("sgline", 3 - 2 * R, "{:.3f}")
    free_time = by_time(Pose(3, 1, math.pi / 2), Pose(6, 1, -math.pi / 2), M)[0][0]
    assert abs(free_time - (math.pi * R / M.v_turn + (3 - 2 * R) / M.v_mow)) < 1e-9
    put("sgfree", free_time, "{:.1f}")
    _, f4, steps4, _, _ = _small_grid(4)
    d4 = distances(steps4, goal, [start])[start]
    put("sghighdist", d4)
    put("sghightime", d4 / M.v_mow, "{:.1f}")
    assert d / M.v_mow < free_time < d4 / M.v_mow

    # A* from the start: the table, the order of the expansions
    cost, runs = _small_astar(steps, start, goal, octile)
    assert abs(cost[goal] - d) < 1e-9
    assert all(octile(q) <= dist[q] + 1e-9 for q in free)
    sq = "$({}, {})$".format
    for k, (q, t, h, new) in enumerate(runs, 1):
        put(f"as{k}sq", sq(*q))
        put(f"as{k}t", t)
        put(f"as{k}h", h)
        put(f"as{k}f", t + h)
        put(f"as{k}new", ", ".join(f"{sq(*x)}: {cost_at:.2f}" for x, cost_at in
                                   ((x, t + math.dist(q, x) + octile(x)) for x in new)))
    put("asn", len(runs), "{:d}")
    from_start = distances(steps, start, free)
    put("asdijkstra", sum(x < d - 1e-9 for x in from_start.values()), "{:d}")
    fig, ax = plt.subplots(figsize=(3.7, 2.4))
    board(ax)
    order = {q: k for k, (q, *_) in enumerate(runs, 1)}
    for q, t in cost.items():
        if q in order and q not in (start, goal):
            ax.add_patch(plt.Rectangle((q[0] - 0.5, q[1] - 0.5), 1, 1, fc="#ffe0b2",
                                       ec="#9e9e9e", lw=0.6))
        ax.text(q[0], q[1] - 0.2, f"{t + octile(q):.2f}", ha="center", va="center", fontsize=6.5)
        if q in order:
            ax.text(q[0], q[1] + 0.2, f"{order[q]}", ha="center", va="center", fontsize=8,
                    fontweight="bold", color="#b71c1c")
    fig.tight_layout()
    save(fig, "small_astar.pdf")

    # an estimate that is too large on the square (4, 4)
    big = 7.0
    c2, r2 = _small_astar(steps, start, goal, lambda q: big if q == (4, 4) else octile(q))
    put("asbig", big, "{:.0f}")
    put("asbigtrue", dist[4, 4])
    put("asbigsum", cost[4, 4] + big)
    put("asbigcost", c2[goal])
    put("asbigeps", big - rnd(dist[4, 4], 2))
    put("asbigloss", rnd(c2[goal], 2) - rnd(d, 2))
    assert (4, 4) not in [q for q, *_ in r2]
    assert c2[goal] <= d + big - dist[4, 4]


def _first_expansion(a, b, ck, dist, cell, trace):
    """The ten moves from the start of figure "hybrid", with the cost, the two lengths of the
    heuristic and the sum of each (ex:firstexpansion)."""
    from mowersim.kinematics import Segment, advance
    r, sums = ck.raster, {}
    for back in (False, True):
        for name, f in (("R", -1.0), ("r", -0.5), ("s", 0.0), ("l", 0.5), ("L", 1.0)):
            seg = Segment(f * M.max_curvature, 0.6, reverse=back, mow=False)
            q = advance(a, seg.curvature, seg.signed_length)
            assert ck.free(a, [seg])
            t = 0.6 / (M.v_reverse if back else M.v_mow if f == 0 else M.v_turn)
            t += M.t_shift if back else 0.0
            rs = candidates(q, b, M.min_radius)[0].length * M.min_radius
            g = dist[int((q.y - r.y0) / cell), int((q.x - r.x0) / cell)]
            h = max(rs, g) / M.v_mow
            k = "fx" + ("b" if back else "f") + name
            for key, x in (("t", t), ("rs", rs), ("g", g), ("h", h), ("sum", t + h)):
                put(k + key, x, "{:.3f}")
            sums[k] = t + h, q
    best, q = min(sums.values(), key=lambda x: x[0])
    assert (q.x, q.y) == (trace[1].x, trace[1].y) and best == sums["fxfs"][0]


def fig_hybrid():
    from mowersim.planning.common import Checker
    from mowersim.planning.search import grid_distance, hybrid_astar
    from mowersim.geometry import rectangle as rect
    lawn = Lawn.make(rect(0, 0, 16, 10), holes=[rect(7.5, 0.0001, 8.5, 6.5)])
    ck = Checker(lawn, M, MARGIN)
    a, b = Pose(3, 2, math.pi / 2), Pose(13, 2, -math.pi / 2)
    trace = []
    segs = hybrid_astar(a, b, M, ck, trace=trace)
    dist, k = grid_distance(ck, b)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    r = ck.raster
    cell = r.res * k
    _first_expansion(a, b, ck, dist, cell, trace)
    from mowersim.paths import by_time
    free = by_time(a, b, M)[0][0]
    grid = dist[int((a.y - r.y0) / cell), int((a.x - r.x0) / cell)]
    put("hyfree", free, "{:.1f}")
    put("hygrid", grid)
    put("hygridtime", grid / M.v_mow, "{:.1f}")
    put("hytime", path_time(segs, M.v_mow, M.v_turn, M.v_reverse, M.t_shift), "{:.1f}")
    put("hyn", len(trace), "{:d}")
    assert free > grid / M.v_mow
    ext = (r.x0, r.x0 + dist.shape[1] * cell, r.y0, r.y0 + dist.shape[0] * cell)
    d = np.where(np.isfinite(dist), dist, np.nan)
    im = axes[0].imshow(d, origin="lower", extent=ext, cmap="viridis")
    fig.colorbar(im, ax=axes[0], fraction=0.035, pad=0.02)
    axes[0].set_title("heuristic: grid distance to the goal (m)")
    draw_lawn(axes[1], lawn)
    xs = [p.x for p in trace]
    ys = [p.y for p in trace]
    axes[1].plot(xs, ys, ".", color="#8d6e63", ms=1.5, alpha=0.6)
    _draw_path(axes[1], segs, a, b, f"Hybrid A*: {len(trace)} poses expanded, "
               f"{path_time(segs, M.v_mow, M.v_turn, M.v_reverse, M.t_shift):.1f} s",
               mowers=False)
    for ax in axes:
        ax.add_patch(plt.Rectangle((7.5, 0), 1, 6.5, color="#5d4037", zorder=3))
        ax.plot(*zip(*[(a.x, a.y)]), "o", color="#2e7d32", ms=4, zorder=6)
        ax.plot(*zip(*[(b.x, b.y)]), "o", color="#6a1b9a", ms=4, zorder=6)
        ax.set_xlim(0, 16)
        ax.set_ylim(0, 10)
        ax.set_aspect("equal")
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.subplots_adjust(wspace=0.35)
    save(fig, "hybrid.pdf")


_FINAL = {}


def _final(name):
    from mowersim.planning.planner import plan
    if name not in _FINAL:
        lawn = example_lawns()[name]
        traj, info = plan(lawn, M)
        _FINAL[name] = (lawn, traj, info, evaluate(lawn, M, traj))
        print(name, info["pattern"], info.get("compared"), _FINAL[name][3].as_dict(), flush=True)
    return _FINAL[name]


def numbers_order():
    """The optimal order of the cells against the greedy one (section 9.5)."""
    from mowersim.planning.planner import plan
    errors = []                            # planned - estimated, where Hybrid A* is needed
    for name, pattern in (("garden", "skip"), ("garden", "adjacent"), ("l_shape", "skip")):
        lawn = example_lawns()[name]
        out = {}
        for order in ("optimal", "greedy"):
            traj, info = plan(lawn, M, pattern=pattern, order=order)
            out[order] = (info["transfer_estimate"], evaluate(lawn, M, traj).time,
                          info["time_estimate"])
            late = [(g, t) for g, t in info["transfers"] if abs(t - g) > 1e-6]
            errors += [t - g for g, t in late]
            if order == "optimal" and (name, pattern) == ("garden", "adjacent"):
                for (guess, planned), i in zip(late, ("one", "two"), strict=True):
                    put(f"ordlateguess{i}", guess, "{:.1f}")
                    put(f"ordlatetime{i}", planned, "{:.1f}")
                put("ordlatesum", sum(t - g for g, t in late), "{:.0f}")
            elif (name, pattern) == ("garden", "skip") and order == "greedy":
                (guess, planned), = late
                put("ordlategreedyguess", guess, "{:.1f}")
                put("ordlategreedytime", planned, "{:.1f}")
            else:
                assert not late                # the cost is the time of the plan
                assert abs(out[order][1] - info["time_estimate"]) < 1e-6
        k = f"ord{name}{pattern}"
        (eo, to, co), (eg, tg, cg) = out["optimal"], out["greedy"]
        put(k + "estopt", eo, "{:.1f}")
        put(k + "estgreedy", eg, "{:.1f}")
        put(k + "timeopt", to / 60)
        put(k + "timegreedy", tg / 60)
        put(k + "costgain", cg - co, "{:.0f}")      # what the recursion expects to gain
    put("ordlatecount", {1: "one", 2: "two", 3: "three", 4: "four"}[len(errors)])
    put("ordlatemin", min(errors), "{:.0f}")
    put("ordlatemax", max(errors), "{:.0f}")
    # how much the four ways of mowing a cell differ, on the garden's final plan
    from mowersim.planning.common import Checker
    from mowersim.planning.planner import cell_ways
    lawn, traj, info, res = _final("garden")
    ck = Checker(lawn, M, MARGIN)
    spreads = []
    for c in info["cells"]:
        times = [w.time for w in cell_ways(c, M, info["pattern"], 0.05, False, ck)]
        spreads.append(max(times) - min(times))
    put("waysmax", max(spreads), "{:.0f}")


def numbers_l_shape():
    """The L-shape followed through the steps of the planner (ex:lsteps): order with jumps."""
    from mowersim.paths import end_directions
    from mowersim.planning.common import Checker, connect
    from mowersim.planning.headland import link_rings
    from mowersim.planning.planner import TransferCost, cell_ways, greedy_order, plan
    lawn, traj, info, res = _final("l_shape")
    assert info["pattern"] == "skip"
    other = plan(lawn, M, pattern="adjacent")[0]
    put("lsother", evaluate(lawn, M, other).time / 60)
    ck = Checker(lawn, M, MARGIN)
    cost, ways = TransferCost(M, ck), [cell_ways(c, M, "skip", 0.05, False, ck)
                                       for c in info["cells"]]
    seq = info["sequence"]
    assert [i for i, _ in seq] == [1, 0]             # the left cell, then the right one
    rings = link_rings(info["headland"].rings, M, ck)
    start = rings.end
    assert end_directions(rings.segments)[1] is False    # it ends forward
    total = info["time_estimate"]
    t_cells = [ways[i][a].time for i, a in seq]
    t_trans = [t for t, _ in info["transfers"]]
    put("lsendx", start.x, "{:.1f}")
    put("lsendy", start.y, "{:.1f}")
    put("lsheadland", total - sum(t_cells) - sum(t_trans), "{:.1f}")
    put("lspassesleft", info["plans"][0][1].passes, "{:d}")
    put("lspassesright", info["plans"][1][1].passes, "{:d}")
    left, right = ([w.time for w in ways[i]] for i in (1, 0))
    assert max(left) - min(left) < 0.01
    put("lstleft", left[0], "{:.1f}")
    put("lstrightmin", min(right), "{:.1f}")
    put("lstrightmax", max(right), "{:.1f}")
    pairs = [(start, w.entry, w.first, False) for ws in ways for w in ws]
    pairs += [(v.exit, w.entry, w.first, v.last) for i in (0, 1) for v in ways[i]
              for w in ways[1 - i]]
    put("lspairs", len(pairs), "{:d}")
    put("lsdirect", sum(connect(p, q, M, ck, mow=False, before=b, after=a) is not None
                        for p, q, a, b in pairs), "{:d}")
    put("lstrone", t_trans[0], "{:.1f}")
    put("lstrtwo", t_trans[1], "{:.1f}")
    put("lscells", sum(t_cells) + sum(t_trans), "{:.1f}")
    put("lstotal", total, "{:.1f}")
    assert abs(total - res.time) < 1e-6
    # the greedy order
    gseq, gtotal = greedy_order(start, ways, cost, False)
    (i, a), (j, b) = gseq
    assert (i, j) == (0, 1)
    put("lsgone", cost(start, ways[i][a].entry, False, ways[i][a].first), "{:.1f}")
    put("lsgcellone", ways[i][a].time, "{:.1f}")
    put("lsgtwo", cost(ways[i][a].exit, ways[j][b].entry, ways[i][a].last, ways[j][b].first),
        "{:.1f}")
    put("lsgcelltwo", ways[j][b].time, "{:.1f}")
    put("lsgcells", gtotal, "{:.1f}")


def numbers_more_rings():
    """One headland pass more than the least number (section 9.5): the faster of the two
    orders of the passes in each case, as for the plans of figure "final"."""
    from mowersim.planning.planner import plan
    for name in ("rectangle", "l_shape", "garden"):
        lawn, traj, info, res = _final(name)
        put(f"ring{name}n", info["headland_passes"], "{:d}")
        best = None
        for pattern, least in (("adjacent", 2), ("skip", 3)):
            t, i = plan(lawn, M, pattern=pattern, headland_passes=least + 1)
            r = evaluate(lawn, M, t)
            assert i["failures"] == 0 and r.collisions == 0
            print(name, pattern, least + 1, r.as_dict(), flush=True)
            if (name, pattern) == ("garden", "skip"):
                put("ringgardenskiptime", r.time / 60)
                assert abs(r.time - i["time_estimate"]) < 1e-6
                # with a margin of 5 cm, a cell whose only pass is a point: one stop is
                # not in the cost (after prop:costistime)
                tp, ip = plan(lawn, M, pattern=pattern, headland_passes=4, margin=0.05)
                assert any(sum(sg.length for sg in pp.trajectory.segments)
                           - sum(sg.length for sg in pp.transfer.segments) < 1e-6
                           for _, pp in ip["plans"])
                assert all(abs(g - p) < 1e-9 for g, p in ip["transfers"])
                assert abs(evaluate(lawn, M, tp).time - ip["time_estimate"]
                           - M.t_shift) < 1e-6
            if best is None or r.time < best[0].time:
                best = r, i
        r, i = best
        put(f"ring{name}pattern", i["pattern"])
        put(f"ring{name}more", i["headland_passes"], "{:d}")
        put(f"ring{name}time", r.time / 60)
        put(f"ring{name}cut", 100 * r.coverage, "{:.2f}")
        put(f"ring{name}cutleast", 100 * res.coverage, "{:.2f}")
        for k, x, j in (("least", res, info), ("more", r, i)):
            put(f"ring{name}passes{k}", j["passes"], "{:d}")


def numbers_free():
    """The bulb turn can be faster than every Reeds-Shepp word (section 4.4), and the same
    loop with a straight line on each side of its middle arc faster than every candidate:
    the free time of a transfer is not a lower bound (section 9.3)."""
    from mowersim.kinematics import Segment
    from mowersim.paths import drive, fastest, reaches
    delta = 2.5
    a, b = Pose(0.0, 0.0, 0.0), Pose(0.0, delta, math.pi)
    speeds = (M.v_mow, M.v_turn, M.v_reverse, M.t_shift)
    put("bulbdelta", delta, "{:.1f}")
    put("bulbfasttime", path_time(fastest(a, b, M, reverse=False), *speeds))
    put("bulbrstime", min(path_time(w.segments(M.min_radius), *speeds)
                          for w in candidates(a, b, M.min_radius)))
    R, chi, deg = M.min_radius, math.acos((2 * M.min_radius + delta) / (4 * M.min_radius)), 15
    put("bulbwdeg", math.degrees(chi), "{:.1f}")
    c1 = math.radians(deg)
    line = ((4 * math.cos(c1) - 2) * R - delta) / (2 * math.sin(c1))
    loop = [Segment(-1 / R, c1 * R), Segment(0.0, line), Segment(1 / R, (math.pi + 2 * c1) * R),
            Segment(0.0, line), Segment(-1 / R, c1 * R)]
    assert c1 < chi and reaches(a, b, loop), drive(a, loop)
    assert path_time(loop, *speeds) < path_time(fastest(a, b, M), *speeds)
    put("loopdeg", deg, "{:d}")
    put("loopline", line, "{:.3f}")
    put("looparcs", (math.pi + 4 * c1) * R, "{:.3f}")
    put("looptime", path_time(loop, *speeds))


def fig_final():
    fig, axes = plt.subplots(3, 2, figsize=(7.2, 9.4),
                             gridspec_kw={"height_ratios": [12, 20, 21]})
    for row, name in enumerate(("rectangle", "l_shape", "garden")):
        lawn, traj, info, res = _final(name)
        d = res.as_dict()
        draw_lawn(axes[row, 0], lawn)
        draw_trajectory(axes[row, 0], traj, lw=0.8)
        for rank, (c, _) in enumerate(info["plans"]):
            q = c.polygon.representative_point()
            axes[row, 0].text(q.x, q.y, f"{rank + 1}", fontsize=8, ha="center", va="center",
                              color="white", zorder=9, fontweight="bold",
                              bbox=dict(boxstyle="circle,pad=0.2", fc="#37474f", ec="none"))
        draw_coverage(axes[row, 1], res, lawn)
        k = f"fin{name}"
        put(k + "cells", len(info["cells"]), "{:d}")
        put(k + "cut", 100 * res.coverage, "{:.1f}")
        put(k + "coll", res.collisions, "{:d}")
        put(k + "time", res.time / 60)
        put(k + "bound", res.lower_bound / M.v_mow / 60)
        put(k + "eta", res.efficiency, "{:.3f}")
        put(k + "pattern", info["pattern"])
        put(k + "hl", info["headland_passes"], "{:d}")
        put(k + "dirs", ", ".join(f"{math.degrees(c.theta):.0f}°" for c in info["cells"]))
        axes[row, 0].set_title(f"{nice(name)}: {info['pattern']}, {len(info['cells'])} cell"
                               f"{'s' if len(info['cells']) > 1 else ''}")
        axes[row, 1].set_title(f"cut {d['coverage_%']}%, {d['collisions']} collisions, "
                               f"{d['time_min']} min, η = {d['efficiency']}")
        for ax in axes[row]:
            ax.tick_params(labelsize=7)
    fig.tight_layout(h_pad=1.5)
    fig.savefig(OUT / "final.png", dpi=80)          # for the README
    save(fig, "final.pdf")


def fig_breakdown():
    from mowersim.planning.planner import time_breakdown
    names = ("rectangle", "l_shape", "garden")
    parts = (("passes", "straight, blades on", "#43a047"),
             ("arcs", "arcs, blades on", "#fb8c00"),
             ("reverse", "reverse, blades off", "#8e24aa"),
             ("transfers", "transfers, blades off", "#9e9e9e"),
             ("stops", "changes of direction", "#e53935"))
    fig, ax = plt.subplots(figsize=(7.2, 2.4))
    tr, rv = [], []
    for y, name in enumerate(names):
        lawn, traj, info, res = _final(name)
        b = time_breakdown(traj, M)
        total = sum(b.values())
        tr.append(100 * b["transfers"] / total)
        rv.append(100 * b["reverse"] / total)
        if name == "garden":
            put("bdgardenarcsstops", (b["arcs"] + b["stops"]) / 60, "{:.1f}")
            put("bdgardentotal", total / 60, "{:.1f}")
        left = 0.0
        for key, label, color in parts:
            w = b[key] / 60
            ax.barh(y, w, left=left, color=color, label=label if y == 0 else None)
            if w > 0.6:
                ax.text(left + w / 2, y, f"{w:.1f}", ha="center", va="center", fontsize=7,
                        color="white")
            left += w
        lb = res.as_dict()["lower_bound_m"] / M.v_mow / 60
        ax.plot([lb, lb], [y - 0.4, y + 0.4], color="k", lw=1.5,
                label="lower bound" if y == 0 else None)
    put("bdtransfersmin", math.floor(min(tr)), "{:d}")
    put("bdtransfersmax", math.ceil(max(tr)), "{:d}")
    put("bdreversemin", math.floor(min(rv)), "{:d}")
    put("bdreversemax", math.ceil(max(rv)), "{:d}")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([nice(n) for n in names])
    ax.invert_yaxis()
    ax.set_xlabel("time (min)")
    ax.legend(fontsize=7, ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.0),
              frameon=False, handlelength=1.2, columnspacing=1.0)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    save(fig, "breakdown.pdf")


# ---------------------------------------------------------------- chapter 10

def _profile(segs):
    """Distance along the path and curvature, as steps (for plotting)."""
    s, k = [0.0], [segs[0].curvature]
    for sg in segs:
        s += [s[-1], s[-1] + sg.length]
        k += [sg.curvature, sg.curvature]
    return np.array(s[1:]), np.array(k[1:])


def fig_clothoid():
    from mowersim.planning.swaths import fastest_turn
    d, sp = M.deck_offset, M.cutting_width - 0.05
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.2),
                            gridspec_kw=dict(height_ratios=[1.0, 1.25]))
    axes = axs.T                                    # a row: the path, its curvature
    for col, jump in enumerate((1, 4)):
        a, b = Pose(0, 0, 0), Pose(2 * d, jump * sp, math.pi)
        raw = fastest_turn(M, jump * sp)
        smo = fastest_turn(M, jump * sp, smooth=True)
        if jump == 4:                               # the first arc at full lock
            full = [abs(abs(g.curvature) - M.max_curvature) < 1e-9 for g in smo]
            i = full.index(True)
            k = i
            while k < len(smo) and full[k]:
                k += 1
            put("clfulllock", 100 * sum(g.length for g in smo[i:k]), "{:.0f}")
        ax = axes[0, col]
        sm = Trajectory(a, raw).sample(0.02)
        ax.plot(sm.x, sm.y, color="0.55", lw=1.2, ls="--", label="arcs and lines")
        _draw_path(ax, smo, a, b, f"{'next pass' if jump == 1 else 'four passes over'}: "
                   f"{path_time(raw, M.v_mow, M.v_turn, M.v_reverse, M.t_shift):.2f} s "
                   f"→ {path_time(smo, M.v_mow, M.v_turn, M.v_reverse, M.t_shift):.2f} s",
                   mowers=False)
        ax.title.set_fontsize(9)
        ax.tick_params(labelsize=7)
        lo, hi = ax.get_ylim()
        ax.set_ylim(min(lo, -0.3), hi)              # room for the label "start"
        ax.legend(fontsize=7, loc="lower right")
        ax = axes[1, col]
        for segs, style, label in ((raw, dict(color="0.55", ls="--"), "arcs and lines"),
                                   (smo, dict(color="#1565c0"), "with ramps")):
            x, k = _profile(segs)
            ax.plot(x, k, lw=1.3, label=label, **style)
        cusp = np.cumsum([sg.length for sg in smo])[:-1][
            [smo[i].reverse != smo[i + 1].reverse for i in range(len(smo) - 1)]]
        for c in cusp:
            ax.axvline(c, color="k", lw=0.6, ls=":")
        ax.set_xlabel("distance driven (m)", fontsize=9)
        ax.set_ylabel("curvature (1/m)", fontsize=9)
        ax.set_title(f"curvature, {'next pass' if jump == 1 else 'four passes over'}",
                     fontsize=9)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="center",
                  bbox_to_anchor=(0.24, 0.2) if jump == 1 else (0.66, 0.35))
        ax.tick_params(labelsize=7)
    fig.tight_layout(w_pad=0.8)
    save(fig, "clothoid.pdf")


def fig_smooth_turns():
    from mowersim.planning.swaths import fastest_turn, turn_ahead, turn_time
    sp = M.cutting_width - 0.05
    j = np.arange(1, 11)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for smooth, style, label in ((False, dict(color="0.5", ls="--", marker="o"),
                                  "arcs and lines"),
                                 (True, dict(color="#1565c0", marker="s"), "with ramps")):
        axes[0].plot(j, [turn_time(M, k * sp, smooth=smooth) for k in j], ms=3.5, label=label,
                     **style)
        axes[1].plot(j, [turn_ahead(M, k * sp, smooth=smooth) for k in j], ms=3.5, label=label,
                     **style)
    from mowersim.planning.swaths import min_forward_jump
    jf = min_forward_jump(M, sp)
    dt = [turn_time(M, k * sp, smooth=True) - turn_time(M, k * sp) for k in j]
    da = [turn_ahead(M, k * sp, smooth=True) - turn_ahead(M, k * sp) for k in j]
    put("smturn3p", np.mean([x for k, x in zip(j, dt) if k < jf]), "{:.1f}")
    put("smturnfwd", np.mean([x for k, x in zip(j, dt) if k >= jf]), "{:.1f}")
    put("smturnroom", np.mean(da), "{:.1f}")
    jump = written("defaults", "shortjump")    # the jump of chapter 7
    assert not any(sg.reverse for sg in fastest_turn(M, jump, smooth=True))
    put("smlooptime", turn_time(M, jump, smooth=True))
    put("smahead3p", turn_ahead(M, sp, smooth=True), "{:.3f}")
    put("smaheadfwd", max(turn_ahead(M, jf * sp, smooth=True),
                          turn_ahead(M, (jf + 1) * sp, smooth=True)), "{:.3f}")
    for key in ("3p", "fwd"):                       # the headland passes with ramps
        a = float(NUMS[_GROUP[0]][f"smahead{key}"])
        c1 = lateral_half_width(M) + MARGIN + 0.05
        put(f"smhl{key}", 1 + math.ceil((a + MARGIN - round(M.deck_offset + M.blade_radius + c1
                                                     + M.cutting_width / 2, 2))
                                        / round(sp, 2)), "{:d}")
    axes[0].set_ylabel("time of the fastest turn (s)")
    axes[1].set_ylabel(r"$a_{\mathrm{turn}}$ (m)")
    for ax in axes:
        ax.set_xlabel(f"jump (passes, $\\lambda$ = {sp:.2f} m)")
        ax.set_xticks(j)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    save(fig, "smooth_turns.pdf")


_SMOOTH = {}
_KEPT: dict[str, float] = {}


def _smooth_plan(name):
    from mowersim import smooth as sm
    from mowersim.planning.planner import plan
    if name not in _SMOOTH:
        lawn = example_lawns()[name]
        # record the length of the parts that each smoothing keeps as planned
        whole, part, calls = sm.smooth, sm._smooth_part, []

        def smooth(*args, **kwargs):
            calls.append([None, 0.0])
            calls[-1][0], stats = whole(*args, **kwargs)
            return calls[-1][0], stats

        def smooth_part(pose, run, *args, **kwargs):
            stats = args[6]
            before = stats.failed
            segs = part(pose, run, *args, **kwargs)
            if segs is run and stats.failed == before + 1:
                calls[-1][1] += sum(sg.length for sg in run)
            return segs
        sm.smooth, sm._smooth_part = smooth, smooth_part
        try:
            traj, info = plan(lawn, M, smooth=True)
        finally:
            sm.smooth, sm._smooth_part = whole, part
        _KEPT[name] = next(kept for t, kept in calls if t is traj)
        _SMOOTH[name] = (lawn, traj, info, evaluate(lawn, M, traj))
        from mowersim.planning.planner import time_breakdown
        from mowersim.smooth import curvature_jumps
        res = _SMOOTH[name][3]
        k = f"sm{name}"
        st = info["smooth_stats"]
        if _GROUP[0] == "ch10":         # chapter 11 drives this plan: one file per number
            put(k + "cut", 100 * res.coverage, "{:.1f}")
            put(k + "time", res.time / 60)
            put(k + "coll", res.collisions, "{:d}")
            put(k + "jumps", curvature_jumps(traj.segments, M), "{:d}")
            put(k + "keptparts", st.failed, "{:d}")
            put(k + "pattern", info["pattern"])
            put(k + "hl", info["headland_passes"], "{:d}")
            put(k + "segments", len(traj.segments), "{:d}")
        print(name, info["pattern"], info["compared"], info["headland_passes"],
              info["smooth_stats"], "jumps", curvature_jumps(traj.segments, M),
              {k: round(v / 60, 2) for k, v in time_breakdown(traj, M).items()},
              _SMOOTH[name][3].as_dict(), flush=True)
    return _SMOOTH[name]


def fig_smooth_plans():
    for name in ("rectangle", "l_shape", "garden"):  # the table of section 10.5
        t_arcs = _final(name)[3].time
        t_ramps = _smooth_plan(name)[3].time
        put(f"sm{name}cost", 100 * (t_ramps - t_arcs) / t_arcs, "{:.0f}")
        shown = [round(100 * p(name)[3].coverage, 1) for p in (_final, _smooth_plan)]
        put(f"sm{name}lost", shown[0] - shown[1], "{:.1f}")          # as in the table
    ratios = []                                     # height / width of each lawn
    for name in ("rectangle", "l_shape", "garden"):
        ext = np.ptp(_smooth_plan(name)[0].outer, axis=0)
        ratios.append(ext[1] / ext[0])
    fig, axes = plt.subplots(3, 2, figsize=(7.2, 3.6 * sum(ratios) + 1.2),
                             gridspec_kw={"height_ratios": ratios})
    for row, name in enumerate(("rectangle", "l_shape", "garden")):
        lawn, traj, info, res = _smooth_plan(name)
        d = res.as_dict()
        draw_lawn(axes[row, 0], lawn)
        draw_trajectory(axes[row, 0], traj, lw=0.8)
        draw_coverage(axes[row, 1], res, lawn)
        axes[row, 0].set_title(f"{nice(name)}: {info['pattern']}, {info['headland_passes']} "
                               f"headland passes")
        axes[row, 1].set_title(f"cut {d['coverage_%']}%, {d['collisions']} collisions, "
                               f"{d['time_min']} min")
        for ax in axes[row]:
            ax.tick_params(labelsize=7)
    fig.tight_layout(h_pad=1.5)
    save(fig, "smooth_plans.pdf")


def numbers_smooth():
    """Where the cost of the ramps comes from (section 10.5): the plan without ramps
    with as many headland passes, the plan of chapter 9 smoothed afterwards, and the
    parts of the garden's path left without ramps, driven by the controller."""
    from mowersim.follow import Follower, follow
    from mowersim.planning.common import Checker
    from mowersim.planning.planner import plan
    from mowersim.smooth import smooth
    for name in ("rectangle", "l_shape", "garden"):
        lawn, ramps, info, res = _smooth_plan(name)
        traj, _ = plan(lawn, M, pattern=info["pattern"],
                       headland_passes=info["headland_passes"])
        same = evaluate(lawn, M, traj)
        put(f"sm{name}samecut", 100 * same.coverage, "{:.1f}")
        put(f"sm{name}sametime", same.time / 60)
        put(f"sm{name}samecost", 100 * (res.time - same.time) / same.time, "{:.0f}")
        for key, checker in (("free", None), ("after", Checker(lawn, M, margin=MARGIN))):
            traj, stats = smooth(_final(name)[1], M, checker)
            after = evaluate(lawn, M, traj)
            put(f"sm{name}{key}cut", 100 * after.coverage, "{:.1f}")
            put(f"sm{name}{key}time", after.time / 60)
            put(f"sm{name}{key}coll", after.collisions, "{:d}")
            print(name, key, after.as_dict(), stats, flush=True)
    lawn, ramps, info, res = _smooth_plan("garden")
    put("smgardenkeptshare", 100 * _KEPT["garden"] / sum(sg.length for sg in ramps.segments),
        "{:.0f}")
    run = follow(ramps, M, Follower(controller="feedback"))
    put("smgardenstray", 100 * np.max(run.errors), "{:.0f}")
    put("smgardenstraycoll", evaluate(lawn, M, run.trajectory).collisions, "{:d}")
    # why the distance to the planned path is limited: the second ring round the tree
    from mowersim.planning.headland import plan_headland
    from mowersim.smooth import MAX_SHIFT, path_distance
    # planned for a margin of 5 cm: with the default one, the smoothed path leaves the lawn
    ck, tree = Checker(lawn, M, margin=0.05), np.array([10.5, 12.5])

    def reach(r):
        s = r.trajectory.sample(0.1)
        return float(np.hypot(s.x - tree[0], s.y - tree[1]).max())
    ring = max((r for r in plan_headland(lawn, M, passes=3, checker=ck, margin=0.05).rings
                if r.closed and reach(r) < 4), key=reach)
    far, _ = smooth(ring.trajectory, M, ck, max_shift=math.inf)
    kept, stats = smooth(ring.trajectory, M, ck)
    assert ck.free(far.start, far.segments) and stats.failed == 1
    put("smlimit", MAX_SHIFT, "{:.1f}")
    put("smtreelen", ring.trajectory.length)
    put("smtreefar", far.length, "{:.1f}")
    put("smtreedist", path_distance(ring.start, ring.segments, far.segments), "{:.1f}")
    # at the corners of the rectangle, where the code does not limit it
    lawn = example_lawns()["rectangle"]
    ck, moved = Checker(lawn, M, margin=MARGIN), []
    for r in plan_headland(lawn, M, passes=4, checker=ck).rings:
        ramps, _ = smooth(r.trajectory, M, ck)
        moved.append(path_distance(r.start, r.segments, ramps.segments))
    put("smcornerfirst", moved[0])
    put("smcornerother", 100 * max(moved[1:]), "{:.0f}")


def numbers_garden_jumps():
    """The jumps of curvature left on the path of the garden (section 10.5): most are at
    a very short line between two arcs; the largest one is an S without a line."""
    from mowersim.smooth import sharpness
    segs = [sg for sg in _smooth_plan("garden")[1].segments if sg.length > 1e-9]
    jumps = [(a, b) for a, b in zip(segs, segs[1:]) if a.reverse == b.reverse
             and abs(b.curvature - a.curvature) > sharpness(M, b.reverse) * 0.15]
    assert len(jumps) == int(NUMS[_GROUP[0]]["smgardenjumps"])
    put("gjshort", sum(any(sg.curvature == 0 and sg.length < 0.05 for sg in j)
                       for j in jumps), "{:d}")
    a, b = max(jumps, key=lambda j: abs(j[1].curvature - j[0].curvature))
    print("largest jump", a, b, "at", sum(sg.length for sg in segs[:segs.index(b)]))
    jump = abs(b.curvature - a.curvature)
    put("gjfrom", a.curvature)
    put("gjto", b.curvature)
    put("gjjump", jump)
    assert a.reverse and b.reverse and abs(a.length - b.length) < 1e-6
    put("gjneed", jump / sharpness(M, b.reverse))
    put("gjlen", b.length)
    # that jump joins the two pieces of the first headland pass, which has a break
    lawn, traj, info, _ = _smooth_plan("garden")
    first = info["headland"].rings[0].pieces
    assert len(first) == 2
    before = sum(sg.length for sg in segs[:segs.index(a)])
    piece = sum(sg.length for sg in first[0][1])
    assert piece < before < piece + 2
    put("gjpiece", piece, "{:.1f}")
    # the largest stray of the controller (numbers_smooth): on the arc at full lock after
    # the first ring round the tree, which is kept as planned
    from mowersim.follow import Follower, follow, pieces
    run = follow(traj, M, Follower(controller="feedback"))
    k = int(np.argmax(run.errors))
    j = int(run.piece[k])                 # k - j: the end of each piece has no segment
    pose = Trajectory(traj.start, run.trajectory.segments[:k - j]).end
    pc, before = pieces(traj, M), 0.0
    for x in pc[:j]:
        before += x.s[-1]
    i = int(np.argmin((pc[j].x - pose.x) ** 2 + (pc[j].y - pose.y) ** 2))
    at, s, last = before + pc[j].s[i], 0.0, None
    for n, sg in enumerate(segs):         # the last segment that mows before the stray
        if s > at:
            break
        if sg.mow:
            last = n, s + sg.length
        s += sg.length
    n, s = last
    lock = next(sg for sg in segs[n + 1:] if abs(sg.curvature) > 0.999 * M.max_curvature
                and sg.length > 1)
    assert segs[n + 1].curvature == 0 and segs[n].curvature < 0 < lock.curvature
    put("gjtreek", segs[n].curvature)
    put("gjtreeneed", -segs[n].curvature / sharpness(M))
    put("gjtreeline", segs[n + 1].length, "{:.1f}")
    put("gjtreelock", lock.length, "{:.1f}")
    put("gjtreeat", at - s, "{:.0f}")
    # the mower leaves the lawn beside the first manoeuvre only
    dist = np.cumsum([sg.length for sg in run.trajectory.segments])
    early = Trajectory(traj.start, run.trajectory.segments[:int(np.searchsorted(dist, 8.0))])
    assert (evaluate(lawn, M, early).collisions
            == evaluate(lawn, M, run.trajectory).collisions
            == int(NUMS[_GROUP[0]]["smgardenstraycoll"]))
    put("gjoutstray", 100 * max(e for e, x in zip(run.errors, np.r_[0, dist]) if x < 8),
        "{:.0f}")


def numbers_far_turn():
    """The plan of the rectangle smoothed without a collision test (section 10.5): the
    adjustment of one turn ends on a path with two very long lines."""
    from mowersim.smooth import SmoothStats, _smooth_part, _split, end_pose
    lawn, traj, _, _ = _final("rectangle")
    runs = _split([sg for sg in traj.segments if sg.length > 1e-9], 1.5)
    pose, worst, stats = traj.start, None, SmoothStats(0, 0, 0)
    for k, run in enumerate(runs):
        new = _smooth_part(pose, run, M, None, None if k == 0 else 0.0,
                           None if k == len(runs) - 1 else 0.0, 12, 0.3, stats)
        length = [sum(sg.length for sg in x) for x in (run, new)]
        if worst is None or length[1] - length[0] > worst[0]:
            worst = length[1] - length[0], length, run, new, pose
        pose = end_pose(pose, run)
    _, length, run, new, pose = worst
    assert [sg.curvature > 0 for sg in run] == [False, True, False, True, False]
    lines = [sg.length for sg in new if sg.curvature == 0]
    put("ftplan", length[0], "{:.0f}")
    put("ftlen", length[1], "{:.0f}")
    put("ftlineold", run[0].length, "{:.1f}")
    assert len(lines) == 2 and abs(lines[0] - lines[1]) < 1
    put("ftline", min(lines), "{:.0f}")
    x = Trajectory(pose, new).sample(0.1).x
    put("ftout", float(np.max(x)) - lawn.outer[:, 0].max(), "{:.0f}")
    put("ftcoll", evaluate(lawn, M, Trajectory(pose, new)).collisions, "{:d}")
    fig, ax = plt.subplots(figsize=(7.2, 1.5))
    draw_lawn(ax, lawn)
    for segs, color, name in ((new, "#ef6c00", "after the adjustment"),
                              (run, "#1565c0", "planned")):
        smp = Trajectory(pose, segs).sample(0.05)
        ax.plot(smp.x, smp.y, color=color, lw=1.2, label=name)
    ax.plot([smp.x[0], smp.x[-1]], [smp.y[0], smp.y[-1]], "o", color="#c62828", ms=3,
            zorder=5)
    ax.set_xlim(-1, 119)
    ax.set_ylim(-1, 13)
    ax.set_aspect("equal")
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=7, loc="lower right", ncol=2, frameon=False)
    fig.tight_layout()
    save(fig, "far_turn.pdf")


# ---------------------------------------------------------------- chapter 11

def numbers_following():
    """The examples by hand of chapter 11: a pass driven without feedback, the errors
    and the two commands at one position, a few steps of the feedback, what the
    distances of the two controllers change, the bands of two passes."""
    from dataclasses import replace

    from course_numbers import OVERLAP, rnd
    from mowersim.follow import Follower, follow
    from mowersim.kinematics import Segment
    from mowersim.planning.swaths import fastest_turn
    rad, L, w = math.radians, M.wheelbase, M.cutting_width

    # sec:openloop: a pass of 15 m, heading 1 degree off or steering 0.5 degree off
    s, slope, koff = 15.0, rnd(math.sin(rad(1)), 4), rnd(math.tan(rad(0.5)) / L, 5)
    put("fwslope", slope, "{:.4f}")
    put("fwheadend", 100 * s * slope, "{:.0f}")
    put("fwheadgap", OVERLAP / slope, "{:.1f}")
    put("fwkoff", koff, "{:.5f}")
    put("fwRoff", 1 / koff, "{:.0f}")
    put("fwoffend", 100 * (1 - math.cos(koff * s)) / koff, "{:.0f}")
    put("fwoffgap", math.sqrt(2 * OVERLAP / koff), "{:.1f}")
    put("fwoffstay", 100 * koff, "{:.1f}")            # prop:steeringoffset, l_s = 1 m
    put("fwoffstaytwo", 100 * koff * 4, "{:.1f}")     # l_s = 2 m

    # ex:position: path along (0.8, 0.6) from the origin, mower at (3.88, 3.16, 30 deg)
    t, P, th = np.array([0.8, 0.6]), np.array([3.88, 3.16]), rad(30)
    n = np.array([-t[1], t[0]])
    e_y = float(P @ n)
    e_th = th - math.atan2(t[1], t[0])
    assert abs(P @ t - 5) < 1e-9 and abs(e_y - 0.2) < 1e-9
    sin_e = rnd(math.sin(e_th), 4)
    put("fwref", math.degrees(math.atan2(t[1], t[0])))
    put("fwethdeg", math.degrees(e_th))
    put("fwethrad", e_th, "{:.3f}")
    put("fwsin", sin_e, "{:.4f}")

    def steer(kappa):
        return math.degrees(math.atan(L * kappa))
    # ex:feedbackstep: the feedback there, l_s = 1 m
    kfb = rnd(-e_y - 2 * sin_e, 3)
    put("fwkheading", -2 * sin_e, "{:.3f}")
    put("fwkfb", kfb, "{:.3f}")
    put("fwdfb", steer(kfb), "{:.1f}")
    dpar = steer(-e_y)
    put("fwdpar", dpar, "{:.1f}")
    per = M.max_steer_rate_deg * Follower().dt
    put("fwperstep", per, "{:.1f}")
    steps = math.ceil(-dpar / per)
    put("fwsteps", steps, "{:d}")
    put("fwstepst", steps * Follower().dt)
    put("fwstepsm", steps * Follower().dt * M.v_mow)
    # ex:goalstep: pure pursuit there, with the lookahead distance of straight lines
    # and with that of arcs
    for key, ld in (("", rnd(Follower().lookahead * M.v_mow / M.v_turn, 2)),
                    ("arc", Follower().lookahead)):
        gx, gy = ld * t - e_y * n
        a1, a2 = rnd(gx * math.cos(th), 4), rnd(gy * math.sin(th), 4)
        b1, b2 = rnd(gx * math.sin(th), 4), rnd(gy * math.cos(th), 4)
        b, l2 = b2 - b1, rnd(ld ** 2 + e_y ** 2, 3)
        k = rnd(2 * b / l2, 3)
        for name, val, f in (("x", gx, 3), ("y", gy, 3), ("aone", a1, 4), ("atwo", a2, 4),
                             ("a", a1 + a2, 4), ("bone", b1, 4), ("btwo", b2, 4),
                             ("b", b, 4), ("lsq", l2, 3), ("k", k, 3), ("d", steer(k), 1)):
            if key == "" or name in ("b", "lsq", "k", "d"):
                put(f"fwg{key}{name}", val, "{:.%df}" % f)

    # tab. of sec:feedback: from 0.3 m, parallel, l_s = 1 m, the curvature held over
    # 0.5 m: correction of the lateral error alone (A), of both errors (B)
    for key, gain in (("A", 0.0), ("B", 2.0)):
        e, h = 0.3, 0.0
        for i in range(5):
            k = rnd(-e - gain * h, 3)
            put(f"fw{key}e{i}", e, "{:.3f}")
            put(f"fw{key}h{i}", h, "{:.3f}")
            put(f"fw{key}k{i}", k, "{:.3f}")
            if (key, i) == ("A", 3):
                put("fwAdeg", math.degrees(h), "{:.0f}")
            e, h = rnd(e + 0.5 * h + 0.125 * k, 3), rnd(h + 0.5 * k, 3)
    # the same without steps: (0.3 + 0.3 s) exp(-s)
    for i in (1, 2, 3, 5):
        put(f"fwcrit{i}", 100 * 0.3 * (1 + i) * math.exp(-i), "{:.1f}")
    # fig:damping: damping coefficients 1/2 and 2
    om = math.sqrt(0.75)
    put("fwunder", 30 * math.exp(-0.5 * math.pi / om), "{:.1f}")
    a, b = 2 - math.sqrt(3), 2 + math.sqrt(3)
    put("fwover", 30 * (b * math.exp(-5 * a) - a * math.exp(-5 * b)) / (b - a), "{:.1f}")
    ld = Follower().lookahead * M.v_mow / M.v_turn      # prop:pursuitline
    put("fwppover", 30 * math.exp(-math.pi), "{:.1f}")
    put("fwppovers", math.pi * ld, "{:.1f}")
    run = follow(Trajectory(Pose(0, 0, 0), [Segment(0.0, 20.0)]), M,
                 Follower(controller="pure_pursuit"), start=Pose(0.0, -0.3, 0.0))
    put("fwppoversim", 100 * run.trajectory.sample(0.02).y.max(), "{:.1f}")

    # the path of fig:controllers with other distances l_s and l_0, from the path and
    # from 0.3 m to its right: largest distance to the path in the turn
    segs = [Segment(0.0, 6.0)] + fastest_turn(M, 4 * (w - OVERLAP), smooth=True) + [
        Segment(0.0, 6.0)]
    end = 6.0 + sum(sg.length for sg in segs[1:-1])
    for ctrl, name, values in (("feedback", "settle", (0.5, 1.0, 2.0)),
                               ("pure_pursuit", "lookahead", (0.4, 0.8, 1.2, 1.6))):
        for v in values:
            for key, y0 in (("on", 0.0), ("off", -0.3)):
                run = follow(Trajectory(Pose(0, 0, 0), segs), M,
                             Follower(controller=ctrl, **{name: v}), start=Pose(0.0, y0, 0.0))
                s = np.cumsum([0.0] + [g.length for g in run.trajectory.segments])
                s = s[:len(run.errors)]
                put(f"fw{name}{int(round(10 * v))}{key}",
                    100 * run.errors[(s >= 6.0) & (s <= end)].max(), "{:.1f}")

    # a straight path of 30 m, l_s = 0.5 m: the swings with the steering rate of the
    # mower, and with twice this rate
    for key, rate in (("", 1), ("fast", 2)):
        mower = replace(M, max_steer_rate_deg=rate * M.max_steer_rate_deg)
        run = follow(Trajectory(Pose(0, 0, 0), [Segment(0.0, 30.0)]), mower,
                     Follower(settle=0.5), start=Pose(0.0, -0.3, 0.0))
        far = run.trajectory.sample(0.02).y.max()   # beyond the path, on the other side
        put(f"fwswing{key}", far if rate == 1 else 100 * far, "{:.1f}")

    # two passes in cm: errors -3 and 4 (gap), then 3 and 4 (none)
    half, lam = 100 * w / 2, 100 * (w - OVERLAP)
    put("fwhalf", half, "{:.1f}")
    put("fwlam", lam, "{:.0f}")
    put("fwtwofrom", lam - half, "{:.1f}")
    put("fwoneto", half - 3, "{:.1f}")
    put("fwtwostart", lam - half + 4, "{:.1f}")
    put("fwonetob", half + 3, "{:.1f}")
    put("fwdeckone", 100 * M.deck_offset * math.sin(rad(1)), "{:.1f}")


def _runs_clear(job):
    """Clearance (m) of one simulated run of the plan of the rectangle with ramps."""
    from mowersim.follow import Follower, follow
    lawn, traj, pos, head, seed = job
    return _clearance(lawn, follow(traj, M, Follower(noise_pos=pos, noise_heading_deg=head,
                                                     seed=seed)).trajectory)


def numbers_margin_runs():
    """Section "Choosing the margin": a hundred runs at each level of error. The margin a
    run needs is the default one minus its smallest clearance."""
    from multiprocessing import Pool
    lawn, traj = _smooth_plan("rectangle")[:2]
    with Pool(2) as pool:
        for pos, head in ((0.02, 0.5), (0.05, 1.0), (0.10, 2.0)):
            clear = np.sort(pool.map(_runs_clear, [(lawn, traj, pos, head, k)
                                                   for k in range(100)]))
            need, k = 100 * (MARGIN - clear), f"mr{int(round(100 * pos))}"
            put(k + "median", float(np.median(need)), "{:.0f}")
            put(k + "ninety", float(np.sort(need)[94]), "{:.0f}")   # 95 runs need less
            put(k + "max", float(need.max()), "{:.0f}")
            put(k + "off", int((clear < 0).sum()), "{:d}")
            print(pos, "needed margins (cm)", np.round(np.sort(need)[::-1], 1).tolist(),
                  flush=True)


def numbers_margins():
    """Section "Choosing the margin": what the errors of the pose move at the front
    corner, the tilt of an antenna, and the plans of the example lawns with a smaller
    and a larger margin than the default one."""
    from mowersim.planning.planner import plan
    rad, front = math.radians, M.wheelbase + M.front_overhang
    put("mgheadhalf", 100 * front * math.sin(rad(0.5)), "{:.1f}")
    put("mgheadone", 100 * front * math.sin(rad(1.0)), "{:.1f}")
    put("mgtilt", 150 * math.sin(rad(3.0)), "{:.1f}")
    put("mgtiltone", 150 * math.sin(rad(1.0)), "{:.1f}")
    for cm in (5, 25):
        put(f"mgstrip{cm}", M.deck_margin + cm / 100 + 0.05)
        for name in ("rectangle", "l_shape", "garden"):
            lawn = example_lawns()[name]
            traj, info = plan(lawn, M, margin=cm / 100)
            res = evaluate(lawn, M, traj)
            assert res.collisions == 0
            put(f"mg{name}{cm}cut", 100 * res.coverage, "{:.1f}")
            put(f"mg{name}{cm}time", res.time / 60)
            print(name, cm, info["pattern"], 100 * res.coverage, res.time / 60, flush=True)


def fig_controllers():
    """Feedback and pure pursuit from an initial offset, through a forward turn."""
    from mowersim.follow import Follower, follow
    from mowersim.kinematics import Segment
    from mowersim.planning.swaths import fastest_turn
    sp = M.cutting_width - 0.05
    segs = [Segment(0.0, 6.0)] + fastest_turn(M, 4 * sp, smooth=True) + [Segment(0.0, 6.0)]
    ref = Trajectory(Pose(0, 0, 0), segs)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [1.1, 1]})
    sm = ref.sample(0.02)
    axes[0].plot(sm.x, sm.y, color="0.4", lw=2.5, alpha=0.4, label="path")
    zoom = axes[0].inset_axes([0.47, 0.3, 0.4, 0.33])  # the entry of the turn, enlarged
    zoom.plot(sm.x, sm.y, color="0.4", lw=2.5, alpha=0.4)
    for ctrl, color, label in (("feedback", "#1565c0", "feedback ($\\ell_s$ = 1 m)"),
                               ("pure_pursuit", "#ef6c00", "pure pursuit ($\\ell_0$ = 0.8 m)")):
        run = follow(ref, M, Follower(controller=ctrl), start=Pose(0.0, -0.3, 0.0))
        ex = run.trajectory.sample(0.02)
        axes[0].plot(ex.x, ex.y, color=color, lw=1.2, label=label)
        zoom.plot(ex.x, ex.y, color=color, lw=1.2)
        travelled = np.cumsum([0.0] + [sg.length for sg in run.trajectory.segments])
        dist = travelled[:len(run.errors)]
        axes[1].plot(dist, run.errors * 100, color=color, lw=1.2, label=label)
        turn = (dist >= 6.0) & (dist <= 6.0 + sum(sg.length for sg in segs[1:-1]))
        put(f"ctrlturn{'fb' if ctrl == 'feedback' else 'pp'}", 100 * run.errors[turn].max(),
            "{:.1f}")
    axes[0].set_aspect("equal")
    zoom.set_xlim(6.0, 7.6)
    zoom.set_ylim(-0.05, 0.75)
    zoom.set_aspect("equal")
    zoom.set_xticks([])
    zoom.set_yticks([])
    axes[0].indicate_inset_zoom(zoom, edgecolor="0.4")
    axes[0].legend(fontsize=7, loc="center left", bbox_to_anchor=(0.0, 0.5))
    axes[0].set_title("from 0.3 m to the right of the path")
    axes[1].set_xlabel("distance driven (m)")
    axes[1].set_ylabel("distance to the path (cm)")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=7)
    for ax in axes:
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    save(fig, "controllers.pdf")


def _clearance(lawn, traj, spacing=0.05):
    """Smallest signed distance from the mower's outline to the border along the
    trajectory (negative: the outline is off the lawn), in metres."""
    import shapely
    from mowersim.planning.common import lawn_polygon
    poly = lawn_polygon(lawn)
    edge = poly.boundary
    pts = M.footprint_points(spacing)
    smp = traj.sample(spacing)
    best = math.inf
    for x, y, th in zip(smp.x, smp.y, smp.theta):
        w = np.c_[x + np.cos(th) * pts[:, 0] - np.sin(th) * pts[:, 1],
                  y + np.sin(th) * pts[:, 0] + np.cos(th) * pts[:, 1]]
        g = shapely.points(w)
        d = shapely.distance(g, edge)
        inside = shapely.contains_xy(poly, w[:, 0], w[:, 1])
        best = min(best, float(np.min(np.where(inside, d, -d))))
    return best


def _straight_errors(traj, run):
    """The steps of a run on the straight mowing stretches driven forward: one row
    per step, with the index of the stretch, its length, its heading, the lateral
    position of its line, and for the deck centre the coordinate along the stretch
    (in the direction of the heading, from the origin) and the lateral error
    e_y + d sin(e_theta), all from the driven (true) poses.

    The closest point of the path is searched forward only, as in ``follow``: the
    path crosses itself in the turns, and the closest point of the whole piece can
    then be on another part of the path."""
    from mowersim.follow import pieces
    from mowersim.kinematics import advance
    from mowersim.paths import pify
    d = M.deck_offset
    pose, idx, segs, rows = traj.start, 0, run.trajectory.segments, []
    for p_i, pc in enumerate(pieces(traj, M)):
        n = int((run.piece == p_i).sum())
        straight = (pc.curvature == 0) & pc.mow & (not pc.reverse)
        stretch = 1000 * p_i + np.cumsum(np.r_[0, np.diff(straight.astype(int)) != 0])
        length = {int(k): np.ptp(pc.s[stretch == k]) for k in np.unique(stretch)}
        i = 0
        for j in range(n):
            w = slice(i, i + 200)
            i += int(np.argmin((pc.x[w] - pose.x) ** 2 + (pc.y[w] - pose.y) ** 2))
            if straight[i] and 0 < i < len(pc.s) - 1:
                ux, uy = math.cos(pc.theta[i]), math.sin(pc.theta[i])
                e = -uy * (pose.x - pc.x[i]) + ux * (pose.y - pc.y[i])
                e += d * math.sin(pify(pose.theta - pc.theta[i]))
                along = ux * pose.x + uy * pose.y + d * math.cos(pose.theta - pc.theta[i])
                rows.append((stretch[i], length[int(stretch[i])], pc.theta[i],
                             -uy * pc.x[i] + ux * pc.y[i], along, e))
            if j < n - 1:
                sg = segs[idx]
                pose = advance(pose, sg.curvature, sg.signed_length)
                idx += 1
    return np.array(rows)


def _gaps(rows, step=0.05):
    """For the pairs of neighbouring straight passes (parallel stretches longer than
    3 m, whose planned bands overlap by the default overlap), sampled every ``step``
    metres where both are driven: the width of the gap between the two cut bands
    (negative: overlap)."""
    from course_numbers import OVERLAP
    w = M.cutting_width
    passes = []
    for k in np.unique(rows[:, 0]):
        q = rows[rows[:, 0] == k]
        if q[0, 1] > 3:
            passes.append(q)
    out = []
    for i, p in enumerate(passes):
        th, c = p[0, 2], p[:, 3].mean()
        for q in passes[i + 1:]:
            same = math.cos(q[0, 2] - th)
            sign = 1.0 if same > 0 else -1.0        # driven the same way or the other way
            lam = sign * q[:, 3].mean() - c
            if abs(same) < 0.9999 or abs(w - abs(lam) - OVERLAP) > 0.01:
                continue
            a, b = p[np.argsort(p[:, 4])], q[np.argsort(sign * q[:, 4])]
            sa, sb = a[:, 4], sign * b[:, 4]
            g = np.arange(max(sa[0], sb[0]), min(sa[-1], sb[-1]), step)
            apart = sign * np.interp(g, sb, b[:, 5]) - np.interp(g, sa, a[:, 5])
            out.append(abs(lam) + math.copysign(1.0, lam) * apart - w)
    return np.concatenate(out)


def _follow_table(name="rectangle"):
    from mowersim.follow import Follower, follow
    lawn, traj, info, res = _smooth_plan(name)
    put("followplancut", 100 * res.coverage, "{:.1f}")
    put("followplantime", res.time / 60)
    put("followplanclear", 100 * _clearance(lawn, traj), "{:.1f}")
    cuts, times = [], []
    rows = []
    for ctrl in ("feedback", "pure_pursuit"):
        for pos, head in ((0.0, 0.0), (0.02, 0.5), (0.05, 1.0), (0.10, 2.0)):
            stats, gaps, deck = [], [], []
            for seed in range(3):
                run = follow(traj, M, Follower(controller=ctrl, noise_pos=pos,
                                               noise_heading_deg=head, seed=seed))
                r = evaluate(lawn, M, run.trajectory)
                e = run.errors
                stats.append((np.sqrt((e ** 2).mean()), np.percentile(e, 95), e.max(),
                              r.coverage, r.collisions, run.time / 60,
                              _clearance(lawn, run.trajectory)))
                if ctrl == "feedback" and pos in (0.02, 0.05):
                    rows_s = _straight_errors(traj, run)
                    deck.append(np.sqrt((rows_s[:, 5] ** 2).mean()))
                    gaps.append(_gaps(rows_s))
                cuts.append(r.coverage)
                times.append(run.time / 60)
            st = np.array(stats)
            m = st.mean(axis=0)
            rows.append((ctrl, pos, head, *m))
            k = f"fol{'fb' if ctrl == 'feedback' else 'pp'}{int(round(100 * pos))}"
            put(k + "rms", 100 * m[0], "{:.1f}")
            put(k + "pninefive", 100 * m[1], "{:.1f}")
            put(k + "max", 100 * st[:, 2].max(), "{:.1f}")
            put(k + "clear", 100 * st[:, 6].min(), "{:+.1f}")
            put(k + "clearv", 100 * st[:, 6].min(), "{:.1f}")
            put(k + "coll", m[4], "{:.0f}")
            if ctrl == "feedback" and pos in (0.02, 0.05):
                put(k + "deck", 100 * np.mean(deck), "{:.1f}")
                g = np.concatenate(gaps)
                put(k + "gap", 100 * (g > 0).mean(), "{:.1f}")
                print("gaps", pos, "narrower than 2 cm:", (g[g > 0] < 0.02).mean(),
                      "per run", [round(100 * float((x > 0).mean()), 2) for x in gaps])
            print(f"{name} {ctrl:12s} {pos:.2f} {head:.1f}  rms {100 * m[0]:.1f} cm  p95 "
                  f"{100 * m[1]:.1f}  max mean {100 * m[2]:.1f} max {100 * st[:, 2].max():.1f}"
                  f"  cut {100 * m[3]:.2f}% [{100 * st[:, 3].min():.2f}, "
                  f"{100 * st[:, 3].max():.2f}]  collisions {m[4]:.0f} "
                  f"{st[:, 4].astype(int).tolist()}  {m[5]:.2f} min [{st[:, 5].min():.2f}, "
                  f"{st[:, 5].max():.2f}]  clearance {[round(100 * c, 1) for c in st[:, 6]]} cm"
                  f"  (plan {100 * res.coverage:.2f}%)", flush=True)
    from scipy.stats import norm
    for p in (2, 5):                                # the example of the gaps
        s = float(NUMS[_GROUP[0]][f"folfb{p}rms"])
        from course_numbers import OVERLAP
        z = 100 * OVERLAP / (math.sqrt(2) * s)
        put(f"gapzfb{p}", z)
        put(f"gappfb{p}", 100 * norm.cdf(-z), "{:.0f}")
        put(f"overlapfb{p}", math.sqrt(2) * norm.ppf(0.99) * s, "{:.1f}" if p == 2 else "{:.0f}")
        sd = float(NUMS[_GROUP[0]][f"folfb{p}deck"])  # at the deck, on the straight passes
        zd = 100 * OVERLAP / (math.sqrt(2) * sd)
        put(f"gapzdeck{p}", zd)
        put(f"gappdeck{p}", 100 * norm.cdf(-zd), "{:.3f}" if p == 2 else "{:.0f}")
        put(f"overlapdeck{p}", math.sqrt(2) * norm.ppf(0.99) * sd, "{:.1f}")
    put("followcutmin", 100 * min(cuts), "{:.1f}")
    put("followcutmax", 100 * max(cuts), "{:.1f}")
    put("followtimemin", min(times))
    put("followtimemax", max(times))
    put("followruns", len(cuts), "{:d}")
    return rows


def fig_following():
    from mowersim.follow import Follower, follow
    lawn, traj, info, res = _smooth_plan("rectangle")
    _follow_table("rectangle")
    run = follow(traj, M, Follower(noise_pos=0.05, noise_heading_deg=1.0, seed=0))
    r = evaluate(lawn, M, run.trajectory)
    d = r.as_dict()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
    draw_lawn(axes[0], lawn)
    draw_trajectory(axes[0], run.trajectory, lw=0.7)
    draw_coverage(axes[1], r, lawn)
    axes[0].set_title("driven with 5 cm and 1° of noise")
    axes[1].set_title(f"cut {d['coverage_%']}% (plan {100 * res.coverage:.2f}%), "
                      f"{d['collisions']} collisions")
    for ax in axes:
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    save(fig, "following.pdf")


# ---------------------------------------------------------------- chapter 12

@contextmanager
def _spy_turns(log):
    """Record in ``log``, for every turn between two passes of ``plan_passes``: its time,
    the length given up on the passes, the end of the pass before, the start of the pass
    after, and the lengths of the two passes."""
    from unittest import mock

    import mowersim.planning.search as H
    import mowersim.planning.swaths as S
    join, astar = S.join, H.hybrid_astar

    def spy_join(end, last, p_start, h, length, *args, **kwargs):
        r = join(end, last, p_start, h, length, *args, **kwargs)
        if r is not None:                  # else a search follows, recorded below
            log.append((r[0].time, r[1] + r[2], end, Pose(*p_start, h), r[0].segments))
        return r

    def spy_astar(a, b, mower, checker, before=False, after=False, **kwargs):
        path = astar(a, b, mower, checker, before=before, after=after, **kwargs)
        if path is not None:
            t = path_time(path, M.v_mow, M.v_turn, M.v_reverse, M.t_shift, before, after)
            log.append((t, 0.0, a, b, path))
        return path
    with mock.patch.object(S, "join", spy_join), mock.patch.object(H, "hybrid_astar", spy_astar):
        yield


# ex:onecell and ex:onefeatures: five passes one spacing apart, a side at 45 degrees
ONE_CELL = [(4.55, 0), (6, 0), (6, 4.55), (0, 4.55)]


def fig_one_cell():
    """One cell with an oblique side, planned: the path, the time of each turn, and why
    the last one is slow. The numbers of ex:onecell, each from the rounded ones before."""
    from course_numbers import rnd
    from mowersim.planning.common import Checker, connect, footprint_samples
    from mowersim.planning.learn import cell_time
    from mowersim.planning.swaths import swaths
    cell, log = ShPolygon(ONE_CELL), []
    band = cell.buffer(2.12, join_style="mitre")
    with _spy_turns(log):
        t = cell_time(cell, 0.0, M)
    sw = swaths(cell, 0.0, M)
    lengths = [round(float(np.linalg.norm(x.b - x.a)), 3) for x in sw]
    total, one = round(sum(lengths), 3), rnd(turn_time_next(), 2)
    for i, v in enumerate(lengths):
        put(f"oclen{i + 1}", v, "{:.3f}")
    put("oclen", total, "{:.3f}")
    turns, mow = rnd(4 * one, 2), rnd(total / M.v_mow, 2)
    est = rnd(mow + turns, 2)
    put("ocmow", mow)
    put("octurns", turns)
    put("ocest", est)
    short = [x[1] for x in log]
    assert len(log) == 4 and short[:3] == [0, 0, 0] and short[3] > 0
    put("ocshort", 100 * short[3], "{:.0f}")
    real = [rnd(x[0], 2) for x in log]
    for i, v in enumerate(real):
        put(f"octurn{i + 1}", v)
    put("ocdriven", total - short[3], "{:.3f}")
    put("ocplanmow", rnd((total - short[3]) / M.v_mow, 2))
    put("ocplanturns", sum(real))
    plan = rnd(rnd((total - short[3]) / M.v_mow, 2) + sum(real), 2)
    assert abs(plan - t) < 0.006
    put("ocplan", plan)
    put("ocdiff", plan - est)
    put("ocerr", 100 * (plan - est) / plan, "{:.1f}")
    # the last turn: the fastest word, which the checker refuses, where it goes farthest out
    _, _, a, b, segs = log[3]
    free = connect(a, b, M, None)
    put("ocfree", free.time)
    put("ocfirst", free.segments[0].length)
    put("ocfirstplain", log[0][4][0].length)
    lawn = Lawn.make(np.asarray(band.exterior.coords)[:-1], check=False)
    checker = Checker(lawn, M, MARGIN)
    assert not checker.free(a, free.segments)
    smp, pts = Trajectory(a, free.segments).sample(0.01), footprint_samples(M, 0.05)
    # signed distances to the oblique edge and to the top of the band, positive outside
    n = -np.array([1.0, 1.0]) / math.sqrt(2)
    edge = max(float(np.dot(n, q)) for q in band.exterior.coords)
    out = [max(float((x * n[0] + y * n[1]) + (np.c_[
        math.cos(h) * pts[:, 0] - math.sin(h) * pts[:, 1],
        math.sin(h) * pts[:, 0] + math.cos(h) * pts[:, 1]] @ n).max()) - edge, -9)
        for x, y, h in zip(smp.x, smp.y, smp.theta)]
    top = band.bounds[3]
    up = [float((y + math.sin(h) * pts[:, 0] + math.cos(h) * pts[:, 1]).max()) - top
          for y, h in zip(smp.y, smp.theta)]
    print("one cell: refused word beyond the oblique edge / the top by", max(out), max(up))
    # inside the band, but nearer to the upper border than the margin
    assert max(out) < -MARGIN < max(up) < 0
    put("ocnear", -100 * max(up), "{:.0f}")
    i = int(np.argmax(up))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw={"width_ratios": [1.45, 1]})
    for ax in axes:
        ax.fill(*band.exterior.xy, color="#e0e0e0")
        ax.plot(*band.exterior.xy, color="k", lw=0.9)
        ax.fill(*cell.exterior.xy, color="#c8e6c9", ec="#2e7d32", lw=0.8)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.axis("off")
    ends = [Pose(float(x.a[0]) - M.deck_offset, float(x.a[1]), 0.0) for x in sw]
    traj = Trajectory(ends[0])
    # the plan itself, pass and turn after pass and turn
    for k, x in enumerate(lengths):
        cut = short[3] if k == 4 else 0.0
        traj.then(0.0, x - cut, mow=True)
        if k < 4:
            traj.extend(log[k][4])
    draw_trajectory(axes[0], traj, lw=1.1)
    for k, (x, y) in enumerate(((7.3, 0.55), (1.0, 1.75), (7.3, 2.4), (-0.8, 3.65))):
        axes[0].text(x, y, f"{real[k]:.2f} s", fontsize=7, ha="center", va="center", zorder=9,
                     color="#c62828" if k == 3 else "k",
                     bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
    ax = axes[1]
    ax.plot(*band.buffer(-MARGIN, join_style="mitre").exterior.xy, "k--", lw=0.7)
    ax.plot(smp.x, smp.y, color="#ef6c00", lw=1.6, zorder=4)
    draw_mower(ax, M, Pose(smp.x[i], smp.y[i], smp.theta[i]), alpha=0.35, ref_point=True,
               zorder=3)
    for x in sw[3:]:
        ax.plot([x.a[0], x.b[0]], [x.a[1], x.b[1]], color="#1565c0", lw=1.0)
    ax.set_xlim(-3.2, 3.6)
    ax.set_ylim(1.9, 7.1)
    ax.set_title(f"the last turn as a word of {free.time:.2f} s, refused", fontsize=8)
    axes[0].set_title(f"the plan: {plan:.2f} s", fontsize=8)
    fig.tight_layout(w_pad=2)
    save(fig, "one_cell.pdf")


def _learned():
    """The 500 examples of chapter 12 (features, planned times, estimates), the model
    fitted on the first 400, and the turns of the 100 others."""
    if not _LEARNED:
        from mowersim.planning import learn
        cell_time, turns = learn.cell_time, []

        def recorded(*args, **kwargs):
            log: list = []
            with _spy_turns(log):
                t = cell_time(*args, **kwargs)
            if t is not None:
                turns.append(log)
            return t
        learn.cell_time = recorded
        x, y, e = learn.dataset(500, M, seed=0)
        learn.cell_time = cell_time
        assert len(turns) == 500
        _LEARNED.update(x=x, y=y, e=e, model=learn.fit(x[:400], y[:400]), turns=turns[400:])
    return _LEARNED


_LEARNED: dict = {}


def numbers_turns():
    """What the estimate misses on the 100 test cells: the few slow turns."""
    from mowersim.planning.common import connect
    d, one = _learned(), turn_time_next()
    log = [x for turns in d["turns"] for x in turns]
    t = np.array([x[0] for x in log])
    free = np.array([connect(x[2], x[3], M, None).time for x in log])
    missing = float((d["y"] - d["e"])[400:].sum())
    slow = t - one > 3
    put("lrnturns", len(t), "{:d}")
    put("lrnturnsnear", int((np.abs(t - one) < 0.5).sum()), "{:d}")
    put("lrnturnslow", int(slow.sum()), "{:d}")
    put("lrnturnslowtime", float(np.median(t[slow])), "{:.0f}")
    put("lrnturnslowshare", 100 * float((t - one)[slow].sum()) / missing, "{:.0f}")
    put("lrncellsslow", sum(any(x[0] - one > 3 for x in turns) for turns in d["turns"]), "{:d}")
    print("turns: fastest", t.min() - one, "refused by the boundary", (t - free)[slow].min(),
          "share of the boundary", (t - free).sum() / missing, "slow", np.sort(t[slow]).round(2),
          "shortened", sum(x[1] > 0 for x in log), flush=True)
    assert t.min() > one - 0.1


def numbers_one_model():
    """ex:onefeatures: the features of the cell of ex:onecell, and the time that the
    learned model predicts for it."""
    from mowersim.planning.learn import cell_time, estimate, features
    model = _learned()["model"]
    cell, w = ShPolygon(ONE_CELL), model.weights
    f = features(cell, 0.0, M)
    assert f[0] == 5 and f[3] == 1 and abs(f[4] - 1) < 1e-9
    put("ofjump", f[2])
    put("ofjumpone", f[2] / 4)
    parts = [round(float(v), 1) for v in (w[0], *(w[1:] * f))]
    for i, (v, fmt) in enumerate(zip(w, ("{:.2f}", "{:.2f}", "{:.3f}", "{:.3f}", "{:.2f}",
                                         "{:.2f}"))):
        put(f"ofw{i}", v, fmt)
        put(f"ofp{i}", parts[i], "{:.1f}")
    pred = float(model.predict(f)[0])
    assert abs(sum(parts) - round(pred, 1)) < 1e-6
    put("ofpred", pred, "{:.1f}")
    t = cell_time(cell, 0.0, M)
    put("ofplan", t, "{:.1f}")
    put("oferr", 100 * (t - pred) / t, "{:.1f}")
    # a rectangle with five passes, no slow turn
    rect = ShPolygon([(0, 0), (10, 0), (10, 4.55), (0, 4.55)])
    t, e = cell_time(rect, 0.0, M), estimate(rect, 0.0, M)
    assert abs(t - e) < 0.005 and features(rect, 0.0, M)[0] == 5
    put("ofrectplan", t, "{:.1f}")
    put("ofrectpred", float(model.predict(features(rect, 0.0, M))[0]), "{:.1f}")


def _three_cells(cells):
    """Three of the 60 cells: planned and estimated time of every direction."""
    from mowersim.planning.swaths import swaths
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.3), gridspec_kw={"height_ratios": [1, 1.25]})
    for k, (poly, rows) in enumerate(cells):
        name = "abc"[k]
        rows = sorted(rows)
        t, e = (np.array([row[i] for row in rows]) for i in (0, 1))
        th = [row[2] for row in rows]
        pick = int(e.argmin())
        assert (pick == 0) == (k == 0)
        for key, i in (("best", 0), ("pick", pick)) if pick else (("best", 0),):
            sw = swaths(poly, th[i], M)
            put(f"tc{name}{key}dir", math.degrees(th[i]), "{:.0f}")
            put(f"tc{name}{key}n", len(sw), "{:d}")
            put(f"tc{name}{key}est", e[i], "{:.1f}")
            put(f"tc{name}{key}plan", t[i], "{:.1f}")
            put(f"tc{name}{key}err", 100 * (t[i] - e[i]) / t[i], "{:.1f}")
        if k == 0:                             # the second best direction
            put("tcasecdir", math.degrees(th[1]), "{:.0f}")
            put("tcaseest", e[1], "{:.1f}")
            put("tcasecplan", t[1], "{:.1f}")
        if pick:
            put(f"tc{name}loss", 100 * (t[pick] / t[0] - 1), "{:.1f}")
        ax = axes[0, k]
        ax.fill(*poly.exterior.xy, color="#c8e6c9", ec="#2e7d32", lw=0.8)
        for sw in swaths(poly, th[pick], M):
            ax.plot([sw.a[0], sw.b[0]], [sw.a[1], sw.b[1]], color="#1565c0", lw=0.9)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(f"cell ({name})", fontsize=8)
        ax = axes[1, k]
        n = np.arange(1, len(t) + 1)
        ax.vlines(n, e, t, color="#bdbdbd", lw=1)
        ax.plot(n, t, "o", ms=3.2, color="k", label="planned")
        ax.plot(n, e, "o", ms=3.2, color="#ef6c00", label="estimated")
        ax.plot([n[pick]], [e[pick]], "o", ms=8, mfc="none", mec="#c62828", mew=1.1)
        ax.set_xlabel("directions, fastest plan first", fontsize=7)
        ax.set_xticks([1, 5, 10, 15])
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.3)
    axes[1, 0].set_ylabel("time (s)", fontsize=7)
    axes[1, 0].legend(fontsize=7, loc="upper left")
    fig.tight_layout(w_pad=1.5)
    save(fig, "three_cells.pdf")


def fig_learning():
    from mowersim.planning import learn
    from mowersim.planning.learn import FEATURES, estimate, fit, regret_study
    from mowersim.planning.swaths import turn_time
    x, y, e, model = (_learned()[k] for k in ("x", "y", "e", "model"))
    tr, te = slice(0, 400), slice(400, 500)
    pred = model.predict(x[te])
    err_m = np.abs(pred - y[te]) / y[te]
    err_e = np.abs(e[te] - y[te]) / y[te]
    print("weights", dict(zip(("1",) + FEATURES, np.round(model.weights, 4))))
    print(f"test: estimate {100 * err_e.mean():.2f}% (max {100 * err_e.max():.1f}%), "
          f"model {100 * err_m.mean():.2f}% (max {100 * err_m.max():.1f}%); "
          f"estimate/plan {np.mean(e[te] / y[te]):.3f}", flush=True)
    # the model written per pass, per metre, ...: weights are directly readable
    print("model per unit:", dict(zip(("1",) + FEATURES, np.round(model.weights, 3))))
    put("lrnestmean", 100 * err_e.mean(), "{:.1f}")
    put("lrnestmax", 100 * err_e.max(), "{:.0f}")
    put("lrnmodmean", 100 * err_m.mean(), "{:.2f}")
    put("lrnmodmax", 100 * err_m.max(), "{:.1f}")
    put("lrnestlow", int((e[te] < y[te]).sum()), "{:d}")
    put("lrntest", len(y[te]), "{:d}")
    w = model.weights
    for i, fmt in enumerate(("{:.1f}", "{:.1f}", "{:.2f}", "{:.2f}", "{:.2f}", "{:.2f}")):
        put(f"lrnw{i}", w[i], fmt)
    put("lrnwcell", w[0] - (-turn_time(M, M.cutting_width - 0.05)), "{:.0f}")
    put("lrnturn", turn_time(M, M.cutting_width - 0.05))
    # what each feature brings: the test error of models with the first features only
    for k, word in ((2, "two"), (3, "three")):
        few = fit(x[tr][:, :k], y[tr]).predict(x[te][:, :k])
        put(f"lrnmod{word}", 100 * (np.abs(few - y[te]) / y[te]).mean(), "{:.2f}")
    put("lrnonetrain", int((x[tr][:, 0] == 1).sum()), "{:d}")
    assert int((x[te][:, 0] == 1).sum()) == 0       # the text says none
    # keep the planned time and the estimate of every direction of the 60 cells
    plans: dict = {}
    cell_time = learn.cell_time

    def recorded(poly, theta, *args, **kwargs):
        t = cell_time(poly, theta, *args, **kwargs)
        if t is not None:
            plans.setdefault(poly.wkb, []).append((t, estimate(poly, theta, M), theta))
        return t
    learn.cell_time = recorded
    r = np.array(regret_study(60, model, M))
    learn.cell_time = cell_time
    studied = [(shapely_wkb.loads(k), v) for k, v in plans.items() if len(v) >= 2]
    assert len(studied) == 60
    cells = [np.array(v).T[:2] for _, v in studied]
    put("lrndirsmin", min(len(v) for _, v in studied), "{:d}")
    put("lrndirsmax", max(len(v) for _, v in studied), "{:d}")
    # a cell with large errors and no loss, one with a small loss, the worst one
    worst = max(range(60), key=lambda i: cells[i][0][cells[i][1].argmin()] / cells[i][0].min())
    _three_cells([studied[i] for i in (5, 2, worst)])
    errs = [100 * (e1 - t1) / t1 for t1, e1 in cells]
    put("rgerrspread", np.median([np.ptp(v) for v in errs]), "{:.0f}")
    put("rgmediandir", np.median([100 * (np.median(t1) / t1.min() - 1) for t1, _ in cells]),
        "{:.0f}")
    best, est, mod = r.T
    put("lrncells", len(r), "{:d}")
    for name, v in (("est", est), ("mod", mod)):
        extra = (v - best) / best
        put(f"rg{name}best", int((extra < 1e-9).sum()), "{:d}")
        put(f"rg{name}mean", 100 * extra.mean())
        put(f"rg{name}worst", 100 * extra.max(), "{:.1f}")
    put("rgdiffer", int((np.abs(est - mod) > 1e-9).sum()), "{:d}")
    put("rgmodwins", int((mod < est - 1e-9).sum()), "{:d}")
    for name, v in (("estimate", est), ("model", mod)):
        extra = (v - best) / best
        print(f"{name}: extra {100 * extra.mean():.2f}% on average, worst {100 * extra.max():.1f}%,"
              f" best direction in {(extra < 1e-9).sum()} of {len(r)} cells", flush=True)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    # relative error of each prediction: errors of a few percent are visible
    axes[0].axhline(0, color="k", lw=0.7)
    axes[0].plot(y[te], 100 * (e[te] - y[te]) / y[te], "o", ms=3, color="#ef6c00",
                 label="estimate")
    axes[0].plot(y[te], 100 * (pred - y[te]) / y[te], "s", ms=3, color="#1565c0",
                 label="learned model")
    axes[0].set_xlabel("planned time (s)")
    axes[0].set_ylabel("(predicted − planned) / planned (%)")
    axes[0].set_title("100 test cells")
    axes[0].legend(fontsize=7)
    bins = np.linspace(0, max(1e-3, 100 * ((est - best) / best).max()) + 0.5, 16)
    axes[1].hist([100 * (est - best) / best, 100 * (mod - best) / best], bins=bins,
                 color=["#ef6c00", "#1565c0"], label=["estimate", "learned model"])
    axes[1].set_xlabel("extra time over the best direction (%)")
    axes[1].set_ylabel("cells")
    axes[1].set_title(f"choosing the direction of {len(r)} cells")
    axes[1].legend(fontsize=7)
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    save(fig, "learning.pdf")


def _garden_transfers(lawn, plans):
    """The two plans of the garden for a margin of 5 cm, with the estimate and with search:
    the passes and the transfers between the cells, with their times."""
    # where the labels go: the cells, then the transfers in the order of the drive
    numbers = ((15, 5.6), (29.3, 9.5), (4.5, 10.7), (25.2, 15.6))
    times = dict(estimate=((16.4, 12.2), (26.4, 4.2), (17.6, 13.8), (8.0, 7.4)),
                 search=((12.2, 7.9), (3.4, 7.6), (26.4, 4.2), (19.0, 14.2)))
    box = dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5))
    for ax, how in zip(axes, ("estimate", "search")):
        info = plans[how]
        draw_lawn(ax, lawn, alpha=0.5)
        _fill_cells(ax, info["cells"], swath_lines=True, labels=False)
        for i, (c, q) in enumerate(zip(info["cells"], numbers), 1):
            ax.text(*q, f"{i}: {math.degrees(c.theta):.0f}°", fontsize=7, ha="center",
                    va="center", bbox=box, zorder=9)
        for rank, ((_, pp), (guess, t)) in enumerate(zip(info["plans"], info["transfers"]), 1):
            put(f"st{how}{rank}", t, "{:.1f}")
            smp = Trajectory(pp.trajectory.start, pp.transfer.segments).sample(0.05)
            direct = abs(guess - t) < 1e-6
            color = "k" if direct else "#c62828"
            if not direct:
                put("stguess", guess, "{:.1f}")
            ax.plot(smp.x, smp.y, color=color, lw=1.8, zorder=6)
            ax.plot([smp.x[0]], [smp.y[0]], "o", color=color, ms=3, zorder=6)
            ax.annotate("", xy=(smp.x[-1], smp.y[-1]), xytext=(smp.x[-4], smp.y[-4]), zorder=6,
                        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4))
            ax.text(*times[how][rank - 1], f"{t:.1f} s", color=color, fontsize=7,
                    ha="center", va="center", bbox=box, zorder=9)
        order = ", ".join(str(i + 1) for i, _ in info["sequence"])
        ax.set_title(f"directions by {'the estimate' if how == 'estimate' else 'search'}: "
                     f"order {order}", fontsize=8)
        ax.set_xlim(0, 34)
        ax.set_ylim(0.8, 21.2)
        ax.axis("off")
    fig.tight_layout(w_pad=1.5)
    save(fig, "search_plans.pdf")


def fig_search_plans():
    from mowersim.planning.cells import is_monotone
    from mowersim.planning.common import Checker
    from mowersim.planning.learn import cell_time, estimate
    from mowersim.planning.planner import plan
    from mowersim.planning.swaths import candidate_directions
    # the two lawns, then the garden planned for a margin of 5 cm
    cells, times, plans = {}, {}, {}
    for key, name, margin in (("l_shape", "l_shape", MARGIN), ("garden", "garden", MARGIN),
                              ("gardenfive", "garden", 0.05)):
        lawn = example_lawns()[name]
        checker = Checker(lawn, M, margin=margin)
        for how in ("estimate", "search"):
            traj, info = plan(lawn, M, pattern="adjacent", directions=how, margin=margin)
            cells[key, how], plans[key, how] = info["cells"], info
            r = evaluate(lawn, M, traj)
            dirs = [round(math.degrees(c.theta)) for c in info["cells"]]
            k = f"srch{key}{how}"
            put(k + "dirs", ", ".join(f"{x}°" for x in dirs))
            put(k + "time", r.time / 60)
            times[key, how] = r.time, sum(t for _, t in info["transfers"])
            put(k + "trans", times[key, how][1], "{:.1f}")
            if how == "estimate":               # how far the estimate is from the plan
                errs = [100 * (1 - estimate(c.polygon, c.theta, M)
                               / cell_time(c.polygon, c.theta, M, checker=checker))
                        for c in info["cells"]]
                put(f"srch{key}errmin", min(errs), "{:.1f}")
                put(f"srch{key}errmax", max(errs), "{:.1f}")
                print("errors of the estimate (%)", np.round(errs, 1))
            print(f"{key} {how}: directions {dirs}, cut {100 * r.coverage:.2f}%, "
                  f"{r.time / 60:.2f} min, collisions {r.collisions}", flush=True)
    # what the text says: with the default margin, the same directions; with 5 cm, one cell
    # of the four of the garden turned, and all the transfers of the plan by search direct
    num = NUMS[_GROUP[0]]
    for key in ("l_shape", "garden"):
        assert num[f"srch{key}estimatedirs"] == num[f"srch{key}searchdirs"]
    old_cells, new_cells = cells["gardenfive", "estimate"], cells["gardenfive", "search"]
    turned = [(a, b) for a, b in zip(old_cells, new_cells) if abs(a.theta - b.theta) > 1e-6]
    assert len(old_cells) == len(new_cells) == 4 and len(turned) == 1
    assert all(abs(t - g) < 1e-6 for g, t in info["transfers"])
    # both plans have the same headland: the gain is in the transfers and in the cells
    gain, trans = (x - y for x, y in zip(times["gardenfive", "estimate"],
                                         times["gardenfive", "search"]))
    put("srchgain", gain, "{:.0f}")
    put("srchmore", trans - gain, "{:.0f}")
    (a, b), = turned
    old, new = (cell_time(c.polygon, c.theta, M, checker=checker) for c in (a, b))
    put("srchcellgain", old - new, "{:.1f}")
    put("srchcellold", old, "{:.1f}")
    put("srchcellnew", new, "{:.1f}")
    put("srchcellnum", new_cells.index(b) + 1, "{:d}")
    put("srchcellestold", estimate(a.polygon, a.theta, M), "{:.1f}")
    put("srchcellestnew", estimate(b.polygon, b.theta, M), "{:.1f}")
    # how many plans there are with the default margin: directions of the five cells (those
    # of fig_garden_cells, right), orders and ways
    n = [sum(is_monotone(c.polygon, th) for th in candidate_directions(c.polygon))
         for c in cells["garden", "search"]]
    print("directions of the cells of the garden", n)
    assert len(n) == 5
    for i, v in enumerate(n):
        put(f"srchdirs{i + 1}", v, "{:d}")
    put("srchdirssum", sum(n), "{:d}")

    def thousands(v):
        return f"{v:,}".replace(",", r"\,")
    put("srchdirsprod", thousands(math.prod(n)))
    orders = math.factorial(5) * 4 ** 5
    put("srchorders", thousands(orders))
    every = math.prod(n) * orders
    put("srchplans", every / 1e9, "{:.0f}")
    put("srchyears", thousands(round(int(every * 10 / (365.25 * 86400)), -2)))
    put("srchways", 4 * sum(n), "{:d}")
    # transfer times: from the headland to every way, and between ways of two cells
    put("srchwaytransfers", thousands(round((16 * (sum(n) ** 2 - sum(v * v for v in n))
                                             + 4 * sum(n)) / 1000) * 1000))
    _garden_transfers(lawn, {how: plans["gardenfive", how] for how in ("estimate", "search")})


def numbers_tip_cell():
    """The garden with the default margin: the cell that the estimate gets most wrong, its
    slow turn, and its two fastest directions once planned."""
    from mowersim.planning.cells import best_decomposition, is_monotone
    from mowersim.planning.common import Checker, connect
    from mowersim.planning.headland import plan_headland
    from mowersim.planning.learn import cell_time, estimate
    from mowersim.planning.swaths import candidate_directions
    lawn = example_lawns()["garden"]
    checker = Checker(lawn, M, MARGIN)
    cells = best_decomposition(plan_headland(lawn, M, passes=2, checker=checker).interior, M)

    def planned(c, th):
        return cell_time(c.polygon, th, M, checker=checker)
    c = max(cells, key=lambda c: 1 - estimate(c.polygon, c.theta, M) / planned(c, c.theta))
    log: list = []
    with _spy_turns(log):
        t = planned(c, c.theta)
    slow = [x for x in log if x[0] - turn_time_next() > 3]
    assert len(slow) == 1 and c.polygon.centroid.x < 8
    # the fastest word for this turn is refused: it does not fit
    print("tip cell: slow turn", slow[0][0], "free", connect(*slow[0][2:4], M, None).time)
    assert connect(*slow[0][2:4], M, None).time < slow[0][0] - 3
    times = sorted((v, th) for th in candidate_directions(c.polygon)
                   if is_monotone(c.polygon, th) and (v := planned(c, th)) is not None)
    # the direction of the estimate is the fastest, by more than the error of the estimate
    assert times[0] == (t, c.theta) and times[1][0] - t > t - estimate(c.polygon, c.theta, M)
    put("srchtipnum", cells.index(c) + 1, "{:d}")
    put("srchtipslow", slow[0][0], "{:.1f}")
    put("srchtipplan", t, "{:.1f}")
    put("srchtipnext", times[1][0], "{:.1f}")


def numbers_shorter_passes():
    """The rectangle, in the order with jumps: the turn over the short jump becomes a loop
    when the two passes that it joins are shortened by ``loopshort`` centimetres (chapter
    7). The time gained by the plan; the text says that it does not cut less grass."""
    from dataclasses import replace

    from mowersim.paths import by_time
    lawn, traj, info, res = _plan("rectangle", "skip")
    g, segs = written("ch7", "loopshort") / 100, list(traj.segments)
    n = len(info["passes_plan"].order)
    at = [i for i, x in enumerate(segs) if x.mow and x.curvature == 0 and x.length > 10][-n:]
    (i, j), = [(a, b) for a, b in zip(at, at[1:]) if any(x.reverse for x in segs[a:b])]
    p, q = (Trajectory(traj.start, segs[:k]).end for k in (i + 1, j))
    p, q = (Pose(o.x + d * math.cos(o.theta), o.y + d * math.sin(o.theta), o.theta)
            for o, d in ((p, -g), (q, g)))
    t, word = by_time(p, q, M, before=False, after=False)[0]
    assert word.letters in ("LRL", "RLR")
    loop = [replace(x, mow=True) for x in word.segments(M.min_radius)]
    first, last = (replace(segs[k], length=segs[k].length - g) for k in (i, j))
    r = evaluate(lawn, M, Trajectory(
        traj.start, segs[:i] + [first] + loop + [last] + segs[j + 1:]))
    print(f"shorter passes: loop {t:.2f} s, plan {res.time:.2f} -> {r.time:.2f} s, "
          f"cut {100 * res.coverage:.2f} -> {100 * r.coverage:.2f}%")
    assert r.coverage >= res.coverage and r.collisions == 0
    put("loopgain", res.time - r.time, "{:.1f}")


# ------------------------------------------------------------ chapter 3 (bis)

def linkage_angle(delta_l, L, K, arm):
    """Right wheel angle of a steering trapezoid whose arms point at the middle
    of the rear axle, when the left wheel is turned by delta_l (radians): the
    tie rod keeps its length (a four-bar linkage). K: distance between the
    kingpins."""
    from scipy.optimize import brentq
    kl, kr = np.array([L, K / 2]), np.array([L, -K / 2])
    bl, br = math.atan2(-K / 2, -L), math.atan2(K / 2, -L)

    def end(k, b, d):
        return k + arm * np.array([math.cos(b + d), math.sin(b + d)])
    rod = np.linalg.norm(end(kl, bl, 0) - end(kr, br, 0))
    el = end(kl, bl, delta_l)
    return brentq(lambda d: np.linalg.norm(end(kr, br, d) - el) - rod, -0.5, 1.5)


def fig_linkage():
    """Top view of a steering trapezoid, straight and in a left turn."""
    from course_numbers import LINK_ARM, LINK_K
    L, T, K, arm = M.wheelbase, M.track, LINK_K, LINK_ARM
    kl, kr = np.array([L, K / 2]), np.array([L, -K / 2])
    bl, br = math.atan2(-K / 2, -L), math.atan2(K / 2, -L)
    hub = (T - K) / 2                       # kingpin to wheel centre

    def wheel(ax, k, ang, side, **kw):
        u = np.array([math.cos(ang), math.sin(ang)])
        n = np.array([-u[1], u[0]])
        c = k + side * hub * n
        pts = [c + 0.2 * u + 0.06 * n, c - 0.2 * u + 0.06 * n,
               c - 0.2 * u - 0.06 * n, c + 0.2 * u - 0.06 * n]
        ax.add_patch(plt.Polygon(pts, closed=True, **kw))
        return c

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.7))
    dl = math.radians(30.0)
    dr = linkage_angle(dl, L, K, arm)
    ideal = math.atan(1 / (1 / math.tan(dl) + K / L))
    for ax, (al, ar), title in ((axes[0], (0.0, 0.0), "straight"),
                                (axes[1], (dl, dr), "turning left")):
        ax.plot([0, 0], [-T / 2, T / 2], color="0.5", lw=3, zorder=1)
        for y in (-T / 2, T / 2):
            wheel(ax, np.array([0.0, y - np.sign(y) * hub]), 0.0, np.sign(y),
                  color="0.25")
        ax.plot(0, 0, "ko", ms=4)
        ax.text(-0.05, 0.03, "$P$", ha="right", va="bottom")
        ax.plot([0, L], [0, 0], color="0.8", lw=1, zorder=0)
        ax.plot([L, L], [-K / 2, K / 2], color="0.5", lw=3, zorder=1)
        el = kl + arm * np.array([math.cos(bl + al), math.sin(bl + al)])
        er = kr + arm * np.array([math.cos(br + ar), math.sin(br + ar)])
        for k, e, ang, side in ((kl, el, al, 1), (kr, er, ar, -1)):
            c = wheel(ax, k, ang, side, color="0.25", zorder=2)
            ax.plot(*zip(k, c), color="0.5", lw=2.5, zorder=1)        # stub axle
            ax.plot(*zip(k, e), color="#1565c0", lw=3, solid_capstyle="round",
                    zorder=4)
        ax.plot(*zip(el, er), color="#c62828", lw=2.5, solid_capstyle="round", zorder=4)
        ax.plot(*zip(kl, kr), "o", color="k", ms=5, zorder=5)
        ax.set_title(title)
        ax.set_aspect("equal")
        ax.set_xlim(-0.35, 1.75)
        ax.set_ylim(-0.8, 0.8)
        ax.set_xticks([])
        ax.set_yticks([])
    a = axes[0]
    for k in (kl, kr):                      # the arms aim at P
        a.plot([k[0], 0], [k[1], 0], color="#1565c0", lw=0.8, ls="--", zorder=0)
    mid = kl + 0.5 * arm * np.array([math.cos(bl), math.sin(bl)])
    lab = dict(fontsize=7, arrowprops=dict(arrowstyle="-", lw=0.6))
    a.annotate("kingpin", xy=kl, xytext=(1.3, 0.1), **lab)
    a.annotate("steering arm", xy=mid, xytext=(0.45, 0.62), **lab)
    a.annotate("tie rod", xy=(el[0], 0.12), xytext=(0.55, -0.68), **lab)
    a.annotate("front axle", xy=(L, -0.07), xytext=(1.3, -0.66), **lab)
    a.text(0.03, -0.66, "rear axle", fontsize=7)
    b = axes[1]
    wheel(b, kr, ideal, -1, fill=False, ec="#2e7d32", ls="--", lw=1.2, zorder=6)
    b.text(L + 0.12, K / 2 + 0.3, f"$\\delta_\\ell$ = {math.degrees(dl):.1f}°",
           fontsize=8)
    b.text(L - 1.2, -K / 2 - 0.45,
           f"$\\delta_r$ = {math.degrees(dr):.1f}° (Ackermann: {math.degrees(ideal):.1f}°)",
           fontsize=8)
    fig.tight_layout()
    save(fig, "linkage.pdf")


def fig_disc_cells():
    """The cells whose centre is in a blade's disc, for two positions of the
    disc on the same grid."""
    h, r = 0.05, 0.25
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6))
    g = np.arange(-7, 8)
    for ax, (ox, oy), title in ((axes[0], (0.0, 0.0), "centred on a cell centre"),
                                (axes[1], (0.0, 0.2), "moved up by a fifth of a cell")):
        cx, cy = ox * h, oy * h                       # disc centre
        n = 0
        for i in g:
            for j in g:
                x, y = i * h, j * h                   # cell centre
                inside = (x - cx) ** 2 + (y - cy) ** 2 <= r * r + 1e-12
                n += inside
                ax.add_patch(plt.Rectangle((x - h / 2, y - h / 2), h, h,
                                           fc="#a5d6a7" if inside else "white",
                                           ec="0.75", lw=0.4))
                on = abs((x - cx) ** 2 + (y - cy) ** 2 - r * r) < 1e-9
                ax.plot(x, y, "o", ms=2.6 if on else 1.2,
                        color="#c62828" if on else "0.35", zorder=3)
        ax.add_patch(plt.Circle((cx, cy), r, fill=False, ec="#1565c0", lw=1.4, zorder=4))
        ax.plot(cx, cy, "+", color="#1565c0", ms=7, zorder=4)
        ax.set_title(f"{title}: {n} cells", fontsize=9)
        ax.set_aspect("equal")
        ax.set_xlim(-0.33, 0.33)
        ax.set_ylim(-0.33, 0.33)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    save(fig, "disc_cells.pdf")


def _pose_circles(ax, pose, radius=1.0):
    """The left and right circles of a pose (grey)."""
    for side in (1, -1):
        cx = pose.x - side * radius * math.sin(pose.theta)
        cy = pose.y + side * radius * math.cos(pose.theta)
        ax.add_patch(Circle((cx, cy), radius, fill=False, ec="0.7", lw=0.7, ls="--"))


def fig_dubins_words():
    """The six Dubins words from (0, 0, 0) to (4, 1.5, 60 deg), radius 1."""
    from mowersim.paths import dubins_words, reaches
    a, b = Pose(0, 0, 0), Pose(4, 1.5, math.radians(60))
    words = {w.letters: w for w in dubins_words(b.x, b.y, b.theta)
             if reaches(a, b, w.segments(1.0))}
    best = min(words.values(), key=lambda w: w.length)
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.6))
    for ax, key in zip(axes.ravel(), ["LSL", "RSR", "LSR", "RSL", "RLR", "LRL"]):
        _pose_circles(ax, a)
        _pose_circles(ax, b)
        if key in words:
            w = words[key]
            mark = " (shortest)" if w is best else ""
            _draw_path(ax, w.segments(1.0), a, b, f"{key}: {w.length:.2f}{mark}",
                       mowers=False)
        else:
            _arrow(ax, a, "#2e7d32", "start")
            _arrow(ax, b, "#6a1b9a", "goal")
            ax.set_aspect("equal")
            ax.set_title(f"{key}: does not exist")
            ax.tick_params(labelsize=7)
        ax.set_xlim(-2.6, 6.6)
        ax.set_ylim(-3.2, 4.2)
    fig.tight_layout()
    save(fig, "dubins_words.pdf")


def fig_symmetries():
    """A word, its time flip, its reflection, and both."""
    from mowersim.paths import Word, drive
    base = Word("LSL", (0.9, 1.6, 0.7))
    variants = [
        (base, "original: L+ S+ L+", "#1565c0"),
        (Word("LSL", tuple(-t for t in base.lengths)), "time flip: L− S− L−",
         "#c62828"),
        (Word("RSR", base.lengths), "reflection: R+ S+ R+", "#2e7d32"),
        (Word("RSR", tuple(-t for t in base.lengths)), "both: R− S− R−",
         "#6a1b9a"),
    ]
    from mowersim.kinematics import advance
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    start = Pose(0, 0, 0)
    for w, label, col in variants:
        pts = [(0.0, 0.0)]
        pose = start
        for seg in w.segments(1.0):
            for f in np.linspace(0, 1, 40)[1:]:
                q = advance(pose, seg.curvature, seg.signed_length * f)
                pts.append((q.x, q.y))
            pose = advance(pose, seg.curvature, seg.signed_length)
        pts = np.array(pts)
        ax.plot(pts[:, 0], pts[:, 1], color=col, lw=1.8, label=label,
                ls="--" if w.lengths[0] < 0 else "-")
        g = drive(start, w.segments(1.0))
        ax.annotate("", xy=(g.x + 0.45 * math.cos(g.theta), g.y + 0.45 * math.sin(g.theta)),
                    xytext=(g.x, g.y), arrowprops=dict(arrowstyle="-|>", color=col, lw=1.4))
        ax.plot(g.x, g.y, "o", color=col, ms=4)
        ax.annotate(f"({g.x:.2f}, {g.y:.2f}, {math.degrees(g.theta):.0f}°)", (g.x, g.y),
                    xytext=(-8 if g.x > 0 else 8, -12 if g.y > 0 else 6),
                    textcoords="offset points", ha="right" if g.x > 0 else "left",
                    fontsize=7, color=col)
    ax.annotate("", xy=(0.45, 0), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color="k", lw=1.4))
    ax.plot(0, 0, "ko", ms=4)
    ax.axhline(0, color="0.6", lw=0.6, ls=":")
    ax.axvline(0, color="0.6", lw=0.6, ls=":")
    ax.set_aspect("equal")
    ax.margins(0.12)
    ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False)
    ax.tick_params(labelsize=7)
    fig.tight_layout()
    save(fig, "symmetries.pdf")


def fig_turn_room():
    """How far the mower's footprint goes during the turn into the next pass."""
    from mowersim.demo import front_reach, turn_extent
    from mowersim.mower import to_world
    from mowersim.paths import fastest
    spacing = M.cutting_width - 0.05
    a, b = Pose(0.0, 0.0, 0.0), Pose(0.0, spacing, math.pi)
    segs = fastest(a, b, M)
    traj = Trajectory(a).extend(segs)
    smp = traj.sample(0.02)
    pts = M.footprint_points(0.05)
    world = np.vstack([to_world(pts, x, y, t) for x, y, t in zip(smp.x, smp.y, smp.theta)])
    ahead, above, below = turn_extent(M, spacing)
    put("turnahead", ahead)
    put("turnabove", above)
    put("turnbelow", below)
    put("standing", front_reach(M))
    put("firstpass", below + MARGIN)
    fig, ax = plt.subplots(figsize=(3.6, 3.1))              # drawn at the size it is printed
    ax.plot(world[:, 0], world[:, 1], ",", color="0.78", zorder=1)
    # the outline of the mower at the start, at the cusps and at the end
    from mowersim.kinematics import advance
    poses = [a]
    for seg in segs:
        poses.append(advance(poses[-1], seg.curvature, seg.signed_length))
    green, violet, red = "#2e7d32", "#6a1b9a", "#c62828"
    styles = [(green, "-"), ("0.35", "--"), ("0.35", "--"), (violet, "-")]
    for q, (col, ls) in zip(poses, styles):
        for outline in (M.body_outline(), M.deck_outline()):
            o = to_world(np.vstack([outline, outline[:1]]), q.x, q.y, q.theta)
            ax.plot(o[:, 0], o[:, 1], color=col, lw=1.0, ls=ls, zorder=3)
    # the blades are engaged in the forward arcs: blue, as in the other figures
    draw_trajectory(ax, Trajectory(a).extend(fastest(a, b, M, mow=True)), lw=2.0)
    for q in (poses[0], poses[-1]):
        ax.plot(q.x, q.y, "o", ms=3.5, color="k", zorder=6)
    x0, x1 = -1.65, 2.6
    top, bottom, stand = spacing + above, -below, front_reach(M)
    for y, col, lab in ((0.0, green, "pass"), (spacing, violet, "next pass")):
        ax.plot([x0 - 0.25, x1], [y, y], color=col, lw=0.8, ls="--", zorder=2)
        ax.text(x1 + 0.05, y, lab, color=col, fontsize=8, va="center")
    # how far the footprint goes: ahead (below the drawing), and beyond the two passes
    kw = dict(arrowstyle="<->", lw=0.8, shrinkA=0, shrinkB=0, mutation_scale=8)
    ya, yb = bottom - 0.25, bottom - 0.6
    for x, y in ((0.0, yb), (stand, ya), (ahead, yb)):
        ax.plot([x, x], [y - 0.07, top if x == ahead else spacing / 2], color="k", lw=0.6,
                ls=":", zorder=2)
    for x, y in ((stand, ya), (ahead, yb)):
        ax.annotate("", xy=(x, y), xytext=(0.0, y), arrowprops=dict(color="k", **kw))
        ax.text(x / 2, y, f"{x:.2f} m", fontsize=8, ha="center", va="center",
                bbox=dict(fc="white", ec="none", pad=0.8))
    for y0, y1 in ((0.0, bottom), (spacing, top)):
        ax.plot([x0 - 0.25, ahead], [y1, y1], color=red, lw=0.6, ls=":", zorder=2)
        ax.annotate("", xy=(x0 - 0.15, y1), xytext=(x0 - 0.15, y0),
                    arrowprops=dict(color=red, **kw))
        ax.text(x0 - 0.25, (y0 + y1) / 2, f"{abs(y1 - y0):.2f} m", fontsize=8, color=red,
                ha="right", va="center")
    ax.set_aspect("equal")
    ax.set_xlim(x0 - 1.0, x1 + 0.95)
    ax.set_ylim(yb - 0.12, top + 0.08)
    ax.axis("off")
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    save(fig, "turn_room.pdf")


def _clothoid(k0, sigma, length, x0=0.0, y0=0.0, th0=0.0, n=2000):
    s = np.linspace(0, length, n)
    k = k0 + sigma * s
    th = th0 + k0 * s + sigma * s ** 2 / 2
    ds = s[1] - s[0]
    x = x0 + np.concatenate([[0], np.cumsum((np.cos(th[1:]) + np.cos(th[:-1])) / 2 * ds)])
    y = y0 + np.concatenate([[0], np.cumsum((np.sin(th[1:]) + np.sin(th[:-1])) / 2 * ds)])
    return s, k, th, x, y


def fig_ramp():
    """The ramp from straight to full lock: curvature and path."""
    kmax = M.max_curvature
    sigma = math.radians(M.max_steer_rate_deg) / (M.wheelbase * M.v_turn)
    lc = kmax / sigma
    s, k, th, x, y = _clothoid(0.0, sigma, lc)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.9),
                                   gridspec_kw={"width_ratios": [1, 1.25]})
    ax1.plot(s, k, color="#1565c0", lw=1.8, label="clothoid")
    edges = np.linspace(0, lc, 13)
    mids = (edges[1:] + edges[:-1]) / 2
    ax1.step(edges, np.r_[sigma * mids, sigma * mids[-1]], where="post", color="#e65100",
             lw=1.0, label="12 arcs")
    ax1.axhline(kmax, color="0.5", ls=":", lw=0.8)
    ax1.text(0.05, kmax - 0.06, r"$\kappa_{\max}$", fontsize=8)
    ax1.set_xlabel("distance $s$ (m)")
    ax1.set_ylabel(r"curvature $\kappa$ (1/m)")
    ax1.legend(fontsize=7, frameon=False, loc="lower right")
    ax1.set_title(f"(a) $\\kappa = \\mu s$, $\\mu$ = {sigma:.3f} /m², up to {lc:.3f} m",
                  fontsize=9)
    # the path, against the arc at full lock from the start
    R = 1 / kmax
    t = np.linspace(0, lc / R, 200)
    ax2.plot(R * np.sin(t), R * (1 - np.cos(t)), color="0.6", ls="--", lw=1.0,
             label="arc at full lock")
    ax2.plot(x, y, color="#1565c0", lw=1.8, label="ramp (clothoid)")
    ax2.plot([x[-1]], [y[-1]], "o", color="#1565c0", ms=4)
    ax2.annotate(f"$(x_c, y_c)$ = ({x[-1]:.3f}, {y[-1]:.3f})\n"
                 f"$\\theta_c$ = {math.degrees(th[-1]):.1f}°",
                 (x[-1], y[-1]), xytext=(-75, -34), textcoords="offset points", fontsize=7,
                 arrowprops=dict(arrowstyle="-", lw=0.5))
    ax2.set_aspect("equal")
    ax2.set_ylim(-0.12, 0.27)
    ax2.set_xlabel("$x$ (m)")
    ax2.set_ylabel("$y$ (m)")
    ax2.legend(fontsize=7, frameon=False, loc="upper left")
    ax2.set_title("(b) the path of the ramp", fontsize=9)
    ax2.tick_params(labelsize=7)
    ax1.tick_params(labelsize=7)
    fig.tight_layout()
    save(fig, "ramp.pdf")


def _ramp_data():
    """kmax, the bound mu of the rate of change of the curvature, the length of the
    ramp from straight to full lock, and this ramp (s, k, th, x, y)."""
    kmax = M.max_curvature
    mu = math.radians(M.max_steer_rate_deg) / (M.wheelbase * M.v_turn)
    return kmax, mu, kmax / mu, _clothoid(0.0, mu, kmax / mu)


def fig_late():
    """A quarter turn planned without ramps, and the path of a mower whose steering
    starts to turn at the planned start of the arc and turns at its limited rate."""
    R, v = M.min_radius, M.v_turn
    om, dmax = math.radians(M.max_steer_rate_deg), math.radians(M.max_steer_deg)
    t = np.linspace(0, dmax / om, 4001)
    th = -v / (M.wheelbase * om) * np.log(np.cos(om * t))
    dt = t[1]
    x = np.r_[0, np.cumsum((np.cos(th[1:]) + np.cos(th[:-1])) / 2 * v * dt)]
    y = np.r_[0, np.cumsum((np.sin(th[1:]) + np.sin(th[:-1])) / 2 * v * dt)]
    cx, cy = x[-1] - R * math.sin(th[-1]), y[-1] + R * math.cos(th[-1])
    put("ltdist", v * t[-1])
    put("lthead", math.degrees(th[-1]), "{:.1f}")
    put("ltfac", v / (M.wheelbase * om), "{:.4f}")
    put("ltlog", -math.log(math.cos(dmax)), "{:.4f}")
    put("ltrad", th[-1], "{:.4f}")
    put("ltplan", math.degrees(v * t[-1] / R), "{:.1f}")
    put("ltcm", 100 * math.hypot(cx, cy - R), "{:.0f}")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.0),
                                   gridspec_kw={"width_ratios": [1, 1.1]})
    s = v * t
    ax1.plot([-0.5, 0, 0, 1.5], [0, 0, 40, 40], color="0.5", ls="--", lw=1.2,
             label="planned")
    ax1.plot(np.r_[-0.5, s, 1.5], np.degrees(np.r_[0, om * t, dmax]), color="#1565c0",
             lw=1.8, label="driven")
    ax1.set_xticks([-0.5, 0, 0.5, 1, 1.5])
    ax1.set_xlabel("distance driven from the start of the arc (m)")
    ax1.set_ylabel(r"steering angle $\delta$ (degrees)")
    ax1.set_title("(a) the steering angle", fontsize=9)
    ax1.legend(fontsize=7, frameon=False, loc="lower right")
    ax1.grid(alpha=0.3)
    a = np.linspace(0, math.pi / 2, 200)
    top = 2.3
    ax2.plot(np.r_[-0.7, R * np.sin(a), R], np.r_[0, R - R * np.cos(a), top], color="0.5",
             ls="--", lw=1.2, label="planned")
    b = np.linspace(th[-1], math.pi / 2, 200)
    ax2.plot(np.r_[-0.7, x, cx + R * np.sin(b)], np.r_[0, y, cy - R * np.cos(b)],
             color="#1565c0", lw=1.8, label="driven")
    ax2.plot([x[-1]], [y[-1]], "o", color="#1565c0", ms=4)
    ax2.annotate("full lock", (x[-1], y[-1]), xytext=(3, -10), textcoords="offset points",
                 fontsize=7, color="#1565c0")
    ax2.plot([0], [R], "+", color="0.4", ms=7)
    ax2.plot([cx], [cy], "+", color="#1565c0", ms=7)
    ax2.text(cx / 2, R + 0.1, "centres", ha="center", fontsize=7)
    ax2.annotate("", xy=(R, cy), xytext=(cx + R, cy),
                 arrowprops=dict(arrowstyle="<->", lw=0.8, shrinkA=0, shrinkB=0))
    ax2.text(cx + R + 0.05, cy, f"{cx:.2f} m", va="center", fontsize=7)
    ax2.set_aspect("equal")
    ax2.set_xlim(-0.75, 2.4)
    ax2.set_ylim(-0.25, 2.4)
    ax2.set_xlabel("$x$ (m)")
    ax2.set_ylabel("$y$ (m)")
    ax2.set_title("(b) the path", fontsize=9)
    ax2.legend(fontsize=7, frameon=False, loc="upper left")
    for ax in (ax1, ax2):
        ax.tick_params(labelsize=7)
    fig.tight_layout(w_pad=2)
    save(fig, "late.pdf")


def numbers_ramp():
    """The ramp followed by hand (section 10.1) and the U-turn (section 10.2)."""
    kmax, mu, lc, (s, k, th, x, y) = _ramp_data()
    for i in range(5):
        d = i * lc / 4
        put(f"rps{i}", d)
        put(f"rpk{i}", mu * d, "{:.3f}")
        put(f"rpd{i}", math.degrees(math.atan(M.wheelbase * mu * d)), "{:.1f}")
        put(f"rpt{i}", math.degrees(mu * d * d / 2), "{:.1f}")
        put(f"rpy{i}", 100 * np.interp(d, s, y), "{:.1f}")
    thc = th[-1]
    put("rpx", lc * (1 - thc ** 2 / 10), "{:.3f}")
    put("rpy", lc * thc / 3, "{:.3f}")
    R = 1 / kmax
    put("rparcy", R * (1 - math.cos(lc / R)), "{:.3f}")
    Mx, My = x[-1] - R * math.sin(thc), y[-1] + R * math.cos(thc)
    turn = math.pi - 2 * thc
    put("ulast", 180 - math.degrees(thc), "{:.1f}")
    put("uarcdeg", math.degrees(turn), "{:.1f}")
    put("uarclen", R * turn, "{:.3f}")
    put("ureach", Mx + R)
    put("utimeramps", (R * turn + 2 * lc) / M.v_turn, "{:.1f}")
    put("utimehalf", math.pi * R / M.v_turn, "{:.1f}")
    put("ushiftcm", 100 * (My - R), "{:.1f}")
    a = math.radians(20)                            # a turn too short for full lock
    kp = math.sqrt(a * mu)
    put("smallrad", a, "{:.3f}")
    put("smallk", kp, "{:.3f}")
    put("smallR", 1 / kp)
    put("smalllen", kp / mu)


def _corner_run():
    """The run of the example on the adjustment: 2 m, a quarter turn at full lock, 2 m."""
    from mowersim.kinematics import Segment
    R = M.min_radius
    return [Segment(0.0, 2.0), Segment(1 / R, math.pi / 2 * R), Segment(0.0, 2.0)]


def fig_adjust():
    """A quarter turn between two anchors: ramps put in, then the lines shortened."""
    from mowersim.smooth import build, end_pose, smooth_run
    kmax, mu, lc, ramp_ = _ramp_data()
    run, start = _corner_run(), Pose(0, 0, 0)
    goal = end_pose(start, run)
    first = build(run, M)
    e = end_pose(start, first)
    put("adarc", run[1].length, "{:.3f}")
    put("adhalf", lc / 2, "{:.3f}")
    put("adline", 2 - lc / 2, "{:.3f}")
    put("adrest", run[1].length - lc, "{:.3f}")
    put("adrestdeg", math.degrees((run[1].length - lc) * kmax), "{:.1f}")
    put("adrampdeg", math.degrees(ramp_[2][-1]) * 2, "{:.1f}")
    put("adgoal", goal.x, "{:.3f}")
    put("adend", e.x, "{:.3f}")
    Mx = ramp_[3][-1] - math.sin(ramp_[2][-1]) / kmax
    put("adcx", 2 - lc / 2 + Mx, "{:.3f}")
    put("aderr", e.x - goal.x, "{:.3f}")
    put("adcm", 100 * (e.x - goal.x), "{:.0f}")
    put("adnew", 2 - (e.x - goal.x), "{:.3f}")
    from mowersim.kinematics import Segment
    done = build([Segment(0.0, 2 - (e.x - goal.x)), run[1],
                  Segment(0.0, 2 - (e.y - goal.y))], M)
    q = end_pose(start, done)
    assert math.hypot(q.x - goal.x, q.y - goal.y) < 1e-6
    code = smooth_run(start, run, goal, M)          # the search of the code
    lines = [sg.length for sg in code.segments if sg.curvature == 0]
    assert code.ok and max(abs(ln + lc / 2 - 2 + e.x - goal.x) for ln in lines) < 5e-4
    # one centimetre more of the arc turns and moves the end of the run
    c = np.array([2 - lc / 2 + Mx, e.y - Mx - (2 - lc / 2)])
    put("adturn", math.degrees(0.01 * kmax), "{:.1f}")
    put("admove", kmax * math.hypot(e.x - c[0], e.y - c[1]), "{:.1f}")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw={"width_ratios": [1, 1]})
    for k, ax in enumerate(axes):
        for segs, style, label in (
                (run, dict(color="0.5", ls="--", lw=1.2), "planned run"),
                (first, dict(color="#e65100", lw=1.4), "ramps put in"),
                (done, dict(color="#1565c0", lw=1.8), "lines shortened")):
            sm = Trajectory(start, segs).sample(0.01)
            ax.plot(sm.x, sm.y, label=label, **style)
            f = end_pose(start, segs)
            if k == 1:
                ax.plot([f.x], [f.y], "o", ms=5, color=style["color"],
                        zorder=4 if segs is not run else 3)
        ax.set_aspect("equal")
        ax.set_xlabel("$x$ (m)")
        ax.set_ylabel("$y$ (m)")
        ax.tick_params(labelsize=7)
    ax = axes[0]
    ax.plot([0], [0], "o", ms=5, color="#c62828")
    ax.text(0.03, 0.14, "anchor", fontsize=7, color="#c62828")
    ax.plot([goal.x], [goal.y], "o", ms=5, color="#c62828")
    ax.text(goal.x - 0.12, goal.y - 0.05, "anchor", fontsize=7, color="#c62828", ha="right")
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    ax.set_title("(a) the whole run", fontsize=9)
    ax = axes[1]
    g = goal.x
    ax.set_xlim(g - 0.045, g + 0.045)
    ax.set_ylim(g - 0.045, g + 0.045)
    ax.set_xticks([round(g + d, 2) for d in (-0.04, -0.02, 0, 0.02, 0.04)])
    ax.set_yticks([round(g + d, 2) for d in (-0.04, -0.02, 0, 0.02, 0.04)])
    ax.annotate("", xy=(g + 0.001, g), xytext=(e.x, g),
                arrowprops=dict(arrowstyle="->", lw=0.9, shrinkA=0, shrinkB=4))
    ax.text(g - 0.004, g, r"$\ell_1$ shorter", fontsize=7, ha="right", va="center")
    ax.annotate("", xy=(e.x, g), xytext=(e.x, e.y),
                arrowprops=dict(arrowstyle="->", lw=0.9, shrinkA=4, shrinkB=0))
    ax.text(e.x + 0.002, g + 0.009, r"$\ell_3$ shorter", fontsize=7, va="center")
    ax.set_title("(b) the end of the run", fontsize=9)
    fig.tight_layout(w_pad=2)
    save(fig, "adjust.pdf")


def numbers_stages():
    """The forward turn four passes over: the ramps put in at once, where the search
    gets stuck, and in five stages (example on the continuation)."""
    from dataclasses import replace

    from mowersim.kinematics import Segment
    from mowersim.planning.swaths import fastest_turn
    from mowersim.smooth import build, end_pose, smooth_run
    lc = _ramp_data()[2]
    jump = 4 * (M.cutting_width - 0.05)
    start, goal = Pose(0, 0, 0), Pose(2 * M.deck_offset, jump, math.pi)
    run = fastest_turn(M, jump)
    assert [sg.curvature > 0 for sg in run] == [True, False, True]
    e = end_pose(start, build(run, M))
    put("ststartdist", math.hypot(e.x - goal.x, e.y - goal.y))
    put("ststartdeg", abs(math.degrees(math.remainder(e.theta - goal.theta, 2 * math.pi))),
        "{:.0f}")
    once = smooth_run(start, run, goal, M, steps=1)
    assert not once.ok
    q = end_pose(start, once.segments)
    put("stfailcm", 100 * math.hypot(q.x - goal.x, q.y - goal.y), "{:.0f}")
    put("stfaildeg", abs(math.degrees(math.remainder(q.theta - goal.theta, 2 * math.pi))),
        "{:.1f}")
    # a ramp of a fraction c of its length is a whole ramp of a steering 1/c times faster
    lens = [sg.length for sg in run]
    gaps = []
    for i in range(6):
        if i:
            m = replace(M, max_steer_rate_deg=M.max_steer_rate_deg * 5 / i)
            segs = [Segment(sg.curvature, ln, sg.reverse, sg.mow)
                    for sg, ln in zip(run, lens)]
            b = end_pose(start, build(segs, m))
            gaps.append(100 * math.hypot(b.x - goal.x, b.y - goal.y))
            r = smooth_run(start, segs, goal, m, steps=1)
            assert r.ok and len(r.segments) == 51
            h = lc * i / 5
            lens = [r.segments[12].length + h / 2, r.segments[25].length + h,
                    r.segments[38].length + h / 2]
        for j in range(3):
            put(f"st{i}l{j + 1}", lens[j])
    assert max(gaps) - min(gaps) < 1                # the same at each stage, in cm
    put("stgap", np.mean(gaps), "{:.0f}")
    whole = smooth_run(start, run, goal, M)         # the search as the code runs it
    assert whole.ok and abs(whole.segments[12].length + lc / 2 - lens[0]) < 1e-5


def fig_tree_ring():
    """The second headland pass round the tree of the garden, and the path on which the
    adjustment ends when nothing limits its distance to the ring."""
    from mowersim.coverage import cut_cells, sample_step
    from mowersim.planning.common import Checker
    from mowersim.planning.headland import plan_headland
    from mowersim.smooth import curvature_jumps, path_distance, sharpness, smooth
    lawn = example_lawns()["garden"]
    # planned for a margin of 5 cm: with the default one, the smoothed path leaves the lawn
    ck, tree = Checker(lawn, M, margin=0.05), np.array([10.5, 12.5])

    def reach(r):
        s = r.trajectory.sample(0.1)
        return float(np.hypot(s.x - tree[0], s.y - tree[1]).max())
    rings = plan_headland(lawn, M, passes=3, checker=ck, margin=0.05).rings
    ring = max((r for r in rings if r.closed and reach(r) < 4), key=reach)
    far, _ = smooth(ring.trajectory, M, ck, max_shift=math.inf)
    arcs = [sg for sg in ring.segments if sg.curvature != 0]
    lines = [sg for sg in ring.segments[1:-1] if sg.curvature == 0]
    k = abs(arcs[0].curvature)
    assert max(sg.length for sg in lines) < 1e-3
    put("trarcs", len(arcs), "{:d}")
    put("trpieces", len(lines) + 1, "{:d}")         # the first and the last make one
    put("trjumps", curvature_jumps(ring.segments, M), "{:d}")
    put("trarclen", np.mean([sg.length for sg in arcs]))
    put("trk", k)
    put("trramp", k / sharpness(M))
    put("trR", ring.trajectory.length / (2 * math.pi))
    put("trRfar", far.length / (2 * math.pi))
    ras = Raster.of(lawn, 0.05, pad=1.0)

    def cut(ts):
        return (sum(cut_cells(t.sample(sample_step(M, 0.05)), M, ras) for t in ts) > 0)
    others = [r.trajectory for r in rings if r is not ring]
    lost = cut(others + [ring.trajectory]) & ~cut(others + [far]) & ras.mask
    put("trlost", lost.sum() * 0.05 ** 2, "{:.0f}")
    # the point of one path that is the farthest from the other
    a, b = (np.c_[p.x, p.y] for p in (t.sample(0.05) for t in (ring.trajectory, far)))
    d = np.hypot(b[:, None, 0] - a[None, :, 0], b[:, None, 1] - a[None, :, 1])
    i = int(d.min(1).argmax())
    j = int(d[i].argmin())
    assert abs(d[i, j] - path_distance(ring.start, ring.segments, far.segments)) < 0.02
    fig, ax = plt.subplots(figsize=(4.0, 4.4))
    draw_lawn(ax, lawn)
    ny, nx = ras.shape
    ax.imshow(np.where(lost, 1.0, np.nan), origin="lower", cmap="Reds", vmin=0, vmax=2.2,
              extent=(ras.x0, ras.x0 + nx * ras.res, ras.y0, ras.y0 + ny * ras.res),
              interpolation="nearest", zorder=2)
    ax.plot(a[:, 0], a[:, 1], color="#1565c0", lw=1.8, zorder=4, label="planned ring")
    ax.plot(b[:, 0], b[:, 1], color="#e65100", lw=1.8, zorder=4, label="refused path")
    ax.plot([ring.start.x], [ring.start.y], "o", color="#c62828", ms=5, zorder=5)
    ax.annotate("", xy=b[i], xytext=a[j], zorder=6,
                arrowprops=dict(arrowstyle="<->", lw=0.9, shrinkA=0, shrinkB=0))
    mid = (a[j] + b[i]) / 2
    ax.text(mid[0] + 0.15, mid[1] - 0.1, f"{d[i, j]:.1f} m", fontsize=8, va="top", zorder=6)
    ax.text(*tree, "tree", ha="center", va="center", fontsize=8, zorder=6)
    lo, hi = np.minimum(a.min(0), b.min(0)) - 0.7, np.maximum(a.max(0), b.max(0)) + 0.7
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_xlabel("$x$ (m)")
    ax.set_ylabel("$y$ (m)")
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    fig.tight_layout()
    save(fig, "tree_ring.pdf")


def fig_ccuturn():
    """U-turn with ramps (ramp, arc, mirrored ramp) against the semicircle."""
    kmax = M.max_curvature
    sigma = math.radians(M.max_steer_rate_deg) / (M.wheelbase * M.v_turn)
    lc = kmax / sigma
    R = 1 / kmax
    s, k, th, x, y = _clothoid(0.0, sigma, lc)
    xc, yc, thc = x[-1], y[-1], th[-1]
    Mx, My = xc - R * math.sin(thc), yc + R * math.cos(thc)
    a = np.linspace(thc - math.pi / 2, math.pi / 2 - thc, 300)
    ax_, ay_ = Mx + R * np.cos(a), My + R * np.sin(a)
    fig, ax = plt.subplots(figsize=(5.0, 4.8))
    t = np.linspace(-math.pi / 2, math.pi / 2, 300)
    ax.plot(R * np.cos(t), R + R * np.sin(t), color="0.6", ls="--", lw=1.0,
            label=f"half-turn at full lock (width {2 * R:.2f} m)")
    ax.plot(x, y, color="#e65100", lw=2.0, label="ramps")
    ax.plot(x, 2 * My - y, color="#e65100", lw=2.0)
    ax.plot(ax_, ay_, color="#1565c0", lw=2.0,
            label=f"arc at full lock (U-turn with ramps: width {2 * My:.2f} m)")
    ax.plot([Mx], [My], "k+", ms=8)
    ax.annotate("$M$", (Mx, My), xytext=(5, 4), textcoords="offset points")
    ax.plot([0], [R], "+", color="0.6", ms=6)             # centre of the half-turn
    ax.plot([xc], [yc], "o", color="#e65100", ms=4)
    ax.annotate("$(x_c, y_c)$", (xc, yc), xytext=(6, -12), textcoords="offset points",
                fontsize=8)
    ax.axvline(Mx + R, color="#1565c0", lw=0.6, ls=":")
    ax.axvline(R, color="0.6", lw=0.6, ls=":")
    ax.annotate("", xy=(Mx + R, 0.25), xytext=(R, 0.25),
                arrowprops=dict(arrowstyle="<->", lw=0.8))
    ax.text((Mx + 2 * R) / 2, 0.32, f"{Mx:.2f} m", ha="center", fontsize=8)
    ax.annotate("", xy=(-0.35, 0), xytext=(0, 0),
                arrowprops=dict(arrowstyle="<|-", color="#2e7d32", lw=1.4))
    ax.set_aspect("equal")
    ax.set_xlim(-0.6, 2.3)
    ax.legend(fontsize=7, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax.set_xlabel("$x$ (m)")
    ax.set_ylabel("$y$ (m)")
    ax.tick_params(labelsize=7)
    fig.tight_layout()
    save(fig, "ccuturn.pdf")


def fig_random_cells():
    """Random cells drawn as in chapter 12, with their swaths and their features."""
    from mowersim.planning.learn import features, random_cell
    from mowersim.planning.swaths import swaths
    rng = np.random.default_rng(3)
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.4))
    for ax in axes:
        cell = random_cell(rng)
        theta = float(rng.choice([0.0, math.pi / 4, math.pi / 2]))
        border = cell.buffer(2.12, join_style=2)
        ax.fill(*border.exterior.xy, color="#e0e0e0")
        ax.fill(*cell.exterior.xy, color="#c8e6c9", ec="#2e7d32", lw=0.8)
        for sw in swaths(cell, theta, M):
            ax.plot([sw.a[0], sw.b[0]], [sw.a[1], sw.b[1]], color="#1565c0", lw=0.8)
        f = features(cell, theta, M)
        ax.set_title(f"{int(f[0])} passes, {f[1]:.0f} m\njumps {f[2]:.0f} m, "
                     f"{int(f[3])} short", fontsize=7)
        ax.set_aspect("equal")
        ax.axis("off")
    fig.tight_layout()
    save(fig, "random_cells.pdf")


def numbers_lawn():
    """Numbers of chapter 2 that no figure computes: the garden's raster, the cells
    under one blade and under the deck."""
    garden = example_lawns()["garden"]
    n_out, n_holes = len(garden.outer), [len(hh) for hh in garden.holes]
    put("gardenborder", n_out, "{:d}")
    for k, nh in enumerate(n_holes):
        put(f"gardenhole{k + 1}", nh, "{:d}")
    # the flower bed (a rectangle along the axes): its sides, in metres and in cells
    bed = garden.holes[1]
    sides = np.ptp(bed, axis=0)
    assert abs(signed_area(bed)) == sides[0] * sides[1]
    for axis, side in zip("xy", sides):
        put(f"gardenbed{axis}", side, "{:.0f}")
        put(f"gardenbedn{axis}", side / 0.05, "{:.0f}")
    put("gardenbedarea", sides[0] * sides[1], "{:.0f}")
    # the areas whose sum, with signs, is the area of the garden
    put("gardenborderarea", signed_area(garden.outer), "{:.3f}")
    put("gardentreearea", -signed_area(garden.holes[0]), "{:.3f}")
    n = n_out + sum(n_holes)
    put("gardensegments", n, "{:d}")
    rings = [garden.outer, *garden.holes]
    ell = sum(float(np.linalg.norm(np.roll(r, -1, axis=0) - r, axis=1).sum()) for r in rings)
    h = 0.05
    t1, t2 = 2 * math.sqrt(2) * h * ell, 2 * math.pi * n * h * h
    put("gardenperimeter", ell, "{:.1f}")
    put("gardenboundA", t1)
    put("gardenboundB", t2)
    put("gardenbound", t1 + t2, "{:.1f}")
    put("gardenarea", garden.area)
    put("gardenboundpct", 100 * (t1 + t2) / garden.area, "{:.0f}")
    ra = float(Raster.of(garden, h).mask.sum()) * h * h
    put("gardenraster", ra)
    put("gardenrastererr", abs(ra - garden.area))
    # cells whose centre is in one blade disc of radius r (in cells: 5), for a few
    # positions, and over many generic positions
    r = M.blade_radius / h
    g = np.arange(-12, 13)
    X, Y = np.meshgrid(g, g)

    def disc(cx, cy, eps=1e-9):
        return int(((X - cx) ** 2 + (Y - cy) ** 2 <= r * r + eps).sum())
    put("disccentre", disc(0, 0), "{:d}")
    put("disconcircle", int((np.abs((X ** 2 + Y ** 2) - r * r) < 1e-9).sum()), "{:d}")
    put("disccorner", disc(0.5, 0.5), "{:d}")
    put("discside", disc(0.5, 0.0), "{:d}")
    put("discmoved", disc(0.0, 0.2), "{:d}")
    a = (X ** 2 + Y ** 2 <= r * r + 1e-9)
    b = (X ** 2 + (Y - 0.2) ** 2 <= r * r + 1e-9)
    put("discleft", int((a & ~b).sum()), "{:d}")
    put("discleftbottom", int((a & ~b & (Y < 0)).sum()), "{:d}")
    put("discentered", int((b & ~a).sum()), "{:d}")
    N = 400
    counts = [disc((i + 0.5) / N, (j + 0.5) / N, 0.0) for i in range(N) for j in range(N)]
    put("discmin", min(counts), "{:d}")
    # the two discs of the deck (centres c apart, across the heading phi)
    c = (M.blade_lateral[0] - M.blade_lateral[1]) / 2 / h

    def deck(cx, cy, phi, eps=0.0):
        dx, dy = -math.sin(phi) * c, math.cos(phi) * c
        a = (((X - cx - dx) ** 2 + (Y - cy - dy) ** 2 <= r * r + eps)
             | ((X - cx + dx) ** 2 + (Y - cy + dy) ** 2 <= r * r + eps))
        return int(a.sum())
    n = 100
    aligned = [deck(i / n, j / n, phi, eps) for phi in (0.0, math.pi / 2)
               for i in range(n) for j in range(n) for eps in (0.0, 1e-9)]
    other = [deck((i + 0.5) / n, (j + 0.5) / n, phi) for phi in np.radians(np.arange(0.5, 90, 0.5))
             for i in range(n) for j in range(n)]
    # the fewest cells are at rare positions, between those of the grid: one of them
    other.append(deck(0.5433, 0.4969, math.radians(18.416)))
    put("deckalignedmin", min(aligned), "{:d}")
    put("deckalignedmax", max(aligned), "{:d}")
    put("deckothermin", min(other), "{:d}")
    put("deckothermax", max(other), "{:d}")


def numbers_defaults():
    """The numbers of the worked examples, from the default mower."""
    import course_numbers
    course_numbers.compute(M, put)


FIGURES = {
    "defaults": [numbers_defaults],
    "ch2-5": [fig_lawns, fig_raster, fig_turning_circle, fig_effective_width, fig_next_pass,
              fig_ties, fig_rs_examples, fig_demo, fig_linkage,
              fig_disc_cells, fig_dubins_words, fig_symmetries, fig_turn_room,
              numbers_lawn],
    "ch6": [fig_offsets, fig_swing, fig_corner, fig_headlands, fig_tip_fold,
            numbers_shift_room],
    "ch7": [fig_shift, fig_turn_times, fig_direction, fig_patterns, fig_short_jump,
            numbers_l_turns, numbers_loop_plan, numbers_passes],
    "ch8": [fig_decomposition, fig_lshape_cells, fig_garden_cells, fig_cell_plans, numbers_neck],
    "ch9": [fig_small_grid, fig_hybrid, numbers_free, fig_final, fig_breakdown,
            numbers_l_shape, numbers_order, numbers_more_rings],
    "ch10": [fig_late, fig_ramp, numbers_ramp, fig_ccuturn, fig_adjust, numbers_stages,
             fig_clothoid, fig_smooth_turns, fig_tree_ring, fig_smooth_plans,
             numbers_smooth, numbers_garden_jumps, numbers_far_turn],
    "ch11": [numbers_following, fig_controllers, fig_following, numbers_margin_runs,
             numbers_margins],
    "ch12": [fig_one_cell, fig_random_cells, numbers_turns, numbers_one_model, fig_learning,
             fig_search_plans, numbers_tip_cell, numbers_shorter_passes],
}


def main(argv=None):
    """``python tools/course_figures.py [chapters...]``, e.g. ``ch6``; all by default."""
    names = (argv if argv is not None else sys.argv[1:]) or list(FIGURES)
    for name in names:
        _GROUP[0] = name
        for f in FIGURES[name]:
            f()
        save_numbers(name)


if __name__ == "__main__":
    main()
