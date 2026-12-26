r"""Numbers of the worked examples, computed from the default mower.

The examples of the course work out formulas on the default dimensions of
``mower.json`` (and on a few other defaults of the code). This module
computes every such number, so that the text quotes them with ``\cnum{key}``
instead of typing them; ``tools/course_figures.py`` runs it as the group
``defaults`` and writes ``course/figures/numbers-defaults.tex``.

Each function takes the mower and ``put(key, value, fmt)``. Intermediate
values that an example shows rounded are rounded the same way before they
are used again, so that each line of an example follows from the one before.
The comments name the results, examples and figures of the course by their LaTeX
labels (``ex:uncut``), which do not change when the numbering does.
"""
from __future__ import annotations

import math
import re
from decimal import ROUND_HALF_UP, Decimal

import numpy as np

from mowersim.mower import MARGIN      # distance kept between the outline and the border

# The steering trapezoid of Figure fig:linkage (an illustration, not a parameter of
# the mower): distance between the kingpins and length of the arms (m).
LINK_K, LINK_ARM = 0.60, 0.15


def deg(x: float) -> float:
    return math.degrees(x)


def rnd(x: float, n: int) -> float:
    """``x`` rounded half up to ``n`` decimals, as the text shows it (1.9095
    gives 1.910), for the next step of an example."""
    q = Decimal(1).scaleb(-n)
    return float(Decimal(repr(round(float(x), 12))).quantize(q, rounding=ROUND_HALF_UP))


def mower_table(M, put):
    """Chapter 3: the table of dimensions."""
    put("mL", M.wheelbase)
    put("mLone", M.wheelbase, "{:.1f}")
    put("mT", M.track)
    put("mThalf", M.track / 2)
    put("mdmax", M.max_steer_deg, "{:.0f}")
    put("md", M.deck_offset)
    put("mr", M.blade_radius)
    put("my", M.blade_lateral[0], "{:.3f}")
    put("mc", M.blade_lateral[0] - M.blade_lateral[1])
    put("mw", M.cutting_width)
    put("mwhalf", M.cutting_width / 2, "{:.3f}")
    put("mrear", M.rear_overhang)
    put("mfront", M.front_overhang)
    put("mbody", M.body_width)
    put("mdeck", M.deck_margin)
    put("mvmow", M.v_mow, "{:.1f}")
    put("mvturn", M.v_turn, "{:.1f}")
    put("mvrev", M.v_reverse, "{:.1f}")
    put("mtshift", M.t_shift, "{:.0f}")
    put("msteerrate", M.max_steer_rate_deg, "{:.0f}")


def first_examples(M, put):
    """Chapter 3: a blade from the pose (ex:pose), the signs (ex:signs), the points of
    fig:whyrear, the turn of radius 2 m (ex:ackcase) and the point at infinity."""
    L, T, d, y1 = M.wheelbase, M.track, M.deck_offset, M.blade_lateral[0]
    put("petwor", 2 * M.blade_radius)
    # ex:pose: the poses (2, 1, 30 deg) and (6, 2, -90 deg)
    c, s = math.cos(math.radians(30)), math.sin(math.radians(30))
    ac, bs, as_, bc = rnd(d * c, 4), rnd(y1 * s, 4), rnd(d * s, 4), rnd(y1 * c, 4)
    for key, val in (("peac", ac), ("pebs", bs), ("peas", as_), ("pebc", bc),
                     ("pexone", 2 + ac - bs), ("peyone", 1 + as_ + bc)):
        put(key, val, "{:.4f}")
    put("pextwo", 6 + y1, "{:.3f}")
    put("peytwo", 2 - d)
    # ex:signs: 30 degrees at 1 m/s, drawn after 2 s
    tan = math.tan(math.radians(30))
    put("sgtan", tan, "{:.3f}")
    k = rnd(tan / L, 3)
    put("sgk", k, "{:.3f}")
    put("sgdeg", deg(k), "{:.1f}")
    put("sgtwo", 2 * k, "{:.3f}")
    put("sgtwodeg", deg(2 * k), "{:.1f}")
    put("sgR", L / tan)
    # fig:whyrear: full lock to the left at 1 m/s
    k = math.tan(math.radians(M.max_steer_deg)) / L
    put("wrF", k * L, "{:.3f}")
    put("wrl", 1 - k * T / 2, "{:.3f}")
    put("wrr", 1 + k * T / 2, "{:.3f}")
    put("wrlk", k / (1 - k * T / 2), "{:.3f}")
    # ex:ackcase: a turn of radius 2 m
    inner, outer = 2 - T / 2, 2 + T / 2
    put("achalf", T / 2, "{:.1f}")
    put("acl", inner, "{:.1f}")
    put("acr", outer, "{:.1f}")
    for key, leg in (("l", inner), ("r", outer), ("v", 2)):
        put("act" + key, L / leg)
        put("acd" + key, deg(math.atan(L / leg)), "{:.1f}")
    diff = rnd(deg(math.atan(L / inner)), 1) - rnd(deg(math.atan(L / 2)), 1)
    put("acdiff", diff, "{:.1f}")
    put("acslip", math.sin(math.radians(diff)))
    put("accl", inner / L, "{:.3f}")
    put("accr", outer / L, "{:.3f}")
    put("accm", 2 / L, "{:.3f}")
    # the point at infinity: 1 degree
    k = math.tan(math.radians(1)) / L
    put("infk", k, "{:.4f}")
    put("infR", 1 / k, "{:.0f}")


def full_lock(M, put):
    """Chapter 3: full lock (ex:fulllock), the linkage (fig:linkage) and prop:cotmean."""
    L, T = M.wheelbase, M.track
    tan = math.tan(math.radians(M.max_steer_deg))
    put("flTan", tan, "{:.4f}")
    R = rnd(L / rnd(tan, 4), 3)
    put("flR", R, "{:.3f}")
    put("flk", tan / L, "{:.4f}")
    dl, dr = deg(math.atan(L / (R - T / 2))), deg(math.atan(L / (R + T / 2)))
    put("fldl", dl, "{:.1f}")
    put("fldr", dr, "{:.1f}")
    put("flKdl", deg(math.atan(L / (R - LINK_K / 2))), "{:.1f}")
    put("flKdr", deg(math.atan(L / (R + LINK_K / 2))), "{:.1f}")
    put("lkK", LINK_K)
    put("lkarm", 100 * LINK_ARM, "{:.0f}")
    # prop:cotmean on the rounded angles of the example
    cl, cr = rnd(1 / math.tan(math.radians(rnd(dl, 1))), 3), \
        rnd(1 / math.tan(math.radians(rnd(dr, 1))), 3)
    put("cmcl", cl, "{:.3f}")
    put("cmcr", cr, "{:.3f}")
    mean = rnd((cl + cr) / 2, 3)
    put("cmmean", mean, "{:.3f}")
    put("cmdelta", deg(math.atan(1 / mean)), "{:.1f}")
    put("cmRL", R / L, "{:.3f}")
    put("cmdiff", cr - cl, "{:.3f}")
    put("cmTL", T / L, "{:.3f}")
    # the trapezoid of fig:linkage: outer wheel for the inner one at 10..40 degrees
    import course_figures as cf
    for a in (10, 20, 30, 40):
        out = deg(cf.linkage_angle(math.radians(a), L, LINK_K, LINK_ARM))
        exact = deg(math.atan(1 / (1 / math.tan(math.radians(a)) + LINK_K / L)))
        put(f"lkout{a}", out, "{:.1f}")
        put(f"lkack{a}", exact, "{:.1f}")
    out = rnd(deg(cf.linkage_angle(math.radians(30), L, LINK_K, LINK_ARM)), 1)
    c30, cout = rnd(1 / math.tan(math.radians(30)), 3), rnd(1 / math.tan(math.radians(out)), 3)
    put("lkc30", c30, "{:.3f}")
    put("lkcout", cout, "{:.3f}")
    put("lkcdiff", cout - c30, "{:.3f}")
    put("lkKL", LINK_K / L, "{:.3f}")
    m = rnd((c30 + cout) / 2, 3)
    put("lkmean", m, "{:.3f}")
    put("lkmeandelta", deg(math.atan(1 / m)), "{:.1f}")
    put("lkhalfKL", LINK_K / (2 * L), "{:.3f}")
    e = rnd(c30 + LINK_K / (2 * L), 3)
    put("lkexact", e, "{:.3f}")
    put("lkexactdelta", deg(math.atan(1 / e)), "{:.1f}")


def one_metre(M, put):
    """Chapter 3: one metre at full lock (ex:onemetre, fig:arc)."""
    k = M.max_curvature
    put("flRfour", 1 / k, "{:.4f}")
    put("flRtwo", 1 / k, "{:.2f}")
    put("omdeg", deg(k), "{:.1f}")
    put("omdegtwo", deg(k), "{:.2f}")
    kr = rnd(k, 4)
    s, c = rnd(math.sin(k), 4), rnd(math.cos(k), 4)
    put("omsin", s, "{:.4f}")
    put("omcos", c, "{:.4f}")
    put("omx", s / kr, "{:.3f}")
    put("omy", (1 - c) / kr, "{:.3f}")


def _disc_arcs(d, y, r, R, rho):
    """Angles (about C = (0, R), in the mower frame) of the arcs of the circle
    of radius ``rho`` under the blade discs centred at (d, y) and (d, -y), or
    None if the circle misses one of them."""
    out = []
    for yb in (y, -y):
        bx, by = d, yb - R
        D = math.hypot(bx, by)
        if abs(D - rho) > r:
            return None
        a = math.atan2(by, bx)
        h = math.acos(max(-1.0, min(1.0, (rho * rho + D * D - r * r) / (2 * rho * D))))
        out.append((a - h, a + h))
    return out


def blade_annulus(M, put):
    """Chapter 3: the uncut circle (ex:uncut, fig:turningcircle), the deck hull
    (prop:hullshape, fig:hull) and the effective width (ex:weffnum, fig:weff)."""
    d, y, r = M.deck_offset, M.blade_lateral[0], M.blade_radius
    w = M.cutting_width
    R = rnd(M.min_radius, 4)
    put("mTone", M.track, "{:.1f}")
    put("Rthirty", M.wheelbase / math.tan(math.radians(30)), "{:.3f}")
    d2 = rnd(d * d, 4)
    a1, a2 = rnd((R - y) ** 2, 4), rnd((R + y) ** 2, 4)
    put("ucdsq", d2, "{:.4f}")
    put("ucAone", a1, "{:.4f}")
    put("ucAtwo", a2, "{:.4f}")
    r1, r2 = rnd(math.sqrt(d2 + a1), 4), rnd(math.sqrt(d2 + a2), 4)
    put("rhoone", r1, "{:.4f}")
    put("rhotwo", r2, "{:.4f}")
    rin, rout = rnd(r1 - r, 4), rnd(r2 + r, 4)
    put("rhoin", rin, "{:.4f}")
    put("rhoout", rout, "{:.4f}")
    put("rhointwo", rin, "{:.2f}")
    put("rhoouttwo", rout, "{:.2f}")
    sin, sout = rnd(rin * rin, 4), rnd(rout * rout, 4)
    put("ucdiff", rnd(rout ** 2 - rin ** 2, 4), "{:.4f}")
    put("ucarea", math.pi * rnd(rout ** 2 - rin ** 2, 4), "{:.2f}")
    put("tcout", R + w / 2, "{:.2f}")
    put("tcin", R - w / 2, "{:.2f}")
    # the deck hull and its area
    c = 2 * y
    put("hlA", 2 * c * r, "{:.3f}")
    put("hlB", math.pi * r * r, "{:.3f}")
    put("hlaK", rnd(2 * c * r, 3) + rnd(math.pi * r * r, 3), "{:.3f}")
    # the union of the two blade discs (two discs minus their lens) and the notches
    lens = 2 * r * r * math.acos(c / (2 * r)) - (c / 2) * math.sqrt(4 * r * r - c * c)
    aB = 2 * math.pi * r * r - lens
    put("hlaB", aB, "{:.3f}")
    put("hlnotch", rnd(2 * c * r, 3) + rnd(math.pi * r * r, 3) - rnd(aB, 3), "{:.3f}")
    put("hlnotchlen", 100 * (rnd(2 * c * r, 3) + rnd(math.pi * r * r, 3) - rnd(aB, 3))
        / rnd(w, 2), "{:.1f}")
    # ex:weffnum
    put("weoutsq", sout, "{:.4f}")
    put("weinsq", sin, "{:.4f}")
    put("wetwoR", 2 * R, "{:.4f}")
    put("weff", (sout - sin) / (2 * R), "{:.4f}")
    put("flkthree", M.max_curvature, "{:.3f}")
    # the same deck shifted to the left: full lock to the left and to the right
    from dataclasses import replace

    from mowersim.coverage import effective_width
    shift = 0.2
    A = replace(M, blade_lateral=(y + shift, -y + shift))
    put("asyshift", shift, "{:.1f}")
    put("asyone", y + shift, "{:.3f}")
    put("asytwo", -y + shift, "{:.3f}")
    put("asyleft", effective_width(A, A.max_curvature), "{:.3f}")
    put("asyright", effective_width(A, -A.max_curvature), "{:.3f}")
    # fig:hull (b): a turn of radius 1 m, and the circle 1.5 mm inside the
    # outer edge of the inner disc
    Rb = 1.0
    rho = math.hypot(d, Rb - y) + r - 0.0015
    put("hullrho", rho, "{:.4f}")
    put("hullrhotwo", rho, "{:.2f}")
    (s1, e1), (s2, e2) = _disc_arcs(d, y, r, Rb, rho)
    for key, a in (("hullaones", s1), ("hullaonee", e1), ("hullatwos", s2), ("hullatwoe", e2)):
        put(key, deg(a), "{:.2f}")
    put("hullgap", 100 * (s1 - e2) * rho, "{:.1f}")


def disc_gaps(M, put):
    """Chapter 3: the gaps of the blade discs (prop:discgaps, ex:gapsnum,
    fig:gappoints and fig:fslide)."""
    d, y, r = M.deck_offset, M.blade_lateral[0], M.blade_radius
    R = rnd(M.min_radius, 4)
    r2, y2 = rnd(r * r, 4), rnd(y * y, 6)
    put("gr2", r2, "{:.4f}")
    put("gy2", y2, "{:.6f}")
    put("gs2", r2 - y2, "{:.6f}")
    s = rnd(math.sqrt(r2 - y2), 4)
    put("gsigma", s, "{:.4f}")
    t = rnd(d * y / s, 3)
    put("gdy", t, "{:.3f}")
    put("Rstar", y + t, "{:.3f}")
    put("Rstartwo", y + t, "{:.2f}")
    put("Rback", d * y / s - y, "{:.2f}")
    ds = rnd(d + s, 4)
    put("gds", ds, "{:.4f}")
    put("gdssq", ds * ds, "{:.4f}")
    put("gRsq", R * R, "{:.4f}")
    ci = math.sqrt(rnd(ds * ds, 4) + rnd(R * R, 4))
    put("gCI", ci, "{:.4f}")
    r1 = rnd(math.sqrt(rnd(d * d, 4) + rnd((R - y) ** 2, 4)), 4)
    put("gCG", r1 + r, "{:.4f}")
    # the exact band of radii with a gap, its longest gap and its area
    Rx = M.min_radius
    rho1 = math.hypot(d, Rx - y)
    CI, CG = math.hypot(d + math.sqrt(r * r - y * y), Rx), rho1 + r
    put("gband", 1000 * (CG - CI), "{:.1f}")

    def gap(rho):
        a = _disc_arcs(d, y, r, Rx, rho)
        return 0.0 if a is None else max(0.0, a[0][0] - a[1][1]) * rho
    rs = np.linspace(CI, CG, 20001)
    g = np.array([gap(x) for x in rs])
    put("glong", 100 * g.max(), "{:.1f}")
    put("garea", 1e6 * np.trapezoid(g, rs), "{:.1f}")
    U1, C = np.array([d, y]), np.array([0.0, Rx])
    G = U1 + r * (U1 - C) / rho1
    put("gGI", 100 * np.linalg.norm(G - np.array([d + math.sqrt(r * r - y * y), 0.0])), "{:.0f}")
    put("gGx", G[0], "{:.5f}")
    put("gGy", G[1], "{:.4f}")
    C3 = np.array([0.0, 3.0])                       # the gentle turn of fig:fslide
    G3 = U1 + r * (U1 - C3) / np.linalg.norm(U1 - C3)
    put("gGxthree", G3[0], "{:.4f}")
    put("gGythree", G3[1], "{:.4f}")
    # the union of the two discs: two discs minus their lens
    lens = 2 * r * r * math.acos(y / r) - 2 * y * math.sqrt(r * r - y * y)
    put("discunion", 2 * math.pi * r * r - lens, "{:.3f}")


RES = 0.05            # default side of a raster cell (m), coverage.evaluate


def raster_cells(M, put):
    """Chapter 2: the disc of a blade and the deck on the raster."""
    r, h, w = M.blade_radius, RES, M.cutting_width
    c = M.blade_lateral[0] - M.blade_lateral[1]
    put("hcm", 100 * h, "{:.0f}")
    put("hm", h)
    put("rcm", 100 * r, "{:.0f}")
    disc = rnd(math.pi * r * r / (h * h), 1)
    put("disccells", disc, "{:.1f}")
    put("twoRh", 2 * r / h, "{:.0f}")
    put("twoRhone", 2 * r / h + 1, "{:.0f}")
    put("lcr", c / r, "{:.2f}")
    put("lratio", c / (2 * r), "{:.2f}")
    put("ltworsq", 2 * r * r, "{:.3f}")
    put("lchalf", c / 2, "{:.3f}")
    q = rnd(4 * r * r - c * c, 4)
    put("lq", q, "{:.4f}")
    t1 = rnd(rnd(2 * r * r, 3) * math.acos(rnd(c / (2 * r), 2)), 5)
    t2 = rnd(c / 2 * math.sqrt(q), 5)
    put("ltermone", t1, "{:.5f}")
    put("ltermtwo", t2, "{:.5f}")
    lens = rnd(t1 - t2, 4)
    put("lens", lens, "{:.4f}")
    lc = rnd(lens / (h * h), 1)
    put("lenscells", lc, "{:.1f}")
    put("bandtwow", 2 * w)
    put("bandpir", 2 * math.pi * r * r, "{:.4f}")
    put("bandarea", rnd(2 * w, 2) + rnd(2 * math.pi * r * r, 4) - lens, "{:.2f}")
    put("deckcells", 2 * disc - lc, "{:.0f}")


OVERLAP = 0.05        # default overlap between neighbouring passes (m)


def next_pass(M, put):
    """Chapter 4: the turn into the next pass (its last section, with the
    example "Bulb turn or three-point turn?")."""
    from mowersim import Pose
    from mowersim.paths import candidates
    R4 = rnd(M.min_radius, 4)
    s = M.cutting_width - OVERLAP
    put("ocm", 100 * OVERLAP, "{:.0f}")
    put("om", OVERLAP)
    put("mgcm", 100 * MARGIN, "{:.0f}")
    put("mgm", MARGIN)
    put("sp", s)
    put("spnorm", rnd(s, 2) / R4, "{:.4f}")
    put("twoR", 2 * M.min_radius)
    a, b = Pose(0, 0, 0), Pose(0, s, math.pi)
    dub = candidates(a, b, M.min_radius, reverse=False)[0].segments(M.min_radius)
    rs = candidates(a, b, M.min_radius)[0].segments(M.min_radius)
    put("bulblen", sum(abs(g.length) for g in dub))
    put("rslen", sum(abs(g.length) for g in rs))
    words = candidates(a, b, M.min_radius)
    ties = sum(1 for wd in words if abs(wd.length - words[0].length) < 1e-6)
    put("rsties", ["one", "two", "three", "four", "five", "six"][ties - 1])
    # that example: the bulb turn (three forward arcs) and the three-point turn
    arcs = [rnd(abs(g.length), 4) for g in dub]
    put("bulbone", arcs[0], "{:.4f}")
    put("bulbtwo", arcs[1], "{:.4f}")
    r2, r4, s2 = rnd(2 * R4, 4), rnd(4 * R4, 4), rnd(s, 2)
    put("twoRfour", r2, "{:.4f}")
    put("fourRfour", r4, "{:.4f}")
    put("bulbcos", (r2 + s2) / r4, "{:.4f}")
    put("bulbdeg", deg(math.acos((r2 + s2) / r4)), "{:.1f}")
    put("tpcos", (r2 - s2) / r4, "{:.4f}")
    put("tpdeg", deg(math.acos((r2 - s2) / r4)), "{:.1f}")
    tot = rnd(sum(arcs), 4)
    put("bulbsum", tot, "{:.4f}")
    put("bulbtime", tot / M.v_turn)
    fw = [rnd(abs(g.length), 4) for g in rs if not g.reverse]
    rv = [rnd(abs(g.length), 4) for g in rs if g.reverse]
    put("tpfwd", fw[0], "{:.4f}")
    put("tprev", rv[0], "{:.4f}")
    t1, t2 = rnd(sum(fw) / M.v_turn, 3), rnd(sum(rv) / M.v_reverse, 3)
    cusps = sum(1 for g, h in zip(rs, rs[1:]) if g.reverse != h.reverse)
    put("tpcusps", cusps, "{:d}")
    put("tpfwdtime", t1, "{:.3f}")
    put("tprevtime", t2, "{:.3f}")
    put("tpshift", cusps * M.t_shift, "{:.0f}")
    put("tptime", t1 + t2 + cusps * M.t_shift)


GAP0 = 0.1            # safety margin g_0 of the pass counting rule (m), coverage.cut_cells


def measuring(M, put):
    """Chapter 5: the sampling step, the pass counting rule, the lower bound."""
    from mowersim import example_lawns
    from mowersim.coverage import effective_width, sample_step
    d, y, r, h = M.deck_offset, M.blade_lateral[0], M.blade_radius, RES
    R3 = rnd(M.min_radius, 3)
    hyp = rnd(math.hypot(d, y), 3)
    put("sthyp", hyp, "{:.3f}")
    tip = rnd(hyp + r, 3)
    put("sttip", tip, "{:.3f}")
    put("sthalf", h / 2, "{:.3f}")
    ratio = rnd(R3 / (R3 + tip), 3)
    put("stratio", ratio, "{:.3f}")
    put("stds", rnd(h / 2, 3) * ratio, "{:.4f}")
    put("stper", 1 / sample_step(M, h), "{:.0f}")
    # a corner of the footprint between two samples, at full lock
    front, half = M.wheelbase + M.front_overhang, M.body_width / 2
    far = max(math.hypot(x, yy) for x, yy in M.body_outline())
    assert abs(far - math.hypot(front, half)) < 1e-9          # a front corner
    assert max(math.hypot(x, yy) for x, yy in M.deck_outline()) < far
    put("stfront", front)
    put("stbodyhalf", half, "{:.3f}")
    far = rnd(far, 3)
    put("stbody", far, "{:.3f}")
    put("stbodysum", R3 + far, "{:.3f}")
    put("sttipsum", R3 + tip, "{:.3f}")
    put("stcornerm", rnd(h / 2, 3) * (R3 + far) / (R3 + tip), "{:.3f}")
    # what the collision test guarantees (Proposition "colltest")
    diag, move = rnd(h / math.sqrt(2), 3), rnd(h / 4 * (R3 + far) / (R3 + tip), 3)
    put("stcoldiag", diag, "{:.3f}")
    put("stcolmove", move, "{:.3f}")
    put("stcoldist", diag + rnd(h / 2, 3) + move, "{:.3f}")
    put("stcoldiam", 200 * (diag + rnd(h / 2, 3) + move), "{:.1f}")
    put("stcolpost", 100 * math.sqrt(2) * h, "{:.1f}")
    # corner of the inner front wheel beyond the side of the body, at full lock
    lock = max(abs(a) for a in M.ackermann_angles(M.max_curvature))
    put("stwheel", 100 * (M.track / 2 + M.wheel_diameter / 2 * math.sin(lock)
                          + M.wheel_width / 2 * math.cos(lock) - half), "{:.0f}")
    # depth of the grass missed between two samples of a straight segment (mm)
    put("stscallop", 1000 * (math.hypot(r, h / 4) - r), "{:.1f}")
    # counting passes
    put("gzero", GAP0, "{:.1f}")
    put("gdisc", 2 * r)
    put("ggap", 2 * r + GAP0)
    put("ghalf", (2 * r + GAP0) / 2)
    # Example "The rectangle": the lower bound
    lawn = example_lawns()["rectangle"]
    from shapely.geometry import Polygon
    A = Polygon(lawn.outer).area
    put("rectA", A, "{:.0f}")
    aK = rnd(2 * 2 * y * r, 3) + rnd(math.pi * r * r, 3)
    wmax = rnd(effective_width(M, M.max_curvature), 4)
    put("lbound", (A - aK) / wmax, "{:.1f}")
    put("lboundzero", (A - aK) / wmax, "{:.0f}")
    put("lboundw", (A - aK) / M.cutting_width, "{:.1f}")
    put("lbengage", aK / wmax, "{:.2f}")
    # half a turn at full lock: the blades cut more than a_K + w l
    htl = rnd(math.pi * rnd(M.min_radius, 4), 3)
    put("htl", htl, "{:.3f}")
    put("htbound", aK + M.cutting_width * htl, "{:.3f}")
    # ex:twoplans: one straight pass along the rectangle, blades engaged once
    c = 2 * y
    lens = 2 * r * r * math.acos(c / (2 * r)) - (c / 2) * math.sqrt(4 * r * r - c * c)
    aB = rnd(2 * math.pi * r * r - lens, 3)
    put("htcut", aB + wmax * htl, "{:.3f}")
    w, lp = rnd(M.cutting_width, 2), 17.0   # body 2.0 m long: fits on the 20 m lawn
    put("onepassl", lp, "{:.0f}")
    put("onepasscut", aB + w * lp, "{:.1f}")
    put("onepasscov", 100 * (aB + w * lp) / A, "{:.1f}")
    put("onepasseta", (w * lp - (aK - aB)) / (wmax * lp), "{:.2f}")


def measuring_by_hand(M, put):
    """Chapter 5: the small cases worked out by hand."""
    from shapely.geometry import LineString, box
    from shapely.ops import unary_union
    from mowersim.coverage import effective_width, sample_step
    from mowersim.geometry import Pose
    from mowersim.paths import fastest
    r, y, w = M.blade_radius, M.blade_lateral[0], rnd(M.cutting_width, 2)
    # the trajectory of Figure "trajectory": radius 1.5 m, a quarter turn to the
    # left, then a sixth of a turn in reverse
    assert 1 / 1.5 < M.max_curvature
    l2, l3 = rnd(1.5 * math.pi / 2, 3), rnd(1.5 * math.pi / 3, 3)
    put("mhltwo", l2, "{:.3f}")
    put("mhlthree", l3, "{:.3f}")
    times = [rnd(5 / M.v_mow, 3), rnd(l2 / M.v_turn, 3), rnd(l3 / M.v_reverse, 3)]
    for key, t in zip(("mhtone", "mhttwo", "mhtthree"), times):
        put(key, t, "{:.3f}")
    put("mhtime", sum(times) + M.t_shift)
    # steps of 0.4 m: where the discs of two successive samples cross
    put("mhcoarse", math.sqrt(r * r - 0.2 ** 2))
    # samples while a cell on the line of a blade centre is under the blade
    put("mhunder", 2 * r / sample_step(M, RES), "{:.0f}")
    # Example "corner": P at 18.4 m, heading 0 then 20 degrees, border at 20 m
    front, half, px = M.wheelbase + M.front_overhang, M.body_width / 2, 18.4
    a, b = rnd(front * math.cos(math.radians(20)), 3), rnd(half * math.sin(math.radians(20)), 3)
    put("mhcx", px, "{:.1f}")
    put("mhcfront", px + front)
    put("mhcgap", 100 * (20 - px - front), "{:.0f}")
    put("mhca", a, "{:.3f}")
    put("mhcb", b, "{:.3f}")
    put("mhcend", px + a + b, "{:.3f}")
    put("mhcoff", 100 * (px + a + b - 20), "{:.1f}")
    # Example "boundhand": parallel passes over the 20 m x 12 m rectangle, their
    # blade discs touching both ends, joined by the fastest turn
    n = math.ceil(12 / w)
    pass_length = 20 - 2 * r
    spacing = (12 - w) / (n - 1)
    turn = fastest(Pose(0, 0, 0), Pose(0, spacing, math.pi), M, before=False, after=False)
    forward = rnd(sum(sg.length for sg in turn if not sg.reverse), 2)
    aK = rnd(2 * 2 * y * r, 3) + rnd(math.pi * r * r, 3)
    wmax = rnd(effective_width(M, M.max_curvature), 4)
    bound = rnd((240 - aK) / wmax, 1)
    straight, turns = n * pass_length, rnd((n - 1) * forward, 1)
    put("mhideal", 240 / w, "{:.1f}")
    put("mhq", 12 / w, "{:.1f}")
    put("mhn", n, "{:d}")
    put("mhnturn", n - 1, "{:d}")
    put("mhnw", n * w)
    put("mhdisc", 2 * r, "{:.1f}")
    put("mhpass", pass_length, "{:.1f}")
    put("mhstraight", straight, "{:.1f}")
    put("mhturn", forward)
    put("mhturns", turns, "{:.1f}")
    put("mhtotal", straight + turns, "{:.1f}")
    put("mhmore", 100 * (straight + turns) / bound - 100, "{:.0f}")
    put("mhdiff", straight + turns - bound, "{:.1f}")
    bound_n, bound_wn = rnd((240 - n * aK) / wmax, 1), rnd((240 - n * aK) / w, 1)
    put("mhboundn", bound_n, "{:.1f}")
    put("mhboundwn", bound_wn, "{:.1f}")
    put("mhpct", 100 * straight / bound_n - 100, "{:.0f}")
    put("mhgap", straight - bound_n, "{:.1f}")
    put("mhgapw", bound_wn - bound_n, "{:.1f}")
    put("mhgapover", straight - bound_wn, "{:.1f}")
    swept = unary_union([LineString([(r, w / 2 + i * spacing + s), (20 - r, w / 2 + i * spacing + s)])
                         .buffer(r, quad_segs=100) for i in range(n) for s in (y, -y)])
    put("mhuncut", 240 - swept.intersection(box(0, 0, 20, 12)).area, "{:.1f}")
    # Example "shifteddeck": the deck of Chapter 3 shifted by 0.2 m, full lock right
    k, d = rnd(M.max_curvature, 4), M.deck_offset
    y1, y2 = y + 0.2, -y + 0.2
    first = rnd((y1 - y2) * (1 + (y1 + y2) / 2 * k), 4)
    r1 = rnd(math.sqrt((d * k) ** 2 + (1 + y1 * k) ** 2), 4)
    r2 = rnd(math.sqrt((d * k) ** 2 + (1 + y2 * k) ** 2), 4)
    put("mhsone", first, "{:.4f}")
    put("mhsrone", r1, "{:.4f}")
    put("mhsrtwo", r2, "{:.4f}")
    second = rnd(r * (r1 + r2), 4)
    put("mhshalf", second, "{:.4f}")
    wright = rnd(first + second, 3)
    put("mhsright", wright, "{:.3f}")
    put("mhsbound", (240 - aK) / wright, "{:.1f}")


SLACK = 0.05          # the usual slack of zeta_1 (m), planning.planner.plan


def headland(M, put):
    """Chapter 6: the swing-out (ex:swingnum), the first clearance and the
    number of headland passes (ex:twopasses, fig:depth)."""
    from mowersim.planning.common import deck_front, lateral_half_width
    from mowersim.planning.swaths import turn_ahead
    w, s = M.cutting_width, M.cutting_width - OVERLAP
    b = lateral_half_width(M)
    put("bmax", b, "{:.3f}")
    af, bf = M.wheelbase + M.front_overhang, M.body_width / 2
    put("af", af)
    put("bf", bf, "{:.3f}")
    dx, dy = M.deck_offset + M.blade_radius + M.deck_margin, b
    put("deckfx", dx)
    R = rnd(M.min_radius, 2)
    put("swRb", R + b, "{:.3f}")
    put("swdeck", math.hypot(dx, R + b), "{:.3f}")
    put("swafsq", af * af, "{:.4f}")
    put("swbsq", (R + bf) ** 2, "{:.4f}")
    root = rnd(math.sqrt(rnd(af * af, 4) + rnd((R + bf) ** 2, 4)), 4)
    put("swroot", root, "{:.4f}")
    put("swrootthree", root, "{:.3f}")
    put("swe", root - (R + b), "{:.3f}")
    put("swRbf", R + bf, "{:.3f}")
    psi = deg(math.atan(af / (R + bf)))
    put("swpsi", psi, "{:.1f}")
    put("swpsizero", psi, "{:.0f}")
    put("swheading", 90 - rnd(psi, 1), "{:.1f}")
    for k, key in ((2, "two"), (4, "four"), (8, "eight")):
        Rk = k * M.min_radius
        put(f"swR{key}", Rk, "{:.2f}" if k < 8 else "{:.1f}")
        put(f"swe{key}", math.hypot(af, Rk + bf) - (Rk + b))
    # the rear corner at the start of a turn (cm)
    ar = M.rear_overhang
    put("swrearcm", 100 * (math.hypot(ar, R + bf) - (R + b)), "{:.1f}")
    # the least excess of the front corner in the last arc of a shift back, over
    # the shifts and radii that solve_corner_shift tries
    least = math.inf
    for k in (2, 4, 8):
        Rs = k * M.min_radius
        rho, psi = math.hypot(af, Rs + bf), math.atan(af / (Rs + bf))
        for i in range(1, 16):
            alpha = math.acos(1 - 0.1 * i / (2 * Rs))
            least = min(least, rho * math.cos(max(psi - alpha, 0.0)) - (Rs + b))
    put("shiftleast", least, "{:.3f}")
    # the first clearance and the number of headland passes
    c1 = b + MARGIN + SLACK
    put("cone", c1, "{:.3f}")
    put("conestrip", c1 - w / 2)
    put("conefar", c1 + w / 2)
    put("mgslack", MARGIN + SLACK)
    put("ringtwo", c1 + s, "{:.3f}")
    put("ringtwoin", c1 + s - w / 2)
    put("lambda", s)
    a = turn_ahead(M, s)
    put("aturn", a, "{:.3f}")
    put("aturntwo", a)
    df = deck_front(M)
    put("dr", df)
    put("dfmid", M.deck_offset + math.sqrt(M.blade_radius ** 2 - M.blade_lateral[0] ** 2),
        "{:.3f}")
    q = (rnd(a, 3) + MARGIN - rnd(df, 2) - rnd(c1, 3) - rnd(w / 2, 3)) / rnd(s, 2)
    put("hpq", q, "{:.3f}")
    n = 1 + math.ceil(q)
    put("hpn", n, "{:d}")
    put("hpreach", c1 + (n - 1) * s + w / 2)
    put("hpneed", a + MARGIN - df)
    put("hpstop", a + MARGIN, "{:.3f}")
    put("hpdeckback", a + MARGIN - df, "{:.3f}")
    put("hpfixed", rnd(df, 2) + rnd(c1, 3) + rnd(w / 2, 3))
    headland_by_hand(M, put, c1)


def headland_by_hand(M, put, c1):
    """Chapter 6: the rectangle offset (ex:offsetrect), three moments of a
    quarter turn (ex:swingmoments), a round lawn (ex:roundlawn), the least shift
    (ex:leastshift) and the reach of the turn at the end of a pass."""
    from mowersim import Pose, Trajectory
    from mowersim.planning.common import lateral_half_width
    from mowersim.planning.swaths import fastest_turn, turn_ahead
    c, b, R = rnd(c1, 3), lateral_half_width(M), rnd(M.min_radius, 2)
    s = M.cutting_width - OVERLAP
    af, bf = M.wheelbase + M.front_overhang, M.body_width / 2
    put("heoL", 20 - 2 * c)
    put("heoW", 12 - 2 * c)
    put("heomit", c * math.sqrt(2), "{:.3f}")
    put("heox", 10 + c, "{:.3f}")
    put("heoy", 7 + c, "{:.3f}")
    # room left before the line of the right side, at the two ends of the turn
    put("hestart", (R + b) - af, "{:.3f}")
    put("heend", (R + b) - (R + bf), "{:.3f}")

    def excess(radius):                       # e(R): the front corner decides
        return math.hypot(af, radius + bf) - (radius + b)
    # a round lawn of radius 3 m: two pushes
    r1 = 3 - c
    put("herone", r1, "{:.3f}")
    put("heronefar", rnd(math.hypot(af, r1 + bf), 3), "{:.3f}")
    put("heroneout", rnd(math.hypot(af, r1 + bf), 3) - 3, "{:.3f}")
    e1 = rnd(excess(r1), 3)
    put("herones", e1, "{:.3f}")
    push = rnd(e1 + 0.05, 3)
    put("heronep", push, "{:.3f}")
    r2 = rnd(r1 - push, 3)
    put("hertwo", r2, "{:.3f}")
    e2 = rnd(excess(r2), 3)
    put("hertwos", e2, "{:.3f}")
    push2 = rnd(e2 + 0.05 - push, 3)
    put("hertwop", push2, "{:.3f}")
    r3 = rnd(r2 - push2, 3)
    put("herthree", r3, "{:.3f}")
    far = rnd(math.hypot(af, r3 + bf), 3)
    put("herthreefar", far, "{:.3f}")
    put("herthreeroom", 3 - far, "{:.3f}")
    # the least excess of a shift back: 0.1 m to the side, arcs of 8 Rmin
    Rs = rnd(8 * M.min_radius, 2)
    al = rnd(deg(math.acos(1 - 0.1 / (2 * Rs))), 2)
    ps = rnd(deg(math.atan(af / (Rs + bf))), 2)
    rho = rnd(math.hypot(af, Rs + bf), 4)
    put("hesR", Rs)
    put("hesRtwo", 2 * Rs)
    put("hesRb", Rs + b, "{:.3f}")
    put("hesRbf", Rs + bf, "{:.3f}")
    put("hesal", al)
    put("hesps", ps)
    put("hesdiff", ps - al)
    put("hesrho", rho, "{:.4f}")
    assert abs(rho * math.cos(math.radians(ps - al)) - (Rs + b) - 0.053) < 5e-4
    put("hesad", 2 * Rs * math.sin(math.radians(al)))
    # the turn at the end of a pass: angles of the arcs, second cusp, rear corner
    turn = fastest_turn(M, s)
    assert [(g.curvature > 0, g.reverse) for g in turn] == [
        (True, False), (False, True), (True, False)]
    ang = [deg(g.length * M.max_curvature) for g in turn]
    for key, a in zip(("one", "two", "three"), ang):
        put(f"heta{key}", a, "{:.1f}")
    cusp = Trajectory(Pose(0, 0, 0)).extend(turn[:2]).end
    th, x = rnd(deg(cusp.theta), 1), rnd(cusp.x, 3)
    put("hetth", th, "{:.1f}")
    put("hetx", x, "{:.3f}")
    put("hety", cusp.y, "{:.3f}")
    p1 = rnd(-M.rear_overhang * math.cos(math.radians(th)), 3)
    p2 = rnd(bf * math.sin(math.radians(th)), 3)
    put("hetpone", p1, "{:.3f}")
    put("hetptwo", p2, "{:.3f}")
    assert abs(x + p1 + p2 - rnd(turn_ahead(M, s), 3)) < 1e-9


def swaths(M, put):
    """Chapter 7: the interior of the rectangle, the shift, the forward turns,
    nine passes and the headland for the forward turns."""
    from itertools import permutations
    from mowersim import Pose, example_lawns
    from mowersim.paths import candidates, path_time
    from mowersim.planning.common import deck_front, lateral_half_width
    from mowersim.planning.swaths import swaths as swath_lines
    from mowersim.planning.swaths import (estimate_time, min_forward_jump, order_cost,
                                          pass_order, turn_ahead, turn_time, width)
    from shapely.geometry import Polygon
    w, s, d, o = M.cutting_width, M.cutting_width - OVERLAP, M.deck_offset, OVERLAP
    R = M.min_radius
    c1 = rnd(lateral_half_width(M) + MARGIN + SLACK, 3)
    # ex:rectinterior: the interior of the rectangle
    x0, y0, x1, y1 = (min(p[0] for p in example_lawns()["rectangle"].outer),
                      min(p[1] for p in example_lawns()["rectangle"].outer),
                      max(p[0] for p in example_lawns()["rectangle"].outer),
                      max(p[1] for p in example_lawns()["rectangle"].outer))
    put("rectL", x1 - x0, "{:.0f}")
    put("rectW", y1 - y0, "{:.0f}")
    c2 = rnd(c1 + rnd(s, 2), 3)
    put("ctwo", c2, "{:.3f}")
    off = rnd(c2 + rnd(w / 2, 3) - o, 2)
    put("rioff", off)
    put("rioffx", 2 * off)
    L, W = rnd(x1 - x0 - 2 * off, 2), rnd(y1 - y0 - 2 * off, 2)
    put("riL", L)
    put("riW", W)
    q = rnd((W - w + 2 * o) / rnd(s, 2), 3)
    put("riq", q, "{:.3f}")
    put("riN", 1 + math.ceil(q), "{:d}")
    D2 = rnd(W - w + 2 * o, 2)
    put("riD", D2)                                 # from the first pass to the last
    put("riNgless", math.ceil(q) - 1, "{:d}")       # gaps equal to the spacing
    # the first pass seen from the boundary, and the room for a turn after two rings
    put("firstpos", off + w / 2 - o, "{:.3f}")
    put("firstfrom", off - o)
    put("firstto", off + w - o)
    put("axletwo", off + d + M.blade_radius)
    put("roomtwo", off + d + M.blade_radius - MARGIN)
    # the interior of the rectangle mowed in three directions (Section sec:direction)
    box = Polygon([(0, 0), (L, 0), (L, W), (0, W)])
    for name, a in (("zero", 0.0), ("diag", 45.0), ("right", 90.0)):
        sw = swath_lines(box, math.radians(a), M, o)
        wd = L * abs(math.sin(math.radians(a))) + W * abs(math.cos(math.radians(a)))
        assert abs(wd - width(box, math.radians(a))) < 1e-9
        length = sum(float(np.linalg.norm(x.b - x.a)) for x in sw)
        put(f"dir{name}W", wd)
        put(f"dir{name}N", len(sw), "{:d}")
        put(f"dir{name}len", length, "{:.1f}")
        if a == 0:      # as the text computes it, from the rounded values
            t0 = rnd(length, 1) / M.v_mow + (len(sw) - 1) * rnd(turn_time(M, s), 2)
            put("dirzerosec", t0, "{:.0f}")
        put(f"dir{name}time", estimate_time(box, math.radians(a), M, o, turn_time(M, s)) / 60)
    put("diagri", math.hypot(L, W))
    # the condition with the overlap, with two and three rings
    df = deck_front(M)
    a1 = turn_ahead(M, s)
    j = min_forward_jump(M, s)
    a3 = max(turn_ahead(M, j * s), turn_ahead(M, (j + 1) * s))
    put("condtwo", c1 + s + w / 2 - o)
    put("condtwoneed", rnd(a1, 3) + MARGIN - df, "{:.3f}")
    put("condthree", c1 + 2 * s + w / 2 - o)
    put("roomthree", c1 + 2 * s + w / 2 - o - MARGIN + df)    # what three rings leave
    # the shift between the ends of two passes
    put("dminusr", d - M.blade_radius)
    put("twod", 2 * d)
    put("twodone", 2 * d, "{:.1f}")
    T = {k: turn_time(M, k * s) for k in range(1, 11)}
    for k in range(1, 9):
        put("T" + "one two three four five six seven eight".split()[k - 1], T[k])
    put("Tonefwd", turn_time(M, s, reverse=False))
    # the nearest pass that a forward turn R+S+L+ reaches (prop:forwardright)
    put("rslfrom", 2 * math.sqrt(R * R - d * d))
    # the order with jumps on the rectangle: the gap before the last pass, and
    # the jump of three passes that ends or starts there
    D3 = y1 - y0 - 2 * (c1 + 2 * s + w / 2 - o) - w + 2 * o
    last = D3 - (math.ceil(D3 / s - 1e-9) - 1) * s
    put("lastgap", last)
    put("shortjump", 2 * s + last)
    put("shortjumptime", turn_time(M, 2 * s + last))
    # the turn over that jump: a loop driven forward, against the words with reverse
    speeds = (M.v_mow, M.v_turn, M.v_reverse, M.t_shift)

    def rs_time(jump):
        return min(path_time(w.segments(R), *speeds, before=False, after=False)
                   for w in candidates(Pose(0, 0, 0), Pose(2 * d, jump, math.pi), R))
    short = min(candidates(Pose(0, 0, 0), Pose(2 * d, 2 * s + last, math.pi), R),
                key=lambda w: path_time(w.segments(R), *speeds, False, False))
    assert (short.letters, [t > 0 for t in short.lengths]) == ("LRL", [True, False, True])
    put("shortjumprs", rs_time(2 * s + last))
    # a jump near the limit, where another word is the fastest if the stop at its end is
    # forgotten
    near = 2.6
    words = candidates(Pose(0, 0, 0), Pose(2 * d, near, math.pi), R)
    alone = min(words, key=lambda w: path_time(w.segments(R), *speeds))
    joined = min(words, key=lambda w: path_time(w.segments(R), *speeds, False, False))
    assert (alone.letters, [t > 0 for t in alone.lengths]) == ("LRLR", [True, True, False, False])
    assert (joined.letters, [t > 0 for t in joined.lengths]) == ("LRL", [True, False, True])
    assert turn_time(M, near) < rs_time(near)
    put("nearjump", near)
    put("nearjumprs", rs_time(near))
    put("nearjumpalone", path_time(alone.segments(R), *speeds))
    put("nearjumpstop", path_time(alone.segments(R), *speeds, False, False))
    reach = turn_ahead(M, 2 * s + last)
    put("shortjumpahead", reach, "{:.3f}")
    room = c1 + 2 * s + w / 2 - o - MARGIN + df
    put("shortjumplack", 100 * (reach - room), "{:.1f}")    # cm
    # the length of the shortest forward path: at the limit (two arcs), over that jump
    # and into the next pass; below the limit it is always the loop R+L+R+

    def forward(jump):
        return candidates(Pose(0, 0, 0), Pose(2 * d, jump, math.pi), R, reverse=False)[0]
    limit = 2 * math.sqrt(R * R - d * d)
    assert all(forward(x / 100).letters == "RLR" for x in range(1, math.ceil(100 * limit)))
    alpha = math.pi / 2 - math.atan2(limit, 2 * d)
    assert abs(forward(limit + 1e-9).length - (math.pi + 2 * alpha)) < 1e-3
    put("looplimlen", (math.pi + 2 * alpha) * R)
    put("shortjumplen", forward(2 * s + last).length * R)
    put("onefwdlen", forward(s).length * R)
    loop = [x / 100 for x in range(1, int(200 * R))
            if turn_time(M, x / 100) < rs_time(x / 100) - 1e-9]
    assert loop == [x / 100 for x in range(round(100 * loop[0]), round(100 * loop[-1]) + 1)]
    put("loopfrom", loop[0])
    put("loopto", loop[-1])
    put("afwd", a3, "{:.3f}")
    put("afwdtwo", a3)
    put("afwdmore", turn_ahead(M, 4 * s) - a1)
    put("jumpfour", 4 * s)
    put("jumptwo", 2 * s)
    put("jumpthree", 3 * s)
    put("Tslope", (T[10] - T[5]) / 5, "{:.1f}")
    # three passes over: R+S+L+ by hand (Example ex:threeover), and two passes over
    wd = candidates(Pose(0, 0, 0), Pose(2 * d, 3 * s, math.pi), R, reverse=False)[0]
    R4, D = rnd(R, 4), rnd(3 * s, 2)
    lS = rnd(math.sqrt((2 * d) ** 2 + D * D - 4 * R4 * R4), 3)
    a1deg, a2deg = rnd(deg(math.atan2(2 * R4, lS)), 1), rnd(deg(math.atan2(D, 2 * d)), 1)
    al = math.atan2(2 * R4, lS) - math.atan2(D, 2 * d)
    assert abs(a1deg - a2deg - deg(al)) < 0.05
    put("tocentres", math.hypot(2 * d, D), "{:.3f}")
    put("twocentres", math.hypot(2 * d, 2 * s), "{:.3f}")
    put("toline", lS, "{:.3f}")
    put("toaone", a1deg, "{:.1f}")
    put("toatwo", a2deg, "{:.1f}")
    put("toalpha", a1deg - a2deg, "{:.1f}")
    ra, la = rnd(al * R4, 3), rnd((math.pi + al) * R4, 3)
    put("toright", ra, "{:.3f}")
    put("toleft", la, "{:.3f}")
    tarc, tline = rnd((ra + la) / M.v_turn, 3), rnd(lS / M.v_mow, 3)
    put("toarct", tarc, "{:.3f}")
    put("tolinet", tline, "{:.3f}")
    put("totime", tarc + tline)
    assert abs(tarc + tline - T[3]) < 0.005 and abs(ra - abs(wd.segments(R)[0].length)) < 0.001
    put("tothetaS", deg(math.atan2(D - 2 * R4, 2 * d)), "{:.1f}")
    put("tothetaabs", -deg(math.atan2(D - 2 * R4, 2 * d)), "{:.1f}")
    put("tody", D - rnd(2 * R, 2))
    put("toloopdeg", 360 + rnd(deg(math.atan2(D - 2 * R4, 2 * d)), 1), "{:.1f}")
    # ex:fourover: four passes over, L+S+L+
    R3, D = rnd(R, 3), rnd(4 * s, 2)
    arcs = rnd(math.pi * R3, 3)
    line = rnd(math.hypot(2 * d, D - 2 * R3), 3)
    put("fotwoR", 2 * R3, "{:.3f}")
    put("fody", D - 2 * R3, "{:.3f}")
    put("foarcs", arcs, "{:.3f}")
    put("foline", line, "{:.3f}")
    put("folen", arcs + line, "{:.3f}")
    ta, tl = rnd(arcs / M.v_turn, 3), rnd(line / M.v_mow, 3)
    put("foarct", ta, "{:.3f}")
    put("folinet", tl, "{:.3f}")
    put("fot", ta + tl)
    # fig:forwardturn, to scale: the two centres and the ends of the line
    beta = math.atan2(D - 2 * R, 2 * d)
    put("fobeta", deg(beta) - 90, "{:.1f}")
    put("foCtwoy", D - R)
    for key, c in (("Tone", (0.0, R)), ("Ttwo", (2 * d, D - R))):
        put(f"fo{key}x", c[0] + R * math.sin(beta), "{:.3f}")
        put(f"fo{key}y", c[1] - R * math.cos(beta), "{:.3f}")
    small_orders(M, put, {k: rnd(T[k], 2) for k in T}, T)
    # Example ex:ninepasses: nine passes
    order = pass_order(9, "skip", M, s)
    put("nineorder", ", ".join(str(i) for i in order))
    jumps = [abs(a - b) for a, b in zip(order, order[1:])]
    put("ninejumps", ", ".join(str(i) for i in jumps))
    Tr = {k: rnd(T[k], 2) for k in T}
    put("ninelateral", 8 * Tr[1], "{:.1f}")
    terms = []
    for k in sorted(set(jumps)):
        n = jumps.count(k)
        terms.append(f"{Tr[k]:.2f}" if n == 1 else f"{n} \\times {Tr[k]:.2f}")
    put("nineexpr", " + ".join(terms))
    cost = rnd(sum(Tr[k] for k in jumps), 2)
    put("ninecost", cost)
    put("nineforward", "all forward turns" if min(jumps) >= j else "not all forward turns")
    best = min(order_cost(list(p), T) for p in permutations(range(9)))
    put("ninebrute", "gives the same cost: here the local search finds the best order"
        if best > order_cost(order, T) - 1e-9 else
        f"gives {best:.2f} s: here the local search misses the best order")
    # ex:jumpheadland: headland passes for the forward turns
    q3 = rnd((rnd(a3, 3) + MARGIN - rnd(df, 2) - c1 - rnd(w / 2, 3)) / rnd(s, 2), 3)
    put("hpqthree", q3, "{:.3f}")
    put("hpnthree", 1 + math.ceil(q3), "{:d}")


def small_orders(M, put, Tr, T):
    """Chapter 7: four and five passes ordered by hand (``Tr``: the turn times as the
    text shows them, ``T``: the exact ones)."""
    from itertools import combinations, permutations
    from mowersim.planning.swaths import order_cost, pass_order

    def cost(o):
        return rnd(order_cost(list(o), Tr), 2)
    # orders of four passes: the steps of the local search from the lateral order
    run = ["0123", "1023", "2013", "2103", "2130", "1302"]
    values = [cost(map(int, o)) for o in run]
    assert values == sorted(values, reverse=True)
    for o, v in zip(run, values):
        put("ord" + o, v)
        assert abs(v - order_cost([int(i) for i in o], T)) < 0.006
    assert pass_order(4, "skip", M) == [1, 3, 0, 2]
    for n, o in ((4, (1, 3, 0, 2)), (5, (3, 0, 4, 1, 2))):
        best = min(order_cost(list(p), T) for p in permutations(range(n)))
        assert abs(order_cost(list(o), T) - best) < 1e-9
    put("ord0213", cost((0, 2, 1, 3)))
    put("ord0312", cost((0, 3, 1, 2)))
    put("fivelat", cost(range(5)))
    put("fivebest", cost((3, 0, 4, 1, 2)))
    put("fivedear", 2 * Tr[3] + 2 * Tr[2])
    # the table of the dynamic programming for four passes: dp<set>e<end>
    best = {((i,), i): 0.0 for i in range(4)}
    for size in (2, 3, 4):
        for S in combinations(range(4), size):
            for i in S:
                rest = tuple(k for k in S if k != i)
                best[S, i] = rnd(min(best[rest, k] + Tr[abs(i - k)] for k in rest), 2)
                put("dp" + "".join(map(str, S)) + f"e{i}", best[S, i])
    assert min(best[(0, 1, 2, 3), i] for i in range(4)) == cost((1, 3, 0, 2))


def ramps(M, put):
    """Chapter 10: the steering rate, the ramp to full lock (ex:fullramp)
    and the U-turn with ramps (ex:ccnumbers)."""
    from scipy.integrate import quad
    rate = M.max_steer_rate_deg
    dmax = M.max_steer_deg
    put("cossq", 1 / math.cos(math.radians(dmax)) ** 2)
    put("raterad", math.radians(rate), "{:.3f}")
    mu = math.radians(rate) / (M.wheelbase * M.v_turn)    # exact from here on; the
    put("mu", mu, "{:.3f}")                               # example shows them rounded
    put("murev", math.radians(rate) / (M.wheelbase * M.v_reverse), "{:.3f}")
    lc = M.max_curvature / mu
    put("lc", lc, "{:.3f}")
    put("ramptime", math.tan(math.radians(dmax)) / math.radians(rate))
    put("stopturn", M.t_shift * rate, "{:.0f}")
    put("locktime", dmax / rate, "{:.1f}")
    put("twodmax", 2 * dmax, "{:.0f}")
    # ex:ccnumbers: the ramp from straight to full lock, then the U-turn
    xc = quad(lambda s: math.cos(mu * s * s / 2), 0, lc)[0]
    yc = quad(lambda s: math.sin(mu * s * s / 2), 0, lc)[0]
    tc = mu * lc * lc / 2
    put("xc", xc, "{:.3f}")
    put("yc", yc, "{:.3f}")
    put("thc", tc, "{:.3f}")
    put("thcdeg", deg(mu * lc * lc / 2), "{:.1f}")
    put("twothc", 2 * tc, "{:.3f}")
    R = M.min_radius
    mx, my = xc - R * math.sin(tc), yc + R * math.cos(tc)
    put("Mx", mx, "{:.3f}")
    put("My", my, "{:.3f}")
    put("Mxtwo", mx)
    put("uwidth", 2 * my)
    length = 2 * lc + R * (math.pi - 2 * tc)
    put("ulen", length)
    put("uhalf", math.pi * M.min_radius)
    put("uextra", (length - math.pi * M.min_radius) / M.v_turn, "{:.1f}")


def later_chapters(M, put):
    """Chapters 8, 11 and 12: the smallest cell, the lookahead of pure pursuit,
    the time per metre of pass."""
    from mowersim.follow import Follower
    put("mincell", 4 * M.cutting_width ** 2, "{:.1f}")
    L0 = Follower().lookahead
    put("ldzero", L0, "{:.1f}")
    put("ldstraight", L0 * M.v_mow / M.v_turn)
    put("permetre", 1 / M.v_mow)
    import inspect
    from mowersim.planning.learn import cell_time
    put("learnborder", inspect.signature(cell_time).parameters["border"].default)


ALL = [raster_cells, next_pass, measuring, measuring_by_hand, headland, swaths, ramps, later_chapters, mower_table, first_examples, full_lock, one_metre, blade_annulus, disc_gaps]


def compute(M, put):
    def put_half_up(key, value, fmt="{:.2f}"):
        m = re.fullmatch(r"\{:\.(\d+)f\}", fmt)
        if m and not isinstance(value, str):
            value = rnd(value, int(m.group(1)))
        put(key, value, fmt)
    for f in ALL:
        f(M, put_half_up)
