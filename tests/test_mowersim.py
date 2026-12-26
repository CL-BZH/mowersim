import math
import random

import numpy as np
import pytest

from mowersim import (Lawn, Mower, Pose, Trajectory, advance, candidates, effective_width,
                      evaluate, example_lawns, length_lower_bound)
from mowersim.demo import back_and_forth
from mowersim.geometry import rectangle, signed_area
from mowersim.paths import dubins_words, fastest, path_time, pify, shortest

M = Mower()


def random_pose(rng, span=5.0):
    return Pose(rng.uniform(-span, span), rng.uniform(-span, span), rng.uniform(-math.pi, math.pi))


def euler(start, segments, h=1e-4):
    """Independent integration of the kinematic model (midpoint rule, tiny steps)."""
    x, y, th = start
    for s in segments:
        n = int(s.length / h) + 1
        ds = s.length / n * (-1 if s.reverse else 1)
        for _ in range(n):
            x += ds * math.cos(th + 0.5 * s.curvature * ds)
            y += ds * math.sin(th + 0.5 * s.curvature * ds)
            th += s.curvature * ds
    return x, y, th


# ------------------------------------------------------------------- geometry
def test_area_orientation_and_holes():
    sq = rectangle(0, 0, 4, 3)
    assert signed_area(np.array(sq)) == pytest.approx(12)
    lawn = Lawn.make(sq[::-1], holes=[rectangle(1, 1, 2, 2)])   # given clockwise
    assert lawn.area == pytest.approx(11)
    assert lawn.contains([[0.5, 0.5], [1.5, 1.5], [5, 5]]).tolist() == [True, False, False]


@pytest.mark.parametrize("outer, holes, message", [
    # a border that crosses itself: the shoelace formula gives the area 0
    ([[0, 0], [10, 10], [10, 0], [0, 10]], [], "outer boundary crosses or touches itself"),
    # a vertex on another edge, a vertex met twice, an edge walked back and forth
    ([[0, 0], [4, 0], [4, 4], [2, 0], [0, 4]], [], "crosses or touches itself"),
    ([[0, 0], [2, 2], [4, 0], [4, 4], [2, 2], [0, 4]], [], "crosses or touches itself"),
    ([[0, 0], [4, 0], [6, 0], [4, 0], [4, 4], [0, 4]], [], "crosses or touches itself"),
    (rectangle(0, 0, 10, 10), [[[2, 2], [4, 4], [4, 2], [2, 4]]], "hole 1 crosses"),
    # a hole across the border, against it, outside
    (rectangle(0, 0, 10, 10), [rectangle(8, 4, 12, 6)], "hole 1 is not inside"),
    (rectangle(0, 0, 10, 10), [rectangle(4, 0, 6, 2)], "hole 1 is not inside"),
    (rectangle(0, 0, 10, 10), [rectangle(1, 1, 2, 2), rectangle(20, 1, 22, 2)],
     "hole 2 is not inside"),
    # holes that overlap, share an edge, share a corner, one inside the other
    (rectangle(0, 0, 10, 10), [rectangle(2, 2, 5, 5), rectangle(4, 4, 7, 7)], "holes 1 and 2"),
    (rectangle(0, 0, 10, 10), [rectangle(2, 2, 5, 5), rectangle(5, 2, 7, 5)], "holes 1 and 2"),
    (rectangle(0, 0, 10, 10), [rectangle(2, 2, 5, 5), rectangle(5, 5, 7, 7)], "holes 1 and 2"),
    (rectangle(0, 0, 10, 10), [rectangle(2, 2, 7, 7), rectangle(3, 3, 4, 4)], "holes 1 and 2"),
])
def test_make_refuses_what_is_not_a_lawn(outer, holes, message):
    with pytest.raises(ValueError, match=message):
        Lawn.make(outer, holes)


def test_make_accepts_flat_vertices_and_thin_gaps():
    # a vertex in the middle of an edge, a hole 0.1 mm from the border
    outer = [[0, 0], [5, 0], [10, 0], [10, 10], [0, 10]]
    lawn = Lawn.make(outer, holes=[rectangle(4, 0.0001, 6, 2)])
    assert lawn.area == pytest.approx(100 - 2 * 1.9999)
    for lawn in example_lawns().values():
        assert Lawn.from_dict(lawn.to_dict()).area == pytest.approx(lawn.area)


def test_example_lawns_round_trip(tmp_path):
    for name, lawn in example_lawns().items():
        p = tmp_path / f"{name}.json"
        import json
        p.write_text(json.dumps(lawn.to_dict()))
        again = Lawn.from_file(p)
        assert again.area == pytest.approx(lawn.area, rel=1e-6)
        assert again.contains([[again.start.x, again.start.y]])[0]


def test_no_vertex_is_lost_in_map_coordinates():
    # a tolerance relative to the coordinates would take the first and the last vertex,
    # 12 m apart, for the same point: area 120 instead of 240
    x, y = 5e5, 4.6e6
    outer = [(x, y), (x + 20, y), (x + 20, y + 12), (x, y + 12)]
    for border in (outer, outer + outer[:1], outer[::-1]):      # with the first repeated
        lawn = Lawn.make(border)
        assert len(lawn.outer) == 4 and lawn.area == pytest.approx(240, abs=1e-6)


# --------------------------------------------------------------------- mower
def test_mower_derived_quantities():
    assert M.min_radius == pytest.approx(M.wheelbase / math.tan(math.radians(M.max_steer_deg)))
    assert M.cutting_width == pytest.approx(0.97)
    left, right = M.ackermann_angles(M.max_curvature)
    # inner (left) wheel turns more; the bicycle angle lies between the two
    assert left > M.steering_angle(M.max_curvature) > right > 0


def test_mower_refuses_a_turn_inside_its_track():
    # R = L / tan(76 deg) = 0.30 m, less than half the track (0.40 m): the centre of the
    # turn would be between the front wheels
    with pytest.raises(ValueError, match="half the track"):
        Mower(max_steer_deg=76)
    # a radius just above half the track: the inner wheel is almost across the mower, and
    # the two wheel axes still pass through the centre of rotation (0, R)
    m = Mower(max_steer_deg=math.degrees(math.atan(1.20 / 0.401)))
    for sign in (1, -1):
        r = sign * m.min_radius
        left, right = m.ackermann_angles(1 / r)
        inner, outer = (left, right) if sign > 0 else (right, left)
        assert 0 < sign * outer < sign * m.steering_angle(1 / r) < sign * inner < math.pi / 2
        for angle, y in ((left, m.track / 2), (right, -m.track / 2)):
            # wheel centre (L, y), axis along (-sin, cos): where it meets the rear axle line
            assert y + m.wheelbase * math.cos(angle) / math.sin(angle) == pytest.approx(r)


# ---------------------------------------------------------------- kinematics
def test_arc_is_exact():
    rng = random.Random(0)
    for _ in range(20):
        p = random_pose(rng)
        k = rng.uniform(-M.max_curvature, M.max_curvature)
        s = rng.uniform(-3, 3)
        seg = Trajectory(p).then(k, abs(s), reverse=s < 0).segments
        x, y, th = euler(p, seg)
        q = advance(p, k, s)
        assert math.hypot(q.x - x, q.y - y) < 1e-6 and abs(pify(q.theta - th)) < 1e-6


def test_full_circle_returns_to_start():
    t = Trajectory(Pose(1, 2, 0.3)).then(M.max_curvature, 2 * math.pi * M.min_radius)
    e = t.end
    assert (e.x, e.y) == pytest.approx((1, 2), abs=1e-9)


def test_trajectory_counts_direction_changes():
    t = Trajectory(Pose(0, 0, 0)).then(0, 1).then(0.5, 1, reverse=True).then(0, 1)
    assert t.direction_changes() == 2 and t.length == 3


# --------------------------------------------------------------------- paths
def test_reeds_shepp_reaches_the_goal_independently():
    rng = random.Random(1)
    for _ in range(200):
        a, b = random_pose(rng), random_pose(rng)
        segs = shortest(a, b, M.min_radius)
        x, y, th = euler(a, segs)
        assert math.hypot(x - b.x, y - b.y) < 1e-6 and abs(pify(th - b.theta)) < 1e-6
        assert all(abs(s.curvature) <= M.max_curvature + 1e-12 for s in segs)


def test_reeds_shepp_all_48_words_occur():
    rng = random.Random(2)
    seen = set()
    for _ in range(3000):
        for w in candidates(random_pose(rng), random_pose(rng), 1.0):
            seen.add((w.letters, tuple(t > 0 for t in w.lengths)))
    assert len(seen) == 48


def test_reeds_shepp_is_a_symmetric_distance_with_triangle_inequality():
    rng = random.Random(3)
    d = lambda a, b: candidates(a, b, 1.0)[0].length  # noqa: E731
    for _ in range(300):
        a, b, c = random_pose(rng), random_pose(rng), random_pose(rng)
        assert d(a, b) == pytest.approx(d(b, a), abs=1e-6)
        assert d(a, c) <= d(a, b) + d(b, c) + 1e-6
        assert d(a, b) >= math.hypot(a.x - b.x, a.y - b.y) - 1e-9


def test_reeds_shepp_never_longer_than_an_independent_implementation():
    rsplan = pytest.importorskip("rsplan")
    rng = random.Random(4)
    for _ in range(300):
        a, b = random_pose(rng), random_pose(rng)
        ref = rsplan.planner.path((a.x, a.y, a.theta), (b.x, b.y, b.theta), 1.0, 0, 0.05)
        assert candidates(a, b, 1.0)[0].length <= ref.total_length + 1e-6


def test_dubins_matches_reeds_shepp_when_forward_is_optimal():
    rng = random.Random(5)
    checked = 0
    for _ in range(2000):
        a, b = random_pose(rng), random_pose(rng)
        rs = candidates(a, b, 1.0)[0]
        dub = candidates(a, b, 1.0, reverse=False)
        assert dub and dub[0].length >= rs.length - 1e-9
        if all(t >= 0 for t in rs.lengths):
            checked += 1
            assert dub[0].length == pytest.approx(rs.length, abs=1e-6)
    assert checked > 100
    assert len(dubins_words(3.0, 1.0, 0.5)) >= 4


def test_turn_to_next_pass_reverse_beats_forward_only():
    """The case every mowing pattern meets: the next pass is one cutting width away,
    less than twice the turning radius."""
    a, b = Pose(0, 0, 0), Pose(0, M.cutting_width, math.pi)
    rs = candidates(a, b, M.min_radius)[0]
    dub = candidates(a, b, M.min_radius, reverse=False)[0]
    assert 2 * M.min_radius > M.cutting_width
    assert rs.length < 0.6 * dub.length
    fast = fastest(a, b, M)
    t = path_time(fast, M.v_mow, M.v_turn, M.v_reverse, M.t_shift)
    assert t <= path_time(dub.segments(M.min_radius), M.v_mow, M.v_turn, M.v_reverse,
                          M.t_shift) + 1e-9


# ------------------------------------------------------------------ coverage
def test_full_circle_sweeps_the_annulus():
    lawn = Lawn.make(rectangle(-6, -6, 6, 8))
    t = Trajectory(Pose(0, 0, 0)).then(M.max_curvature, 2 * math.pi * M.min_radius)
    r = evaluate(lawn, M, t, check_collisions=False)
    annulus = 2 * math.pi * M.min_radius * effective_width(M, M.max_curvature)
    assert r.cut_area == pytest.approx(annulus, rel=0.01)


def test_straight_pass_area_at_an_angle():
    lawn = Lawn.make(rectangle(-3, -3, 14, 10))
    t = Trajectory(Pose(0, 0, math.radians(17))).then(0, 10)
    r = evaluate(lawn, M, t, check_collisions=False)
    # band w x 10, plus the front and back halves of the two blade discs, minus their lens
    d, rr = 0.47, M.blade_radius
    lens = 2 * rr * rr * math.acos(d / (2 * rr)) - d / 2 * math.sqrt(4 * rr * rr - d * d)
    exact = M.cutting_width * 10 + 2 * math.pi * rr ** 2 - lens
    assert r.cut_area == pytest.approx(exact, rel=0.005)
    assert r.overlap_area == 0


def test_blades_off_cut_nothing_and_second_pass_counts():
    lawn = Lawn.make(rectangle(-3, -3, 14, 3))
    off = Trajectory(Pose(0, 0, 0)).then(0, 5, mow=False)
    assert evaluate(lawn, M, off, check_collisions=False).cut_area == 0
    back = Trajectory(Pose(0, 0, 0)).then(0, 5).then(0, 5, reverse=True)
    r = evaluate(lawn, M, back, check_collisions=False)
    assert r.overlap_area > 0.8 * M.cutting_width * 4


def test_collisions_and_lower_bound():
    lawn = Lawn.make(rectangle(0, 0, 10, 5))
    inside = Trajectory(Pose(2, 2.5, 0)).then(0, 3)
    outside = Trajectory(Pose(2, 2.5, 0)).then(0, 8)
    assert evaluate(lawn, M, inside).collisions == 0
    assert evaluate(lawn, M, outside).collisions > 0
    assert length_lower_bound(lawn, M) < lawn.area / M.cutting_width
    assert effective_width(M, M.max_curvature) > M.cutting_width   # the deck is ahead


def test_demo_room_for_turns_stays_on_the_lawn():
    lawn = example_lawns()["rectangle"]
    with_room = evaluate(lawn, M, back_and_forth(lawn, M, room_for_turns=True))
    to_edge = evaluate(lawn, M, back_and_forth(lawn, M, room_for_turns=False))
    assert with_room.collisions == 0 and to_edge.collisions > 0
    assert to_edge.coverage > with_room.coverage
    assert with_room.efficiency <= 1


def test_cli(tmp_path, capsys):
    from mowersim.__main__ import main
    main(["path", "0", "0.92", "180", "--compare", "--png", str(tmp_path / "p.png")])
    main(["demo", "lawns/rectangle.json", "--png", str(tmp_path / "d.png"), "--save",
          str(tmp_path / "t.json")])
    main(["evaluate", "lawns/rectangle.json", str(tmp_path / "t.json")])
    out = capsys.readouterr().out
    assert "Reeds-Shepp" in out and "coverage_%" in out
    assert (tmp_path / "d.png").stat().st_size > 0


# ---------------------------------------------------------------- headlands
def test_swing_out_is_the_front_corner_circle():
    from mowersim.planning.headland import swing_out
    for R in (1.43, 3.0, 10.0):
        # front corner of the body (1.55, -0.475); half-width 0.515 (deck housing)
        assert swing_out(M, R) == pytest.approx(math.hypot(1.55, R + 0.475) - (R + 0.515),
                                                abs=2e-3)
    assert swing_out(M, 2.0) > swing_out(M, 10.0) > 0


def test_shift_and_corner_paths_land_where_they_should():
    from mowersim.planning.headland import corner_path, shift_arcs, unit
    segs, d = shift_arcs(0.4, 3.0, left=True)
    end = Trajectory(Pose(0, 0, 0), segs).end
    assert (end.x, end.y, end.theta) == pytest.approx((d, 0.4, 0.0), abs=1e-9)
    p = np.array([5.0, 1.0])
    for phi in (math.pi / 2, -math.pi / 2, 2.0):
        segs, b_in, b_out = corner_path(p, 0.0, phi, phi, 0.5, 2.0, 4.0)
        end = Trajectory(Pose(*(p - b_in * unit(0.0)), 0.0), segs).end
        target = p + b_out * unit(phi)
        assert (end.x, end.y) == pytest.approx(tuple(target), abs=1e-9)
        assert pify(end.theta - phi) == pytest.approx(0, abs=1e-9)


def test_headland_on_the_rectangle():
    from mowersim.planning.common import Checker
    from mowersim.planning.headland import link_rings, plan_headland
    lawn = example_lawns()["rectangle"]
    ck = Checker(lawn, M, 0.05)
    h = plan_headland(lawn, M, passes=2, checker=ck)
    assert all(r.closed for r in h.rings) and len(h.rings) == 2
    r = evaluate(lawn, M, link_rings(h.rings, M, ck))
    assert r.collisions == 0 and r.coverage > 0.4
    assert h.interior.area < lawn.area


def test_hybrid_astar_goes_around_an_obstacle():
    from mowersim.planning.common import Checker
    from mowersim.planning.search import hybrid_astar
    # a wall across the middle of a 16 x 10 lawn, with a passage at the top
    lawn = Lawn.make(rectangle(0, 0, 16, 10), holes=[rectangle(7.5, 0.0001, 8.5, 6.5)])
    ck = Checker(lawn, M, 0.05)
    a, b = Pose(3, 2, math.pi / 2), Pose(13, 2, -math.pi / 2)
    assert candidates(a, b, M.min_radius)            # a direct path exists...
    segs = hybrid_astar(a, b, M, ck)
    assert segs is not None and ck.free(a, segs)     # ...but this one avoids the wall
    end = Trajectory(a, segs).end
    assert math.hypot(end.x - b.x, end.y - b.y) < 1e-5


# ------------------------------------------------------------ swaths, turns
def test_swath_count_and_spacing():
    from shapely.geometry import box
    from mowersim.planning.swaths import swaths
    region = box(2, 2, 18, 10)                       # W = 8 across theta = 0
    sw = swaths(region, 0.0, M, overlap=0.05)
    s, w, o = M.cutting_width - 0.05, M.cutting_width, 0.05
    assert len(sw) == 1 + math.ceil((8 - w + 2 * o) / s)
    q = [x.q for x in sw]
    assert q[0] == pytest.approx(2 + w / 2 - o) and q[-1] == pytest.approx(10 - w / 2 + o)
    assert np.diff(q).max() == pytest.approx(s)
    assert sw[0].a[0] == pytest.approx(2 + M.blade_radius)   # stops r before the edge


def test_forward_turn_matches_the_lsl_formula():
    from mowersim.planning.swaths import min_forward_jump, turn_time
    R, d = M.min_radius, M.deck_offset
    jump = 3.68
    straight = math.hypot(2 * d, jump - 2 * R)
    assert turn_time(M, jump) == pytest.approx(math.pi * R / M.v_turn + straight / M.v_mow,
                                               abs=1e-6)
    assert min_forward_jump(M, 0.92) == 3


def test_pass_order_is_a_permutation_and_saves_time():
    from mowersim.planning.swaths import order_cost, pass_order, turn_time
    n, s = 12, 0.92
    order = pass_order(n, "skip", M, s)
    assert sorted(order) == list(range(n))
    cost = {j: turn_time(M, j * s) for j in range(1, n)}
    assert order_cost(order, cost) < 0.8 * order_cost(list(range(n)), cost)


def test_passes_on_a_rectangular_region():
    from shapely.geometry import box
    from mowersim.planning.common import Checker
    from mowersim.planning.swaths import plan_passes
    lawn = example_lawns()["rectangle"]
    ck = Checker(lawn, M, 0.05)
    region = box(3.5, 3, 16.5, 9)
    for pattern in ("adjacent", "skip"):
        pp = plan_passes(region, 0.0, M, ck, Pose(10, 1.5, math.pi), pattern)
        assert pp.turn_failures == 0 and sorted(pp.order) == list(range(pp.passes))
        assert ck.free(Pose(10, 1.5, math.pi), pp.trajectory.segments)


# ------------------------------------------------------------------- cells
def _pond():
    from shapely.geometry import Polygon, box
    return box(0, 0, 20, 14).difference(Polygon([(7, 5), (12, 4), (13, 9), (8, 10)]))


def test_boustrophedon_cells_of_a_region_with_a_pond():
    from shapely.ops import unary_union
    from mowersim.planning.cells import decompose, is_monotone, slices
    pond = _pond()
    assert sum(len(s) for s in slices(pond, 0.0)) == 8
    cells = decompose(pond, 0.0)
    assert len(cells) == 4
    assert all(is_monotone(c.polygon, 0.0) for c in cells)
    assert unary_union([c.polygon for c in cells]).symmetric_difference(pond).area < 1e-6
    assert not is_monotone(pond, 0.0)


def test_end_jump_rule_splits_the_l_shape():
    from shapely.geometry import Polygon
    from mowersim.planning.cells import decompose
    ell = Polygon([(2, 2), (22, 2), (22, 7), (9, 7), (9, 18), (2, 18)])
    assert len(decompose(ell, 0.0, max_jump=None)) == 1
    assert len(decompose(ell, 0.0)) == 2
    assert len(decompose(ell, math.pi / 2)) == 2


def test_trim_piece_keeps_the_free_stretch():
    from mowersim.planning.common import Checker
    from mowersim.kinematics import Segment
    from mowersim.planning.headland import trim_piece
    lawn = example_lawns()["rectangle"]
    ck = Checker(lawn, M, 0.05)
    start = Pose(2, 1, 0.0)                    # drives into the right border at x = 20
    start2, segs = trim_piece(start, [Segment(0.0, 20.0)], ck)
    assert ck.free(start2, segs)
    end = Trajectory(start2, segs).end
    assert end.x == pytest.approx(20 - 0.05 - 1.55, abs=0.08)  # front reach 1.55


# ------------------------------------------------------------- order of cells
def test_held_karp_matches_brute_force():
    import itertools
    from mowersim.planning.planner import Way, order_cells
    rng = random.Random(3)
    ways = [[Way((False, True), Pose(rng.uniform(0, 20), rng.uniform(0, 20), 0.0),
                 Pose(rng.uniform(0, 20), rng.uniform(0, 20), 0.0), rng.uniform(0, 10))
             for _ in range(3)] for _ in range(4)]

    def cost(p, q, before=False, after=False):
        return math.hypot(p.x - q.x, p.y - q.y)
    start = Pose(0, 0, 0)
    seq, total = order_cells(start, ways, cost)
    best = math.inf
    for perm in itertools.permutations(range(4)):
        for choice in itertools.product(range(3), repeat=4):
            here, t = start, 0.0
            for i, a in zip(perm, choice):
                t += cost(here, ways[i][a].entry) + ways[i][a].time
                here = ways[i][a].exit
            best = min(best, t)
    assert total == pytest.approx(best)
    assert sorted(i for i, _ in seq) == [0, 1, 2, 3]


def test_time_breakdown_adds_up():
    from mowersim.kinematics import Segment
    from mowersim.planning.planner import time_breakdown
    segs = [Segment(0.0, 5.0, mow=True), Segment(0.5, 2.0, mow=True),
            Segment(0.0, 1.0, reverse=True, mow=True), Segment(0.0, 3.0, mow=False)]
    t = Trajectory(Pose(0, 0, 0), segs)
    b = time_breakdown(t, M)
    assert sum(b.values()) == pytest.approx(path_time(segs, M.v_mow, M.v_turn, M.v_reverse,
                                                      M.t_shift))
    assert b["stops"] == pytest.approx(2 * M.t_shift)


# ------------------------------------------------------------ smooth steering
def test_ramp_matches_the_clothoid():
    from mowersim.smooth import end_pose, ramp, sharpness
    sig, k = sharpness(M), M.max_curvature
    length = k / sig
    s = np.linspace(0, length, 100001)
    th = sig * s ** 2 / 2
    x, y = np.trapezoid(np.cos(th), s), np.trapezoid(np.sin(th), s)
    p = end_pose(Pose(0, 0, 0), ramp(0.0, k, sig, False, True))
    assert math.hypot(p.x - x, p.y - y) < 1e-3
    assert p.theta == pytest.approx(k * length / 2)


def test_smoothed_turns_reach_the_next_pass_with_ramps():
    from mowersim.kinematics import Segment
    from mowersim.smooth import curvature_jumps, end_pose, smooth_run
    d = M.deck_offset
    for jump in (0.92, 3.68):
        a, b = Pose(0, 0, 0), Pose(2 * d, jump, math.pi)
        raw = fastest(a, b, M, mow=True)
        line = [Segment(0.0, 1.0)]                     # the passes before and after
        assert curvature_jumps(line + raw + line, M) > 0
        res = smooth_run(a, raw, b, M)
        assert res.ok and curvature_jumps(line + res.segments + line, M) == 0
        e = end_pose(a, res.segments)
        assert (e.x, e.y) == pytest.approx((b.x, b.y), abs=1e-4)
        assert res.segments[0].curvature == pytest.approx(0, abs=0.1)   # starts straight


# --------------------------------------------------------- following the path
def test_feedback_converges_without_overshoot():
    from mowersim.follow import Follower, follow
    from mowersim.kinematics import Segment
    ref = Trajectory(Pose(0, 0, 0), [Segment(0.0, 12.0)])
    run = follow(ref, M, Follower(settle=1.0), start=Pose(0.0, -0.3, 0.0))
    e = run.errors
    assert e[0] == pytest.approx(0.3, abs=0.01)
    assert e[-1] < 0.02                              # converged
    assert run.trajectory.end.y < 0.01               # never crossed far to the other side


def test_feedback_follows_a_smoothed_turn_closely():
    from mowersim.follow import Follower, follow
    from mowersim.kinematics import Segment
    from mowersim.planning.swaths import fastest_turn
    segs = [Segment(0.0, 4.0)] + fastest_turn(M, 3.68, smooth=True) + [Segment(0.0, 4.0)]
    run = follow(Trajectory(Pose(0, 0, 0), segs), M, Follower())
    assert run.errors.max() < 0.03


# ---------------------------------------------------------- search, learning
def test_linear_fit_recovers_a_linear_law():
    from mowersim.planning.learn import fit
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 10, (200, 3))
    y = 2.0 + x @ np.array([1.5, -0.5, 3.0])
    model = fit(x, y, ridge=1e-9)
    assert model.predict(x[:5]) == pytest.approx(y[:5], rel=1e-4)


def test_cell_time_is_close_to_the_estimate_on_a_rectangle():
    from shapely.geometry import box
    from mowersim.planning.learn import cell_time, estimate
    cell = box(0, 0, 16, 8)
    t = cell_time(cell, 0.0, M)
    est = estimate(cell, 0.0, M)
    assert t == pytest.approx(est, rel=0.05)


def test_deck_hull_meets_every_circle_in_one_arc():
    """Proposition "area swept per metre": for every curvature up to full lock, each
    circle about the centre of rotation meets the convex hull of the blade discs in a
    single arc, between the inner and outer radii of the blade discs."""
    from shapely.geometry import MultiPoint, Point
    from mowersim.coverage import deck_hull_area
    r = M.blade_radius
    hull = MultiPoint([tuple(c) for c in M.blade_centres]).convex_hull.buffer(r, 256)
    assert hull.area == pytest.approx(deck_hull_area(M), rel=1e-3)
    centres = np.asarray(M.blade_centres)
    for R in np.r_[np.linspace(M.min_radius, 5, 12), np.geomspace(5, 500, 6)]:
        for side in (1, -1):
            C = np.array([0.0, side * R])
            dist = np.linalg.norm(centres - C, axis=1)
            rin, rout = max(0.0, dist.min() - r), dist.max() + r
            phi0 = math.atan2(-C[1], M.deck_offset)
            seen = []
            for rho in np.linspace(rin - 0.005, rout + 0.005, 120):
                ph = phi0 + np.linspace(-1, 1, 4001) * min(1.0, 1.2 / rho)
                pts = np.c_[C[0] + rho * np.cos(ph), C[1] + rho * np.sin(ph)]
                inside = np.array([hull.covers(Point(*p)) for p in pts[::4]])
                if inside.any():
                    seen.append(rho)
                    runs = np.sum(np.diff(inside.astype(int)) == 1) + int(inside[0])
                    assert runs == 1
            assert min(seen) == pytest.approx(rin, abs=0.01)
            assert max(seen) == pytest.approx(rout, abs=0.01)


def test_cells_stay_monotone_at_oblique_sweeps():
    # cutting at rounded heights used to merge the two sides of the pond at 30 deg
    from shapely.geometry import Polygon, box
    from mowersim.planning.cells import decompose, is_monotone
    pond = box(0, 0, 20, 14).difference(Polygon([(7, 5), (12, 4), (13, 9), (8, 10)]))
    for deg in (0, 17, 30, 45, 61, 90):
        t = math.radians(deg)
        cells = decompose(pond, t)
        assert all(is_monotone(c.polygon, t, step=0.02) for c in cells), deg


def test_candidate_directions_have_no_duplicates_modulo_a_half_turn():
    from shapely.geometry import box
    from mowersim.planning.swaths import candidate_directions
    ds = candidate_directions(box(0, 0, 24, 9).union(box(0, 9, 11, 20)))
    assert all(0 <= d < math.pi - 1e-4 for d in ds)
    assert all(b - a > 1e-4 for a, b in zip(ds, ds[1:]))


def test_mower_rejects_geometries_the_course_does_not_cover():
    with pytest.raises(ValueError):
        Mower(deck_offset=0.2)                      # deck within a blade radius of the axle
    with pytest.raises(ValueError):
        Mower(blade_lateral=(0.3, -0.3))            # blade circles do not overlap


# ----------------------------------------------- three cases found by a systematic search
def test_shortest_path_to_goals_of_one_or_two_pieces():
    """Goals reached by one arc, one line, or two pieces: the returned path is never
    longer than the word that made the goal (rounding used to turn an angle 0 into a
    full turn)."""
    from mowersim.paths import Word, drive
    # one left arc of angle 1 on a circle of radius 1
    arc = candidates(Pose(0, 0, 0), Pose(math.sin(1), 1 - math.cos(1), 1), 1.0, False)[0]
    assert arc.length == pytest.approx(1)
    rng = random.Random(6)
    for rev in (False, True):
        for letters in ("S", "L", "R", "LS", "SL", "RS", "SR", "LR", "RL"):
            for _ in range(200):
                p = random_pose(rng)
                w = Word(letters, tuple(rng.uniform(0, 1.5) * (rng.choice([1, -1]) if rev else 1)
                                        for _ in letters))
                goal = drive(p, w.segments(1.0))
                assert candidates(p, goal, 1.0, rev)[0].length <= w.length + 1e-5


def _wavy_lawn(seed_number: int) -> Lawn:
    """Lawn number ``seed_number`` of a series of random smooth lawns."""
    t = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    rng, n = np.random.default_rng(5), 0
    while True:
        a = rng.normal(0, 0.12, (4, 2))
        r = 8 * rng.choice([1, 1.6]) * (1 + sum(a[k, 0] * np.cos((k + 1) * t)
                                                + a[k, 1] * np.sin((k + 1) * t)
                                                for k in range(4)))
        if r.min() < 2:
            continue
        n += 1
        if n == seed_number:
            return Lawn.make(np.c_[r * np.cos(t), r * np.sin(t)])


@pytest.mark.parametrize("number", [3, 7, 23])
def test_headland_stays_on_the_lawn_along_a_wavy_border(number):
    # with no slack, a part of the first ring of these lawns leaves the lawn
    from mowersim.planning.common import Checker, lateral_half_width
    from mowersim.planning.headland import (keep_on_lawn, link_rings, plan_headland,
                                            rings_at)
    lawn = _wavy_lawn(number)
    checker = Checker(lawn, M, margin=0.05)
    h = plan_headland(lawn, M, passes=2, checker=checker)
    assert all(checker.free(*piece) for r in h.rings for piece in r.pieces)
    assert evaluate(lawn, M, link_rings(h.rings, M, checker)).collisions == 0
    # a ring that collides is opened and cut to a stretch that stays on the lawn
    c = lateral_half_width(M) + 0.05
    ring, = rings_at(lawn, c, M, checker, c, False)
    assert ring.closed and not checker.free(ring.start, ring.segments)
    kept = keep_on_lawn(ring, checker)
    assert not kept.closed and 0 < kept.trimmed < ring.trajectory.length
    assert all(checker.free(*piece) for piece in kept.pieces)
    assert kept.trajectory.length + kept.trimmed == pytest.approx(ring.trajectory.length)


def test_headland_passes_leave_room_for_the_overlap():
    from mowersim.planning.common import deck_front, lateral_half_width
    from mowersim.planning.headland import headland_passes_needed
    from mowersim.planning.swaths import turn_ahead
    for rear in np.arange(0.30, 0.90, 0.05):
        m = Mower(rear_overhang=float(rear))
        w, o, margin = m.cutting_width, 0.05, 0.05
        s, c1, ahead = w - o, lateral_half_width(m) + 0.10, turn_ahead(m, w - o)
        n = headland_passes_needed(m, ahead, c1, s, margin)
        # where the passes stop cutting, the overlap taken off the cut of the last ring
        def stop(k):
            return c1 + (k - 1) * s + w / 2 - o
        assert stop(n) >= ahead + margin - deck_front(m) - 1e-9
        assert n == 1 or stop(n - 1) < ahead + margin - deck_front(m)


# -------------------------------------------- stops at the ends of a connection, loops
SPEEDS = (M.v_mow, M.v_turn, M.v_reverse, M.t_shift)


def test_path_time_counts_the_stops_at_the_two_ends():
    from mowersim.kinematics import Segment
    fwd, rev = Segment(0.0, 1.2), Segment(0.0, 0.6, reverse=True)
    assert path_time([rev], *SPEEDS) == pytest.approx(1)                  # alone
    assert path_time([rev], *SPEEDS, before=False) == pytest.approx(1 + M.t_shift)
    assert path_time([rev], *SPEEDS, before=False, after=False) == pytest.approx(
        1 + 2 * M.t_shift)
    assert path_time([rev], *SPEEDS, before=True, after=False) == pytest.approx(1 + M.t_shift)
    assert path_time([fwd], *SPEEDS, before=False, after=False) == pytest.approx(1)
    assert path_time([], *SPEEDS, before=True, after=False) == M.t_shift  # nothing between
    # the time of a path is the sum of the times of its parts, each with its two ends,
    # when every stop at a junction is given to one of the two parts
    whole = [fwd, rev, rev, fwd]
    assert path_time(whole, *SPEEDS) == pytest.approx(
        path_time([fwd], *SPEEDS) + path_time([rev, rev], *SPEEDS, before=False, after=False)
        + path_time([fwd], *SPEEDS))


def test_connect_counts_the_stops_at_its_two_ends():
    from mowersim.kinematics import Segment
    from mowersim.planning.common import connect
    rng, fewer = random.Random(7), 0
    before_after = [Segment(0.0, 1.0)]                       # a pass on each side
    for _ in range(60):
        a, b = random_pose(rng, 2.5), random_pose(rng, 2.5)
        c = connect(a, b, M, None)
        whole = before_after + c.segments + before_after
        assert c.time == pytest.approx(path_time(whole, *SPEEDS) - 2 * 1.0 / M.v_mow)
        alone = connect(a, b, M, None, before=None, after=None)
        joined = path_time(alone.segments, *SPEEDS, before=False, after=False)
        assert c.time <= joined + 1e-9
        fewer += c.time < joined - 1e-9
    assert fewer > 5           # the fastest path alone is often not the one to use


def test_forward_loop_is_the_fastest_turn_over_2_59_m():
    from mowersim.planning.swaths import fastest_turn, turn_time
    a, b = Pose(0, 0, 0), Pose(2 * M.deck_offset, 2.59, math.pi)
    loop = fastest_turn(M, 2.59)
    assert not any(sg.reverse for sg in loop) and len(loop) == 3
    assert loop[1].length > math.pi * M.min_radius                 # middle arc > pi
    assert turn_time(M, 2.59) == pytest.approx(8.36, abs=0.01)
    rs = min(path_time(w.segments(M.min_radius), *SPEEDS)
             for w in candidates(a, b, M.min_radius))
    assert rs == pytest.approx(9.68, abs=0.01)
    # that word ends in reverse: between two passes, it needs one more stop
    joined = min(path_time(w.segments(M.min_radius), *SPEEDS, before=False, after=False)
                 for w in candidates(a, b, M.min_radius))
    assert joined == pytest.approx(10.55, abs=0.01)
    # the shortest path is still a Reeds-Shepp word, with reverse
    assert any(sg.reverse for sg in shortest(a, b, M.min_radius))


def test_dubins_words_never_make_the_fastest_path_slower():
    rng = random.Random(8)
    gained = 0
    for _ in range(300):
        a, b = random_pose(rng, 4.0), random_pose(rng, 4.0)
        t = path_time(fastest(a, b, M), *SPEEDS)
        rs = min(path_time(w.segments(M.min_radius), *SPEEDS)
                 for w in candidates(a, b, M.min_radius))
        dub = min(path_time(w.segments(M.min_radius), *SPEEDS)
                  for w in candidates(a, b, M.min_radius, reverse=False))
        assert t == pytest.approx(min(rs, dub), abs=1e-9)
        assert (candidates(a, b, M.min_radius, loops=True)[0].length
                == pytest.approx(candidates(a, b, M.min_radius)[0].length, abs=1e-9))
        gained += dub < rs - 1e-6
    assert gained > 0


@pytest.mark.parametrize("name", ["rectangle", "l_shape", "garden"])
def test_estimated_times_add_up_to_the_time_of_the_plan(name):
    """Headland + cells + transfers, each with the stops at its ends, is the time that
    evaluate measures. Only a transfer without a collision-free direct path differs: its
    estimate is replaced by the time of the path that Hybrid A* finds."""
    from mowersim.planning.planner import plan
    lawn = example_lawns()[name]
    for pattern in ("adjacent", "skip"):
        traj, info = plan(lawn, M, pattern)
        assert info["failures"] == 0
        measured = evaluate(lawn, M, traj, check_collisions=False).time
        late = sum(planned - guess for guess, planned in info["transfers"])
        assert measured == pytest.approx(info["time_estimate"] + late, abs=1e-6)
        if name != "garden":                 # every transfer is direct
            assert late == pytest.approx(0, abs=1e-9)


# ------------------------------------- a smoothed headland ring stays near the ring
def test_path_distance_counts_a_piece_that_is_skipped():
    from mowersim.kinematics import Segment
    from mowersim.smooth import path_distance
    start, straight = Pose(0, 0, 0), [Segment(0.0, 6.0)]
    circle = Segment(1.0, 2 * math.pi)                      # a full turn of radius 1 m
    detour = [Segment(0.0, 3.0), circle, Segment(0.0, 3.0)]
    # every point of the straight path is on the other one, but not the reverse
    assert path_distance(start, straight, detour) == pytest.approx(2, abs=1e-3)
    assert path_distance(start, detour, straight) == pytest.approx(2, abs=1e-3)
    assert path_distance(start, straight, [Segment(0.0, 2.0), Segment(0.0, 4.0)]) < 1e-9


def test_smoothed_ring_round_the_tree_stays_near_the_ring():
    from mowersim.planning.common import Checker
    from mowersim.planning.headland import plan_headland
    from mowersim.smooth import MAX_SHIFT, path_distance, smooth
    lawn = example_lawns()["garden"]
    ck = Checker(lawn, M, 0.05)
    tree = np.array([10.5, 12.5])
    rings = [r for r in plan_headland(lawn, M, passes=3, checker=ck).rings if r.closed]

    def reach(r):
        s = r.trajectory.sample(0.1)
        return float(np.hypot(s.x - tree[0], s.y - tree[1]).max())
    ring = max((r for r in rings if reach(r) < 4), key=reach)      # the second round the tree
    # without a limit the adjustment converges to a path on the lawn, but far from the ring
    far, _ = smooth(ring.trajectory, M, ck, max_shift=math.inf)
    assert ck.free(far.start, far.segments)
    assert path_distance(ring.start, ring.segments, far.segments) > 2
    # with the limit this path is refused, and the ring is mowed as planned
    kept, stats = smooth(ring.trajectory, M, ck)
    assert path_distance(ring.start, ring.segments, kept.segments) <= MAX_SHIFT
    assert stats.failed == 1 and evaluate(lawn, M, kept).cut_area == pytest.approx(
        evaluate(lawn, M, ring.trajectory).cut_area)


def test_command_line_reads_mower_json(tmp_path, monkeypatch, capsys):
    """The mower of a command: --mower, else mower.json in the current directory, else
    the default values."""
    import json
    from mowersim.__main__ import main
    monkeypatch.chdir(tmp_path)

    def width(*args):
        main([*args, "mower", "--png", "m.png"])
        return json.loads(capsys.readouterr().out.split("minimum")[0])["body_width"]

    assert width() == Mower().body_width
    (tmp_path / "mower.json").write_text(json.dumps({**Mower().to_dict(), "body_width": 1.1}))
    assert width() == 1.1
    (tmp_path / "other.json").write_text(json.dumps({**Mower().to_dict(), "body_width": 1.2}))
    assert width("--mower", "other.json") == 1.2


def test_mower_json_is_the_default_mower():
    assert Mower.from_file("mower.json") == Mower()
