"""
Checks the polynomial conflict-set computations against a brute force enumeration over the power set
(the original implementation), including the order in which the sets are returned.

Run with: python -m pytest tests/test_conflict_sets.py
"""
import numpy as np
from dist_stl_dec.stl import geometry as pc

from dist_stl_dec.stl.stl import CollaborativePredicate, StlTask, TimeInterval, G, F, regular_2D_polytope
from dist_stl_dec.stlddec.decomposition import (TaskOptiContainer, powerset, get_intersecting_tasks_for, is_union_covering,
                                                get_maximal_sets_of_intersecting_always_tasks,
                                                get_maximal_sets_of_always_tasks_covering_by_intersection)


def brute_force_maximal_intersecting(containers):
    always = [c for c in containers if isinstance(c.task.temporal_operator, G)]
    intersecting = []
    for set_i in powerset(always):
        if len(set_i) == 1:
            continue
        intersection = TimeInterval(float("-inf"), float("inf"))
        for c in set_i:
            intersection = intersection / c.task.temporal_operator.time_interval
        if not intersection.is_empty():
            intersecting.append(set_i)
    return [s for s in intersecting if not any(s < t for t in intersecting)]


def brute_force_covering_by_intersection(containers):
    always = [c for c in containers if isinstance(c.task.temporal_operator, G)]
    eventually = [c for c in containers if isinstance(c.task.temporal_operator, F)]
    conflict_sets = []
    for ev in eventually:
        candidates = get_intersecting_tasks_for(ev, always)
        if not candidates:
            continue
        for subset in powerset(candidates):
            intersection = TimeInterval(float("-inf"), float("inf"))
            for c in subset:
                intersection = intersection / c.task.temporal_operator.time_interval
            if ev.task.temporal_operator.time_interval in intersection:
                conflict_sets.append(subset | {ev})
    return [s for s in conflict_sets if not any(s < t for t in conflict_sets)]


def random_containers(rng, n_tasks):
    A, b = regular_2D_polytope(4, 1.).A, regular_2D_polytope(4, 1.).b
    containers = []
    for _ in range(n_tasks):
        a = float(rng.integers(0, 10))
        length = float(rng.integers(0, 6))
        operator = G(a, a + length) if rng.random() < 0.6 else F(a, a + length)
        predicate = CollaborativePredicate(pc.Polytope(A, b), source_agent_id=1, target_agent_id=2, center=np.array([1., 0.]))
        containers.append(TaskOptiContainer(StlTask(operator, predicate)))
    return containers


def test_conflict_sets_match_brute_force():
    rng = np.random.default_rng(0)
    for _ in range(150):
        containers = random_containers(rng, int(rng.integers(1, 9)))
        assert get_maximal_sets_of_intersecting_always_tasks(containers) == brute_force_maximal_intersecting(containers)
        assert get_maximal_sets_of_always_tasks_covering_by_intersection(containers) == brute_force_covering_by_intersection(containers)


def test_union_covering_does_not_depend_on_order():
    rng = np.random.default_rng(1)
    containers = random_containers(rng, 1)
    target = TaskOptiContainer(StlTask(F(0, 6), containers[0].task.predicate))
    pieces = [TaskOptiContainer(StlTask(G(a, b), containers[0].task.predicate)) for a, b in [(0, 2), (4, 6), (2, 4)]]
    assert is_union_covering(target, pieces)
    assert is_union_covering(target, list(reversed(pieces)))
    assert not is_union_covering(target, pieces[:2])
