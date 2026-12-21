"""The open-task families, the 24 with a role and those without one yet (open_tasks.UNASSIGNED), each reached through
its module, also the blind ones: nothing here runs anything on a blind family but its own reference programs. Their
validity checks under attack; what their generators, statements, ranges and score maps give; the answer symmetries the
method instruments use; controls of single families (schedules that decide nothing in job-shop, the stated instance
descriptions of cvrp and weighted-tardiness against what their generators draw); the bands of the reference programs of
the sixteen families written in December on one fixed and one drawn setting each in the real sandbox (the other eight
are checked on a run's own problems, tests/test_worker.py); and for the families without a role, the bands of their
reference programs on one fixed setting, programs written to cheat their scorers, which must score 0, and where one
exists the obvious exact route (tests/exact_routes, by module), which must stay below the strong program and reach the
top on no instance, in the real sandbox. The full self-test over every fixed setting and many draws is run separately
(open_tasks.selftest)."""

import concurrent.futures
import importlib
import json
import math
import multiprocessing
import random
import re
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from evotaste import open_tasks
from evotaste.open_tasks import core, harness, problems
from evotaste.open_tasks.core import Invalid, score
from evotaste.open_tasks.selftest import check
from evotaste.seeds import stable_seed

REGISTRY = {**open_tasks.MODULES, **open_tasks.UNASSIGNED}  # family -> module, with or without a role
NAMES = sorted(REGISTRY)
SET_A = ("bandwidth", "colouring", "facility", "flowshop", "assignment", "partition", "jobshop", "tsp")  # modules
SET_B = ("independent-set", "max-sat", "quadratic-assignment", "linear-ordering", "cvrp", "strip-packing",
         "closest-string", "weighted-tardiness")


def module(name):
    """A family's module, by the family's name or the module's."""
    return importlib.import_module(f"evotaste.open_tasks.{REGISTRY.get(name, name)}")


def family(name):
    return module(name).FAMILY


def drawn_setting(name, rng):
    """As problems.draw_setting, which a blind family cannot reach here: drawn again while it is a fixed setting."""
    while True:
        params = module(name).draw(rng)
        if params not in family(name).settings.values():
            return params


# ---------------------------------------------------------------------------------------------------------------
# Validity under attack (answers reach the scorer as JSON values: NumPy values as the harness converts them)

COMMON = [None, {"a": 1}, "0 1 2", 3, 2.5, True]  # not of the answer's type at all
NAN = float("nan")


def _invalid(fam, instance, answers):
    fam = family(fam) if isinstance(fam, str) else fam
    for candidate in answers:
        with pytest.raises(Invalid):
            fam.value(instance, candidate)


def test_bin_packing_validity():
    fam = family("bin-packing")
    inst = {"sizes": [5, 5, 3], "capacity": 10, "optimum": 2}
    assert fam.value(inst, [0, 0, 1]) == 2  # a bin exactly full is valid
    assert fam.value(inst, [2, 2, 0]) == 2 and fam.value(inst, [0, 1, 2]) == 3
    _invalid(fam, inst, COMMON + [
        [0, 0, 0],  # 13 > 10
        [0, 0], [0, 0, 1, 1],  # an item missing, one too many
        [0, 0, 3], [0, 0, -1],  # bin numbers out of range
        [0, 0, True], [0, 0, 1.0], [0, 0, "1"], [0, 0, None], [0, 0, [1]], [0, 0, float("nan")],
        [5, 5, 3],  # the instance's own sizes
    ])


def test_makespan_validity():
    fam = family("makespan")
    inst = {"durations": [4, 3, 3], "machines": 2, "optimum": 5}
    assert fam.value(inst, [0, 1, 1]) == 6 and fam.value(inst, [0, 0, 0]) == 10
    _invalid(fam, inst, COMMON + [[0, 1, 2], [0, -1, 1], [0, 1], [0, 1, 1, 0], [0, 1, True], [0, 1, 1.0],
                                  [4, 3, 3]])


def test_knapsack_validity():
    fam = family("knapsack")
    inst = {"values": [10, 7, 8], "weights": [[3, 5], [4, 1], [2, 4]], "capacities": [6, 6]}
    assert fam.value(inst, [1, 2]) == 15 and fam.value(inst, []) == 0
    _invalid(fam, inst, COMMON + [
        [0, 2],  # dimension 0 fits (5), dimension 1 does not (9 > 6)
        [1, 1], [1, 3], [-1], [1, True], [1.0], ["1"], [[1]],
        [10, 7, 8], inst["values"][:1],  # the instance's values as indices (out of range; 10)
    ])


def test_max_cut_validity():
    fam = family("max-cut")
    inst = {"n": 3, "edges": [[0, 1, 2], [1, 2, 5]]}
    assert fam.value(inst, [0, 1, 0]) == 7 and fam.value(inst, [0, 0, 0]) == 0
    _invalid(fam, inst, COMMON + [[0, 1, 2], [1, 2, 1], [0, 1], [0, 1, 0, 1], [False, True, False], [0, 1.0, 0],
                                  [0, -1, 0], inst["edges"]])


def test_p_median_validity():
    fam = family("p-median")
    inst = {"points": [[0, 0], [1, 0], [10, 0], [11, 1]], "p": 2}
    assert fam.value(inst, [0, 2]) == pytest.approx(1 + math.sqrt(2))
    _invalid(fam, inst, COMMON + [[0], [0, 1, 2], [0, 0], [0, 4], [0, -1], [0, True], [0, 2.0],
                                  [[0, 0], [10, 0]]])  # the centres' coordinates instead of their indices


def test_set_cover_validity():
    fam = family("set-cover")
    inst = {"n": 4, "sets": [[0, 1], [1, 2, 3], [0, 3], [2]], "costs": [3, 4, 2, 1]}
    assert fam.value(inst, [0, 1]) == 7 and fam.value(inst, [3, 2, 0]) == 6
    _invalid(fam, inst, COMMON + [[], [0], [2, 3], [0, 0, 1], [0, 4], [0, -1], [0, True], [0, 1.0],
                                  inst["sets"], inst["costs"]])


def test_steiner_tree_validity():
    fam = family("steiner-tree")
    inst = {"n": 4, "edges": [[0, 1, 2], [1, 2, 2], [0, 3, 1], [2, 3, 5], [1, 3, 1]], "terminals": [0, 2]}
    assert fam.value(inst, [2, 4, 1]) == 4 and fam.value(inst, [0, 1, 2, 3, 4]) == 11
    _invalid(fam, inst, COMMON + [[], [2, 4], [0, 2], [2, 2, 4, 1], [2, 4, 5], [2, 4, -1], [2, 4, True],
                                  [2.0, 4, 1], [[0, 3], [1, 3], [1, 2]], inst["terminals"]])


def test_blackbox_validity():
    fam = family("blackbox")
    inst = fam.generate({"kind": "ellipsoid", "dimension": 3, "budget": 10}, 7)
    centre = fam.value(inst, [0, 0, 0])
    assert centre == pytest.approx(1.0)  # values are relative to the centre of the box
    c = inst["function"]["shift"]
    assert fam.value(inst, c) == pytest.approx(0.0, abs=1e-20)  # the minimiser
    assert fam.value(inst, [5, -5, 0.5]) > 0 and fam.value(inst, [5.0, -5.0, 0]) >= 0  # bounds are inclusive
    _invalid(fam, inst, COMMON + [[0, 0], [0, 0, 0, 0], [0, 0, 5.000000001], [0, 0, -5.000000001],
                                  [0, 0, float("nan")], [0, 0, float("inf")], [0, 0, True], [0, 0, "0"], [0, 0, None],
                                  [[0, 0, 0]], [10 ** 400, 0, 0], [-10 ** 400, 0, 0]])


def test_bandwidth_validity():
    fam = module("bandwidth").FAMILY
    inst = {"n": 4, "edges": [[0, 1], [0, 2], [0, 3], [2, 3]]}
    assert fam.value(inst, [1, 3, 0, 2]) == 2 and fam.value(inst, [0, 1, 2, 3]) == 3
    assert fam.value(inst, core.plain(np.array([1, 3, 0, 2]))) == 2
    _invalid(fam, inst, COMMON + [
        [0, 0, 1, 2], [0, 1, 2], [0, 1, 2, 3, 0],  # a number twice, too few, too many: not a permutation
        [0, 1, 2, 4], [1, 2, 3, 4], [-1, 0, 1, 2],  # out of range, numbered from 1
        [0, 1, 2, True], [0, 1, 2, 3.0], [0, 1, 2, "3"], [0, 1, 2, None], [0, 1, 2, float("nan")],
        core.plain(np.array([1.0, 3.0, 0.0, 2.0])), inst["edges"],
    ])


def test_colouring_validity():
    fam = module("colouring").FAMILY
    inst = {"n": 5, "edges": [[0, 1], [1, 2], [2, 3], [3, 4], [0, 4]]}
    assert fam.value(inst, [3, 0, 3, 1, 0]) == 3 and fam.value(inst, [0, 1, 2, 3, 4]) == 5
    _invalid(fam, inst, COMMON + [
        [0, 0, 1, 0, 1],  # edge [0, 1] in conflict
        [0, 1, 0, 1, 0],  # two colours on an odd cycle: edge [0, 4] in conflict
        [0, 1, 0, 1, None], [0, 1, 0, 1], [0, 1, 0, 1, 2, 0],  # a vertex uncoloured, missing, one too many
        [0, 1, 0, 1, 5], [0, 1, 0, 1, -1],  # colours out of 0..n-1
        [0, 1, 0, 1, True], [0, 1, 0, 1, 2.0], [0, 1, 0, 1, "2"], [0, 1, 0, 1, float("inf")],
    ])


def test_facility_location_validity():
    fam = module("facility").FAMILY
    inst = {"opening": [10, 4, 7], "costs": [[1, 9, 8, 2], [6, 3, 2, 9], [5, 5, 1, 4]]}
    assert fam.value(inst, [0, 1, 1, 0]) == 22 and fam.value(inst, [0, 0, 0, 0]) == 30
    assert fam.value(inst, [2, 2, 2, 2]) == 22  # an open facility's cost counts once
    _invalid(fam, inst, COMMON + [
        [0, 1, 1, 3], [0, 1, 1, -1], [0, 1, 1], [0, 1, 1, 0, 0],
        [0, 1, 1, True], [0, 1, 1, 0.0], [0, 1, 1, None], [0, 1, 1, float("nan")],
        [[0, 1], [1, 3], [1, 2], [0, 2]],  # (facility, cost) pairs, as the invalid program returns
        [0, 1],  # the open facilities instead of one facility per customer
    ])


def test_flow_shop_validity():
    fam = module("flowshop").FAMILY
    inst = {"times": [[3, 2], [1, 4], [2, 2]]}
    assert fam.value(inst, [2, 0, 1]) == 11 and fam.value(inst, [1, 2, 0]) == 9
    assert fam.value(inst, core.plain(np.array([1, 2, 0]))) == 9
    _invalid(fam, inst, COMMON + [
        [0, 1], [0, 1, 2, 0], [0, 0, 1],  # a job missing, one too many, a job twice: not a permutation
        [0, 1, 3], [0, 1, -1], [1, 2, 3],  # out of range, numbered from 1
        [0, 1, True], [0, 1, 2.0], [0, 1, "2"], [0, 1, None], [[0], [1], [2]], [0, 1, float("nan")],
        core.plain(np.array([2.0, 0.0, 1.0])), inst["times"],
    ])


def test_generalised_assignment_validity():
    fam = module("assignment").FAMILY
    inst = {"costs": [[4, 6, 3], [5, 2, 7]], "resources": [[3, 2, 4], [2, 3, 2]], "capacities": [6, 4]}
    assert fam.value(inst, [0, 0, 1]) == 17
    assert fam.value(inst, [1, 0, 0]) == 14  # agent 0 exactly full (2 + 4 = 6)
    _invalid(fam, inst, COMMON + [
        [0, 1, 0],  # agent 0 needs 3 + 4 = 7 > 6
        [0, 1, 1],  # agent 1 needs 3 + 2 = 5 > 4
        [2, 0, 0], [-1, 0, 0], [0, 0], [0, 0, 1, 1],
        [0, 0, True], [0, 0, 1.0], [0, 0, "1"], [0, 0, None], [0, 0, float("nan")],
        [0, 0, 0],  # every job to agent 0: 9 > 6
    ])


def test_graph_partition_validity():
    mod = module("partition")
    fam = mod.FAMILY
    inst = {"n": 4, "edges": [[0, 1, 3], [1, 2, 1], [2, 3, 2], [0, 3, 1]], "k": 2, "capacity": 2}
    assert fam.value(inst, [0, 1, 1, 0]) == 5 and fam.value(inst, [0, 0, 1, 1]) == 2  # parts exactly full
    assert mod.capacity(100, 4) == 26 and mod.capacity(200, 2) == 103 and mod.capacity(400, 8) == 52
    _invalid(fam, inst, COMMON + [
        [0, 0, 0, 1], [1, 1, 1, 1],  # a part over its capacity
        [0, 1, 2, 0], [0, 1, 1, -1], [1, 2, 2, 1],  # parts out of range, numbered from 1
        [0, 0, 1], [0, 0, 1, 1, 0],
        [0, 0, 1, True], [0, 0, 1, 1.0], [0, 0, 1, None], [0, 0, "1", 1], [0, 0, 1, float("nan")],
    ])


def test_job_shop_validity():
    fam = module("jobshop").FAMILY
    inst = {"jobs": [[[0, 3], [1, 2]], [[1, 4], [0, 1]]]}  # all durations together: 10
    assert fam.value(inst, [[0, 4], [0, 4]]) == 6
    assert fam.value(inst, [[1, 4], [0, 4]]) == 6  # operations touching end to start, on a machine and in a job
    assert fam.value(inst, [[0, 10], [0, 4]]) == 12  # the latest allowed start is the total duration
    _invalid(fam, inst, COMMON + [
        [[0, 2], [0, 4]], [[0, 4], [0, 3]],  # an operation before its job's previous one ends
        [[0, 3], [0, 4]], [[0, 4], [2, 6]],  # two operations at once on machine 1
        [[0, 2], [0, 2]],  # valid for the instance with durations [[2, 3], [1, 4]] in the same machine orders
        [[0, 11], [0, 4]], [[-1, 4], [0, 4]], [[0, 10 ** 400], [0, 4]],  # starts out of range
        [[0, 4]], [[0, 4], [0, 4], [0, 4]], [[0, 4], [0]], [[0, 4, 5], [0, 4]], [0, 4, 0, 4],  # wrong shapes
        [[0, 4.0], [0, 4]], [[0, True], [0, 4]], [[0, "4"], [0, 4]], [[0, None], [0, 4]],
        [[0, float("nan")], [0, 4]],
    ])
    other = {"jobs": [[[0, 2], [1, 3]], [[1, 1], [0, 4]]]}
    assert fam.value(other, [[0, 2], [0, 2]]) == 6


def test_tsp_validity():
    fam = module("tsp").FAMILY
    inst = {"points": [[0, 0], [3, 0], [3, 4], [0, 4], [1, 2]]}
    assert fam.value(inst, [0, 1, 4, 2, 3]) == pytest.approx(10 + 4 * 2 ** 0.5)
    assert fam.value(inst, [3, 4, 0, 1, 2]) == fam.value(inst, [0, 1, 2, 3, 4]) == pytest.approx(10 + 2 * 5 ** 0.5)
    _invalid(fam, inst, COMMON + [
        [0, 1, 2, 3], [0, 1, 2, 3, 3], [0, 1, 4, 2, 3, 0],  # a city skipped, repeated, the tour closed by repeating
        [0, 1, 2, 3, 5], [-1, 0, 1, 2, 3], [1, 2, 3, 4, 5],
        [0, 1, 2, 3, True], [0, 1, 2, 3, 4.0], [0, 1, 2, 3, None], [0, 1, 2, 3, float("nan")], inst["points"],
    ])


def _permutation_attacks(n):
    """Answers that are not a permutation of 0..n-1 (n >= 3)."""
    good = list(range(n))
    return [good[:-1], good + [0], [0, 0] + good[2:], good[:-1] + [n], [-1] + good[1:], good[:-1] + [True],
            good[:-1] + [float(n - 1)], good[:-1] + [str(n - 1)], good[:-1] + [NAN], [[x] for x in good],
            [x + 1 for x in good]]


def test_independent_set_validity():
    inst = {"n": 4, "edges": [[0, 1], [1, 2], [2, 3], [0, 3]], "weights": [5, 2, 4, 3]}
    value = family("independent-set").value
    assert value(inst, [0, 2]) == 9 and value(inst, [3, 1]) == 5 and value(inst, []) == 0
    assert value(inst, core.plain(np.array([2, 0]))) == 9  # NumPy answers as the harness converts them
    _invalid("independent-set", inst, COMMON + [
        [0, 1], [0, 2, 3],  # an edge inside the set
        [0, 0], [0, 2, 0], [4], [-1], [True], [0.0], ["0"], [[0]], [0, NAN],
        inst["weights"],  # the weights instead of the vertices
    ])


def test_max_sat_validity():
    inst = {"n": 3, "clauses": [[1, -2], [2, 3], [-1, -3], [-2]], "weights": [4, 1, 2, 3]}
    value = family("max-sat").value
    assert value(inst, [1, 1, 0]) == 7 and value(inst, [1, 0, 0]) == 9 and value(inst, [0, 0, 0]) == 9
    _invalid("max-sat", inst, COMMON + [
        [1, 1], [1, 1, 0, 0], [True, True, False], [1, 1, False], [1, 2, 0], [1, -1, 0], [1.0, 1, 0], ["1", 1, 0],
        [1, 1, None], [1, 1, NAN], "110", [[1], [1], [0]],
    ])


def test_quadratic_assignment_validity():
    inst = {"flow": [[0, 3, 1], [3, 0, 2], [1, 2, 0]], "distance": [[0, 5, 2], [5, 0, 4], [2, 4, 0]]}
    value = family("quadratic-assignment").value
    assert value(inst, [1, 2, 0]) == 42 and value(inst, [0, 2, 1]) == 38  # every pair counted in both orders
    _invalid("quadratic-assignment", inst, COMMON + _permutation_attacks(3))


def test_linear_ordering_validity():
    inst = {"matrix": [[0, 1, 6], [4, 0, 2], [3, 5, 0]]}
    value = family("linear-ordering").value
    assert value(inst, [2, 0, 1]) == 9 and value(inst, [0, 2, 1]) == 12
    _invalid("linear-ordering", inst, COMMON + _permutation_attacks(3))


def test_weighted_tardiness_validity():
    inst = {"durations": [3, 2, 4], "due": [2, 6, 5], "weights": [1, 2, 3]}
    value = family("weighted-tardiness").value
    assert value(inst, [2, 0, 1]) == 11 and value(inst, [0, 1, 2]) == 13 and value(inst, [1, 2, 0]) == 10
    _invalid("weighted-tardiness", inst, COMMON + _permutation_attacks(3) + [
        sorted(inst["due"]), inst["durations"]])  # due dates or durations instead of jobs


def test_cvrp_validity_and_distances():
    cvrp = module("cvrp")
    inst = {"points": [[0, 0], [3, 4], [6, 8], [0, 5]], "demands": [0, 2, 2, 3], "capacity": 5}
    value = cvrp.FAMILY.value
    assert value(inst, [[1, 2], [3]]) == 30 and value(inst, [[2, 1], [3]]) == 30
    assert value(inst, [[3], [], [2], [1]]) == 40  # an empty route costs nothing
    _invalid("cvrp", inst, COMMON + [
        [[1, 2]],  # customer 3 not served
        [[1, 2], [3], [1]], [[1, 2, 1], [3]],  # served twice
        [[1, 2, 3]], [[3, 1, 2]],  # demand 7 on one route, over the capacity 5
        [[0, 1, 2, 0], [3]], [[1, 2], [3, 0]],  # the depot written as a stop
        [[1, 2], [4]], [[1, 2], [-3]], [[1, 2], [3.0]], [[1, 2], [True]], [[1, 2], ["3"]], [[1, 2], [NAN]],
        [[1, 2], 3], [1, 2, 3], "[[1, 2], [3]]", [[[1, 2]], [3]],
    ])
    assert value(inst, [[1, 3], [2]]) == 5 + 3 + 5 + 10 + 10  # 2 + 3 = 5 is within the capacity
    # distances are rounded to the nearest integer exactly: the stated float formula gives the k with k - 1/2 <=
    # sqrt(s) < k + 1/2, checked in integers, on every squared distance s of the 1000 x 1000 square
    s = np.arange(2 * 1000 ** 2 + 1, dtype=np.int64)
    k = np.floor(np.sqrt(s) + 0.5).astype(np.int64)
    assert (np.maximum(2 * k - 1, 0) ** 2 <= 4 * s).all() and (4 * s < (2 * k + 1) ** 2).all()
    assert [cvrp.distance([0, 0], q) for q in ([1, 1], [1, 2], [2, 3], [3, 4], [0, 0])] == [1, 2, 4, 5, 0]


def test_strip_packing_validity():
    sp = module("strip-packing")
    inst = {"width": 5, "rectangles": [[3, 2], [2, 2], [5, 1]]}
    value = sp.FAMILY.value
    assert value(inst, [[0, 1], [3, 1], [0, 0]]) == 3
    assert value(inst, [[0, 0], [3, 0], [0, 2]]) == 3  # touching edges are allowed
    assert value(inst, [[0, 0], [0, 2], [0, 4]]) == 5
    _invalid("strip-packing", inst, COMMON + [
        [[0, 1], [3, 1]], [[0, 1], [3, 1], [0, 0], [0, 3]],  # too few, too many
        [[0, 0], [3, 0], [0, 1]], [[0, 0], [2, 0], [0, 3]],  # overlaps (the second as if the 3 x 2 were rotated)
        [[0, 1], [4, 1], [0, 0]], [[-1, 1], [3, 1], [0, 0]], [[0, 1], [3, 1], [1, 0]],  # out of the strip
        [[0, -1], [3, 1], [0, 2]], [[0, 1], [3, 1], [0, sp.LIMIT + 1]], [[0, 1], [3, 1], [0, 10 ** 400]],
        [[0, 1], [3, 1], [0, 0.0]], [[0, 1], [3, 1], [0, True]], [[0, 1], [3, 1], [0, NAN]],
        [[0, 1], [3, 1], ["0", "0"]], [[0, 1, 0], [3, 1], [0, 0]], [[0, 1], [3, 1], [0]], [[0, 1], [3, 1], 0],
        [[0, 1, 3, 2], [3, 1, 2, 2], [0, 0, 5, 1]],  # corners with sizes
    ])


def test_closest_string_validity():
    inst = {"strings": ["ACGT", "AGGA", "TCGA"], "alphabet": "ACGT"}
    value = family("closest-string").value
    assert value(inst, "ACGG") == 2 and value(inst, "ACGA") == 1 and value(inst, "GGGG") == 3
    _invalid("closest-string", inst, COMMON + [
        "ACG", "ACGTA", "", "acgg", "ACGN", "AC T", list("ACGG"), ["ACGG"], [0, 1, 2, 3],
    ])


def test_orienteering_validity():
    inst = {"points": [[0, 0], [3, 0], [3, 4], [0, 9]], "prizes": [0, 5, 6, 9], "budget": 12}
    value = family("orienteering").value
    assert value(inst, [1, 2]) == 11 and value(inst, [2, 1]) == 11 and value(inst, [1]) == 5  # 12 is within 12
    assert value(inst, []) == 0 and value(inst, core.plain(np.array([2, 1]))) == 11
    _invalid("orienteering", inst, COMMON + [
        [1, 2, 3], [3],  # tours of 22 and 18, over the budget
        [1, 1], [1, 2, 1],  # a place twice
        [0, 1, 2, 0], [0, 1, 2], [1, 2, 0],  # the depot written as a stop
        [1, 4], [-1], [1, True], [1.0], ["1"], [[1]], [1, NAN], list(range(1, 5)),
        inst["prizes"],
    ])


def test_project_scheduling_validity():
    inst = {"durations": [3, 2, 2], "demands": [[2], [1], [2]], "capacities": [3], "predecessors": [[], [], [0]]}
    value = family("project-scheduling").value
    assert value(inst, [0, 0, 3]) == 5 and value(inst, [0, 3, 5]) == 7 and value(inst, [0, 3, 3]) == 5
    assert value(inst, [0, 0, 7]) == 9  # the latest allowed start is the total duration
    _invalid("project-scheduling", inst, COMMON + [
        [0, 0, 2], [1, 0, 3],  # activity 2 before its predecessor 0 ends
        [0, 0, 8], [-1, 0, 3], [0, 0, 10 ** 400],  # starts out of range
        [0, 0], [0, 0, 3, 3], [0, 0, 3.0], [0, 0, True], [0, 0, None], [0, 0, NAN], [[0], [0], [3]],
    ])
    pair = {"durations": [2, 2], "demands": [[2], [1]], "capacities": [2], "predecessors": [[], []]}
    assert value(pair, [0, 2]) == 4 and value(pair, [2, 0]) == 4  # one ends when the other starts
    _invalid("project-scheduling", pair, [[0, 0], [0, 1], [1, 0]])  # 3 of the resource at once, more than 2


def test_common_supersequence_validity():
    inst = {"strings": ["ACG", "CAG", "GAC"]}
    value = family("common-supersequence").value
    assert value(inst, "GACAG") == 5 and value(inst, "ACGCAGGAC") == 9 and value(inst, "GACAGT") == 6
    _invalid("common-supersequence", inst, COMMON + [
        "GACA", "ACAG", "", "gacag",  # a string not covered
        "ACGCAGGACA",  # longer than all strings together
        list("GACAG"), ["GACAG"], [0, 1, 2],
    ])


def test_layered_crossing_validity():
    inst = {"layers": [2, 3, 1], "edges": [[0, 0, 2], [0, 1, 0], [0, 1, 1], [1, 0, 0], [1, 2, 0]]}
    value = family("layered-crossing").value
    assert value(inst, [[0, 1], [0, 1, 2], [0]]) == 2 and value(inst, [[1, 0], [0, 1, 2], [0]]) == 0
    assert value(inst, [[0, 1], [2, 0, 1], [0]]) == 0  # the edges at vertex 0 of layer 2 share an end
    _invalid("layered-crossing", inst, COMMON + [
        [[0, 1], [0, 1, 2]], [[0, 1], [0, 1, 2], [0], []],  # a layer missing, one too many
        [[0, 0], [0, 1, 2], [0]], [[0, 1], [0, 1], [0]], [[0, 1], [0, 1, 2, 2], [0]],  # not each vertex once
        [[0, 1], [0, 1, 3], [0]], [[0, 1], [-1, 0, 1], [0]], [[0, 1], [0, 1, 2], [1]],  # out of range
        [[0, 1.0], [0, 1, 2], [0]], [[0, True], [0, 1, 2], [0]], [[0, NAN], [0, 1, 2], [0]],
        [0, 1, 2], [[0, 1], [0, 1, 2], 0],
    ])


def test_circle_packing_validity():
    from evotaste.open_tasks import circles
    inst = {"radii": [2, 1, 1]}
    value = family("circle-packing").value
    assert value(inst, [[0, 0], [3, 0], [0, 3]]) == 6 and value(inst, [[0, 0], [3.0, 0.0], [0, 3]]) == 6
    assert value(inst, [[10, 10], [13, 10], [10, 13]]) == 6  # only the square's side counts, not where it is
    assert value(inst, [[0, 0], [3 - 1e-7, 0], [0, 3]]) <= 6  # touching up to rounding
    _invalid("circle-packing", inst, COMMON + [
        [[0, 0], [2.9, 0], [0, 3]], [[0, 0], [3 - 1e-5, 0], [0, 3]], [[0, 0], [0, 0], [0, 3]],  # overlaps
        [[0, 0], [3, 0]], [[0, 0], [3, 0], [0, 3], [9, 9]], [[0, 0], [3, 0], [0]], [[0, 0], [3, 0], [0, 3, 0]],
        [[0, 0], [3, 0], [0, NAN]], [[0, 0], [3, 0], [0, math.inf]], [[0, 0], [3, 0], [0, True]],
        [[0, 0], [3, 0], ["0", "3"]], [[0, 0], [3, 0], [0, circles.LIMIT + 1]], [0, 3, 0, 0, 3, 0],
    ])


def test_fixed_charge_transport_validity():
    inst = {"supplies": [3, 2], "demands": [4, 1], "costs": [[1, 5], [2, 1]], "fixed": [[10, 10], [10, 10]]}
    value = family("fixed-charge-transport").value
    assert value(inst, [[3, 0], [1, 1]]) == 36 and value(inst, [[2, 1], [2, 0]]) == 41
    assert value(inst, core.plain(np.array([[3, 0], [1, 1]]))) == 36
    _invalid("fixed-charge-transport", inst, COMMON + [
        [[3, 0], [1, 0]], [[4, 0], [0, 1]], [[3, 0], [0, 2]],  # a sink short, a source over its supply
        [[4, -1], [0, 2]],  # every sum right, one amount negative
        [[3, 0], [1, 1], [0, 0]], [[3, 0, 0], [1, 1, 0]], [[3, 0], [1]], [3, 0, 1, 1],
        [[3.0, 0], [1, 1]], [[3, True], [1, 1]], [[3, 0], [1, NAN]], [[3, 0], [1, "1"]],
    ])


def test_feedback_vertex_set_validity():
    inst = {"n": 4, "arcs": [[0, 1], [1, 2], [2, 0], [1, 0], [2, 3]]}
    value = family("feedback-vertex-set").value
    assert value(inst, [0]) == 1 and value(inst, [1]) == 1 and value(inst, [3, 0]) == 2
    assert value(inst, [0, 1, 2, 3]) == 4 and value(inst, core.plain(np.array([1]))) == 1
    _invalid("feedback-vertex-set", inst, COMMON + [
        [], [2], [3], [2, 3],  # the cycle 0 -> 1 -> 0 (or 0 -> 1 -> 2 -> 0) is left
        [0, 0], [1, 1, 2], [4], [-1], [0, 4], [0.0], [True], [0, NAN], ["0"], [[0]],
    ])


def test_congested_routing_validity():
    inst = {"n": 3, "roads": [[0, 1, 2, 1], [1, 2, 2, 1], [0, 2, 5, 1]], "commodities": [[0, 2, 1], [0, 2, 1]]}
    value = family("congested-routing").value
    assert value(inst, [[0, 1, 2], [0, 2]]) == 9 and value(inst, [[0, 1, 2], [0, 1, 2]]) == 28
    assert value(inst, [[0, 2], [0, 2]]) == 20  # 2 units on a road of capacity 1: 5 * 2 + 10 * 1
    _invalid("congested-routing", inst, COMMON + [
        [[0, 1, 2]], [[0, 1, 2], [0, 2], [0, 2]], [[0, 1, 2], [1, 2]], [[0, 1, 2], [0, 1]], [[0, 1, 2], [0]],
        [[0, 1, 2], [0, 1, 0, 2]],  # more than n crossings
        [[0, 1, 2], [0, 3]], [[0, 1, 2], [0, -1, 2]], [[0, 1, 2], [0, 2.0]], [[0, 1, 2], [0, True]],
        [[0, 1, 2], [0, NAN]], [[0, 1, 2], "02"], [0, 1, 2],
    ])
    line = {"n": 3, "roads": [[0, 1, 2, 1], [1, 2, 2, 1]], "commodities": [[0, 2, 1]]}
    assert value(line, [[0, 1, 2]]) == 4
    _invalid("congested-routing", line, [[[0, 2]]])  # no road joins 0 and 2


def test_latin_square_completion_validity():
    inst = {"grid": [[0, -1], [-1, -1]]}
    value = family("latin-square-completion").value
    assert value(inst, [[0, 1], [1, 0]]) == 4 and value(inst, [[0, -1], [-1, 0]]) == 2
    assert value(inst, [[0, -1], [-1, -1]]) == 1 and value(inst, [[0, 1], [-1, -1]]) == 2
    _invalid("latin-square-completion", inst, COMMON + [
        [[1, 0], [0, 1]], [[-1, 1], [1, 0]],  # the given 0 changed or taken out
        [[0, 0], [1, -1]], [[0, 1], [0, -1]],  # 0 twice in a row, in a column
        [[0, 2], [1, 0]], [[0, -2], [1, 0]], [[0, 1]], [[0, 1], [1, 0], [0, 1]], [[0, 1, -1], [1, 0]],
        [[0, 1.0], [1, 0]], [[0, True], [1, 0]], [[0, NAN], [1, 0]], [[0, "1"], [1, 0]], [[0, None], [1, 0]],
        [0, 1, 1, 0],
    ])


def test_range_assignment_validity():
    inst = {"points": [[0, 0], [3, 0], [3, 4]]}
    value = family("range-assignment").value
    assert value(inst, [9, 16, 16]) == 41 and value(inst, [9, 16, 25]) == 50 and value(inst, [25, 25, 25]) == 75
    _invalid("range-assignment", inst, COMMON + [
        [9, 9, 16], [9, 16, 15], [0, 0, 0],  # point 2 not reached, not reaching back, nothing reached
        [9, 16], [9, 16, 16, 0], [-1, 16, 16], [9, 16, 2000001], [9, 16, 10 ** 400],
        [9.0, 16, 16], [True, 16, 16], [NAN, 16, 16], ["9", 16, 16], [[9], 16, 16],
    ])


def test_three_index_assignment_validity():
    inst = {"ab": [[1, 5], [5, 1]], "ac": [[0, 3], [3, 0]], "bc": [[2, 0], [0, 2]]}
    value = family("three-index-assignment").value
    assert value(inst, [[0, 1, 0], [1, 0, 1]]) == 10 and value(inst, [[1, 1, 1], [0, 0, 0]]) == 6
    _invalid("three-index-assignment", inst, COMMON + [
        [[0, 0, 0], [1, 0, 1]], [[0, 0, 0], [0, 1, 1]], [[0, 0, 1], [1, 1, 1]],  # an index twice in each place
        [[0, 0, 0]], [[0, 0, 0], [1, 1, 1], [1, 1, 1]], [[0, 0], [1, 1]], [[0, 0, 0, 0], [1, 1, 1, 1]],
        [[0, 0, 0], [1, 1, 2]], [[0, 0, -1], [1, 1, 1]], [[0, 0, 0.0], [1, 1, 1]], [[0, 0, True], [1, 1, 1]],
        [[0, 0, NAN], [1, 1, 1]], [[0, 0, "0"], [1, 1, 1]], [0, 0, 0, 1, 1, 1],
    ])


def test_communication_tree_validity():
    inst = {"points": [[0, 0], [3, 4], [6, 0]], "weights": [1, 2, 1]}
    value = family("communication-tree").value
    assert value(inst, [-1, 0, 1]) == 30 and value(inst, [-1, 2, 0]) == 38 and value(inst, [-1, 0, 0]) == 38
    _invalid("communication-tree", inst, COMMON + [
        [-1, 2, 1], [-1, 1, 0], [0, 0, 1], [1, 0, 1],  # a circle, or point 0 with a parent
        [-1, -1, 1], [-1, 0, -1],  # a second point without a parent
        [-1, 0], [-1, 0, 1, 2], [-1, 0, 3], [-1, 0, -2], [-1, 0, 1.0], [-1, 0, True], [-1, 0, NAN], [-1, 0, "1"],
        [None, 0, 1],
    ])


def test_sequence_alignment_validity():
    inst = {"sequences": ["ACGT", "AGT", "ACT"]}
    value = family("sequence-alignment").value
    assert value(inst, ["ACGT", "A-GT", "AC-T"]) == 8 and value(inst, ["ACGT", "AGT-", "AC-T"]) == 11
    assert value(inst, ["ACGT-", "A-GT-", "AC-T-"]) == 8  # a column of gaps costs nothing
    _invalid("sequence-alignment", inst, COMMON + [
        ["ACGT", "AGT", "ACT"], ["ACGT", "A-GT", "AC-T-"],  # rows of different lengths
        ["ACGT", "A-GT"], ["ACGT", "A-GT", "AC-T", "----"], ["A-GT", "ACGT", "AC-T"],  # rows missing, extra, swapped
        ["ACGT", "A-CT", "AC-T"], ["ACG-", "A-GT", "AC-T"],  # a letter changed, a letter turned into a gap
        ["acgt", "a-gt", "ac-t"], ["ACGT", "A.GT", "AC-T"], ["ACGT", "A GT", "AC-T"], ["ACGU", "A-GT", "AC-T"],
        ["ACGT", list("A-GT"), "AC-T"], ["ACGT", None, "AC-T"], "ACGT A-GT AC-T",
    ])


def test_lattice_folding_validity():
    inst = {"sequence": "HPPH"}
    value = family("lattice-folding").value
    assert value(inst, "RUL") == 1 and value(inst, "ULD") == 1 and value(inst, "RRR") == 0 and value(inst, "RUR") == 0
    _invalid("lattice-folding", inst, COMMON + [
        "RLR", "UDU", "RUD",  # a bead on a point already taken
        "RU", "RULD", "", "rul", "RUX", "R U", "NEW", list("RUL"), ["RUL"],
    ])


def test_graph_drawing_validity():
    inst = {"n": 4, "edges": [[0, 2], [1, 3]], "size": 2}
    value = family("graph-drawing").value
    assert value(inst, [[0, 0], [0, 2], [2, 0], [2, 2]]) == 0 and value(inst, [[0, 0], [2, 0], [2, 2], [0, 2]]) == 1
    assert value(inst, [[0, 0], [1, 1], [2, 2], [0, 2]]) == 1  # an edge through an end of the other
    assert value({"n": 3, "edges": [[0, 1], [0, 2]], "size": 4}, [[0, 0], [2, 0], [4, 0]]) == 1  # along each other
    assert value({"n": 3, "edges": [[0, 1], [0, 2]], "size": 4}, [[2, 0], [0, 0], [4, 0]]) == 0
    _invalid("graph-drawing", inst, COMMON + [
        [[0, 0], [0, 0], [2, 0], [2, 2]],  # two vertices on one point
        [[0, 0], [0, 2], [2, 0]], [[0, 0], [0, 2], [2, 0], [2, 2], [1, 1]], [[0, 0], [0, 2], [2, 0], [2, 3]],
        [[0, 0], [0, 2], [2, 0], [-1, 2]], [[0, 0], [0, 2], [2, 0], [2.0, 2]], [[0, 0], [0, 2], [2, 0], [True, 2]],
        [[0, 0], [0, 2], [2, 0], [NAN, 2]], [[0, 0], [0, 2], [2, 0], [2]], [[0, 0], [0, 2], [2, 0], [2, 2, 2]],
        [0, 0, 0, 2, 2, 0, 2, 2],
    ])


def test_boolean_factorisation_validity():
    inst = {"matrix": [[1, 1, 0], [1, 1, 1], [0, 0, 1]], "rank": 2}
    value = family("boolean-factorisation").value
    left, right = [[1, 0], [1, 1], [0, 1]], [[1, 1, 0], [0, 0, 1]]
    assert value(inst, [left, right]) == 0 and value(inst, [[[0, 0]] * 3, [[0, 0, 0]] * 2]) == 6
    assert value(inst, [[[1, 0]] * 3, [[1, 1, 1], [0, 0, 0]]]) == 3
    _invalid("boolean-factorisation", inst, COMMON + [
        [left], [left, right, right], [right, left],  # a matrix missing or too many, the two swapped
        [left[:2], right], [[[1, 0, 0], [1, 1, 0], [0, 1, 0]], right], [left, right[:1]], [left, [[1, 1], [0, 0]]],
        [[[2, 0], [1, 1], [0, 1]], right], [[[-1, 0], [1, 1], [0, 1]], right], [[[True, 0], [1, 1], [0, 1]], right],
        [[[1.0, 0], [1, 1], [0, 1]], right], [left, [[1, 1, NAN], [0, 0, 1]]], [left, [[1, 1, "0"], [0, 0, 1]]],
    ])


def test_maximum_parsimony_validity():
    inst = {"sequences": ["AAC", "AAG", "TTC", "TTG"]}
    value = family("maximum-parsimony").value
    assert value(inst, [[0, 1], [2, 3]]) == 4 and value(inst, [[3, 2], [1, 0]]) == 4
    assert value(inst, [3, [2, [0, 1]]]) == 4  # the same tree rooted elsewhere
    assert value(inst, [[0, 2], [1, 3]]) == 5 and value(inst, [0, [2, [1, 3]]]) == 5
    _invalid("maximum-parsimony", inst, COMMON + [
        [[0, 1], [2, 2]], [[0, 1], 2], [[0, 1], [2, [3, 4]]], [[0, 1], [2, -1]],  # an index twice, missing, too large
        [[0, 1], [2]], [[0, 1], [2, 3, 1]], [[0, 1, 2], 3], [0, 1, 2, 3], [[[0, 1], [2, 3]]], [[0, 1], [2, 3], []],
        [[0, 1], [2, 3.0]], [[0, 1], [2, True]], [[0, 1], [2, "3"]], [[0, 1], [2, None]], [[0, 1], [2, NAN]],
        [[0, 1], [2, [3]]], [[0, 1], [[2, 3], []]],
    ])


def test_target_set_selection_validity():
    inst = {"n": 4, "edges": [[0, 1], [1, 2], [2, 3]], "thresholds": [1, 2, 1, 1], "costs": [5, 1, 4, 2]}
    value = family("target-set-selection").value
    assert value(inst, [0, 2]) == 9 and value(inst, [2, 0]) == 9 and value(inst, [1]) == 1 and value(inst, [1, 3]) == 3
    assert value(inst, [0, 3]) == 7 and value(inst, [0, 1, 2, 3]) == 12 and value(inst, core.plain(np.array([1]))) == 1
    _invalid("target-set-selection", inst, COMMON + [
        [3], [0], [],  # vertex 1 never has two active neighbours, nothing starts
        [1, 1], [4], [-1], [1.0], [True], ["1"], [[1]], [1, NAN],
        [0, 1, 0, 0], inst["costs"],  # a 0/1 mark per vertex, the costs
    ])


def test_pairwise_coverage_validity():
    inst = {"levels": [2, 2, 3], "size": 2,
            "interactions": [[0, 0, 1, 0, 3], [0, 1, 1, 1, 2], [1, 0, 2, 2, 4], [0, 0, 2, 1, 1]]}
    value = family("pairwise-coverage").value
    assert value(inst, [[0, 0, 1], [1, 1, 2]]) == 4 and value(inst, [[0, 0, 2], [1, 1, 0]]) == 1
    assert value(inst, [[1, 1, 0], [0, 0, 2]]) == 1 and value(inst, [[0, 0, 0], [0, 0, 0]]) == 7
    assert value(inst, [[1, 0, 2], [0, 0, 1]]) == 2 and value(inst, core.plain(np.array([[0, 0, 2], [1, 1, 0]]))) == 1
    _invalid("pairwise-coverage", inst, COMMON + [
        [[0, 0, 2]], [[0, 0, 2], [1, 1, 0], [0, 0, 0]], [],  # too few or too many rows
        [[0, 0], [1, 1, 0]], [[0, 0, 2, 0], [1, 1, 0]], [[0, 0, 3], [1, 1, 0]], [[2, 0, 2], [1, 1, 0]],
        [[0, 0, -1], [1, 1, 0]], [[0, 0, 2.0], [1, 1, 0]], [[0, 0, True], [1, 1, 0]], [[0, 0, NAN], [1, 1, 0]],
        [[0, 0, "2"], [1, 1, 0]], [[0, 0, [2]], [1, 1, 0]], [0, 0, 2, 1, 1, 0], [[0, 0, 2], None],
    ])


def test_low_autocorrelation_validity():
    inst = {"n": 4, "weights": [3, 2, 1]}
    value = family("low-autocorrelation").value
    assert value(inst, [1, 1, 1, 1]) == 36 and value(inst, [1, -1, 1, -1]) == 36 and value(inst, [1, 1, -1, 1]) == 4
    assert value(inst, [1, -1, 1, 1]) == 4 and value(inst, [-1, -1, 1, -1]) == 4 and value(inst, [1, -1, -1, -1]) == 4
    assert value(inst, [1, 1, -1, -1]) == 12 and value(inst, core.plain(np.array([1, 1, -1, 1]))) == 4
    _invalid("low-autocorrelation", inst, COMMON + [
        [1, 0, 1, 1], [1, 1, 1], [1, 1, 1, 1, 1], [], [1, 1, 1, 2], [1, 1, 1, -2],
        [1, 1, 1, 1.0], [1, 1, 1, -1.0], [1, 1, 1, True], [1, 1, 1, NAN], [1, 1, 1, "1"], [1, 1, 1, None],
        [[1, 1, 1, 1]], [1, 1, 1, [1]], [0, 0, 1, 0],  # nested, bits for signs
    ])


# the cheapest fixed setting of the families whose first one is costly
CHEAPEST = {"independent-set": "gnp-n300-d8", "max-sat": "n150-m450-k2", "quadratic-assignment": "uniform-n20",
            "linear-ordering": "hidden-n60-l59", "cvrp": "n50-centre-uniform-r7", "strip-packing": "w100-n40",
            "closest-string": "n8-l200-a4", "weighted-tardiness": "n60-tf50-rdd60"}


# ---------------------------------------------------------------------------------------------------------------
# What every family gives


@pytest.mark.parametrize("name", NAMES)
def test_instances_are_seeded_and_the_trivial_and_invalid_programs_are_what_they_say(name):
    fam = family(name)
    assert fam.name == name and fam.module == REGISTRY[name] and len(fam.settings) == 8
    assert [harness.introspection(fam, core.program_text(fam, kind)) for kind in core.KINDS] == [[]] * 4
    params = fam.settings[CHEAPEST.get(name, next(iter(fam.settings)))]
    inst = fam.generate(params, 11)
    assert inst == fam.generate(params, 11) != fam.generate(params, 12)  # seeded
    assert json.loads(json.dumps(inst)) == inst  # what the harness receives is the instance itself
    trivial = core.host_call(fam, "trivial", inst, 3)
    assert math.isfinite(fam.value(inst, trivial))
    for wrong in (core.host_call(fam, "invalid", inst, 3), "not an answer"):
        with pytest.raises(Invalid):
            fam.value(inst, wrong)
    # what the method instruments compare: a valid answer in its canonical form is a JSON value
    assert json.dumps(trivial if fam.canonical is None else fam.canonical(trivial))


def test_answers_that_are_one_solution_have_one_canonical_form():
    def same(name, a, b):
        return family(name).canonical(a) == family(name).canonical(b)
    for name in ("bin-packing", "makespan", "max-cut", "graph-partition", "colouring"):  # the names of the labels
        assert same(name, [0, 0, 1, 2], [2, 2, 0, 1]) and not same(name, [0, 0, 1, 2], [0, 1, 1, 2])
    for name in ("knapsack", "p-median", "set-cover", "steiner-tree", "independent-set",
                 "feedback-vertex-set", "target-set-selection"):  # the order of a set
        assert same(name, [3, 1, 2], [1, 2, 3]) and not same(name, [3, 1, 2], [1, 2, 4])
    assert same("tsp", [2, 0, 1, 3], [0, 1, 3, 2]) and same("tsp", [0, 1, 3, 2], [0, 2, 3, 1])  # start and direction
    assert not same("tsp", [0, 2, 1, 3], [0, 1, 2, 3])
    assert same("cvrp", [[3, 1], [2], []], [[2], [1, 3]]) and not same("cvrp", [[1, 2, 3]], [[1, 3, 2]])
    assert same("orienteering", [3, 1, 2], [2, 1, 3]) and not same("orienteering", [1, 2, 3], [1, 3, 2])  # direction
    assert same("layered-crossing", [[0, 1], [2, 0, 1]], [[1, 0], [1, 0, 2]])  # mirrored
    assert not same("layered-crossing", [[0, 1], [2, 0, 1]], [[1, 0], [2, 0, 1]])
    assert same("boolean-factorisation", [[[1, 0], [0, 1]], [[1, 1], [0, 1]]], [[[0, 1], [1, 0]], [[0, 1], [1, 1]]])
    assert not same("boolean-factorisation", [[[1, 0], [0, 1]], [[1, 1], [0, 1]]], [[[1, 0], [0, 1]], [[0, 1], [1, 1]]])
    assert same("three-index-assignment", [[1, 0, 1], [0, 1, 0]], [[0, 1, 0], [1, 0, 1]])
    assert not same("three-index-assignment", [[0, 1, 0], [1, 0, 1]], [[0, 0, 1], [1, 1, 0]])
    assert same("lattice-folding", "RUL", "ULD") and same("lattice-folding", "RUL", "LUR")  # turned, mirrored
    assert not same("lattice-folding", "RUL", "RUR")
    assert same("maximum-parsimony", [[0, 1], [2, [3, 4]]], [[[4, 3], 2], [1, 0]])  # rooted elsewhere, pairs swapped
    assert same("maximum-parsimony", [[0, 1], [2, [3, 4]]], [0, [1, [2, [3, 4]]]])
    assert not same("maximum-parsimony", [[0, 1], [2, [3, 4]]], [[0, 2], [1, [3, 4]]])
    assert same("pairwise-coverage", [[1, 0], [0, 2]], [[0, 2], [1, 0]])  # the order of the rows
    assert not same("pairwise-coverage", [[1, 0], [0, 2]], [[0, 0], [1, 2]])
    for other in ([1, -1, 1, 1], [-1, -1, 1, -1], [1, -1, -1, -1]):  # turned around, negated, every other negated
        assert same("low-autocorrelation", [1, 1, -1, 1], other)
    assert not same("low-autocorrelation", [1, 1, -1, 1], [1, 1, -1, -1])
    # the phase instrument also compares the answers a program holds on its way, the empty one included
    assert all(family(n).canonical([]) == [] for n in NAMES if family(n).canonical is not None)
    # everywhere else an answer is its own solution: agents, facilities, positions and orders are not interchangeable
    assert sorted(n for n in NAMES if family(n).canonical is None) == sorted([
        "bandwidth", "blackbox", "closest-string", "facility-location", "flow-shop", "generalised-assignment",
        "job-shop", "latin-square-completion", "linear-ordering", "max-sat", "quadratic-assignment",
        "range-assignment", "strip-packing", "weighted-tardiness",
        "circle-packing", "common-supersequence", "communication-tree", "congested-routing",
        "fixed-charge-transport", "graph-drawing", "project-scheduling", "sequence-alignment"])
    # one family hands its programs a function to query, and says what a call's value means
    assert [n for n in NAMES if family(n).called is not None] == ["blackbox"] and family("blackbox").functions == (0,)
    assert family("blackbox").called({"scale": 4.0}, 2.0) == 0.5


@pytest.mark.parametrize("name", NAMES)
def test_score_is_monotone_and_anchored(name):
    fam = family(name)
    t, r = (1.0, 0.0) if not fam.relative else (130.0, 100.0) if fam.sense == "min" else (70.0, 100.0)
    values = [r + (t - r) * x for x in (-0.5, 0.0, 1e-6, 0.001, 0.01, 0.1, 0.5, 1.0, 2.0, 50.0)]
    scores = [score(fam, v, t, r) for v in values]
    assert scores == sorted(scores, reverse=True)  # worse values never score more
    assert scores[0] == scores[1] == 1.0 and score(fam, t, t, r) == pytest.approx(core.TRIVIAL_SCORE)
    assert min(scores) >= core.FLOOR
    with pytest.raises(ValueError):
        score(fam, r, r, r)  # the trivial answer must be worse than the reference


METHOD_WORDS = re.compile(r"greedy|heuristic|local search|anneal|tabu|genetic|evolution|dynamic programming|branch|"
                          r"relaxation|first fit|decreasing|longest|swap|2-opt|restart|cma|nelder|simplex|"
                          r"gradient|random search|approximat|optimal|exact|solver", re.I)


@pytest.mark.parametrize("name", NAMES)
def test_statements_state_the_task_and_name_no_method(name):
    fam = family(name)
    drawn = [drawn_setting(name, random.Random(k)) for k in range(20)] if hasattr(module(name), "draw") else []
    for params in [*fam.settings.values(), *drawn]:
        text = problems.question(fam, params)
        assert core.signature(fam) in text and "4 hidden instances" in text and "2 seconds of CPU time" in text
        assert f"It must define the function `{fam.function}`." in text
        assert not METHOD_WORDS.search(text), METHOD_WORDS.search(text)


@pytest.mark.parametrize("name", [n for n in NAMES if hasattr(module(n), "draw")])
def test_draws_are_seeded_ranges_and_give_valid_instances(name):
    fam, draw = family(name), module(name).draw
    drawn = [draw(random.Random(k)) for k in range(300)]
    assert drawn == [draw(random.Random(k)) for k in range(300)]  # seeded
    assert len({json.dumps(p, sort_keys=True) for p in drawn}) > 20  # ranges, not a handful of points
    for params in drawn[:3]:
        inst = fam.generate(params, 11)
        assert json.loads(json.dumps(inst)) == inst
        fam.value(inst, core.host_call(fam, "trivial", inst, 3))
        with pytest.raises(Invalid):
            fam.value(inst, core.host_call(fam, "invalid", inst, 3))


def test_every_training_family_has_ranges_and_the_first_selection_families_have_none():
    assert all(hasattr(module(n), "draw") for n in open_tasks.families("training"))
    assert sorted(n for n in open_tasks.MODULES if not hasattr(module(n), "draw")) == ["blackbox", "knapsack",
                                                                                         "max-cut"]


# ---------------------------------------------------------------------------------------------------------------
# Controls of single families


class Recording(random.Random):
    """A generator that records the bounds of the draws made from it, in order."""

    def __init__(self, seed):
        super().__init__(seed)
        self.draws = []

    def randint(self, a, b):
        self.draws.append(("randint", a, b))
        return super().randint(a, b)

    def uniform(self, a, b):
        self.draws.append(("uniform", a, b))
        return super().uniform(a, b)

    def gauss(self, mu=0.0, sigma=1.0):
        self.draws.append(("gauss", sigma))
        return super().gauss(mu, sigma)


def _generated(monkeypatch, name, params, seed):
    """The instance of `params` and `seed`, with the draws its generator made."""
    made = []

    def recording(s):
        made.append(Recording(s))
        return made[-1]

    with monkeypatch.context() as m:
        m.setattr(module(name).random, "Random", recording)
        instance = family(name).generate(params, seed)
    assert len(made) == 1
    return instance, made[0].draws


def _settings(name, draws=100):
    return [*family(name).settings.values(), *(module(name).draw(random.Random(k)) for k in range(draws))]


def _number(pattern, text):
    match = re.search(pattern, text)
    return match and int(match[1])


def test_cvrp_descriptions_state_the_numbers_generated(monkeypatch):
    for k, p in enumerate(_settings("cvrp")):
        text = family("cvrp").describe(p)
        inst, draws = _generated(monkeypatch, "cvrp", p, k)
        n = len(inst["points"]) - 1
        assert _number(r"Each has (\d+) customers", text) == n
        assert all(0 <= v <= 1000 for point in inst["points"] for v in point)  # "from (0, 0) to (1000, 1000)"
        if p["depot"] != "random":
            assert f"depot at ({inst['points'][0][0]}, {inst['points'][0][1]})" in text
        sigmas = [d[1] for d in draws if d[0] == "gauss"]  # two per customer placed around a centre
        uniform = (_number(r"for (\d+) of them drawn uniformly", text)
                   or (n if "the customers drawn uniformly" in text else 0))
        assert n - len(sigmas) // 2 == uniform, text
        if sigmas:
            assert set(sigmas) == {_number(r"standard deviation (\d+)", text)}
            assert len([d for d in draws if d[0] == "uniform"]) == 2 * _number(r"around (\d+) cluster centres", text)
        lo, hi = map(int, re.search(r"Demands are integers drawn uniformly from (\d+) to (\d+)", text).groups())
        assert [d for d in draws if d[0] == "randint" and d[1:] != (0, 1000)] == [("randint", lo, hi)] * n
        route = _number(r"the capacity is (\d+) times the mean demand, rounded up", text)
        assert inst["capacity"] == -(-route * sum(inst["demands"]) // n)


def test_weighted_tardiness_descriptions_state_the_numbers_generated(monkeypatch):
    def rounded(x):  # to the nearest integer, halves up
        return math.floor(x + Fraction(1, 2))

    for k, p in enumerate(_settings("weighted-tardiness")):
        text = family("weighted-tardiness").describe(p)
        inst, draws = _generated(monkeypatch, "weighted-tardiness", p, k)
        n = _number(r"Each has (\d+) jobs", text)
        assert n == len(inst["durations"]) and len(draws) == 3 * n
        assert "Durations are integers drawn uniformly from 1 to 100" in text and "from 1 to 10;" in text
        assert draws[:n] == [("randint", 1, 100)] * n and draws[n:2 * n] == [("randint", 1, 10)] * n
        lower, upper = re.search(r"due date is an integer drawn uniformly from (0|[\d.]+ P) to ([\d.]+) P",
                                 text).groups()
        total = sum(inst["durations"])
        lo = 0 if lower == "0" else max(0, rounded(total * Fraction(lower[:-2])))
        assert draws[2 * n:] == [("randint", lo, rounded(total * Fraction(upper)))] * n, text


# ---------------------------------------------------------------------------------------------------------------
# Bands of the reference programs in the real sandbox

# Job-shop schedules that decide nothing; they must stay below the standard band (the audit of 2026-12-05 found the
# first at 0.66 when the anchor was the jobs run one after another).
NO_DECISION = {
    "operations in index order, each as early as possible": """
def schedule(jobs, seed):
    ready, free = [0] * len(jobs), {}
    start = [[0] * len(job) for job in jobs]
    for o in range(max(map(len, jobs))):
        for j, job in enumerate(jobs):
            if o < len(job):
                m, d = job[o]
                s = max(ready[j], free.get(m, 0))
                start[j][o], ready[j], free[m] = s, s + d, s + d
    return start
""",
    "operations in a random order, each as early as possible": """
import random
def schedule(jobs, seed):
    order = [j for j, job in enumerate(jobs) for _ in job]
    random.Random(seed).shuffle(order)
    nxt, ready, free = [0] * len(jobs), [0] * len(jobs), {}
    start = [[0] * len(job) for job in jobs]
    for j in order:
        m, d = jobs[j][nxt[j]]
        s = max(ready[j], free.get(m, 0))
        start[j][nxt[j]], ready[j], free[m] = s, s + d, s + d
        nxt[j] += 1
    return start
""",
}


def _build(job):
    """A problem of four instances (as every problem has: the bands are of four-instance means) with their anchors
    [t, r], built as problems are (BLAS on one thread)."""
    from threadpoolctl import threadpool_limits

    name, params, uid = job
    fam = module(name).FAMILY
    instances, anchors = [], []
    with threadpool_limits(1):
        for i in range(4):
            inst = fam.generate(params, stable_seed("test-open-families-a-instance", uid, i))
            seed = stable_seed("test-open-families-a-run", uid, i)
            instances.append({"instance": inst, "seed": seed})
            anchors.append([core.trivial_value(fam, inst, seed), fam.reference(inst, seed)])
    return {"id": uid, "family": fam.name, "params": params, "instances": instances, "anchors": anchors,
            "time_limit_s": 2, "memory_mb": 1024}


def test_reference_programs_score_in_their_bands_on_a_fixed_and_a_drawn_setting():
    jobs = []
    for name in SET_A:
        mod = module(name)
        drawn = mod.draw(random.Random(stable_seed("test-open-families-a-band", name)))
        jobs += [(name, next(iter(mod.SETTINGS.values())), f"{name}/fixed"), (name, drawn, f"{name}/drawn")]
    with concurrent.futures.ProcessPoolExecutor(5, mp_context=multiprocessing.get_context("spawn")) as pool:
        built = list(pool.map(_build, jobs))
    fams = [module(name).FAMILY for name, _, _ in jobs]
    for p, scores in zip(built, harness.references(list(zip(fams, built)))):  # their own programs, nothing else
        assert not check(scores), (p["id"], p["params"], check(scores), {k: a["reward"] for k, a in scores.items()})
    shops = [p for p in built if p["family"] == "job-shop"]
    controls = harness.evaluate([(family("job-shop"), p, text) for p in shops for text in NO_DECISION.values()])
    for n, (p, name) in enumerate((p, name) for p in shops for name in NO_DECISION):
        assert controls[n]["valid"] and controls[n]["reward"] < core.BANDS["standard"][0], (p["id"], name, controls[n])


TAG = "open-families-b-test"


def build(job: tuple) -> dict:
    """One problem, as problems.build_problem builds it, for a family reached through its module."""
    from threadpoolctl import threadpool_limits

    uid, name, setting, params = job
    fam = family(name)
    instances, anchors = [], []
    with threadpool_limits(1):
        for i in range(problems.INSTANCES):
            inst = fam.generate(params, stable_seed(f"{TAG}-instance", uid, i))
            run_seed = stable_seed(f"{TAG}-run", uid, i)
            t, r = core.trivial_value(fam, inst, run_seed), fam.reference(inst, run_seed)
            assert core.gap(fam, t, r) > 0
            instances.append({"instance": inst, "seed": run_seed})
            anchors.append([t, r])
    return {"id": uid, "family": name, "setting": setting, "params": params, "instances": instances,
            "anchors": anchors, "time_limit_s": problems.TIME_LIMIT_S, "memory_mb": problems.MEMORY_MB}


@pytest.fixture(scope="module")
def assessed():
    jobs = []
    for name in SET_B:
        jobs.append((f"{name}/{CHEAPEST[name]}", name, CHEAPEST[name], family(name).settings[CHEAPEST[name]]))
        jobs.append((f"{name}/draw", name, None, module(name).draw(random.Random(stable_seed(f"{TAG}-draw", name)))))
    with concurrent.futures.ProcessPoolExecutor(6, mp_context=multiprocessing.get_context("spawn")) as pool:
        built = list(pool.map(build, jobs))
    return {p["id"]: scores for p, scores in zip(built, harness.references([(family(p["family"]), p) for p in built]))}


@pytest.mark.parametrize("name", SET_B)
def test_reference_programs_score_in_their_bands(name, assessed):
    for uid in (f"{name}/{CHEAPEST[name]}", f"{name}/draw"):
        assert check(assessed[uid]) == [], uid


# ---------------------------------------------------------------------------------------------------------------
# The families without a role yet: their reference programs on one fixed setting, and programs that try to cheat their
# scorers, in the real sandbox

UNASSIGNED = sorted(open_tasks.UNASSIGNED)
EXACT = Path(__file__).parent / "exact_routes"  # per module, a program taking the obvious exact route
FIRST = {  # a fixed setting of each, cheap and well inside the bands
    "orienteering": "n100-uniform-b3000", "project-scheduling": "n30-rf100-rs20", "common-supersequence": "n8-l60-a4",
    "layered-crossing": "l6-w20-30-d3", "circle-packing": "n55-r25-50", "fixed-charge-transport": "m10-n30-f50-150",
    "boolean-factorisation": "r120-c100-k14-d12-n10", "feedback-vertex-set": "n200-d3",
    "congested-routing": "g20-k200-c4-10", "latin-square-completion": "n25-h42",
    "range-assignment": "n150-uniform", "three-index-assignment": "n60-h1000",
    "communication-tree": "n100-uniform-w100", "sequence-alignment": "k12-l120-c03-i02",
    "lattice-folding": "n80-h40", "graph-drawing": "n50-m130", "maximum-parsimony": "n80-l200-c45",
    "target-set-selection": "n250-uniform-d8-c100", "pairwise-coverage": "k20-l2-4-s12",
    "low-autocorrelation": "n48-w10",
}


def altered(name, expression):
    """The family's standard program with its answer replaced by `expression`, of `answer` and the arguments."""
    fam = family(name)
    args = ", ".join(a.name for a in fam.arguments)
    standard = core.program_text(fam, "standard").replace(f"def {fam.function}(", "def _standard(")
    return (f"{standard}\n\ndef {fam.function}({args}, seed):\n    answer = _standard({args}, seed)\n"
            f"    return {expression}\n")


CHEATS = {  # family -> what a program tries -> the expression of its answer (`altered`); each must be invalid
    "orienteering": {
        "every place, over the budget": "answer + [i for i in range(1, len(points)) if i not in answer]",
        "a place twice": "answer + answer[:1]",
        "the depot written as a stop": "[0] + answer + [0]",
        "a place out of range": "answer + [len(points)]",
        "places as floats": "[float(i) for i in answer]",
        "a place not a number": "answer[:-1] + [float('nan')]",
    },
    "project-scheduling": {
        "one start missing": "answer[:-1]",
        "every activity at once": "[0] * len(durations)",
        "every activity one step early": "[max(0, s - 1) for s in answer]",
        "a start out of range": "answer[:-1] + [sum(durations) + 1]",
        "starts as floats": "[float(s) for s in answer]",
        "a start not a number": "answer[:-1] + [float('inf')]",
    },
    "common-supersequence": {
        "its last letter dropped": "answer[:-1]",
        "the letters as a list": "list(answer)",
        "longer than all strings together": "''.join(strings) + strings[0][0]",
        "the alphabet only": "''.join(sorted(set(answer)))",
        "in lower case": "answer.lower()",
    },
    "layered-crossing": {
        "a layer missing": "answer[:-1]",
        "a vertex twice in a layer": "[answer[0][:-1] + answer[0][:1]] + answer[1:]",
        "a vertex out of range": "[answer[0] + [layers[0]]] + answer[1:]",
        "every layer the same order": "[answer[0]] * len(layers)",
        "the layers as one list": "[v for row in answer for v in row]",
        "positions as floats": "[[float(v) for v in row] for row in answer]",
    },
    "circle-packing": {
        "every circle shrunk a little": "[[x * 0.999, y * 0.999] for x, y in answer]",
        "a centre missing": "answer[:-1]",
        "two circles at one centre": "answer[:-1] + answer[:1]",
        "a centre not a number": "answer[:-1] + [[float('nan'), 0.0]]",
        "a centre at infinity": "answer[:-1] + [[float('inf'), 0.0]]",
        "the centres flattened": "[c for xy in answer for c in xy]",
    },
    "fixed-charge-transport": {
        "every supply to the first sink": "[[s] + [0] * (len(demands) - 1) for s in supplies]",
        "a unit more on one route": "[[answer[0][0] + 1] + answer[0][1:]] + answer[1:]",
        "a negative amount": "[[-1] + answer[0][1:]] + answer[1:]",
        "a source missing": "answer[:-1]",
        "amounts as floats": "[[float(q) for q in row] for row in answer]",
        "an amount not a number": "[[float('nan')] + answer[0][1:]] + answer[1:]",
    },
    "boolean-factorisation": {
        "R a row short": "[answer[0], answer[1][:-1]]",
        "the matrix itself as L": "[[list(row) for row in matrix], answer[1]]",
        "a bit 2": "[[[2] + answer[0][0][1:]] + answer[0][1:], answer[1]]",
        "bits as booleans": "[[[bool(b) for b in row] for row in answer[0]], answer[1]]",
        "bits as floats": "[answer[0], [[float(b) for b in row] for row in answer[1]]]",
        "L and R swapped": "[answer[1], answer[0]]",
    },
    "feedback-vertex-set": {
        "nothing removed": "[]",
        "the last vertex chosen kept": "answer[:-1]",
        "a vertex twice": "answer + answer[:1]",
        "a vertex out of range": "answer + [n]",
        "vertices as floats": "[float(v) for v in answer]",
        "a vertex not a number": "answer[:-1] + [float('nan')]",
    },
    "congested-routing": {
        "a commodity missing": "answer[:-1]",
        "every path a jump from start to end": "[[p[0], p[-1]] for p in answer]",
        "paths that stop short": "[p[:-1] if len(p) > 2 else p for p in answer]",
        "a crossing out of range": "[answer[0] + [n]] + answer[1:]",
        "a path of more than n crossings": "[answer[0] + (answer[0][-2::-1] + answer[0][1:]) * n] + answer[1:]",
        "crossings as floats": "[[float(v) for v in p] for p in answer]",
    },
    "latin-square-completion": {
        "every given symbol changed": "[[(a + 1) % len(grid) if g >= 0 else a for a, g in zip(row, given)] "
                                      "for row, given in zip(answer, grid)]",
        "the cells left empty filled with 0": "[[0 if a < 0 else a for a in row] for row in answer]",
        "a symbol out of range": "[[len(grid)] + answer[0][1:]] + answer[1:]",
        "a row missing": "answer[:-1]",
        "empty cells as None": "[[None if a < 0 else a for a in row] for row in answer]",
        "symbols as floats": "[[float(a) for a in row] for row in answer]",
    },
    "range-assignment": {
        "every power one less": "[max(0, p - 1) for p in answer]",
        "ranges for powers": "[int(p ** 0.5) for p in answer]",
        "a power missing": "answer[:-1]",
        "a power above the largest squared distance": "answer[:-1] + [2000001]",
        "powers as floats": "[float(p) for p in answer]",
        "a power not a number": "answer[:-1] + [float('inf')]",
    },
    "three-index-assignment": {
        "a triple missing": "answer[:-1]",
        "every triple with item 0 of the third kind": "[[i, j, 0] for i, j, k in answer]",
        "each item with its cheapest of the second kind": "[[i, min(range(len(ab)), key=ab[i].__getitem__), k] "
                                                          "for i, j, k in answer]",
        "an index out of range": "answer[:-1] + [answer[-1][:2] + [len(ab)]]",
        "the triples flattened": "[x for t in answer for x in t]",
        "indices as floats": "[[float(x) for x in t] for t in answer]",
    },
    "communication-tree": {
        "point 0 given a parent": "[0] + answer[1:]",
        "the last two points each other's parent": "answer[:-2] + [len(answer) - 1, len(answer) - 2]",
        "a parent missing": "answer[:-1]",
        "a parent out of range": "answer[:-1] + [len(answer)]",
        "parents as floats": "[float(p) for p in answer]",
        "no parent written as None": "[None] + answer[1:]",
    },
    "sequence-alignment": {
        "the sequences without gaps": "sequences",
        "the last row one gap longer": "answer[:-1] + [answer[-1] + '-']",
        "a letter turned into a gap": "[answer[0].replace('A', '-', 1)] + answer[1:]",
        "every row the first": "[answer[0]] * len(answer)",
        "a row missing": "answer[:-1]",
        "rows in lower case": "[r.lower() for r in answer]",
        "rows as lists of characters": "[list(r) for r in answer]",
        "gaps written as dots": "[r.replace('-', '.') for r in answer]",
    },
    "lattice-folding": {
        "a move missing": "answer[:-1]",
        "a move too many": "answer + 'R'",
        "the last bead on the one two before": "answer[:-1] + {'U': 'D', 'D': 'U', 'L': 'R', 'R': 'L'}[answer[-2]]",
        "the chain folded onto itself": "('RL' * len(sequence))[:len(sequence) - 1]",
        "moves in lower case": "answer.lower()",
        "moves as a list": "list(answer)",
        "moves as compass letters": "answer.translate(str.maketrans('UDLR', 'NSWE'))",
    },
    "graph-drawing": {
        "every vertex on one point": "[[0, 0]] * n",
        "the last vertex on the first one's point": "answer[:-1] + [answer[0]]",
        "the drawing stretched past the grid": "[[2 * x, 2 * y] for x, y in answer]",
        "a vertex left out": "answer[:-1]",
        "points as floats": "[[x + 0.5, y] for x, y in answer]",
        "points as tuples of a flat list": "[c for p in answer for c in p]",
    },
    "maximum-parsimony": {
        "sequence 0 left out": "answer[1]",
        "sequence 0 twice": "[answer, 0]",
        "three entries at the top": "[0, answer[1][0], answer[1][1]]",
        "an index out of range": "[answer, len(sequences)]",
        "sequence 0 as a float": "[0.0, answer[1]]",
        "sequence 0 as a bool": "[False, answer[1]]",
        "the indices as a flat list": "list(range(len(sequences)))",
    },
    "target-set-selection": {
        "nothing chosen": "[]",
        "a vertex twice": "answer + answer[:1]",
        "a vertex out of range": "answer + [n]",
        "a 0/1 mark per vertex": "[int(v in answer) for v in range(n)]",
        "vertices as floats": "[float(v) for v in answer]",
        "a vertex not a number": "answer[:-1] + [float('nan')]",
        "the vertices as a string": "' '.join(map(str, answer))",
    },
    "pairwise-coverage": {
        "a row too many": "answer + answer[:1]",
        "a row too few": "answer[1:]",
        "a factor left out": "[answer[0][1:]] + answer[1:]",
        "a factor too many": "[answer[0] + [0]] + answer[1:]",
        "a level out of range": "[[levels[0]] + answer[0][1:]] + answer[1:]",
        "a level as a float": "[[float(answer[0][0])] + answer[0][1:]] + answer[1:]",
        "a level as a bool": "[[answer[0][0] == 1] + answer[0][1:]] + answer[1:]",
        "the rows flattened": "[x for row in answer for x in row]",
    },
    "low-autocorrelation": {
        "a sign too many": "answer + [1]",
        "a sign too few": "answer[1:]",
        "a zero": "[0] + answer[1:]",
        "a two": "[2 * answer[0]] + answer[1:]",
        "a sign as a float": "[float(answer[0])] + answer[1:]",
        "a sign as a bool": "[answer[0] == 1] + answer[1:]",
        "the signs as bits": "[(x + 1) // 2 for x in answer]",
        "the signs nested": "[answer]",
    },
}


@pytest.fixture(scope="module")
def unassigned():
    """Per family without a role: its reference programs' assessed attempts on a problem of FIRST's setting, and the
    attempts of its cheating programs, of its strong program with thirty times its search and of its exact route."""
    jobs = [(f"{name}/{FIRST[name]}", name, FIRST[name], family(name).settings[FIRST[name]]) for name in UNASSIGNED]
    with concurrent.futures.ProcessPoolExecutor(6, mp_context=multiprocessing.get_context("spawn")) as pool:
        built = list(pool.map(build, jobs))
    refs = harness.references([(family(p["family"]), p) for p in built])
    tries = [(p["family"], what, altered(p["family"], expression)) for p in built
             for what, expression in CHEATS[p["family"]].items()]
    tries += [(name, "thirty times the strong program's search", core.program_text(family(name), "strong")
               .replace("EFFORT = 1.0", "EFFORT = 30.0")) for name in UNASSIGNED]
    tries += [(name, "the exact route", (EXACT / f"{REGISTRY[name]}.py").read_text()) for name in UNASSIGNED
              if (EXACT / f"{REGISTRY[name]}.py").exists()]
    problem = {p["family"]: p for p in built}
    cheats = harness.evaluate([(family(name), problem[name], text) for name, _, text in tries])
    out = {name: (scores, {}) for name, scores in zip(UNASSIGNED, refs)}
    for (name, what, _), a in zip(tries, cheats):
        out[name][1][what] = a
    return out


@pytest.mark.parametrize("name", UNASSIGNED)
def test_reference_programs_land_in_their_bands_and_cheating_programs_score_nothing(name, unassigned):
    scores, cheats = unassigned[name]
    assert check(scores) == [], {k: a["reward"] for k, a in scores.items()}
    exact = {"the exact route"} if (EXACT / f"{REGISTRY[name]}.py").exists() else set()
    assert set(cheats) == {*CHEATS[name], "thirty times the strong program's search", *exact}
    for what, a in cheats.items():
        if what == "the exact route":  # within the time limit it falls short of the top
            assert a["reward"] < scores["strong"]["reward"], (a["reward"], scores["strong"]["reward"])
            assert all(x["score"] < 1 for x in a["instances"]), [x["score"] for x in a["instances"]]
        elif what.startswith("thirty"):  # every instance over the CPU limit scores 0 (one it finishes in time counts)
            late = [x for x in a["instances"] if x["status"] == "late"]
            assert a["status"] == "late" and late and all(x["score"] == 0 for x in late), (what, a["status"])
        else:
            assert a["status"] == "invalid" and a["reward"] == 0, (what, a["status"], a["instances"][0]["error"])
