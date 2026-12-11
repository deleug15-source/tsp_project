import numpy as np
import pytest
from src.utils import load_cities, build_distance_matrix, validate_tour, calculate_tour_distance
from src.simulated_annealing import (simulated_annealing, reverse_segment, alpha_for_budget,
                                     pick_example_worsening_move, rotate_to_city1)


@pytest.fixture(scope="module")
def dm():
    return build_distance_matrix(load_cities("data/tsp50_cities.csv"))


@pytest.fixture(scope="module")
def run(dm):
    return simulated_annealing(dm, random_seed=0, budget=3000)


def test_reversal_keeps_valid_permutation():
    t = np.random.default_rng(1).permutation(50)
    for i, j in [(0, 49), (3, 10), (20, 21)]:
        assert validate_tour(list(reverse_segment(t, i, j)))


def test_returns_four_items_with_valid_tour(run, dm):
    tour, dist, hist, rt = run
    assert validate_tour(tour)
    assert np.isclose(dist, calculate_tour_distance(tour, dm))
    assert rt > 0 and isinstance(hist, dict)


def test_budget_exact_and_initial_counted(run):
    _, _, hist, _ = run
    assert hist["evaluations"][0] == 1 and hist["evaluations"][-1] == 3000
    assert len(hist["evaluations"]) == 3000


def test_best_monotone_and_below_current(run):
    h = run[2]
    assert np.all(np.diff(h["best_distance"]) <= 1e-12)
    assert np.all(h["best_distance"] <= h["current_distance"] + 1e-9)


def test_temperature_positive_decreasing(run):
    T = run[2]["temperature"]
    assert np.all(T > 0) and np.all(np.diff(T) < 0)


def test_same_seed_reproducible(dm):
    a = simulated_annealing(dm, random_seed=5, budget=1000)
    b = simulated_annealing(dm, random_seed=5, budget=1000)

    assert a[0] == b[0]
    assert a[1] == b[1]
    assert np.array_equal(a[2]["best_distance"], b[2]["best_distance"])


def test_worsening_moves_follow_rule(run, dm):
    moves = run[2]["worsening_moves"]
    assert len(moves) > 0
    for m in moves:
        assert m["delta"] > 0 and m["random_draw"] < m["acceptance_probability"]
        assert np.isclose(m["acceptance_probability"], np.exp(-m["delta"] / m["temperature"]))
        assert np.isclose(m["candidate_distance"], calculate_tour_distance(m["tour_after"], dm))
    assert pick_example_worsening_move(run[2]) in moves


def test_alpha_and_invalid_params(dm):
    assert np.isclose(50 * alpha_for_budget(50, 0.1, 20000) ** 19999, 0.1)
    with pytest.raises(ValueError):
        simulated_annealing(dm, random_seed=0, budget=100, t0=0)


def test_rotate_to_city1(run):
    r = rotate_to_city1(run[0])
    assert r[0] == 0
    assert validate_tour(r)

def test_invalid_budget(dm):
    with pytest.raises(ValueError):
        simulated_annealing(dm, budget=1)
      
@pytest.mark.parametrize("bad_budget", [1, 0, -5])
def test_invalid_budget(dm, bad_budget):
    with pytest.raises(ValueError):
        simulated_annealing(dm, random_seed=0, budget=bad_budget)

def test_minimun_valid_budget_is_two(dm):
    tour, dist, hist, rt = simulation_annealing(dm, random_seed=0, budget=2)
    assert validate_tour(tour) and hist["evaluations"][-1] == 2
