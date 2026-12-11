import math
import time
from pathlib import Path

import numpy as np

from src.utils import (
    load_cities,
    build_distance_matrix,
    validate_tour,
    calculate_tour_distance,
)


def alpha_for_budget(t0, t_end, budget):
    """Geometric cooling factor so that T goes t0 -> t_end exactly over the budget."""
    if not (t0 > 0 and t_end > 0 and t_end <= t0):
        raise ValueError("Need t0 >= t_end > 0")
    return (t_end / t0) ** (1.0 / max(budget - 1, 1))


def reverse_segment(tour, i, j):
    """Return a NEW tour with tour[i..j] reversed (2-opt move; always valid)."""
    new = tour.copy()
    new[i:j + 1] = new[i:j + 1][::-1]
    return new


def simulated_annealing(dist_matrix, random_seed=0, budget=20000,
                        t0=30.0, t_end=0.5, alpha=None, track_history=True):
  
    n = dist_matrix.shape[0]
    if int(budget) != budget or budget < 2:
        raise ValueError("budget must be an integer >= 20""(1 evaluation for the initial tour + at least 1 candidate)")
    if alpha is None:
        alpha = alpha_for_budget(t0, t_end, budget)
    if not (t0 > 0 and 0 < alpha <= 1):
        raise ValueError("t0 must be > 0 and 0 < alpha <= 1")

    start = time.perf_counter()
    rng = np.random.default_rng(random_seed)

    current = rng.permutation(n)
    current_d = calculate_tour_distance(current, dist_matrix)
    evals = 1                                        # initial tour is counted
    best, best_d = current.copy(), current_d
    T = t0

    eval = np.zeros(budget, dtype=np.int64)
    h_cur = np.zeros(budget)
    h_best = np.zeros(budget)
    h_T = np.zeros(budget)
    eval[0], h_cur[0], h_best[0], h_T[0] = 1, current_d, best_d, T
    worsening = []

    while evals < budget:                            # never exceeds the budget
        T *= alpha
        i, j = np.sort(rng.choice(n, size=2, replace=False))
        cand = reverse_segment(current, i, j)
        cand_d = calculate_tour_distance(cand, dist_matrix)
        evals += 1

        delta = cand_d - current_d
        if delta <= 0:
            accept = True
        else:
            p = math.exp(-delta / T)                 
            u = rng.random()
            accept = u < p
            if accept:
                worsening.append({
                    "evaluation": evals, "reverse_i": int(i), "reverse_j": int(j),
                    "current_distance": current_d, "candidate_distance": cand_d,
                    "delta": delta, "temperature": T,
                    "acceptance_probability": p, "random_draw": u,
                    "tour_before": [int(c) for c in current],
                    "tour_after": [int(c) for c in cand],
                })
        if accept:
            current, current_d = cand, cand_d
            if current_d < best_d:
                best, best_d = current.copy(), current_d

        k = evals - 1
        eval[k], h_cur[k], h_best[k], h_T[k] = evals, current_d, best_d, T

    runtime = time.perf_counter() - start
    history = {
        "evaluations": eval, "current_distance": h_cur,
        "best_distance": h_best, "temperature": h_T,
        "worsening_moves": worsening,
        "params": {"random_seed": random_seed, "budget": budget,
                   "t0": t0, "t_end": t_end, "alpha": alpha,
                   "neighbourhood": "segment reversal (2-opt)"},
    }
    if not track_history:                            # drop big arrays if not needed
        for key in ("evaluations", "current_distance", "best_distance", "temperature"):
            history[key] = None
    return [int(c) for c in best], float(best_d), history, runtime


def pick_example_worsening_move(history):
    """Accepted worsening move with the lowest acceptance probability."""
    moves = history["worsening_moves"]
    return min(moves, key=lambda m: m["acceptance_probability"]) if moves else None


def rotate_to_city1(tour):
    """Rotate tour to start at City 1 (index 0); distance is unchanged."""
    k = list(tour).index(0)
    return list(tour[k:]) + list(tour[:k])


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    df = load_cities(str(root / "data" / "tsp50_cities.csv"))
    dm = build_distance_matrix(df)
    tour, dist, hist, rt = simulated_annealing(dm, random_seed=0, budget=5000)
    assert validate_tour(tour), "SA returned an invalid tour!"
    print(f"Best distance: {dist:.2f} km | evaluations: {hist['evaluations'][-1]} | runtime: {rt:.2f}s")
    print("Route from City 1:", [c + 1 for c in rotate_to_city1(tour)])
