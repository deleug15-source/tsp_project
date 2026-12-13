import random

from src.genetic_algorithm import (
    create_initial_population,
    create_random_tour,
    mutate_tour,
    order_crossover,
    run_ga,
    tournament_selection,
)
from src.utils import (
    build_distance_matrix,
    calculate_tour_distance,
    load_cities,
    validate_tour,
)


def test_initial_population_valid_tours():
    rng = random.Random(42)
    pop = create_initial_population(pop_size=15, num_cities=50, rng=rng)
    assert len(pop) == 15
    for tour in pop:
        assert validate_tour(tour, num_cities=50)


def test_order_crossover_preserves_permutation():
    rng = random.Random(42)
    p1 = create_random_tour(50, rng)
    p2 = create_random_tour(50, rng)
    for _ in range(20):
        child = order_crossover(p1, p2, rng)
        assert validate_tour(child, num_cities=50)


def test_mutation_preserves_permutation():
    rng = random.Random(42)
    base = create_random_tour(50, rng)
    for method in ("inversion", "swap"):
        mutated = mutate_tour(base, mutation_rate=1.0, rng=rng, method=method)
        assert validate_tour(mutated, num_cities=50)


def test_tournament_selection_returns_valid_tour():
    rng = random.Random(42)
    pop = create_initial_population(10, 50, rng)
    scores = [float(i + 1) for i in range(10)]
    selected = tournament_selection(pop, scores, tournament_size=3, rng=rng)
    assert validate_tour(selected, num_cities=50)


def test_run_ga_histories_and_budget():
    df = load_cities("data/tsp50_cities.csv")
    dist_matrix = build_distance_matrix(df)
    budget = 500

    res = run_ga(
        distance_fn=lambda t: calculate_tour_distance(t, dist_matrix),
        num_cities=len(df),
        max_evaluations=budget,
        seed=42,
    )

    assert validate_tour(res["best_tour"], num_cities=len(df))
    assert 0 < res["evaluations"] <= budget
    assert len(res["best_history"]) == len(res["mean_history"])
    assert len(res["best_history"]) == len(res["evaluation_history"])
    assert res["evaluation_history"][-1] == res["evaluations"]
