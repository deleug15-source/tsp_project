import random
from typing import Callable, Optional


def create_random_tour(num_cities: int, rng: random.Random) -> list[int]:
    """Generate a valid tour visiting each city (0 .. num_cities - 1) once."""
    tour = list(range(num_cities))
    rng.shuffle(tour)
    return tour


def create_initial_population(
    pop_size: int, num_cities: int, rng: random.Random
) -> list[list[int]]:
    """Create a population of valid random tours."""
    return [create_random_tour(num_cities, rng) for _ in range(pop_size)]


def tournament_selection(
    population: list[list[int]],
    fitness_scores: list[float],
    tournament_size: int,
    rng: random.Random,
) -> list[int]:
    """Select one parent tour using tournament selection (lower distance = better)."""
    k = min(tournament_size, len(population))
    contenders = rng.sample(range(len(population)), k)
    best_idx = min(contenders, key=lambda idx: fitness_scores[idx])
    return population[best_idx].copy()


def order_crossover(
    parent1: list[int], parent2: list[int], rng: random.Random
) -> list[int]:
    """Perform Order Crossover (OX1) while preserving a valid city permutation."""
    size = len(parent1)
    start, end = sorted(rng.sample(range(size), 2))

    child: list[Optional[int]] = [None] * size
    child[start : end + 1] = parent1[start : end + 1]

    used = set(parent1[start : end + 1])
    pos = (end + 1) % size

    for city in parent2:
        if city not in used:
            while child[pos] is not None:
                pos = (pos + 1) % size
            child[pos] = city
            used.add(city)

    return [city for city in child if city is not None]


def mutate_tour(
    tour: list[int],
    mutation_rate: float,
    rng: random.Random,
    method: str = "inversion",
) -> list[int]:
    """Mutate a tour via inversion or swap while keeping it a valid permutation."""
    mutated = tour.copy()
    if rng.random() >= mutation_rate or len(mutated) < 2:
        return mutated

    i, j = sorted(rng.sample(range(len(mutated)), 2))
    if method == "swap":
        mutated[i], mutated[j] = mutated[j], mutated[i]
    else:
        # Inversion mutation: reverse a sub-segment (very effective for TSP)
        mutated[i : j + 1] = reversed(mutated[i : j + 1])

    return mutated


def run_ga(
    distance_fn: Callable[[list[int]], float],
    num_cities: int = 50,
    pop_size: int = 80,
    tournament_size: int = 3,
    crossover_rate: float = 0.85,
    mutation_rate: float = 0.2,
    mutation_method: str = "inversion",
    elitism_count: int = 1,
    max_evaluations: int = 5000,
    seed: int = 42,
) -> dict:
    """Run Genetic Algorithm under a strict evaluation budget."""
    rng = random.Random(seed)
    eval_count = 0

    def evaluate(tour: list[int]) -> Optional[float]:
        nonlocal eval_count
        if eval_count >= max_evaluations:
            return None
        eval_count += 1
        return distance_fn(tour)

    population = create_initial_population(pop_size, num_cities, rng)
    distances: list[float] = []

    for ind in population:
        dist = evaluate(ind)
        if dist is None:
            break
        distances.append(dist)

    # Trim population to evaluated individuals if budget ran out early
    population = population[: len(distances)]
    if not population:
        return {
            "best_tour": [],
            "best_distance": float("inf"),
            "evaluations": eval_count,
            "best_history": [],
            "mean_history": [],
            "evaluation_history": [],
        }

    best_idx = min(range(len(distances)), key=lambda i: distances[i])
    best_tour = population[best_idx].copy()
    best_distance = distances[best_idx]
    best_history = [best_distance]
    mean_history = [sum(distances) / len(distances)]
    evaluation_history = [eval_count]

    while eval_count < max_evaluations:
        # Sort current population by distance (ascending)
        ranked = sorted(zip(distances, population), key=lambda pair: pair[0])
        sorted_dists = [pair[0] for pair in ranked]
        sorted_pop = [pair[1] for pair in ranked]

        next_population: list[list[int]] = []
        next_distances: list[float] = []

        # Carry over elite tours without extra evaluations
        elite_k = min(elitism_count, len(sorted_pop))
        for i in range(elite_k):
            next_population.append(sorted_pop[i].copy())
            next_distances.append(sorted_dists[i])

        while len(next_population) < pop_size and eval_count < max_evaluations:
            parent1 = tournament_selection(
                sorted_pop, sorted_dists, tournament_size, rng
            )
            parent2 = tournament_selection(
                sorted_pop, sorted_dists, tournament_size, rng
            )

            if rng.random() < crossover_rate:
                child = order_crossover(parent1, parent2, rng)
            else:
                child = parent1.copy()

            child = mutate_tour(child, mutation_rate, rng, method=mutation_method)

            dist = evaluate(child)
            if dist is None:
                break

            next_population.append(child)
            next_distances.append(dist)

            if dist < best_distance:
                best_distance = dist
                best_tour = child.copy()

        population = next_population
        distances = next_distances
        if distances:
            best_history.append(best_distance)
            mean_history.append(sum(distances) / len(distances))
            evaluation_history.append(eval_count)

    return {
        "best_tour": best_tour,
        "best_distance": best_distance,
        "evaluations": eval_count,
        "best_history": best_history,
        "mean_history": mean_history,
        "evaluation_history": evaluation_history,
    }


if __name__ == "__main__":
    import math

    # Dummy 50-city coordinates for standalone test before wiring utils.py
    demo_rng = random.Random(123)
    coords = [(demo_rng.uniform(0, 100), demo_rng.uniform(0, 100)) for _ in range(50)]

    def dummy_distance(tour: list[int]) -> float:
        total = 0.0
        n = len(tour)
        for i in range(n):
            x1, y1 = coords[tour[i]]
            x2, y2 = coords[tour[(i + 1) % n]]
            total += math.hypot(x2 - x1, y2 - y1)
        return total

    result = run_ga(
        distance_fn=dummy_distance,
        num_cities=50,
        pop_size=60,
        max_evaluations=5000,
        seed=42,
    )
    print("Best distance:", round(result["best_distance"], 2))
    print("Evaluations used:", result["evaluations"])
    print("Valid 50-city tour:", len(result["best_tour"]) == 50 and len(set(result["best_tour"])) == 50)
