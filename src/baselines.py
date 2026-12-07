import numpy as np
from src.utils import calculate_tour_distance, rotate_to_start


def random_tour_baseline(dist_matrix: np.ndarray, seed: int = 42):
    """Generate a valid random tour using a documented seed."""
    rng = np.random.default_rng(seed)
    num_cities = dist_matrix.shape[0]
    tour = rng.permutation(num_cities).tolist()
    tour = rotate_to_start(tour, start_index=0)
    distance = calculate_tour_distance(tour, dist_matrix)
    return tour, distance


def nearest_neighbor_baseline(dist_matrix: np.ndarray, start_index: int = 0):
    """
    Construct a nearest-neighbor tour starting from City 1 (index 0).
    Equal-distance ties are broken by choosing the smaller city ID.
    """
    num_cities = dist_matrix.shape[0]
    unvisited = set(range(num_cities))
    current = start_index
    tour = [current]
    unvisited.remove(current)

    while unvisited:
        # Tuple (distance, city_index) naturally breaks ties by smaller city_index
        next_city = min(unvisited, key=lambda city: (dist_matrix[current, city], city))
        tour.append(next_city)
        unvisited.remove(next_city)
        current = next_city

    distance = calculate_tour_distance(tour, dist_matrix)
    return tour, distance


if __name__ == "__main__":
    from src.utils import load_cities, build_distance_matrix, format_tour_for_display

    df = load_cities()
    dist_matrix = build_distance_matrix(df)

    rand_tour, rand_dist = random_tour_baseline(dist_matrix, seed=42)
    nn_tour, nn_dist = nearest_neighbor_baseline(dist_matrix, start_index=0)

    print(f"Random Baseline (seed=42): {rand_dist:.4f} km")
    print(f"Nearest Neighbor Baseline: {nn_dist:.4f} km")
    print(f"NN Route (City IDs): {format_tour_for_display(nn_tour)}")