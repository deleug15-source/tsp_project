import numpy as np
import pytest
from src.utils import (
    load_cities,
    build_distance_matrix,
    validate_tour,
    calculate_tour_distance,
)
from src.baselines import random_tour_baseline, nearest_neighbor_baseline


@pytest.fixture(scope="module")
def dataset():
    df = load_cities("data/tsp50_cities.csv")
    dist_matrix = build_distance_matrix(df)
    return df, dist_matrix


def test_dataset_has_50_distinct_cities(dataset):
    df, _ = dataset
    assert len(df) == 50
    assert df["city_id"].nunique() == 50


def test_distance_matrix_symmetry_and_zero_diagonal(dataset):
    _, dist_matrix = dataset
    assert dist_matrix.shape == (50, 50)
    assert np.allclose(dist_matrix, dist_matrix.T)
    assert np.allclose(np.diag(dist_matrix), 0.0)


def test_example_distance_city1_to_city50(dataset):
    _, dist_matrix = dataset
    # City 1 is index 0, City 50 is index 49
    expected = np.sqrt(205)
    assert np.isclose(dist_matrix[0, 49], expected, atol=1e-6)


def test_route_validation_valid_and_invalid():
    valid = list(range(50))
    assert validate_tour(valid) is True

    missing_city = list(range(49))
    assert validate_tour(missing_city) is False

    duplicate_city = list(range(49)) + [0]
    assert validate_tour(duplicate_city) is False


def test_closing_journey_included():
    # Simple 3-city right triangle (3-4-5)
    mini_matrix = np.array([
        [0.0, 3.0, 5.0],
        [3.0, 0.0, 4.0],
        [5.0, 4.0, 0.0],
    ])
    # 0 -> 1 (3) + 1 -> 2 (4) + 2 -> 0 (5) = 12
    assert np.isclose(calculate_tour_distance([0, 1, 2], mini_matrix), 12.0)


def test_baselines_produce_valid_tours(dataset):
    _, dist_matrix = dataset
    rand_tour, rand_dist = random_tour_baseline(dist_matrix, seed=42)
    nn_tour, nn_dist = nearest_neighbor_baseline(dist_matrix, start_index=0)

    assert validate_tour(rand_tour) is True
    assert validate_tour(nn_tour) is True
    assert rand_tour[0] == 0
    assert nn_tour[0] == 0
    assert nn_dist > 0 and rand_dist > 0