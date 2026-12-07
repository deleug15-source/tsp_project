import numpy as np
import pandas as pd


def load_cities(filepath: str = "data/tsp50_cities.csv") -> pd.DataFrame:
    """Load the 50-city dataset from CSV."""
    df = pd.read_csv(filepath)
    # Strip any accidental whitespace from column names or city names
    df.columns = df.columns.str.strip()
    df["city_name"] = df["city_name"].str.strip()
    return df


def build_distance_matrix(df: pd.DataFrame) -> np.ndarray:
    """Construct a 50x50 symmetric Euclidean distance matrix (float64)."""
    coords = df[["x_km", "y_km"]].to_numpy(dtype=np.float64)
    diff = coords[:, np.newaxis, :] - coords[np.newaxis, :, :]
    dist_matrix = np.sqrt(np.sum(diff ** 2, axis=-1))
    return dist_matrix


def validate_tour(tour, num_cities: int = 50) -> bool:
    """Verify that a tour visits every city (0 to num_cities-1) exactly once."""
    if len(tour) != num_cities:
        return False
    return set(tour) == set(range(num_cities))


def calculate_tour_distance(tour, dist_matrix: np.ndarray) -> float:
    """Calculate total tour distance including the closing return leg."""
    total = 0.0
    n = len(tour)
    for i in range(n):
        total += dist_matrix[tour[i], tour[(i + 1) % n]]
    return float(total)


def rotate_to_start(tour, start_index: int = 0) -> list:
    """Rotate a valid tour so it begins at start_index (0 = City 1)."""
    tour_list = list(tour)
    idx = tour_list.index(start_index)
    return tour_list[idx:] + tour_list[:idx]


def format_tour_for_display(tour) -> list:
    """Rotate tour to City 1 and convert from 0-indexed to 1-indexed city IDs."""
    rotated = rotate_to_start(tour, start_index=0)
    return [int(city) + 1 for city in rotated]