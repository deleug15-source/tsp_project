# 50-City Symmetric Euclidean Traveling Salesman Problem (TSP)

Group project solving the 50-city Symmetric Euclidean Traveling Salesman Problem using **Simulated Annealing (SA)** and a **Genetic Algorithm (GA)**, benchmarked against **Random** and **Nearest-Neighbor (NN)** baselines.

## Repository Structure

```text
├── data/
│   └── tsp50_cities.csv          # 50-city (x, y) coordinate dataset
├── src/
│   ├── utils.py                  # Shared data loader, distance matrix, validator & tour cost
│   ├── baselines.py              # Random Tour and Nearest-Neighbor baseline solvers
│   ├── simulated_annealing.py    # Simulated Annealing (SA) metaheuristic solver
│   ├── genetic_algorithm.py      # Genetic Algorithm (GA) metaheuristic solver
│   └── evaluate.py               # Multi-run benchmarking and visualization script
├── tests/
│   └── test_foundation.py        # Unit tests for dataset, distance matrix & tour validation
├── README.md                     # Project overview and setup instructions
└── contribution_log.md           # Team member roles and task breakdown
```

## Setup & Installation

Make sure Python 3.9+ is installed, then install the required dependencies:

```bash
pip install numpy matplotlib pytest
```

## How to Run

1. **Run automated unit tests (6 tests):**
   ```bash
   python -m pytest -v
   ```

2. **Run baseline benchmarks (Random & Nearest-Neighbor):**
   ```bash
   python -m src.baselines
   ```
   Random Baseline (seed=42):2562.5745 km
   Nearest-Neighbor Baseline (Start City 1):865.5696 km

3. **Run individual metaheuristics or full multi-run evaluation:**
   ```bash
   python -m src.simulated_annealing
   python -m src.genetic_algorithm
   python -m src.evaluate
   ```
