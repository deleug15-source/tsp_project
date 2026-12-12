# 50-City Symmetric Euclidean Traveling Salesman Problem (TSP)

Group project solving the 50-city Symmetric Euclidean Traveling Salesman Problem using **Simulated Annealing (SA)** and a **Genetic Algorithm (GA)**, benchmarked against **Random** and **Nearest-Neighbor (NN)** baselines.

## Repository Structure

```text
├── data/                         # 50-city (x, y) coordinate dataset
├── results/member4/              # Experiment outputs and comparison figures
├── src/                          # Core utilities, baselines, SA, and GA modules
├── tests/                        # Unit tests for foundation and solvers
├── compare_results.py            # Statistical comparison across algorithms
├── latihan_GA.py                 # Genetic Algorithm runner script
├── requirements.txt              # Python package dependencies
├── run_experiments.py            # Multi-run experiment runner
├── run_simulated_annealing.py    # Simulated Annealing runner script
└── visualize_results.py          # Route and convergence plotting script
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
   python run_simulated_annealing.py
   python latihan_GA.py
   python run_experiments.py
   python compare_results.py
   python visualize_results.py
   ```
