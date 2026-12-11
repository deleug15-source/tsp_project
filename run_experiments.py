
# Member 4: Experimentation and Visualization
# TMI3093 Group Project - 50-City TSP

from time import perf_counter
import math
import pandas as pd
from pathlib import Path
import numpy as np
import json

from src.utils import (
    load_cities,
    build_distance_matrix,
    validate_tour,
    calculate_tour_distance,
    format_tour_for_display
)
from src.baselines import (
    random_tour_baseline,
    nearest_neighbor_baseline
)
from src.simulated_annealing import simulated_annealing
from src.genetic_algorithm import run_ga
import sys

# Experiment settings
TUNING_SEEDS = list(range(100, 105))
FINAL_SEEDS = list(range(30))

TUNING_BUDGET = 5000
FINAL_BUDGET = 20000


# Calculate percentage improvement over nearest neighbor
def calculate_improvement(nn_distance, best_distance):
    return (nn_distance - best_distance) / nn_distance * 100


# Execute a single SA experiment
def run_sa(dm, nn_distance, seed, budget, t_end):

    start_time = perf_counter()

    tour, distance, history, _ = simulated_annealing(
        dm,
        random_seed=seed,
        budget=budget,
        t0=30.0,
        t_end=t_end,
        track_history=True
    )

    runtime = perf_counter() - start_time

    evaluations = int(history["evaluations"][-1])

    # Validate the experimental results
    if not validate_tour(tour):
        raise ValueError("SA returned an invalid tour.")

    if evaluations != budget:
        raise ValueError("Incorrect evaluation count.")

    if not math.isclose(
        distance, calculate_tour_distance(tour, dm)
    ):
        raise ValueError("Incorrect tour distance.")

    result = {
        "algorithm": "SA",
        "seed": seed,
        "best_distance": distance,
        "runtime": runtime,
        "evaluations": evaluations,
        "improvement_pct": calculate_improvement(
            nn_distance, distance
        ),
        "best_tour": format_tour_for_display(tour)
    }

    return result, history


# Execute 30 final GA experiments
def run_final_ga(dm, nn_distance, selected_mutation_rate):

    print("\n" + "=" * 60)
    print("GA FINAL EXPERIMENTS")
    print("=" * 60)

    results_dir = Path("results/member4")
    results_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    best_histories = []
    mean_histories = []
    evaluation_histories = []

    for seed in FINAL_SEEDS:

        result, history = run_ga_experiment(
            dm,
            nn_distance,
            seed=seed,
            budget=FINAL_BUDGET,
            mutation_rate=selected_mutation_rate
        )

        rows.append(result)

        # Record GA search behavior
        best_histories.append(history["best_history"])
        mean_histories.append(history["mean_history"])
        evaluation_histories.append(
            history["evaluation_history"]
        )

        print(
            f"Run {seed + 1:02d}/30 | "
            f"Seed: {seed:02d} | "
            f"Distance: {result['best_distance']:.4f} km | "
            f"Evaluations: {result['evaluations']} | "
            f"Runtime: {result['runtime']:.4f}s"
        )

    # Save all individual run results
    final_df = pd.DataFrame(rows)

    final_df.to_csv(
        results_dir / "ga_final_runs.csv",
        index=False
    )

    # Save search histories for visualization
    np.savez_compressed(
        results_dir / "ga_histories.npz",
        seeds=np.array(FINAL_SEEDS),
        evaluations=np.array(evaluation_histories),
        best_distance=np.array(best_histories),
        mean_distance=np.array(mean_histories)
    )

    # Calculate required summary statistics
    summary = {
        "algorithm": "GA",
        "runs": len(final_df),
        "best_distance": final_df["best_distance"].min(),
        "mean_distance": final_df["best_distance"].mean(),
        "median_distance": final_df["best_distance"].median(),
        "std_distance": final_df["best_distance"].std(ddof=1),
        "mean_runtime": final_df["runtime"].mean(),
        "evaluations_per_run": FINAL_BUDGET,
        "total_evaluations": final_df["evaluations"].sum(),
        "mean_improvement_pct": final_df[
            "improvement_pct"
        ].mean(),
        "best_improvement_pct": final_df[
            "improvement_pct"
        ].max()
    }

    summary_df = pd.DataFrame([summary])

    summary_df.to_csv(
        results_dir / "ga_final_summary.csv",
        index=False
    )

    # Identify the shortest route across all runs
    best_run = final_df.loc[
        final_df["best_distance"].idxmin()
    ]

    best_run.to_frame().T.to_csv(
        results_dir / "ga_best_tour.csv",
        index=False
    )

    # Display the final summary
    print("\n" + "=" * 60)
    print("GA FINAL RESULTS SUMMARY")
    print("=" * 60)

    print(f"Total runs: {summary['runs']}")
    print(f"Best seed: {best_run['seed']}")
    print(f"Mutation rate: {selected_mutation_rate}")
    print(f"Best distance: {summary['best_distance']:.4f} km")
    print(f"Mean distance: {summary['mean_distance']:.4f} km")
    print(f"Median distance: {summary['median_distance']:.4f} km")
    print(f"Standard deviation: {summary['std_distance']:.4f} km")
    print(f"Mean runtime: {summary['mean_runtime']:.4f} seconds")
    print(f"Evaluations per run: {FINAL_BUDGET}")
    print(f"Total evaluations: {summary['total_evaluations']}")
    print(f"Mean improvement: {summary['mean_improvement_pct']:.2f}%")
    print(f"Best improvement: {summary['best_improvement_pct']:.2f}%")

    print("\nBest-found route (City IDs):")
    print(best_run["best_tour"])

    print("\nAll GA final experiment results saved successfully.")

    return final_df

# Main program

# SA parameter tuning
def tune_sa(dm, nn_distance):

    print("\n" + "=" * 60)
    print("SA PARAMETER TUNING")
    print("=" * 60)

    results_dir = Path("results/member4")
    results_dir.mkdir(parents=True, exist_ok=True)

    rows = []

    # Two cooling configurations
    for t_end in [0.1, 1.0]:

        print(f"\nTesting final temperature: {t_end}")

        for seed in TUNING_SEEDS:

            result, history = run_sa(
                dm,
                nn_distance,
                seed=seed,
                budget=TUNING_BUDGET,
                t_end=t_end
            )

            result["t0"] = 30.0
            result["t_end"] = t_end
            result["alpha"] = history["params"]["alpha"]

            rows.append(result)

            print(
                f"Seed {seed} | "
                f"Distance: {result['best_distance']:.4f} km | "
                f"Evaluations: {result['evaluations']}"
            )

    # Store individual experimental results
    tuning_df = pd.DataFrame(rows)

    tuning_df.to_csv(
        results_dir / "sa_tuning_runs.csv",
        index=False
    )

    # Calculate summary statistics
    summary = tuning_df.groupby(
        ["t0", "t_end", "alpha"],
        as_index=False
    ).agg(
        runs=("seed", "count"),
        best_distance=("best_distance", "min"),
        mean_distance=("best_distance", "mean"),
        median_distance=("best_distance", "median"),
        std_distance=("best_distance", "std"),
        mean_runtime=("runtime", "mean"),
        mean_improvement_pct=("improvement_pct", "mean")
    )

    summary.to_csv(
        results_dir / "sa_tuning_summary.csv",
        index=False
    )

    # Select configuration with lowest mean distance
    selected = summary.loc[
        summary["mean_distance"].idxmin()
    ]

    selected_t_end = float(selected["t_end"])

    print("\nSA Tuning Summary:")
    print(summary.round(4).to_string(index=False))

    print("\nSelected SA configuration:")
    print(f"Initial temperature: {selected['t0']}")
    print(f"Final temperature: {selected_t_end}")
    print(f"Tuning cooling rate: {selected['alpha']:.8f}")
    print(f"Mean distance: {selected['mean_distance']:.4f} km")

    print("\nSA tuning results saved successfully.")

    return selected_t_end


# Execute 30 final SA experiments
def run_final_sa(dm, nn_distance, selected_t_end):

    print("\n" + "=" * 60)
    print("SA FINAL EXPERIMENTS")
    print("=" * 60)

    results_dir = Path("results/member4")
    results_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    best_histories = []
    current_histories = []
    temperature_histories = []

    for seed in FINAL_SEEDS:

        result, history = run_sa(
            dm,
            nn_distance,
            seed=seed,
            budget=FINAL_BUDGET,
            t_end=selected_t_end
        )

        result["t0"] = 30.0
        result["t_end"] = selected_t_end
        result["alpha"] = history["params"]["alpha"]

        rows.append(result)

        # Store search behavior for visualization
        best_histories.append(history["best_distance"])
        current_histories.append(history["current_distance"])
        temperature_histories.append(history["temperature"])

        # Save an accepted worsening move from seed 0
        if seed == 0 and history["worsening_moves"]:

            example = min(
                history["worsening_moves"],
                key=lambda move: move["acceptance_probability"]
            ).copy()

            example["seed"] = seed

            # Convert internal indices to actual city IDs
            example["tour_before"] = [
                city + 1 for city in example["tour_before"]
            ]
            example["tour_after"] = [
                city + 1 for city in example["tour_after"]
            ]

            with open(
                results_dir / "sa_worsening_example.json",
                "w"
            ) as file:
                json.dump(example, file, indent=4)

        print(
            f"Run {seed + 1:02d}/30 | "
            f"Seed: {seed:02d} | "
            f"Distance: {result['best_distance']:.4f} km | "
            f"Evaluations: {result['evaluations']} | "
            f"Runtime: {result['runtime']:.4f}s"
        )

    # Save individual run results
    final_df = pd.DataFrame(rows)

    final_df.to_csv(
        results_dir / "sa_final_runs.csv",
        index=False
    )

    # Save convergence and search histories
    np.savez_compressed(
        results_dir / "sa_histories.npz",
        seeds=np.array(FINAL_SEEDS),
        evaluations=np.arange(1, FINAL_BUDGET + 1),
        best_distance=np.array(best_histories),
        current_distance=np.array(current_histories),
        temperature=np.array(temperature_histories)
    )

    # Calculate required summary statistics
    summary = {
        "algorithm": "SA",
        "runs": len(final_df),
        "best_distance": final_df["best_distance"].min(),
        "mean_distance": final_df["best_distance"].mean(),
        "median_distance": final_df["best_distance"].median(),
        "std_distance": final_df["best_distance"].std(ddof=1),
        "mean_runtime": final_df["runtime"].mean(),
        "evaluations_per_run": FINAL_BUDGET,
        "total_evaluations": final_df["evaluations"].sum(),
        "mean_improvement_pct": final_df[
            "improvement_pct"
        ].mean(),
        "best_improvement_pct": final_df[
            "improvement_pct"
        ].max()
    }

    summary_df = pd.DataFrame([summary])

    summary_df.to_csv(
        results_dir / "sa_final_summary.csv",
        index=False
    )

    # Identify and save the best-found route
    best_run = final_df.loc[
        final_df["best_distance"].idxmin()
    ]

    best_run.to_frame().T.to_csv(
        results_dir / "sa_best_tour.csv",
        index=False
    )

    print("\n" + "=" * 60)
    print("SA FINAL RESULTS SUMMARY")
    print("=" * 60)

    print(f"Total runs: {summary['runs']}")
    print(f"Best seed: {best_run['seed']}")
    print(f"Best distance: {summary['best_distance']:.4f} km")
    print(f"Mean distance: {summary['mean_distance']:.4f} km")
    print(f"Median distance: {summary['median_distance']:.4f} km")
    print(f"Standard deviation: {summary['std_distance']:.4f} km")
    print(f"Mean runtime: {summary['mean_runtime']:.4f} seconds")
    print(f"Evaluations per run: {FINAL_BUDGET}")
    print(f"Total evaluations: {summary['total_evaluations']}")
    print(f"Mean improvement: {summary['mean_improvement_pct']:.2f}%")
    print(f"Best improvement: {summary['best_improvement_pct']:.2f}%")

    print("\nBest-found route (City IDs):")
    print(best_run["best_tour"])

    print("\nAll SA final experiment results saved successfully.")

    return final_df


# Execute a single GA experiment
def run_ga_experiment(dm, nn_distance, seed, budget,
                      mutation_rate):

    def distance_fn(tour):
        return calculate_tour_distance(tour, dm)

    start_time = perf_counter()

    ga_result = run_ga(
        distance_fn=distance_fn,
        num_cities=50,
        pop_size=80,
        tournament_size=3,
        crossover_rate=0.85,
        mutation_rate=mutation_rate,
        mutation_method="inversion",
        elitism_count=1,
        max_evaluations=budget,
        seed=seed
    )

    runtime = perf_counter() - start_time

    tour = ga_result["best_tour"]
    distance = ga_result["best_distance"]
    evaluations = ga_result["evaluations"]

    # Verify route validity
    if not validate_tour(tour):
        raise ValueError("GA returned an invalid tour.")

    # Verify evaluation budget
    if evaluations != budget:
        raise ValueError("Incorrect GA evaluation count.")

    # Verify calculated tour distance
    if not math.isclose(
        distance, calculate_tour_distance(tour, dm)
    ):
        raise ValueError("Incorrect GA tour distance.")

    # Verify recorded histories
    best = ga_result["best_history"]
    mean = ga_result["mean_history"]
    counts = ga_result["evaluation_history"]

    if not (len(best) == len(mean) == len(counts)):
        raise ValueError("GA history lengths do not match.")

    if counts[0] != 80 or counts[-1] != budget:
        raise ValueError("Incorrect GA evaluation history.")

    if any(np.diff(counts) <= 0):
        raise ValueError("Invalid evaluation progression.")

    if any(np.diff(best) > 1e-9):
        raise ValueError("Best-so-far distance increased.")

    result = {
        "algorithm": "GA",
        "seed": seed,
        "best_distance": distance,
        "runtime": runtime,
        "evaluations": evaluations,
        "improvement_pct": calculate_improvement(
            nn_distance, distance
        ),
        "population_size": 80,
        "tournament_size": 3,
        "crossover_rate": 0.85,
        "mutation_rate": mutation_rate,
        "mutation_method": "inversion",
        "elitism_count": 1,
        "best_tour": format_tour_for_display(tour)
    }

    return result, ga_result


# GA parameter tuning
def tune_ga(dm, nn_distance):

    print("\n" + "=" * 60)
    print("GA PARAMETER TUNING")
    print("=" * 60)

    results_dir = Path("results/member4")
    results_dir.mkdir(parents=True, exist_ok=True)

    rows = []

    # Investigate two mutation rates
    for mutation_rate in [0.20, 0.40]:

        print(f"\nTesting mutation rate: {mutation_rate}")

        for seed in TUNING_SEEDS:

            result, history = run_ga_experiment(
                dm,
                nn_distance,
                seed=seed,
                budget=TUNING_BUDGET,
                mutation_rate=mutation_rate
            )

            rows.append(result)

            print(
                f"Seed {seed} | "
                f"Distance: {result['best_distance']:.4f} km | "
                f"Evaluations: {result['evaluations']}"
            )

    # Save individual tuning runs
    tuning_df = pd.DataFrame(rows)

    tuning_df.to_csv(
        results_dir / "ga_tuning_runs.csv",
        index=False
    )

    # Calculate summary statistics
    summary = tuning_df.groupby(
        "mutation_rate",
        as_index=False
    ).agg(
        runs=("seed", "count"),
        best_distance=("best_distance", "min"),
        mean_distance=("best_distance", "mean"),
        median_distance=("best_distance", "median"),
        std_distance=("best_distance", "std"),
        mean_runtime=("runtime", "mean"),
        mean_improvement_pct=("improvement_pct", "mean")
    )

    summary.to_csv(
        results_dir / "ga_tuning_summary.csv",
        index=False
    )

    # Select the configuration with the lowest mean distance
    selected = summary.loc[
        summary["mean_distance"].idxmin()
    ]

    selected_mutation_rate = float(
        selected["mutation_rate"]
    )

    print("\nGA Tuning Summary:")
    print(summary.round(4).to_string(index=False))

    print("\nSelected GA configuration:")
    print(f"Population size: 80")
    print(f"Tournament size: 3")
    print(f"Crossover rate: 0.85")
    print(f"Mutation rate: {selected_mutation_rate}")
    print(f"Mutation method: inversion")
    print(f"Elitism count: 1")
    print(f"Mean distance: {selected['mean_distance']:.4f} km")

    print("\nGA tuning results saved successfully.")

    return selected_mutation_rate

def main():

    print("=" * 60)
    print("MEMBER 4: EXPERIMENT RUNNER")
    print("=" * 60)

    cities = load_cities()
    dm = build_distance_matrix(cities)

    _, random_distance = random_tour_baseline(dm, seed=42)
    _, nn_distance = nearest_neighbor_baseline(dm)

    print(f"Total cities: {len(cities)}")
    print(f"Random baseline: {random_distance:.4f} km")
    print(f"Nearest neighbor: {nn_distance:.4f} km")
        # Run GA tuning only when requested
    if "--ga-tuning" in sys.argv:
        tune_ga(dm, nn_distance)
        return

        # Run final GA experiments using selected tuning result
    if "--ga-final" in sys.argv:

        tuning_summary = pd.read_csv(
            "results/member4/ga_tuning_summary.csv"
        )

        selected = tuning_summary.loc[
            tuning_summary["mean_distance"].idxmin()
        ]

        selected_mutation_rate = float(
            selected["mutation_rate"]
        )

        run_final_ga(
            dm, nn_distance, selected_mutation_rate
        )

        return

    # Preliminary integration test
    print("\nRunning SA integration test...")

    result, history = run_sa(
        dm,
        nn_distance,
        seed=100,
        budget=500,
        t_end=0.1
    )

    print(f"Algorithm: {result['algorithm']}")
    print(f"Seed: {result['seed']}")
    print(f"Best distance: {result['best_distance']:.4f} km")
    print(f"Runtime: {result['runtime']:.4f} seconds")
    print(f"Evaluations: {result['evaluations']}")
    print(f"Improvement: {result['improvement_pct']:.2f}%")
    print("Route validation: PASSED")
    print("Evaluation budget: PASSED")
    print("Distance verification: PASSED")

    print("\nSA integration test completed successfully.")

    # Conduct official SA parameter tuning
    selected_t_end = tune_sa(dm, nn_distance)

    # Conduct 30 final SA experiments
    sa_final_results = run_final_sa(
        dm, nn_distance, selected_t_end
    )


if __name__ == "__main__":
    main()
