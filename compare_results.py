
# Member 4: Combined Statistical Analysis
# TMI3093 Group Project - 50-City TSP

from pathlib import Path
import math
import pandas as pd

from src.utils import load_cities, build_distance_matrix
from src.baselines import nearest_neighbor_baseline


RESULTS_DIR = Path("results/member4")
EXPECTED_SEEDS = list(range(30))
EXPECTED_BUDGET = 20000


# Verify experimental completeness
def validate_results(df, algorithm):

    if len(df) != 30:
        raise ValueError(
            f"{algorithm} must contain exactly 30 runs."
        )

    if sorted(df["seed"].tolist()) != EXPECTED_SEEDS:
        raise ValueError(
            f"{algorithm} contains incorrect seeds."
        )

    if not df["evaluations"].eq(EXPECTED_BUDGET).all():
        raise ValueError(
            f"{algorithm} contains incorrect budgets."
        )

    if not df["best_distance"].map(math.isfinite).all():
        raise ValueError(
            f"{algorithm} contains invalid distances."
        )

    if not df["runtime"].map(math.isfinite).all():
        raise ValueError(
            f"{algorithm} contains invalid runtimes."
        )

    if (df["best_distance"] <= 0).any():
        raise ValueError("Distance must be positive.")

    if (df["runtime"] < 0).any():
        raise ValueError("Runtime cannot be negative.")

    print(f"{algorithm} result validation: PASSED")


# Calculate combined summary statistics
def summarize_results(df, algorithm, nn_distance):

    distances = df["best_distance"]

    improvements = (
        (nn_distance - distances) / nn_distance
    ) * 100

    best_run = df.loc[distances.idxmin()]

    return {
        "algorithm": algorithm,
        "runs": len(df),
        "best_seed": int(best_run["seed"]),
        "best_distance": distances.min(),
        "worst_distance": distances.max(),
        "mean_distance": distances.mean(),
        "median_distance": distances.median(),
        "std_distance": distances.std(ddof=1),
        "mean_runtime": df["runtime"].mean(),
        "evaluations_per_run": EXPECTED_BUDGET,
        "total_evaluations": df["evaluations"].sum(),
        "mean_improvement_pct": improvements.mean(),
        "best_improvement_pct": improvements.max(),
        "runs_better_than_nn": int(
            (distances < nn_distance).sum()
        ),
        "success_rate_pct": (
            (distances < nn_distance).mean() * 100
        )
    }


def main():

    print("=" * 60)
    print("MEMBER 4: COMBINED STATISTICAL ANALYSIS")
    print("=" * 60)

    # Calculate nearest-neighbor baseline
    cities = load_cities()
    dm = build_distance_matrix(cities)
    _, nn_distance = nearest_neighbor_baseline(dm)

    print(f"Nearest neighbor: {nn_distance:.4f} km\n")

    # Load actual experiment results
    sa_df = pd.read_csv(
        RESULTS_DIR / "sa_final_runs.csv"
    )

    ga_df = pd.read_csv(
        RESULTS_DIR / "ga_final_runs.csv"
    )

    # Validate seeds and budgets
    validate_results(sa_df, "SA")
    validate_results(ga_df, "GA")

    # Combine all 60 final runs
    combined_df = pd.concat(
        [sa_df, ga_df],
        ignore_index=True
    )

    combined_df.to_csv(
        RESULTS_DIR / "combined_final_runs.csv",
        index=False
    )

    # Generate combined summary
    sa_summary = summarize_results(
        sa_df, "SA", nn_distance
    )

    ga_summary = summarize_results(
        ga_df, "GA", nn_distance
    )

    summary_df = pd.DataFrame([
        sa_summary,
        ga_summary
    ])

    summary_df.to_csv(
        RESULTS_DIR / "combined_summary.csv",
        index=False
    )

    # Compare results using matching seeds
    paired_df = sa_df[
        ["seed", "best_distance", "runtime"]
    ].merge(
        ga_df[["seed", "best_distance", "runtime"]],
        on="seed",
        suffixes=("_sa", "_ga"),
        validate="one_to_one"
    )

    paired_df["distance_difference"] = (
        paired_df["best_distance_ga"]
        - paired_df["best_distance_sa"]
    )

    paired_df["better_algorithm"] = [
        "SA" if sa < ga else
        "GA" if ga < sa else "Tie"
        for sa, ga in zip(
            paired_df["best_distance_sa"],
            paired_df["best_distance_ga"]
        )
    ]

    paired_df.to_csv(
        RESULTS_DIR / "paired_comparison.csv",
        index=False
    )

    # Calculate performance differences
    distance_reduction = (
        (ga_summary["mean_distance"]
         - sa_summary["mean_distance"])
        / ga_summary["mean_distance"]
    ) * 100

    runtime_reduction = (
        (sa_summary["mean_runtime"]
         - ga_summary["mean_runtime"])
        / sa_summary["mean_runtime"]
    ) * 100

    print("\nCOMBINED RESULTS SUMMARY")
    print("=" * 60)

    print(
        summary_df.set_index("algorithm")
        .T.round(4).to_string()
    )

    print("\nPERFORMANCE COMPARISON")
    print("=" * 60)

    print(
        f"SA mean distance reduction over GA: "
        f"{distance_reduction:.2f}%"
    )

    print(
        f"GA runtime reduction over SA: "
        f"{runtime_reduction:.2f}%"
    )

    print(
        "SA wins:",
        (paired_df["better_algorithm"] == "SA").sum()
    )

    print(
        "GA wins:",
        (paired_df["better_algorithm"] == "GA").sum()
    )

    print(
        "Ties:",
        (paired_df["better_algorithm"] == "Tie").sum()
    )

    print(
        f"Total final runs: {len(combined_df)}"
    )

    print(
        f"Total final evaluations: "
        f"{combined_df['evaluations'].sum()}"
    )

    print("\nCombined analysis saved successfully.")


if __name__ == "__main__":
    main()
