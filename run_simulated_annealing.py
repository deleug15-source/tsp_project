import numpy as np
import pandas as pd
from pathlib import Path

from src.utils import load_cities, build_distance_matrix, format_tour_for_display
from src.baselines import nearest_neighbor_baseline
from src.simulated_annealing import simulated_annealing, alpha_for_budget

T0 = 30.0
TUNE_SEEDS = range(100, 105)          
TUNE_BUDGET, FINAL_BUDGET = 5000, 20000
FINAL_T_END = None                    

Path("results").mkdir(exist_ok=True)
dm = build_distance_matrix(load_cities())
_, nn_dist = nearest_neighbor_baseline(dm, start_index=0)

# E1: two cooling-rate settings (only T_end/alpha changes) 
rows = []
for t_end in (0.1, 1.0):
    ds = [simulated_annealing(dm, random_seed=s, budget=TUNE_BUDGET, t0=T0,
                              t_end=t_end, track_history=False)[1] for s in TUNE_SEEDS]
    rows.append(dict(t0=T0, t_end=t_end, alpha=alpha_for_budget(T0, t_end, TUNE_BUDGET),
                     mean=np.mean(ds), std=np.std(ds, ddof=1), best=np.min(ds)))
tuning = pd.DataFrame(rows)
tuning.to_csv("results/sa_tuning.csv", index=False)
print(tuning.round(4).to_string(index=False))

t_end = FINAL_T_END or float(tuning.loc[tuning["mean"].idxmin(), "t_end"])
print("\nFinal T_end =", t_end)

# E2: 30 final runs 
out, curves = [], []
for s in range(30):
    tour, d, hist, rt = simulated_annealing(dm, random_seed=s, budget=FINAL_BUDGET,
                                            t0=T0, t_end=t_end)
    out.append(dict(seed=s, best_distance=d, runtime=rt, evaluations=int(hist["evaluations"][-1]),
                    improvement_pct=(nn_dist - d) / nn_dist * 100,
                    best_tour=" ".join(map(str, format_tour_for_display(tour)))))
    curves.append(hist["best_distance"])
final = pd.DataFrame(out)
final.to_csv("results/sa_final_results.csv", index=False)
np.save("results/sa_convergence.npy", np.array(curves))

d = final["best_distance"]
print(f"\nBest {d.min():.2f} | Mean {d.mean():.2f} | Median {d.median():.2f} | "
      f"Std {d.std(ddof=1):.2f} | Runtime {final['runtime'].mean():.2f}s | "
      f"Evals {final['evaluations'].iloc[0]} | Improvement vs NN {final['improvement_pct'].mean():.2f}%")
