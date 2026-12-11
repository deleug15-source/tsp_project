"""Member 4: generate six TSP figures from saved experimental results."""
from pathlib import Path
import ast
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.utils import load_cities, build_distance_matrix, validate_tour, calculate_tour_distance, rotate_to_start
from src.baselines import random_tour_baseline, nearest_neighbor_baseline

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results' / 'member4'
FIGURES = RESULTS / 'figures'
SA, GA, NN = '#2563a6', '#b45309', '#64748b'


def save(fig, name):
    fig.savefig(FIGURES / name, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'Saved: {name}')


def load_results(name):
    df = pd.read_csv(RESULTS / f'{name}_final_runs.csv').sort_values('seed').reset_index(drop=True)
    if not np.array_equal(df.seed, np.arange(30)) or not df.evaluations.eq(20000).all():
        raise ValueError(f'Incorrect seeds or budgets: {name}')
    with np.load(RESULTS / f'{name}_histories.npz') as archive:
        h = {k: archive[k] for k in archive.files}
    order = np.argsort(h['seeds'])
    if not np.array_equal(h['seeds'][order], np.arange(30)):
        raise ValueError(f'Incorrect history seeds: {name}')
    for k, v in h.items():
        if v.ndim == 2:
            h[k] = v[order]
    x = h['evaluations']
    if x.ndim == 2:
        if not np.all(x == x[0]):
            raise ValueError('Evaluation checkpoints differ between runs.')
        x = x[0]
    h['evaluations'] = x
    best = h['best_distance']
    if best.shape != (30, len(x)) or not np.isfinite(best).all() or (np.diff(best, axis=1) > 1e-8).any():
        raise ValueError(f'Invalid best-so-far histories: {name}')
    if not np.allclose(best[:, -1], df.best_distance, rtol=1e-9, atol=1e-6):
        raise ValueError(f'CSV and history distances disagree: {name}')
    if x[-1] != 20000 or (np.diff(x) <= 0).any():
        raise ValueError(f'Invalid evaluation history: {name}')
    if name == 'sa' and not np.array_equal(x, np.arange(1, 20001)):
        raise ValueError('SA history must contain every evaluation.')
    if name == 'ga' and x[0] != 80:
        raise ValueError('GA initial population must count 80 evaluations.')
    for key in (['current_distance', 'temperature'] if name == 'sa' else ['mean_distance']):
        if h[key].shape != best.shape or not np.isfinite(h[key]).all():
            raise ValueError(f'Invalid history: {key}')
    return df, h


def draw_cities(ax, cities, labels=False):
    ax.scatter(cities.x_km, cities.y_km, s=25, c='#526779', zorder=3, label='Cities')
    depot = cities.loc[cities.city_id == 1].iloc[0]
    ax.scatter(depot.x_km, depot.y_km, s=160, marker='*', c='#c62828', zorder=5, label='City 1 (depot)')
    if labels:
        for city in cities.itertuples():
            ax.annotate(str(city.city_id), (city.x_km, city.y_km), xytext=(4, 4), textcoords='offset points', fontsize=8)
    ax.set(xlabel='X coordinate (km)', ylabel='Y coordinate (km)', xlim=(-2,105), ylim=(-2,106))
    ax.set_aspect('equal')
    ax.grid(alpha=0.18)


def plot_city_map(cities):
    fig, ax = plt.subplots(figsize=(8, 8), constrained_layout=True)
    draw_cities(ax, cities, labels=True)
    ax.set_title('50-city TSP dataset')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.10), ncol=2, frameon=False)
    save(fig, '01_city_map.png')


def draw_route(ax, cities, dm, tour, expected, label, color):
    if not validate_tour(tour):
        raise ValueError(f'Invalid route: {label}')
    tour = rotate_to_start(tour)
    distance = calculate_tour_distance(tour, dm)
    if not np.isclose(distance, expected, rtol=1e-9, atol=1e-6):
        raise ValueError(f'Incorrect route distance: {label}')
    # Add the depot only for plotting the closing journey.
    coords = cities[['x_km', 'y_km']].to_numpy()[tour + [tour[0]]]
    ax.plot(coords[:, 0], coords[:, 1], color=color, lw=1.4, alpha=0.9, zorder=2)
    draw_cities(ax, cities)
    ax.set_title(f'{label}\n{distance:,.2f} km')


def plot_routes(cities, dm, sa, ga):
    random_tour, random_distance = random_tour_baseline(dm, seed=42)
    nn_tour, nn_distance = nearest_neighbor_baseline(dm)
    fig, axes = plt.subplots(2, 2, figsize=(12, 11), constrained_layout=True)
    draw_route(axes[0,0], cities, dm, random_tour, random_distance, 'Random baseline (seed 42)', '#94a3b8')
    draw_route(axes[0,1], cities, dm, nn_tour, nn_distance, 'Nearest neighbor', NN)
    for ax, df, name, color in [(axes[1,0], sa, 'SA', SA), (axes[1,1], ga, 'GA', GA)]:
        row = df.loc[df.best_distance.idxmin()]
        tour = [int(city)-1 for city in ast.literal_eval(row.best_tour)]
        draw_route(ax, cities, dm, tour, row.best_distance, f'Best-found {name} (seed {int(row.seed)})', color)
    fig.suptitle('Route comparison — closed tours from City 1', fontsize=16)
    axes[0,0].legend(loc='upper left', fontsize=8)
    save(fig, '02_route_comparison.png')


def plot_sa(h):
    x = h['evaluations']
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True, constrained_layout=True)
    axes[0].plot(x, h['current_distance'][0], color='#94a3b8', lw=0.7, label='Current distance')
    axes[0].plot(x, h['best_distance'][0], color=SA, lw=1.8, label='Best-so-far distance')
    axes[0].set(ylabel='Tour distance (km)', title='SA search behavior — seed 0')
    axes[0].legend(frameon=False)
    axes[1].plot(x, h['temperature'][0], color=GA, lw=1.8)
    axes[1].set(xlabel='Objective evaluations', ylabel='Temperature', title='Geometric cooling schedule')
    for ax in axes:
        ax.grid(alpha=0.2)
    save(fig, '03_sa_behavior.png')


def plot_ga(h):
    x = h['evaluations']
    fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
    ax.plot(x, h['mean_distance'][0], color=NN, lw=1.4, label='Mean population distance')
    ax.plot(x, h['best_distance'][0], color=GA, lw=1.8, label='Best-so-far distance')
    ax.set(xlabel='Objective evaluations', ylabel='Tour distance (km)', title='GA search behavior — seed 0')
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    save(fig, '04_ga_behavior.png')


def plot_convergence(sa, ga, nn_distance):
    # Use actual common checkpoints: GA initialization and generation ends.
    # SA has a recorded value for every objective evaluation.
    x = ga['evaluations'].astype(int)
    idx = np.searchsorted(sa['evaluations'], x)
    if not np.array_equal(sa['evaluations'][idx], x):
        raise ValueError('SA does not contain common checkpoints.')
    fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
    ax.plot(x, sa['best_distance'][:, idx].mean(axis=0), color=SA, lw=2, label='SA (mean of 30 runs)')
    ax.plot(x, ga['best_distance'].mean(axis=0), color=GA, lw=2, label='GA (mean of 30 runs)')
    ax.axhline(nn_distance, color=NN, ls='--', label=f'Nearest neighbor ({nn_distance:.2f} km)')
    ax.set(title='Comparative convergence — 30 runs per algorithm', xlabel='Objective evaluations', ylabel='Mean best-so-far distance (km)')
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    save(fig, '05_comparative_convergence.png')


def plot_distribution(sa, ga, nn_distance):
    fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)
    boxes = ax.boxplot([sa.best_distance, ga.best_distance], patch_artist=True, widths=0.45, showmeans=True, meanprops={'marker':'D','markerfacecolor':'white','markeredgecolor':'black'}, medianprops={'color':'black','linewidth':1.7})
    for patch, color in zip(boxes['boxes'], [SA, GA]):
        patch.set_facecolor(color)
        patch.set_alpha(0.45)
    ax.set_xticks([1,2])
    ax.set_xticklabels(['SA (n=30)', 'GA (n=30)'])
    ax.axhline(nn_distance, color=NN, ls='--', label=f'Nearest neighbor ({nn_distance:.2f} km)')
    ax.plot([], [], marker='D', mfc='white', mec='black', ls='none', label='Mean')
    ax.set(title='Distribution of final best-found distances', ylabel='Tour distance (km)')
    ax.grid(axis='y', alpha=0.2)
    ax.legend(frameon=False)
    save(fig, '06_results_distribution.png')


def main():
    print('=' * 60)
    print('MEMBER 4: FINAL VISUALIZATIONS')
    print('=' * 60)
    FIGURES.mkdir(parents=True, exist_ok=True)
    cities = load_cities(str(ROOT / 'data' / 'tsp50_cities.csv'))
    dm = build_distance_matrix(cities)
    sa, sa_h = load_results('sa')
    ga, ga_h = load_results('ga')
    _, nn = nearest_neighbor_baseline(dm)
    plot_city_map(cities)
    plot_routes(cities, dm, sa, ga)
    plot_sa(sa_h)
    plot_ga(ga_h)
    plot_convergence(sa_h, ga_h, nn)
    plot_distribution(sa, ga, nn)
    print('\nAll six required figures generated successfully.')
    print(f'Output folder: {FIGURES}')


if __name__ == '__main__':
    main()
