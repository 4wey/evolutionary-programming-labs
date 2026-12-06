"""Лабораторная № 1: самостоятельная реализация ГА; нужен только NumPy."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter
import numpy as np


def ackley(x):
    """Одна строка соответствует одной точке (одному вычислению функции)."""
    x = np.asarray(x, dtype=float)
    return (-20 * np.exp(-0.2 * np.sqrt(np.mean(x*x, axis=-1)))
            - np.exp(np.mean(np.cos(2*np.pi*x), axis=-1)) + 20 + np.e)


def reflect(x, lo, hi):
    """Отражение с периодом 2*(hi-lo), работает и при большом выходе."""
    z = (x-lo) % (2*(hi-lo))
    return lo + np.where(z <= hi-lo, z, 2*(hi-lo)-z)


def run(c, seed, sigma_start=None):
    rng = np.random.default_rng(seed)
    n, d, budget = c['population'], c['dimension'], c['budget']
    lo, hi = c['lower'], c['upper']
    t0 = perf_counter()
    pop = rng.uniform(lo, hi, (n, d))
    fitness = ackley(pop)
    best_idx = np.argmin(fitness)
    best, vector = float(fitness[best_idx]), pop[best_idx].copy()
    history = [(0, n, best)]
    used, gen = n, 0
    while used < budget:
        size = min(n, budget-used)
        gen += 1
        if sigma_start is None:
            children = rng.uniform(lo, hi, (size, d))
        else:
            # Турнирная селекция родителей, минимизация без масштабирования.
            candidates = rng.integers(0, n, (2, size, c['tournament']))
            winners = candidates[np.arange(2)[:,None], np.arange(size)[None,:],
                                 np.argmin(fitness[candidates], axis=2)]
            a, b = pop[winners[0]], pop[winners[1]]
            delta = np.abs(a-b)
            children = rng.uniform(np.minimum(a,b)-c['blx_alpha']*delta,
                                   np.maximum(a,b)+c['blx_alpha']*delta)
            cross = rng.random(size) < c['crossover_probability']
            children[~cross] = a[~cross]
            # Детерминированное уменьшение масштаба, одинаковый закон в обоих опытах.
            progress = (used-n)/(budget-n)
            sigma = sigma_start * c['sigma_end_ratio']**progress
            mask = rng.random((size,d)) < c['mutation_probability']
            children += mask * rng.normal(0, sigma, (size,d))
            children = reflect(children, lo, hi)
        values = ackley(children)
        used += size
        idx = np.argmin(values)
        if values[idx] < best:
            best, vector = float(values[idx]), children[idx].copy()
        if sigma_start is not None:
            elites = np.argsort(fitness)[:c['elite']]
            pool = np.concatenate((pop[elites], children))
            scores = np.concatenate((fitness[elites], values))
            # Сохраняем 2 старые элиты, остальное - лучшие новые потомки.
            chosen = np.argsort(scores)[:n]
            if len(chosen) == n:
                pop, fitness = pool[chosen], scores[chosen]
            # Неполное последнее поколение не используется для дальнейшего размножения.
        history.append((gen, used, best))
    assert used == budget
    assert np.all(vector >= lo) and np.all(vector <= hi)
    assert np.all(np.diff([r[2] for r in history]) <= 1e-12)
    assert np.isclose(ackley(vector), best)
    return best, vector.tolist(), history, perf_counter()-t0


def check(c):
    assert 1 + ((17*c['N']+7*c['Q']+c['Y']) % 20) == c['variant'] == 4
    assert c['dimension'] == 5+c['variant']%6
    assert abs(float(ackley(np.zeros(c['dimension'])))) < 1e-12
    assert np.all(ackley(np.array([[1.0]*c['dimension'], [20.0]*c['dimension']])) > 0)
    assert np.allclose(reflect(np.array([-35.,0.,35.]), -10,10), [5.,0.,-5.])
    mini = dict(c, budget=240, population=40)
    a, b = run(mini, 123, 1.0), run(mini, 123, 1.0)
    assert a[:3] == b[:3]
    print('Проверки формулы, варианта, границ, бюджета и воспроизводимости пройдены.')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default=str(Path(__file__).with_name('config.json')))
    parser.add_argument('--out', default=str(Path(__file__).with_name('results')))
    parser.add_argument('--seed', type=int, help='Один seed вместо серии из конфигурации')
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    c = json.loads(Path(args.config).read_text())
    if args.check:
        check(c)
        return
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out/'experiment_config.json').write_text(json.dumps(c, ensure_ascii=False, indent=2))
    rows, histories, solutions, summary = [], [], {}, {}
    for name, sigma in [(f'GA_sigma_{s:g}', s) for s in c['sigma_start']] + [('Random', None)]:
        subset = []
        for seed in ([args.seed] if args.seed is not None else c['seeds']):
            value, vector, hist, seconds = run(c, seed, sigma)
            row = dict(method=name, seed=seed, best=value, seconds=seconds, evaluations=c['budget'])
            rows.append(row)
            subset.append(row)
            histories.extend(dict(method=name, seed=seed, generation=g, evaluations=e, best=v) for g,e,v in hist)
            solutions[f'{name}/{seed}'] = vector
        values = np.array([r['best'] for r in subset])
        summary[name] = dict(best=float(values.min()), mean=float(values.mean()),
                             median=float(np.median(values)), std=float(values.std(ddof=1)) if len(values)>1 else 0.,
                             worst=float(values.max()), mean_seconds=float(np.mean([r['seconds'] for r in subset])),
                             success_rate=float(np.mean(values < 0.1)), runs=len(values))
        print(name, summary[name], flush=True)
    for filename, records in [('runs.csv',rows), ('history.csv',histories)]:
        with (out/filename).open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=records[0].keys()); w.writeheader(); w.writerows(records)
    (out/'solutions.json').write_text(json.dumps(solutions, indent=2))
    (out/'summary.json').write_text(json.dumps(summary, indent=2))

if __name__ == '__main__':
    main()
