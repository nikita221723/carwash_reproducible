"""Finite location-game counterfactuals using existing carwash project data.
Run from project root: python location_analysis.py
Optional: --operator KEY --max-candidates 300 (subsample, deterministic).
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

DATA = Path('data/processed')
OUT = DATA / 'location_analysis'
BASE = DATA / 'transport/costs_500m_a6_b8.npz'
CAND = DATA / 'candidates/candidates.csv'


def routing(candidates, pop, cell_ids):
    import osmnx as ox
    import networkx as nx
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra
    G = ox.io.load_graphml(DATA / 'roads/road_network.graphml')
    pop_nodes = ox.distance.nearest_nodes(G, pop.x_m.to_numpy(), pop.y_m.to_numpy())
    for _, _, _, edge in G.edges(keys=True, data=True):
        edge['cost'] = 6 * float(edge['length']) / 1000 + 8 * float(edge['travel_time']) / 60
    D = ox.convert.to_digraph(G, weight='cost')
    nodes = list(D.nodes)
    index = {n: i for i, n in enumerate(nodes)}
    M = csr_matrix(nx.to_scipy_sparse_array(D, nodelist=nodes, weight='cost', format='csr', dtype=np.float64))
    M.indices = M.indices.astype(np.int32)
    M.indptr = M.indptr.astype(np.int32)
    R = M.T.tocsr()
    pi = np.array([index[n] for n in pop_nodes])
    ci = [index[int(n)] for n in candidates.node_id]
    C = np.empty((len(pi), len(ci)), np.float32)
    for j, v in enumerate(ci):
        C[:, j] = dijkstra(M, directed=True, indices=v)[pi] + dijkstra(R, directed=True, indices=v)[pi]
        if (j + 1) % 25 == 0 or j + 1 == len(ci):
            print(f'Candidate routes: {j+1}/{len(ci)}', flush=True)
    return C


def winners(T):
    best = T.min(axis=1)
    ties = np.isfinite(best[:, None]) & (T == best[:, None])
    count = ties.sum(axis=1)
    return best, ties, count


def insertion(C, best, count):
    """Share of each cell captured by each entrant; exact numerical ties."""
    finite = np.isfinite(C)
    strict = finite & (C < best[:, None])
    tie = finite & (C == best[:, None])
    return strict.astype(np.float64) + tie / (count[:, None] + 1)


def analysis(T, C, N, groups):
    best, ties, count = winners(T)
    A = ties / np.maximum(count[:, None], 1)
    Q = N @ A
    firms, codes = np.unique(groups, return_inverse=True)
    own = np.column_stack([A[:, codes == f].sum(axis=1) for f in range(len(firms))])
    firmQ = N @ own
    P = insertion(C, best, count)
    # Incremental network demand equals entrant capture minus own cannibalized demand.
    gains = ((1 - own) * N[:, None]).T @ P
    newQ = N @ P
    rows = []
    for j, f in enumerate(codes):
        if not np.isfinite(T[:, j]).any():
            continue  # technical routing failure, not an economic deviation
        ix = np.flatnonzero(ties[:, j])
        scores = gains[f].copy()
        base_after_removal = firmQ[f]
        if len(ix):
            # Only cells for which the old site was optimal can change after removal.
            sub = T[ix].copy()
            sub[:, j] = np.inf
            b2, w2, k2 = winners(sub)
            own2 = w2[:, codes == f].sum(axis=1) / np.maximum(k2, 1)
            p2 = insertion(C[ix], b2, k2)
            base_after_removal += np.dot(N[ix], own2 - own[ix, f])
            scores += (N[ix] * (1 - own2)) @ p2 - (N[ix] * (1 - own[ix, f])) @ P[ix]
        after = base_after_removal + scores
        k = int(after.argmax())
        improvement = float(after[k] - firmQ[f])
        if improvement <= 1e-7:
            improvement = 0.0
            k = -1  # keeping old site is allowed
        rows.append((j, f, k, firmQ[f], improvement, Q[j]))
    return firms, codes, Q, firmQ, gains, newQ, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--operator', default=None)
    ap.add_argument('--max-candidates', type=int, default=0)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    candidates = pd.read_csv(CAND, dtype={'site_id': str, 'node_id': str})
    if candidates.empty:
        raise ValueError('No candidate locations')
    if args.max_candidates and len(candidates) > args.max_candidates:
        candidates = candidates.sample(args.max_candidates, random_state=42).sort_values('site_id').reset_index(drop=True)
    assert candidates.site_id.is_unique and candidates.node_id.is_unique
    with np.load(BASE, allow_pickle=False) as b:
        T = b['costs']
        N = b['population'].astype(float)
        ids = b['site_ids'].astype(str)
        cell_ids = b['cell_ids'].astype(str)
        assert float(b['alpha']) == 6 and float(b['beta']) == 8
    sites = pd.read_csv(DATA / 'sites_all_with_okrugs.csv', dtype={'site_id': str}).set_index('site_id').loc[ids].reset_index()
    pop = pd.read_csv(DATA / 'population/population_500m.csv', dtype={'cell_id': str}).set_index('cell_id').loc[cell_ids].reset_index()
    assert np.allclose(pop.population, N)
    assert T.shape == (len(N), len(ids))
    # Use same baseline demand universe for all counterfactuals; unreachable cells excluded.
    covered = np.isfinite(T).any(axis=1)
    candidate_ids = candidates.site_id.to_numpy(dtype=str)
    candidate_nodes = candidates.node_id.to_numpy(dtype=str)
    cache = OUT / 'candidate_costs_500m_a6_b8.npz'
    C = None
    if cache.exists():
        with np.load(cache, allow_pickle=False) as z:
            if (np.array_equal(z['candidate_ids'], candidate_ids) and np.array_equal(z['node_ids'], candidate_nodes) and np.array_equal(z['cell_ids'], cell_ids)):
                C = z['costs']
    if C is None:
        C = routing(candidates, pop, cell_ids)
        np.savez_compressed(cache, costs=C, candidate_ids=candidate_ids, node_ids=candidate_nodes, cell_ids=cell_ids)
    assert C.shape == (len(N), len(candidates))
    T, C, N = T[covered], C[covered], N[covered]
    groups = sites.operator_key.fillna(sites.site_id).astype(str).to_numpy()
    firms, codes, Q, firmQ, gains, newQ, rows = analysis(T, C, N, groups)
    assert np.isclose(Q.sum(), N.sum())
    # Check exact-tie convention against prior notebook's 1e-4 RUB tolerance.
    b = T.min(axis=1)
    W = np.isclose(T.astype(float), b[:,None].astype(float), rtol=0, atol=1e-4)
    Q_tol = N @ (W / W.sum(axis=1, keepdims=True))
    print('TV vs notebook tie tolerance, %:', 50 * np.abs(Q-Q_tol).sum()/N.sum())
    rec = []
    for j, f, k, before, gain, qsite in rows:
        rec.append({'site_id': ids[j], 'name': sites.name.iloc[j], 'operator_key': firms[f], 'current_site_demand': qsite, 'network_demand_before': before, 'best_candidate_id': candidate_ids[k] if k >= 0 else ids[j], 'network_demand_gain': gain, 'network_demand_after': before+gain, 'network_gain_pct': 100*gain/before if before>0 else np.nan, 'share_gain_pp': 100*gain/N.sum()})
    deviations = pd.DataFrame(rec)
    deviations.to_csv(OUT/'relocation_results.csv', index=False)
    # Largest observed multi-site operator by baseline demand; overridable.
    sizes = np.bincount(codes)
    eligible = np.flatnonzero(sizes > 1)
    f = int(eligible[np.argmax(firmQ[eligible])]) if args.operator is None and len(eligible) else int(np.argmax(firmQ))
    if args.operator is not None:
        hit = np.flatnonzero(firms == args.operator)
        if not len(hit): raise ValueError('Unknown operator: '+args.operator)
        f = int(hit[0])
    result = candidates.copy()
    result['independent_entry_demand'] = newQ
    result['network_demand_before'] = firmQ[f]
    result['network_demand_gain'] = gains[f]
    result['network_demand_after'] = firmQ[f] + gains[f]
    result['cannibalized_demand'] = newQ - gains[f]
    result['network_gain_pct'] = 100*gains[f]/firmQ[f] if firmQ[f]>0 else np.nan
    result['share_gain_pp'] = 100*gains[f]/N.sum()
    result['operator_key'] = firms[f]
    result = result.sort_values('network_demand_gain', ascending=False)
    result.to_csv(OUT/'expansion_results.csv', index=False)
    print('\nLOCATION ANALYSIS READY')
    print('Candidates tested:', len(candidates))
    print('Covered population:', round(N.sum()))
    print('Accessible existing sites tested:', len(deviations))
    print('Sites with positive network gain:', (deviations.network_demand_gain>1e-7).sum())
    print('Median network demand gain:', deviations.network_demand_gain.median())
    print('Selected operator:', firms[f], '| sites:', sizes[f], '| label:', sites.loc[codes==f, 'operator_label'].iloc[0])
    print('Top expansion candidates:')
    print(result[['site_id','lat','lon','independent_entry_demand','cannibalized_demand','network_demand_gain','network_gain_pct']].head().to_string(index=False))
    print('Saved:', OUT)

if __name__ == '__main__':
    main()
