"""
Analyses on existing benchmarks and saved fits (no model training).

Stages:
  ground_truths  For every ground truth: size, coverage, overlap and the
                 conductance of its communities; F1/ONMI of size-matched random
                 communities (a null level).
  probes         How predictable each ground truth is from text alone and from
                 structure alone: one-vs-rest logistic regression on node
                 features, 3-fold cross-validated macro ROC-AUC. Text: each
                 node's mean edge feature (full and outside); structure: a
                 64-dimensional spectral embedding of the graph.
  f1_parts       On the saved CS-Areas case-study fits (seeds 0-2, title +
                 abstract): both halves of bi-matching F1, the number of
                 predicted communities, size-pruned F1, and mean Jaccard of the
                 predicted and true venue sets of overlapping and of single-venue nodes
                 (predicted communities named by their best-matching venue).

  probes_more    The same probes with the text reduced to 64 principal
                 components (as many dimensions as the structure embedding),
                 and with structure and text concatenated.
  text_cluster   A text-only node baseline: k-means (K = number of
                 communities) on each node's normalised mean edge feature
                 (title + abstract), one community per node, seeds 0-2.

Usage:
    python src/review_analyses.py --stage ground_truths probes f1_parts probes_more text_cluster
"""

import argparse
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp

try:
    from .dblp_markbp import eval_nodes, score
    from .metrics import evaluate
    from .subset import load_subset
except ImportError:  # Fallback for direct script execution
    from dblp_markbp import eval_nodes, score
    from metrics import evaluate
    from subset import load_subset

OUT = Path("results/review_analyses")
GROUND_TRUTHS = {
    "CS-Areas venues": "data/subsets/cs_areas_le2006_main",
    "CS-Systems venues": "data/subsets/cs_systems_le2006_main",
    "Random-30 venues": "data/subsets/rand30_s1",
    "CS-Areas institutions": "data/subsets/cs_areas_le2006_aff",
    "Pat-G subclasses": "data/subsets/patents_g_2006_2010",
    "Pat-G assignees": "data/subsets/patents_g_2006_2010_assignee",
}


def adjacency(n, ei):
    a = sp.coo_matrix((np.ones(ei.shape[1]), (ei[0], ei[1])), shape=(n, n))
    a = ((a + a.T) > 0).astype(np.float64).tocsr()
    a.setdiag(0)
    a.eliminate_zeros()
    return a


def conductance(adj, deg, members):
    inside = np.zeros(adj.shape[0], dtype=bool)
    inside[members] = True
    vol = deg[inside].sum()
    internal = adj[inside][:, inside].sum()
    cut = vol - internal
    denom = min(vol, deg.sum() - vol)
    return cut / denom if denom > 0 else 1.0


def ground_truths():
    rows = []
    for name, path in GROUND_TRUTHS.items():
        n, ei, truth = load_subset(path)
        adj = adjacency(n, ei)
        deg = np.asarray(adj.sum(axis=1)).ravel()
        cond = np.array([conductance(adj, deg, c) for c in truth])
        nodes = eval_nodes(path)
        covered = np.zeros(n, dtype=int)
        for c in truth:
            covered[c] += 1
        scored = nodes if nodes is not None else np.arange(n)
        # Size-matched random communities on the scored nodes
        null = []
        for seed in range(5):
            rng = np.random.default_rng(seed)
            member = np.zeros((n, len(truth)), dtype=bool)
            for j, c in enumerate(truth):
                member[rng.choice(scored, size=len(c), replace=False), j] = True
            null.append(score(member, truth, n, nodes))
        rows.append({
            "ground_truth": name, "nodes": n, "communities": len(truth),
            "mean_size": float(np.mean([len(c) for c in truth])),
            "coverage": float((covered > 0).mean()),
            "memberships_per_covered_node": float(covered[covered > 0].mean()),
            "conductance_median": float(np.median(cond)),
            "conductance_mean": float(cond.mean()),
            "random_f1": float(np.mean([r["f1"] for r in null])),
            "random_onmi": float(np.mean([r["onmi"] for r in null])),
        })
        print(rows[-1], flush=True)
    return rows


def node_text(n, ei, feats):
    """Mean of each node's edge features, over edges that have a feature."""
    has = np.abs(feats).sum(axis=1) > 0
    src = np.concatenate([ei[0][has], ei[1][has]])
    rows = np.concatenate([np.flatnonzero(has)] * 2)
    inc = sp.csr_matrix((np.ones(len(src)), (src, rows)), shape=(n, len(feats)))
    count = np.asarray(inc.sum(axis=1)).ravel()
    x = inc @ feats
    return x / np.maximum(count, 1)[:, None]


def node_structure(adj, dim=64):
    from scipy.sparse.linalg import svds
    deg = np.asarray(adj.sum(axis=1)).ravel()
    d = sp.diags(1 / np.sqrt(np.maximum(deg, 1)))
    u, s, _ = svds(d @ adj @ d, k=dim, random_state=0)
    return u * s


def probe(x, truth, nodes, seed=0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import KFold
    from sklearn.preprocessing import StandardScaler
    y = np.zeros((x.shape[0], len(truth)), dtype=bool)
    for j, c in enumerate(truth):
        y[c, j] = True
    x, y = x[nodes], y[nodes]
    scores = np.zeros(y.shape)
    for tr, te in KFold(3, shuffle=True, random_state=seed).split(x):
        sc = StandardScaler().fit(x[tr])
        xtr, xte = sc.transform(x[tr]), sc.transform(x[te])
        for j in range(y.shape[1]):
            clf = LogisticRegression(C=0.1, max_iter=300)
            clf.fit(xtr, y[tr, j])
            scores[te, j] = clf.decision_function(xte)
    aucs = [roc_auc_score(y[:, j], scores[:, j]) for j in range(y.shape[1]) if 0 < y[:, j].sum() < len(y)]
    return float(np.mean(aucs))


def probes():
    rows = []
    for name, path in GROUND_TRUTHS.items():
        n, ei, truth = load_subset(path)
        nodes = eval_nodes(path)
        nodes = nodes if nodes is not None else np.arange(n)
        adj = adjacency(n, ei)
        row = {"ground_truth": name, "structure_auc": probe(node_structure(adj), truth, nodes)}
        for kind, stem in [("text", "edge_feats_title_abstract"),
                           ("outside", "edge_feats_title_abstract_outside")]:
            feats = np.load(Path(path) / f"{stem}.npy")
            row[f"{kind}_auc"] = probe(node_text(n, ei, feats), truth, nodes)
        rows.append(row)
        print(row, flush=True)
    return rows


def f1_halves(member, truth, n):
    pred = [np.flatnonzero(member[:, c]) for c in range(member.shape[1]) if member[:, c].any()]
    p = sp.csc_matrix((np.ones(sum(map(len, pred))),
                       (np.concatenate(pred), np.repeat(np.arange(len(pred)), list(map(len, pred))))),
                      shape=(n, len(pred)))
    t = sp.csc_matrix((np.ones(sum(map(len, truth))),
                       (np.concatenate(truth), np.repeat(np.arange(len(truth)), list(map(len, truth))))),
                      shape=(n, len(truth)))
    inter = (p.T @ t).toarray()
    sp_, st = np.asarray(p.sum(0)).ravel(), np.asarray(t.sum(0)).ravel()
    f1 = 2 * inter / (sp_[:, None] + st[None, :])
    return float(f1.max(axis=1).mean()), float(f1.max(axis=0).mean()), len(pred)


def f1_parts():
    path = GROUND_TRUTHS["CS-Areas venues"]
    n, ei, truth = load_subset(path)
    t = np.zeros((n, len(truth)), dtype=bool)
    for j, c in enumerate(truth):
        t[c, j] = True
    overlapping = t.sum(axis=1) >= 2
    rows = []
    for method, readouts in [("ours", ["union"]), ("nocd_eagg", ["threshold", "union"])]:
        for seed in (0, 1, 2):
            f = np.load(Path("data/cache/case_study") / (f"{method}.npz" if seed == 0 else f"{method}_s{seed}.npz"))
            for readout in readouts:
                member = f[readout].astype(bool)
                pred_half, true_half, k = f1_halves(member, truth, n)
                sizes = member.sum(axis=0)
                pruned = member[:, sizes >= 0.01 * n]  # drop communities below 1% of the nodes
                ev = evaluate([np.flatnonzero(pruned[:, c]) for c in range(pruned.shape[1])], truth, n)
                # Name each predicted community by its best-matching venue (F1)
                inter_ct = member.T.astype(float) @ t.astype(float)
                f1m = 2 * inter_ct / np.maximum(sizes[:, None] + t.sum(axis=0)[None, :], 1)
                named = np.zeros_like(t)
                for c in np.flatnonzero(sizes > 0):
                    named[:, f1m[c].argmax()] |= member[:, c]
                inter = (named[overlapping] & t[overlapping]).sum(axis=1)
                union = (named[overlapping] | t[overlapping]).sum(axis=1)
                rows.append({
                    "method": method, "readout": readout, "seed": seed,
                    "f1": 0.5 * (pred_half + true_half), "f1_predicted_to_true": pred_half,
                    "f1_true_to_predicted": true_half, "predicted": k,
                    "predicted_below_1pct": int(((sizes > 0) & (sizes < 0.01 * n)).sum()),
                    "f1_pruned": ev["f1"], "onmi_pruned": ev["onmi"],
                    "overlap_node_jaccard": float(np.mean(inter / np.maximum(union, 1))),
                    "single_node_jaccard": float(np.mean(
                        (named[~overlapping] & t[~overlapping]).sum(axis=1)
                        / np.maximum((named[~overlapping] | t[~overlapping]).sum(axis=1), 1))),
                })
                print(rows[-1], flush=True)
    return rows


def probes_more():
    from sklearn.decomposition import PCA
    rows = []
    for name, path in GROUND_TRUTHS.items():
        n, ei, truth = load_subset(path)
        nodes = eval_nodes(path)
        nodes = nodes if nodes is not None else np.arange(n)
        struct = node_structure(adjacency(n, ei))
        text = node_text(n, ei, np.load(Path(path) / "edge_feats_title_abstract.npy"))
        text64 = PCA(64, random_state=0).fit_transform(text)
        row = {"ground_truth": name,
               "text64_auc": probe(text64, truth, nodes),
               "joint_auc": probe(np.hstack([struct, text]), truth, nodes)}
        rows.append(row)
        print(row, flush=True)
    return rows


def text_cluster():
    from sklearn.cluster import KMeans
    rows = []
    for name, path in GROUND_TRUTHS.items():
        n, ei, truth = load_subset(path)
        nodes = eval_nodes(path)
        x = node_text(n, ei, np.load(Path(path) / "edge_feats_title_abstract.npy"))
        norm = np.linalg.norm(x, axis=1)
        has = norm > 0
        x = x[has] / norm[has, None]
        res = []
        for seed in range(3):
            labels = KMeans(len(truth), n_init=3, random_state=seed).fit_predict(x)
            member = np.zeros((n, len(truth)), dtype=bool)
            member[np.flatnonzero(has), labels] = True
            res.append(score(member, truth, n, nodes))
        row = {"ground_truth": name,
               "f1": float(np.mean([r["f1"] for r in res])),
               "onmi": float(np.mean([r["onmi"] for r in res]))}
        rows.append(row)
        print(row, flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", nargs="+", choices=["ground_truths", "probes", "f1_parts", "probes_more", "text_cluster"],
                        required=True)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for stage in args.stage:
        rows = globals()[stage]()
        with open(OUT / f"{stage}.json", "w") as f:
            json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
