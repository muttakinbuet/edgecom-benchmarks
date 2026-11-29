"""
Per-paper random placebo for the label-free tests of MarkBP-auto.

On co-authorship (and co-inventor) graphs, the edges created by one
multi-author paper share that paper, so their averaged features are
correlated whatever the text says. This script asks how much of the tests'
signal comes from that projection alone:

* paper_random: every paper (patent) gets a random unit vector, and an edge's
  feature is the mean over its papers, exactly as for the real embeddings.
  It carries no information about any community, but keeps the paper sharing.
* the homophily test is also run on pairs of edges at a node that share no
  paper ("disjoint"), for the real and the random features.
* the alignment test uses the cached structure-only NOCD fit of each seed.

    python src/paper_placebo.py --out results/review_analyses/paper_placebo.json
"""

import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import json
from pathlib import Path

import numpy as np

try:
    from .feature_test import Z_THRESHOLD, alignment_test, feature_clusters, homophily_test
    from .markbp_auto import MarkBPAuto
    from .subset import load_subset
except ImportError:  # Fallback for direct script execution
    from feature_test import Z_THRESHOLD, alignment_test, feature_clusters, homophily_test
    from markbp_auto import MarkBPAuto
    from subset import load_subset

SUBSETS = {
    "cs_areas": "data/subsets/cs_areas_le2006_main",
    "cs_systems": "data/subsets/cs_systems_le2006_main",
    "random30": "data/subsets/rand30_s1",
    "pat_g": "data/subsets/patents_g_2006_2010",
}
REAL = "edge_feats_title_abstract"


def edge_papers(path: Path) -> list:
    """Paper ids behind every edge, in the order of the edge list."""
    with open(path / "edges.tsv") as f:
        header = f.readline().rstrip("\n").split("\t")
        col = header.index("paper_ids")
        return [line.rstrip("\n").split("\t")[col].split(";") for line in f]


def paper_random(papers: list, dim: int, seed: int) -> np.ndarray:
    """Edge features as means of one random unit vector per paper."""
    ids = {p: i for i, p in enumerate(sorted({p for ps in papers for p in ps}))}
    rng = np.random.default_rng(seed + 777)
    vec = rng.standard_normal((len(ids), dim)).astype(np.float32)
    vec /= np.linalg.norm(vec, axis=1, keepdims=True)
    out = np.zeros((len(papers), dim), dtype=np.float32)
    for e, ps in enumerate(papers):
        out[e] = vec[[ids[p] for p in ps]].mean(axis=0)
    return out


def disjoint_homophily(edge_index, feats, papers, k, seed, max_pairs=200000,
                       permutations=200) -> dict:
    """Homophily test on pairs of edges at a node that share no paper."""
    g = feature_clusters(feats, k, seed)
    rng = np.random.default_rng(seed + 1)
    e = np.arange(edge_index.shape[1])
    ends = np.concatenate([edge_index[0], edge_index[1]])
    order = np.argsort(ends, kind="stable")
    node, inc = ends[order], np.concatenate([e, e])[order]
    starts = np.r_[0, np.flatnonzero(np.diff(node)) + 1]
    deg = np.diff(np.r_[starts, len(node)])
    pairs_per = deg * (deg - 1) / 2
    ok = pairs_per > 0
    nodes = rng.choice(np.flatnonzero(ok), max_pairs, p=pairs_per[ok] / pairs_per[ok].sum())
    i = rng.integers(0, deg[nodes])
    j = (i + rng.integers(1, deg[nodes])) % deg[nodes]
    a, b = inc[starts[nodes] + i], inc[starts[nodes] + j]
    sets = [set(ps) for ps in papers]
    shared = np.fromiter((not sets[x].isdisjoint(sets[y]) for x, y in zip(a, b)),
                         dtype=bool, count=len(a))
    keep = ~shared & (g[a] >= 0) & (g[b] >= 0)
    a, b = a[keep], b[keep]
    observed = float(np.mean(g[a] == g[b]))
    valid = g >= 0
    null = []
    for _ in range(permutations):
        perm = g.copy()
        perm[valid] = rng.permutation(g[valid])
        null.append(np.mean(perm[a] == perm[b]))
    null = np.array(null)
    return {"agreement": observed, "agreement_null": float(null.mean()),
            "homophily_z": float((observed - null.mean()) / max(null.std(), 1e-12)),
            "pairs_tested": int(len(a)), "share_of_pairs_sharing_a_paper": float(shared.mean())}


def run(name: str, path: str, seeds) -> list:
    path = Path(path)
    n, ei, truth = load_subset(path)
    k = len(truth)
    papers = edge_papers(path)
    assert len(papers) == ei.shape[1]
    real = np.load(path / f"{REAL}.npy")
    out = []
    for seed in seeds:
        nocd = MarkBPAuto(k, seed=seed, cache_dir="data/cache/nocd_dblp")._structure_model(n, ei)
        labels = nocd.edge_assignments(ei)
        for variant, x in (("real", real), ("paper_random", paper_random(papers, real.shape[1], seed))):
            hom = homophily_test(ei, x, k, seed)
            dis = disjoint_homophily(ei, x, papers, k, seed)
            ali = alignment_test(labels, x, k, seed)
            rec = {"subset": name, "seed": seed, "variant": variant,
                   "homophily_z": hom["homophily_z"], "homophily_z_disjoint": dis["homophily_z"],
                   "share_pairs_sharing_paper": dis["share_of_pairs_sharing_a_paper"],
                   "alignment_z": ali["z"],
                   "decision": "markbp" if hom["homophily_z"] > Z_THRESHOLD and ali["z"] > Z_THRESHOLD
                   else ("edge_clustering" if hom["homophily_z"] > Z_THRESHOLD else "structure")}
            print(rec, flush=True)
            out.append(rec)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subsets", nargs="+", default=list(SUBSETS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--out", default="results/review_analyses/paper_placebo.json")
    args = parser.parse_args()
    records = []
    for name in args.subsets:
        records += run(name, SUBSETS[name], args.seeds)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(records, f, indent=1)


if __name__ == "__main__":
    main()
