"""Write the frozen test vectors the Rust core must reproduce (Python is the truth).

python tools/make_test_vectors.py tests/vectors
- topology: a random graph with duplicate / reversed edges, self loops, isolated and degree-1 nodes; expected values from
  moment.feature_table.topology_basic, printed with repr (17 significant digits).
- lookup: a tiny serving table built with moment.export.serve, queries by HGNC id, Ensembl id (with version), lower-case symbol and an unknown key.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from moment import export, feature_table


def adjacency(n, edges):
    r, c = [e[0] for e in edges], [e[1] for e in edges]
    A = sparse.coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n)).tocsr()
    A = ((A + A.T) > 0).astype(float)
    A.setdiag(0)
    A.eliminate_zeros()
    return A


def fmt(x):
    return "NaN" if isinstance(x, float) and np.isnan(x) else repr(float(x))


def topology(out):
    rng = np.random.default_rng(7)
    n = 60
    names = [f"P{i:03d}" for i in range(n)]
    all_e = [(int(a), int(b)) for a, b in rng.integers(0, 45, size=(160, 2))]          # nodes 45-59 stay isolated
    all_e += [(1, 0), (0, 1), (3, 3)]                                                    # reversed, repeated, self loop
    all_e += [(50, 51)]                                                                  # a degree-1 pair
    phys = [e for e in all_e if rng.random() < 0.5]
    (out / "topology_nodes.txt").write_text("\n".join(names) + "\n")
    for f, E in (("topology_edges_all.tsv", all_e), ("topology_edges_phys.tsv", phys)):
        (out / f).write_text("".join(f"{names[a]}\t{names[b]}\n" for a, b in E))
    ref = feature_table.topology_basic(adjacency(n, all_e), adjacency(n, phys))
    lines = ["node\tppi_physical_log1p_degree\tppi_clustering\tppi_mean_neighbour_log_degree"]
    lines += [f"{names[i]}\t" + "\t".join(fmt(ref.iloc[i][c]) for c in ref.columns) for i in range(n)]
    (out / "topology_expected.tsv").write_text("\n".join(lines) + "\n")


def lookup(out):
    from moment import train
    heads = ["moi_ad", "moi_ar", "moi_xl", "mech_lof", "mech_gof", "mech_dn", "mech_hypo", "penetrance_incomplete"]
    ids = [101, 102, 103, 104]
    keys = pd.DataFrame({"hgnc": [f"HGNC:{i}" for i in ids], "hgnc_id": ids, "gene_key": [1, 2, 3, 4],
                         "ensembl_gene_id": ["ENSG0001", "ENSG0002", "ENSG0003", "ENSG0004"], "symbol": ["AAA1", "BBB2", "CCC3", "DDD4"]})
    rng = np.random.default_rng(3)
    L = pd.DataFrame({"hgnc_id": [101, 102], "label_ad": [True, False], "label_ar": [False, True], "label_xl": [False, False], "label_mt": [False, False],
                      **{f"label_mech_{m}": [True, False] for m in ("lof", "gof", "dn", "hypo")},
                      "penetrance_incomplete_sources": ["G2P", None], "penetrance_complete_sources": [None, "DisMech"]})
    P = keys.copy()
    for h in heads:
        P[f"moment_p_{h}"] = rng.random(4).astype("float32"); P[f"moment_oof_{h}"] = False
    V = export.serve(P, L)
    V.to_csv(out / "lookup_table.tsv", sep="\t", index=False, float_format="%.17g")
    q = [("HGNC:101", h) for h in heads] + [("ensg0003.7", "moi_ad"), ("ccc3", "mech_dn"), ("HGNC:104", "penetrance_incomplete")]
    (out / "lookup_queries.tsv").write_text("key\thead\n" + "".join(f"{k}\t{h}\n" for k, h in q))
    rows = ["key\thead\tsource\tvalue"]
    for k, h in q:
        g = V[(V["hgnc"].str.upper() == k.upper()) | (V["ensembl_gene_id"].str.upper() == k.upper().split(".")[0]) | (V["symbol"].str.upper() == k.upper())].iloc[0]
        rows.append(f"{k}\t{h}\t{g['moment_source_' + h]}\t{fmt(float(g['moment_value_' + h]))}")
    (out / "lookup_expected.tsv").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    topology(out); lookup(out)
    print("vectors written to", out)
