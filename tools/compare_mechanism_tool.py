"""Compare a published tool's gene-level mechanism score with MOMENT on dominant genes (GoF-only vs LoF-only).

python tools/compare_mechanism_tool.py <tool> <gene_scores.tsv> <score expression> <hgnc.txt> <withdrawn.txt> <labels.parquet> <run_dir> <out.tsv> [exclude_training_genes.txt]
Score expression: a column or 'colA-colB'. Genes: curated autosomal dominant with a single curated mechanism (GoF-only or LoF-only); MOMENT's score is the
out-of-fold p(GoF) of the run (a gene is never scored by a model that saw its label); the same genes for both; paired gene bootstrap (1,000).
"""
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score as ap, roc_auc_score as auc

from moment.genes import GeneNamespace


def main(tool, scores, expr, hgnc, wd, labels, run_dir, out, exclude=None):
    ns = GeneNamespace(hgnc, wd)
    S = pd.read_csv(scores, sep="\t")
    S["score"] = S[expr.split("-")[0]] - S[expr.split("-")[1]] if "-" in expr else S[expr]
    h = pd.Series(ns.resolve([None] * len(S), S["gene_symbol"], tool), dtype="string")
    S = pd.DataFrame({"hgnc_id": pd.to_numeric(h.str[5:], errors="coerce"), "tool": S["score"]}).dropna().groupby("hgnc_id").mean()
    L = pd.read_parquet(labels).set_index("hgnc_id")
    O = pd.read_parquet(f"{run_dir}/oof_predictions.parquet"); m = O[O["head"] == "mech_gof"].groupby("hgnc_id")["p"].mean().rename("moment")
    gof = L.label_mech_gof & ~L.label_mech_lof & ~L.label_mech_dn; lof = L.label_mech_lof & ~L.label_mech_gof & ~L.label_mech_dn
    g = L.index[(gof | lof) & L.label_ad]
    d = pd.DataFrame({"y": gof.loc[g].astype(int)}).join(m).join(S).dropna()
    y, a, b = d.y.to_numpy(), d.moment.to_numpy(), d.tool.to_numpy(); rng = np.random.default_rng(20261217); df = []
    for _ in range(1000):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            df.append(auc(y[i], a[i]) - auc(y[i], b[i]))
    r = pd.DataFrame([(tool, len(d), int(y.sum()), auc(y, a), auc(y, b), *np.percentile(df, [2.5, 97.5]), ap(y, a), ap(y, b))],
                     columns=["tool", "n_genes", "n_GoF", "AUROC_MOMENT", "AUROC_tool", "dlo", "dhi", "AUPRC_MOMENT", "AUPRC_tool"]).round(3)
    r.to_csv(out, sep="\t", index=False); print(r.to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:9])
