"""Compare a published tool's gene-level AD-vs-AR score with MOMENT on the time-split test genes.

python tools/compare_inheritance_tool.py <tool name> <gene_scores.tsv> <score column> <hgnc_complete_set.txt> <hgnc_withdrawn.txt> <labels.parquet> <time_split_predictions.parquet> <out.tsv> [higher_is_AD=1]
Genes: dominant-only or recessive-only (not X-linked, not mitochondrial) first curated after each cut year; both tools score the same genes (genes the tool does not
score are dropped and counted); MOMENT's score is p(AD) / (p(AD) + p(AR)); paired gene bootstrap (1,000) of the AUROC / AUPRC differences.
"""
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score as ap, roc_auc_score as auc

from moment.genes import GeneNamespace


def main(tool, scores, col, hgnc, wd, labels, preds, out, sign=1.0):
    ns = GeneNamespace(hgnc, wd)
    S = pd.read_csv(scores, sep="\t")
    h = pd.Series(ns.resolve([None] * len(S), S["gene_symbol"], tool), dtype="string")
    S = pd.DataFrame({"hgnc_id": pd.to_numeric(h.str[5:], errors="coerce"), "tool": float(sign) * S[col]}).dropna().groupby("hgnc_id").mean()
    P, L = pd.read_parquet(preds), pd.read_parquet(labels).set_index("hgnc_id")
    rng = np.random.default_rng(20261217); rows = []
    for T in sorted(P["cut"].unique()):
        a = P[(P.cut == T) & (P["head"] == "moi_ad")].set_index("hgnc_id")["p"]; r = P[(P.cut == T) & (P["head"] == "moi_ar")].set_index("hgnc_id")["p"]
        d = pd.DataFrame({"p_ad": a, "p_ar": r}).dropna(); d["moment"] = d.p_ad / (d.p_ad + d.p_ar)
        d = d.join(L[["label_ad", "label_ar", "label_xl", "label_mt"]])
        d = d[(d.label_ad ^ d.label_ar) & ~d.label_xl & ~d.label_mt]; d["y"] = d.label_ad.astype(int); n0 = len(d); d = d.join(S, how="inner")
        y, m, o = d.y.to_numpy(), d.moment.to_numpy(), d.tool.to_numpy(); da, dp = [], []
        for _ in range(1000):
            i = rng.integers(0, len(y), len(y))
            if y[i].min() != y[i].max():
                da.append(auc(y[i], m[i]) - auc(y[i], o[i])); dp.append(ap(y[i], m[i]) - ap(y[i], o[i]))
        rows.append((T, n0, len(d), int(y.sum()), auc(y, m), auc(y, o), *np.percentile(da, [2.5, 97.5]), ap(y, m), ap(y, o), *np.percentile(dp, [2.5, 97.5])))
    R = pd.DataFrame(rows, columns=["cut", "n_AD_or_AR_genes", "n_both", "AD_pos", "AUROC_MOMENT", "AUROC_tool", "dAUROC_lo", "dAUROC_hi", "AUPRC_MOMENT", "AUPRC_tool", "dAUPRC_lo", "dAUPRC_hi"]).round(3)
    R.to_csv(out, sep="\t", index=False); print(tool); print(R.to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:9], *(float(x) for x in sys.argv[9:10]))
