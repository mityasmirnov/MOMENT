"""Compare MechPredict (Badonyi & Marsh 2024, published gene scores) with MOMENT on dominant genes it was not trained on.

python tools/compare_mechpredict.py <badonyi_marsh predictions dir> <hgnc.txt> <withdrawn.txt> <labels.parquet> <run_dir> <out.tsv>
Genes: curated autosomal dominant with exactly one curated mechanism (LoF, GoF or DN), not in any MechPredict training set. Three tasks (DN vs LoF, GoF vs LoF,
LoF vs non-LoF); MOMENT's score is the out-of-fold p of the matching head (a gene is never scored by a model that saw its label); same genes for both tools;
paired gene bootstrap (1,000).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score as ap, roc_auc_score as auc

from moment.genes import GeneNamespace


def main(pred_dir, hgnc, wd, labels, run_dir, out):
    ns = GeneNamespace(hgnc, wd); P = Path(pred_dir); T = {}
    for k, f, c in (("dn", "pdn_svm_poly_2023-07-25.tsv", "pDN"), ("gof", "pgof_svm_poly_2023-07-25.tsv", "pGOF"), ("lof", "plof_svm_poly_2023-07-28.tsv", "pLOF")):
        S = pd.read_csv(P / f, sep="\t"); h = pd.Series(ns.resolve([None] * len(S), S["gene"], "MechPredict"), dtype="string")
        T[k] = pd.DataFrame({"hgnc_id": pd.to_numeric(h.str[5:], errors="coerce"), "tool": S[c], "train": S[S.columns[-1]]}).dropna(subset=["hgnc_id"]).groupby("hgnc_id").agg(tool=("tool", "mean"), train=("train", "max"))
    L = pd.read_parquet(labels).set_index("hgnc_id"); O = pd.read_parquet(f"{run_dir}/oof_predictions.parquet")
    M = {k: O[O["head"] == f"mech_{k}"].groupby("hgnc_id")["p"].mean() for k in ("dn", "gof", "lof")}
    one = (L.label_mech_lof.astype(int) + L.label_mech_gof.astype(int) + L.label_mech_dn.astype(int)) == 1
    base = L.index[one & L.label_ad & ~L.label_xl]
    train = pd.concat([T[k]["train"] for k in T], axis=1).max(axis=1).reindex(base).fillna(0) > 0
    genes = base[~train.to_numpy()]
    tasks = (("DN-only vs LoF-only", "dn", lambda g: L.loc[g, "label_mech_dn"], lambda g: L.loc[g, "label_mech_dn"] | L.loc[g, "label_mech_lof"]),
             ("GoF-only vs LoF-only", "gof", lambda g: L.loc[g, "label_mech_gof"], lambda g: L.loc[g, "label_mech_gof"] | L.loc[g, "label_mech_lof"]),
             ("LoF-only vs non-LoF (DN or GoF only)", "lof", lambda g: L.loc[g, "label_mech_lof"], lambda g: L.loc[g, "label_mech_lof"] | L.loc[g, "label_mech_dn"] | L.loc[g, "label_mech_gof"]))
    rng = np.random.default_rng(20261217); rows = []
    for name, k, pos, universe in tasks:
        g = genes[universe(genes).to_numpy().astype(bool)]
        d = pd.DataFrame({"y": pos(g).astype(int)}).join(M[k].rename("moment")).join(T[k]["tool"]).dropna()
        y, a, b = d.y.to_numpy(), d.moment.to_numpy(), d.tool.to_numpy(); df = []
        for _ in range(1000):
            i = rng.integers(0, len(y), len(y))
            if y[i].min() != y[i].max():
                df.append(auc(y[i], a[i]) - auc(y[i], b[i]))
        rows.append((name, len(d), int(y.sum()), auc(y, a), auc(y, b), *np.percentile(df, [2.5, 97.5]), ap(y, a), ap(y, b)))
    R = pd.DataFrame(rows, columns=["task", "n_genes", "n_pos", "AUROC_MOMENT", "AUROC_MechPredict", "dlo", "dhi", "AUPRC_MOMENT", "AUPRC_MechPredict"]).round(3)
    R.to_csv(out, sep="\t", index=False); print(R.to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:7])
