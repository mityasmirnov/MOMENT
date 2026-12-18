"""Ablation feature table: a base feature set + per-gene aggregates of the variant-level tools (label-derived arm).

python tools/make_ablation_features.py <base features.parquet> <base COLUMNS.tsv> <gene score dir> <hgnc.txt> <withdrawn.txt> <out dir>
The tool columns are tagged 'label-free' ONLY inside this ablation (so the training loop uses them) and carry the family 'variant tools (label-derived ablation)':
they come from models trained on disease-gene labels and must never enter a headline set.
"""
import sys
from pathlib import Path

import pandas as pd

from moment.genes import GeneNamespace

TOOLS = {"moipred": ("vt_moipred", ["mean_dominant", "mean_recessive", "median_dominant_minus_recessive"]),
         "maverick": ("vt_maverick", ["mean_dominant", "mean_recessive", "median_dominant_minus_recessive"]),
         "logofunc": ("vt_logofunc", ["mean_gof", "mean_lof", "median_gof_minus_lof"])}


def main(base, cols, score_dir, hgnc, wd, out):
    ns = GeneNamespace(hgnc, wd); out = Path(out); out.mkdir(parents=True, exist_ok=True)
    F = pd.read_parquet(base); C = pd.read_csv(cols, sep="\t"); add, rows = [], []
    for t, (pre, keep) in TOOLS.items():
        f = Path(score_dir) / f"{t}.tsv"
        if not f.exists():
            print("missing", f); continue
        S = pd.read_csv(f, sep="\t")
        h = pd.Series(ns.resolve([None] * len(S), S["gene_symbol"], t), dtype="string")
        X = S[keep].copy(); X.columns = [f"{pre}_{c}" for c in keep]
        X["hgnc_id"] = pd.to_numeric(h.str[5:], errors="coerce"); add.append(X.dropna(subset=["hgnc_id"]).assign(hgnc_id=lambda d: d.hgnc_id.astype(int)).groupby("hgnc_id").mean())
        rows += [{"column": c, "family": "variant tools (label-derived ablation)", "source": f"{t} per-gene aggregate", "leakage_tag": "label-free", "non_missing_genes": int(X[c].notna().sum())} for c in X.columns if c != "hgnc_id"]
    F["hgnc_id"] = F["hgnc_id"].astype(int)
    T = F.merge(pd.concat(add, axis=1).reset_index(), on="hgnc_id", how="left")
    T.to_parquet(out / "features.parquet", index=False)
    pd.concat([C, pd.DataFrame(rows)], ignore_index=True).to_csv(out / "COLUMNS.tsv", sep="\t", index=False)
    print(T.shape, [r["column"] for r in rows])


if __name__ == "__main__":
    main(*sys.argv[1:7])
