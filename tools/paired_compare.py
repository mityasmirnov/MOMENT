"""Paired comparison of two training runs on the same folds (feature sets), with the adoption rule fixed in the preregistration.

python tools/paired_compare.py <baseline_run_dir> <new_run_dir> <out.tsv>
Per question: AUPRC of the out-of-fold predictions averaged over repeats (same genes), gene bootstrap (2,000) of the difference, Holm adjustment over
the questions. Rule: adopt only if a Holm-significant gain exists AND the largest gain >= 0.01 AND no question loses more than 0.005.
"""
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score as ap, roc_auc_score as auc


def main(a_dir, b_dir, out):
    A = pd.read_parquet(f"{a_dir}/oof_predictions.parquet"); B = pd.read_parquet(f"{b_dir}/oof_predictions.parquet")
    rng = np.random.default_rng(20261216); rows = []
    for h in A["head"].unique():
        if h not in set(B["head"]):
            continue
        a = A[A["head"] == h].groupby("hgnc_id").agg(y=("y", "first"), p1=("p", "mean")); b = B[B["head"] == h].groupby("hgnc_id")["p"].mean().rename("p2")
        d = a.join(b, how="inner").dropna(); y, p1, p2 = d.y.to_numpy(), d.p1.to_numpy(), d.p2.to_numpy(); diffs = []
        for _ in range(2000):
            i = rng.integers(0, len(y), len(y))
            if y[i].min() != y[i].max():
                diffs.append(ap(y[i], p2[i]) - ap(y[i], p1[i]))
        diffs = np.array(diffs); obs = ap(y, p2) - ap(y, p1)
        rows.append([h, len(y), ap(y, p1), ap(y, p2), obs, *np.percentile(diffs, [2.5, 97.5]), 2 * min((diffs <= 0).mean(), (diffs >= 0).mean()), auc(y, p2) - auc(y, p1)])
    R = pd.DataFrame(rows, columns=["head", "n", "auprc_base", "auprc_new", "d_auprc", "lo", "hi", "p_boot", "d_auroc"])
    order = R.p_boot.argsort().to_numpy(); m = len(R); holm = np.zeros(m); run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * R.p_boot.iloc[i])); holm[i] = run
    R["p_holm"] = holm; R = R.round(4); R.to_csv(out, sep="\t", index=False); print(R.to_string(index=False))
    gain = ((R.p_holm < 0.05) & (R.d_auprc > 0)).any()
    print(f"max gain {R.d_auprc.max():.4f}; min {R.d_auprc.min():.4f}; Holm-significant gain {bool(gain)}; ADOPT {bool(gain and R.d_auprc.max() >= 0.01 and R.d_auprc.min() > -0.005)}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
