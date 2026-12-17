"""Aggregate per-variant scores of published tools to one row per gene (rule fixed before the comparison).

python tools/aggregate_variant_scores.py moipred <MOI-Pred_hg38_allchr.txt.gz> <out.tsv>
python tools/aggregate_variant_scores.py maverick <MaverickResults_allSNVs_GRCh38LiftOver.txt.gz> <out.tsv>
python tools/aggregate_variant_scores.py logofunc <LoGoFuncVotingEnsemble_metadata_preds_final.csv.gz> <out.tsv>

MOI-Pred and MAVERICK: per gene the median over missense variants of (P(dominant) - P(recessive)), plus the means and the number of variants.
MAVERICK variants are de-duplicated within each chunk of rows on (chr, pos, ref, alt, gene) and restricted to nonsynonymous SNVs.
LoGoFunc: per gene the mean pGoF and pLoF and the mean of their difference over canonical missense variants.
"""
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

SPEC = {
    "moipred": dict(sep="\t", gene="gene", a="Dominant_probability", b="Recessive_probability", keys=None, filt=None),
    "maverick": dict(sep="\t", gene="geneName", a="Maverick_DomScore", b="Maverick_RecScore", keys=["hg38_chr", "hg38_pos(1-based)", "ref", "alt"], filt=("varType", "nonsynonymous SNV")),
    "logofunc": dict(sep="\t", gene="SYMBOL", a="LoGoFunc_GOF", b="LoGoFunc_LOF", keys=None, filt=None),
}


def aggregate(tool, path, out, chunksize=2_000_000):
    sp = SPEC[tool]
    cols = [sp["gene"], sp["a"], sp["b"]] + (sp["keys"] or []) + ([sp["filt"][0]] if sp["filt"] else [])
    diffs, sa, sb, n = defaultdict(list), defaultdict(float), defaultdict(float), defaultdict(int)
    for ch in pd.read_csv(path, sep=sp["sep"], usecols=cols, chunksize=chunksize, low_memory=False):
        if sp["filt"]:
            ch = ch[ch[sp["filt"][0]] == sp["filt"][1]]
        if sp["keys"]:  # repeated rows of one variant are adjacent in the file: drop them within each chunk (no global set, bounded memory)
            ch = ch.drop_duplicates(subset=sp["keys"] + [sp["gene"]])
        ch = ch.dropna(subset=[sp["gene"], sp["a"], sp["b"]])
        a, b = ch[sp["a"]].to_numpy(float), ch[sp["b"]].to_numpy(float)
        g = ch[sp["gene"]].astype(str).to_numpy()
        df = pd.DataFrame({"g": g, "a": a, "b": b, "d": (a - b).astype("float32")})
        for gene, s in df.groupby("g"):
            diffs[gene].append(s["d"].to_numpy()); sa[gene] += s["a"].sum(); sb[gene] += s["b"].sum(); n[gene] += len(s)
    rows = [(g, n[g], sa[g] / n[g], sb[g] / n[g], float(np.median(np.concatenate(diffs[g])))) for g in diffs]
    A, B = ("dominant", "recessive") if tool != "logofunc" else ("gof", "lof")
    pd.DataFrame(rows, columns=["gene_symbol", "n_variants", f"mean_{A}", f"mean_{B}", f"median_{A}_minus_{B}"]).to_csv(out, sep="\t", index=False)
    print(tool, "genes:", len(rows), "variants:", sum(n.values()))


if __name__ == "__main__":
    aggregate(*sys.argv[1:4])
