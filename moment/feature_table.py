"""MOMENT gene feature table: one row per approved HGNC gene, every column with a family and a leakage tag.

Leakage tags (see moment.features): label-free columns form the headline model; label-derived columns (models trained
on curated disease genes, e.g. OMELET's XGB stage, pHaplo / pTriplo, PEPPER, DOMINO) are ablation arms only; label-source
columns (curated databases) are never features. Location (chrX / chrY / mtDNA / MitoCarta) is a feature, never a label.

Inputs are public files (paths given by the caller):
- gnomAD v2.1.1 LoF metrics by gene (pLI, pRec, pNull, missense / synonymous z, LOEUF, CDS length, exons, gene length);
- s_het posterior means (gnomAD v4 flagship repository, Figure 3 data);
- GeneBayes gene features (gnomAD v4 flagship repository, Figure 5 data): conservation, structure, regulation, GO,
  protein embedding, expression and co-expression; wide blocks are reduced to principal components;
- GENCODE Ribo-seq ORF catalogue (uORF / uoORF / dORF / doORF / intORF counts) and UTRannotator uORF counts per gene;
- MitoCarta 3.0 membership; STRING v12 protein interaction degree (combined score >= 700);
- an optional gene-prior table with its column dictionary (only columns whose tag starts with an allowed tag are taken).
"""
import gzip
from pathlib import Path

import numpy as np
import pandas as pd

from moment.features import pca32

LABEL_DERIVED_OVERRIDE = {"con_omelet_xgb": "label-derived (fitted to the PEPPER literature score)"}
PCA_BLOCKS = {"human": 16, "mouse": 16, "protdim": 16, "coexp": 8}  # GeneBayes wide blocks -> n PCs


def _key(genes, ids, symbols=None, name=""):
    """Approved HGNC ids as integers (nullable)."""
    r = pd.Series(genes.resolve(ids, symbols, name), dtype="string")
    return pd.to_numeric(r.str[5:], errors="coerce").astype("Int64")


def _collapse(df):
    """One row per gene: mean of duplicated rows."""
    return df.dropna(subset=["hgnc_id"]).groupby("hgnc_id").mean(numeric_only=True)


def gnomad_v2(path, genes):
    cols = ["gene", "gene_id", "pLI", "pRec", "pNull", "mis_z", "syn_z", "oe_lof_upper", "cds_length", "num_coding_exons", "gene_length"]
    d = pd.read_csv(path, sep="\t", usecols=cols, compression="gzip")
    out = d.drop(columns=["gene", "gene_id"]).add_prefix("gnomad2_")
    out["hgnc_id"] = _key(genes, d["gene_id"], d["gene"], "gnomAD v2.1.1")
    return _collapse(out)


def shet(path, genes):
    d = pd.read_csv(path, sep="\t")
    out = pd.DataFrame({"shet_mean": d["arith_mean"], "shet_geom_mean": d["geom_mean"], "hgnc_id": _key(genes, d["ENS_ID"], name="s_het")})
    return _collapse(out)


def genebayes(path, genes):
    d = pd.read_csv(path, sep="\t", compression="gzip", low_memory=False)
    key = _key(genes, d["ensg"], None, "GeneBayes")
    X = d.drop(columns=[c for c in ("hgnc", "ensg", "chrom") if c in d]).apply(pd.to_numeric, errors="coerce")
    fam = X.columns.to_series().str.extract(r"^([A-Za-z]+)")[0]
    parts, names = [], {}
    for block, k in PCA_BLOCKS.items():
        cols = X.columns[fam == block]
        if len(cols):
            pcs = pca32(X[cols].to_numpy(dtype=float), k=min(k, len(cols)))
            p = pd.DataFrame(pcs, columns=[f"gb_{block}_pc{i + 1}" for i in range(pcs.shape[1])], index=X.index)
            parts.append(p)
            names.update({c: f"genebayes {block} (PCA)" for c in p.columns})
    rest = X.loc[:, ~fam.isin(list(PCA_BLOCKS))]
    rest.columns = ["gb_" + c for c in rest.columns]
    names.update({c: "genebayes go" if c.startswith("gb_GO:") else "genebayes" for c in rest.columns})
    out = pd.concat([rest] + parts, axis=1)
    out["hgnc_id"] = key
    return _collapse(out), names


def mitocarta(path, genes):
    d = pd.read_csv(path, sep="\t", dtype=str)
    sym = next(c for c in d.columns if c.lower() == "symbol")
    ens = next((c for c in d.columns if "ensembl" in c.lower()), None)
    k = _key(genes, d[ens].str.split("|").str[0] if ens else [None] * len(d), d[sym], "MitoCarta")
    return pd.DataFrame({"hgnc_id": k.dropna().unique(), "loc_mitocarta": 1.0}).set_index("hgnc_id")


def string_degree(links_gz, info_gz, genes, min_score=700):
    info = pd.read_csv(info_gz, sep="\t", usecols=[0, 1], names=["protein", "symbol"], header=0, compression="gzip")
    deg = pd.Series(0, index=info["protein"], dtype=float)
    for ch in pd.read_csv(links_gz, sep=" ", compression="gzip", chunksize=2_000_000):
        ch = ch[ch["combined_score"] >= min_score]
        deg = deg.add(ch["protein1"].value_counts(), fill_value=0)  # links are listed in both directions
    out = pd.DataFrame({"ppi_string_degree": np.log1p(deg.reindex(info["protein"]).to_numpy()),
                        "hgnc_id": _key(genes, [None] * len(info), info["symbol"], "STRING")})
    return _collapse(out)


ORF_COLS = ["chrom", "start", "end", "name", "score", "strand", "thickStart", "thickEnd", "rgb", "blockCount", "blockSizes", "blockStarts", "name2",
            "cdsStartStat", "cdsEndStat", "exonFrames", "orf_type", "gene_id", "gene_name", "gene_type", "transcript_biotype", "sequence",
            "transcript_ids", "all_gene_ids", "replicated", "ref_studies"]


def riboseq_orfs(bed, genes):
    """Per-gene counts of GENCODE Ribo-seq ORFs (Mudge et al. 2022 consensus set, GENCODE v35): by ORF type, how many were
    replicated in more than one study, and the longest uORF / uoORF (amino acids). 0 = none detected in the published studies
    (detection depends on expression in the cell types studied)."""
    b = pd.read_csv(bed, sep="\t", header=None, names=ORF_COLS)
    b["hgnc_id"] = _key(genes, b["gene_id"], b["gene_name"], "Ribo-seq ORFs")
    b["aa"] = b["sequence"].str.len()
    up = b["orf_type"].isin(["uORF", "uoORF"])
    out = pd.DataFrame({"hgnc_id": b["hgnc_id"]})
    for t in ("uORF", "uoORF", "dORF", "doORF", "intORF"):
        out[f"orf_n_{t}"] = (b["orf_type"] == t).astype(float)
    out["orf_n_other_ncRNA"] = b["orf_type"].isin(["lncRNA", "processed_transcript"]).astype(float)
    out["orf_n_replicated"] = (b["replicated"] == "yes").astype(float)
    out["orf_n_replicated_upstream"] = (up & (b["replicated"] == "yes")).astype(float)
    g = out.dropna(subset=["hgnc_id"]).groupby("hgnc_id").sum()
    g["orf_longest_upstream_aa"] = b[up].dropna(subset=["hgnc_id"]).groupby("hgnc_id")["aa"].max().reindex(g.index).fillna(0)
    return g


def utrannotator_uorfs(txt, genes):
    """Per-gene number of candidate uORFs in 5' UTRs (UTRannotator table, GRCh38), log1p."""
    u = pd.read_csv(txt, sep="\t", usecols=["gene"])
    n = u["gene"].value_counts()
    out = pd.DataFrame({"utrannotator_log1p_uorfs": np.log1p(n.to_numpy()), "hgnc_id": _key(genes, [None] * len(n), n.index, "UTRannotator")})
    return _collapse(out)


def location(complete_set):
    H = pd.read_csv(complete_set, sep="\t", dtype=str, usecols=["hgnc_id", "status", "location"])
    H = H[H.status == "Approved"]
    loc = H["location"].fillna("")
    out = pd.DataFrame({"hgnc_id": pd.to_numeric(H["hgnc_id"].str[5:]).astype("Int64"),
                        "loc_chrX": loc.str.match(r"^X[pq]|^X$").astype(float), "loc_chrY": loc.str.match(r"^Y[pq]|^Y$").astype(float),
                        "loc_mtDNA": loc.str.startswith("mitochondria").astype(float)})
    return out.set_index("hgnc_id")


def gene_priors(parquet, columns_tsv, allowed=("label-free",)):
    C = pd.read_csv(columns_tsv, sep="\t")
    C["leakage_tag"] = C["column"].map(LABEL_DERIVED_OVERRIDE).fillna(C["leakage_tag"])
    num = C[C["leakage_tag"].astype(str).str.startswith(tuple(allowed))]["column"].tolist()
    d = pd.read_parquet(parquet, columns=["hgnc_id"] + num)
    d["hgnc_id"] = pd.to_numeric(d["hgnc_id"].astype("string").str.extract(r"(\d+)")[0], errors="coerce").astype("Int64")
    d = d.drop(columns=[c for c in num if not pd.api.types.is_numeric_dtype(d[c])])  # e.g. *_max_tissue names
    return _collapse(d), dict(zip(C["column"], C["leakage_tag"])), dict(zip(C["column"], C["source"]))


def build(genes, out_parquet, out_columns, hgnc_complete_set, gnomad_v2_metrics=None, shet_txt=None, genebayes_tsv=None,
          mitocarta_tsv=None, string_links=None, string_info=None, priors_parquet=None, priors_columns=None,
          riboseq_bed=None, utrannotator_txt=None):
    parts, fam, tag, src = [location(hgnc_complete_set)], {}, {}, {}
    fam.update({c: "location" for c in parts[0].columns})
    def add(df, family, source, leak="label-free"):
        parts.append(df); fam.update({c: family for c in df.columns}); src.update({c: source for c in df.columns}); tag.update({c: leak for c in df.columns})
    src.update({c: "HGNC location" for c in parts[0].columns}); tag.update({c: "label-free" for c in parts[0].columns})
    if gnomad_v2_metrics:
        add(gnomad_v2(gnomad_v2_metrics, genes), "constraint v2 + structure", "gnomAD v2.1.1 LoF metrics")
    if shet_txt:
        add(shet(shet_txt, genes), "selection (s_het)", "s_het (gnomAD v4 flagship repository)")
    if genebayes_tsv:
        gb, names = genebayes(genebayes_tsv, genes)
        add(gb, "genebayes", "GeneBayes gene features (gnomAD v4 flagship repository)"); fam.update(names)
    if mitocarta_tsv:
        add(mitocarta(mitocarta_tsv, genes), "location", "MitoCarta 3.0")
    if string_links and string_info:
        add(string_degree(string_links, string_info, genes), "protein interactions", "STRING v12")
    if riboseq_bed:
        add(riboseq_orfs(riboseq_bed, genes), "UTR / Ribo-seq ORFs", "GENCODE Ribo-seq ORF catalogue (Mudge et al. 2022)")
    if utrannotator_txt:
        add(utrannotator_uorfs(utrannotator_txt, genes), "UTR / Ribo-seq ORFs", "UTRannotator uORF table")
    if priors_parquet and priors_columns:
        P, ptag, psrc = gene_priors(priors_parquet, priors_columns)
        parts.append(P)
        for c in P.columns:
            fam[c] = c.split("_")[0]; tag[c] = ptag.get(c, "label-free"); src[c] = psrc.get(c, "gene priors")
    T = pd.concat(parts, axis=1, join="outer")
    T.index.name = "hgnc_id"
    T = T.reset_index()
    if "loc_mitocarta" in T:
        T["loc_mitocarta"] = T["loc_mitocarta"].fillna(0.0)
    for c in [c for c in T.columns if c.startswith(("orf_n_", "orf_longest_"))] + [c for c in T.columns if c == "utrannotator_log1p_uorfs"]:
        T[c] = T[c].fillna(0.0)  # none detected / none predicted
    T.to_parquet(out_parquet, index=False)
    cols = [c for c in T.columns if c != "hgnc_id"]
    pd.DataFrame({"column": cols, "family": [fam.get(c, "") for c in cols], "source": [src.get(c, "") for c in cols],
                  "leakage_tag": [tag.get(c, "label-free") for c in cols],
                  "non_missing_genes": [int(T[c].notna().sum()) for c in cols]}).to_csv(out_columns, sep="\t", index=False)
    return T
