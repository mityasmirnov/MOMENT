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


def _accession_genes(localisation_tsv, genes):
    """UniProt accession -> approved HGNC id (int) via the primary gene name of the UniProt table."""
    u = pd.read_csv(localisation_tsv, sep="\t", usecols=["Entry", "Gene Names (primary)"], dtype=str)
    k = _key(genes, [None] * len(u), u["Gene Names (primary)"], "UniProt gene names")
    return dict(zip(u["Entry"], k))


def complexes(complex_portal_tsv, localisation_tsv, genes):
    """Complex Portal membership per gene (human complexes): number of complexes, size of the largest, number of distinct
    partner proteins, and whether the protein occurs with stoichiometry >= 2 in any complex (homo-oligomer; the classic setting
    for dominant-negative effects, Badonyi & Marsh 2024). 0 = in no curated complex."""
    import re
    acc = _accession_genes(localisation_tsv, genes)
    c = pd.read_csv(complex_portal_tsv, sep="\t", usecols=[0, 4], dtype=str)
    rows = []
    for cid, members in zip(c.iloc[:, 0], c.iloc[:, 1].fillna("")):
        parts = [(m.group(1).split("-")[0], int(m.group(2))) for m in (re.match(r"([OPQ][0-9][A-Z0-9]{3}[0-9](?:-\d+)?|[A-NR-Z][0-9][A-Z][A-Z0-9]{2}[0-9](?:[A-Z][A-Z0-9]{2}[0-9])?(?:-\d+)?)\((\d+)\)", x) for x in members.split("|")) if m]
        for a, st in parts:
            g = acc.get(a)
            if g is not None and not pd.isna(g):
                rows.append((int(g), cid, len({x for x, _ in parts}), st, [x for x, _ in parts if x != a]))
    d = pd.DataFrame(rows, columns=["hgnc_id", "cid", "size", "stoich", "partners"])
    d["homomer"] = (d["stoich"] >= 2).astype(float)
    g = d.groupby("hgnc_id").agg(cx_n_complexes=("cid", "nunique"), cx_max_size=("size", "max"), cx_homomer=("homomer", "max"))
    g["cx_n_partners"] = d.groupby("hgnc_id")["partners"].apply(lambda s: len({p for l in s for p in l}))
    return g


def protein_properties(localisation_tsv, genes):
    """UniProt subcellular-location flags (nucleus, cytoplasm, membrane, secreted, ER, Golgi, mitochondrion, peroxisome, lysosome,
    cilium, cytoskeleton), number of compartments, transit-peptide flag, log protein length, number of named isoforms."""
    import re
    u = pd.read_csv(localisation_tsv, sep="\t", dtype=str)
    loc = u["Subcellular location [CC]"].fillna("").str.lower()
    pats = {"nucleus": "nucle", "cytoplasm": "cytoplasm|cytosol", "membrane": "membrane", "secreted": "secreted|extracellular", "er": "endoplasmic reticulum",
            "golgi": "golgi", "mito": "mitochondri", "peroxisome": "peroxisom", "lysosome": "lysosom", "cilium": "cilium|flagell|centrosome", "cytoskeleton": "cytoskelet|microtubule|actin"}
    out = pd.DataFrame({f"prot_loc_{k}": loc.str.contains(v).astype(float) for k, v in pats.items()})
    out["prot_n_compartments"] = out.sum(axis=1)
    out["prot_transit_peptide"] = u["Transit peptide"].fillna("").ne("").astype(float)
    out["prot_log_length"] = np.log(pd.to_numeric(u["Length"], errors="coerce"))
    out["prot_n_named_isoforms"] = pd.to_numeric(u["Alternative products (isoforms)"].fillna("").str.extract(r"Named isoforms=(\d+)")[0], errors="coerce").fillna(1)
    out["hgnc_id"] = _key(genes, [None] * len(u), u["Gene Names (primary)"], "UniProt properties")
    return _collapse(out)


def topology_basic(A, P):
    """Per-node graph columns from the combined adjacency A and the physical adjacency P (symmetric, 0/1, no self loops, scipy sparse):
    ppi_physical_log1p_degree = log(1 + physical degree); ppi_clustering = triangles / (k (k - 1) / 2), NaN when k < 2;
    ppi_mean_neighbour_log_degree = log(1 + sum of neighbour degrees / k), NaN when k = 0. The Rust core reproduces exactly these three."""
    deg = np.asarray(A.sum(axis=1)).ravel()
    tri = np.asarray(A.multiply(A @ A).sum(axis=1)).ravel() / 2
    possible = deg * (deg - 1) / 2
    return pd.DataFrame({"ppi_physical_log1p_degree": np.log1p(np.asarray(P.sum(axis=1)).ravel()),
                         "ppi_clustering": np.where(possible > 0, tri / np.maximum(possible, 1), np.nan),
                         "ppi_mean_neighbour_log_degree": np.where(deg > 0, np.log1p((A @ deg) / np.maximum(deg, 1)), np.nan)})


def interactome_topology(links_gz, physical_gz, info_gz, genes, min_score=700, dim=8):
    """Label-free graph features from STRING v12 (combined >= 700 and physical >= 700): physical degree, clustering coefficient,
    mean neighbour degree, and a spectral embedding (top singular vectors of the normalised adjacency) of the combined network."""
    from scipy import sparse
    from scipy.sparse.linalg import svds
    info = pd.read_csv(info_gz, sep="\t", usecols=[0, 1], names=["protein", "symbol"], header=0, compression="gzip")
    idx = {p: i for i, p in enumerate(info["protein"])}
    def adj(path):
        r, c = [], []
        for ch in pd.read_csv(path, sep=" ", compression="gzip", chunksize=2_000_000):
            ch = ch[ch["combined_score"] >= min_score]
            r.append(ch["protein1"].map(idx).to_numpy()); c.append(ch["protein2"].map(idx).to_numpy())
        r, c = np.concatenate(r), np.concatenate(c)
        ok = ~(np.isnan(r.astype(float)) | np.isnan(c.astype(float)))
        A = sparse.coo_matrix((np.ones(ok.sum()), (r[ok].astype(int), c[ok].astype(int))), shape=(len(idx),) * 2).tocsr()
        A = ((A + A.T) > 0).astype(float); A.setdiag(0); A.eliminate_zeros()
        return A
    A, P = adj(links_gz), adj(physical_gz)
    out = topology_basic(A, P)
    deg = np.asarray(A.sum(axis=1)).ravel()
    d = 1 / np.sqrt(np.maximum(deg, 1))
    N = sparse.diags(d) @ A @ sparse.diags(d)
    U, S, _ = svds(N, k=dim, random_state=0)
    for j in range(dim):
        out[f"ppi_spectral{j + 1}"] = U[:, j] * np.sqrt(S[j])
    out["hgnc_id"] = _key(genes, [None] * len(info), info["symbol"], "STRING topology")
    return _collapse(out)


def utr_conservation(gff3_gz, phylop_bw, genes, promoter_bp=1000):
    """Mean phyloP (100-way, GRCh38) over the 5' UTR, 3' UTR, coding sequence and the 1 kb promoter upstream of the transcription start,
    for the Ensembl canonical transcript of each gene (Ensembl 116 GFF3). DOMINO's TSS conservation and Saadat's 5'UTR / non-coding
    conservation, extended to the 3' UTR."""
    import pyBigWig
    tx, rec = {}, {"five_prime_UTR": {}, "three_prime_UTR": {}, "CDS": {}}
    import gzip
    with gzip.open(gff3_gz, "rt") as f:
        for line in f:
            if line[0] == "#":
                continue
            p = line.rstrip("\n").split("\t")
            if len(p) < 9:
                continue
            if p[2] in ("mRNA", "transcript") and "Ensembl_canonical" in p[8]:
                a = dict(kv.split("=", 1) for kv in p[8].split(";") if "=" in kv)
                tx[a["ID"].replace("transcript:", "")] = (a["Parent"].replace("gene:", ""), p[0], p[6], int(p[3]), int(p[4]))
            elif p[2] in rec:
                par = [kv[7:] for kv in p[8].split(";") if kv.startswith("Parent=")]
                if par:
                    rec[p[2]].setdefault(par[0].replace("transcript:", ""), []).append((int(p[3]) - 1, int(p[4])))
    bw = pyBigWig.open(phylop_bw)
    sizes = bw.chroms()
    def mean(chrom, ivs):
        c = "chr" + chrom if "chr" + chrom in sizes else chrom
        if c not in sizes:
            return np.nan
        tot = n = 0.0
        for a, b in ivs:
            v = bw.stats(c, max(a, 0), min(b, sizes[c]), type="mean", exact=True)[0]
            if v is not None:
                tot += v * (b - a); n += b - a
        return tot / n if n else np.nan
    rows = []
    for t, (gene, chrom, strand, s0, e0) in tx.items():
        tss = s0 - 1 if strand == "+" else e0
        prom = [(max(tss - promoter_bp, 0), tss)] if strand == "+" else [(tss, tss + promoter_bp)]
        rows.append({"ensg": gene, "utr_phylop_5utr": mean(chrom, rec["five_prime_UTR"].get(t, [])), "utr_phylop_3utr": mean(chrom, rec["three_prime_UTR"].get(t, [])),
                     "utr_phylop_cds": mean(chrom, rec["CDS"].get(t, [])), "utr_phylop_promoter": mean(chrom, prom)})
    d = pd.DataFrame(rows)
    d["hgnc_id"] = _key(genes, d.pop("ensg"), None, "Ensembl canonical transcripts")
    return _collapse(d)


def uniprot_feature_table(path, localisation_tsv, genes, prefix, drop=()):
    """A per-protein feature table keyed by UniProt accession (first column 'uniprot_ids') mapped to approved HGNC genes.
    Columns are prefixed; text columns and `drop` are skipped; proteins sharing a gene are averaged."""
    d = pd.read_csv(path, sep="\t", dtype={"uniprot_ids": str})
    acc = _accession_genes(localisation_tsv, genes)
    key = d["uniprot_ids"].str.split(";").str[0].map(acc)
    X = d.drop(columns=["uniprot_ids"] + [c for c in drop if c in d]).apply(pd.to_numeric, errors="coerce")
    X = X.loc[:, X.notna().any()]
    X.columns = [f"{prefix}{c}" for c in X.columns]
    X["hgnc_id"] = pd.to_numeric(key, errors="coerce").astype("Int64")
    return _collapse(X)


def string_gene_edges(links_gz, info_gz, genes, min_score=700):
    """Gene-level STRING edges as an (n, 2) int array of HGNC ids (combined score >= min_score; unmapped proteins dropped; each pair once)."""
    info = pd.read_csv(info_gz, sep="\t", usecols=[0, 1], names=["protein", "symbol"], header=0, compression="gzip")
    h = _key(genes, [None] * len(info), info["symbol"], "STRING gene edges")
    gid = dict(zip(info["protein"], h))
    out = []
    for ch in pd.read_csv(links_gz, sep=" ", compression="gzip", chunksize=2_000_000):
        ch = ch[ch["combined_score"] >= min_score]
        a, b = ch["protein1"].map(gid), ch["protein2"].map(gid)
        ok = a.notna() & b.notna()
        a, b = a[ok].astype(int).to_numpy(), b[ok].astype(int).to_numpy()
        out.append(np.column_stack([np.minimum(a, b), np.maximum(a, b)]))
    e = np.unique(np.concatenate(out), axis=0)
    return e[e[:, 0] != e[:, 1]]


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
          riboseq_bed=None, utrannotator_txt=None, complex_portal=None, localisation_tsv=None, string_physical=None, gff3=None, phylop_bw=None,
          domino_inputs=None, mechpredict_features=None, protein_properties_family=True):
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
    if complex_portal and localisation_tsv:
        add(complexes(complex_portal, localisation_tsv, genes), "protein complexes", "Complex Portal (human)")
    if localisation_tsv and protein_properties_family:
        add(protein_properties(localisation_tsv, genes), "protein properties", "UniProt subcellular location, length, isoforms")
    if string_links and string_physical and string_info:
        add(interactome_topology(string_links, string_physical, string_info, genes), "interactome topology", "STRING v12 (combined and physical >= 700)")
    if gff3 and phylop_bw:
        add(utr_conservation(gff3, phylop_bw, genes), "UTR / promoter conservation", "phyloP 100-way (UCSC hg38), Ensembl 116 canonical transcripts")
    if domino_inputs and localisation_tsv:
        add(uniprot_feature_table(domino_inputs, localisation_tsv, genes, "dom_", drop=("phylop_5utr",)), "DOMINO inputs", "DOMINO published inputs (via the Saadat and Fellay archive)")
    if mechpredict_features and localisation_tsv:
        add(uniprot_feature_table(mechpredict_features, localisation_tsv, genes, "mp_", drop=("shet",)), "MechPredict structure / evolution", "Badonyi and Marsh 2024 features (via the Saadat and Fellay archive)")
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
    for c in [c for c in T.columns if c.startswith(("cx_", "prot_loc_"))]:
        T[c] = T[c].fillna(0.0)  # in no curated complex / no annotated compartment
    for c in [c for c in T.columns if c.startswith(("orf_n_", "orf_longest_"))] + [c for c in T.columns if c == "utrannotator_log1p_uorfs"]:
        T[c] = T[c].fillna(0.0)  # none detected / none predicted
    T.to_parquet(out_parquet, index=False)
    cols = [c for c in T.columns if c != "hgnc_id"]
    pd.DataFrame({"column": cols, "family": [fam.get(c, "") for c in cols], "source": [src.get(c, "") for c in cols],
                  "leakage_tag": [tag.get(c, "label-free") for c in cols],
                  "non_missing_genes": [int(T[c].notna().sum()) for c in cols]}).to_csv(out_columns, sep="\t", index=False)
    return T
