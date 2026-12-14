"""TOPH label table: one row per HGNC gene, from public curated sources.

MOI labels (AD / AR / XL): a gene is positive for a mode if >= 2 independent sources support it at Moderate or above, or 1 source at Definitive.
Sources: Gene2Phenotype (G2P), each GenCC submitter (G2P's own GenCC copy is not counted twice), PanelApp England / Australia green genes (optional).
Semidominant counts as AD and AR. first_seen_<moi> = earliest qualifying dated evidence (GenCC submission date, PanelApp first-green / first-seen date);
G2P only gives 'date of last review', which is not used as a first-seen date. Genes in no source are UNLABELLED, not negatives.

Mechanism labels (LoF / GoF / DN, multi-label): G2P molecular mechanism (confidence >= moderate) and ClinGen haploinsufficiency score 3 (LoF).
'undetermined' is unlabelled.
"""
from pathlib import Path

import pandas as pd

STRENGTH = {"definitive": 3, "strong": 2, "moderate": 1}
G2P_MOI = {"biallelic_autosomal": ["AR"], "monoallelic_autosomal": ["AD"], "monoallelic_X_hemizygous": ["XL"], "monoallelic_X_heterozygous": ["XL"], "monoallelic_X": ["XL"]}
GENCC_MOI = {"Autosomal dominant": ["AD"], "Autosomal recessive": ["AR"], "X-linked": ["XL"], "X-linked recessive": ["XL"], "Semidominant": ["AD", "AR"]}
MECH = {"loss of function": "lof", "gain of function": "gof", "dominant negative": "dn"}


def hgnc_num(x):
    """'HGNC:1234' / '1234' / 1234 -> 1234 (nullable int)."""
    return pd.to_numeric(pd.Series(x, dtype="string").str.extract(r"(\d+)")[0], errors="coerce").astype("Int64")


def moi_evidence(g2p: pd.DataFrame, gencc: pd.DataFrame, panelapp: pd.DataFrame | None = None) -> pd.DataFrame:
    """Rows of (hgnc_id, moi, source, strength, date)."""
    ev = []
    g = g2p[g2p["confidence"].str.lower().isin(STRENGTH)]
    for h, req, conf in zip(g["hgnc id"], g["allelic requirement"], g["confidence"].str.lower()):
        for m in G2P_MOI.get(req, []):
            ev.append((h, m, "G2P", STRENGTH[conf], pd.NaT))
    s = gencc[(gencc["submitter_title"] != "G2P") & gencc["classification_title"].str.lower().isin(STRENGTH)].copy()
    s["date"] = pd.to_datetime(s["submitted_as_date"].astype(str).str[:10], errors="coerce")
    s.loc[s["date"] > pd.Timestamp.now(), "date"] = pd.NaT  # malformed future years
    for h, moi, sub, cls, d in zip(s["gene_curie"], s["moi_title"], s["submitter_title"], s["classification_title"].str.lower(), s["date"]):
        for m in GENCC_MOI.get(moi, []):
            ev.append((h, m, "GenCC:" + sub, STRENGTH[cls], d))
    if panelapp is not None and len(panelapp):
        p = panelapp[panelapp["confidence_level"].astype(str) == "3"]
        for r in p.itertuples():
            moi = str(r.mode_of_inheritance).upper()
            ms = (["AD"] if "MONOALLELIC" in moi else []) + (["AR"] if "BIALLELIC" in moi else []) + (["XL"] if "X-LINKED" in moi or "X LINKED" in moi else [])
            fg = getattr(r, "first_green", None)
            d = pd.to_datetime(fg if isinstance(fg, str) and fg else getattr(r, "first_seen", None), errors="coerce")
            for m in ms:
                ev.append((r.hgnc_id, m, f"PanelApp-{r.source}", 2, d))  # green = diagnostic-grade; counted as Strong
    E = pd.DataFrame(ev, columns=["hgnc_id", "moi", "source", "strength", "date"])
    E["hgnc_id"] = hgnc_num(E["hgnc_id"])
    return E.dropna(subset=["hgnc_id"])


def moi_labels(E: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (h, m), d in E.groupby(["hgnc_id", "moi"]):
        best = d.groupby("source")["strength"].max()
        rows.append({"hgnc_id": h, "moi": m, "positive": bool((best >= 1).sum() >= 2 or (best >= 3).any()),
                     "n_sources": int(len(best)), "first_seen": d["date"].min()})
    M = pd.DataFrame(rows).pivot(index="hgnc_id", columns="moi", values=["positive", "n_sources", "first_seen"])
    M.columns = [f"{a}_{b.lower()}" for a, b in M.columns]
    M = M.reset_index()
    for m in ("ad", "ar", "xl"):
        M[f"label_{m}"] = M.get(f"positive_{m}", pd.Series(False, index=M.index)).fillna(False).astype(bool)
    return M


def mechanism_labels(g2p: pd.DataFrame, clingen_hi3_hgnc=()) -> pd.DataFrame:
    g = g2p[g2p["confidence"].str.lower().isin(STRENGTH)]
    K = [(h, MECH[str(mm).lower()], "G2P") for h, mm in zip(g["hgnc id"], g["molecular mechanism"]) if str(mm).lower() in MECH]
    K += [(h, "lof", "ClinGen HI 3") for h in clingen_hi3_hgnc]
    Kd = pd.DataFrame(K, columns=["hgnc_id", "mech", "source"])
    Kd["hgnc_id"] = hgnc_num(Kd["hgnc_id"])
    Kd = Kd.dropna(subset=["hgnc_id"])
    Mk = Kd.groupby(["hgnc_id", "mech"])["source"].apply(lambda x: ";".join(sorted(set(x)))).unstack()
    Mk.columns = [f"mech_{c}_sources" for c in Mk.columns]
    Mk = Mk.reset_index()
    for c in ("lof", "gof", "dn"):
        Mk[f"label_mech_{c}"] = Mk[f"mech_{c}_sources"].notna() if f"mech_{c}_sources" in Mk else False
    return Mk


def build(label_dir, out_path, panelapp_tsv=None, clingen_hi3_hgnc=(), genes=None, g2p_csv=None, gencc_tsv=None):
    """genes: a moment.genes.GeneNamespace; if given, every source is mapped to current approved HGNC ids first."""
    ld = Path(label_dir)
    g2p = pd.read_csv(g2p_csv or ld / "g2p_all_panels.csv")
    gencc_file = gencc_tsv or next(p for p in (ld / "gencc_submissions.tsv", *sorted(ld.glob("gencc_submissions*.tsv"))) if p.exists())
    gencc = pd.read_csv(gencc_file, sep="\t", usecols=["gene_curie", "classification_title", "moi_title", "submitter_title", "submitted_as_date"])
    pa = pd.read_csv(panelapp_tsv, sep="\t") if panelapp_tsv else None
    if genes is not None:
        sym = next((c for c in g2p.columns if c.lower() == "gene symbol"), None)
        g2p["hgnc id"] = genes.resolve(g2p["hgnc id"], g2p[sym] if sym else None, "G2P")
        gencc["gene_curie"] = genes.resolve(gencc["gene_curie"], name="GenCC")
        if pa is not None:
            pa["hgnc_id"] = genes.resolve(pa["hgnc_id"], pa.get("gene_symbol"), "PanelApp")
        clingen_hi3_hgnc = [h for h in genes.resolve(clingen_hi3_hgnc, name="ClinGen HI3") if h]
    T = moi_labels(moi_evidence(g2p, gencc, pa)).merge(mechanism_labels(g2p, clingen_hi3_hgnc), on="hgnc_id", how="outer")
    for c in [x for x in T.columns if x.startswith("label_")]:
        T[c] = T[c].fillna(False).astype(bool)
    T.to_parquet(out_path, index=False)
    return T
