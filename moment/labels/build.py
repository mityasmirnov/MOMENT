"""MOMENT label table: one row per HGNC gene, from public curated sources.

MOI labels (AD / AR / XL / MT): a gene is positive for a mode if >= 2 independent sources support it at Moderate or above, or 1 source at Definitive.
Sources: Gene2Phenotype (G2P), each GenCC submitter (G2P's own GenCC copy is not counted twice), PanelApp England / Australia green genes,
HPO inheritance annotations (OMIM-based = one source; Orphanet-based shares the GenCC Orphanet key). Semidominant counts as AD and AR.
first_seen_<moi> = earliest qualifying dated evidence (GenCC submission date, PanelApp first-green / first-seen date); G2P's
'date of last review' is not a first-seen date. Genes in no source are UNLABELLED, not negatives. Location (chrX, mtDNA) is never used as a label.

Mechanism labels (LoF / GoF / DN / hypomorph, multi-label): G2P molecular mechanism (confidence >= moderate), ClinGen haploinsufficiency 3 (LoF),
DisMech functional impact (hypermorphic and neomorphic count as GoF; partial loss of function = hypomorph), Badonyi & Marsh 2024 curated dominant genes. evidence_mech_<m> marks genes with a
direct-evidence source; G2P mechanisms 'inferred' from variant consequence are weak labels. 'undetermined' is unlabelled.

Penetrance (annotation only): sources reporting complete / incomplete penetrance (HPO, G2P, PanelApp, DisMech).
"""
from pathlib import Path

import pandas as pd

STRENGTH = {"definitive": 3, "strong": 2, "moderate": 1, "supportive": 1}  # GenCC "Supportive" (mostly Orphanet) counts like Moderate
G2P_MOI = {"biallelic_autosomal": ["AR"], "monoallelic_autosomal": ["AD"], "monoallelic_X_hemizygous": ["XL"], "monoallelic_X_heterozygous": ["XL"],
           "monoallelic_X": ["XL"], "mitochondrial": ["MT"]}
GENCC_MOI = {"Autosomal dominant": ["AD"], "Autosomal recessive": ["AR"], "X-linked": ["XL"], "X-linked recessive": ["XL"], "Semidominant": ["AD", "AR"],
             "Mitochondrial": ["MT"]}
MECH = {"loss of function": "lof", "gain of function": "gof", "dominant negative": "dn"}
# HPO inheritance terms (aspect I). Contiguous-gene, multifactorial, somatic and sporadic terms are not used.
HPO_MOI = {"HP:0000006": ["AD"], "HP:0012275": ["AD"], "HP:0012274": ["AD"], "HP:0001470": ["AD"], "HP:0000007": ["AR"],
           "HP:0032113": ["AD", "AR"], "HP:0001417": ["XL"], "HP:0001419": ["XL"], "HP:0001423": ["XL"], "HP:0001427": ["MT"]}
HPO_INCOMPLETE_PENETRANCE = {"HP:0003829", "HP:0003831"}  # typified by incomplete / age-dependent penetrance
MOIS = ("ad", "ar", "xl", "mt")


def hgnc_num(x):
    """'HGNC:1234' / '1234' / 1234 -> 1234 (nullable int)."""
    return pd.to_numeric(pd.Series(x, dtype="string").str.extract(r"(\d+)")[0], errors="coerce").astype("Int64")


def hpo_annotations(hpoa: pd.DataFrame, g2d: pd.DataFrame) -> pd.DataFrame:
    """Aspect-I (inheritance / penetrance) HPO annotations joined to Mendelian disease genes: hgnc_id (NCBI Gene id
    until mapped), gene_symbol, database_id, hpo_id."""
    a = hpoa[(hpoa["aspect"] == "I") & (hpoa["qualifier"].fillna("") != "NOT")][["database_id", "hpo_id"]]
    g = g2d[g2d["association_type"] == "MENDELIAN"][["disease_id", "ncbi_gene_id", "gene_symbol"]]
    m = a.merge(g, left_on="database_id", right_on="disease_id")
    return m.rename(columns={"ncbi_gene_id": "hgnc_id"})[["hgnc_id", "gene_symbol", "database_id", "hpo_id"]]


def hpo_moi_evidence(ann: pd.DataFrame) -> list:
    """(hgnc_id, moi, source, strength, date) from HPO inheritance terms, counted as Strong. OMIM-based annotations are one
    source; HPO's Orphanet-based annotations share the GenCC Orphanet source key, so Orphanet is never counted twice."""
    src = {"OMIM": "HPO-OMIM", "ORPHA": "GenCC:Orphanet", "DECIPHER": "HPO-DECIPHER"}
    a = ann[ann["hpo_id"].isin(HPO_MOI)]
    return [(h, m, src.get(d.split(":")[0], "HPO"), 2, pd.NaT) for h, d, t in zip(a["hgnc_id"], a["database_id"], a["hpo_id"]) for m in HPO_MOI[t]]


def moi_evidence(g2p: pd.DataFrame, gencc: pd.DataFrame, panelapp: pd.DataFrame | None = None, extra=()) -> pd.DataFrame:
    """Rows of (hgnc_id, moi, source, strength, date); `extra` adds rows in the same form (e.g. hpo_moi_evidence)."""
    ev = list(extra)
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
    for m in MOIS:
        M[f"label_{m}"] = M.get(f"positive_{m}", pd.Series(False, index=M.index)).fillna(False).astype(bool)
    return M


MECHS = ("lof", "gof", "dn", "hypo")
DISMECH_MECH = {"LOSS_OF_FUNCTION": "lof", "GAIN_OF_FUNCTION": "gof", "HYPERMORPHIC": "gof", "NEOMORPHIC": "gof",
                "DOMINANT_NEGATIVE": "dn", "PARTIAL_LOSS_OF_FUNCTION": "hypo"}


def clingen_dosage(tsv) -> pd.DataFrame:
    """ClinGen dosage curation list (gene TSV): NCBI Gene id + haploinsufficiency (HI) and triplosensitivity (TS) scores."""
    d = pd.read_csv(tsv, sep="\t", skiprows=5, dtype=str)
    d.columns = [c.lstrip("#") for c in d.columns]
    return pd.DataFrame({"hgnc_id": "NCBIGene:" + d["Gene ID"], "gene_symbol": d["Gene Symbol"],
                         "hi": d["Haploinsufficiency Score"], "ts": d["Triplosensitivity Score"]})


def badonyi_marsh(csv) -> pd.DataFrame:
    """Badonyi & Marsh 2024 curated dominant-gene mechanisms (supplement table S1: gene, class lof / dn / gof, pmid, evidence line).
    The file mixes encodings; latin-1 reads every byte (only the free-text column is affected)."""
    d = pd.read_csv(csv, encoding="latin-1")
    return pd.DataFrame({"hgnc_id": None, "gene_symbol": d["gene"], "mech": d["class"].str.lower()})


def mechanism_labels(g2p: pd.DataFrame, clingen_hi3_hgnc=(), dismech_impact: pd.DataFrame | None = None, bm: pd.DataFrame | None = None) -> pd.DataFrame:
    """Multi-label mechanism per gene. label_mech_<m>: any source; evidence_mech_<m>: a source with direct evidence
    (G2P 'evidence' support, ClinGen HI 3, DisMech); G2P 'inferred' (from variant consequence) is a weak label only."""
    g = g2p[g2p["confidence"].str.lower().isin(STRENGTH)]
    sup = g.get("molecular mechanism support", pd.Series("inferred", index=g.index)).fillna("inferred").str.strip()
    K = [(h, MECH[str(mm).lower()], f"G2P:{s}", s == "evidence") for h, mm, s in zip(g["hgnc id"], g["molecular mechanism"], sup) if str(mm).lower() in MECH]
    K += [(h, "lof", "ClinGen HI 3", True) for h in clingen_hi3_hgnc]
    if dismech_impact is not None:
        K += [(h, DISMECH_MECH[c], "DisMech", True) for h, c in zip(dismech_impact["hgnc_id"], dismech_impact["functional_impact_category"]) if c in DISMECH_MECH]
    if bm is not None:
        K += [(h, m, "Badonyi-Marsh", True) for h, m in zip(bm["hgnc_id"], bm["mech"]) if m in MECHS]
    Kd = pd.DataFrame(K, columns=["hgnc_id", "mech", "source", "evidence"])
    Kd["hgnc_id"] = hgnc_num(Kd["hgnc_id"])
    Kd = Kd.dropna(subset=["hgnc_id"])
    Mk = Kd.groupby(["hgnc_id", "mech"])["source"].apply(lambda x: ";".join(sorted(set(x)))).unstack()
    Mk.columns = [f"mech_{c}_sources" for c in Mk.columns]
    Ev = Kd.groupby(["hgnc_id", "mech"])["evidence"].any().unstack()
    Mk = Mk.join(Ev.add_prefix("evidence_mech_")).reset_index()
    for c in MECHS:
        Mk[f"label_mech_{c}"] = Mk[f"mech_{c}_sources"].notna() if f"mech_{c}_sources" in Mk else False
        Mk[f"evidence_mech_{c}"] = Mk.get(f"evidence_mech_{c}", pd.Series(False, index=Mk.index)).fillna(False).astype(bool)
    return Mk


def olida_annotations(combinations: pd.DataFrame) -> pd.DataFrame:
    """Oligogenic (digenic) involvement per gene from OLIDA combinations: hgnc_id (as 'HGNC:n'), number of combinations, and
    number with OLIDA final confidence >= 1. OLIDA is CC BY-NC: internal annotation, not for redistribution under MIT."""
    c = combinations.assign(hgnc_id=combinations["genes_hgnc_id"].fillna("").str.split(";")).explode("hgnc_id")
    c["hgnc_id"] = c["hgnc_id"].str.strip()
    c = c[c["hgnc_id"].str.startswith("HGNC:")]
    c["supported"] = pd.to_numeric(c["finalmeta"], errors="coerce").fillna(0) >= 1
    return c.groupby("hgnc_id").agg(olida_combinations=("olida_id", "nunique"), olida_combinations_supported=("supported", "sum")).reset_index()


def penetrance_annotations(hpo_ann=None, g2p=None, panelapp=None, dismech_pen=None, dismech_gene=None) -> pd.DataFrame:
    """Curated penetrance per gene (annotation, not a label rule): sources reporting incomplete / complete penetrance."""
    P = []
    if hpo_ann is not None:
        a = hpo_ann[hpo_ann["hpo_id"].isin(HPO_INCOMPLETE_PENETRANCE)]
        P += [(h, "incomplete", "HPO") for h in a["hgnc_id"]]
    if g2p is not None and "cross cutting modifier" in g2p:
        P += [(h, "incomplete", "G2P") for h, m in zip(g2p["hgnc id"], g2p["cross cutting modifier"].fillna("")) if "incomplete penetrance" in m]
    if panelapp is not None and "penetrance" in panelapp:
        p = panelapp[panelapp["confidence_level"].astype(str) == "3"]
        P += [(h, str(v).lower(), f"PanelApp-{s}") for h, v, s in zip(p["hgnc_id"], p["penetrance"], p["source"]) if str(v).lower() in ("complete", "incomplete")]
    if dismech_pen is not None:
        d = dismech_pen
        if dismech_gene is not None:  # penetrance is often stated per disorder: attach the disorder's genes
            d = d.drop(columns="hgnc_id").merge(dismech_gene[["file", "hgnc_id"]].dropna(), on="file")
        P += [(h, str(v).lower(), "DisMech") for h, v in zip(d["hgnc_id"], d["penetrance"]) if str(v).lower() in ("complete", "incomplete")]
    D = pd.DataFrame(P, columns=["hgnc_id", "penetrance", "source"])
    D["hgnc_id"] = hgnc_num(D["hgnc_id"])
    D = D.dropna(subset=["hgnc_id"])
    out = D.groupby(["hgnc_id", "penetrance"])["source"].apply(lambda x: ";".join(sorted(set(x)))).unstack()
    return out.add_prefix("penetrance_").add_suffix("_sources").reset_index()


def build(label_dir, out_path, panelapp_tsv=None, clingen_hi3_hgnc=(), genes=None, g2p_csv=None, gencc_tsv=None,
          hpo_dir=None, clingen_dosage_tsv=None, dismech_dir=None, badonyi_marsh_csv=None, olida_dir=None):
    """genes: a moment.genes.GeneNamespace; if given, every source is mapped to current approved HGNC ids first.
    hpo_dir: folder with phenotype.hpoa + genes_to_disease.txt (needs `genes` for NCBI Gene ids).
    clingen_dosage_tsv: ClinGen gene dosage TSV (HI 3 -> LoF evidence; hi / ts scores kept as columns).
    dismech_dir: DisMech Parquet folder (mech_impact, mech_gene, mech_penetrance).
    olida_dir: OLIDA Parquet folder (olida_combinations); adds digenic annotation columns (CC BY-NC: internal use).
    badonyi_marsh_csv: Badonyi & Marsh 2024 table S1 (curated DN / GoF / LoF of dominant genes; symbols, needs `genes`)."""
    ld = Path(label_dir)
    g2p = pd.read_csv(g2p_csv or ld / "g2p_all_panels.csv")
    gencc_file = gencc_tsv or next(p for p in (ld / "gencc_submissions.tsv", *sorted(ld.glob("gencc_submissions*.tsv"))) if p.exists())
    gencc = pd.read_csv(gencc_file, sep="\t", usecols=["gene_curie", "classification_title", "moi_title", "submitter_title", "submitted_as_date"])
    pa = pd.read_csv(panelapp_tsv, sep="\t") if panelapp_tsv else None
    hpo = None
    if hpo_dir:
        hd = Path(hpo_dir)
        hpoa = pd.read_csv(hd / "phenotype.hpoa", sep="\t", comment="#", dtype=str)
        hpo = hpo_annotations(hpoa, pd.read_csv(hd / "genes_to_disease.txt", sep="\t", dtype=str))
    dose = clingen_dosage(clingen_dosage_tsv) if clingen_dosage_tsv else None
    bm = badonyi_marsh(badonyi_marsh_csv) if badonyi_marsh_csv else None
    dm = {t: pd.read_parquet(Path(dismech_dir) / f"{t}.parquet") for t in ("mech_impact", "mech_gene", "mech_penetrance")} if dismech_dir else {}
    if genes is not None:
        sym = next((c for c in g2p.columns if c.lower() == "gene symbol"), None)
        g2p["hgnc id"] = genes.resolve(g2p["hgnc id"], g2p[sym] if sym else None, "G2P")
        gencc["gene_curie"] = genes.resolve(gencc["gene_curie"], name="GenCC")
        if pa is not None:
            pa["hgnc_id"] = genes.resolve(pa["hgnc_id"], pa.get("gene_symbol"), "PanelApp")
        clingen_hi3_hgnc = [h for h in genes.resolve(clingen_hi3_hgnc, name="ClinGen HI3 list") if h]
        if hpo is not None:
            hpo["hgnc_id"] = genes.resolve(hpo["hgnc_id"], hpo["gene_symbol"], "HPO")
        if dose is not None:
            dose["hgnc_id"] = genes.resolve(dose["hgnc_id"], dose["gene_symbol"], "ClinGen dosage")
        if bm is not None:
            bm["hgnc_id"] = genes.resolve(bm["hgnc_id"], bm["gene_symbol"], "Badonyi & Marsh")
        for t, d in dm.items():
            d["hgnc_id"] = genes.resolve(d["hgnc_id"].str.upper(), d.get("symbol"), f"DisMech {t}")
    if dose is not None:
        clingen_hi3_hgnc = list(clingen_hi3_hgnc) + dose.loc[dose["hi"] == "3", "hgnc_id"].dropna().tolist()
    extra = hpo_moi_evidence(hpo) if hpo is not None else ()
    T = moi_labels(moi_evidence(g2p, gencc, pa, extra)).merge(
        mechanism_labels(g2p, clingen_hi3_hgnc, dm.get("mech_impact"), bm), on="hgnc_id", how="outer")
    P = penetrance_annotations(hpo, g2p, pa, dm.get("mech_penetrance"), dm.get("mech_gene"))
    if len(P):
        T = T.merge(P, on="hgnc_id", how="left")
    if olida_dir:
        O = olida_annotations(pd.read_parquet(Path(olida_dir) / "olida_combinations.parquet"))
        if genes is not None:
            O["hgnc_id"] = genes.resolve(O["hgnc_id"], name="OLIDA")
        O = O.dropna(subset=["hgnc_id"]).assign(hgnc_id=lambda x: hgnc_num(x["hgnc_id"]))
        T = T.merge(O.groupby("hgnc_id", as_index=False).sum(), on="hgnc_id", how="left")
    if dose is not None:
        D = dose.dropna(subset=["hgnc_id"]).assign(hgnc_id=lambda x: hgnc_num(x["hgnc_id"]))
        T = T.merge(D[["hgnc_id", "hi", "ts"]].rename(columns={"hi": "clingen_hi", "ts": "clingen_ts"}).drop_duplicates("hgnc_id"), on="hgnc_id", how="left")
    for c in [x for x in T.columns if x.startswith(("label_", "evidence_"))]:
        T[c] = T[c].fillna(False).astype(bool)
    T.to_parquet(out_path, index=False)
    return T


def hpo_organ_systems(obo, genes_to_phenotype, genes=None):
    """Organ-system labels per gene: a gene is positive for a system when any of its HPO phenotype annotations lies under that
    top-level branch of 'Phenotypic abnormality' (HP:0000118). Returns (table, branch names). Genes without any annotation are
    absent (unlabelled, not negative). The ancestor closure follows is_a edges of the ontology file."""
    parents, names, cur = {}, {}, None
    for line in open(obo):
        line = line.strip()
        if line == "[Term]":
            cur = None
        elif line.startswith("id: HP:"):
            cur = line[4:]
            parents[cur] = []
        elif cur and line.startswith("name: "):
            names[cur] = line[6:]
        elif cur and line.startswith("is_a: HP:"):
            parents[cur].append(line[6:16])
    branches = sorted(t for t, ps in parents.items() if "HP:0000118" in ps)
    memo = {}
    def anc(t):
        if t not in memo:
            memo[t] = {t}.union(*[anc(p) for p in parents.get(t, [])]) if parents.get(t) else {t}
        return memo[t]
    g = pd.read_csv(genes_to_phenotype, sep="\t", dtype=str)
    g = g[g["hpo_id"].isin(parents)]
    rows = {}
    for gid, hid in zip(g["ncbi_gene_id"], g["hpo_id"]):
        a = anc(hid)
        r = rows.setdefault("NCBIGene:" + gid, set())
        r.update(b for b in branches if b in a)
    T = pd.DataFrame({"gene": list(rows)})
    for b in branches:
        T["organ_" + names[b].replace(" ", "_").replace("/", "_")] = [b in rows[k] for k in T["gene"]]
    T["hgnc_id"] = genes.resolve(T["gene"], g.drop_duplicates("ncbi_gene_id").set_index("ncbi_gene_id")["gene_symbol"].reindex([k[9:] for k in T["gene"]]).tolist(), "HPO organ systems") if genes is not None else T["gene"]
    if genes is not None:
        T = T.dropna(subset=["hgnc_id"]).assign(hgnc_id=lambda x: hgnc_num(x["hgnc_id"])).drop(columns="gene").groupby("hgnc_id").max().reset_index()
    return T, [names[b] for b in branches]
