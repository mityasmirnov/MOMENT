"""MOMENT fits: one calibrated LightGBM classifier per question (head), evaluated by nested gene-grouped cross-validation.

Per head: genes with a label for that question form the universe (unlabelled genes are never negatives).
Outer loop: StratifiedGroupKFold (5 folds x n repeats, random seeds recorded) with genes grouped by HGNC gene group,
so a gene family is never on both sides. Inner loop (training part only): a small random hyperparameter search scored
by grouped out-of-fold AUPRC, then isotonic calibration fitted on the inner out-of-fold predictions of the chosen setting.
`seeds` repeats the outer folds of an earlier run (paired comparison of feature sets). Metrics on each outer test fold: AUPRC, AUROC, Brier, ECE (10 bins), F1 at 0.5, prevalence. SHAP on a model fitted to all
labelled genes (mean |SHAP| per feature and per feature family).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd


def heads(L: pd.DataFrame) -> dict:
    """head -> (gene universe mask, positive mask)."""
    moi = L[["label_ad", "label_ar", "label_xl", "label_mt"]].any(axis=1)
    mech = L[[c for c in L if c.startswith("label_mech_")]].any(axis=1)
    inc = L.get("penetrance_incomplete_sources", pd.Series(index=L.index, dtype=object)).notna()
    com = L.get("penetrance_complete_sources", pd.Series(index=L.index, dtype=object)).notna()
    H = {f"moi_{m}": (moi, L[f"label_{m}"]) for m in ("ad", "ar", "xl")}
    H.update({f"mech_{m}": (mech, L[f"label_mech_{m}"]) for m in ("lof", "gof", "dn", "hypo")})
    H["penetrance_incomplete"] = (inc | com, inc)
    return H


def gene_groups(complete_set) -> pd.Series:
    H = pd.read_csv(complete_set, sep="\t", dtype=str, usecols=["hgnc_id", "status", "gene_group_id"])
    H = H[H.status == "Approved"]
    g = H["gene_group_id"].fillna("").str.split("|").str[0]
    key = pd.to_numeric(H["hgnc_id"].str[5:]).astype(int)
    return pd.Series(np.where(g == "", "single_" + key.astype(str), "group_" + g), index=key)


def ece(y, p, bins=10):
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any()))


def _metrics(y, p):
    from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score
    return {"auprc": average_precision_score(y, p), "auroc": roc_auc_score(y, p), "brier": brier_score_loss(y, p),
            "ece": ece(y, p), "f1_at_0.5": f1_score(y, p >= 0.5), "prevalence": float(y.mean()), "n": int(len(y))}


def _search_space(rng, n):
    for _ in range(n):
        yield {"n_estimators": int(rng.choice([200, 400, 800])), "learning_rate": float(rng.choice([0.02, 0.05])),
               "num_leaves": int(rng.choice([15, 31, 63])), "min_child_samples": int(rng.choice([10, 20, 40])),
               "colsample_bytree": float(rng.choice([0.3, 0.5, 0.8])), "subsample": 0.8, "subsample_freq": 1,
               "reg_lambda": float(rng.choice([0.0, 1.0, 5.0]))}


def _oof(X, y, g, params, seed, folds=3, threads=8):
    from lightgbm import LGBMClassifier
    from sklearn.model_selection import StratifiedGroupKFold
    p = np.zeros(len(y))
    for tr, te in StratifiedGroupKFold(folds, shuffle=True, random_state=seed).split(X, y, g):
        m = LGBMClassifier(**params, random_state=seed, n_jobs=threads, verbose=-1).fit(X.iloc[tr], y[tr])
        p[te] = m.predict_proba(X.iloc[te])[:, 1]
    return p


def fit_calibrated(X, y, g, seed, n_search=8, threads=8, calib_mask=None):
    """Inner search + isotonic calibration on inner OOF; returns (model, calibrator, params).
    calib_mask: optional boolean array over the training rows; if given (and it holds >= 20 positives and >= 20 negatives) the isotonic calibrator
    is fitted only on the inner OOF predictions of those rows (e.g. the most recently curated genes)."""
    from lightgbm import LGBMClassifier
    from sklearn.isotonic import IsotonicRegression
    from sklearn.metrics import average_precision_score
    rng = np.random.default_rng(seed)
    best = max(((average_precision_score(y, o := _oof(X, y, g, prm, seed, threads=threads)), prm, o) for prm in _search_space(rng, n_search)), key=lambda t: t[0])
    _, params, oof = best
    m = np.ones(len(y), bool) if calib_mask is None else np.asarray(calib_mask, bool)
    if m.sum() < 40 or y[m].sum() < 20 or (1 - y[m]).sum() < 20:
        m = np.ones(len(y), bool)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(oof[m], y[m])
    model = LGBMClassifier(**params, random_state=seed, n_jobs=threads, verbose=-1).fit(X, y)
    return model, iso, params


def organ_heads(D, min_positives=100):
    """One question per HPO organ system (columns organ_*): universe = genes with any HPO phenotype annotation."""
    return {c: (pd.Series(True, index=D.index), D[c].astype(bool)) for c in D.columns if c.startswith("organ_") and int(D[c].sum()) >= min_positives}


def evidence_mech_heads(D):
    """Sensitivity heads: mechanism from direct-evidence labels only (G2P 'evidence', ClinGen HI 3, DisMech, Badonyi and Marsh); universe =
    genes with at least one direct-evidence mechanism; weak 'inferred' labels (G2P consequence-based) are excluded."""
    ev = [c for c in D.columns if c.startswith("evidence_mech_")]
    uni = D[ev].any(axis=1)
    return {c.replace("evidence_", ""): (uni, D[c].astype(bool)) for c in ev if int(D.loc[uni, c].sum()) >= 50}


def penetrance_no_panelapp_head(D):
    """Sensitivity head for incomplete penetrance without PanelApp: positives and negatives come only from HPO, G2P and DisMech (PanelApp's
    default value 'Complete' is the weak part of the negatives)."""
    def keep(col):
        return D[col].fillna("").map(lambda t: ";".join(x for x in str(t).split(";") if x and not x.startswith("PanelApp")))
    inc, com = keep("penetrance_incomplete_sources"), keep("penetrance_complete_sources")
    uni = inc.ne("") | com.ne("")
    return {"penetrance_incomplete_no_panelapp": (uni, inc.ne(""))}


NB_NAMES = ["nb_n_pos", "nb_n_labelled", "nb_frac_pos"]


def neighbour_matrix(ids, edges):
    """Symmetric 0/1 sparse adjacency among the genes `ids` (HGNC ints) from an (n, 2) array of HGNC id pairs; no self loops."""
    from scipy import sparse
    pos = {int(g): i for i, g in enumerate(ids)}
    e = [(pos[int(a)], pos[int(b)]) for a, b in edges if int(a) in pos and int(b) in pos and int(a) != int(b)]
    if not e:
        return sparse.csr_matrix((len(ids), len(ids)))
    r, c = zip(*e)
    A = sparse.coo_matrix((np.ones(len(r)), (r, c)), shape=(len(ids),) * 2).tocsr()
    return ((A + A.T) > 0).astype(float)


def neighbour_features(A, y, train_idx):
    """Label-aware columns from the labels of TRAINING genes only: number of network neighbours that are positive, number of labelled
    neighbours, and the positive fraction (NaN without labelled neighbours). A gene's own label is never used (no self loops).
    Everything is derived from `train_idx` labels, so the outer test labels never enter."""
    v = np.zeros(A.shape[0]); lab = np.zeros(A.shape[0])
    v[train_idx] = y[train_idx]; lab[train_idx] = 1
    npos, nlab = A @ v, A @ lab
    return np.column_stack([npos, nlab, np.where(nlab > 0, npos / np.maximum(nlab, 1), np.nan)])


def run(labels, features, columns, complete_set, out_dir, repeats=3, n_search=8, threads=8, only=None, seed=None, seeds=None, neighbour_edges=None, head_fn=None):
    from sklearn.model_selection import StratifiedGroupKFold
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    L = pd.read_parquet(labels); F = pd.read_parquet(features); C = pd.read_csv(columns, sep="\t")
    cols = C[C["leakage_tag"].astype(str).str.startswith("label-free")]["column"].tolist()
    fam = dict(zip(C["column"], C["family"]))
    L["hgnc_id"] = L["hgnc_id"].astype(int); F["hgnc_id"] = F["hgnc_id"].astype(int)
    D = L.merge(F[["hgnc_id"] + cols], on="hgnc_id", how="left")
    groups = gene_groups(complete_set).reindex(D["hgnc_id"]).fillna("single_x").to_numpy()
    seeds = [int(x) for x in seeds] if seeds is not None else list(np.random.default_rng(seed).integers(0, 2**31 - 1, size=repeats)) if seed is not None else \
        [int(s) for s in np.random.SeedSequence().generate_state(repeats)]
    summary, oof_rows = {"seeds": [int(s) for s in seeds], "features": len(cols), "heads": {}}, []
    for name, (uni, pos) in (head_fn or heads)(D).items():
        if only and name not in only:
            continue
        idx = np.flatnonzero(uni.to_numpy())
        X, y, g = D.iloc[idx][cols].reset_index(drop=True), pos.to_numpy()[idx].astype(int), groups[idx]
        X.columns = [f"f{i}" for i in range(len(cols))]  # LightGBM rejects some characters (e.g. 'GO:'); SHAP maps back by position
        A = neighbour_matrix(D["hgnc_id"].to_numpy()[idx], neighbour_edges) if neighbour_edges is not None else None
        def with_nb(frame, rows, train_idx):
            if A is None:
                return frame.iloc[rows]
            f = frame.iloc[rows].copy()
            nb = neighbour_features(A, y, train_idx)[rows]
            for j, nm in enumerate(NB_NAMES):
                f[nm] = nb[:, j]
            return f
        folds = []
        for s in seeds:
            for k, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=int(s)).split(X, y, g)):
                model, iso, params = fit_calibrated(with_nb(X, tr, tr), y[tr], g[tr], int(s), n_search, threads)
                p = iso.predict(model.predict_proba(with_nb(X, te, tr))[:, 1])
                folds.append({"seed": int(s), "fold": k, **_metrics(y[te], p), "params": params})
                oof_rows.append(pd.DataFrame({"head": name, "seed": int(s), "hgnc_id": D["hgnc_id"].to_numpy()[idx][te], "y": y[te], "p": p}))
        M = pd.DataFrame(folds)
        summary["heads"][name] = {"n_genes": int(len(y)), "n_pos": int(y.sum()), **{m: {"mean": float(M[m].mean()), "ci95": [float(M[m].quantile(.025)), float(M[m].quantile(.975))]}
                                                                                   for m in ("auprc", "auroc", "brier", "ece", "f1_at_0.5")}, "prevalence": float(y.mean())}
        M.to_csv(out / f"folds_{name}.tsv", sep="\t", index=False)
        # SHAP on a model fitted to all labelled genes for this head
        import shap
        Xs = with_nb(X, np.arange(len(y)), np.arange(len(y)))
        model, _, _ = fit_calibrated(Xs, y, g, int(seeds[0]), n_search, threads)
        sv = shap.TreeExplainer(model).shap_values(Xs)
        sv = sv[1] if isinstance(sv, list) else sv
        names = cols + (NB_NAMES if A is not None else [])
        imp = pd.DataFrame({"feature": names, "family": [fam.get(c, "label-aware neighbours") for c in names], "mean_abs_shap": np.abs(sv).mean(axis=0)})
        imp.sort_values("mean_abs_shap", ascending=False).to_csv(out / f"shap_{name}.tsv", sep="\t", index=False)
        imp.groupby("family")["mean_abs_shap"].sum().sort_values(ascending=False).to_csv(out / f"shap_family_{name}.tsv", sep="\t")
        print(name, json.dumps({k: summary["heads"][name][k] for k in ("n_genes", "n_pos", "auprc", "auroc", "ece")}), flush=True)
    if oof_rows:
        pd.concat(oof_rows).to_parquet(out / "oof_predictions.parquet", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def run_time_split(labels, features, columns, complete_set, out_dir, cuts=(2019, 2021, 2023), n_search=8, threads=8, seed=None, boot=1000, recal_years=None):
    """Time split for the inheritance questions (only these carry first-seen dates).
    At cut T: training genes = genes whose earliest curated date (any mode) is <= T, with the mode label known at T (mode label AND mode first-seen <= T);
    test genes = genes first curated after T, with their final labels. Undated labels cannot be placed in time and are excluded from
    both sides. Reported twice: all test genes, and test genes whose HGNC gene family has no gene in training ("novel family")."""
    from sklearn.isotonic import IsotonicRegression  # noqa: F401  (used inside fit_calibrated)
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    L = pd.read_parquet(labels); F = pd.read_parquet(features); C = pd.read_csv(columns, sep="\t")
    cols = C[C["leakage_tag"].astype(str).str.startswith("label-free")]["column"].tolist()
    L["hgnc_id"] = L["hgnc_id"].astype(int); F["hgnc_id"] = F["hgnc_id"].astype(int)
    D = L.merge(F[["hgnc_id"] + cols], on="hgnc_id", how="left")
    groups = pd.Series(gene_groups(complete_set).reindex(D["hgnc_id"]).fillna("single_x").to_numpy())
    for c in [c for c in D if c.startswith("first_seen_")]:
        D[c] = pd.to_datetime(D[c], errors="coerce")
    modes = ("ad", "ar", "xl")
    first = D[[f"first_seen_{m}" for m in ("ad", "ar", "xl", "mt")]].min(axis=1).dt.year
    moi = D[["label_ad", "label_ar", "label_xl", "label_mt"]].any(axis=1) & first.notna()
    seed = int(np.random.SeedSequence().generate_state(1)[0]) if seed is None else int(seed)
    rng = np.random.default_rng(seed)
    summary = {"seed": seed, "recal_years": recal_years, "cuts": {}, "note": "inheritance questions only; undated labels excluded; features are current (v0.2), so constraint-type features carry some post-cut information"}
    oof = []
    for T in cuts:
        tr_idx = np.flatnonzero((moi & (first <= T)).to_numpy()); te_idx = np.flatnonzero((moi & (first > T)).to_numpy())
        X = D[cols].copy(); X.columns = [f"f{i}" for i in range(len(cols))]
        novel = ~groups.iloc[te_idx].isin(set(groups.iloc[tr_idx])).to_numpy()
        res = {"n_train_genes": int(len(tr_idx)), "n_test_genes": int(len(te_idx)), "n_test_novel_family": int(novel.sum()), "heads": {}}
        for m in modes:
            known = (D[f"label_{m}"] & (D[f"first_seen_{m}"].dt.year <= T)).to_numpy().astype(int)
            ytr = known[tr_idx]; yte = D[f"label_{m}"].to_numpy().astype(int)[te_idx]
            if ytr.sum() < 20 or yte.sum() < 5:
                res["heads"][m] = {"skipped": f"too few positives (train {int(ytr.sum())}, test {int(yte.sum())})"}; continue
            mask = None if recal_years is None else (first.to_numpy()[tr_idx] > T - recal_years)
            model, iso, params = fit_calibrated(X.iloc[tr_idx], ytr, groups.iloc[tr_idx].to_numpy(), seed, n_search, threads, calib_mask=mask)
            p = iso.predict(model.predict_proba(X.iloc[te_idx])[:, 1])
            entry = {"train_pos": int(ytr.sum()), "test_pos": int(yte.sum()), "params": params}
            for name, mask in (("all", np.ones(len(te_idx), bool)), ("novel_family", novel)):
                y, q = yte[mask], p[mask]
                if len(y) < 20 or y.sum() < 5 or y.sum() == len(y):
                    entry[name] = {"skipped": "too few genes"}; continue
                mm = _metrics(y, q)
                bs = []
                for _ in range(boot):
                    i = rng.integers(0, len(y), len(y))
                    if y[i].min() != y[i].max():
                        from sklearn.metrics import average_precision_score, roc_auc_score
                        bs.append((average_precision_score(y[i], q[i]), roc_auc_score(y[i], q[i])))
                bs = np.array(bs)
                mm["auprc_ci95"] = [float(np.percentile(bs[:, 0], 2.5)), float(np.percentile(bs[:, 0], 97.5))]
                mm["auroc_ci95"] = [float(np.percentile(bs[:, 1], 2.5)), float(np.percentile(bs[:, 1], 97.5))]
                entry[name] = mm
            res["heads"][m] = entry
            oof.append(pd.DataFrame({"cut": T, "head": f"moi_{m}", "hgnc_id": D["hgnc_id"].to_numpy()[te_idx], "y": yte, "p": p, "novel_family": novel}))
            print(T, m, json.dumps({k: entry[k].get("auprc") for k in ("all", "novel_family") if k in entry}), flush=True)
        summary["cuts"][str(T)] = res
    if oof:
        pd.concat(oof).to_parquet(out / "time_split_predictions.parquet", index=False)
    (out / "time_split_summary.json").write_text(json.dumps(summary, indent=1))
    return summary
