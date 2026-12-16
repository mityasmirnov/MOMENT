"""Per-gene prediction table: out-of-fold for labelled genes, final model for genes the head never saw.

Rule: no gene's prediction comes from a model that saw that gene's label for that question.
- A gene labelled for a question (in the head's universe): the mean of its out-of-fold predictions over the outer
  repeats (each repeat's model did not see it); `<head>_oof` = True.
- Any other gene: a model fitted to all labelled genes of that head (inner search + isotonic calibration);
  `<head>_oof` = False.
Annotated columns (curated values, with counts of supporting sources) come from the frozen label table.
"""
import numpy as np
import pandas as pd

from moment import train


def final_predictions(L, F, C, complete_set, seed, n_search=8, threads=8, only=None):
    """head -> Series of calibrated probabilities over F['hgnc_id'] (a model fitted to all labelled genes of the head)."""
    cols = C[C["leakage_tag"].astype(str).str.startswith("label-free")]["column"].tolist()
    D = L.merge(F[["hgnc_id"] + cols], on="hgnc_id", how="left")
    groups = train.gene_groups(complete_set).reindex(D["hgnc_id"]).fillna("single_x").to_numpy()
    out = {}
    for name, (uni, pos) in train.heads(D).items():
        if only and name not in only:
            continue
        idx = np.flatnonzero(uni.to_numpy())
        X = D.iloc[idx][cols].reset_index(drop=True)
        X.columns = [f"f{i}" for i in range(len(cols))]
        model, iso, _ = train.fit_calibrated(X, pos.to_numpy()[idx].astype(int), groups[idx], seed, n_search, threads)
        XA = F[cols].copy(); XA.columns = X.columns
        out[name] = pd.Series(iso.predict(model.predict_proba(XA)[:, 1]), index=F["hgnc_id"].to_numpy())
    return out


def assemble(keys, L, oof, final, meta):
    """keys: DataFrame (hgnc_id int + id columns); oof: oof_predictions table (head, seed, hgnc_id, p); final: head -> Series."""
    T = keys.copy()
    for head, fin in final.items():
        o = oof[oof["head"] == head].groupby("hgnc_id")["p"].agg(["mean", "size"])
        p = T["hgnc_id"].map(fin)
        is_oof = T["hgnc_id"].isin(o.index)
        p = p.where(~is_oof, T["hgnc_id"].map(o["mean"]))
        T[f"moment_p_{head}"] = p.astype("float32")
        T[f"moment_oof_{head}"] = is_oof
    Lk = L.set_index("hgnc_id")
    def col(name, default):
        return T["hgnc_id"].map(Lk[name]) if name in Lk else default
    moi = pd.DataFrame({m.upper(): T["hgnc_id"].map(Lk[f"label_{m}"]).fillna(False).astype(bool) for m in ("ad", "ar", "xl", "mt")})
    T["moment_moi_annotated"] = moi.apply(lambda r: ";".join(k for k, v in r.items() if v), axis=1)
    for m in ("ad", "ar", "xl", "mt"):
        T[f"moment_moi_n_sources_{m}"] = col(f"n_sources_{m}", np.nan)
    for m in ("lof", "gof", "dn", "hypo"):
        T[f"moment_mech_{m}_annotated"] = T["hgnc_id"].map(Lk[f"label_mech_{m}"]).fillna(False).astype(bool)
        T[f"moment_mech_{m}_sources"] = col(f"mech_{m}_sources", "")
        T[f"moment_mech_{m}_direct_evidence"] = T["hgnc_id"].map(Lk[f"evidence_mech_{m}"]).fillna(False).astype(bool)
    for k in ("complete", "incomplete"):
        T[f"moment_penetrance_{k}_sources"] = col(f"penetrance_{k}_sources", "")
    for k, v in meta.items():
        T[f"moment_{k}"] = v
    return T


def build_table(labels, features, columns, complete_set, priors_parquet, run_dir, out_dir, label_snapshot, model_version,
                n_search=8, threads=8, seed=None, only=None):
    """Write predictions.parquet + MANIFEST.json for a finished training run (run_dir: summary.json + oof_predictions.parquet)."""
    import hashlib, json
    from pathlib import Path
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    L = pd.read_parquet(labels); F = pd.read_parquet(features); C = pd.read_csv(columns, sep="\t")
    L["hgnc_id"] = L["hgnc_id"].astype(int); F["hgnc_id"] = F["hgnc_id"].astype(int)
    seed = int(np.random.SeedSequence().generate_state(1)[0]) if seed is None else seed
    final = final_predictions(L, F, C, complete_set, seed, n_search, threads, only)
    P = pd.read_parquet(priors_parquet, columns=["gene_key", "ensembl_gene_id", "hgnc_id", "symbol"]).dropna(subset=["hgnc_id"])
    P["hgnc_id"] = P["hgnc_id"].astype(int)
    keys = F[["hgnc_id"]].merge(P.drop_duplicates("hgnc_id"), on="hgnc_id", how="left")
    keys.insert(0, "hgnc", "HGNC:" + keys["hgnc_id"].astype(str))
    S = json.loads((Path(run_dir) / "summary.json").read_text())
    oof = pd.read_parquet(Path(run_dir) / "oof_predictions.parquet")
    meta = {"run_id": Path(run_dir).name, "model_version": model_version, "label_snapshot": label_snapshot,
            "fold_scheme": f"nested StratifiedGroupKFold 5 x {len(S['seeds'])} by HGNC gene group; isotonic calibration",
            "final_model_seed": seed}
    T = assemble(keys, L, oof, final, meta)
    T.to_parquet(out / "predictions.parquet", index=False)
    heads = list(final)
    m = {"version": model_version, "label_snapshot": label_snapshot, "run": Path(run_dir).name, "genes": int(len(T)),
         "heads": {h: {"oof_genes": int(T[f"moment_oof_{h}"].sum()), "final_model_genes": int((~T[f"moment_oof_{h}"]).sum())} for h in heads},
         "columns": list(T.columns), "rule": "labelled genes: mean out-of-fold prediction; other genes: model fitted to all labelled genes of that head; oof flag per head",
         "tags": "moment_p_* label-derived (models trained on curated labels); moment_*_annotated / *_sources / *_n_sources label-source",
         "licence_note": "internal table; OLIDA (CC BY-NC) columns are not included; DisMech-derived annotation only",
         "sha256": hashlib.sha256((out / "predictions.parquet").read_bytes()).hexdigest()}
    (out / "MANIFEST.json").write_text(json.dumps(m, indent=1))
    return T


if __name__ == "__main__":  # self-check on a toy table
    keys = pd.DataFrame({"hgnc_id": [1, 2, 3], "symbol": list("ABC")})
    L = pd.DataFrame({"hgnc_id": [1, 2], "label_ad": [True, False], "label_ar": [False, True], "label_xl": [False, False], "label_mt": [False, False],
                      **{f"label_mech_{m}": [False, False] for m in ("lof", "gof", "dn", "hypo")}, **{f"evidence_mech_{m}": [False, False] for m in ("lof", "gof", "dn", "hypo")}})
    oof = pd.DataFrame({"head": "moi_ad", "seed": [1, 2, 1, 2], "hgnc_id": [1, 1, 2, 2], "p": [0.8, 0.6, 0.1, 0.3]})
    T = assemble(keys, L, oof, {"moi_ad": pd.Series([0.9, 0.9, 0.5], index=[1, 2, 3])}, {"run_id": "t"})
    assert list(T["moment_oof_moi_ad"]) == [True, True, False]
    assert np.allclose(T["moment_p_moi_ad"], [0.7, 0.2, 0.5]), T["moment_p_moi_ad"]   # labelled genes: OOF mean, not the final model
    assert list(T["moment_moi_annotated"]) == ["AD", "AR", ""] and T["moment_run_id"].eq("t").all()
    print("ok")
