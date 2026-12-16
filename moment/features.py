"""Feature selection from a gene-prior table with a column dictionary (COLUMNS.tsv: column, leakage_tag, ...).

Leakage tags:
- label-source: curated knowledge (G2P, GenCC, PanelApp, HPO annotations, ClinGen, DisMech); never a feature against overlapping labels.
- label-derived: models trained on such labels (DOMINO, Collins pHaplo / pTriplo, PEPPER, MechPredict); only as an ablated arm.
- label-free: allowed (gnomAD constraint, LOEUF-MIS, DisPo, OMELET-XGB, embeddings).
"""
import numpy as np
import pandas as pd

HEADLINE_TAGS = ("label-free",)


def select(columns: pd.DataFrame, tags=HEADLINE_TAGS, extra=()):
    """Column names whose leakage tag starts with one of `tags`, plus explicitly named `extra` columns (ablation arms)."""
    keep = columns[columns["leakage_tag"].astype(str).str.startswith(tuple(tags))]["column"].tolist()
    return keep + [c for c in extra if c not in keep]


def pca32(E: np.ndarray, k: int = 32) -> np.ndarray:
    """Label-free PCA of an embedding matrix (genes x dims): centred SVD, first k components."""
    X = E - np.nanmean(E, axis=0)
    X = np.nan_to_num(X)
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    return X @ Vt[:k].T
