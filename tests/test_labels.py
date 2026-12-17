import pandas as pd

from moment.labels.build import mechanism_labels, moi_evidence, moi_labels


def _g2p():
    return pd.DataFrame({"hgnc id": ["1", "2", "3"], "allelic requirement": ["biallelic_autosomal", "monoallelic_autosomal", "monoallelic_autosomal"],
                         "confidence": ["definitive", "moderate", "limited"], "molecular mechanism": ["loss of function", "gain of function", "dominant negative"]})


def _gencc():
    return pd.DataFrame({"gene_curie": ["HGNC:2", "HGNC:2"], "classification_title": ["Strong", "Definitive"], "moi_title": ["Autosomal dominant", "Semidominant"],
                         "submitter_title": ["Orphanet", "G2P"], "submitted_as_date": ["2021-05-01", "2020-01-01"]})


def test_moi_rule():
    M = moi_labels(moi_evidence(_g2p(), _gencc())).set_index("hgnc_id")
    assert M.loc[1, "label_ar"]                      # one Definitive source is enough
    assert M.loc[2, "label_ad"]                      # G2P moderate + Orphanet strong = 2 sources
    assert str(M.loc[2, "first_seen_ad"])[:10] == "2021-05-01"   # G2P's GenCC copy is not counted, so 2020 is not used
    assert 3 not in M.index or not M.loc[3, "label_ad"]          # 'limited' does not count


def test_mechanism():
    K = mechanism_labels(_g2p(), clingen_hi3_hgnc=["HGNC:4"]).set_index("hgnc_id")
    assert K.loc[1, "label_mech_lof"] and K.loc[2, "label_mech_gof"] and K.loc[4, "label_mech_lof"]
    assert 3 not in K.index                          # 'limited' confidence is not used


def test_neighbour_features_never_use_own_or_test_labels():
    import numpy as np
    from moment.train import neighbour_features, neighbour_matrix
    ids = [10, 11, 12, 13]
    A = neighbour_matrix(ids, np.array([[10, 11], [11, 12], [12, 13], [10, 10], [11, 10]]))   # path 10-11-12-13, a self loop and a repeated edge
    y = np.array([1, 0, 1, 1])
    f = neighbour_features(A, y, train_idx=np.array([0, 1, 2]))        # gene 13 (index 3) is a test gene: its label must not appear anywhere
    assert list(f[:, 1]) == [1, 2, 1, 1]                               # labelled neighbours: 10:{11}, 11:{10,12}, 12:{11} (13 is not training), 13:{12}
    assert list(f[:, 0]) == [0, 2, 0, 1]                               # positive neighbours (12 positive; 13's label is ignored)
    assert np.isnan(f[:, 2]).sum() == 0 and abs(f[1, 2] - 1.0) < 1e-12


def test_hpo_organ_systems(tmp_path):
    from moment.labels.build import hpo_organ_systems
    obo = tmp_path / "hp.obo"
    obo.write_text("[Term]\nid: HP:0000118\nname: Phenotypic abnormality\n\n[Term]\nid: HP:0000001\nname: Heart\nis_a: HP:0000118 ! x\n\n[Term]\nid: HP:0000002\nname: Eye\nis_a: HP:0000118 ! x\n\n"
                   "[Term]\nid: HP:0000010\nname: Cardiomyopathy\nis_a: HP:0000001 ! Heart\n")
    g = tmp_path / "g.tsv"
    g.write_text("ncbi_gene_id\tgene_symbol\thpo_id\thpo_name\tfrequency\tdisease_id\n5\tAAA\tHP:0000010\tc\t-\tOMIM:1\n6\tBBB\tHP:0000002\te\t-\tOMIM:2\n")
    T, br = hpo_organ_systems(obo, g)
    assert br == ["Heart", "Eye"] and T.loc[0, "organ_Heart"] and not T.loc[0, "organ_Eye"] and T.loc[1, "organ_Eye"]


def test_sensitivity_heads():
    from moment.train import evidence_mech_heads, penetrance_no_panelapp_head
    import numpy as np
    n = 120
    D = pd.DataFrame({"evidence_mech_lof": [True] * 60 + [False] * 60, "evidence_mech_gof": [False] * 60 + [True] * 60, "evidence_mech_dn": [False] * n,
                      "penetrance_incomplete_sources": ["PanelApp-uk;G2P"] + [None] * (n - 1), "penetrance_complete_sources": [None, "PanelApp-au", "DisMech"] + [None] * (n - 3)})
    h = evidence_mech_heads(D)
    assert set(h) == {"mech_lof", "mech_gof"}                                  # dn has no positives -> skipped
    u, p = penetrance_no_panelapp_head(D)["penetrance_incomplete_no_panelapp"]
    assert list(u[:3]) == [True, False, True] and list(p[:3]) == [True, False, False]   # gene 1 stays positive via G2P; gene 2 (PanelApp only) drops out
