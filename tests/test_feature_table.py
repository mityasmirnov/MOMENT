import io

import numpy as np
import pandas as pd

from moment import feature_table as ft
from moment.genes import GeneNamespace

HGNC = ("hgnc_id\tsymbol\tstatus\tprev_symbol\talias_symbol\tensembl_gene_id\tlocation\n"
        "HGNC:1\tAAA\tApproved\t\t\tENSG01\tXq28\nHGNC:2\tBBB\tApproved\t\t\tENSG02\t1p36\nHGNC:3\tMT-ND1\tApproved\t\t\tENSG03\tmitochondria\n")


def test_location():
    L = ft.location(io.StringIO(HGNC))
    assert L.loc[1, "loc_chrX"] == 1 and L.loc[2, "loc_chrX"] == 0 and L.loc[3, "loc_mtDNA"] == 1


def test_genebayes_blocks(tmp_path):
    rng = np.random.default_rng(0)
    d = pd.DataFrame({"hgnc": ["x"] * 3, "ensg": ["ENSG01", "ENSG02", "ENSG03"], "chrom": ["X", "1", "MT"], "CDS_length": [1.0, 2.0, 3.0],
                      **{f"human_{i}": rng.normal(size=3) for i in range(20)}})
    p = tmp_path / "gb.tsv.gz"
    d.to_csv(p, sep="\t", index=False, compression="gzip")
    out, names = ft.genebayes(p, GeneNamespace(io.StringIO(HGNC)))
    assert "gb_CDS_length" in out and "gb_human_pc1" in out and not any(c.startswith("gb_human_1") for c in out)
    assert list(out.index) == [1, 2, 3] and names["gb_human_pc1"] == "genebayes human (PCA)"


def test_riboseq_orfs(tmp_path):
    row = lambda t, g, seq, rep: "\t".join(["chr1", "1", "10", "x", "0", "+", "1", "10", "0", "1", "9,", "0,", "x", "none", "none", "0,", t, g, "AAA", "protein_coding", "protein_coding", seq, "ENST1", g, rep, "PMID:1"])
    p = tmp_path / "o.bed"
    p.write_text("\n".join([row("uORF", "ENSG01", "MKK", "yes"), row("uORF", "ENSG01", "MKKKKK", "no"), row("dORF", "ENSG02", "MK", "no")]) + "\n")
    o = ft.riboseq_orfs(p, GeneNamespace(io.StringIO(HGNC)))
    assert o.loc[1, "orf_n_uORF"] == 2 and o.loc[1, "orf_n_replicated_upstream"] == 1 and o.loc[1, "orf_longest_upstream_aa"] == 6
    assert o.loc[2, "orf_n_dORF"] == 1 and o.loc[2, "orf_n_uORF"] == 0
