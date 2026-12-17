import gzip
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


def _uniprot(tmp_path):
    p = tmp_path / "loc.tsv"
    p.write_text("Entry\tGene Names (primary)\tGene Names (synonym)\tSubcellular location [CC]\tAlternative products (isoforms)\tTransit peptide\tLength\n"
                 "P00001\tAAA\t\tSUBCELLULAR LOCATION: Nucleus. Cytoplasm.\tALTERNATIVE PRODUCTS: Named isoforms=3\t\t100\n"
                 "P00002\tBBB\t\tSUBCELLULAR LOCATION: Mitochondrion membrane.\t\tTRANSIT 1..20\t400\n"
                 "P00003\tMT-ND1\t\t\t\t\t50\n")
    return p


def test_complexes_and_properties(tmp_path):
    ns = GeneNamespace(io.StringIO(HGNC))
    loc = _uniprot(tmp_path)
    cp = tmp_path / "cp.tsv"
    cp.write_text("#Complex ac\tname\ta\ttax\tIdentifiers\n"
                  "CPX-1\tx\t-\t9606\tP00001(2)|P00002(1)\nCPX-2\ty\t-\t9606\tP00001(1)|P00002(1)|P00003(1)|CHEBI:1(1)\n")
    c = ft.complexes(cp, loc, ns)
    assert c.loc[1, "cx_n_complexes"] == 2 and c.loc[1, "cx_max_size"] == 3 and c.loc[1, "cx_homomer"] == 1
    assert c.loc[2, "cx_homomer"] == 0 and c.loc[2, "cx_n_partners"] == 2
    pr = ft.protein_properties(loc, ns)
    assert pr.loc[1, "prot_loc_nucleus"] == 1 and pr.loc[1, "prot_n_named_isoforms"] == 3 and pr.loc[2, "prot_transit_peptide"] == 1
    assert pr.loc[2, "prot_loc_mito"] == 1 and pr.loc[2, "prot_loc_membrane"] == 1 and pr.loc[1, "prot_n_compartments"] == 2


def test_interactome_topology(tmp_path):
    ns = GeneNamespace(io.StringIO(HGNC))
    info = tmp_path / "info.gz"
    with gzip.open(info, "wt") as f:
        f.write("#protein\tsymbol\tsize\tann\n" + "".join(f"9606.P{i}\t{s}\t1\t-\n" for i, s in enumerate(["AAA", "BBB", "MT-ND1"])))
    links = tmp_path / "links.gz"
    with gzip.open(links, "wt") as f:
        f.write("protein1 protein2 combined_score\n" + "".join(f"9606.P{a} 9606.P{b} 900\n" for a, b in [(0, 1), (1, 0), (1, 2), (2, 1), (0, 2), (2, 0)]))
    out = ft.interactome_topology(links, links, info, ns, dim=1)
    assert np.allclose(out["ppi_clustering"], 1.0) and np.allclose(out["ppi_physical_log1p_degree"], np.log1p(2))


def test_utr_conservation(tmp_path):
    import pyBigWig
    bwp = tmp_path / "p.bw"
    bw = pyBigWig.open(str(bwp), "w"); bw.addHeader([("chr1", 3000)])
    for a, v in ((0, 1.0), (1000, 2.0), (2000, 3.0)):
        bw.addEntries(["chr1"], [a], ends=[a + 1000], values=[v])
    bw.close()
    g = tmp_path / "a.gff3.gz"
    with gzip.open(g, "wt") as f:
        f.write("1\te\tmRNA\t1501\t2900\t.\t+\t.\tID=transcript:T1;Parent=gene:ENSG01;tag=Ensembl_canonical\n"
                "1\te\tfive_prime_UTR\t1501\t1600\t.\t+\t.\tParent=transcript:T1\n"
                "1\te\tCDS\t2001\t2800\t.\t+\t0\tParent=transcript:T1\n"
                "1\te\tthree_prime_UTR\t2801\t2900\t.\t+\t.\tParent=transcript:T1\n")
    d = ft.utr_conservation(g, str(bwp), GeneNamespace(io.StringIO(HGNC)), promoter_bp=500)
    assert np.isclose(d.loc[1, "utr_phylop_5utr"], 2.0) and np.isclose(d.loc[1, "utr_phylop_cds"], 3.0) and np.isclose(d.loc[1, "utr_phylop_3utr"], 3.0)
    assert np.isclose(d.loc[1, "utr_phylop_promoter"], 2.0)   # 1000-1500 lies in the 2.0 block


def test_uniprot_feature_table(tmp_path):
    ns = GeneNamespace(io.StringIO(HGNC))
    loc = _uniprot(tmp_path)
    f = tmp_path / "f.tsv"
    f.write_text("uniprot_ids\tx\ty\tname\nP00001\t1\t2\ta\nP00002\t3\t4\tb\nP00003\t5\t6\tc\n")
    out = ft.uniprot_feature_table(f, loc, ns, "p_", drop=("y",))
    assert list(out.columns) == ["p_x"] and out.loc[1, "p_x"] == 1 and out.loc[3, "p_x"] == 5
