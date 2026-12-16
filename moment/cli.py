"""moment command line: fetch-labels, build-labels."""
import argparse

from moment.genes import GeneNamespace
from moment.labels import build, fetch


def main(argv=None):
    ap = argparse.ArgumentParser(prog="moment")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch-labels", help="dated raw snapshots of GenCC / G2P / PanelApp")
    f.add_argument("out_dir")
    b = sub.add_parser("build-labels", help="MOI + mechanism label table from the snapshots")
    b.add_argument("label_dir"); b.add_argument("out_parquet")
    b.add_argument("--panelapp", help="PanelApp gene x panel TSV (hgnc_id, source, confidence_level, mode_of_inheritance, first_green, first_seen)")
    b.add_argument("--clingen-hi3", help="text file with HGNC ids of ClinGen haploinsufficiency score 3 genes")
    b.add_argument("--g2p", help="G2P all-panels CSV (default: <label_dir>/g2p_all_panels.csv)")
    b.add_argument("--gencc", help="GenCC submissions TSV (default: <label_dir>/gencc_submissions*.tsv)")
    b.add_argument("--hpo-dir", help="HPO release folder with phenotype.hpoa and genes_to_disease.txt (inheritance and penetrance terms; needs --hgnc)")
    b.add_argument("--clingen-dosage", help="ClinGen gene dosage TSV (haploinsufficiency 3 -> loss of function; HI / TS scores as columns)")
    b.add_argument("--dismech-dir", help="DisMech Parquet folder (mech_impact, mech_gene, mech_penetrance)")
    b.add_argument("--badonyi-marsh", help="Badonyi & Marsh 2024 supplement table S1 CSV (curated mechanism of dominant genes)")
    b.add_argument("--olida-dir", help="OLIDA Parquet folder: digenic / oligogenic annotation columns (CC BY-NC data)")
    b.add_argument("--hgnc", help="HGNC hgnc_complete_set.txt: map every source to current approved HGNC ids (recommended)")
    b.add_argument("--hgnc-withdrawn", help="HGNC withdrawn.txt: follow merged / withdrawn ids to their current gene")
    a = ap.parse_args(argv)
    if a.cmd == "fetch-labels":
        fetch.fetch(a.out_dir)
    else:
        hi3 = open(a.clingen_hi3).read().split() if a.clingen_hi3 else ()
        ns = GeneNamespace(a.hgnc, a.hgnc_withdrawn) if a.hgnc else None
        T = build.build(a.label_dir, a.out_parquet, a.panelapp, hi3, ns, a.g2p, a.gencc, a.hpo_dir, a.clingen_dosage, a.dismech_dir, a.badonyi_marsh, a.olida_dir)
        print(len(T), "genes;", {c: int(T[c].sum()) for c in T.columns if c.startswith("label_")})


if __name__ == "__main__":
    main()
