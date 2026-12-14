"""moment command line: fetch-labels, build-labels."""
import argparse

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
    a = ap.parse_args(argv)
    if a.cmd == "fetch-labels":
        fetch.fetch(a.out_dir)
    else:
        hi3 = open(a.clingen_hi3).read().split() if a.clingen_hi3 else ()
        T = build.build(a.label_dir, a.out_parquet, a.panelapp, hi3)
        print(len(T), "genes;", {c: int(T[c].sum()) for c in T.columns if c.startswith("label_")})


if __name__ == "__main__":
    main()
