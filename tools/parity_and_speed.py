"""Full-scale parity and speed: Rust core vs the Python reference on the real serving table and the real STRING network.

python tools/parity_and_speed.py <served.parquet> <string_links.gz> <string_physical.gz> <string_info.gz> <moment-rs binary> <workdir>
Single thread; median of 3 runs; wall clock; the Python timings include only the computation, the Rust timings the whole process (file reading included).
"""
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from moment import feature_table


def med(f, n=3):
    t = []
    for _ in range(n):
        s = time.perf_counter(); r = f(); t.append(time.perf_counter() - s)
    return float(np.median(t)), r


def fmt(x):
    return "NaN" if isinstance(x, float) and np.isnan(x) else repr(float(x))


def main(served, links, phys, info, rs, work):
    work = Path(work); work.mkdir(parents=True, exist_ok=True)
    # ---------------- lookup: all genes x 8 heads
    V = pd.read_parquet(served)
    heads = [c[len("moment_source_"):] for c in V if c.startswith("moment_source_")]
    V.to_csv(work / "served.tsv", sep="\t", index=False, float_format="%.17g")
    q = [(h, g) for g in V["hgnc"] for h in heads]
    (work / "queries.tsv").write_text("key\thead\n" + "".join(f"{g}\t{h}\n" for h, g in q))
    exp = ["key\thead\tsource\tvalue"]
    ix = V.set_index("hgnc")
    def py_lookup():
        out = []
        for h, g in q:
            r = ix.loc[g]
            out.append((g, h, r["moment_source_" + h], float(r["moment_value_" + h])))
        return out
    # dict-based Python lookup (fair baseline): pre-extracted columns
    src = {h: V["moment_source_" + h].to_numpy() for h in heads}; val = {h: V["moment_value_" + h].to_numpy(dtype=float) for h in heads}
    pos = {g: i for i, g in enumerate(V["hgnc"])}
    def py_fast():
        return [(g, h, src[h][pos[g]], val[h][pos[g]]) for h, g in q]
    t_dict, res = med(py_fast)
    exp += [f"{g}\t{h}\t{s}\t{fmt(v)}" for g, h, s, v in res]
    (work / "lookup_expected.tsv").write_text("\n".join(exp) + "\n")
    def rs_lookup():
        with open(work / "lookup_rust.tsv", "w") as f:
            subprocess.run([rs, "lookup", str(work / "served.tsv"), str(work / "queries.tsv")], stdout=f, check=True)
    t_rs, _ = med(rs_lookup)
    c = subprocess.run([rs, "compare", str(work / "lookup_rust.tsv"), str(work / "lookup_expected.tsv"), "2"], capture_output=True, text=True)
    print(f"lookup: {len(q):,} queries ({len(V):,} genes x {len(heads)} questions); python dict {t_dict:.3f} s; rust CLI end to end {t_rs:.3f} s; compare: {c.stdout.strip()} (exit {c.returncode})")
    # ---------------- topology on STRING v12 (>= 700)
    inf = pd.read_csv(info, sep="\t", usecols=[0], names=["protein"], header=0, compression="gzip")["protein"].tolist()
    idx = {p: i for i, p in enumerate(inf)}
    def edges(path):
        e = []
        for ch in pd.read_csv(path, sep=" ", compression="gzip", chunksize=2_000_000):
            ch = ch[ch["combined_score"] >= 700]
            e.append(np.column_stack([ch["protein1"].map(idx).to_numpy(), ch["protein2"].map(idx).to_numpy()]))
        e = np.concatenate(e); return e[~np.isnan(e.astype(float)).any(axis=1)].astype(int)
    Ea, Ep = edges(links), edges(phys)
    for nm, E in (("topology_edges_all.tsv", Ea), ("topology_edges_phys.tsv", Ep)):
        pd.DataFrame({"a": [inf[i] for i in E[:, 0]], "b": [inf[i] for i in E[:, 1]]}).to_csv(work / nm, sep="\t", header=False, index=False)
    (work / "topology_nodes.txt").write_text("\n".join(inf) + "\n")
    def adj(E):
        A = sparse.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(len(inf),) * 2).tocsr(); A = ((A + A.T) > 0).astype(float); A.setdiag(0); A.eliminate_zeros(); return A
    A, P = adj(Ea), adj(Ep)
    t_py, ref = med(lambda: feature_table.topology_basic(A, P))
    lines = ["node\tppi_physical_log1p_degree\tppi_clustering\tppi_mean_neighbour_log_degree"]
    lines += [f"{inf[i]}\t" + "\t".join(fmt(ref.iloc[i][c]) for c in ref.columns) for i in range(len(inf))]
    (work / "topology_expected.tsv").write_text("\n".join(lines) + "\n")
    def rs_top():
        with open(work / "topology_rust.tsv", "w") as f:
            subprocess.run([rs, "topology", str(work / "topology_nodes.txt"), str(work / "topology_edges_all.tsv"), str(work / "topology_edges_phys.tsv")], stdout=f, check=True)
    t_rs2, _ = med(rs_top)
    c = subprocess.run([rs, "compare", str(work / "topology_rust.tsv"), str(work / "topology_expected.tsv"), "1"], capture_output=True, text=True)
    print(f"topology: {len(inf):,} proteins, {len(Ea):,} combined and {len(Ep):,} physical edges; python scipy {t_py:.3f} s; rust CLI end to end {t_rs2:.3f} s; compare: {c.stdout.strip()} (exit {c.returncode})")


if __name__ == "__main__":
    main(*sys.argv[1:7])
