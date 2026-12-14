"""One gene namespace: every source is mapped to current, approved HGNC ids before labels are built.

Order: approved HGNC id -> kept; withdrawn id merged into one approved gene -> that gene; missing / unknown id -> the
symbol (approved symbol, else a previous symbol, else an alias) if it points to exactly one approved gene; anything
else (withdrawn without successor, e.g. loci such as SPG14; ambiguous symbols) -> unresolved and counted.
Inputs are HGNC's public files: hgnc_complete_set.txt and withdrawn.txt.
"""
import re
from collections import Counter

import pandas as pd


def _norm_id(x):
    s = str(x).strip()
    if s in ("", "nan", "None", "<NA>"):
        return None
    s = s.split(".")[0]
    return s if s.startswith("HGNC:") else "HGNC:" + s


class GeneNamespace:
    def __init__(self, complete_set, withdrawn=None):
        H = pd.read_csv(complete_set, sep="\t", dtype=str, usecols=["hgnc_id", "symbol", "status", "prev_symbol", "alias_symbol"])
        H = H[H.status == "Approved"]
        self.approved = dict(zip(H.hgnc_id, H.symbol))
        self.by_symbol = {s: {h} for h, s in self.approved.items()}
        self.prev, self.alias = {}, {}
        for h, p, a in zip(H.hgnc_id, H.prev_symbol, H.alias_symbol):
            for col, d in ((p, self.prev), (a, self.alias)):
                for s in str(col).split("|"):
                    if s and s != "nan":
                        d.setdefault(s, set()).add(h)
        self.merged = {}
        if withdrawn is not None:
            W = pd.read_csv(withdrawn, sep="\t", dtype=str)
            for h, rep in zip(W.iloc[:, 0], W.iloc[:, 3].fillna("")):
                targets = {t for t in re.findall(r"(HGNC:\d+)\|[^|]*\|Approved", rep) if t in self.approved}
                if len(targets) == 1:
                    self.merged[h] = targets.pop()

    def _one(self, h, sym):
        if h in self.approved:
            return h, "approved id"
        if h in self.merged:
            return self.merged[h], "withdrawn id -> merged gene"
        s = None if sym is None else str(sym).strip()
        for d, how in ((self.by_symbol, "approved symbol"), (self.prev, "previous symbol"), (self.alias, "alias symbol")):
            hit = d.get(s, set()) if s else set()
            if len(hit) == 1:
                return next(iter(hit)), how
            if len(hit) > 1:
                return None, "ambiguous symbol"
        return None, "unresolved" if h is None else "withdrawn / unknown id"

    def resolve(self, ids, symbols=None, name=""):
        """Current approved HGNC ids ('HGNC:n' or None) for parallel lists of ids and symbols; prints a short report."""
        ids = list(ids)
        symbols = [None] * len(ids) if symbols is None else list(symbols)
        out, how = zip(*(self._one(_norm_id(i), s) for i, s in zip(ids, symbols))) if ids else ((), ())
        self.last_report = Counter(how)
        if name:
            print(f"{name}: " + ", ".join(f"{k} {v}" for k, v in self.last_report.most_common()))
        return list(out)


if __name__ == "__main__":  # self-check on a toy table
    import io
    cs = io.StringIO("hgnc_id\tsymbol\tstatus\tprev_symbol\talias_symbol\nHGNC:1\tAAA\tApproved\tOLD1\tX|Y\nHGNC:2\tBBB\tApproved\t\tY\n")
    wd = io.StringIO("HGNC_ID\tSTATUS\tWITHDRAWN_SYMBOL\tMERGED\nHGNC:9\tMerged/Split\tZZZ\tHGNC:2|BBB|Approved\nHGNC:8\tEntry Withdrawn\tSPG0\t\n")
    ns = GeneNamespace(cs, wd)
    r = ns.resolve(["HGNC:1", "9", "HGNC:8", None, None, None, None], [None, None, None, "OLD1", "X", "Y", "BBB"])
    assert r == ["HGNC:1", "HGNC:2", None, "HGNC:1", "HGNC:1", None, "HGNC:2"], r
    print("ok")
