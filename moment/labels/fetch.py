"""Dated raw snapshots of public label sources: GenCC submissions, Gene2Phenotype (all panels), PanelApp England / Australia green genes.
Each file is stored unchanged with a MANIFEST.json entry (url, retrieval time, bytes, md5). Gene-level public data only."""
import hashlib
import json
import time
import urllib.request
from pathlib import Path

UA = {"User-Agent": "Mozilla/5.0 (MOMENT gene-label snapshot)"}
SOURCES = {
    "gencc_submissions.tsv": ["https://search.thegencc.org/download/action/submissions-export-tsv"],
    "g2p_all_panels.csv": ["https://www.ebi.ac.uk/gene2phenotype/api/panel/all/download/", "https://www.ebi.ac.uk/gene2phenotype/api/panel/all/download"],
    "panelapp_england_green.json": ["panelapp:https://panelapp.genomicsengland.co.uk"],
    "panelapp_australia_green.json": ["panelapp:https://panelapp-aus.org"],
}


def _get(url, timeout=300):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
        return r.read()


def _panelapp(base):
    rows, url = [], f"{base}/api/v1/genes/?confidence_level=3&page=1"
    while url:
        d = json.loads(_get(url, 120))
        rows += d["results"]
        url = d.get("next")
        time.sleep(0.3)
    return json.dumps(rows).encode()


def fetch(out_dir, sources=SOURCES):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    man_path = out / "MANIFEST.json"
    man = json.loads(man_path.read_text()) if man_path.exists() else {}
    for name, urls in sources.items():
        for u in urls:
            try:
                b = _panelapp(u.split(":", 1)[1]) if u.startswith("panelapp:") else _get(u)
                if len(b) < 1000:
                    raise ValueError(f"too small ({len(b)} bytes)")
                (out / name).write_bytes(b)
                man[name] = {"url": u, "retrieved": time.strftime("%F %T %Z"), "bytes": len(b), "md5": hashlib.md5(b).hexdigest()}
                print("ok", name, len(b), flush=True)
                break
            except Exception as e:  # keep going: one source failing must not stop the others
                print("fail", name, u, str(e)[:120], flush=True)
    man_path.write_text(json.dumps(man, indent=1))
    return man
