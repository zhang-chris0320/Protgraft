#!/usr/bin/env python3
"""27b_fix_bio_downloads.py — Fetch exact Mathieson 2018 full half-lives xlsx + Human Genetic/SL dataset."""

import os
import re
import subprocess
from pathlib import Path

BIO = Path(os.path.join(os.environ.get("PROTGRAFT_ROOT", str(Path(__file__).resolve().parents[2])), "data/expansion/bio_new"))
BIO.mkdir(parents=True, exist_ok=True)


def fetch_mathieson():
    # Probe Nature Communications s41467-018-03106-1 MOESM links directly
    r = subprocess.run(
        ["curl", "-sL", "--max-time", "30", "https://www.nature.com/articles/s41467-018-03106-1"],
        capture_output=True, text=True,
    )
    urls = sorted(set(re.findall(r"https://static-content\.springer\.com/esm/[^\"'<> ]+MOESM\d+_ESM\.[a-zA-Z0-9]+", r.stdout)))
    print(f"Found {len(urls)} MOESM URLs for Mathieson 2018:", flush=True)
    for u in urls:
        name = u.split("/")[-1]
        head = subprocess.run(["curl", "-sIL", "--max-time", "15", u], capture_output=True, text=True).stdout
        cl = re.findall(r"(?i)content-length:\s*(\d+)", head)
        sz = int(cl[-1]) if cl else -1
        print(f"  {name}: {sz/1024:.1f} KB  ({u})", flush=True)
        # Download any xlsx > 500 KB (that's the full protein half-lives table!)
        if name.endswith(".xlsx") and sz > 500_000:
            dst = BIO / f"mathieson2018_{name}"
            if not dst.exists() or dst.stat().st_size < 500_000:
                subprocess.run(["curl", "-sSL", "--fail", "--max-time", "120", "-o", str(dst), u], check=False)
                print(f"    -> Saved {dst.name} ({dst.stat().st_size/1024:.1f} KB)", flush=True)


def fetch_human_genetic():
    # Fast, clean human synthetic lethality / genetic interaction mirrors:
    # 1. BioGRID 4.4.242 SYSTEM zip (often faster CDN mirror) or SynLethDB v2.0 / v3.0
    cands = [
        ("biogrid_system_latest.zip", "https://downloads.thebiogrid.org/Download/BioGRID/Latest-Release/BIOGRID-SYSTEM-LATEST.tab3.zip"),
        ("synlethdb_v2.tsv", "https://raw.githubusercontent.com/Edison-L/SLGNN/main/data/Human_SL.csv"),
        ("synlethdb_krg.csv", "https://raw.githubusercontent.com/JieZheng-ShanghaiTech/KG4SL/main/data/sl2id.txt"),
        ("synlethdb_kg4sl_ent.txt", "https://raw.githubusercontent.com/JieZheng-ShanghaiTech/KG4SL/main/data/gene2id.txt"),
        ("synlethdb_slbench.csv", "https://raw.githubusercontent.com/zy972014452/SLBench/main/data/SynLethDB_v2/Human_SL.csv"),
    ]
    for fn, url in cands:
        dst = BIO / fn
        if dst.exists() and dst.stat().st_size > 2000:
            print(f"  [CACHED] {fn} ({dst.stat().st_size/1024:.1f} KB)", flush=True)
            continue
        r = subprocess.run(["curl", "-sSL", "--fail", "--connect-timeout", "15", "--max-time", "90", "-o", str(dst), url], capture_output=True, text=True)
        if r.returncode == 0 and dst.exists() and dst.stat().st_size > 1000:
            print(f"  [OK] {fn} ({dst.stat().st_size/1024:.1f} KB)", flush=True)
        else:
            if dst.exists():
                dst.unlink()
            print(f"  [FAIL] {fn}: {r.stderr.strip()[:100]}", flush=True)


if __name__ == "__main__":
    fetch_mathieson()
    fetch_human_genetic()
