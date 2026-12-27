#!/usr/bin/env python3
"""27c_fetch_pg_and_sl.py — Fast direct download of ProteinGym v1.3 + SynLethDB (ShanghaiTech) + NCBI Genetic Interactions."""

import os
import subprocess
from pathlib import Path

ROOT = Path(os.path.join(os.environ.get("PROTGRAFT_ROOT", str(Path(__file__).resolve().parents[2])), "data/expansion"))
BIO = ROOT / "bio_new"
PG = ROOT / "proteingym"
BIO.mkdir(parents=True, exist_ok=True)
PG.mkdir(parents=True, exist_ok=True)


def dl(url: str, dst: Path, timeout: int = 180) -> bool:
    if dst.exists() and dst.stat().st_size > 2000:
        print(f"  [CACHED] {dst.name} ({dst.stat().st_size/1024:.1f} KB)", flush=True)
        return True
    r = subprocess.run(
        ["curl", "-sSL", "--fail", "--connect-timeout", "15", "--max-time", str(timeout), "-o", str(dst), url],
        capture_output=True, text=True,
    )
    if r.returncode == 0 and dst.exists() and dst.stat().st_size > 1000:
        print(f"  [OK] {dst.name} ({dst.stat().st_size/1024:.1f} KB)", flush=True)
        return True
    if dst.exists():
        dst.unlink()
    print(f"  [FAIL] {dst.name}: {r.stderr.strip()[:120]}", flush=True)
    return False


def main():
    print("[1. SynLethDB v2.0 (ShanghaiTech) + NCBI Human Genetic Interactions]", flush=True)
    dl("https://synlethdb.sist.shanghaitech.edu.cn/v2/static/download/Human_SL.csv", BIO / "synlethdb_human.csv", timeout=60)
    dl("https://synlethdb.sist.shanghaitech.edu.cn/v2/static/download/Human_SL.zip", BIO / "synlethdb_human.zip", timeout=60)
    dl("https://ftp.ncbi.nih.gov/gene/GeneRIF/interactions.gz", BIO / "ncbi_gene_interactions.gz", timeout=120)

    print("\n[2. ProteinGym v1.3 Reference & Substitutions Zip]", flush=True)
    ok_ref = dl("https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.3/DMS_substitutions.csv", PG / "DMS_substitutions.csv", timeout=60)
    if not ok_ref:
        ok_ref = dl("https://raw.githubusercontent.com/OATML-Markslab/ProteinGym/main/reference_files/DMS_substitutions.csv", PG / "DMS_substitutions.csv", timeout=60)
    if not ok_ref:
        dl("https://hf-mirror.com/datasets/OATML-Markslab/ProteinGym_v1.3/resolve/main/DMS_substitutions.csv", PG / "DMS_substitutions.csv", timeout=60)

    ok_zip = dl("https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.3/DMS_ProteinGym_substitutions.zip", PG / "DMS_ProteinGym_substitutions.zip", timeout=300)
    if not ok_zip:
        dl("https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.0/DMS_ProteinGym_substitutions.zip", PG / "DMS_ProteinGym_substitutions.zip", timeout=300)

    print("\n[3. Check downloaded sizes]", flush=True)
    for d in (BIO, PG):
        for f in sorted(d.iterdir()):
            print(f"  {d.name}/{f.name:48s} {f.stat().st_size/1024:9.1f} KB", flush=True)


if __name__ == "__main__":
    main()
