#!/usr/bin/env python3
"""27d_fetch_pg_hf.py — Download ProteinGym v1.3 human DMS assays fast via hf-mirror.com or resumable curl + kg4sl_dbid2name.csv."""

import os
import subprocess
import zipfile
from pathlib import Path

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

BIO = Path(os.path.join(os.environ.get("PROTGRAFT_ROOT", str(Path(__file__).resolve().parents[2])), "data/expansion/bio_new"))
PG = Path(os.path.join(os.environ.get("PROTGRAFT_ROOT", str(Path(__file__).resolve().parents[2])), "data/expansion/proteingym"))
PG.mkdir(parents=True, exist_ok=True)

# 1. Grab kg4sl_dbid2name.csv cleanly
db_p = BIO / "kg4sl_dbid2name.csv"
if not db_p.exists() or db_p.stat().st_size < 1000:
    subprocess.run(["curl", "-sSL", "--max-time", "30", "-o", str(db_p),
                    "https://raw.githubusercontent.com/JieZheng-ShanghaiTech/KG4SL/main/data/dbid2name.csv"], check=False)
print(f"kg4sl_dbid2name.csv: {db_p.stat().st_size if db_p.exists() else 0} bytes", flush=True)

# 2. Try huggingface_hub hf-mirror for OATML-Markslab/ProteinGym_v1.3 (or v1.1/v1.0)
zp = PG / "DMS_ProteinGym_substitutions.zip"
if not (zp.exists() and zp.stat().st_size > 40_000_000):
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi(endpoint="https://hf-mirror.com")
    for repo in ["OATML-Markslab/ProteinGym_v1.3", "OATML-Markslab/ProteinGym_v1.1", "OATML-Markslab/ProteinGym_v1.0", "OATML-Markslab/ProteinGym"]:
        try:
            files = api.list_repo_files(repo, repo_type="dataset")
            print(f"[HF {repo}] {len(files)} files, sample={files[:6]}", flush=True)
            # Check for zip or parquet
            z_cands = [f for f in files if "substitutions.zip" in f]
            if z_cands:
                loc = hf_hub_download(repo_id=repo, filename=z_cands[0], repo_type="dataset", local_dir=str(PG))
                if Path(loc).name != zp.name:
                    Path(loc).rename(zp)
                print(f"  [OK HF] {zp} ({zp.stat().st_size/1e6:.1f} MB)", flush=True)
                break
            csv_cands = [f for f in files if f.endswith(".csv") and "substitutions" in f.lower()]
            if len(csv_cands) >= 20:
                print(f"  [HF CSVs] Found {len(csv_cands)} individual DMS CSVs in {repo}!", flush=True)
                import pandas as pd
                ref = pd.read_csv(PG / "DMS_substitutions.csv")
                hum_fns = set(ref[ref["taxon"].astype(str).str.lower() == "human"]["DMS_filename"].astype(str))
                want = [f for f in files if Path(f).name in hum_fns]
                print(f"  Downloading {len(want)} human DMS CSVs from {repo} via hf-mirror...", flush=True)
                with zipfile.ZipFile(zp, "w", compression=zipfile.ZIP_DEFLATED) as zout:
                    for wf in want:
                        loc = hf_hub_download(repo_id=repo, filename=wf, repo_type="dataset")
                        zout.write(loc, arcname=Path(wf).name)
                print(f"  [OK PACKED] {zp} ({zp.stat().st_size/1e6:.1f} MB, {len(want)} human assays)", flush=True)
                break
        except Exception as e:
            print(f"  [skip {repo}] {str(e)[:120]}", flush=True)

# 3. Fallback: resumable multi-attempt curl -C - from MarksLab S3 (only 43 MB, takes ~4 chunks!)
if not (zp.exists() and zp.stat().st_size > 15_000_000):
    part = PG / "DMS_ProteinGym_substitutions.zip.part"
    url = "https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.3/DMS_ProteinGym_substitutions.zip"
    for attempt in range(1, 8):
        print(f"  Resumable curl attempt {attempt}/7...", flush=True)
        r = subprocess.run(["curl", "-L", "-C", "-", "--connect-timeout", "20", "--max-time", "180", "-o", str(part), url])
        sz = part.stat().st_size if part.exists() else 0
        print(f"    -> part size = {sz/1e6:.2f} MB (rc={r.returncode})", flush=True)
        if r.returncode == 0 and sz > 40_000_000:
            part.rename(zp)
            print(f"  [OK CURL] {zp} ({sz/1e6:.1f} MB)", flush=True)
            break
