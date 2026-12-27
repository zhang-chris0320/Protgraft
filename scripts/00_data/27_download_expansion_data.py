#!/usr/bin/env python3
"""
27_download_expansion_data.py — Download & verify all expansion datasets on AutoDL:
  1. 5 New Model Organism Proteomes + GO annotations via UniProt REST API
     (Mouse 10090, Fly 7227, Worm 6239, Arabidopsis 3702, E. coli K-12 83333)
     + audit exact 2022/2026 BioGRID MV-Physical edge counts for all 7 species!
  2. 3 Strong Cellular-Context Human Benchmarks:
     - Protein Half-Life / Turnover (Mathieson et al., Nature Communications 2018 ESM4)
     - LLPS Phase Separation (PhaSepDB / UniProt reviewed LLPS & biomolecular condensates)
     - Genetic / Synthetic Lethality Interactions (BioGRID Multi-Validated Genetic / BioGRID ORCS / SynLethDB)
  3. ProteinGym v1.3 Human Substitution DMS Assays (via MarksLab official S3 / HF mirror).
"""

from __future__ import annotations

import gzip
import io
import json
import os
import subprocess
import time
import urllib.parse
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(os.environ.get("PROTGRAFT_ROOT", str(Path(__file__).resolve().parents[2])))
EXP = ROOT / "data/expansion"
for sub in ("species", "bio_new", "proteingym"):
    (EXP / sub).mkdir(parents=True, exist_ok=True)


def dl(url: str, dst: Path, timeout: int = 120) -> bool:
    if dst.exists() and dst.stat().st_size > 1000:
        print(f"  [CACHED] {dst.name} ({dst.stat().st_size/1024:.1f} KB)", flush=True)
        return True
    try:
        cmd = ["curl", "-L", "-sS", "--fail", "--connect-timeout", "20", "--max-time", str(timeout), "-o", str(dst), url]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode == 0 and dst.exists() and dst.stat().st_size > 500:
            print(f"  [OK] {dst.name} ({dst.stat().st_size/1024:.1f} KB)", flush=True)
            return True
        if dst.exists():
            dst.unlink()
        print(f"  [FAIL] {dst.name}: {r.stderr.strip()[:140]}", flush=True)
        return False
    except Exception as e:
        print(f"  [ERR] {dst.name}: {e}", flush=True)
        return False


def audit_biogrid_species() -> dict:
    """Count exact 2022 vs 2026 physical PPI edges for all 7 target species in existing BioGRID zips."""
    bg_dir = ROOT / "data/raw/biogrid"
    target_tax = {
        "human": {"9606"},
        "mouse": {"10090"},
        "fly": {"7227"},
        "worm": {"6239"},
        "arabidopsis": {"3702"},
        "yeast": {"559292", "4932"},
        "ecoli": {"511145", "83333", "562"},
    }
    tax2sp = {t: sp for sp, ts in target_tax.items() for t in ts}
    counts = {"2022": Counter(), "2026": Counter()}
    for yr, fn in [("2022", "BIOGRID-MV-Physical-4.4.216.tab3.zip"), ("2026", "BIOGRID-MV-Physical-5.0.264.tab3.zip")]:
        zp = bg_dir / fn
        with zipfile.ZipFile(zp) as zf:
            tname = [n for n in zf.namelist() if n.endswith(".txt")][0]
            with zf.open(tname) as fh:
                hdr = fh.readline().decode("utf-8", errors="ignore").rstrip("\n").split("\t")
                i_ta = hdr.index("Organism ID Interactor A")
                i_tb = hdr.index("Organism ID Interactor B")
                for raw in fh:
                    parts = raw.decode("utf-8", errors="ignore").rstrip("\n").split("\t")
                    if len(parts) <= max(i_ta, i_tb):
                        continue
                    ta, tb = parts[i_ta], parts[i_tb]
                    sa, sb = tax2sp.get(ta), tax2sp.get(tb)
                    if sa is not None and sa == sb:
                        counts[yr][sa] += 1
    out = {sp: {"rows_2022": counts["2022"][sp], "rows_2026": counts["2026"][sp]} for sp in target_tax}
    print("[1. BioGRID 7-Species MV-Physical Audit]:", json.dumps(out, indent=2), flush=True)
    return out


def download_species_proteomes() -> dict:
    """Download canonical reviewed (or reference) UniProt TSVs with Sequence + Gene Names + GO."""
    specs = [
        ("mouse", "10090", True),
        ("fly", "7227", True),
        ("worm", "6239", True),
        ("arabidopsis", "3702", True),
        ("ecoli", "83333", True),
    ]
    res = {}
    fields = "accession,gene_primary,gene_synonym,sequence,length,go_f,go_c,go_p"
    for sp, tax, rev in specs:
        dst = EXP / "species" / f"{sp}_uniprot.tsv.gz"
        q = f"(organism_id:{tax}) AND (reviewed:true)" if rev else f"(organism_id:{tax})"
        url = (
            "https://rest.uniprot.org/uniprotkb/stream?"
            + urllib.parse.urlencode({"compressed": "true", "fields": fields, "format": "tsv", "query": q})
        )
        ok = dl(url, dst, timeout=180)
        if ok:
            with gzip.open(dst, "rt", encoding="utf-8", errors="ignore") as f:
                n_lines = sum(1 for _ in f) - 1
            print(f"    -> {sp} (tax={tax}): {n_lines:,} reviewed proteins", flush=True)
            res[sp] = {"tax": tax, "n_proteins": n_lines, "file": str(dst)}
            # If fly/worm reviewed count is small (<5000), also note BioGRID uses gene symbols; reviewed Swiss-Prot is super clean!
            if sp in ("fly", "worm") and n_lines < 5000:
                # Download reference proteome canonical entries as supplemental mapping for higher BioGRID coverage
                dst_ref = EXP / "species" / f"{sp}_refproteome.tsv.gz"
                up_id = "UP000000803" if sp == "fly" else "UP000001940"
                q2 = f"(proteome:{up_id})"
                url2 = (
                    "https://rest.uniprot.org/uniprotkb/stream?"
                    + urllib.parse.urlencode({"compressed": "true", "fields": fields, "format": "tsv", "query": q2})
                )
                if dl(url2, dst_ref, timeout=240):
                    with gzip.open(dst_ref, "rt", encoding="utf-8", errors="ignore") as f:
                        n2 = sum(1 for _ in f) - 1
                    print(f"    -> {sp} reference proteome ({up_id}): {n2:,} proteins", flush=True)
                    res[sp]["n_refproteome"] = n2
                    res[sp]["ref_file"] = str(dst_ref)
    # Also fetch STRING physical interactions for E. coli / Mouse / Fly / Worm / Arabidopsis if BioGRID MV-Physical is sparse for any species!
    # Check E. coli STRING v12.0 physical links (tiny ~1.5 MB!)
    for sp, tax in [("ecoli", "511145"), ("mouse", "10090"), ("fly", "7227"), ("worm", "6239"), ("arabidopsis", "3702")]:
        dst_str = EXP / "species" / f"{sp}_string_phys.txt.gz"
        dst_inf = EXP / "species" / f"{sp}_string_info.txt.gz"
        dl(f"https://stringdb-downloads.org/download/protein.physical.links.v12.0/{tax}.protein.physical.links.v12.0.txt.gz", dst_str, timeout=180)
        dl(f"https://stringdb-downloads.org/download/protein.info.v12.0/{tax}.protein.info.v12.0.txt.gz", dst_inf, timeout=120)
    return res


def download_new_bio_tasks() -> dict:
    """Download 3 strong cellular-context human downstream benchmarks."""
    res = {}
    bio = EXP / "bio_new"

    # (A) Protein Half-Life / Turnover (Mathieson et al., Nature Communications 2018, 5 primary human cell types)
    print("\n[2A. Protein Turnover (Mathieson et al. Nat. Commun. 2018)]", flush=True)
    ok_turn = dl(
        "https://static-content.springer.com/esm/art%3A10.1038%2Fs41467-018-03106-1/MediaObjects/41467_2018_3106_MOESM4_ESM.xlsx",
        bio / "mathieson2018_turnover.xlsx",
        timeout=120,
    )
    res["turnover_mathieson2018"] = ok_turn

    # (B) LLPS Phase Separation (PhaSepDB + PhaSePro + UniProt reviewed LLPS/condensate annotations)
    print("\n[2B. Liquid-Liquid Phase Separation (LLPS)]", flush=True)
    ok_psp = dl("https://phasepro.elte.hu/download_full.tsv", bio / "phasepro_full.tsv", timeout=90)
    ok_psdb = dl("http://db.phasep.pro/static/data/phasepdbv2_1_all.xlsx", bio / "phasepdb_v2_1.xlsx", timeout=90)
    # Reliable official UniProt reviewed human LLPS / membraneless organelle query (stress granules, P-bodies, nucleolus, Cajal, paraspeckles, PML)
    llps_q = '(organism_id:9606) AND (reviewed:true) AND (cc_subcellular_location:"stress granule" OR cc_subcellular_location:"P-body" OR cc_subcellular_location:"PML body" OR cc_subcellular_location:"Cajal body" OR cc_subcellular_location:"paraspeckle" OR cc_subcellular_location:"nuclear speckle" OR ft_region:"phase separation" OR cc_function:"phase separation")'
    llps_url = "https://rest.uniprot.org/uniprotkb/stream?" + urllib.parse.urlencode(
        {"compressed": "false", "fields": "accession,gene_primary,cc_subcellular_location", "format": "tsv", "query": llps_q}
    )
    ok_up_llps = dl(llps_url, bio / "uniprot_human_llps_mlo.tsv", timeout=120)
    # Also try PhaSepDB / LLPSDB GitHub mirrors
    dl("https://raw.githubusercontent.com/Mingjian-Jiang/LLPS-Predict/main/data/human_LLPS.csv", bio / "github_llps.csv", timeout=45)
    dl("https://raw.githubusercontent.com/PhaSePred/PhaSePred/master/data/SaPS_human.txt", bio / "phasepred_saps.txt", timeout=45)
    dl("https://raw.githubusercontent.com/PhaSePred/PhaSePred/master/data/PdPS_human.txt", bio / "phasepred_pdps.txt", timeout=45)
    res["llps"] = {"phasepro": ok_psp, "phasepdb": ok_psdb, "uniprot_mlo": ok_up_llps}

    # (C) Synthetic Lethality / Genetic Interactions (BioGRID Genetic Interactions + SynLethDB)
    print("\n[2C. Genetic & Synthetic Lethality Interactions]", flush=True)
    ok_bg_gen = dl(
        "https://downloads.thebiogrid.org/Download/BioGRID/Release-Archive/BIOGRID-4.4.216/BIOGRID-SYSTEM-4.4.216.tab3.zip",
        bio / "biogrid_system_4.4.216.zip",
        timeout=180,
    )
    # Even better: BioGRID ALL release for human organism only (BIOGRID-ORGANISM-Homo_sapiens) has ALL Synthetic Lethality & Negative Genetic interactions!
    ok_bg_hs = dl(
        "https://downloads.thebiogrid.org/Download/BioGRID/Release-Archive/BIOGRID-4.4.238/BIOGRID-ORGANISM-4.4.238.tab3.zip",
        bio / "biogrid_organism_4.4.238.zip",
        timeout=240,
    )
    # Also try SynLethDB direct CSV from GitHub/official
    ok_sl = dl(
        "https://raw.githubusercontent.com/JieZheng-ShanghaiTech/SynLethDB/master/Human_SL.csv",
        bio / "synlethdb_human.csv",
        timeout=90,
    )
    res["synthetic_lethality"] = {"biogrid_system": ok_bg_gen, "biogrid_organism": ok_bg_hs, "synlethdb": ok_sl}
    return res


def download_proteingym() -> dict:
    """Download ProteinGym v1.3 reference metadata and human substitution DMS zip."""
    print("\n[3. ProteinGym v1.3 DMS Benchmark]", flush=True)
    pg = EXP / "proteingym"
    ok_ref = dl(
        "https://raw.githubusercontent.com/OATML-Markslab/ProteinGym/main/reference_files/DMS_substitutions.csv",
        pg / "DMS_substitutions.csv",
        timeout=90,
    )
    if not ok_ref:
        ok_ref = dl(
            "https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.3/DMS_substitutions.csv",
            pg / "DMS_substitutions.csv",
            timeout=90,
        )
    # Official MarksLab v1.3 DMS_ProteinGym_substitutions.zip (~140 MB — super fast!)
    ok_zip = dl(
        "https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.3/DMS_ProteinGym_substitutions.zip",
        pg / "DMS_ProteinGym_substitutions.zip",
        timeout=300,
    )
    if not ok_zip:
        ok_zip = dl(
            "https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.0/DMS_ProteinGym_substitutions.zip",
            pg / "DMS_ProteinGym_substitutions.zip",
            timeout=300,
        )
    return {"reference_csv": ok_ref, "dms_zip": ok_zip}


def main() -> None:
    t0 = time.time()
    summary = {}
    summary["biogrid_7species"] = audit_biogrid_species()
    summary["species_proteomes"] = download_species_proteomes()
    summary["new_bio_tasks"] = download_new_bio_tasks()
    summary["proteingym"] = download_proteingym()
    (EXP / "download_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\n[27_download] DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
