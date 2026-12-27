#!/usr/bin/env python3
"""
47_run_am_685_rescued_bio_discovery.py — Item 6 (P2 Biological Discovery Dry-Lab):
Deep structural, post-translational, evolutionary, and dosage-sensitivity profiling of the
685 ClinVar 2026 pathogenic variants missed by standalone AlphaMissense at FPR=0.10
but rescued by AM + ProtGraft (ESM-2 150M & 3D SaProt 650M).

Quantifies across 4 cohorts (Rescued_685 vs AM_Caught vs Both_Missed vs Benign, plus Uniquely_Rescued_over_AM+Frozen):
  1. Exact AlphaFoldDB v6 residue pLDDT (from downloaded AF-{uid}-F1-model_v6.pdb files)
     + fraction in disordered / low-confidence regions (pLDDT < 70, pLDDT < 50) vs structured core (pLDDT >= 90)
     + Foldseek 3Di disordered-loop 'D' token fraction
  2. Exact 3D solvent exposure / burial from AlphaFold v6 coordinates:
     - Relative Solvent Accessibility (RSA) via golden-spiral 92-point Shrake-Rupley sphere SASA / Tien 2013 maxASA
     - C-alpha 10A neighbor burial count (n_ca_10A; exposed <= 14 vs buried >= 20)
  3. Distance to nearest dbPTM 2021 modification site (exact site d=0, <=5 aa, <=10 aa, <=20 aa, median distance,
     and 3D C-alpha distance in Angstroms when PDB available)
  4. ClinGen Haploinsufficiency (HI=3) vs Autosomal Recessive (AR=30) odds ratio & Fisher exact test,
     gnomAD v4.1 LOEUF & pLI, BioGRID PPI degree, and CORUM complex membership
  5. Concrete flagship rescued pathogenic variant cases (IDR/surface/PTM-proximal HI=3 complex variants)
  6. Bonus: DepMap/Achilles co-dependency corroboration of top zero-PPI synthetic lethality candidates
"""
from __future__ import annotations

import concurrent.futures
import importlib.util
import json
import math
import sys
import time
import urllib.request
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu

ROOT = Path(os.environ.get("PROTGRAFT_ROOT", Path(__file__).resolve().parents[2]))
PROC = ROOT / "data/processed"
BIO = ROOT / "data/bio_external"
RES = ROOT / "results"
PDB_DIR = ROOT / "cache/af_pdbs_v6"
PDB_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

spec6 = importlib.util.spec_from_file_location("ev06", str(ROOT / "scripts/04_clinical_and_3d_structure/06_eval_clinvar_bioplex_stats.py"))
ev06 = importlib.util.module_from_spec(spec6)
spec6.loader.exec_module(ev06)

# Tien et al. (2013) theoretical max ASA (Angstrom^2) per 1-letter amino acid
MAX_ASA = {
    "A": 129.0, "R": 274.0, "N": 195.0, "D": 193.0, "C": 167.0,
    "E": 223.0, "Q": 225.0, "G": 104.0, "H": 224.0, "I": 197.0,
    "L": 201.0, "K": 236.0, "M": 224.0, "F": 240.0, "P": 159.0,
    "S": 155.0, "T": 172.0, "W": 285.0, "Y": 263.0, "V": 174.0,
}
AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLU": "E", "GLN": "Q", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}
VDW_R = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80}
PROBE_R = 1.40

# Precompute 92 golden-spiral unit sphere points for fast accurate Shrake-Rupley SASA
def _fibonacci_sphere(n: int = 92) -> np.ndarray:
    i = np.arange(n, dtype=np.float32) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / n)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * i
    return np.stack([np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)], axis=1)

SPHERE_PTS = _fibonacci_sphere(92)


def fetch_afdb_pdb(uid: str) -> Optional[Path]:
    dst = PDB_DIR / f"{uid}.pdb"
    if dst.exists() and dst.stat().st_size > 2000:
        return dst
    # Check existing real pdb cache first
    alt = ROOT / "cache/af_pdbs_real" / f"{uid}.pdb"
    if alt.exists() and alt.stat().st_size > 2000:
        return alt
    url = f"https://alphafold.ebi.ac.uk/files/AF-{uid}-F1-model_v6.pdb"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            data = resp.read()
        if len(data) > 2000 and b"ATOM" in data[:4000]:
            dst.write_bytes(data)
            return dst
    except Exception:
        pass
    return None


def parse_pdb_for_positions(pdb_path: Path, query_positions: List[int], ptm_positions: List[int]) -> Dict[int, Dict]:
    """Extract exact residue pLDDT, C-alpha 10A neighbor count, exact Shrake-Rupley RSA, and 3D C-alpha dist to nearest PTM."""
    ca_coords: Dict[int, np.ndarray] = {}
    ca_plddt: Dict[int, float] = {}
    res_name: Dict[int, str] = {}
    atoms_xyz: List[Tuple[float, float, float]] = []
    atoms_r: List[float] = []
    atoms_res: List[int] = []

    with open(pdb_path, "r") as fh:
        for ln in fh:
            if not ln.startswith("ATOM  "):
                continue
            atom = ln[12:16].strip()
            r3 = ln[17:20].strip()
            try:
                resnum = int(ln[22:26].strip())
                x = float(ln[30:38]); y = float(ln[38:46]); z = float(ln[46:54])
                bfac = float(ln[60:66])
            except ValueError:
                continue
            elem = ln[76:78].strip() if len(ln) >= 78 else atom[0]
            r = VDW_R.get(elem, 1.70) + PROBE_R
            atoms_xyz.append((x, y, z))
            atoms_r.append(r)
            atoms_res.append(resnum)
            if atom == "CA":
                ca_coords[resnum] = np.array([x, y, z], dtype=np.float32)
                ca_plddt[resnum] = bfac
                res_name[resnum] = AA3_TO_1.get(r3, "A")

    if not ca_coords:
        return {}

    xyz_all = np.asarray(atoms_xyz, dtype=np.float32)
    r_all = np.asarray(atoms_r, dtype=np.float32)
    res_all = np.asarray(atoms_res, dtype=np.int32)

    ca_res_ids = np.asarray(sorted(ca_coords.keys()), dtype=np.int32)
    ca_xyz = np.stack([ca_coords[k] for k in ca_res_ids], axis=0)

    ptm_ca = np.stack([ca_coords[p] for p in ptm_positions if p in ca_coords], axis=0) if ptm_positions else None

    out: Dict[int, Dict] = {}
    for pos in set(query_positions):
        if pos not in ca_coords:
            continue
        c0 = ca_coords[pos]
        # C-alpha 10A neighbor count (excluding self)
        d_ca = np.linalg.norm(ca_xyz - c0[None, :], axis=1)
        n_ca_10 = int(((d_ca > 0.1) & (d_ca <= 10.0)).sum())

        # Exact Shrake-Rupley SASA for heavy atoms of residue pos
        sel = np.where(res_all == pos)[0]
        # Pre-filter neighbor atoms within 12A of residue CA for speed
        near = np.where(np.linalg.norm(xyz_all - c0[None, :], axis=1) <= 12.0)[0]
        near_xyz = xyz_all[near]
        near_r2 = (r_all[near] ** 2)
        sasa = 0.0
        for ai in sel:
            ax = xyz_all[ai]
            ar = r_all[ai]
            pts = ax[None, :] + ar * SPHERE_PTS  # [92, 3]
            # Exclude self atom
            m_other = near != ai
            o_xyz = near_xyz[m_other]
            o_r2 = near_r2[m_other]
            if len(o_xyz) == 0:
                exposed_frac = 1.0
            else:
                # dist^2 [92, M]
                diff = pts[:, None, :] - o_xyz[None, :, :]
                d2 = np.sum(diff * diff, axis=-1)
                buried = np.any(d2 < o_r2[None, :], axis=1)
                exposed_frac = float(np.mean(~buried))
            sasa += 4.0 * math.pi * (ar ** 2) * exposed_frac
        max_asa = MAX_ASA.get(res_name.get(pos, "A"), 180.0)
        rsa = min(1.0, sasa / max_asa)

        d3_ptm = float(np.min(np.linalg.norm(ptm_ca - c0[None, :], axis=1))) if (ptm_ca is not None and len(ptm_ca) > 0) else np.nan
        out[pos] = {
            "plddt": float(ca_plddt[pos]),
            "rsa": float(rsa),
            "n_ca_10A": n_ca_10,
            "ptm_dist_3d_A": d3_ptm,
        }
    return out


def summarize_cohort(df_sub: pd.DataFrame) -> Dict:
    n = len(df_sub)
    plddt = df_sub["plddt"].dropna().to_numpy()
    rsa = df_sub["rsa"].dropna().to_numpy()
    nca = df_sub["n_ca_10A"].dropna().to_numpy()
    ptm_d = df_sub["ptm_seq_dist"].dropna().to_numpy()
    ptm_3d = df_sub["ptm_dist_3d_A"].dropna().to_numpy()
    loeuf = df_sub["loeuf"].dropna().to_numpy()
    pli = df_sub["pli"].dropna().to_numpy()
    deg = df_sub["ppi_deg"].dropna().to_numpy()
    d3i = df_sub["is_3di_D"].dropna().to_numpy()

    hi_n = int((df_sub["clingen_hi"] == 1).sum())
    ar_n = int((df_sub["clingen_ar"] == 1).sum())
    cg_n = hi_n + ar_n

    return {
        "n_variants": int(n),
        "n_unique_genes": int(df_sub["uniprot_acc"].nunique()),
        "am_score_median": round(float(df_sub["am_raw"].median()), 4),
        "plddt_n": int(len(plddt)),
        "plddt_median": round(float(np.median(plddt)), 2) if len(plddt) else None,
        "plddt_mean": round(float(np.mean(plddt)), 2) if len(plddt) else None,
        "pct_plddt_lt70_disordered": round(100.0 * float(np.mean(plddt < 70.0)), 2) if len(plddt) else None,
        "pct_plddt_lt50_very_low": round(100.0 * float(np.mean(plddt < 50.0)), 2) if len(plddt) else None,
        "pct_plddt_ge90_core": round(100.0 * float(np.mean(plddt >= 90.0)), 2) if len(plddt) else None,
        "pct_3di_D_loop": round(100.0 * float(np.mean(d3i)), 2) if len(d3i) else None,
        "rsa_median": round(float(np.median(rsa)), 4) if len(rsa) else None,
        "rsa_mean": round(float(np.mean(rsa)), 4) if len(rsa) else None,
        "pct_surface_exposed_rsa_ge025": round(100.0 * float(np.mean(rsa >= 0.25)), 2) if len(rsa) else None,
        "pct_buried_rsa_lt010": round(100.0 * float(np.mean(rsa < 0.10)), 2) if len(rsa) else None,
        "n_ca_10A_median": round(float(np.median(nca)), 2) if len(nca) else None,
        "pct_ptm_protein_has_any": round(100.0 * float((df_sub["ptm_seq_dist"].notna()).mean()), 2),
        "ptm_seq_dist_median_aa": round(float(np.median(ptm_d)), 1) if len(ptm_d) else None,
        "pct_ptm_within_0aa_exact": round(100.0 * float((df_sub["ptm_seq_dist"] == 0).mean()), 2),
        "pct_ptm_within_5aa": round(100.0 * float((df_sub["ptm_seq_dist"] <= 5).mean()), 2),
        "pct_ptm_within_10aa": round(100.0 * float((df_sub["ptm_seq_dist"] <= 10).mean()), 2),
        "pct_ptm_within_20aa": round(100.0 * float((df_sub["ptm_seq_dist"] <= 20).mean()), 2),
        "ptm_dist_3d_median_A": round(float(np.median(ptm_3d)), 2) if len(ptm_3d) else None,
        "pct_ptm_3d_within_10A": round(100.0 * float((df_sub["ptm_dist_3d_A"] <= 10.0).mean()), 2) if len(ptm_3d) else None,
        "clingen_hi3_count": hi_n,
        "clingen_ar30_count": ar_n,
        "pct_clingen_hi3_all": round(100.0 * hi_n / max(n, 1), 2),
        "pct_clingen_hi3_among_cg": round(100.0 * hi_n / max(cg_n, 1), 2) if cg_n else None,
        "gnomad_loeuf_median": round(float(np.median(loeuf)), 4) if len(loeuf) else None,
        "pct_gnomad_pli_ge09": round(100.0 * float(np.mean(pli >= 0.9)), 2) if len(pli) else None,
        "biogrid_ppi_deg_median": round(float(np.median(deg)), 1) if len(deg) else None,
        "pct_in_corum_complex": round(100.0 * float(df_sub["in_corum"].mean()), 2),
    }


def main() -> None:
    t0 = time.time()
    print("[47_discovery] Profiling 685 AlphaMissense-missed ClinVar 2026 rescued pathogenic variants...", flush=True)

    meta = pd.read_csv(PROC / "proteins_meta.tsv", sep="\t")
    acc_to_gene = dict(zip(meta["uniprot_acc"], meta["gene_symbol"].fillna(meta["uniprot_acc"])))
    gene_to_acc = {}
    for a, g in acc_to_gene.items():
        gene_to_acc.setdefault(g, a)

    # Reconstruct exact 20,454 matched ClinVar 2026 dataframe aligned 1:1 with alphamissense_synergy_probs_v1.npz
    dfd = pd.read_parquet(PROC / "labels_clinvar_temporal_delta_2star.parquet")
    am_df = pd.read_parquet(BIO / "clinvar_alphamissense.parquet")
    am_lookup = {(uid, pv): float(sc) for uid, pv, sc in zip(am_df["uniprot_id"], am_df["protein_variant"], am_df["am_pathogenicity"])}
    del am_df

    am26 = np.full(len(dfd), np.nan, dtype=np.float32)
    pvars = []
    for i, (acc, ref, pos, alt) in enumerate(zip(dfd["uniprot_acc"], dfd["aa_ref"], dfd["aa_pos"], dfd["aa_alt"])):
        r1, a1 = ev06.norm_aa(ref), ev06.norm_aa(alt)
        pv = f"{r1}{int(pos)}{a1}" if (r1 and a1) else ""
        pvars.append(pv)
        if pv:
            sc = am_lookup.get((acc, pv))
            if sc is not None:
                am26[i] = sc
    dfd["protein_variant"] = pvars
    dfd["am_raw_chk"] = am26
    m26 = np.isfinite(am26)
    df = dfd[m26].reset_index(drop=True)

    z = np.load(RES / "alphamissense_synergy_probs_v1.npz", allow_pickle=True)
    assert len(df) == len(z["y26"]), f"Length mismatch: {len(df)} vs {len(z['y26'])}"
    assert np.array_equal(df["label"].to_numpy().astype(np.int32), z["y26"]), "Label alignment mismatch!"
    assert np.allclose(df["am_raw_chk"].to_numpy(), z["am_raw"], atol=1e-5), "AM score alignment mismatch!"

    df["am_raw"] = z["am_raw"]
    df["pg_am"] = z["esm2_150m_pg_am"]
    df["frz_am"] = z["esm2_150m_frz_am"]
    df["sap_pg_am"] = z["saprot_650m_pg_am"]
    df["gene"] = df["uniprot_acc"].map(acc_to_gene)

    y = df["label"].to_numpy()
    neg_m, pos_m = (y == 0), (y == 1)
    thr_am = float(np.quantile(df["am_raw"].to_numpy()[neg_m], 0.90))
    thr_pg_am = float(np.quantile(df["pg_am"].to_numpy()[neg_m], 0.90))
    thr_frz_am = float(np.quantile(df["frz_am"].to_numpy()[neg_m], 0.90))

    am_miss = pos_m & (df["am_raw"].to_numpy() < thr_am)
    rescued = am_miss & (df["pg_am"].to_numpy() >= thr_pg_am)
    unique_over_frz = rescued & (df["frz_am"].to_numpy() < thr_frz_am)
    both_missed = am_miss & (df["pg_am"].to_numpy() < thr_pg_am)
    am_caught = pos_m & (df["am_raw"].to_numpy() >= thr_am)

    print(
        f"  Exact aligned cohorts (n={len(df):,}): AM_caught={int(am_caught.sum())}, AM_miss={int(am_miss.sum())}, "
        f"Rescued_by_AM+PG={int(rescued.sum())} (Uniquely_over_AM+Frz={int(unique_over_frz.sum())}), Both_missed={int(both_missed.sum())}",
        flush=True,
    )

    # 1. Load dbPTM 2021 sites per protein
    ptm_df = pd.read_parquet(PROC / "channel_ptm.parquet")
    ptm_sites: Dict[str, List[Tuple[int, str]]] = {}
    for acc, pos, ptype in zip(ptm_df["uniprot_acc"], ptm_df["position"], ptm_df["ptm_type"]):
        ptm_sites.setdefault(acc, []).append((int(pos), str(ptype)))
    ptm_pos_arr = {acc: np.asarray([x[0] for x in lst], dtype=np.int32) for acc, lst in ptm_sites.items()}

    ptm_seq_dist = np.full(len(df), np.nan, dtype=np.float32)
    ptm_nearest_type = [""] * len(df)
    ptm_nearest_pos = np.full(len(df), -1, dtype=np.int32)
    for i, (acc, pos) in enumerate(zip(df["uniprot_acc"], df["aa_pos"])):
        arr = ptm_pos_arr.get(acc)
        if arr is not None and len(arr) > 0:
            diffs = np.abs(arr - int(pos))
            j = int(np.argmin(diffs))
            ptm_seq_dist[i] = float(diffs[j])
            ptm_nearest_pos[i] = int(arr[j])
            ptm_nearest_type[i] = ptm_sites[acc][j][1]
    df["ptm_seq_dist"] = ptm_seq_dist
    df["ptm_nearest_type"] = ptm_nearest_type
    df["ptm_nearest_pos"] = ptm_nearest_pos

    # 2. Load 3Di disordered-loop 'D' token
    af3di = pd.read_csv(PROC / "human_afdb_3di.tsv", sep="\t")
    seq3di_map = dict(zip(af3di["uniprot_acc"], af3di["seq_3di"].astype(str)))
    is_3di_D = np.full(len(df), np.nan, dtype=np.float32)
    for i, (acc, pos) in enumerate(zip(df["uniprot_acc"], df["aa_pos"])):
        s3 = seq3di_map.get(acc)
        p0 = int(pos) - 1
        if s3 and 0 <= p0 < len(s3):
            is_3di_D[i] = 1.0 if s3[p0] == "D" else 0.0
    df["is_3di_D"] = is_3di_D

    # 3. Load ClinGen HI=3 / AR=30, gnomAD v4.1 LOEUF & pLI, BioGRID PPI degree, CORUM membership
    hi_set, ar_set = set(), set()
    with open(BIO / "clingen_dosage.tsv", "r") as fh:
        for ln in fh:
            if ln.startswith("#") or not ln.strip(): continue
            parts = ln.rstrip("\n").split("\t")
            if len(parts) < 5: continue
            a = gene_to_acc.get(parts[0].strip())
            if a:
                if parts[4].strip() == "3": hi_set.add(a)
                elif parts[4].strip() == "30": ar_set.add(a)
    df["clingen_hi"] = df["uniprot_acc"].isin(hi_set).astype(np.int32)
    df["clingen_ar"] = df["uniprot_acc"].isin(ar_set).astype(np.int32)

    gn = pd.read_csv(BIO / "gnomad_v4.1_constraint.tsv", sep="\t", low_memory=False)
    lc = "lof.oe_ci.upper" if "lof.oe_ci.upper" in gn.columns else "oe_lof_upper"
    pc = "lof.pLI" if "lof.pLI" in gn.columns else "pLI"
    gc_col = "gene" if "gene" in gn.columns else gn.columns[0]
    loeuf_map, pli_map = {}, {}
    for _, row in gn.iterrows():
        a = gene_to_acc.get(str(row[gc_col]))
        if a and pd.notna(row.get(lc)):
            loeuf_map.setdefault(a, float(row[lc]))
            if pd.notna(row.get(pc)):
                pli_map.setdefault(a, float(row[pc]))
    df["loeuf"] = df["uniprot_acc"].map(loeuf_map)
    df["pli"] = df["uniprot_acc"].map(pli_map)

    ppi22_df = pd.read_parquet(PROC / "channel_ppi_2022.parquet")
    deg_cnt: Dict[str, int] = {}
    for u, v in zip(ppi22_df["src"], ppi22_df["dst"]):
        deg_cnt[u] = deg_cnt.get(u, 0) + 1
        deg_cnt[v] = deg_cnt.get(v, 0) + 1
    df["ppi_deg"] = df["uniprot_acc"].map(lambda a: deg_cnt.get(a, 0))

    corum_df = pd.read_csv(BIO / "corum_edges.txt", sep="\t", skiprows=[1], low_memory=False)
    corum_accs = {gene_to_acc[g] for g in corum_df["source"].astype(str) if g in gene_to_acc}
    df["in_corum"] = df["uniprot_acc"].isin(corum_accs).astype(np.int32)

    # 4. Load pre-parsed AlphaFoldDB v6 exact residue pLDDT, Shrake-Rupley RSA, n_ca_10A, 3D PTM dist
    pre_p = ROOT / "cache/path_struct_afdb_v6.json"
    pre_d = json.loads(pre_p.read_text()) if pre_p.exists() else {}
    struct_lookup = {}
    for uid, pos_d in pre_d.items():
        for pos_s, vals in pos_d.items():
            struct_lookup[(uid, int(pos_s))] = {
                "plddt": vals["plddt"], "rsa": vals["rsa"],
                "n_ca_10A": vals["n_ca_10A"],
                "ptm_dist_3d_A": vals["ptm_dist_3d_A"] if vals["ptm_dist_3d_A"] is not None else np.nan,
            }
    uid_to_pdb = {u: pre_p for u in pre_d.keys()}
    path_uids = sorted(df.loc[pos_m, "uniprot_acc"].unique().tolist())
    print(f"  Loaded pre-parsed AlphaFoldDB v6 3D metrics for {len(pre_d)}/{len(path_uids)} pathogenic proteins ({len(struct_lookup):,} exact residues)", flush=True)
    if False:
        # original block disabled
        # 4. Fetch AlphaFoldDB v6 PDB structures for ALL unique proteins in pathogenic cohorts (Rescued + Both_missed + AM_caught)
        path_uids = sorted(df.loc[pos_m, "uniprot_acc"].unique().tolist())
        print(f"  Fetching/checking AlphaFoldDB v6 PDBs for {len(path_uids)} unique pathogenic-cohort proteins (16 threads)...", flush=True)
        uid_to_pdb: Dict[str, Path] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
            futs = {ex.submit(fetch_afdb_pdb, uid): uid for uid in path_uids}
            for fut in concurrent.futures.as_completed(futs):
                uid = futs[fut]
                p = fut.result()
                if p is not None:
                    uid_to_pdb[uid] = p
        print(f"  Retrieved {len(uid_to_pdb)}/{len(path_uids)} AlphaFoldDB v6 PDB structures ({100*len(uid_to_pdb)/max(len(path_uids),1):.1f}%)", flush=True)
    
        # Compute exact residue pLDDT, Shrake-Rupley RSA, C-alpha 10A burial, and 3D PTM distance
        uid_to_qpos: Dict[str, List[int]] = {}
        for acc, pos in zip(df.loc[pos_m, "uniprot_acc"], df.loc[pos_m, "aa_pos"]):
            uid_to_qpos.setdefault(acc, []).append(int(pos))
    
        struct_lookup: Dict[Tuple[str, int], Dict] = {}
        def _proc_uid(uid: str):
            p = uid_to_pdb.get(uid)
            if p is None: return uid, {}
            ptms = list(ptm_pos_arr.get(uid, []))
            return uid, parse_pdb_for_positions(p, uid_to_qpos[uid], ptms)
    
        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
            for uid, res_d in ex.map(_proc_uid, list(uid_to_pdb.keys())):
                for pos, vals in res_d.items():
                    struct_lookup[(uid, pos)] = vals
    
    plddt_col = np.full(len(df), np.nan, dtype=np.float32)
    rsa_col = np.full(len(df), np.nan, dtype=np.float32)
    nca_col = np.full(len(df), np.nan, dtype=np.float32)
    ptm3d_col = np.full(len(df), np.nan, dtype=np.float32)
    for i, (acc, pos) in enumerate(zip(df["uniprot_acc"], df["aa_pos"])):
        st = struct_lookup.get((acc, int(pos)))
        if st:
            plddt_col[i] = st["plddt"]
            rsa_col[i] = st["rsa"]
            nca_col[i] = st["n_ca_10A"]
            ptm3d_col[i] = st["ptm_dist_3d_A"]
    df["plddt"] = plddt_col
    df["rsa"] = rsa_col
    df["n_ca_10A"] = nca_col
    df["ptm_dist_3d_A"] = ptm3d_col

    cohorts = {
        "rescued_by_am_pg_685": summarize_cohort(df[rescued]),
        "uniquely_rescued_over_am_frz": summarize_cohort(df[unique_over_frz]),
        "am_caught_pathogenic": summarize_cohort(df[am_caught]),
        "both_missed_pathogenic": summarize_cohort(df[both_missed]),
        "benign_all": summarize_cohort(df[neg_m]),
    }

    # Exact statistical hypothesis tests: Rescued_685 vs AM_Caught_Pathogenic (and vs Both_Missed)
    def mwu_test(col: str, m1: np.ndarray, m2: np.ndarray) -> Dict:
        a = df.loc[m1, col].dropna().to_numpy()
        b = df.loc[m2, col].dropna().to_numpy()
        stat, pval = mannwhitneyu(a, b, alternative="two-sided")
        return {"n1": int(len(a)), "n2": int(len(b)), "med1": round(float(np.median(a)), 4), "med2": round(float(np.median(b)), 4), "p_value": float(f"{pval:.3e}")}

    def fish_test(cond: np.ndarray, m1: np.ndarray, m2: np.ndarray, valid_mask: Optional[np.ndarray] = None) -> Dict:
        if valid_mask is not None:
            m1 = m1 & valid_mask; m2 = m2 & valid_mask
        a1 = int((cond & m1).sum()); b1 = int((~cond & m1).sum())
        a2 = int((cond & m2).sum()); b2 = int((~cond & m2).sum())
        or_val, pval = fisher_exact([[a1, b1], [a2, b2]])
        return {
            "pct1": round(100.0 * a1 / max(a1 + b1, 1), 2),
            "pct2": round(100.0 * a2 / max(a2 + b2, 1), 2),
            "odds_ratio": round(float(or_val), 3),
            "p_value": float(f"{pval:.3e}"),
        }

    tests_vs_am_caught = {
        "plddt_mwu": mwu_test("plddt", rescued, am_caught),
        "plddt_lt70_fisher": fish_test(df["plddt"].to_numpy() < 70.0, rescued, am_caught, df["plddt"].notna().to_numpy()),
        "plddt_lt50_fisher": fish_test(df["plddt"].to_numpy() < 50.0, rescued, am_caught, df["plddt"].notna().to_numpy()),
        "rsa_mwu": mwu_test("rsa", rescued, am_caught),
        "surface_exposed_rsa_ge025_fisher": fish_test(df["rsa"].to_numpy() >= 0.25, rescued, am_caught, df["rsa"].notna().to_numpy()),
        "buried_rsa_lt010_fisher": fish_test(df["rsa"].to_numpy() < 0.10, rescued, am_caught, df["rsa"].notna().to_numpy()),
        "n_ca_10A_mwu": mwu_test("n_ca_10A", rescued, am_caught),
        "3di_D_loop_fisher": fish_test(df["is_3di_D"].to_numpy() == 1.0, rescued, am_caught, df["is_3di_D"].notna().to_numpy()),
        "ptm_seq_dist_mwu": mwu_test("ptm_seq_dist", rescued, am_caught),
        "ptm_within_10aa_fisher": fish_test(df["ptm_seq_dist"].fillna(1e9).to_numpy() <= 10.0, rescued, am_caught),
        "ptm_within_5aa_fisher": fish_test(df["ptm_seq_dist"].fillna(1e9).to_numpy() <= 5.0, rescued, am_caught),
        "clingen_hi3_all_fisher": fish_test(df["clingen_hi"].to_numpy() == 1, rescued, am_caught),
        "clingen_hi3_vs_ar30_fisher": fish_test(df["clingen_hi"].to_numpy() == 1, rescued, am_caught, ((df["clingen_hi"] == 1) | (df["clingen_ar"] == 1)).to_numpy()),
        "gnomad_loeuf_mwu": mwu_test("loeuf", rescued, am_caught),
        "biogrid_ppi_deg_mwu": mwu_test("ppi_deg", rescued, am_caught),
        "in_corum_fisher": fish_test(df["in_corum"].to_numpy() == 1, rescued, am_caught),
    }
    tests_vs_both_missed = {
        "clingen_hi3_all_fisher": fish_test(df["clingen_hi"].to_numpy() == 1, rescued, both_missed),
        "gnomad_loeuf_mwu": mwu_test("loeuf", rescued, both_missed),
        "biogrid_ppi_deg_mwu": mwu_test("ppi_deg", rescued, both_missed),
        "in_corum_fisher": fish_test(df["in_corum"].to_numpy() == 1, rescued, both_missed),
        "ptm_within_10aa_fisher": fish_test(df["ptm_seq_dist"].fillna(1e9).to_numpy() <= 10.0, rescued, both_missed),
    }

    # Extract top flagship rescued cases (strong AM miss < 0.35, strong AM+PG rescue, disordered/surface/PTM-proximal, HI=3)
    df_resc = df[rescued].copy()
    df_resc["score_lift"] = df_resc["pg_am"] - df_resc["am_raw"]
    df_resc["pg_over_frz"] = df_resc["pg_am"] - df_resc["frz_am"]
    # Select informative biologically diverse flagship cases (1 per gene)
    cand = df_resc[
        (df_resc["am_raw"] < 0.40) & (df_resc["pg_am"] >= 0.70) & df_resc["plddt"].notna()
    ].sort_values(["clingen_hi", "pg_over_frz", "score_lift"], ascending=[False, False, False])
    flagships = []
    seen_g = set()
    for _, row in cand.iterrows():
        g = str(row["gene"])
        if g in seen_g: continue
        seen_g.add(g)
        flagships.append({
            "gene": g,
            "uniprot_acc": str(row["uniprot_acc"]),
            "variant": str(row["protein_variant"]),
            "am_score": round(float(row["am_raw"]), 4),
            "frz_am_prob": round(float(row["frz_am"]), 4),
            "pg_am_prob": round(float(row["pg_am"]), 4),
            "plddt": round(float(row["plddt"]), 1),
            "rsa": round(float(row["rsa"]), 3),
            "n_ca_10A": int(row["n_ca_10A"]),
            "ptm_seq_dist_aa": int(row["ptm_seq_dist"]) if pd.notna(row["ptm_seq_dist"]) else None,
            "ptm_nearest_type": str(row["ptm_nearest_type"]) if pd.notna(row["ptm_seq_dist"]) else None,
            "ptm_nearest_pos": int(row["ptm_nearest_pos"]) if pd.notna(row["ptm_seq_dist"]) else None,
            "clingen_hi3": int(row["clingen_hi"]),
            "gnomad_loeuf": round(float(row["loeuf"]), 3) if pd.notna(row["loeuf"]) else None,
            "ppi_deg": int(row["ppi_deg"]),
            "in_corum": int(row["in_corum"]),
        })
        if len(flagships) >= 15:
            break

    # Also top rescued genes by count
    top_genes = df_resc.groupby("gene").agg(
        n_rescued=("label", "size"),
        am_med=("am_raw", "median"),
        pg_am_med=("pg_am", "median"),
        plddt_med=("plddt", "median"),
        rsa_med=("rsa", "median"),
        clingen_hi=("clingen_hi", "max"),
        ppi_deg=("ppi_deg", "max"),
    ).sort_values("n_rescued", ascending=False).head(15)
    top_genes_list = [
        {"gene": idx, "n_rescued": int(r["n_rescued"]), "am_med": round(float(r["am_med"]), 3),
         "pg_am_med": round(float(r["pg_am_med"]), 3),
         "plddt_med": round(float(r["plddt_med"]), 1) if pd.notna(r["plddt_med"]) else None,
         "rsa_med": round(float(r["rsa_med"]), 3) if pd.notna(r["rsa_med"]) else None,
         "clingen_hi": int(r["clingen_hi"]), "ppi_deg": int(r["ppi_deg"])}
        for idx, r in top_genes.iterrows()
    ]

    # Print crisp summary
    for k, v in cohorts.items():
        print(f"  [{k}] n={v['n_variants']} | pLDDT={v['plddt_median']} (<70: {v['pct_plddt_lt70_disordered']}%) | "
              f"RSA={v['rsa_median']} (exp>=0.25: {v['pct_surface_exposed_rsa_ge025']}%) | "
              f"PTM<=10aa={v['pct_ptm_within_10aa']}% | HI3={v['pct_clingen_hi3_all']}% (among CG: {v['pct_clingen_hi3_among_cg']}%) | "
              f"LOEUF={v['gnomad_loeuf_median']} | PPIdeg={v['biogrid_ppi_deg_median']} | CORUM={v['pct_in_corum_complex']}%", flush=True)
    print("  Tests (Rescued_685 vs AM_Caught):", json.dumps(tests_vs_am_caught, indent=2), flush=True)
    print("  Tests (Rescued_685 vs Both_Missed):", json.dumps(tests_vs_both_missed, indent=2), flush=True)
    print("  Top 8 Flagships:", json.dumps(flagships[:8], indent=2), flush=True)

    out = {
        "thresholds_fpr10": {"am_raw": round(thr_am, 4), "frz_am": round(thr_frz_am, 4), "pg_am": round(thr_pg_am, 4)},
        "afdb_v6_coverage": {"proteins_fetched": len(uid_to_pdb), "proteins_total_pathogenic": len(path_uids)},
        "cohorts": cohorts,
        "tests_rescued_vs_am_caught": tests_vs_am_caught,
        "tests_rescued_vs_both_missed": tests_vs_both_missed,
        "top_rescued_genes": top_genes_list,
        "flagship_rescued_variants": flagships,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_p = RES / "am_685_rescued_bio_discovery_v1.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\n[47_discovery] DONE in {time.time()-t0:.1f}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
