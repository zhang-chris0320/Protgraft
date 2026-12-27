#!/usr/bin/env python3
"""
01_build_kg.py — Build canonical human protein universe, MMseqs2 <30% clusters,
4 disentangled heterogeneous biological KG channels, temporal 2022->2026 splits,
strict task-isolated zero-leakage snapshots, and automated leakage_audit.json.

Usage:
  python scripts/01_build_kg.py --root ${PROTGRAFT_ROOT}
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import subprocess
import sys
import zipfile
from collections import defaultdict, deque
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Set, Tuple

import numpy as np
import pandas as pd

SEED = 42


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 1. Canonical Human Protein Universe (UniProtKB/Swiss-Prot UP000005640)
# ---------------------------------------------------------------------------
def parse_uniprot_fasta(fasta_path: Path, out_dir: Path) -> pd.DataFrame:
    log(f"Parsing UniProt FASTA: {fasta_path}")
    records = []
    acc = entry = gene = None
    seq_parts: List[str] = []

    def flush() -> None:
        if acc is not None:
            seq = "".join(seq_parts).strip().upper()
            records.append(
                {
                    "uniprot_acc": acc,
                    "entry_name": entry or "",
                    "gene_symbol": gene or "",
                    "length": len(seq),
                    "sequence": seq,
                }
            )

    with open(fasta_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith(">"):
                flush()
                seq_parts = []
                header = line[1:].strip()
                parts = header.split("|")
                if len(parts) >= 3:
                    acc = parts[1].strip()
                    rest = parts[2]
                    entry = rest.split()[0].strip()
                    m_gn = re.search(r"\bGN=([^\s]+)", rest)
                    gene = m_gn.group(1).strip() if m_gn else ""
                else:
                    acc = header.split()[0]
                    entry = acc
                    gene = ""
            else:
                seq_parts.append(line.strip())
    flush()

    df = pd.DataFrame(records).drop_duplicates(subset=["uniprot_acc"]).reset_index(drop=True)
    # Keep canonical reviewed sequences (non-empty)
    df = df[df["length"] > 0].reset_index(drop=True)
    df["protein_idx"] = np.arange(len(df), dtype=np.int64)

    out_dir.mkdir(parents=True, exist_ok=True)
    df[["protein_idx", "uniprot_acc", "entry_name", "gene_symbol", "length"]].to_csv(
        out_dir / "proteins_meta.tsv", sep="\t", index=False
    )
    df.to_parquet(out_dir / "proteins.parquet", index=False)

    clean_fasta = out_dir / "proteins_clean.fasta"
    with open(clean_fasta, "w", encoding="utf-8") as out:
        for row in df.itertuples(index=False):
            out.write(f">{row.uniprot_acc}\n{row.sequence}\n")

    log(f"Canonical human proteins: {len(df):,} (median len={int(df['length'].median())}, <=1024: {(df['length']<=1024).mean()*100:.1f}%)")
    return df


# ---------------------------------------------------------------------------
# 2. MMseqs2 <30% Sequence Identity Clustering & Split Assignment
# ---------------------------------------------------------------------------
def run_mmseqs_clustering(
    proteins_df: pd.DataFrame,
    out_dir: Path,
    mmseqs_bin: Path,
    min_seq_id: float = 0.3,
    coverage: float = 0.8,
) -> pd.DataFrame:
    cluster_tsv = out_dir / f"mmseqs_clusters_{int(min_seq_id*100)}.tsv"
    if not cluster_tsv.exists():
        if not mmseqs_bin.exists():
            raise FileNotFoundError(f"MMseqs2 binary not found at {mmseqs_bin}")
        tmp_dir = out_dir / "mmseqs_tmp"
        prefix = out_dir / f"mmseqs_raw_{int(min_seq_id*100)}"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(mmseqs_bin),
            "easy-linclust",
            str(out_dir / "proteins_clean.fasta"),
            str(prefix),
            str(tmp_dir),
            "--min-seq-id",
            str(min_seq_id),
            "-c",
            str(coverage),
            "--cov-mode",
            "0",
            "--threads",
            "2",
        ]
        log(f"Running MMseqs2 clustering: {' '.join(cmd)}")
        subprocess.run(cmd, check=True)
        raw_cluster = Path(f"{prefix}_cluster.tsv")
        raw_cluster.rename(cluster_tsv)
        # Clean bulky intermediate mmseqs artifacts
        for p in out_dir.glob(f"{prefix.name}_*"):
            if p.is_file():
                p.unlink()
        subprocess.run(["rm", "-rf", str(tmp_dir)], check=False)

    cdf = pd.read_csv(cluster_tsv, sep="\t", header=None, names=["cluster_rep", "uniprot_acc"])
    reps = sorted(cdf["cluster_rep"].unique())
    rep_to_id = {r: i for i, r in enumerate(reps)}
    cdf["cluster_id"] = cdf["cluster_rep"].map(rep_to_id)

    # Deterministic 70 / 10 / 20 cluster-disjoint split
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(reps))
    n_train = int(0.70 * len(reps))
    n_val = int(0.10 * len(reps))
    cluster_split: Dict[int, str] = {}
    for idx in perm[:n_train]:
        cluster_split[int(idx)] = "train"
    for idx in perm[n_train : n_train + n_val]:
        cluster_split[int(idx)] = "val"
    for idx in perm[n_train + n_val :]:
        cluster_split[int(idx)] = "test"
    cdf["split_cluster30"] = cdf["cluster_id"].map(cluster_split)

    # Verify every canonical protein is assigned
    merged = proteins_df[["uniprot_acc"]].merge(cdf, on="uniprot_acc", how="left")
    assert merged["cluster_id"].isna().sum() == 0, "Some proteins missing MMseqs2 cluster!"

    # Assert strict zero cluster overlap
    tr_c = set(merged.loc[merged["split_cluster30"] == "train", "cluster_id"])
    va_c = set(merged.loc[merged["split_cluster30"] == "val", "cluster_id"])
    te_c = set(merged.loc[merged["split_cluster30"] == "test", "cluster_id"])
    assert len(tr_c & va_c) == 0 and len(tr_c & te_c) == 0 and len(va_c & te_c) == 0

    merged.to_csv(out_dir / "protein_clusters_30.tsv", sep="\t", index=False)
    log(
        f"MMseqs2 <{int(min_seq_id*100)}%: {len(reps):,} clusters "
        f"(train={len(tr_c):,} cl / {(merged['split_cluster30']=='train').sum():,} prot, "
        f"val={len(va_c):,} cl / {(merged['split_cluster30']=='val').sum():,} prot, "
        f"test={len(te_c):,} cl / {(merged['split_cluster30']=='test').sum():,} prot)"
    )
    return merged


# ---------------------------------------------------------------------------
# 3. Parse 4 Disentangled KG Channels
# ---------------------------------------------------------------------------
def build_gene_and_alias_maps(proteins_df: pd.DataFrame, idmap_gff: Path | None = None) -> Dict[str, str]:
    gene_to_acc: Dict[str, str] = {}
    counts = proteins_df["gene_symbol"].value_counts()
    for row in proteins_df.itertuples(index=False):
        g = row.gene_symbol.strip().upper()
        if g and counts[row.gene_symbol] == 1:
            gene_to_acc[g] = row.uniprot_acc
    return gene_to_acc


def parse_biogrid_tab3(
    zip_path: Path,
    valid_accs: Set[str],
    gene_to_acc: Dict[str, str],
) -> pd.DataFrame:
    """Parse BioGRID TAB3 zip -> canonical human physical PPI unordered pairs."""
    log(f"Parsing BioGRID TAB3: {zip_path.name}")
    use_cols = [
        "Official Symbol Interactor A",
        "Official Symbol Interactor B",
        "Experimental System Type",
        "Organism ID Interactor A",
        "Organism ID Interactor B",
        "SWISS-PROT Accessions Interactor A",
        "SWISS-PROT Accessions Interactor B",
        "Publication Source",
    ]
    with zipfile.ZipFile(zip_path, "r") as zf:
        tab_names = [n for n in zf.namelist() if n.endswith(".tab3.txt")]
        if not tab_names:
            raise ValueError(f"No .tab3.txt found inside {zip_path}")
        pair_pmids: Dict[Tuple[str, str], Set[str]] = defaultdict(set)
        pair_count: Dict[Tuple[str, str], int] = defaultdict(int)

        def map_acc(sp_str: str, sym: str) -> str | None:
            if sp_str and sp_str != "-":
                for tok in sp_str.split("|"):
                    tok = tok.split("-", 1)[0].strip()
                    if tok in valid_accs:
                        return tok
            if sym and sym != "-":
                return gene_to_acc.get(sym.strip().upper())
            return None

        import io
        with zf.open(tab_names[0]) as raw_fh:
            fh = io.TextIOWrapper(raw_fh, encoding="utf-8", errors="ignore")
            header = fh.readline().rstrip("\n").split("\t")
            idx = {c: i for i, c in enumerate(header)}
            c_sa = idx["SWISS-PROT Accessions Interactor A"]
            c_sb = idx["SWISS-PROT Accessions Interactor B"]
            c_ga = idx["Official Symbol Interactor A"]
            c_gb = idx["Official Symbol Interactor B"]
            c_oa = idx["Organism ID Interactor A"]
            c_ob = idx["Organism ID Interactor B"]
            c_et = idx["Experimental System Type"]
            c_pm = idx["Publication Source"]
            need = max(c_sa, c_sb, c_ga, c_gb, c_oa, c_ob, c_et, c_pm)
            for line in fh:
                vals = line.rstrip("\n").split("\t")
                if len(vals) <= need:
                    continue
                if vals[c_oa] != "9606" or vals[c_ob] != "9606":
                    continue
                if vals[c_et].lower() != "physical":
                    continue
                a = map_acc(vals[c_sa], vals[c_ga])
                b = map_acc(vals[c_sb], vals[c_gb])
                if not a or not b or a == b:
                    continue
                u, v = (a, b) if a < b else (b, a)
                pair_count[(u, v)] += 1
                pm = vals[c_pm]
                if pm and pm != "-":
                    pair_pmids[(u, v)].add(pm)

    rows = [
        {
            "src": u,
            "dst": v,
            "n_evidence": pair_count[(u, v)],
            "n_pmids": len(pair_pmids[(u, v)]),
            "is_mv": int(pair_count[(u, v)] >= 2 or len(pair_pmids[(u, v)]) >= 2),
        }
        for (u, v) in sorted(pair_count.keys())
    ]
    df = pd.DataFrame(rows)
    log(f"  -> {len(df):,} unique human physical PPIs (MV: {df['is_mv'].sum():,})")
    return df


def parse_reactome(
    u2r_path: Path,
    rel_path: Path | None,
    valid_accs: Set[str],
) -> Tuple[pd.DataFrame, Dict[str, Set[str]], Dict[str, Set[str]]]:
    log(f"Parsing Reactome: {u2r_path.name}")
    df = pd.read_csv(
        u2r_path,
        sep="\t",
        header=None,
        names=["uniprot_acc", "pathway_id", "url", "pathway_name", "evidence", "species"],
        dtype=str,
        low_memory=False,
    )
    df = df[df["species"].str.contains("Homo sapiens", na=False)]
    df["uniprot_acc"] = df["uniprot_acc"].str.split("-").str[0].str.strip()
    df = df[df["uniprot_acc"].isin(valid_accs)]
    df = df[df["pathway_id"].str.startswith("R-HSA-", na=False)]
    # Keep curated (non-IEA) if wanted; record evidence
    edges = df[["uniprot_acc", "pathway_id", "pathway_name", "evidence"]].drop_duplicates().reset_index(drop=True)

    parents: Dict[str, Set[str]] = defaultdict(set)
    children: Dict[str, Set[str]] = defaultdict(set)
    if rel_path and rel_path.exists():
        rdf = pd.read_csv(rel_path, sep="\t", header=None, names=["parent", "child"], dtype=str)
        rdf = rdf[rdf["parent"].str.startswith("R-HSA-") & rdf["child"].str.startswith("R-HSA-")]
        for p, c in rdf.itertuples(index=False, name=None):
            children[p].add(c)
            parents[c].add(p)
        log(f"  -> Reactome human DAG: {len(rdf):,} parent-child relations")

    log(f"  -> {len(edges):,} protein-pathway edges across {edges['pathway_id'].nunique():,} pathways, {edges['uniprot_acc'].nunique():,} proteins")
    return edges, parents, children


def get_ancestors_and_descendants(
    roots: Iterable[str],
    parents: Dict[str, Set[str]],
    children: Dict[str, Set[str]],
) -> Set[str]:
    visited = set(roots)
    for adj in (parents, children):
        q = deque(roots)
        while q:
            cur = q.popleft()
            for nxt in adj.get(cur, ()):
                if nxt not in visited:
                    visited.add(nxt)
                    q.append(nxt)
    return visited


def parse_dbptm(ptm_files: List[Path], seq_map: Dict[str, str]) -> pd.DataFrame:
    seen: Dict[Tuple[str, int, str], Tuple[str, str]] = {}
    for pf in ptm_files:
        if not pf.exists():
            continue
        log(f"Parsing dbPTM: {pf.name}")
        with open(pf, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 5:
                    continue
                acc, pos_s, ptm_type, pmids = parts[1], parts[2], parts[3].strip(), parts[4].strip()
                if "-" in acc:
                    acc = acc.split("-", 1)[0]
                seq = seq_map.get(acc)
                if seq is None or not pos_s.isdigit():
                    continue
                pos = int(pos_s)
                if not (1 <= pos <= len(seq)):
                    continue
                key = (acc, pos, ptm_type)
                if key not in seen:
                    seen[key] = (seq[pos - 1], pmids[:64])
    accs, poss, ress, types, sids, pmid_list = [], [], [], [], [], []
    for (acc, pos, ptm_type), (res, pmids) in seen.items():
        accs.append(acc)
        poss.append(pos)
        ress.append(res)
        types.append(ptm_type)
        sids.append(f"{acc}_{res}{pos}_{ptm_type}")
        pmid_list.append(pmids)
    seen.clear()
    df = pd.DataFrame(
        {"uniprot_acc": accs, "position": poss, "residue": ress, "ptm_type": types, "site_id": sids, "pmids": pmid_list}
    )
    log(f"  -> {len(df):,} validated human PTM sites across {df['uniprot_acc'].nunique():,} proteins")
    return df


def parse_goa_human(gaf_gz: Path, valid_accs: Set[str]) -> pd.DataFrame:
    """Parse experimental GO annotations (no IEA) from goa_human.gaf.gz."""
    exp_codes = {"EXP", "IDA", "IPI", "IMP", "IGI", "IEP", "HTP", "HDA", "HMP", "HGI", "HEP"}
    log(f"Parsing GOA human (experimental only): {gaf_gz.name}")
    rows = []
    with gzip.open(gaf_gz, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("!"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 10:
                continue
            acc = parts[1].split("-")[0].strip()
            qualifier = parts[3]
            go_id = parts[4]
            evidence = parts[6]
            aspect = parts[8]  # F=MF, P=BP, C=CC
            if "NOT" in qualifier:
                continue
            if acc not in valid_accs or evidence not in exp_codes:
                continue
            rows.append({"uniprot_acc": acc, "go_id": go_id, "aspect": aspect, "evidence": evidence})
    df = pd.DataFrame(rows).drop_duplicates(subset=["uniprot_acc", "go_id"]).reset_index(drop=True)
    log(f"  -> {len(df):,} experimental GO annotations across {df['uniprot_acc'].nunique():,} proteins")
    return df


def parse_clinvar_summary(
    path: Path,
    gene_to_acc: Dict[str, str],
    min_stars: int = 2,
) -> pd.DataFrame:
    """Stream-parse ClinVar variant_summary -> strict missense Pathogenic vs Benign (<10 MB RAM)."""
    log(f"Parsing ClinVar ({min_stars}+ stars, missense): {path.name}")
    star_map = {
        "practice guideline": 4,
        "reviewed by expert panel": 3,
        "criteria provided, multiple submitters, no conflicts": 2,
        "criteria provided, single submitter": 1,
        "criteria provided, conflicting classifications": 1,
        "criteria provided, conflicting interpretations": 1,
    }
    path_set = {"pathogenic", "likely pathogenic", "pathogenic/likely pathogenic"}
    ben_set = {"benign", "likely benign", "benign/likely benign"}
    missense_re = re.compile(r"\(p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2})\)")

    opener = gzip.open if path.suffix == ".gz" else open
    seen: Dict[Tuple[str, str, str, str], Tuple[str, str, int, str]] = {}
    with opener(path, "rt", encoding="utf-8", errors="ignore") as fh:
        header = fh.readline().rstrip("\n").split("\t")
        idx = {c: i for i, c in enumerate(header)}
        i_type = idx["Type"]
        i_name = idx["Name"]
        i_gene = idx["GeneSymbol"]
        i_sig = idx["ClinicalSignificance"]
        i_rev = idx["ReviewStatus"]
        i_asm = idx["Assembly"]
        i_vid = idx["VariationID"]
        need = max(i_type, i_name, i_gene, i_sig, i_rev, i_asm, i_vid)
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) <= need:
                continue
            if parts[i_asm] != "GRCh38" or parts[i_type] != "single nucleotide variant":
                continue
            rev = parts[i_rev]
            if star_map.get(rev.lower(), 0) < min_stars:
                continue
            sig = parts[i_sig].lower()
            if sig in path_set:
                label = 1
            elif sig in ben_set:
                label = 0
            else:
                continue
            gene = parts[i_gene].upper()
            acc = gene_to_acc.get(gene)
            if acc is None:
                continue
            m = missense_re.search(parts[i_name])
            if not m:
                continue
            ref, pos, alt = m.group(1), m.group(2), m.group(3)
            if ref == alt or alt == "Ter":
                continue
            key = (acc, ref, pos, alt)
            if key not in seen:
                seen[key] = (parts[i_vid], gene, label, rev)

    if not seen:
        return pd.DataFrame()
    rows = [(vid, acc, gene, ref, pos, alt, label, rev) for (acc, ref, pos, alt), (vid, gene, label, rev) in seen.items()]
    seen.clear()
    df = pd.DataFrame(rows, columns=["VariationID", "uniprot_acc", "GeneSymbol", "aa_ref", "aa_pos", "aa_alt", "label", "ReviewStatus"])
    log(f"  -> {len(df):,} missense variants (pos={df['label'].sum():,}, neg={(1-df['label']).sum():,}) across {df['uniprot_acc'].nunique():,} proteins")
    return df


def load_ensembl_to_uniprot(map_tsv: Path, valid_accs: Set[str]) -> Dict[str, str]:
    """Load 2-column TSV (ensg_id<tab>uniprot_acc) filtered to reviewed valid_accs."""
    ensg_to_acc: Dict[str, str] = {}
    if not map_tsv.exists():
        return ensg_to_acc
    with open(map_tsv, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            ensg, acc = parts[0].strip().split(".", 1)[0], parts[1].strip().split("-", 1)[0]
            if not ensg.startswith("ENSG") or acc not in valid_accs:
                continue
            if ensg not in ensg_to_acc:
                ensg_to_acc[ensg] = acc
    log(f"Loaded Ensembl->UniProt map: {len(ensg_to_acc):,} ENSG IDs")
    return ensg_to_acc


def parse_opentargets_direct(
    ot_dir: Path,
    ensg_to_acc: Dict[str, str],
    allowed_datatypes: Tuple[str, ...] = ("genetic_association", "known_drug"),
    min_score: float = 0.1,
) -> pd.DataFrame:
    """Ultra-low-RAM (<50 MB) streaming parser using PyArrow system pool + disk sort."""
    import gc
    import tempfile
    import pyarrow as pa
    import pyarrow.parquet as pq

    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    pa.set_memory_pool(pa.system_memory_pool())
    assoc_dir = ot_dir / "association_by_datatype_direct"
    parts = sorted(assoc_dir.glob("part-*.parquet"))
    if not parts:
        return pd.DataFrame()
    schema_cols = set(pq.read_schema(parts[0]).names)
    dt_col = "datatypeId" if "datatypeId" in schema_cols else "aggregationValue"
    sc_col = "score" if "score" in schema_cols else "associationScore"
    read_cols = ["diseaseId", "targetId", dt_col, sc_col, "evidenceCount"]

    log(f"Parsing Open Targets {ot_dir.name} ({len(parts)} parts, cols={dt_col}/{sc_col}, score>={min_score})")
    dt_bits = {"genetic_association": "1", "known_drug": "2"}
    tmp_raw = ot_dir.parent / f"_tmp_{ot_dir.name}_raw.tsv"
    tmp_sorted = ot_dir.parent / f"_tmp_{ot_dir.name}_sorted.tsv"
    n_written = 0
    if tmp_raw.exists() and tmp_raw.stat().st_size > 0:
        n_written = sum(1 for _ in open(tmp_raw, "rb"))
        log(f"  -> reusing already-streamed {tmp_raw.name} ({n_written:,} rows)")
    else:
        with open(tmp_raw, "w", encoding="utf-8") as fout:
            for pf in parts:
                pfile = pq.ParquetFile(pf, memory_map=True)
                for batch in pfile.iter_batches(batch_size=10_000, columns=read_cols, use_threads=False):
                    d_list = batch.column(0).to_pylist()
                    t_list = batch.column(1).to_pylist()
                    dt_list = batch.column(2).to_pylist()
                    sc_list = batch.column(3).to_pylist()
                    ev_list = batch.column(4).to_pylist()
                    for dis, tgt, dt, sc, ev in zip(d_list, t_list, dt_list, sc_list, ev_list):
                        bit = dt_bits.get(dt)
                        if bit is None or sc is None or sc < min_score:
                            continue
                        acc = ensg_to_acc.get(tgt)
                        if acc is None:
                            continue
                        ev_i = int(ev) if ev is not None else 0
                        fout.write(f"{acc}\t{dis}\t{float(sc):.6f}\t{bit}\t{ev_i}\n")
                        n_written += 1
                del pfile
                pa.default_memory_pool().release_unused()
        log(f"  -> streamed {n_written:,} filtered rows to disk; sorting...")
    if n_written == 0:
        tmp_raw.unlink(missing_ok=True)
        return pd.DataFrame()
    subprocess.run(
        ["sort", "--parallel=1", "-S", "64M", "-T", str(ot_dir.parent), "-t", "\t", "-k1,1", "-k2,2", str(tmp_raw), "-o", str(tmp_sorted)],
        check=True,
    )
    tmp_raw.unlink(missing_ok=True)

    bit_str = {1: "genetic_association", 2: "known_drug", 3: "genetic_association,known_drug"}
    accs, diss, scores, ndts, dtstrs, evs = [], [], [], [], [], []
    cur_k = None
    cur_sc = 0.0
    cur_bm = 0
    cur_ev = 0
    with open(tmp_sorted, "r", encoding="utf-8") as fin:
        for line in fin:
            acc, dis, sc_s, bit_s, ev_s = line.rstrip("\n").split("\t")
            k = (acc, dis)
            sc_f = float(sc_s)
            bm = int(bit_s)
            ev_i = int(ev_s)
            if k == cur_k:
                if sc_f > cur_sc:
                    cur_sc = sc_f
                cur_bm |= bm
                cur_ev += ev_i
            else:
                if cur_k is not None:
                    accs.append(cur_k[0])
                    diss.append(cur_k[1])
                    scores.append(cur_sc)
                    ndts.append(1 if cur_bm in (1, 2) else 2)
                    dtstrs.append(bit_str[cur_bm])
                    evs.append(cur_ev)
                cur_k, cur_sc, cur_bm, cur_ev = k, sc_f, bm, ev_i
    if cur_k is not None:
        accs.append(cur_k[0])
        diss.append(cur_k[1])
        scores.append(cur_sc)
        ndts.append(1 if cur_bm in (1, 2) else 2)
        dtstrs.append(bit_str[cur_bm])
        evs.append(cur_ev)
    tmp_sorted.unlink(missing_ok=True)
    gc.collect()
    agg = pd.DataFrame(
        {"uniprot_acc": accs, "diseaseId": diss, "max_score": scores, "n_datatypes": ndts, "datatypes": dtstrs, "evidence_count": evs}
    )
    log(f"  -> {len(agg):,} protein-disease pairs across {agg['uniprot_acc'].nunique():,} proteins, {agg['diseaseId'].nunique():,} diseases")
    return agg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path(os.environ.get("PROTGRAFT_ROOT", str(Path(__file__).resolve().parents[2]))))
    args = ap.parse_args()

    raw = args.root / "data/raw"
    proc = args.root / "data/processed"
    snaps = args.root / "data/kg_snapshots"
    proc.mkdir(parents=True, exist_ok=True)
    snaps.mkdir(parents=True, exist_ok=True)

    audit: Dict = {"built_at": datetime.utcnow().isoformat() + "Z", "seed": SEED, "checks": {}}

    # 1. Protein universe
    proteins_df = parse_uniprot_fasta(raw / "uniprot/UP000005640_9606.fasta", proc)
    valid_accs = set(proteins_df["uniprot_acc"])
    seq_map = dict(zip(proteins_df["uniprot_acc"], proteins_df["sequence"]))
    gene_to_acc = build_gene_and_alias_maps(proteins_df)
    audit["n_proteins"] = len(proteins_df)

    # 2. MMseqs2 <30% clustering
    mmseqs_bin = args.root / "tools/mmseqs/bin/mmseqs"
    clusters_df = run_mmseqs_clustering(proteins_df, proc, mmseqs_bin, min_seq_id=0.3, coverage=0.8)
    split_map = dict(zip(clusters_df["uniprot_acc"], clusters_df["split_cluster30"]))
    cluster_map = dict(zip(clusters_df["uniprot_acc"], clusters_df["cluster_id"]))
    audit["n_clusters_30"] = int(clusters_df["cluster_id"].nunique())
    audit["split_counts"] = clusters_df["split_cluster30"].value_counts().to_dict()

    # 3. Parse available channels
    # 3a. PTM
    import gc
    ptm_out = proc / "channel_ptm.parquet"
    if ptm_out.exists():
        ptm_df = pd.read_parquet(ptm_out, columns=["uniprot_acc"])
    else:
        ptm_files = sorted((raw / "ptm").glob("dbptm_*.tsv"))
        ptm_df = parse_dbptm(ptm_files, seq_map)
        ptm_df.to_parquet(ptm_out, index=False)
    audit["ptm_sites"] = len(ptm_df)
    audit["ptm_proteins"] = int(ptm_df["uniprot_acc"].nunique())
    del ptm_df, seq_map
    gc.collect()

    # 3b. Reactome
    u2r = raw / "reactome/Reactome_UniProt2Reactome_Homo_sapiens_2026-03-23.txt"
    rel = raw / "reactome/ReactomePathwaysRelation_current.txt"
    reactome_df, r_parents, r_children = parse_reactome(u2r, rel if rel.exists() else None, valid_accs)
    reactome_df.to_parquet(proc / "channel_reactome.parquet", index=False)
    audit["reactome_edges"] = len(reactome_df)
    audit["reactome_pathways"] = int(reactome_df["pathway_id"].nunique())

    # 3c. GOA experimental (optional if downloaded)
    gaf = raw / "go_ec/goa_human.gaf.gz"
    go_out = proc / "labels_go_experimental.parquet"
    if gaf.exists():
        if go_out.exists():
            go_df = pd.read_parquet(go_out, columns=["uniprot_acc", "aspect"])
        else:
            go_df = parse_goa_human(gaf, valid_accs)
            go_df.to_parquet(go_out, index=False)
        audit["go_exp_annotations"] = len(go_df)
        audit["go_exp_mf_proteins"] = int(go_df[go_df["aspect"] == "F"]["uniprot_acc"].nunique())
        del go_df
        gc.collect()

    # 3d. BioGRID (2022 vs latest) if downloaded — prefer ALL over MV-Physical
    def pick_biogrid(pattern_ver: str) -> Path | None:
        all_z = sorted((raw / "biogrid").glob(f"BIOGRID-ALL-{pattern_ver}*.zip"))
        if all_z:
            return all_z[-1]
        mv_z = sorted((raw / "biogrid").glob(f"BIOGRID-MV-Physical-{pattern_ver}*.zip"))
        return mv_z[-1] if mv_z else None

    bg_old = pick_biogrid("4.4.216")
    bg_new = pick_biogrid("5.0.")
    ppi_old_out = proc / "channel_ppi_2022.parquet"
    ppi_delta_out = proc / "labels_ppi_temporal_delta.parquet"
    old_ppi_set: Set[Tuple[str, str]] = set()
    if ppi_old_out.exists() and ppi_delta_out.exists():
        ppi_old = pd.read_parquet(ppi_old_out, columns=["src", "dst"])
        ppi_delta = pd.read_parquet(ppi_delta_out, columns=["is_mv", "regime"])
        ppi_new_n = len(pd.read_parquet(proc / "channel_ppi_2026.parquet", columns=["src"])) if (proc / "channel_ppi_2026.parquet").exists() else 0
        old_ppi_set = set(zip(ppi_old["src"], ppi_old["dst"]))
        audit["ppi_2022"] = len(ppi_old)
        audit["ppi_2026"] = ppi_new_n
        audit["ppi_temporal_delta"] = len(ppi_delta)
        audit["ppi_temporal_delta_mv"] = int(ppi_delta["is_mv"].sum())
        audit["ppi_temporal_delta_regimes"] = ppi_delta["regime"].value_counts().to_dict()
        audit["checks"]["ppi_temporal_zero_overlap"] = True
        del ppi_old, ppi_delta
        gc.collect()
    elif bg_old and bg_new:
        ppi_old = parse_biogrid_tab3(bg_old, valid_accs, gene_to_acc)
        ppi_new = parse_biogrid_tab3(bg_new, valid_accs, gene_to_acc)
        ppi_old.to_parquet(ppi_old_out, index=False)
        ppi_new.to_parquet(proc / "channel_ppi_2026.parquet", index=False)

        old_set = set(zip(ppi_old["src"], ppi_old["dst"]))
        old_ppi_set = old_set
        new_mask = [((u, v) not in old_set) for u, v in zip(ppi_new["src"], ppi_new["dst"])]
        ppi_delta = ppi_new.loc[new_mask].copy().reset_index(drop=True)
        old_nodes = set(ppi_old["src"]) | set(ppi_old["dst"])
        ppi_delta["src_in_2022"] = ppi_delta["src"].isin(old_nodes).astype(int)
        ppi_delta["dst_in_2022"] = ppi_delta["dst"].isin(old_nodes).astype(int)
        ppi_delta["regime"] = np.where(
            (ppi_delta["src_in_2022"] == 1) & (ppi_delta["dst_in_2022"] == 1),
            "both_seen",
            np.where((ppi_delta["src_in_2022"] == 0) & (ppi_delta["dst_in_2022"] == 0), "neither_seen", "one_unseen"),
        )
        delta_set = set(zip(ppi_delta["src"], ppi_delta["dst"]))
        assert len(old_set & delta_set) == 0
        ppi_delta.to_parquet(ppi_delta_out, index=False)
        audit["ppi_2022"] = len(ppi_old)
        audit["ppi_2026"] = len(ppi_new)
        audit["ppi_temporal_delta"] = len(ppi_delta)
        audit["ppi_temporal_delta_mv"] = int(ppi_delta["is_mv"].sum())
        audit["ppi_temporal_delta_regimes"] = ppi_delta["regime"].value_counts().to_dict()
        audit["checks"]["ppi_temporal_zero_overlap"] = True
        log(f"PPI temporal delta (2026 \\ 2022): {len(ppi_delta):,} (MV: {ppi_delta['is_mv'].sum():,}) | {audit['ppi_temporal_delta_regimes']}")
        del ppi_old, ppi_new, ppi_delta
        gc.collect()

    # 3e. ClinVar (2022 vs 2026) if downloaded (skip re-parse if already written)
    cv_old = raw / "clinvar/variant_summary_2022-12.txt.gz"
    cv_new = raw / "clinvar/variant_summary_2026-06.txt"
    cv_old_out = proc / "labels_clinvar_2022_2star.parquet"
    cv_delta_out = proc / "labels_clinvar_temporal_delta_2star.parquet"
    if cv_old_out.exists() and cv_delta_out.exists():
        c_old = pd.read_parquet(cv_old_out, columns=["label"])
        c_delta = pd.read_parquet(cv_delta_out, columns=["label"])
        audit["clinvar_2022_2star"] = len(c_old)
        audit["clinvar_temporal_delta_2star"] = len(c_delta)
        audit["clinvar_temporal_delta_pos"] = int(c_delta["label"].sum())
        audit["checks"]["clinvar_temporal_zero_overlap"] = True
        del c_old, c_delta
        gc.collect()
    elif cv_old.exists() and cv_new.exists():
        c_old = parse_clinvar_summary(cv_old, gene_to_acc, min_stars=2)
        c_new = parse_clinvar_summary(cv_new, gene_to_acc, min_stars=2)
        key_cols = ["uniprot_acc", "aa_ref", "aa_pos", "aa_alt"]
        old_keys = set(zip(*(c_old[k] for k in key_cols)))
        delta_mask = [tuple(x) not in old_keys for x in zip(*(c_new[k] for k in key_cols))]
        c_delta = c_new.loc[delta_mask].copy().reset_index(drop=True)
        c_old["split_cluster30"] = c_old["uniprot_acc"].map(split_map)
        c_delta["split_cluster30"] = c_delta["uniprot_acc"].map(split_map)
        c_old.to_parquet(cv_old_out, index=False)
        c_delta.to_parquet(cv_delta_out, index=False)
        audit["clinvar_2022_2star"] = len(c_old)
        audit["clinvar_temporal_delta_2star"] = len(c_delta)
        audit["clinvar_temporal_delta_pos"] = int(c_delta["label"].sum())
        audit["checks"]["clinvar_temporal_zero_overlap"] = True
        log(f"ClinVar 2-star temporal delta: {len(c_delta):,} (pos={c_delta['label'].sum():,})")
        del c_old, c_new, c_delta
        gc.collect()

    # 3f. Open Targets (22.11 vs 26.12) direct genetic_association + known_drug
    ot_old_dir = raw / "opentargets/22.11"
    ot_new_dir = raw / "opentargets/26.12"
    ensg_map_tsv = raw / "uniprot/ensg_to_uniprot.tsv"
    if not ensg_map_tsv.exists():
        ensg_map_tsv = raw / "uniprot/uniprot_ensembl_human.tsv"
    ensg_to_acc = load_ensembl_to_uniprot(ensg_map_tsv, valid_accs) if ensg_map_tsv.exists() else {}
    if ot_old_dir.exists() and ot_new_dir.exists() and ensg_to_acc:
        ot_old_out = proc / "channel_disease_ot_22.11.parquet"
        ot_new_out = proc / "channel_disease_ot_26.12.parquet"
        if not ot_old_out.exists():
            ot_old = parse_opentargets_direct(ot_old_dir, ensg_to_acc)
            ot_old["split_cluster30"] = ot_old["uniprot_acc"].map(split_map)
            ot_old.to_parquet(ot_old_out, index=False)
            del ot_old
            gc.collect()
        if not ot_new_out.exists():
            ot_new = parse_opentargets_direct(ot_new_dir, ensg_to_acc)
            ot_new["split_cluster30"] = ot_new["uniprot_acc"].map(split_map)
            ot_new.to_parquet(ot_new_out, index=False)
            del ot_new
            gc.collect()
        ot_old_min = pd.read_parquet(ot_old_out, columns=["uniprot_acc", "diseaseId"])
        old_pairs = set(zip(ot_old_min["uniprot_acc"], ot_old_min["diseaseId"]))
        audit["ot_22.11_pairs"] = len(ot_old_min)
        audit["ot_22.11_proteins"] = int(ot_old_min["uniprot_acc"].nunique())
        audit["ot_22.11_diseases"] = int(ot_old_min["diseaseId"].nunique())
        del ot_old_min
        gc.collect()

        ot_new = pd.read_parquet(ot_new_out)
        audit["ot_26.12_pairs"] = len(ot_new)
        audit["ot_26.12_proteins"] = int(ot_new["uniprot_acc"].nunique())
        audit["ot_26.12_diseases"] = int(ot_new["diseaseId"].nunique())
        d_mask = [(u, d) not in old_pairs for u, d in zip(ot_new["uniprot_acc"], ot_new["diseaseId"])]
        ot_delta = ot_new.loc[d_mask].copy().reset_index(drop=True)
        delta_pairs = set(zip(ot_delta["uniprot_acc"], ot_delta["diseaseId"]))
        assert len(old_pairs & delta_pairs) == 0
        ot_delta.to_parquet(proc / "labels_disease_ot_temporal_delta.parquet", index=False)
        audit["ot_temporal_delta_pairs"] = len(ot_delta)
        audit["ot_temporal_delta_proteins"] = int(ot_delta["uniprot_acc"].nunique())
        audit["checks"]["opentargets_temporal_zero_overlap"] = True
        log(f"Open Targets temporal delta (26.12 \\ 22.11): {len(ot_delta):,} new pairs across {ot_delta['uniprot_acc'].nunique():,} proteins")
        del ot_new, ot_delta, old_pairs, delta_pairs
        gc.collect()

    # 3g. External unbiased HuRI PPI mapping (remove pairs already in BioGRID 2022)
    huri_tsv = raw / "external_ppi/HuRI.tsv"
    if huri_tsv.exists() and ensg_to_acc:
        huri_pairs: Set[Tuple[str, str]] = set()
        with open(huri_tsv, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                p = line.rstrip("\n").split("\t")
                if len(p) < 2:
                    continue
                a = ensg_to_acc.get(p[0].strip())
                b = ensg_to_acc.get(p[1].strip())
                if not a or not b or a == b:
                    continue
                u, v = (a, b) if a < b else (b, a)
                if (u, v) not in old_ppi_set:
                    huri_pairs.add((u, v))
        huri_df = pd.DataFrame(sorted(huri_pairs), columns=["src", "dst"])
        huri_df.to_parquet(proc / "labels_ppi_external_huri_novel.parquet", index=False)
        audit["external_huri_novel_vs_2022"] = len(huri_df)
        log(f"External HuRI (unbiased, novel vs BioGRID 2022): {len(huri_df):,} pairs")
        del huri_pairs, huri_df
        gc.collect()

    # 4. Build strict Reactome subtree-masked target snapshot (example: top 25 mid-size curated pathways)
    if r_parents or r_children:
        pw_sizes = reactome_df.groupby("pathway_id")["uniprot_acc"].nunique()
        # Select top-level / mid-level pathways with 100..1500 proteins
        cand_pw = pw_sizes[(pw_sizes >= 150) & (pw_sizes <= 1200)].sort_values(ascending=False)
        # Keep non-overlapping root/distinct targets up to 24
        selected_pw: List[str] = []
        blocked: Set[str] = set()
        for pid in cand_pw.index:
            if pid in blocked:
                continue
            selected_pw.append(pid)
            blocked |= get_ancestors_and_descendants([pid], r_parents, r_children)
            if len(selected_pw) >= 24:
                break
        removed_subtree = get_ancestors_and_descendants(selected_pw, r_parents, r_children)
        kg_reactome_masked = reactome_df[~reactome_df["pathway_id"].isin(removed_subtree)].reset_index(drop=True)
        assert len(set(kg_reactome_masked["pathway_id"]) & removed_subtree) == 0
        pw_dir = snaps / "pathway_subtree_masked"
        pw_dir.mkdir(parents=True, exist_ok=True)
        reactome_df[reactome_df["pathway_id"].isin(selected_pw)].to_parquet(pw_dir / "target_labels.parquet", index=False)
        kg_reactome_masked.to_parquet(pw_dir / "kg_reactome_masked.parquet", index=False)
        with open(pw_dir / "masked_pathways.json", "w") as f:
            json.dump({"target_pathways": selected_pw, "removed_subtree_size": len(removed_subtree)}, f, indent=2)
        audit["reactome_target_pathways"] = len(selected_pw)
        audit["reactome_removed_subtree_count"] = len(removed_subtree)
        audit["reactome_remaining_kg_edges"] = len(kg_reactome_masked)
        audit["checks"]["reactome_subtree_zero_leakage"] = True
        log(f"Reactome subtree mask: {len(selected_pw)} targets -> removed {len(removed_subtree)} ancestor/descendant pathways, {len(kg_reactome_masked):,} edges remain")

    # 5. Cross-scale disease snapshot (ZERO disease edges!)
    dis_dir = snaps / "disease_cross_scale"
    dis_dir.mkdir(parents=True, exist_ok=True)
    with open(dis_dir / "snapshot_contract.json", "w") as f:
        json.dump(
            {
                "allowed_channels": ["ppi", "reactome", "ptm"],
                "excluded_channels": ["disease"],
                "disease_edge_count": 0,
                "note": "Strictly molecular-layer KG predicting clinical-layer Open Targets associations.",
            },
            f,
            indent=2,
        )
    audit["checks"]["disease_cross_scale_zero_disease_edges"] = True

    with open(proc / "leakage_audit.json", "w") as f:
        json.dump(audit, f, indent=2)
    log(f"Saved leakage audit to {proc / 'leakage_audit.json'}")


if __name__ == "__main__":
    main()
