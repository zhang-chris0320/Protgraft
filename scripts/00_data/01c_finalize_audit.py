#!/usr/bin/env python3
"""Compute Open Targets temporal delta + external HuRI novel pairs + final leakage_audit.json (<50 MB RAM)."""
import os
import gc
import json
from datetime import datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
pa.set_memory_pool(pa.system_memory_pool())

V2 = Path(os.environ.get("PROTGRAFT_ROOT", str(Path(__file__).resolve().parents[2])))
RAW = V2 / "data/raw"
PROC = V2 / "data/processed"
audit_path = PROC / "leakage_audit.json"
audit = json.loads(audit_path.read_text()) if audit_path.exists() else {"checks": {}}

# 1. BioGRID 2022/2026 & delta counts
old_ppi = set()
pf_p22 = pq.ParquetFile(PROC / "channel_ppi_2022.parquet")
for b in pf_p22.iter_batches(batch_size=50_000, columns=["src", "dst"], use_threads=False):
    for u, v in zip(b.column(0).to_pylist(), b.column(1).to_pylist()):
        old_ppi.add((u, v))
audit["ppi_2022"] = pf_p22.metadata.num_rows
audit["ppi_2026"] = pq.ParquetFile(PROC / "channel_ppi_2026.parquet").metadata.num_rows
pf_pd = pq.ParquetFile(PROC / "labels_ppi_temporal_delta.parquet")
regimes = {}
mv_cnt = 0
for b in pf_pd.iter_batches(batch_size=50_000, columns=["src", "dst", "is_mv", "regime"], use_threads=False):
    for u, v, mv, reg in zip(*(b.column(i).to_pylist() for i in range(4))):
        assert (u, v) not in old_ppi, f"Overlap found: {(u, v)}"
        mv_cnt += int(mv)
        regimes[reg] = regimes.get(reg, 0) + 1
audit["ppi_temporal_delta"] = pf_pd.metadata.num_rows
audit["ppi_temporal_delta_mv"] = mv_cnt
audit["ppi_temporal_delta_regimes"] = regimes
audit["checks"]["ppi_temporal_zero_overlap"] = True

# 2. External HuRI novel vs BioGRID 2022
valid_accs = set()
with open(PROC / "protein_clusters_30.tsv", "r") as f:
    f.readline()
    for line in f:
        valid_accs.add(line.split("\t", 1)[0])
ensg_to_acc = {}
with open(RAW / "uniprot/ensg_to_uniprot.tsv", "r") as f:
    for line in f:
        e, a = line.rstrip("\n").split("\t")[:2]
        if a in valid_accs and e not in ensg_to_acc:
            ensg_to_acc[e] = a

huri_novel = set()
huri_total = set()
with open(RAW / "external_ppi/HuRI.tsv", "r") as f:
    for line in f:
        p = line.rstrip("\n").split("\t")
        if len(p) < 2:
            continue
        a, b = ensg_to_acc.get(p[0].strip()), ensg_to_acc.get(p[1].strip())
        if not a or not b or a == b:
            continue
        uv = (a, b) if a < b else (b, a)
        huri_total.add(uv)
        if uv not in old_ppi:
            huri_novel.add(uv)
hs = sorted(huri_novel)
pq.write_table(pa.table({"src": [x[0] for x in hs], "dst": [x[1] for x in hs]}), PROC / "labels_ppi_external_huri_novel.parquet")
audit["external_huri_total_mapped"] = len(huri_total)
audit["external_huri_novel_vs_2022"] = len(huri_novel)
del old_ppi, huri_total, huri_novel, hs, ensg_to_acc, valid_accs
gc.collect()
pa.default_memory_pool().release_unused()

# 3. Open Targets 22.11 vs 26.12 streaming delta (pack string key for low RAM)
ot_old_keys = set()
ot_old_prots = set()
ot_old_dis = set()
pf_o22 = pq.ParquetFile(PROC / "channel_disease_ot_22.11.parquet")
for b in pf_o22.iter_batches(batch_size=50_000, columns=["uniprot_acc", "diseaseId"], use_threads=False):
    for u, d in zip(b.column(0).to_pylist(), b.column(1).to_pylist()):
        ot_old_keys.add(f"{u}|{d}")
        ot_old_prots.add(u)
        ot_old_dis.add(d)
audit["ot_22.11_pairs"] = pf_o22.metadata.num_rows
audit["ot_22.11_proteins"] = len(ot_old_prots)
audit["ot_22.11_diseases"] = len(ot_old_dis)
del ot_old_prots, ot_old_dis
gc.collect()

pf_o26 = pq.ParquetFile(PROC / "channel_disease_ot_26.12.parquet")
audit["ot_26.12_pairs"] = pf_o26.metadata.num_rows
ot_new_prots = set()
ot_new_dis = set()
delta_prots = set()
delta_cnt = 0
delta_out = PROC / "labels_disease_ot_temporal_delta.parquet"
writer = pq.ParquetWriter(delta_out, pf_o26.schema_arrow, compression="snappy")
for b in pf_o26.iter_batches(batch_size=50_000, use_threads=False):
    us = b.column(0).to_pylist()
    ds = b.column(1).to_pylist()
    keep_idx = []
    for i, (u, d) in enumerate(zip(us, ds)):
        ot_new_prots.add(u)
        ot_new_dis.add(d)
        if f"{u}|{d}" not in ot_old_keys:
            keep_idx.append(i)
            delta_prots.add(u)
    if keep_idx:
        writer.write_batch(b.take(keep_idx))
        delta_cnt += len(keep_idx)
writer.close()
audit["ot_26.12_proteins"] = len(ot_new_prots)
audit["ot_26.12_diseases"] = len(ot_new_dis)
audit["ot_temporal_delta_pairs"] = delta_cnt
audit["ot_temporal_delta_proteins"] = len(delta_prots)
audit["checks"]["opentargets_temporal_zero_overlap"] = True
audit["updated_at"] = datetime.utcnow().isoformat() + "Z"

audit_path.write_text(json.dumps(audit, indent=2) + "\n")
print(json.dumps(audit, indent=2))
