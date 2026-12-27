#!/usr/bin/env python3
"""Stream Open Targets 26.12 directly to parquet in 50k-row chunks (<50 MB RAM)."""
import os
import gc
import subprocess
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
pa.set_memory_pool(pa.system_memory_pool())

V2 = Path(os.environ.get("PROTGRAFT_ROOT", str(Path(__file__).resolve().parents[2])))
RAW = V2 / "data/raw/opentargets"
PROC = V2 / "data/processed"
OUT = PROC / "channel_disease_ot_26.12.parquet"

mode = sys.argv[1] if len(sys.argv) > 1 else "all"

# Load valid reviewed UniProt + split map
valid_accs = set()
split_map = {}
with open(PROC / "protein_clusters_30.tsv", "r") as f:
    f.readline()
    for line in f:
        p = line.rstrip("\n").split("\t")
        if len(p) >= 4:
            valid_accs.add(p[0])
            split_map[p[0]] = p[3]

tmp_raw = RAW / "_tmp_26.12_raw.tsv"
tmp_sorted = RAW / "_tmp_26.12_sorted.tsv"

if mode in ("extract", "all") and not tmp_raw.exists() and not tmp_sorted.exists():
    ensg_to_acc = {}
    with open(V2 / "data/raw/uniprot/ensg_to_uniprot.tsv", "r") as f:
        for line in f:
            e, a = line.rstrip("\n").split("\t")[:2]
            if a in valid_accs and e not in ensg_to_acc:
                ensg_to_acc[e] = a
    dt_bits = {"genetic_association": "1", "known_drug": "2"}
    parts = sorted((RAW / "26.12/association_by_datatype_direct").glob("part-*.parquet"))
    n = 0
    with open(tmp_raw, "w") as fout:
        for pf in parts:
            pfile = pq.ParquetFile(pf, memory_map=True)
            for batch in pfile.iter_batches(batch_size=10_000, columns=["diseaseId", "targetId", "aggregationValue", "associationScore", "evidenceCount"], use_threads=False):
                for dis, tgt, dt, sc, ev in zip(*(batch.column(i).to_pylist() for i in range(5))):
                    b = dt_bits.get(dt)
                    if b is None or sc is None or sc < 0.1:
                        continue
                    acc = ensg_to_acc.get(tgt)
                    if acc is None:
                        continue
                    fout.write(f"{acc}\t{dis}\t{float(sc):.6f}\t{b}\t{int(ev or 0)}\n")
                    n += 1
            del pfile
            pa.default_memory_pool().release_unused()
    print(f"EXTRACTED: {n:,} rows -> {tmp_raw}", flush=True)

if mode in ("write", "all") and tmp_sorted.exists() and not OUT.exists():
    schema = pa.schema([
        ("uniprot_acc", pa.string()),
        ("diseaseId", pa.string()),
        ("max_score", pa.float64()),
        ("n_datatypes", pa.int8()),
        ("datatypes", pa.string()),
        ("evidence_count", pa.int32()),
        ("split_cluster30", pa.string()),
    ])
    bit_str = {1: "genetic_association", 2: "known_drug", 3: "genetic_association,known_drug"}
    writer = pq.ParquetWriter(OUT, schema, compression="snappy")
    buf = [[], [], [], [], [], [], []]
    total = 0

    def flush():
        if not buf[0]:
            return
        tbl = pa.table(
            {
                "uniprot_acc": buf[0],
                "diseaseId": buf[1],
                "max_score": buf[2],
                "n_datatypes": pa.array(buf[3], type=pa.int8()),
                "datatypes": buf[4],
                "evidence_count": pa.array(buf[5], type=pa.int32()),
                "split_cluster30": buf[6],
            },
            schema=schema,
        )
        writer.write_table(tbl)
        for lst in buf:
            lst.clear()

    cur_k = None
    cur_sc = 0.0
    cur_bm = 0
    cur_ev = 0
    with open(tmp_sorted, "r") as fin:
        for line in fin:
            acc, dis, sc_s, b_s, ev_s = line.rstrip("\n").split("\t")
            k = (acc, dis)
            sc_f = float(sc_s)
            bm = int(b_s)
            ev_i = int(ev_s)
            if k == cur_k:
                if sc_f > cur_sc:
                    cur_sc = sc_f
                cur_bm |= bm
                cur_ev += ev_i
            else:
                if cur_k is not None:
                    buf[0].append(cur_k[0])
                    buf[1].append(cur_k[1])
                    buf[2].append(cur_sc)
                    buf[3].append(1 if cur_bm in (1, 2) else 2)
                    buf[4].append(bit_str[cur_bm])
                    buf[5].append(cur_ev)
                    buf[6].append(split_map.get(cur_k[0], "train"))
                    total += 1
                    if len(buf[0]) >= 50_000:
                        flush()
                cur_k, cur_sc, cur_bm, cur_ev = k, sc_f, bm, ev_i
    if cur_k is not None:
        buf[0].append(cur_k[0])
        buf[1].append(cur_k[1])
        buf[2].append(cur_sc)
        buf[3].append(1 if cur_bm in (1, 2) else 2)
        buf[4].append(bit_str[cur_bm])
        buf[5].append(cur_ev)
        buf[6].append(split_map.get(cur_k[0], "train"))
        total += 1
    flush()
    writer.close()
    tmp_sorted.unlink(missing_ok=True)
    tmp_raw.unlink(missing_ok=True)
    print(f"WROTE: {total:,} unique pairs -> {OUT}", flush=True)
