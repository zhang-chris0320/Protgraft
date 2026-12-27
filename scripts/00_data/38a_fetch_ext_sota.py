#!/usr/bin/env python3
"""
38a_fetch_ext_sota.py — Fetch and cache:
  1. AlphaMissense exact scores for ClinVar '22 + '26 variants via streaming curl/gzip
     filter (saves only ~4,500 ClinVar proteins -> ~10 MB parquet, zero wasted GBs).
  2. OntoProtein (zjunlp/OntoProtein) frozen 420M embeddings across N=20,659 human proteins.
  3. TDC/PINNACLE (model/model.pt + ppi_embed inspection) from hf-mirror.com.
"""
import gzip
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HOME"] = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))

ROOT = Path(os.environ.get("PROTGRAFT_ROOT", str(Path(__file__).resolve().parents[2])))
PROC = ROOT / "data/processed"
BIO = ROOT / "data/bio_external"
EMB_DIR = ROOT / "data/embeddings_cache"
PIN_DIR = ROOT / "baselines/pinnacle_tdc"
BIO.mkdir(parents=True, exist_ok=True)
PIN_DIR.mkdir(parents=True, exist_ok=True)


def fetch_alphamissense_clinvar():
    out_p = BIO / "clinvar_alphamissense.parquet"
    if out_p.exists() and out_p.stat().st_size > 100_000:
        print(f"[AM] Already cached: {out_p} ({out_p.stat().st_size/1e6:.2f} MB)", flush=True)
        return
    c22 = pd.read_parquet(PROC / "labels_clinvar_2022_2star.parquet", columns=["uniprot_acc"])
    c26 = pd.read_parquet(PROC / "labels_clinvar_temporal_delta_2star.parquet", columns=["uniprot_acc"])
    target_accs = set(c22["uniprot_acc"].astype(str)) | set(c26["uniprot_acc"].astype(str))
    print(f"[AM] Streaming AlphaMissense_aa_substitutions.tsv.gz filtering {len(target_accs)} ClinVar proteins...", flush=True)
    t0 = time.time()
    url = "https://storage.googleapis.com/dm_alphamissense/AlphaMissense_aa_substitutions.tsv.gz"
    proc = subprocess.Popen(
        ["bash", "-c", f"curl -4 -sSL '{url}' | gzip -dc"],
        stdout=subprocess.PIPE,
        text=True,
        bufsize=1 << 20,
    )
    rows = []
    n_lines = 0
    assert proc.stdout is not None
    for line in proc.stdout:
        if line.startswith("#") or line.startswith("uniprot_id"):
            continue
        n_lines += 1
        tab1 = line.find("\t")
        if tab1 <= 0:
            continue
        uid = line[:tab1]
        if uid in target_accs:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 4:
                rows.append((uid, parts[1], float(parts[2]), parts[3]))
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"AlphaMissense stream failed with code {rc}")
    df = pd.DataFrame(rows, columns=["uniprot_id", "protein_variant", "am_pathogenicity", "am_class"])
    df.to_parquet(out_p, index=False)
    print(f"[AM] Scanned {n_lines:,} lines -> saved {len(df):,} ClinVar protein variants to {out_p} in {time.time()-t0:.1f}s", flush=True)


@torch.no_grad()
def extract_ontoprotein():
    out_p = EMB_DIR / "ontoprotein_L1024.pt"
    if out_p.exists() and out_p.stat().st_size > 10_000_000:
        print(f"[OntoProtein] Already cached: {out_p}", flush=True)
        return
    from transformers import AutoModel, AutoTokenizer

    meta = pd.read_csv(PROC / "proteins_meta.tsv", sep="\t")
    accs = meta["uniprot_acc"].tolist()
    seqs = {}
    cur, buf = None, []
    with open(PROC / "proteins_clean.fasta") as f:
        for ln in f:
            s = ln.strip()
            if not s: continue
            if s.startswith(">"):
                if cur is not None: seqs[cur] = "".join(buf)
                cur = s[1:].split("|")[1] if "|" in s else s[1:].split()[0]
                buf = []
            else:
                buf.append(s)
    if cur is not None: seqs[cur] = "".join(buf)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[OntoProtein] Loading zjunlp/OntoProtein on {device}...", flush=True)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained("zjunlp/OntoProtein")
    model = AutoModel.from_pretrained("zjunlp/OntoProtein").eval().to(device)
    embs = torch.zeros((len(accs), model.config.hidden_size), dtype=torch.float32)

    # Sort by length for ultra-fast batched GPU inference (ProtBERT style spaces between residues)
    order = sorted(range(len(accs)), key=lambda i: min(len(seqs.get(accs[i], "")), 1022))
    bs = 64
    for s0 in range(0, len(order), bs):
        batch_idx = order[s0 : s0 + bs]
        texts = [" ".join(list(seqs.get(accs[i], "M")[:1022])) for i in batch_idx]
        enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            hs = model(**enc).last_hidden_state.float()
        # Mean pool excluding [CLS], [SEP], [PAD]
        attn = enc["attention_mask"].clone().float()
        attn[:, 0] = 0.0
        lengths = enc["attention_mask"].sum(dim=1) - 1
        for bi, li in enumerate(lengths.tolist()):
            if 0 <= li < attn.size(1):
                attn[bi, li] = 0.0
        denom = attn.sum(dim=1, keepdim=True).clamp_min(1.0)
        pooled = (hs * attn.unsqueeze(-1)).sum(dim=1) / denom
        for j, orig_i in enumerate(batch_idx):
            embs[orig_i] = pooled[j].cpu()
        if (s0 // bs) % 60 == 0:
            print(f"  OntoProtein {s0}/{len(order)} ({time.time()-t0:.1f}s)", flush=True)

    torch.save(embs, out_p)
    print(f"[OntoProtein] Saved {tuple(embs.shape)} to {out_p} in {time.time()-t0:.1f}s", flush=True)
    del model, tok
    torch.cuda.empty_cache()


def inspect_pinnacle():
    pt_p = PIN_DIR / "pinnacle_model.pt"
    if not pt_p.exists():
        print("[PINNACLE] Downloading tdc/PINNACLE model/model.pt...", flush=True)
        for fn, dst in [
            ("model/model.pt", pt_p),
            ("model/config.ckpt", PIN_DIR / "config.ckpt"),
            ("data/global_ppi_edgelist.txt", PIN_DIR / "global_ppi_edgelist.txt"),
            ("data/mg_edgelist.txt", PIN_DIR / "mg_edgelist.txt"),
        ]:
            url = f"https://hf-mirror.com/tdc/PINNACLE/resolve/main/{fn}"
            subprocess.run(["curl", "-4", "-sSL", "-o", str(dst), url], check=True)
    print("[PINNACLE] Files downloaded. Inspecting model.pt contents:", flush=True)
    obj = torch.load(pt_p, map_location="cpu", weights_only=False)
    print("  type:", type(obj), flush=True)
    if isinstance(obj, dict):
        for k, v in list(obj.items())[:25]:
            if hasattr(v, "shape"):
                print(f"   key={k}: tensor {tuple(v.shape)} {v.dtype}", flush=True)
            else:
                print(f"   key={k}: {type(v)} len={len(v) if hasattr(v, '__len__') else ''}", flush=True)
    elif hasattr(obj, "state_dict"):
        sd = obj.state_dict()
        for k, v in list(sd.items())[:15]:
            print(f"   sd key={k}: {tuple(v.shape)}", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("all", "am"):
        fetch_alphamissense_clinvar()
    if mode in ("all", "onto"):
        extract_ontoprotein()
    if mode in ("all", "pin"):
        inspect_pinnacle()
