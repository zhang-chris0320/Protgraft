#!/usr/bin/env python3
"""
02b_extract_saprot_3di.py — Extract frozen mean-pooled structure-aware embeddings
for SaProt (35M / 650M AF2) using pre-computed AlphaFoldDB Foldseek 3Di tokens.

Uses official SaProt structure-aware vocabulary:
  - Residue i -> f"{aa[i]}{ss[i].lower()}" when exact-length 3Di is available
  - Residue i -> f"{aa[i]}#" (official masked-structure token) if missing/mismatched

Outputs the exact same .pt schema as 02_extract_embeddings.py so 04_run_mvp.py runs directly.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from transformers import EsmModel, EsmTokenizer

SAPROT_REGISTRY: Dict[str, Dict] = {
    "saprot_35m": {
        "repo": "westlake-repl/SaProt_35M_AF2",
        "dim": 480,
    },
    "saprot_650m": {
        "repo": os.path.join(os.environ.get("PROTGRAFT_ROOT", str(Path(__file__).resolve().parents[2])), "pretrained/SaProt_650M_AF2"),
        "dim": 1280,
    },
}


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path(os.environ.get("PROTGRAFT_ROOT", str(Path(__file__).resolve().parents[2]))))
    ap.add_argument("--model", type=str, required=True, choices=list(SAPROT_REGISTRY.keys()))
    ap.add_argument("--max_len", type=int, default=1024)
    ap.add_argument("--batch_tokens", type=int, default=12288)
    ap.add_argument("--max_batch_size", type=int, default=64)
    ap.add_argument("--hf_endpoint", type=str, default=os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"))
    args = ap.parse_args()

    if args.hf_endpoint:
        os.environ["HF_ENDPOINT"] = args.hf_endpoint
    os.environ.setdefault("HF_HOME", os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")))

    cfg = SAPROT_REGISTRY[args.model]
    out_dir = args.root / "data/embeddings_cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.model}_L{args.max_len}.pt"
    if out_path.exists():
        print(f"Already exists: {out_path} ({out_path.stat().st_size / 1e6:.1f} MB). Delete to rerun.")
        return

    df = pd.read_parquet(args.root / "data/processed/proteins.parquet")
    accs: List[str] = df["uniprot_acc"].tolist()
    seqs: List[str] = df["sequence"].tolist()
    n = len(accs)

    ss_path = args.root / "data/processed/human_afdb_3di.tsv"
    ss_df = pd.read_csv(ss_path, sep="\t")
    ss_map: Dict[str, str] = dict(zip(ss_df["uniprot_acc"], ss_df["seq_3di"]))
    print(f"Loaded {len(ss_map):,} human AlphaFoldDB 3Di strings from {ss_path}")

    # Build combined SaProt sequences (each residue = 2 chars: AA + 3di_lower)
    comb_seqs: List[str] = []
    n_exact = 0
    for acc, seq in zip(accs, seqs):
        s_trunc = seq[: args.max_len].upper()
        ss = ss_map.get(acc)
        if isinstance(ss, str) and len(ss) >= len(s_trunc) and len(ss) == len(seq):
            ss_trunc = ss[: args.max_len].lower()
            comb = "".join(f"{a}{b}" for a, b in zip(s_trunc, ss_trunc))
            n_exact += 1
        elif isinstance(ss, str) and len(ss) > 0:
            # Partial length match (e.g., long >2700 aa AFDB fragments): use prefix if aa prefix matches
            ss_trunc = ss[: args.max_len].lower()
            L = min(len(s_trunc), len(ss_trunc))
            comb = "".join(f"{s_trunc[i]}{ss_trunc[i]}" for i in range(L)) + "".join(f"{s_trunc[i]}#" for i in range(L, len(s_trunc)))
        else:
            comb = "".join(f"{a}#" for a in s_trunc)
        comb_seqs.append(comb)
    print(f"Combined SaProt strings: exact full-length 3Di match = {n_exact:,}/{n:,} ({n_exact/n*100:.1f}%)")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    tokenizer = EsmTokenizer.from_pretrained(cfg["repo"])
    model = EsmModel.from_pretrained(cfg["repo"]).eval().to(device)
    print(f"Loaded {args.model} ({cfg['repo']}) on {device} (AMP bf16) in {time.time() - t0:.1f}s")

    # Sort by token count (len(comb) // 2)
    order = sorted(range(n), key=lambda i: len(comb_seqs[i]))
    batches: List[List[int]] = []
    cur: List[int] = []
    cur_max = 0
    for idx in order:
        L = len(comb_seqs[idx]) // 2 + 2
        if cur and (max(cur_max, L) * (len(cur) + 1) > args.batch_tokens or len(cur) >= args.max_batch_size):
            batches.append(cur)
            cur = [idx]
            cur_max = L
        else:
            cur.append(idx)
            cur_max = max(cur_max, L)
    if cur:
        batches.append(cur)
    print(f"Grouped {n:,} proteins into {len(batches):,} batches (max_tokens={args.batch_tokens})")

    embs = torch.empty((n, cfg["dim"]), dtype=torch.float32)
    t_start = time.time()
    for bi, b_idx in enumerate(batches, 1):
        b_seqs = [comb_seqs[i] for i in b_idx]
        tok = tokenizer(b_seqs, return_tensors="pt", padding=True, truncation=True, max_length=args.max_len + 2)
        input_ids = tok["input_ids"].to(device, non_blocking=True)
        attn_mask = tok["attention_mask"].to(device, non_blocking=True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=input_ids, attention_mask=attn_mask, return_dict=True)
        hidden = out.last_hidden_state.float()

        pool_mask = attn_mask.clone().float()
        if tokenizer.cls_token_id is not None:
            pool_mask[input_ids == tokenizer.cls_token_id] = 0.0
        if tokenizer.eos_token_id is not None:
            pool_mask[input_ids == tokenizer.eos_token_id] = 0.0
        denom = pool_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        embs[b_idx] = ((hidden * pool_mask.unsqueeze(-1)).sum(dim=1) / denom).cpu()

        if bi % 100 == 0 or bi == len(batches):
            elapsed = time.time() - t_start
            done = sum(len(batches[k]) for k in range(bi))
            print(f"  Batch {bi:4d}/{len(batches)} | {done:5d}/{n} ({done/n*100:5.1f}%) | {done/max(elapsed,1e-3):6.1f} prot/s | {elapsed:5.1f}s", flush=True)

    assert torch.isfinite(embs).all(), "Non-finite values in SaProt embeddings!"
    norms = embs.norm(dim=1)
    rng = np.random.default_rng(42)
    sub = embs[rng.choice(n, 500, replace=False)]
    sub_n = torch.nn.functional.normalize(sub, dim=1)
    raw_cos_mean = (((sub_n @ sub_n.T).sum() - 500) / (500 * 499)).item()
    sub_c = torch.nn.functional.normalize(sub - embs.mean(dim=0), dim=1)
    cen_cos_mean = (((sub_c @ sub_c.T).sum() - 500) / (500 * 499)).item()

    payload = {
        "embeddings": embs.to(torch.float16),
        "uniprot_acc": accs,
        "model_key": args.model,
        "repo": cfg["repo"],
        "kind": "structure_encoder",
        "dim": cfg["dim"],
        "max_len": args.max_len,
        "n_exact_3di": n_exact,
        "norm_mean": float(norms.mean().item()),
        "norm_std": float(norms.std().item()),
        "raw_pairwise_cos_mean": raw_cos_mean,
        "centered_pairwise_cos_mean": cen_cos_mean,
    }
    torch.save(payload, out_path)
    print(
        f"Saved {out_path} ({out_path.stat().st_size / 1e6:.1f} MB) | "
        f"norm={payload['norm_mean']:.2f}±{payload['norm_std']:.2f} | "
        f"raw_cos={raw_cos_mean:.4f} | centered_cos={cen_cos_mean:.4f}"
    )


if __name__ == "__main__":
    main()
