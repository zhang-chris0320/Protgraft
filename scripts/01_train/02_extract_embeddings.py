#!/usr/bin/env python3
"""
02_extract_embeddings.py — Extract frozen mean-pooled protein embeddings for all
20,659 canonical human proteins with length-sorted dynamic batching & BF16.

Supports:
  - esm2_150m     (facebook/esm2_t30_150M_UR50D, 640d, MLM Encoder)
  - esm2_650m     (facebook/esm2_t33_650M_UR50D, 1280d, Scaling check)
  - progen2_small (hugohrban/progen2-small, 1024d, Causal Autoregressive Decoder)
  - saprot_650m   (${PROTGRAFT_ROOT}/pretrained/SaProt_650M_AF2, 1280d)

Usage:
  python scripts/02_extract_embeddings.py --model esm2_150m --batch_tokens 16384
"""

from __future__ import annotations

import argparse
import os
import re
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

MODEL_REGISTRY: Dict[str, Dict] = {
    "esm2_150m": {
        "repo": "facebook/esm2_t30_150M_UR50D",
        "kind": "encoder",
        "dim": 640,
    },
    "esm2_650m": {
        "repo": "facebook/esm2_t33_650M_UR50D",
        "kind": "encoder",
        "dim": 1280,
    },
    "progen2_small": {
        "repo": "hugohrban/progen2-small",
        "kind": "causal",
        "dim": 1024,
        "trust_remote_code": True,
    },
    "saprot_35m": {
        "repo": "westlake-repl/SaProt_35M_AF2",
        "kind": "encoder",
        "dim": 480,
    },
    "protbert": {
        "repo": "Rostlab/prot_bert",
        "kind": "encoder",
        "dim": 1024,
        "space_sep": True,
    },
    "keap": {
        "repo": os.path.join(os.environ.get("PROTGRAFT_ROOT", str(Path(__file__).resolve().parents[2])), "pretrained/KeAP/KeAP"),
        "kind": "encoder",
        "dim": 1024,
        "space_sep": True,
    },
}


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path(os.environ.get("PROTGRAFT_ROOT", str(Path(__file__).resolve().parents[2]))))
    ap.add_argument("--model", type=str, required=True, choices=list(MODEL_REGISTRY.keys()))
    ap.add_argument("--max_len", type=int, default=1024)
    ap.add_argument("--batch_tokens", type=int, default=16384)
    ap.add_argument("--max_batch_size", type=int, default=64)
    ap.add_argument("--hf_endpoint", type=str, default=os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"))
    args = ap.parse_args()

    if args.hf_endpoint:
        os.environ["HF_ENDPOINT"] = args.hf_endpoint
    os.environ.setdefault("HF_HOME", os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")))

    cfg = MODEL_REGISTRY[args.model]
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
    print(f"Loaded {n:,} canonical human proteins. Model={args.model} ({cfg['repo']}), HF_ENDPOINT={os.environ.get('HF_ENDPOINT')}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    trust = bool(cfg.get("trust_remote_code", False))

    t0 = time.time()
    if cfg.get("space_sep", False):
        tokenizer = AutoTokenizer.from_pretrained(cfg["repo"], do_lower_case=False, trust_remote_code=trust)
    else:
        tokenizer = AutoTokenizer.from_pretrained(cfg["repo"], trust_remote_code=trust)
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        elif tokenizer.unk_token is not None:
            tokenizer.pad_token = tokenizer.unk_token
        elif "<|pad|>" in tokenizer.get_vocab():
            tokenizer.pad_token = "<|pad|>"
        else:
            tokenizer.add_special_tokens({"pad_token": "<|pad|>"})
    if cfg["kind"] == "causal":
        model = AutoModelForCausalLM.from_pretrained(cfg["repo"], trust_remote_code=trust)
        backbone = getattr(model, "transformer", getattr(model, "model", model))
    else:
        model = AutoModel.from_pretrained(cfg["repo"], trust_remote_code=trust)
        backbone = model
    backbone.eval().to(device)
    print(f"Loaded model on {device} (AMP bf16) in {time.time() - t0:.1f}s")

    if cfg["kind"] == "causal" and args.model.startswith("progen2"):
        # ProGen2 has a hard 1024 causal mask and uses '1' (N-term) and '2' (C-term) boundary tokens
        proc_seqs = [f"1{s[: args.max_len - 2]}2" for s in seqs]
    elif cfg.get("space_sep", False):
        # ProtBERT / KeAP expect space-separated uppercase residues with U/Z/O/B mapped to X
        proc_seqs = [" ".join(re.sub(r"[UZOB]", "X", s[: args.max_len].upper())) for s in seqs]
    else:
        proc_seqs = [s[: args.max_len] for s in seqs]

    order = sorted(range(n), key=lambda i: len(seqs[i]))
    batches: List[List[int]] = []
    cur: List[int] = []
    cur_max = 0
    for idx in order:
        L = min(len(seqs[idx]), args.max_len) + 2
        if cur and (max(cur_max, L) * (len(cur) + 1) > args.batch_tokens or len(cur) >= args.max_batch_size):
            batches.append(cur)
            cur = [idx]
            cur_max = L
        else:
            cur.append(idx)
            cur_max = max(cur_max, L)
    if cur:
        batches.append(cur)
    print(f"Grouped {n:,} proteins into {len(batches):,} length-bucketed batches (max_tokens={args.batch_tokens})")

    embs = torch.empty((n, cfg["dim"]), dtype=torch.float32)
    t_start = time.time()
    for bi, b_idx in enumerate(batches, 1):
        b_seqs = [proc_seqs[i] for i in b_idx]
        tok = tokenizer(
            b_seqs,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=args.max_len if cfg["kind"] == "causal" else args.max_len + 2,
        )
        input_ids = tok["input_ids"].to(device, non_blocking=True)
        attn_mask = tok["attention_mask"].to(device, non_blocking=True)

        if device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = backbone(input_ids=input_ids, attention_mask=attn_mask, return_dict=True)
        else:
            out = backbone(input_ids=input_ids, attention_mask=attn_mask, return_dict=True)
        hidden = out.last_hidden_state.float()  # [B, L, D]

        # Exclude special BOS/EOS tokens for ESM-2/SaProt encoders when pooling
        pool_mask = attn_mask.clone().float()
        if cfg["kind"] == "encoder":
            if tokenizer.cls_token_id is not None:
                pool_mask[input_ids == tokenizer.cls_token_id] = 0.0
            if tokenizer.sep_token_id is not None:
                pool_mask[input_ids == tokenizer.sep_token_id] = 0.0
            if tokenizer.eos_token_id is not None:
                pool_mask[input_ids == tokenizer.eos_token_id] = 0.0
            if tokenizer.bos_token_id is not None:
                pool_mask[input_ids == tokenizer.bos_token_id] = 0.0
        denom = pool_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        pooled = (hidden * pool_mask.unsqueeze(-1)).sum(dim=1) / denom  # [B, D]

        embs[b_idx] = pooled.cpu()
        if bi % 100 == 0 or bi == len(batches):
            elapsed = time.time() - t_start
            done = sum(len(batches[k]) for k in range(bi))
            rate = done / max(elapsed, 1e-3)
            print(f"  Batch {bi:4d}/{len(batches)} | {done:5d}/{n} ({done/n*100:5.1f}%) | {rate:6.1f} prot/s | {elapsed:5.1f}s", flush=True)

    # Sanity checks
    assert torch.isfinite(embs).all(), "Non-finite values detected in extracted embeddings!"
    norms = embs.norm(dim=1)
    # Also compute mean pairwise cosine on a random 500-protein sample to log anisotropy
    rng = np.random.default_rng(42)
    sub = embs[rng.choice(n, 500, replace=False)]
    sub_n = torch.nn.functional.normalize(sub, dim=1)
    raw_cos = (sub_n @ sub_n.T)
    raw_cos_mean = ((raw_cos.sum() - 500) / (500 * 499)).item()
    sub_c = torch.nn.functional.normalize(sub - embs.mean(dim=0), dim=1)
    cen_cos = (sub_c @ sub_c.T)
    cen_cos_mean = ((cen_cos.sum() - 500) / (500 * 499)).item()

    payload = {
        "embeddings": embs.to(torch.float16),  # compact on disk; cast to float32 when training
        "uniprot_acc": accs,
        "model_key": args.model,
        "repo": cfg["repo"],
        "kind": cfg["kind"],
        "dim": cfg["dim"],
        "max_len": args.max_len,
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
