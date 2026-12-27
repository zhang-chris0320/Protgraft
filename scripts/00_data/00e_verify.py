import json
import os
import subprocess
import sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import torch

torch.set_num_threads(2)

V2 = Path(os.environ.get("PROTGRAFT_ROOT", str(Path(__file__).resolve().parents[2])))
sys.path.insert(0, str(V2))
import sys as _sys; _sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from protgraft.model import GraphResidualV2, centered_pairwise_preservation_loss

print("=== GraphResidualV2 Sanity Check ===")
for d in [640, 768, 1024, 1280]:
    m = GraphResidualV2(seq_dim=d, num_relations=4, rel_in_dim=64)
    x = torch.randn(16, d) * 10.0 + 3.0
    m.set_sequence_stats(x, num_orth_pcs=8)
    rel = torch.randn(16, 4, 64)
    mask = torch.randint(0, 2, (16, 4)).float()
    conf = torch.rand(16, 4)
    out = m(x, rel, mask, conf)
    diff = (out["h_final"] - x).abs().max().item()
    assert diff == 0.0, f"Not strict identity at init: {diff}"
    loss = centered_pairwise_preservation_loss(x, out["h_final"], m.seq_mean) + m.orthogonal_penalty(out["gated_dir"])
    loss.backward()
    print(f"  dim={d:4d} | params={sum(p.numel() for p in m.parameters()):>9,} | init_diff={diff:.1f} | backward=OK")

if not (V2 / ".git").exists():
    subprocess.run(["git", "init", "-q"], cwd=V2, check=True)
    print("Initialized git repo in", V2)

print("\n=== leakage_audit.json ===")
print((V2 / "data/processed/leakage_audit.json").read_text())
