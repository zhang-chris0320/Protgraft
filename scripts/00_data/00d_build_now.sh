#!/usr/bin/env bash
set -euo pipefail

V2="${PROTGRAFT_ROOT:-$(pwd)}"
RAW="$V2/data/raw"
PY=${PYTHON:-python}

# Stop any lingering slow BioGRID curl
pkill -f '[B]IOGRID-MV-Physical-4.4.216' 2>/dev/null || true

echo "=== [1] Try HuRI.tsv (30s timeout) ==="
if [ ! -s "$RAW/external_ppi/HuRI.tsv" ]; then
  curl -fsSLk --connect-timeout 10 --max-time 30 \
    -o "$RAW/external_ppi/HuRI.tsv.part" \
    "http://www.interactome-atlas.org/data/HuRI.tsv" \
    && mv "$RAW/external_ppi/HuRI.tsv.part" "$RAW/external_ppi/HuRI.tsv" \
    && echo "DONE: HuRI.tsv ($(du -h "$RAW/external_ppi/HuRI.tsv" | cut -f1))" \
    || echo "WARN: HuRI.tsv timed out/failed"
fi

echo "=== [3] Run 01_build_kg.py ==="
rm -rf "$V2/data/processed/mmseqs_tmp" "$V2/data/processed/mmseqs_raw_30"*
"$PY" "$V2/scripts/00_data/01_build_kg.py" --root "$V2"

echo "=== [4] Sanity-check GraphResidualV2 model forward pass in bio_embed ==="
"$PY" -c "
import sys, torch
sys.path.insert(0, '$V2')
from models.graph_residual_v2 import GraphResidualV2, centered_pairwise_preservation_loss
for d in [640, 768, 1024, 1280]:
    m = GraphResidualV2(seq_dim=d, num_relations=4, rel_in_dim=64)
    x = torch.randn(16, d) * 10.0 + 3.0
    m.set_sequence_stats(x, num_orth_pcs=8)
    rel = torch.randn(16, 4, 64)
    mask = torch.randint(0, 2, (16, 4)).float()
    conf = torch.rand(16, 4)
    out = m(x, rel, mask, conf)
    diff = (out['h_final'] - x).abs().max().item()
    assert diff == 0.0, f'Not strict identity at init: {diff}'
    loss = centered_pairwise_preservation_loss(x, out['h_final'], m.seq_mean) + m.orthogonal_penalty(out['gated_dir'])
    loss.backward()
    print(f'dim={d}: params={sum(p.numel() for p in m.parameters()):,}, init_diff={diff:.1f}, OK')
"

echo "=== [5] Initialize git repo & check /root/.venv & disk ==="
cd "$V2"
if [ ! -d .git ]; then
  git init -q
  echo "Initialized empty git repo in $V2"
fi
cat "$V2/data/processed/leakage_audit.json"
echo ""
ls -lh "$V2/data/processed/" "$V2/data/kg_snapshots/"
df -h ${PROTGRAFT_ROOT:-$(pwd)} /
