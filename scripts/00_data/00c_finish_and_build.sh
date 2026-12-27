#!/usr/bin/env bash
set -euo pipefail

V2="${PROTGRAFT_ROOT:-$(pwd)}"
RAW="$V2/data/raw"
PY=${PYTHON:-python}

echo "=== [1] Download remaining BioGRID 4.4.216 MV-Physical & HuRI ==="
if [ ! -s "$RAW/biogrid/BIOGRID-MV-Physical-4.4.216.tab3.zip" ]; then
  echo "Downloading BIOGRID-MV-Physical-4.4.216.tab3.zip..."
  curl -fL -C - --retry 5 --retry-delay 5 --connect-timeout 20 --max-time 600 \
    -o "$RAW/biogrid/BIOGRID-MV-Physical-4.4.216.tab3.zip.part" \
    "https://downloads.thebiogrid.org/Download/BioGRID/Release-Archive/BIOGRID-4.4.216/BIOGRID-MV-Physical-4.4.216.tab3.zip" \
    && mv "$RAW/biogrid/BIOGRID-MV-Physical-4.4.216.tab3.zip.part" "$RAW/biogrid/BIOGRID-MV-Physical-4.4.216.tab3.zip" \
    && echo "DONE: BIOGRID 4.4.216 MV" \
    || echo "WARN: BIOGRID 4.4.216 MV failed (can retry with -C -)"
fi

if [ ! -s "$RAW/external_ppi/HuRI.tsv" ]; then
  echo "Downloading HuRI.tsv..."
  curl -fLk --retry 3 --retry-delay 3 --connect-timeout 15 --max-time 120 \
    -o "$RAW/external_ppi/HuRI.tsv.part" \
    "http://www.interactome-atlas.org/data/HuRI.tsv" \
    && mv "$RAW/external_ppi/HuRI.tsv.part" "$RAW/external_ppi/HuRI.tsv" \
    && echo "DONE: HuRI.tsv ($(du -h "$RAW/external_ppi/HuRI.tsv" | cut -f1))" \
    || echo "WARN: HuRI.tsv failed"
fi

echo "=== [2] Probe Open Targets 22.11 & 26.12 layout (link idle) ==="
echo "--- OT 22.11 ---"
curl -fsSL --max-time 30 "https://ftp.ebi.ac.uk/pub/databases/opentargets/platform/22.11/output/etl/parquet/" 2>/dev/null \
  | grep -oE 'href="[^"]*(association|target|disease)[^"]*"' | sort -u | head -n 20 || true
echo "--- OT 26.12 ---"
curl -fsSL --max-time 30 "https://ftp.ebi.ac.uk/pub/databases/opentargets/platform/26.12/output/" 2>/dev/null \
  | grep -oE 'href="[^"]*(association|target|disease)[^"]*"' | sort -u | head -n 20 || true
echo "--- OT 26.06 ---"
curl -fsSL --max-time 30 "https://ftp.ebi.ac.uk/pub/databases/opentargets/platform/26.06/output/" 2>/dev/null \
  | grep -oE 'href="[^"]*(association|target|disease)[^"]*"' | sort -u | head -n 20 || true

echo "=== [3] Run 01_build_kg.py ==="
"$PY" "$V2/scripts/00_data/01_build_kg.py" --root "$V2"

echo "=== [4] Sanity-check GraphResidualV2 model forward pass in bio_embed ==="
"$PY" -c "
import sys, torch
sys.path.insert(0, '$V2')
from models.graph_residual_v2 import GraphResidualV2, inductive_knn_fallback, centered_pairwise_preservation_loss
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

echo "=== [5] Print leakage_audit.json & disk usage ==="
cat "$V2/data/processed/leakage_audit.json"
echo ""
echo "=== [6] Check /root/.venv contents (before optional T3 deletion) ==="
ls -la /root/.venv/bin/python* 2>/dev/null || true
/root/.venv/bin/pip list 2>/dev/null | wc -l || true
df -h ${PROTGRAFT_ROOT:-$(pwd)} /
