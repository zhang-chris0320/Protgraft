#!/usr/bin/env bash
set -euo pipefail

V2="${PROTGRAFT_ROOT:-$(pwd)}"
RAW="$V2/data/raw"
LOG="$RAW/_download_logs"
mkdir -p "$LOG"

dl_bg() {
  local name="$1"
  local url="$2"
  local out="$3"
  if [ -s "$out" ]; then
    echo "[SKIP] $name ($(du -h "$out" | cut -f1))"
    return 0
  fi
  echo "[START] $name -> $out"
  (
    rm -f "${out}.tmp"
    if curl -fsSL --retry 2 --retry-delay 3 --connect-timeout 15 --max-time 600 -o "${out}.tmp" "$url" >"$LOG/${name}.log" 2>&1; then
      mv "${out}.tmp" "$out"
      echo "[DONE] $name ($(du -h "$out" | cut -f1))"
    else
      rc=$?
      rm -f "${out}.tmp"
      echo "[FAIL:$rc] $name ($url)"
    fi
  ) &
}

# Remove partial .tmp from interrupted serial run
rm -f "$RAW"/reactome/*.tmp "$RAW"/external_ppi/*.tmp "$RAW"/go_ec/*.tmp "$V2"/tools/*.tmp

# 1. Small/medium core files in parallel
dl_bg "reactome_rel"      "https://reactome.org/download/current/ReactomePathwaysRelation.txt"               "$RAW/reactome/ReactomePathwaysRelation_current.txt"
dl_bg "reactome_names"    "https://reactome.org/download/current/ReactomePathways.txt"                       "$RAW/reactome/ReactomePathways_current.txt"
dl_bg "huri"              "http://www.interactome-atlas.org/data/HuRI.tsv"                                   "$RAW/external_ppi/HuRI.tsv"
dl_bg "bioplex_293t"      "https://bioplex.hms.harvard.edu/data/BioPlex_293T_Network_10K_Dec_2019.tsv"       "$RAW/external_ppi/BioPlex_3.0_293T.tsv"
dl_bg "bioplex_hct116"    "https://bioplex.hms.harvard.edu/data/BioPlex_HCT116_Network_5.5K_Dec_2019.tsv"    "$RAW/external_ppi/BioPlex_3.0_HCT116.tsv"
dl_bg "goa_human"         "https://ftp.ebi.ac.uk/pub/databases/GO/goa/HUMAN/goa_human.gaf.gz"                "$RAW/go_ec/goa_human.gaf.gz"
dl_bg "mmseqs"            "https://mmseqs.com/latest/mmseqs-linux-avx2.tar.gz"                               "$V2/tools/mmseqs-linux-avx2.tar.gz"

# 2. BioGRID 4.4.216 (2022-12) & 5.0.264 (2026-12) ALL TAB3 + MV-Physical
dl_bg "biogrid_2022_mv"   "https://downloads.thebiogrid.org/Download/BioGRID/Release-Archive/BIOGRID-4.4.216/BIOGRID-MV-Physical-4.4.216.tab3.zip" "$RAW/biogrid/BIOGRID-MV-Physical-4.4.216.tab3.zip"
dl_bg "biogrid_2026_mv"   "https://downloads.thebiogrid.org/Download/BioGRID/Release-Archive/BIOGRID-5.0.264/BIOGRID-MV-Physical-5.0.264.tab3.zip" "$RAW/biogrid/BIOGRID-MV-Physical-5.0.264.tab3.zip"
dl_bg "biogrid_2022_all"  "https://downloads.thebiogrid.org/Download/BioGRID/Release-Archive/BIOGRID-4.4.216/BIOGRID-ALL-4.4.216.tab3.zip"         "$RAW/biogrid/BIOGRID-ALL-4.4.216.tab3.zip"
dl_bg "biogrid_2026_all"  "https://downloads.thebiogrid.org/Download/BioGRID/Release-Archive/BIOGRID-5.0.264/BIOGRID-ALL-5.0.264.tab3.zip"         "$RAW/biogrid/BIOGRID-ALL-5.0.264.tab3.zip"

# 3. ClinVar 2022-12 archive
dl_bg "clinvar_2022"      "https://ftp.ncbi.nlm.nih.gov/pub/clinvar/tab_delimited/archive/2022/variant_summary_2022-12.txt.gz" "$RAW/clinvar/variant_summary_2022-12.txt.gz"

wait
echo "=== All parallel downloads finished ==="

# Extract MMseqs2 if downloaded
if [ -s "$V2/tools/mmseqs-linux-avx2.tar.gz" ] && [ ! -x "$V2/tools/mmseqs/bin/mmseqs" ]; then
  tar -xzf "$V2/tools/mmseqs-linux-avx2.tar.gz" -C "$V2/tools/"
  rm -f "$V2/tools/mmseqs-linux-avx2.tar.gz"
  "$V2/tools/mmseqs/bin/mmseqs" version || true
fi

# Probe Open Targets directory layout for 22.11 and 26.12
echo "=== Open Targets 22.11 output layout ==="
curl -fsSL --max-time 20 https://ftp.ebi.ac.uk/pub/databases/opentargets/platform/22.11/output/etl/parquet/ 2>/dev/null | grep -oE 'href="[^"]*association[^"]*"|href="targets/"|href="diseases/"' | sort -u || true
echo "=== Open Targets 26.12 output layout ==="
curl -fsSL --max-time 20 https://ftp.ebi.ac.uk/pub/databases/opentargets/platform/26.12/output/ 2>/dev/null | grep -oE 'href="[^"]*association[^"]*"|href="target/"|href="disease/"' | sort -u || true

echo "=== File inventory ==="
find "$RAW" -maxdepth 2 -type f -not -path '*/_download_logs/*' -exec ls -lh {} + | sort -k9
