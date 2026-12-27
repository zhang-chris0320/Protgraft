#!/usr/bin/env bash
# Download the remaining 2 temporal-split datasets (run when network to BioGRID/EBI is fast,
# or download on Mac with proxy and scp to ${PROTGRAFT_ROOT:-$(pwd)}/data/raw/).
set -euo pipefail

V2="${PROTGRAFT_ROOT:-$(pwd)}"
RAW="$V2/data/raw"

echo "=== [1] BioGRID 4.4.216 MV-Physical (2022-12 snapshot, ~20 MB) ==="
if [ ! -s "$RAW/biogrid/BIOGRID-MV-Physical-4.4.216.tab3.zip" ]; then
  curl -fL -C - --retry 5 --retry-delay 5 \
    -o "$RAW/biogrid/BIOGRID-MV-Physical-4.4.216.tab3.zip.part" \
    "https://downloads.thebiogrid.org/Download/BioGRID/Release-Archive/BIOGRID-4.4.216/BIOGRID-MV-Physical-4.4.216.tab3.zip" \
    && mv "$RAW/biogrid/BIOGRID-MV-Physical-4.4.216.tab3.zip.part" "$RAW/biogrid/BIOGRID-MV-Physical-4.4.216.tab3.zip"
fi

echo "=== [2] Open Targets 22.11 direct associations + targets + diseases ==="
mkdir -p "$RAW/opentargets/22.11" "$RAW/opentargets/26.12"
for sub in associationByOverallDirect associationByDatasourceDirect targets diseases; do
  wget -q --show-progress -c -r -np -nH --cut-dirs=8 -R "index.html*" \
    -P "$RAW/opentargets/22.11/$sub" \
    "https://ftp.ebi.ac.uk/pub/databases/opentargets/platform/22.11/output/etl/parquet/$sub/"
done

echo "=== [3] Open Targets 26.12 direct associations + targets + diseases ==="
for sub in association_overall_direct association_by_datasource_direct target disease; do
  wget -q --show-progress -c -r -np -nH --cut-dirs=6 -R "index.html*" \
    -P "$RAW/opentargets/26.12/$sub" \
    "https://ftp.ebi.ac.uk/pub/databases/opentargets/platform/26.12/output/$sub/"
done

echo "=== [4] Re-run 01_build_kg.py to incorporate BioGRID 2022 & Open Targets ==="
echo "Done! Now run: ${PYTHON:-python} $V2/scripts/00_data/01_build_kg.py --root $V2"
