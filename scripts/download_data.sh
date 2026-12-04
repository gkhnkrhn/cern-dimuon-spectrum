#!/usr/bin/env bash
# Download the CMS Open Data file used by the analysis (2.1 GB) into data/.
# Source: CERN Open Data Portal, record 12341, doi:10.7483/OPENDATA.CMS.LVG5.QT81 (CC0).
set -euo pipefail
cd "$(dirname "$0")/.."

FILE="data/Run2012BC_DoubleMuParked_Muons.root"
MIN_BYTES=2000000000
URLS=(
  "https://root.cern.ch/files/rootbench/Run2012BC_DoubleMuParked_Muons.root"
  "https://opendata.cern.ch/eos/opendata/cms/derived-data/AOD2NanoAODOutreachTool/Run2012BC_DoubleMuParked_Muons.root"
  "https://opendata.cern.ch/record/12341/files/Run2012BC_DoubleMuParked_Muons.root"
  "https://eospublic.cern.ch//eos/opendata/cms/derived-data/AOD2NanoAODOutreachTool/Run2012BC_DoubleMuParked_Muons.root"
)

mkdir -p data
size() { stat -c %s "$1" 2>/dev/null || echo 0; }
is_root_file() { [ "$(head -c 4 "$1" 2>/dev/null)" = "root" ]; }

if [ "$(size "$FILE")" -ge "$MIN_BYTES" ]; then
  echo "Data already present: $FILE"
  exit 0
fi

for url in "${URLS[@]}"; do
  echo "Downloading (2.1 GB) from: $url"
  for attempt in 1 2 3; do
    if curl -L --fail --retry 5 --retry-delay 5 -C - -o "$FILE.part" "$url"; then
      break
    fi
    # keep a partial download only if it really is the start of a ROOT file
    is_root_file "$FILE.part" || rm -f "$FILE.part"
    echo "  attempt $attempt failed"
  done
  if [ "$(size "$FILE.part")" -ge "$MIN_BYTES" ] && is_root_file "$FILE.part"; then
    mv "$FILE.part" "$FILE"
    echo "Saved $FILE"
    exit 0
  fi
  is_root_file "$FILE.part" || rm -f "$FILE.part"
  echo "  this mirror did not work, trying the next one"
done

echo "ERROR: could not download the data file."
echo "Download it manually from https://opendata.cern.ch/record/12341 and save it as $FILE"
exit 1
