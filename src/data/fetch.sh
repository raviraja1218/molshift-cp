#!/usr/bin/env bash
# Phase 2.1 - download one raw file into the central store and record provenance.
# usage: fetch.sh <dataset> <url> <licence> [filename]
set -euo pipefail

DATASET="$1"; URL="$2"; LICENCE="$3"
FNAME="${4:-$(basename "$URL")}"

PROJ="$HOME/projects/molshift-cp"
STORE="$HOME/Research/Datasets/MolShiftCP"
DEST="$STORE/$DATASET"
PROV="$PROJ/artifacts/interim/provenance.csv"
SUMS="$STORE/CHECKSUMS.sha256"

mkdir -p "$DEST"
if [ ! -f "$PROV" ]; then
  echo "dataset,filename,url,retrieved_utc,licence,bytes,sha256" > "$PROV"
fi

echo "[fetch] $DATASET <- $URL"
wget -c -O "$DEST/$FNAME" "$URL"

TS=$(date -u +%Y-%m-%dT%H:%M:%SZ)
BYTES=$(stat -c %s "$DEST/$FNAME")
HASH=$(sha256sum "$DEST/$FNAME" | awk '{print $1}')

echo "$DATASET,$FNAME,$URL,$TS,$LICENCE,$BYTES,$HASH" >> "$PROV"
echo "$HASH  $DATASET/$FNAME" >> "$SUMS"

echo "[fetch] recorded: $FNAME  $BYTES bytes  ${HASH:0:16}..."
