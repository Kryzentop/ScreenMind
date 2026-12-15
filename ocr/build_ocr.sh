#!/usr/bin/env zsh
set -euo pipefail

SCRIPT_DIR="${0:A:h}"
SRC="$SCRIPT_DIR/vision_ocr.swift"
OUT="$SCRIPT_DIR/vision-ocr"

if ! command -v swiftc >/dev/null 2>&1; then
  echo "Error: swiftc not found. Install Xcode Command Line Tools with: xcode-select --install" >&2
  exit 1
fi

echo "Compiling Apple Vision OCR helper..."
swiftc -O \
  -framework Foundation \
  -framework ImageIO \
  -framework Vision \
  "$SRC" \
  -o "$OUT"

chmod +x "$OUT"
echo "Built: $OUT"
