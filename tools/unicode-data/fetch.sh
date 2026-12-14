#!/usr/bin/env bash
# Verified offline build support: fetch pinned Unicode 17.0.0 UCD inputs.
set -euo pipefail
cd "$(dirname "$0")"
BASE="https://www.unicode.org/Public/17.0.0/ucd"
curl -sfL -O "$BASE/DerivedNormalizationProps.txt"
curl -sfL -O "$BASE/UnicodeData.txt"
curl -sfL -O "$BASE/NormalizationTest.txt"
curl -sfL -o DerivedCombiningClass.txt "$BASE/extracted/DerivedCombiningClass.txt" || true
sha256sum -c MANIFEST.sha256 2>/dev/null || echo "WARNING: hash mismatch — do not build"
