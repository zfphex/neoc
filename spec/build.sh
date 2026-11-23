#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

echo "Building HTML web specification -> spec/public/"
typst compile --root . _site.typ public --format bundle --features bundle,html

echo "Building PDF specification -> spec/neolang_spec.pdf"
typst compile main.typ neolang_spec.pdf

echo "Done."
