#!/usr/bin/env bash
# Packt die Modelle und Tokenizer für ein Release. Jedes ZIP ist einzeln weitergebbar.
set -euo pipefail
set -f
cd "$(dirname "$0")/.."
MODELS="${MODELS:-Laya-EN-L512-K512-fp16 Laya-ML-L1024-K1024-fp16 Laya-TD-L1024-K1024-fp16 JevCoreML}"
OUT="${OUT:-dist}"
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"
stage=$(mktemp -d "$OUT/.jev-pack.XXXXXXXX")
trap 'rm -rf "$stage"' EXIT

# Nur die geprüften Texte mitliefern. Keine privaten oder versteckten Dateien übernehmen.
source scripts/model-licenses.sh
mkdir -p "$stage/$docs/LICENSES/Gemma"
for path in "${licenses[@]}"; do
  [[ -f "$path" && -s "$path" && ! -L "$path" ]] || { echo "Lizenzdatei fehlt oder ist leer: $path" >&2; exit 1; }
  cp "$path" "$stage/$docs/$path"
done

# Die LICENSES/README.md dokumentiert genau diese Tokenizer. Bei neuen Dateien
# müssen auch die Herkunft und die Nutzungsbedingungen erneut geprüft werden.
tokenizers=(tokenizer.json laya-tokenizer-english.json laya-tokenizer-multilingual.json)
for name in "${tokenizers[@]}"; do
  [[ -f "Models/$name" && ! -L "Models/$name" ]] || { echo "Tokenizer fehlt: $name" >&2; exit 1; }
  hash=$(shasum -a 256 "Models/$name" | awk '{print $1}')
  grep -F "\`$name\`" LICENSES/README.md | grep -F "\`$hash\`" >/dev/null ||
    { echo "Herkunft und Lizenz für $name erneut prüfen." >&2; exit 1; }
done

archives=()
for m in $MODELS; do
  [[ ! -e "$stage/$m.mlpackage.zip" ]] || { echo "Paket doppelt: $m" >&2; exit 2; }
  [[ "$m" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ && -f "Models/$m.mlpackage/Manifest.json" ]] ||
    { echo "Ungültiges oder fehlendes Modell: $m" >&2; exit 1; }
  echo "packe $m"
  ditto -c -k --norsrc --keepParent "Models/$m.mlpackage" "$stage/$m.mlpackage.zip"
  archives+=("$m.mlpackage.zip")
done
[[ ${#archives[@]} -gt 0 ]] || exit 1
(cd Models && zip -q -X "$stage/tokenizers.zip" "${tokenizers[@]}")
archives+=(tokenizers.zip)
(
  cd "$stage"
  for archive in "${archives[@]}"; do
    zip -q -X -r "$archive" "$docs"
  done
  shasum -a 256 "${archives[@]}" > SHA256SUMS
  mv "${archives[@]}" SHA256SUMS "$OUT/"
)
echo "Fertig. Prüfsummen in $OUT/SHA256SUMS."
