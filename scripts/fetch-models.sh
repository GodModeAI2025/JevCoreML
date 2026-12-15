#!/usr/bin/env bash
# Lädt die fertigen Pakete mit Lizenzhinweisen und prüft vor der Installation SHA-256.
#
#   scripts/fetch-models.sh          laya, drei Checkpoints, rund 2,2 GB
#   scripts/fetch-models.sh kev      kev, ein Paket für alle Längen, rund 1,1 GB
#   scripts/fetch-models.sh alle     beides
#
# JEV_REPO, JEV_RELEASE und JEV_BASE_URL wählen die Quelle, JEV_WANT die Paketnamen.
set -euo pipefail
set -f
cd "$(dirname "$0")/.."

REPO="${JEV_REPO:-GodModeAI2025/JevCoreML}"
RELEASE="${JEV_RELEASE:-models-v3}"
BASE="${JEV_BASE_URL:-https://github.com/$REPO/releases/download/$RELEASE}"
LAYA="Laya-EN-L512-K512-fp16 Laya-ML-L1024-K1024-fp16 Laya-TD-L1024-K1024-fp16"
KEV="JevCoreML"
LEGACY="Kev06B-Q4-fp16 Kev06B-L256-Q4-fp16 Kev06B-L1024-Q4K96-fp16"
if [[ "$RELEASE" == models-v1 ]]; then KEV="$LEGACY"; fi
case "${1:-laya}" in
  laya) WANT="$LAYA" ;;
  kev) WANT="$KEV" ;;
  alle|all) WANT="$LAYA $KEV" ;;
  *) echo "Aufruf: $0 [laya|kev|alle]" >&2; exit 2 ;;
esac
WANT="${JEV_WANT:-$WANT}"
source scripts/model-licenses.sh
files=(tokenizers.zip)
for m in $WANT; do
  [[ "$m" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || { echo "Ungültiger Paketname." >&2; exit 2; }
  [[ " ${files[*]} " != *" $m.mlpackage.zip "* ]] || { echo "Paket doppelt: $m" >&2; exit 2; }
  files+=("$m.mlpackage.zip")
done
[[ ${#files[@]} -gt 1 ]] || exit 2

mkdir -p Models .downloads
stage=$(mktemp -d .downloads/jev.XXXXXXXX)
trap 'rm -rf "$stage"' EXIT
mkdir "$stage/ready"
fetch() { curl -fL --retry 3 --progress-bar -o "$stage/$1" "$BASE/$1"; }
fetch SHA256SUMS
for file in "${files[@]}"; do
  hash=$(awk -v name="$file" '$2 == name {print $1}' "$stage/SHA256SUMS")
  [[ "$hash" =~ ^[0-9a-fA-F]{64}$ ]] || { echo "Keine eindeutige Prüfsumme für $file." >&2; exit 1; }
  echo "lade $file"
  fetch "$file"
  echo "$hash  $stage/$file" | shasum -a 256 -c -
  if [[ "$RELEASE" != models-v1 && "$RELEASE" != models-v2 ]]; then
    # Jedes ZIP muss alle Hinweise enthalten, auch wenn ein anderes dieselben mitbringt.
    unzip -Z1 "$stage/$file" > "$stage/contents"
    for path in "${licenses[@]}"; do
      grep -Fxq "$docs/$path" "$stage/contents" ||
        { echo "$file enthält keinen Lizenzhinweis $path." >&2; exit 1; }
    done
  fi
  ditto -x -k "$stage/$file" "$stage/ready"
  rm -f "$stage/$file"
done

# Erst nach erfolgreicher Prüfung aller Downloads die ausgewählten Pakete austauschen.
items=(tokenizer.json laya-tokenizer-english.json laya-tokenizer-multilingual.json)
for name in "${items[@]}"; do [[ -s "$stage/ready/$name" ]] || { echo "$name fehlt." >&2; exit 1; }; done
for m in $WANT; do
  [[ -s "$stage/ready/$m.mlpackage/Manifest.json" ]] || { echo "Modell $m fehlt." >&2; exit 1; }
  items+=("$m.mlpackage")
done
if [[ "$RELEASE" != models-v1 && "$RELEASE" != models-v2 ]]; then
  for path in "${licenses[@]}"; do
    [[ -s "$stage/ready/$docs/$path" ]] || { echo "Lizenzhinweis fehlt: $path" >&2; exit 1; }
  done
  items+=("$docs")
else
  echo "Archivversion ohne mitgelieferte Hinweise. Bitte NOTICE und LICENSES/ im aktuellen Repository beachten."
fi
mkdir "$stage/old"
for item in "${items[@]}"; do
  if [[ -e "Models/$item" || -L "Models/$item" ]]; then mv "Models/$item" "$stage/old/"; fi
  if ! mv "$stage/ready/$item" Models/; then
    if [[ -e "$stage/old/$item" ]]; then mv "$stage/old/$item" Models/; fi
    exit 1
  fi
done
echo "Fertig. Die ausgewählten Pakete liegen in Models/."
