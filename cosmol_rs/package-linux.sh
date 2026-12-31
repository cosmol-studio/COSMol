#!/usr/bin/env bash
# Run from any directory. The optional fourth argument is an emulator for smoke tests.
set -euo pipefail

arch=${1:?expected x86_64 or aarch64}
binary=${2:?expected path to cosmol_rs}
dist=${3:?expected output directory}
runner=("${@:4}")
src=$(cd "$(dirname "$0")" && pwd)
version=$(awk '/^\[workspace.package\]$/ {pkg=1; next} /^\[/ {pkg=0}
  pkg && /^version = "/ {gsub(/"/, "", $3); print $3}' "$src/Cargo.toml")
expected="cosmol $version"
if [[ -z "$version" || "$("${runner[@]}" "$binary" -V)" != "$expected" ]]; then
  echo "Expected $expected from $binary -V" >&2
  exit 1
fi
case "$arch" in
  x86_64) machine='Advanced Micro Devices X86-64' ;;
  aarch64) machine='AArch64' ;;
  *) echo "Unsupported architecture $arch" >&2; exit 2 ;;
esac
export LC_ALL=C
readelf -h "$binary" | grep 'Machine:' | grep -F "$machine"

tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
pkg="$tmp/cosmol"
mkdir -p "$pkg"/{ckpt,config/Joint,examples} "$dist"
install -m755 "$binary" "$pkg/cosmol"
install -m644 "$src/README.md" "$src/../LICENSE" "$pkg/"
install -m644 "$src/config/dock_config.toml" "$pkg/config/"
for config in Joint/Joint_all.toml pose_ranker_v6.toml; do
  sed 's@^checkpoint = "\.\./ckpt/@checkpoint = "ckpt/@' \
    "$src/config/$config" > "$pkg/config/$config"
  grep -q '^checkpoint = "ckpt/' "$pkg/config/$config"
done
install -m644 "$src"/examples/data/6fe5_{protein.pdb,ligand.sdf} "$pkg/examples/"
sed 's@examples/data/@examples/@g' "$src/config/batch_example.csv" > "$pkg/examples/batch_example.csv"
(
  cd "$pkg"
  find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
)

name="cosmol-v$version-linux-$arch.tar.gz"
tar --format=gnu --sort=name --mtime=@0 --owner=0 --group=0 --numeric-owner \
  --mode='u+rwX,go+rX,go-w' -C "$tmp" -cf - cosmol | gzip -n > "$tmp/$name"

# Exercise the actual archive with no repository files or weights in the working directory.
mkdir "$tmp/test"
(
  cd "$tmp/test"
  tar -xzf "$tmp/$name"
  cd cosmol
  test -x ./cosmol
  cmp "$src/../LICENSE" LICENSE
  test -d ckpt
  test -z "$(ls -A ckpt)"
  sha256sum -c SHA256SUMS
  "${runner[@]}" ./cosmol --version | grep -Fx "$expected"
  for cmd in dock screen conformer; do
    "${runner[@]}" ./cosmol "$cmd" --help
  done
  "${runner[@]}" ./cosmol prepare --protein_path examples/6fe5_protein.pdb \
    --ligand_description examples/6fe5_ligand.sdf --output example.csm
  "${runner[@]}" ./cosmol prepare --protein_ligand_csv examples/batch_example.csv --output batch.csm
  test -s example.csm
  test -s batch.csm
)
mv "$tmp/$name" "$dist/$name"
(cd "$dist" && sha256sum "$name" > "$name.sha256")
