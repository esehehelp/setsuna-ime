set -euo pipefail
out=${KAIRO_OUTPUT_DIR:?}
export HOME=${KAIRO_SCRATCH:?}/home
mkdir -p "$HOME"
repo=$KAIRO_SCRATCH/repo
git init -q "$repo"
git -C "$repo" fetch --no-tags --depth=1 https://github.com/esehehelp/setsuna-ime.git $(cut -d' ' -f2 experiments/revisions)
while read -r label revision; do
    git -C "$repo" log -1 --format='%H %T %s' "$revision"
    git -C "$repo" archive "$revision" > "$out/$label.tar"
    test "$(git get-tar-commit-id < "$out/$label.tar")" = "$revision"
done < experiments/revisions
cp experiments/revisions "$out/"
(cd "$out" && sha256sum *.tar | tee SHA256SUMS)
