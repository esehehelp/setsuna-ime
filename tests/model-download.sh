#!/usr/bin/env bash
# Offline regression tests of crates/linux/fetch-model.sh: a file:// mirror
# stands in for Hugging Face; no credentials or real HTTP.
# Run: bash tests/model-download.sh
# Generated fixtures/caches are kept under local/model-download-tests-<random>.
set -euo pipefail

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
fetch=$repo/crates/linux/fetch-model.sh
mkdir -p "$repo/local"
root=$(mktemp -d "$repo/local/model-download-tests-XXXXXXXX")
revision=0123456789abcdef0123456789abcdef01234567
mirror=$root/mirror
served=$mirror/example/converter/resolve/$revision
checks=0

pass() {
    checks=$((checks + 1))
    echo "PASS: $1"
}
assert() {
    local message=$1
    shift
    "$@" || { echo "FAIL: $message" >&2; exit 1; }
    pass "$message"
}
# assert_fails <message> <expected error text> <fetch-model.sh args...>
assert_fails() {
    local message=$1 expected=$2 err
    shift 2
    if err=$(run "$@" 2>&1 >/dev/null); then
        echo "FAIL: $message (succeeded)" >&2
        exit 1
    fi
    [[ $err == *"$expected"* ]] || { echo "FAIL: $message: $err" >&2; exit 1; }
    pass "$message"
}
sha() { sha256sum -- "$1" | cut -d' ' -f1; }
size() { wc -c <"$1" | tr -d ' '; }

# new_fixture <proposal path> [schema]: the mirror's files and a catalog
# pinning them, as catalog.json
new_fixture() {
    local proposal=$1 schema=${2:-neo-ime-ctc-nat-export-v1}
    rm -rf "$mirror" "$root/catalog.json"
    mkdir -p "$served/$(dirname "$proposal")"
    printf 'model bytes' >"$served/$proposal"
    printf '00\t<pad>\n' >"$served/vocab.tsv"
    printf '{}' >"$served/config.json"
    jq -n --arg s "$schema" --arg p "$proposal" \
        '{schema: $s, proposal: {precision: "int8", native: {path: $p, precision: "int8"}}, vocab: "vocab.tsv"}' \
        >"$served/model.int8.manifest.json"
    local files=()
    for f in model.int8.manifest.json "$proposal" vocab.tsv config.json; do
        files+=("$(jq -n --arg p "$f" --argjson n "$(size "$served/$f")" --arg h "$(sha "$served/$f")" \
            '{path: $p, size: $n, sha256: $h}')")
    done
    printf '%s\n' "${files[@]}" | jq -s --arg r "$revision" \
        '{schema: "setsuna-model-download-v1", repository: "example/converter", revision: $r,
          variants: {int8: {manifest: "model.int8.manifest.json", files: .}}}' \
        >"$root/catalog.json"
}
run() {
    "$fetch" --catalog "$root/catalog.json" --cache-dir "$root/cache" --base-url "file://$mirror" "$@"
}
edit_catalog() {
    jq "$1" "$root/catalog.json" >"$root/catalog.tmp" && mv "$root/catalog.tmp" "$root/catalog.json"
}
cached=$root/cache/example/converter/$revision

# A fresh download, nested proposal path included.
new_fixture graphs/model.safetensors
out=$(run 2>/dev/null)
assert "prints the manifest path" [ "$out" = "$cached/model.int8.manifest.json" ]
assert "downloads the nested proposal" cmp -s "$served/graphs/model.safetensors" "$cached/graphs/model.safetensors"
assert "downloads the vocab" cmp -s "$served/vocab.tsv" "$cached/vocab.tsv"
assert "downloads every pinned file (config.json, the Hub's download count)" cmp -s "$served/config.json" "$cached/config.json"
assert "leaves no staged file" [ -z "$(find "$root/cache" -name '*.part')" ]

# Offline: verified cache files are reused.
mv "$mirror" "$root/offline"
out=$(run 2>&1 >/dev/null)
assert "reuses the verified cache offline" grep -q 'model cache verified: graphs/model.safetensors' <<<"$out"
mv "$root/offline" "$mirror"

# A damaged cache file is downloaded again.
printf 'damaged!!!' >"$cached/vocab.tsv"
run >/dev/null 2>&1
assert "replaces a damaged cache file" cmp -s "$served/vocab.tsv" "$cached/vocab.tsv"

# A download that does not match its pin is refused and leaves nothing.
rm -rf "$root/cache"
printf 'tampered!!' >"$served/graphs/model.safetensors"
assert_fails "refuses a mismatching download" "size or SHA-256 mismatch: graphs/model.safetensors"
assert "keeps no mismatching file" [ ! -e "$cached/graphs/model.safetensors" ]
assert "keeps no staged file after a mismatch" [ -z "$(find "$root/cache" -name '*.part')" ]

# The whole set is checked before any payload is downloaded.
new_fixture graphs/model.safetensors
rm -rf "$root/cache"
edit_catalog '.variants.int8.files |= map(select(.path != "vocab.tsv"))'
assert_fails "refuses an unpinned artifact" "unpinned file: vocab.tsv"
assert "downloads no payload before the check" [ ! -e "$cached/graphs/model.safetensors" ]

# The manifest's schema and precision.
new_fixture model.safetensors other-schema-v1
assert_fails "refuses another schema" "unsupported schema or precision"

# Catalog checks.
new_fixture model.safetensors
edit_catalog '.revision = "main"'
assert_fails "refuses an unpinned revision" "invalid model catalog"
new_fixture model.safetensors
edit_catalog '.variants.int8.files[1].path = "../model.safetensors"'
assert_fails "refuses a path leaving the artifact" "invalid artifact path: ../model.safetensors"
new_fixture model.safetensors
edit_catalog '.variants.int8.files[1].sha256 = "abc"'
assert_fails "refuses a malformed SHA-256" "invalid or duplicate file specification"
new_fixture model.safetensors
edit_catalog '.variants.int8.files += [.variants.int8.files[1]]'
assert_fails "refuses a duplicate file" "invalid or duplicate file specification"
new_fixture model.safetensors
edit_catalog 'del(.variants.int8)'
assert_fails "refuses a catalog without the int8 model" "no int8 variant"
new_fixture model.safetensors
assert_fails "takes no precision" "unknown argument: --precision" --precision int8

# Another model the catalog pins under `models`, by its name (--model): its
# own repository, revision and variants; the catalog's own by its name.
new_fixture graphs/model.safetensors
mkdir -p "$mirror/example/other/resolve"
cp -r "$served" "$mirror/example/other/resolve/"
edit_catalog '.name = "Main-v1" | .models = {"Other-v1": {repository: "example/other", revision, variants}}
    | .repository = "example/main"'
out=$(run --model Other-v1 2>/dev/null)
assert "--model prints the other model's manifest" [ "$out" = "$root/cache/example/other/$revision/model.int8.manifest.json" ]
assert "--model downloads from its repository" cmp -s "$served/graphs/model.safetensors" "$root/cache/example/other/$revision/graphs/model.safetensors"
assert "--model downloads nothing of the catalog's own" [ ! -e "$root/cache/example/main" ]
assert_fails "the catalog's own model by its name" "download failed" --model Main-v1
assert_fails "refuses an unknown model" "has no model Nope-v1" --model Nope-v1
assert_fails "refuses a model name leaving the catalog" "has no model" --model 'Other-v1"]'

echo "all $checks checks passed ($root)"
