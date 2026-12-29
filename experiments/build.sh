set -euo pipefail
src=$PWD/experiments
out=${KAIRO_OUTPUT_DIR:?}
inputs=${KAIRO_INPUT_SOURCES:?}
cd "${KAIRO_SCRATCH:?}"
export HOME=$PWD/home CARGO_HOME=$PWD/cargo RUSTUP_HOME=$PWD/rustup
export XDG_CACHE_HOME=$PWD/cache XDG_DATA_HOME=$PWD/data XDG_CONFIG_HOME=$PWD/config
export CARGO_BUILD_JOBS=2 RUST_TEST_THREADS=2 CARGO_PROFILE_TEST_DEBUG=0 CARGO_PROFILE_DEV_DEBUG=0
export PATH=$CARGO_HOME/bin:$PATH
mkdir -p "$HOME" "$XDG_CACHE_HOME" "$XDG_DATA_HOME" "$XDG_CONFIG_HOME" repo
cmp "$inputs/revisions" "$src/revisions"
revision=$(awk -v name="$1" '$1 == name {print $2}' "$src/revisions")
test -n "$revision"
test "$(git get-tar-commit-id < "$inputs/$1.tar")" = "$revision"
echo "$revision" | tee "$out/revision"
tar xf "$inputs/$1.tar" -C repo
cd repo
curl -fsSL --retry 3 https://sh.rustup.rs | sh -s -- -y --no-modify-path --profile minimal --default-toolchain 1.101.0
rustc -Vv | tee "$out/compiler"
case "$2" in
    build)
        cp "$src/replay.rs" crates/ime-core/examples/replay.rs
        cargo build --locked --release -p setsuna-engine --bin setsuna-engine
        cargo build --locked --release -p setsuna-core --example replay
        cp target/release/{setsuna-engine,examples/replay} "$out/"
        (cd "$out" && sha256sum setsuna-engine replay | tee SHA256SUMS)
        ;;
    test|frontends)
        TMPDIR=$(mktemp -d /tmp/setsuna-tests.XXXXXX)
        export TMPDIR
        python3 -I - <<'PY'
from pathlib import Path
import os, stat
for key in ('KAIRO_SCRATCH', 'TMPDIR'):
    file = Path(os.environ[key]) / 'permission-probe'
    file.touch()
    try:
        file.chmod(0o444)
        mode = stat.S_IMODE(file.stat().st_mode)
        print(key, 'mode after chmod 0444:', oct(mode))
        if key == 'TMPDIR' and mode != 0o444:
            raise RuntimeError('the tests require POSIX mode bits')
        file.chmod(0o600)
    except OSError as error:
        if key == 'TMPDIR':
            raise
        print(key, error)
    finally:
        file.unlink()
PY
        if [[ $2 == frontends ]]; then
            suite=(--no-default-features -p setsuna-android -p setsuna-linux -p setsuna-settings --lib)
        else
            suite=(-p setsuna-analyzer -p vibrato-packed -p setsuna-core -p setsuna-engine -p setsuna-bench --lib --bins --tests)
        fi
        cargo test --locked --no-fail-fast "${suite[@]}" 2>&1 | tee "$out/tests.log"
        ;;
    f11)
        cp "$src/f11.rs" crates/ime-core/examples/
        cargo build --locked --release -p setsuna-core --example f11
        cp target/release/examples/f11 "$out/"
        ;;
    wine|settings)
        source "$src/desktop.sh"
        ;;
    windows)
        rustup target add x86_64-pc-windows-gnu
        root=${KAIRO_INPUT_LIBS:?}/sys
        export PATH="$root/usr/bin:$PATH" LD_LIBRARY_PATH="$root/usr/lib/x86_64-linux-gnu:$root/lib/x86_64-linux-gnu"
        export CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER="$root/usr/bin/x86_64-w64-mingw32-gcc-posix"
        export CC_x86_64_pc_windows_gnu=$CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER
        cargo check --locked --target x86_64-pc-windows-gnu -p setsuna-tsf -p setsuna-engine --all-targets 2>&1 | tee "$out/check.log"
        cargo test --locked --target x86_64-pc-windows-gnu -p setsuna-tsf --lib --no-run --message-format=json > "$out/binaries.jsonl"
        python3 -I - "$out" <<'PY'
import json, pathlib, shutil, sys
out = pathlib.Path(sys.argv[1])
rows = map(json.loads, (out / 'binaries.jsonl').read_text().splitlines())
exe, = [r['executable'] for r in rows if r.get('executable') and r['profile']['test']]
shutil.copyfile(exe, out / 'tests.exe')
PY
        ;;
    *) exit 2 ;;
esac
