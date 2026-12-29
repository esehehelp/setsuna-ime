set -euo pipefail
root=$KAIRO_SCRATCH/sys
lib=$root/usr/lib/x86_64-linux-gnu
mkdir -p "$root"
(cd "${KAIRO_INPUT_PACKAGES:?}" && sha256sum -c --quiet SHA256SUMS)
for deb in "$KAIRO_INPUT_PACKAGES"/*.deb; do
    dpkg-deb -x "$deb" "$root"
done
export PATH=$root/usr/bin:$PATH LD_LIBRARY_PATH=$lib:$root/lib/x86_64-linux-gnu
export XDG_DATA_DIRS=$root/usr/share:/usr/share XDG_RUNTIME_DIR=$KAIRO_SCRATCH/run
mkdir -m 700 "$XDG_RUNTIME_DIR"
export TMPDIR=$(mktemp -d /tmp/desktop.XXXXXX)
case "$2" in
    wine)
        rustup target add x86_64-pc-windows-gnu
        export CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER=$root/usr/bin/x86_64-w64-mingw32-gcc-posix
        export CC_x86_64_pc_windows_gnu=$CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER
        mkdir -p crates/tsf/examples
        cp "$src/caret.rs" crates/tsf/examples/
        sed -n '/^pub(crate) fn focused_without_a_document/,/^fn kind_of/{ /^fn kind_of/!p; }' \
            crates/tsf/src/tsf/edit_control.rs > crates/tsf/caret_impl.rs
        cargo build --target x86_64-pc-windows-gnu --locked -p setsuna-tsf --example caret
        cp target/x86_64-pc-windows-gnu/debug/examples/caret.exe mintty.exe
        cp mintty.exe control.exe
        cp "$KAIRO_INPUT_WINDOWS/tests.exe" .
        export WINEPREFIX=$TMPDIR/wine WINEDEBUG=err+all WINEDLLOVERRIDES='mscoree,mshtml=' DISPLAY=:51
        export WINELOADER=$root/opt/wine-stable/bin/wine
        export PATH=${WINELOADER%/*}:$PATH
        mkdir -p /tmp/.X11-unix
        ln -s "$root/usr/bin" /tmp/xkb
        python3 -I - "$root/usr/bin/Xvfb" <<'PY'
from pathlib import Path
import sys
Path('/tmp/Xvfb').write_bytes(Path(sys.argv[1]).read_bytes().replace(b'/usr/bin', b'/tmp/xkb'))
PY
        chmod +x /tmp/Xvfb
        /tmp/Xvfb "$DISPLAY" -screen 0 1024x768x24 -nolisten tcp -xkbdir "$root/usr/share/X11/xkb" > "$out/x11.log" 2>&1 &
        server=$!
        sleep 2
        kill -0 "$server"
        "$WINELOADER" --version
        timeout 90 "$WINELOADER" ./control.exe no 2>&1 | tee "$out/control.log"
        timeout 90 "$WINELOADER" ./mintty.exe yes 2>&1 | tee "$out/mintty.log"
        timeout 90 "$WINELOADER" ./tests.exe --skip tsf::store_tests --test-threads=1 2>&1 | tee "$out/tests.log"
        grep -q 'PASS named=false' "$out/control.log"
        grep -q 'PASS named=true' "$out/mintty.log"
        grep -q 'test result: ok. 40 passed' "$out/tests.log"
        ;;
    settings)
        export WLR_BACKENDS=headless WLR_RENDERER=pixman WLR_LIBINPUT_NO_DEVICES=1 WLR_HEADLESS_OUTPUTS=1
        export XDG_SESSION_TYPE=wayland GDK_BACKEND=wayland GTK_USE_PORTAL=0 GSETTINGS_BACKEND=memory
        export XKB_CONFIG_ROOT=$root/usr/share/X11/xkb GSETTINGS_SCHEMA_DIR=$root/usr/share/glib-2.0/schemas
        export GDK_PIXBUF_MODULEDIR=$lib/gdk-pixbuf-2.0/2.10.0/loaders GDK_PIXBUF_MODULE_FILE=$PWD/loaders.cache
        export GTK_PATH=$lib/gtk-3.0 FONTCONFIG_FILE=$PWD/fonts.conf WEBKIT_EXEC_PATH=$lib/webkit2gtk-4.1
        export GIO_MODULE_DIR=$lib/gio/modules LIBGL_DRIVERS_PATH=$lib/dri NO_AT_BRIDGE=1
        export __EGL_VENDOR_LIBRARY_DIRS=$root/usr/share/glvnd/egl_vendor.d LD_LIBRARY_PATH=$lib/libproxy:$LD_LIBRARY_PATH
        export LIBRARY_PATH=$lib PKG_CONFIG_SYSROOT_DIR=$root PKG_CONFIG_PATH=$lib/pkgconfig:$root/usr/share/pkgconfig
        printf '<fontconfig><dir>%s/usr/share/fonts</dir><cachedir>%s/fontconfig</cachedir></fontconfig>\n' "$root" "$XDG_CACHE_HOME" > fonts.conf
        glib-compile-schemas "$GSETTINGS_SCHEMA_DIR"
        python3 -I - <<'PY'
from pathlib import Path
import os
src = Path(os.environ['WEBKIT_EXEC_PATH'])
old = '/usr/lib/x86_64-linux-gnu/webkit2gtk-4.1'
path = (os.environ['KAIRO_SCRATCH'] + '/').ljust(len(old), 'w')
assert len(path) == len(old)
Path(path).symlink_to(src, target_is_directory=True)
lib, = src.parent.glob('libwebkit2gtk-4.1.so.0.*')
original = lib.read_bytes()
assert old.encode() in original
lib.write_bytes(original.replace(old.encode(), path.encode()))
PY
        cat > bus.conf <<XML
<busconfig><type>session</type><listen>unix:path=$XDG_RUNTIME_DIR/bus</listen><auth>EXTERNAL</auth><policy context="default"><allow send_destination="*"/><allow receive_sender="*"/><allow own="*"/></policy></busconfig>
XML
        export DBUS_SESSION_BUS_ADDRESS=unix:path=$XDG_RUNTIME_DIR/bus
        dbus-daemon --config-file="$PWD/bus.conf" --nofork > "$out/dbus.log" 2>&1 &
        sleep 1
        printf 'output * mode 1280x960\ndefault_border none\n' > sway.conf
        sway -c "$PWD/sway.conf" -d > "$out/sway.log" 2>&1 &
        server=$!
        sleep 2
        kill -0 "$server" || { tail -20 "$out/sway.log"; exit 1; }
        sockets=("$XDG_RUNTIME_DIR"/wayland-?)
        export WAYLAND_DISPLAY=${sockets[0]##*/}
        page=crates/settings/web/index.html
        cp "$page" fixed.html
        tar xOf "$inputs/release.tar" "$page" > "$page"
        if cargo test --locked -p setsuna-settings --bin setsuna-settings inline_settings -- --ignored --nocapture > "$out/red.log" 2>&1; then
            echo 'release page unexpectedly passed'; exit 1
        fi
        tail -22 "$out/red.log"
        grep -q 'no init message from the page' "$out/red.log"
        mv fixed.html "$page"
        touch "$page"
        cargo test --locked -p setsuna-settings -- --include-ignored 2>&1 | tee "$out/green.log"
        grep -q 'inline_settings_page_sends_init_over_webkitgtk_ipc ... ok' "$out/green.log"
        ;;
    *) exit 2 ;;
esac
