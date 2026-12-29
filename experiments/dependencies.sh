set -euo pipefail
cd "${KAIRO_SCRATCH:?}"
apt=$PWD/apt
out=${KAIRO_OUTPUT_DIR:?}
mkdir -p "$apt/state/lists/partial" "$apt/cache/archives/partial"
export TMPDIR=$(mktemp -d /tmp/apt.XXXXXX)
opts=(-o "Dir::State=$apt/state" -o Dir::State::status=/var/lib/dpkg/status
      -o "Dir::Cache=$apt/cache" -o "Dir::Log=$apt" -o Debug::NoLocking=1
      -o "APT::Sandbox::User=$(id -un)")
case "$1" in
    windows)
        packages=(gcc-mingw-w64-x86-64-posix wine64 xvfb x11-xkb-utils xkb-data fonts-dejavu-core)
        ;;
    settings)
        packages=(libgtk-3-dev libwebkit2gtk-4.1-dev sway fonts-noto-cjk fonts-dejavu-core
                  dbus-daemon dbus libglib2.0-bin libglib2.0-dev-bin gsettings-desktop-schemas
                  libgdk-pixbuf2.0-bin xkb-data)
        ;;
    *) exit 2 ;;
esac
apt-get "${opts[@]}" -qq update --error-on=any
apt-get "${opts[@]}" -qq install -y --no-install-recommends --download-only "${packages[@]}"
mv "$apt"/cache/archives/*.deb "$out/"
if [[ $1 == windows ]]; then
    curl -fsSL --retry 3 https://dl.winehq.org/wine-builds/winehq.key -o "$apt/winehq.asc"
    echo "deb [arch=amd64 signed-by=$apt/winehq.asc] https://dl.winehq.org/wine-builds/debian/ trixie main" > "$apt/repos.list"
    opts+=(-o "Dir::Etc::sourcelist=$apt/repos.list" -o Dir::Etc::sourceparts=-)
    apt-get "${opts[@]}" -qq update --error-on=any
    cd "$out"
    apt-get "${opts[@]}" download wine-stable=11.0.0.0~trixie-1 wine-stable-amd64=11.0.0.0~trixie-1
fi
(cd "$out" && sha256sum *.deb > SHA256SUMS && wc -l SHA256SUMS)
