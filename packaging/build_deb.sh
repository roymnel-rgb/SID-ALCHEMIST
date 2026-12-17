#!/bin/sh
# Build dist/sid-alchemist_<version>_amd64.deb. Run on Ubuntu 24.04 (Zorin OS 18) x86-64.
set -e
cd "$(dirname "$0")/.."
VERSION=$(sed -n 's/^__version__ = "\(.*\)"/\1/p' sidalchemist/__init__.py)
./scripts/build_native.sh
STAGE=$(mktemp -d)
trap 'rm -rf "$STAGE"' EXIT
APP=$STAGE/opt/sid-alchemist
mkdir -p "$APP/app" "$STAGE/DEBIAN" "$STAGE/usr/bin" "$STAGE/usr/share/applications" \
    "$STAGE/usr/share/icons/hicolor/scalable/apps" "$STAGE/usr/share/mime/packages" \
    "$STAGE/usr/share/doc/sid-alchemist"
cp -r sidalchemist "$APP/app/"
find "$APP/app" -name __pycache__ -type d -prune -exec rm -rf {} +
cp requirements.txt requirements-ai.txt requirements-best.txt requirements-nodeps.txt "$APP/"
cp packaging/sid-alchemist-setup "$STAGE/usr/bin/"
sed 's/MODULE/sidalchemist.gui.main/' packaging/launcher > "$STAGE/usr/bin/sid-alchemist"
sed 's/MODULE/sidalchemist.cli/' packaging/launcher > "$STAGE/usr/bin/sid-alchemist-cli"
cp packaging/sid-alchemist.desktop "$STAGE/usr/share/applications/"
cp packaging/sid-alchemist.svg "$STAGE/usr/share/icons/hicolor/scalable/apps/"
cp packaging/mime.xml "$STAGE/usr/share/mime/packages/sid-alchemist.xml"
cp LICENSE THIRD_PARTY.md "$STAGE/usr/share/doc/sid-alchemist/"
cp third_party/libresidfp/COPYING "$STAGE/usr/share/doc/sid-alchemist/COPYING.libresidfp"
# The GPL requires the engine source to accompany the binary.
tar czf "$STAGE/usr/share/doc/sid-alchemist/libresidfp-source.tar.gz" third_party/libresidfp sidalchemist/native/sidshim.cpp scripts/build_native.sh
cp packaging/postinst packaging/prerm "$STAGE/DEBIAN/"
cat > "$STAGE/DEBIAN/control" <<EOF
Package: sid-alchemist
Version: $VERSION
Section: sound
Priority: optional
Architecture: amd64
Maintainer: roymnel-rgb <roymnel-rgb@users.noreply.github.com>
Depends: python3.12, python3.12-venv, ffmpeg, libc6 (>= 2.38), libstdc++6, libgl1, libegl1, libfontconfig1, libdbus-1-3, libxkbcommon0, libxkbcommon-x11-0, libxcb-cursor0, libxcb-icccm4, libxcb-image0, libxcb-keysyms1, libxcb-render-util0, libxcb-shape0, libxcb-xinerama0, libpulse0
Installed-Size: $(du -sk "$STAGE" | cut -f1)
Description: Turn music into Commodore 64 SID arrangements
 Separates, analyses and transcribes a song, arranges it for one to eight
 emulated MOS 6581/8580 chips and exports MP3, WAV, FLAC or MIDI.
 Python components are downloaded during installation.
EOF
chmod 755 "$STAGE" "$STAGE/DEBIAN/postinst" "$STAGE/DEBIAN/prerm" "$STAGE"/usr/bin/*
chmod -R u=rwX,go=rX "$STAGE/opt" "$STAGE/usr/share"
mkdir -p dist
dpkg-deb --root-owner-group --build "$STAGE" "dist/sid-alchemist_${VERSION}_amd64.deb"
