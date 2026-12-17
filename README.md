# SID Alchemist

A Linux desktop studio that turns a song into a Commodore 64 SID arrangement, played on
cycle-exact emulated MOS 6581 / 8580 chips (libresidfp), and exports MP3, WAV, FLAC or MIDI.
All processing is local. No paid APIs or subscriptions.

**Status: 0.4.0, early.** See [DEVELOPMENT_STATUS.md](DEVELOPMENT_STATUS.md) for what is verified.

## Install (Zorin OS 18 / Ubuntu 24.04, x86-64)

    ./packaging/build_deb.sh                 # needs: sudo apt install build-essential
    sudo apt install ./dist/sid-alchemist_0.4.0_amd64.deb

Full details and troubleshooting: [docs/INSTALL.md](docs/INSTALL.md).

## Use

Start **SID Alchemist** from the app menu, drop a song on the window, wait, press **Play**,
then **Export**. Command line:

    sid-alchemist-cli song.mp3 -o "song (SID).mp3" --mode quad --preset "Italo Disco"
    sid-alchemist-cli ~/Music/album --batch ~/Music/sid

Modes: `c64` (3 voices), `dual` (6), `quad` (12), `extended` (24).

## Sources and permissions

Local files, folders and MIDI; YouTube, YouTube Music, SoundCloud and Bandcamp (through
yt-dlp, after you confirm you may download); Internet Archive; Spotify track links, which are
**identified and matched to your own files only**. Nothing bypasses DRM. You are responsible
for having the right to use what you convert.

## Development

    python3.12 -m venv .venv && . .venv/bin/activate
    pip install -r requirements.txt -r requirements-dev.txt
    pip install --no-deps -r requirements-nodeps.txt
    pip install -r requirements-ai.txt       # optional: AI separation
    ./scripts/build_native.sh
    pytest && python -m sidalchemist.gui.main

Architecture: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Licence: GPL-3.0-or-later
([LICENSE](LICENSE), [THIRD_PARTY.md](THIRD_PARTY.md)).
