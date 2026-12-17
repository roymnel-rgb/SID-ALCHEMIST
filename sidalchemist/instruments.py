"""SID instrument definitions and genre presets."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace

TRI, SAW, PULSE, NOISE = 0x10, 0x20, 0x40, 0x80
WAVEFORMS = {"triangle": TRI, "sawtooth": SAW, "pulse": PULSE, "noise": NOISE,
             # Combined waveforms exist on real chips; they are audible mainly on the 8580.
             "pulse+triangle": PULSE | TRI, "pulse+sawtooth": PULSE | SAW}


@dataclass
class Instrument:
    name: str
    waveform: str = "pulse"
    attack: int = 0
    decay: int = 8
    sustain: int = 10
    release: int = 6
    pulse_width: int = 2048      # 12 bit
    pwm_depth: int = 0           # +/- around pulse_width
    pwm_hz: float = 0.0
    vibrato_cents: float = 0.0
    vibrato_hz: float = 5.5
    vibrato_delay: float = 0.18
    portamento: float = 0.0      # seconds to glide from the previous note
    ring: bool = False           # ring modulation by the preceding voice (triangle only)
    sync: bool = False           # hard sync to the preceding voice
    mod_semitones: float = 7.0   # modulator pitch relative to the note
    filtered: bool = False
    filter_mode: str = "lowpass"
    cutoff: int = 1100           # 11 bit
    cutoff_env: int = 0          # added at note onset, decays
    resonance: int = 6           # 0..15
    arp_hz: float = 50.0

    def to_dict(self) -> dict:
        return asdict(self)


def I(name, waveform="pulse", **kw) -> Instrument:
    return Instrument(name, waveform, **kw)


LIBRARY: dict[str, Instrument] = {i.name: i for i in [
    I("PWM Lead", pulse_width=1600, pwm_depth=900, pwm_hz=0.7, vibrato_cents=22, decay=9, sustain=11, release=7),
    I("Saw Lead", "sawtooth", vibrato_cents=18, decay=9, sustain=11, release=7),
    I("Glide Lead", "sawtooth", portamento=0.06, vibrato_cents=28, decay=10, sustain=12, release=8),
    I("Soft Triangle Lead", "triangle", vibrato_cents=25, attack=2, sustain=13, release=9),
    I("Sync Lead", "sawtooth", sync=True, mod_semitones=-7, vibrato_cents=15, sustain=12),
    I("Bell Ring", "triangle", ring=True, mod_semitones=19, decay=10, sustain=4, release=9),
    I("Vocal Lead", "pulse", pulse_width=1200, pwm_depth=450, pwm_hz=1.1, attack=2, decay=8, sustain=12,
      release=7, vibrato_cents=30, vibrato_delay=0.12, portamento=0.05),
    I("Pulse Bass", pulse_width=800, decay=8, sustain=8, release=3),
    I("Filter Bass", "sawtooth", filtered=True, cutoff=260, cutoff_env=750, resonance=9, decay=9, sustain=9, release=3),
    I("Triangle Bass", "triangle", decay=9, sustain=13, release=4),
    I("Chip Arp", pulse_width=1024, pwm_depth=500, pwm_hz=0.4, decay=8, sustain=8, release=5),
    I("Saw Arp", "sawtooth", decay=7, sustain=7, release=5, filtered=True, cutoff=900, resonance=5),
    I("Trance Pluck", "sawtooth", decay=6, sustain=3, release=5, filtered=True, cutoff=600, cutoff_env=900,
      resonance=8, arp_hz=25.0),
    I("PWM Pad", pulse_width=2048, pwm_depth=1100, pwm_hz=0.25, attack=8, decay=9, sustain=8, release=10),
    I("Saw Pad", "sawtooth", attack=9, sustain=8, release=11, filtered=True, cutoff=750, resonance=3),
    I("Strings", "pulse+sawtooth", attack=9, sustain=9, release=11, pulse_width=2600),
]}

ROLES = ("lead", "vocal", "bass", "arp", "pad", "counter")


@dataclass
class Preset:
    name: str
    model: int
    instruments: dict[str, str]
    bass_style: str = "transcribed"   # transcribed | octave | offbeat
    echo_beats: float = 0.75
    filter_sweep: int = 0             # slow section-wide cutoff movement
    detune_cents: float = 8.0
    curve: float = 0.5                # filter curve of the individual chip

    def instrument(self, role: str, library: dict | None = None) -> Instrument:
        return replace((library or LIBRARY)[self.instruments[role]])


def library_with(overrides: dict | None) -> dict[str, Instrument]:
    """The stock instruments with the user's parameter edits applied."""
    lib = dict(LIBRARY)
    for name, changes in (overrides or {}).items():
        if name in lib:
            lib[name] = replace(lib[name], **changes)
    return lib


def _p(name, model, lead, vocal, bass, arp, pad, counter, **kw) -> Preset:
    return Preset(name, model, dict(zip(ROLES, (lead, vocal, bass, arp, pad, counter))), **kw)


PRESETS: dict[str, Preset] = {p.name: p for p in [
    _p("Classic C64", 6581, "PWM Lead", "Vocal Lead", "Pulse Bass", "Chip Arp", "PWM Pad", "Soft Triangle Lead"),
    _p("Italo Disco", 6581, "PWM Lead", "Vocal Lead", "Filter Bass", "Chip Arp", "Strings", "Bell Ring",
       bass_style="octave", echo_beats=0.75),
    _p("Eurodance", 8580, "Saw Lead", "Vocal Lead", "Pulse Bass", "Saw Arp", "Saw Pad", "Sync Lead",
       bass_style="offbeat", echo_beats=0.5, detune_cents=12),
    _p("Synthpop", 6581, "Glide Lead", "Vocal Lead", "Pulse Bass", "Chip Arp", "PWM Pad", "Bell Ring"),
    _p("Trance", 8580, "Saw Lead", "Vocal Lead", "Filter Bass", "Trance Pluck", "Saw Pad", "Sync Lead",
       filter_sweep=500, detune_cents=14),
    _p("Synthwave", 8580, "Glide Lead", "Vocal Lead", "Filter Bass", "Saw Arp", "Strings", "Soft Triangle Lead",
       echo_beats=0.75, filter_sweep=250),
    _p("Cinematic", 8580, "Soft Triangle Lead", "Vocal Lead", "Triangle Bass", "Chip Arp", "Strings", "Bell Ring",
       echo_beats=1.0, filter_sweep=300),
]}
