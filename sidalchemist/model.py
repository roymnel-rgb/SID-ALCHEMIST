"""Plain data objects shared by every stage. Everything here round-trips to JSON."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

LOW_CONFIDENCE = 0.35


@dataclass
class Note:
    start: float
    end: float
    pitch: int
    velocity: float = 0.8
    confidence: float = 1.0

    @property
    def low(self) -> bool:
        return self.confidence < LOW_CONFIDENCE


@dataclass
class Hit:
    time: float
    kind: str  # kick | snare | hat
    velocity: float = 0.8


@dataclass
class Chord:
    start: float
    end: float
    root: int  # pitch class 0..11
    quality: str  # maj | min | dim
    confidence: float = 1.0

    def pitch_classes(self) -> list[int]:
        third, fifth = {"maj": (4, 7), "min": (3, 7), "dim": (3, 6)}[self.quality]
        return [self.root, (self.root + third) % 12, (self.root + fifth) % 12]


@dataclass
class Section:
    start: float
    end: float
    label: str


@dataclass
class Score:
    title: str
    duration: float
    tempo: float = 120.0
    key: str = "C major"
    key_confidence: float = 0.0
    genre: str = "Classic C64"
    genre_confidence: float = 0.0
    beats: list[float] = field(default_factory=list)
    chords: list[Chord] = field(default_factory=list)
    sections: list[Section] = field(default_factory=list)
    lead: list[Note] = field(default_factory=list)
    vocal: list[Note] = field(default_factory=list)
    bass: list[Note] = field(default_factory=list)
    harmony: list[Note] = field(default_factory=list)
    drums: list[Hit] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def confidence_report(self) -> dict:
        out = {}
        for name in ("lead", "vocal", "bass", "harmony"):
            notes = getattr(self, name)
            if notes:
                out[name] = {
                    "notes": len(notes),
                    "mean_confidence": round(sum(n.confidence for n in notes) / len(notes), 3),
                    "low_confidence": sum(n.low for n in notes),
                }
        return out

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Score":
        d = dict(d)
        d["chords"] = [Chord(**x) for x in d.get("chords", [])]
        d["sections"] = [Section(**x) for x in d.get("sections", [])]
        d["drums"] = [Hit(**x) for x in d.get("drums", [])]
        for part in ("lead", "vocal", "bass", "harmony"):
            d[part] = [Note(**x) for x in d.get(part, [])]
        return cls(**d)
