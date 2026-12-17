"""Persistent batch conversion queue with cancellation and automatic retry."""
from __future__ import annotations

import json
import os
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .paths import data_dir
from .pipeline import Cancelled, Options, Reporter, convert
from .sources import Context, SourceError, fetch

MAX_ATTEMPTS = 3


@dataclass
class Job:
    source: str
    out_dir: str
    options: dict
    formats: list = field(default_factory=lambda: ["mp3"])
    authorized: bool = False
    library: list = field(default_factory=list)
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])
    status: str = "queued"       # queued | running | done | failed | cancelled
    progress: float = 0.0
    stage: str = ""
    attempts: int = 0
    error: str = ""
    outputs: list = field(default_factory=list)
    not_before: float = 0.0


def unique(path: Path) -> Path:
    n, candidate = 1, path
    while candidate.exists():
        n += 1
        candidate = path.with_name(f"{path.stem} {n}{path.suffix}")
    return candidate


class Queue:
    def __init__(self, path: Path | None = None, converter=None, retry_delay: float = 5.0):
        self.path = path or data_dir() / "queue.json"
        self.converter = converter or self._convert
        self.retry_delay = retry_delay
        self.lock = threading.RLock()
        self._cancel: set[str] = set()
        self.jobs: list[Job] = []
        try:
            self.jobs = [Job(**d) for d in json.loads(self.path.read_text())]
        except FileNotFoundError:
            pass
        except (ValueError, TypeError):
            os.replace(self.path, self.path.with_suffix(".corrupt"))
        for j in self.jobs:
            if j.status == "running":      # interrupted by a crash or shutdown
                j.status, j.progress = "queued", 0.0
        self.save()

    def save(self):
        with self.lock:
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps([asdict(j) for j in self.jobs], indent=1))
            os.replace(tmp, self.path)

    def add(self, job: Job) -> Job:
        with self.lock:
            self.jobs.append(job)
            self.save()
        return job

    def cancel(self, job_id: str):
        with self.lock:
            for j in self.jobs:
                if j.id == job_id and j.status in ("queued", "running"):
                    self._cancel.add(job_id)
                    if j.status == "queued":
                        j.status = "cancelled"
            self.save()

    def retry(self, job_id: str):
        with self.lock:
            for j in self.jobs:
                if j.id == job_id and j.status in ("failed", "cancelled"):
                    j.status, j.attempts, j.error, j.progress, j.not_before = "queued", 0, "", 0.0, 0.0
                    self._cancel.discard(job_id)
            self.save()

    def clear_finished(self):
        with self.lock:
            self.jobs = [j for j in self.jobs if j.status in ("queued", "running")]
            self.save()

    def next_job(self) -> Job | None:
        with self.lock:
            now = time.time()
            return next((j for j in self.jobs if j.status == "queued" and j.not_before <= now), None)

    def pending(self) -> bool:
        return any(j.status in ("queued", "running") for j in self.jobs)

    def _convert(self, job: Job, reporter: Reporter) -> list[str]:
        ctx = Context(job.authorized, job.library or None, reporter)
        outputs = []
        for track in fetch(job.source, ctx):
            stem = "".join(c if c.isalnum() or c in " ._-()[]" else "_" for c in track.title).strip(" .")[:120]
            outs = [unique(Path(job.out_dir) / f"{stem or 'track'} (SID).{ext}") for ext in job.formats]
            convert(track.path, outs, Options.from_dict(job.options), reporter)
            outputs += [str(o) for o in outs]
        return outputs

    def run_one(self, job: Job, on_change=None, stop: threading.Event | None = None):
        def progress(f, stage):
            job.progress, job.stage = f, stage
            if on_change:
                on_change(job)

        job.status, job.error = "running", ""
        job.attempts += 1
        self.save()
        rep = Reporter(progress, lambda: job.id in self._cancel or (stop is not None and stop.is_set()))
        try:
            job.outputs = self.converter(job, rep)
            job.status, job.progress = "done", 1.0
        except Cancelled:
            if job.id in self._cancel:
                job.status = "cancelled"
            else:                          # shutting down: resume next time
                job.status, job.attempts = "queued", job.attempts - 1
        except Exception as exc:
            job.error = str(exc)
            permanent = isinstance(exc, (SourceError, ValueError, PermissionError))
            if permanent or job.attempts >= MAX_ATTEMPTS:
                job.status = "failed"
            else:
                job.status, job.not_before = "queued", time.time() + self.retry_delay * job.attempts
        self._cancel.discard(job.id)
        self.save()
        if on_change:
            on_change(job)

    def run(self, on_change=None, stop: threading.Event | None = None):
        """Process until nothing is queued (retries included)."""
        while self.pending() and not (stop and stop.is_set()):
            job = self.next_job()
            if job is None:
                time.sleep(0.2)
                continue
            self.run_one(job, on_change, stop)
