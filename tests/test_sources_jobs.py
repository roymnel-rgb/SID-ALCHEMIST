import pytest

from sidalchemist import sources
from sidalchemist.jobs import Job, Queue
from sidalchemist.sources import archive, matching, spotify


@pytest.mark.parametrize("url,name", [
    ("https://www.youtube.com/watch?v=abc", "YouTube"), ("https://music.youtube.com/watch?v=abc", "YouTube"),
    ("https://youtu.be/abc", "YouTube"), ("https://soundcloud.com/a/b", "YouTube"),
    ("https://artist.bandcamp.com/track/x", "YouTube"), ("https://archive.org/details/item", "Internet Archive"),
    ("https://open.spotify.com/track/4uLU6hMCjMI75M1A2tKUQC?si=1", "Spotify")])
def test_routing(url, name):
    assert sources.adapter_for(url).name.startswith(name)


@pytest.mark.parametrize("bad", ["https://youtube.com.evil.example/x", "https://example.com/a.mp3", "file:///etc/passwd"])
def test_unknown_inputs_rejected(bad):
    with pytest.raises(sources.SourceError):
        sources.adapter_for(bad)


def test_download_requires_confirmation():
    with pytest.raises(sources.NeedsAuthorization):
        sources.fetch("https://youtu.be/abc")


def test_new_adapters_can_be_registered():
    class Demo(sources.SourceAdapter):
        name = "Demo"
        matches = lambda self, text: text.startswith("demo:")
    sources.register(Demo)
    try:
        assert sources.adapter_for("demo:1").name == "Demo"
    finally:
        sources.ADAPTERS.pop()


def test_archive_file_choice():
    files = [{"name": "a.mp3", "original": "a.flac"}, {"name": "a.flac"}, {"name": "b.ogg"},
             {"name": "secret.flac", "private": "true"}, {"name": "cover.jpg"}]
    assert [f["name"] for f in archive.choose(files, None)] == ["a.flac", "b.ogg"]


def test_spotify_ids():
    assert spotify.track_id("spotify:track:4uLU6hMCjMI75M1A2tKUQC")
    assert spotify.track_id("https://open.spotify.com/intl-de/track/4uLU6hMCjMI75M1A2tKUQC")
    assert spotify.track_id("https://open.spotify.com/album/4uLU6hMCjMI75M1A2tKUQC") is None


@pytest.mark.parametrize("have,good", [
    (("Night Drive", "Vector", 215), True), (("Night Drive (2011 Remaster)", "Vector", 216), True),
    (("Night Drive (Extended Mix)", "Vector", 390), False), (("Night Drive (Radio Edit)", "Vector", 180), False),
    (("Night Drive (Live)", "Vector", 240), False), (("Morning Walk", "Vector", 215), False)])
def test_version_matching(have, good):
    want = matching.from_query("Vector - Night Drive", 215)
    info = matching.Info(have[0], have[1], have[2], matching.versions_of(have[0]))
    assert (matching.score(want, info) >= matching.EXACT) is good


def test_live_in_a_title_is_not_a_live_version():
    assert matching.versions_of("Live and Let Die") == ()
    assert matching.from_query("Night Drive - Remastered 2011").title.startswith("Night Drive")


def test_library_matching(tmp_path, monkeypatch, song):
    import shutil
    shutil.copy(song[0], tmp_path / "Vector - Night Drive.wav")
    monkeypatch.setattr(spotify, "lookup_title", lambda tid: "Night Drive")
    tracks = sources.fetch("spotify:track:4uLU6hMCjMI75M1A2tKUQC", sources.Context(library=[str(tmp_path)]))
    assert tracks[0].path.name == "Vector - Night Drive.wav"


def test_queue_persists_retries_and_cancels(tmp_path):
    calls = []

    def flaky(job, rep):
        calls.append(job.source)
        if job.source == "flaky" and calls.count("flaky") < 3:
            raise RuntimeError("network")
        if job.source == "bad":
            raise ValueError("broken file")
        rep(0.5, "working")
        return ["out.mp3"]

    path = tmp_path / "q.json"
    q = Queue(path, flaky, retry_delay=0)
    for name in ("flaky", "bad", "ok", "skip"):
        q.add(Job(name, str(tmp_path), {}))
    q.cancel(q.jobs[3].id)
    assert [j.source for j in Queue(path, flaky).jobs] == ["flaky", "bad", "ok", "skip"]
    q.run()
    state = {j.source: (j.status, j.attempts) for j in Queue(path, flaky).jobs}
    assert state == {"flaky": ("done", 3), "bad": ("failed", 1), "ok": ("done", 1), "skip": ("cancelled", 0)}


def test_interrupted_job_is_requeued(tmp_path):
    q = Queue(tmp_path / "q.json", lambda j, r: [])
    q.add(Job("a", str(tmp_path), {}, status="running"))
    assert Queue(tmp_path / "q.json").jobs[0].status == "queued"


def test_real_batch_conversion(tmp_path, song):
    q = Queue(tmp_path / "q.json")
    q.add(Job(str(song[0]), str(tmp_path / "out"), {"mode": "c64", "separation": "hpss"}))
    q.run()
    assert q.jobs[0].status == "done", q.jobs[0].error
    assert (tmp_path / "out" / "test song (SID).mp3").stat().st_size > 100_000
