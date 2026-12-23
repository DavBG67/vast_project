from __future__ import annotations

import http.client
import json
import threading
import time
from dataclasses import replace
from pathlib import Path
from urllib.parse import urlencode

import pytest

pytest.importorskip("numpy")

from test_clip_restorer import TOOLS, make_source

from clip_restorer import RestorerError, web
from clip_restorer.analysis import Analysis, Shot


class Client:
    def __init__(self, port: int) -> None:
        self.port = port

    def call(self, method: str, path: str, body=None, headers=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        extra = {"X-Restaurer": "1"} if method == "POST" else {}
        connection.request(method, path, json.dumps(body) if body is not None else None, {**extra, **(headers or {})})
        response = connection.getresponse()
        data = response.read()
        connection.close()
        return response, data

    def json(self, method: str, path: str, body=None):
        response, data = self.call(method, path, body)
        return response.status, json.loads(data)

    def wait(self, job_id: str) -> dict:
        for _ in range(100):
            job = self.json("GET", f"/api/traitement?id={job_id}")[1]
            if job["state"] != "en cours":
                return job
            time.sleep(0.02)
        raise AssertionError("traitement bloqué")


@pytest.fixture
def videos(tmp_path: Path) -> Path:
    folder = tmp_path / "clips"
    folder.mkdir()
    for name in ("Été.mp4", "b.webm", "Été-restaure.mp4", "b-restaure-2.mp4", "b-apercu.mp4", "note.txt"):
        (folder / name).write_bytes(b"0123456789")
    return folder


@pytest.fixture
def client(tmp_path: Path, videos: Path, monkeypatch):
    def fake_analyze(_tools, path: Path) -> Analysis:
        height = 1080 if path.name.startswith("b") else 480
        return Analysis(make_source(path=str(path), height=height), 100, (0, 0, 854, height), [Shot(0, 100, 0.5)])

    monkeypatch.setattr(web, "analyze", fake_analyze)
    server = web.make_server(web.Studio(replace(TOOLS, cache_dir=tmp_path / "cache"), videos), 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield Client(server.server_address[1])
    server.shutdown()
    server.server_close()


def fake_render(monkeypatch, gate: threading.Event | None = None, error: str = "") -> list:
    renders = []

    def render(_tools, _analysis, plan, render, on_progress, on_start):
        renders.append((plan, render))
        stopped = threading.Event()
        on_start(stopped.set)
        on_progress(1, 100, 1.0)
        while gate and not gate.is_set():
            if stopped.wait(0.01):
                raise RestorerError("vspipe arrêté")
        if error:
            raise RestorerError(error)
        render.output.write_bytes(b"abcdefghij")
        return 2.0

    monkeypatch.setattr(web, "render_clip", render)
    return renders


def test_lists_sources_but_not_results(client: Client) -> None:
    status, data = client.json("GET", "/api/videos")
    assert status == 200
    assert [v["name"] for v in data["videos"]] == ["b.webm", "Été.mp4"]
    assert client.json("GET", "/api/videos?folder=relatif")[0] == 400


def test_page_is_served(client: Client) -> None:
    response, body = client.call("GET", "/")
    assert response.status == 200 and b"Restaurer un clip" in body


def test_other_sites_are_refused(client: Client) -> None:
    assert client.call("GET", "/api/videos", headers={"Host": "pirate.example"})[0].status == 403
    assert client.call("POST", "/api/lancer", {}, headers={"X-Restaurer": "0"})[0].status == 403


def test_diagnosis_explains_missing_real_height(client: Client, videos: Path) -> None:
    ok = client.json("POST", "/api/diagnostic", {"video": str(videos / "Été.mp4")})[1]
    assert (ok["plan"]["output"], ok["plan"]["deblocked"], ok["plan_error"]) == ([1920, 1080], 100, "")
    big = client.json("POST", "/api/diagnostic", {"video": str(videos / "b.webm")})[1]
    assert big["plan"] is None and big["needs_real_height"] and big["plan_error"]


@pytest.mark.parametrize(
    "body",
    [{"video": "C:/absent.mp4"}, {"video": None}, {"options": {"height": 5}}, {"options": {"grain": "x"}}, [], "x"],
)
def test_bad_requests_get_a_clear_refusal(client: Client, videos: Path, body) -> None:
    if isinstance(body, dict):
        body = {"kind": "restaurer", "video": str(videos / "Été.mp4"), **body}
    status, data = client.json("POST", "/api/lancer", body)
    assert status == 400 and data["error"]


def test_restore_never_replaces_an_existing_file(client: Client, videos: Path, monkeypatch) -> None:
    fake_render(monkeypatch)
    status, job = client.json("POST", "/api/lancer", {"kind": "restaurer", "video": str(videos / "Été.mp4")})
    assert status == 200 and client.wait(job["id"])["state"] == "terminé"
    assert (videos / "Été-restaure.mp4").read_bytes() == b"0123456789"
    assert (videos / "Été-restaure-2.mp4").read_bytes() == b"abcdefghij"


def test_preview_is_playable_with_ranges(client: Client, videos: Path, monkeypatch) -> None:
    renders = fake_render(monkeypatch)
    request = {"kind": "apercu", "video": str(videos / "Été.mp4"), "start": 3.9, "duration": 2}
    job = client.wait(client.json("POST", "/api/lancer", request)[1]["id"])
    render = renders[0][1]
    assert (render.start, render.end, render.compare) == (50, 100, "pile")  # recalé avant la fin
    response, body = client.call("GET", f"/api/fichier?id={job['id']}", headers={"Range": "bytes=2-4"})
    assert (response.status, body, response.headers["Content-Range"]) == (206, b"cde", "bytes 2-4/10")
    assert client.call("GET", f"/api/fichier?id={job['id']}", headers={"Range": "bytes=50-"})[0].status == 416


def test_one_job_at_a_time_and_cancel(client: Client, videos: Path, monkeypatch) -> None:
    fake_render(monkeypatch, threading.Event())
    request = {"kind": "restaurer", "video": str(videos / "Été.mp4")}
    job = client.json("POST", "/api/lancer", request)[1]
    assert client.json("POST", "/api/lancer", request) == (400, {"error": "Un traitement est déjà en cours."})
    assert client.json("GET", "/api/etat")[1]["active"]["id"] == job["id"]
    client.json("POST", "/api/annuler", {"id": job["id"]})
    assert client.wait(job["id"])["state"] == "annulé"
    assert client.json("GET", "/api/etat")[1]["active"] is None


def test_failure_is_reported(client: Client, videos: Path, monkeypatch) -> None:
    fake_render(monkeypatch, error="mémoire insuffisante")
    job = client.json("POST", "/api/lancer", {"kind": "restaurer", "video": str(videos / "Été.mp4")})[1]
    done = client.wait(job["id"])
    assert (done["state"], done["error"]) == ("échec", "mémoire insuffisante")


@pytest.mark.parametrize(
    ("header", "expected"),
    [(None, None), ("bytes=0-", (0, 9)), ("bytes=-3", (7, 9)), ("bytes=5-99", (5, 9)), ("autre", None)],
)
def test_ranges(header, expected) -> None:
    assert web.parse_range(header, 10) == expected


def test_double_fps_option_reaches_the_render(client: Client, videos: Path, monkeypatch) -> None:
    renders = fake_render(monkeypatch)
    request = {"kind": "restaurer", "video": str(videos / "Été.mp4"), "options": {"double_fps": True}}
    assert client.json("POST", "/api/diagnostic", request)[1]["plan"]["fps"] == 50
    job = client.wait(client.json("POST", "/api/lancer", request)[1]["id"])
    assert renders[0][0].double_fps and (job["state"], job["total"]) == ("terminé", 200)


def test_relaunch_joins_current_interface(client: Client) -> None:
    assert web.join_running(client.port)
    assert client.json("GET", "/api/etat")[0] == 200


def test_relaunch_replaces_an_idle_outdated_interface(client: Client, monkeypatch) -> None:
    monkeypatch.setattr(web, "code_version", lambda: "plus récente")
    assert not web.join_running(client.port)


def test_relaunch_never_interrupts_a_render(client: Client, videos: Path, monkeypatch) -> None:
    fake_render(monkeypatch, threading.Event())
    job = client.json("POST", "/api/lancer", {"kind": "restaurer", "video": str(videos / "Été.mp4")})[1]
    monkeypatch.setattr(web, "code_version", lambda: "plus récente")
    with pytest.raises(RestorerError, match="termine un traitement"):
        web.join_running(client.port)
    assert client.json("POST", "/api/quitter", {})[0] == 400
    client.json("POST", "/api/annuler", {"id": job["id"]})
    client.wait(job["id"])


def test_restored_versions_come_first_and_partial_files_never(client: Client, videos: Path) -> None:
    (videos / "Été-restaure-2.partiel.mp4").write_bytes(b"x")
    listed = {v["name"]: v["restored"] for v in client.json("GET", "/api/videos")[1]["videos"]}
    assert listed == {"b.webm": str(videos / "b-restaure-2.mp4"), "Été.mp4": str(videos / "Été-restaure.mp4")}
    data = web.list_versions(videos / "Été.mp4")
    names = [v["name"] for v in data["versions"]]
    assert names[0] == "Été-restaure.mp4" and "b.webm" in names
    assert "Été.mp4" not in names and "Été-restaure-2.partiel.mp4" not in names


@pytest.mark.parametrize(
    ("crop", "version", "restored", "expected"),
    [
        ((8, 12, 840, 458), 1920 / 1046, True, [8, 12, 840, 458]),  # bandes coupées
        ((8, 12, 840, 458), 854 / 480, True, [0, 0, 854, 480]),  # bandes gardées
        ((11, 6, 832, 468), 16 / 9, True, [11, 6, 832, 468]),  # même format : la coupe est le réglage habituel
        ((11, 6, 832, 468), 16 / 9, False, [0, 0, 854, 480]),
        ((0, 0, 854, 480), 4 / 3, False, [107, 0, 640, 480]),  # format étranger : centré sans déformation
    ],
)
def test_version_is_placed_over_the_original(crop, version, restored, expected) -> None:
    assert web.placement((854, 480), crop, version, restored) == pytest.approx(expected, abs=0.5)


def test_comparison_uses_the_original_window(client: Client, videos: Path, monkeypatch) -> None:
    def fake_probe(_tools, path: Path):
        restored = "restaure" in path.name
        size = {"width": 1920, "height": 1080, "fps_num": 50} if restored else {}
        return make_source(path=str(path), **size)

    monkeypatch.setattr(web, "probe", fake_probe)
    query = urlencode({"video": videos / "Été.mp4", "version": videos / "Été-restaure.mp4"})
    data = client.json("GET", f"/api/comparaison?{query}")[1]
    assert (data["size"], data["rect"], data["version"]["fps"]) == ([854, 480], [0, 0, 854, 480], 50)
    assert client.call("GET", f"/api/video?{query}")[1] == b"0123456789"
    assert client.call("GET", "/comparer")[0].status == 200


def test_compare_command_needs_a_restored_version(videos: Path) -> None:
    assert web.compare_path(videos / "Été.mp4", None).startswith("/comparer?video=")
    (videos / "seul.mp4").write_bytes(b"x")
    with pytest.raises(RestorerError, match="Aucune version"):
        web.compare_path(videos / "seul.mp4", None)


def test_dropped_video_is_found_without_copy(client: Client, videos: Path) -> None:
    video = videos / "Été.mp4"
    query = {"name": video.name, "size": 10, "modified": video.stat().st_mtime}
    assert client.json("GET", f"/api/retrouver?{urlencode(query)}")[1] == {"path": str(video)}
    assert client.json("GET", f"/api/retrouver?{urlencode({**query, 'size': 11})}")[1] == {"path": None}
    assert client.json("GET", f"/api/retrouver?{urlencode({**query, 'name': 'virus.exe'})}")[0] == 400


def test_dropped_video_from_elsewhere_is_copied_and_old_copies_removed(client: Client, tmp_path: Path) -> None:
    for number in range(web.KEPT_COPIES + 2):
        query = urlencode({"name": f"..\\é{number}.mp4"})
        status, data = client.json("POST", f"/api/deposer?{query}", number)
        path = Path(data["path"])
        assert status == 200 and path.read_bytes() == str(number).encode()
        assert path.name == f"_é{number}.mp4" and path.parent.parent == tmp_path / "cache" / "deposees"
    assert len(list((tmp_path / "cache" / "deposees").iterdir())) == web.KEPT_COPIES
    assert client.call("POST", f"/api/deposer?{query}", 1, headers={"X-Restaurer": "0"})[0].status == 403
