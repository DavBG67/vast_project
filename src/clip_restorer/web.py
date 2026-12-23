"""Page locale : mêmes fonctions que la ligne de commande, accessible depuis ce PC seulement."""

from __future__ import annotations

import hashlib
import json
import mimetypes
import re
import shutil
import subprocess
import threading
import time
import urllib.request
import uuid
import webbrowser
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit

from clip_restorer import RestorerError
from clip_restorer.analysis import Analysis, Source, analyze, probe
from clip_restorer.engine import Render, output_frames, render_clip
from clip_restorer.plan import (
    HEAVY_BLOCKS,
    MAX_NATIVE_HEIGHT,
    VISIBLE_NOISE,
    Plan,
    build_plan,
)
from clip_restorer.settings import Tools

PAGE = Path(__file__).with_name("page.html")
COMPARE_PAGE = Path(__file__).with_name("compare.html")
VIDEO_TYPES = {".mp4", ".mkv", ".webm", ".avi", ".mov", ".m4v", ".mpg", ".mpeg", ".ts", ".flv", ".wmv"}
GENERATED = re.compile(r"(-restaure(-\d+)?|-apercu|\.partiel)$")
MAX_PREVIEW_SECONDS = 20
MAX_REQUEST = 100_000
KEPT_COPIES = 4  # vidéos déposées depuis un dossier inconnu
FREE_SPACE = 1_000_000_000


def code_version() -> str:
    """Empreinte du code : distingue une interface lancée avant une mise à jour."""
    files = sorted(f for f in PAGE.parent.iterdir() if f.is_file())
    return hashlib.sha256(b"".join(f.read_bytes() for f in files)).hexdigest()[:12]


@dataclass
class Job:
    kind: str  # "apercu" ou "restaurer"
    video: str
    output: Path
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    state: str = "en cours"  # puis "terminé", "annulé" ou "échec"
    done: int = 0
    total: int = 0
    seconds: float = 0.0
    error: str = ""
    cancelled: bool = False

    def snapshot(self) -> dict:
        return {
            "id": self.id, "kind": self.kind, "video": self.video, "output": str(self.output), "state": self.state,
            "done": self.done, "total": self.total, "seconds": round(self.seconds, 1), "error": self.error,
        }  # fmt: skip


def resolve_video(text: object) -> Path:
    path = Path(str(text or ""))
    if not path.is_absolute() or path.suffix.lower() not in VIDEO_TYPES or not path.is_file():
        raise RestorerError(f"Vidéo introuvable : {text}")
    return path.resolve()


def list_videos(folder: Path) -> list[dict]:
    if not folder.is_absolute() or not folder.is_dir():
        raise RestorerError(f"Dossier introuvable : {folder}")
    files = [f for f in folder.iterdir() if f.suffix.lower() in VIDEO_TYPES and not GENERATED.search(f.stem)]
    return [
        {"path": str(f), "name": f.name, "size": f.stat().st_size, "restored": next(iter(restored_versions(f)), None)}
        for f in sorted(files, key=lambda f: f.name.casefold())
        if f.is_file()
    ]


def restored_versions(video: Path) -> list[str]:
    """Restaurations de cette vidéo, la plus récente d'abord."""
    pattern = re.compile(re.escape(video.stem) + r"-restaure(-\d+)?")
    found = [f for f in video.parent.iterdir() if f.suffix.lower() in {".mp4", ".mkv"} and pattern.fullmatch(f.stem)]
    return [str(f) for f in sorted(found, key=lambda f: f.stat().st_mtime, reverse=True)]


def list_versions(video: Path) -> dict:
    """Ce qu'on peut comparer à cette vidéo : ses restaurations, puis le reste du dossier."""
    first = restored_versions(video)
    others = sorted((f for f in video.parent.iterdir() if f.suffix.lower() in VIDEO_TYPES), key=lambda f: f.name.casefold())
    rest = [str(f) for f in others if f != video and str(f) not in first and not f.stem.endswith(".partiel")]
    versions = [{"path": p, "name": Path(p).name, "restored": p in first} for p in first + rest]
    return {"name": video.name, "versions": versions}


def dropped_name(text: object) -> str:
    """Nom de fichier sûr : le navigateur ne donne jamais le dossier d'une vidéo déposée."""
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", str(text or "")).strip(" .")
    if Path(name).suffix.lower() not in VIDEO_TYPES or len(name) > 200:
        raise RestorerError(f"Ce fichier n'est pas une vidéo prise en charge : {text}")
    return name


def find_dropped(name: str, size: int, modified: float, folders: list[Path]) -> str | None:
    """Retrouve la vidéo déposée dans les dossiers connus, pour éviter de la copier."""
    for folder in folders:
        path = folder / name
        try:
            found = path.stat()
        except OSError:
            continue
        if path.is_file() and found.st_size == size and abs(found.st_mtime - modified) < 2:
            return str(path.resolve())
    return None


def placement(size: tuple[float, float], crop: tuple[float, ...], version: float, prefer_crop: bool) -> list[float]:
    """Rectangle de la version dans le cadre de l'originale (x, y, largeur, hauteur).

    La restauration coupe les bandes noires : elle doit retrouver sa place, sinon les images seraient décalées.
    """
    full = (0.0, 0.0, *size)

    def gap(area: tuple[float, ...]) -> float:
        return abs(area[2] / area[3] / version - 1)

    area = crop if gap(crop) < gap(full) + (0.005 if prefer_crop else -0.01) else full
    if gap(area) < 0.01:
        return [round(v, 3) for v in area]
    width, height = min(size[0], size[1] * version), min(size[1], size[0] / version)
    return [round(v, 3) for v in ((size[0] - width) / 2, (size[1] - height) / 2, width, height)]


def free_output(video: Path, suffix: str) -> Path:
    """Premier nom libre à côté de la source : rien n'est jamais remplacé."""
    number = 1
    while True:
        tail = "-restaure" if number == 1 else f"-restaure-{number}"
        candidate = video.with_name(f"{video.stem}{tail}{suffix}")
        if not candidate.exists():
            return candidate
        number += 1


def _choice(options: dict, key: str, allowed: tuple, default):
    value = options.get(key, default)
    if value not in allowed:
        raise RestorerError(f"Réglage invalide : {key}")
    return value


def _number(options: dict, key: str, low: float, high: float, default: float | None) -> float | None:
    value = options.get(key, default)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float) or not low <= value <= high:
        raise RestorerError(f"Réglage invalide : {key}")
    return value


def plan_from_options(analysis: Analysis, options: dict) -> Plan:
    real = _number(options, "real_height", 144, 4320, None)
    return build_plan(
        analysis,
        target_height=_choice(options, "height", (720, 1080, 1440), 1080),
        real_height=int(real) if real is not None else None,
        crop=_choice(options, "crop", (True, False), True),
        deblock=_choice(options, "deblock", ("auto", "toujours", "jamais"), "auto"),
        denoise=_number(options, "denoise", 0, 50, None),
        grain=_number(options, "grain", 0, 20, 4.0),
        double_fps=_choice(options, "double_fps", (True, False), False),
    )


def diagnosis(analysis: Analysis, options: dict) -> dict:
    source, fps = analysis.source, analysis.source.fps_num / analysis.source.fps_den
    result = {
        "width": source.width, "height": source.height, "fps": fps, "frames": analysis.frames,
        "duration": analysis.frames / fps, "crop": list(analysis.crop), "variable_fps": source.variable_fps,
        "interlaced": source.interlaced, "audio": source.audio_codec,
        "needs_real_height": source.height > MAX_NATIVE_HEIGHT,
        "limits": {"blocks": HEAVY_BLOCKS, "noise": VISIBLE_NOISE},
        "shots": [[s.start / fps, s.end / fps, s.blockiness, s.noise] for s in analysis.shots],
        "plan": None, "plan_error": "",
    }  # fmt: skip
    try:
        plan = plan_from_options(analysis, options)
    except RestorerError as error:
        result["plan_error"] = str(error)
        return result
    cleaned = [(a, b) for a, b in plan.deblock_ranges] + [(a, b) for a, b, _ in plan.denoise_ranges]
    result["plan"] = {
        "crop": list(plan.crop), "work": list(plan.work_size), "output": list(plan.output_size),
        "deblocked": sum(b - a for a, b in plan.deblock_ranges),
        "denoised": sum(b - a for a, b, _ in plan.denoise_ranges),
        "fps": fps * (2 if plan.double_fps else 1),
        "cleaned": [[a / fps, b / fps] for a, b in cleaned],
    }  # fmt: skip
    return result


class Studio:
    """État de la page : un seul rendu à la fois, la carte graphique ne suffit pas pour deux."""

    def __init__(self, tools: Tools, folder: Path) -> None:
        self.tools, self.folder = tools, folder
        # Figées au lancement : la page servie correspond toujours au code qui tourne.
        self.page, self.version = PAGE.read_bytes(), code_version()
        self.compare_page = COMPARE_PAGE.read_bytes()
        self.closing = False
        self.jobs: dict[str, Job] = {}
        self.active: Job | None = None
        self._cancel = None
        self._lock = threading.Lock()
        self._analysis_lock = threading.Lock()
        self.previews = tools.cache_dir / "apercus"
        self.previews.mkdir(parents=True, exist_ok=True)
        self.copies = tools.cache_dir / "deposees"
        shutil.rmtree(self.copies, ignore_errors=True)
        self.copies.mkdir(exist_ok=True)
        for old in self.previews.glob("*.mp4"):
            old.unlink(missing_ok=True)

    def locate(self, query: dict) -> dict:
        name, size = dropped_name(query.get("name")), int(query.get("size", 0))
        hints = [Path(query[key]) for key in ("dossier", "voisin") if query.get(key)]
        folders = [self.folder, *(h if h.is_dir() else h.parent for h in hints if h.is_absolute())]
        path = find_dropped(name, size, float(query.get("modified", 0)), folders)
        if path is None and shutil.disk_usage(self.copies).free < size + FREE_SPACE:
            raise RestorerError("Pas assez de place sur le disque pour ouvrir cette vidéo ici.")
        return {"path": path}

    def receive(self, name: object, length: int, stream) -> dict:
        """Copie une vidéo déposée depuis un dossier inconnu ; les plus anciennes sont effacées."""
        target = self.copies / uuid.uuid4().hex / dropped_name(name)
        target.parent.mkdir()
        try:
            with target.open("wb") as handle:
                while length and (data := stream.read(min(length, 1 << 20))):
                    handle.write(data)
                    length -= len(data)
            if length:
                raise RestorerError("Copie interrompue.")
        except BaseException:
            shutil.rmtree(target.parent, ignore_errors=True)
            raise
        for old in sorted(self.copies.iterdir(), key=lambda f: f.stat().st_mtime, reverse=True)[KEPT_COPIES:]:
            shutil.rmtree(old, ignore_errors=True)
        return {"path": str(target)}

    def analyze(self, video: Path) -> Analysis:
        with self._analysis_lock:
            return analyze(self.tools, video)

    def comparison(self, video: Path, other: Path) -> dict:
        source, version = probe(self.tools, video), probe(self.tools, other)
        size = (source.width * source.sar, float(source.height))
        ratio = version.width * version.sar / version.height
        restored = bool(GENERATED.search(other.stem))
        crop = (0.0, 0.0, *size)
        if restored or abs(size[0] / size[1] / ratio - 1) > 0.01:
            left, top, width, height = self.analyze(video).crop
            crop = (left * source.sar, top, width * source.sar, height)

        def describe(item: Source) -> dict:
            return {"width": item.width, "height": item.height, "fps": item.fps_num / item.fps_den}

        return {
            "size": [round(size[0]), round(size[1])], "rect": placement(size, crop, ratio, restored),
            "original": {**describe(source), "variable": source.variable_fps}, "version": {**describe(version), "restored": restored},
        }  # fmt: skip

    def start(self, request: dict) -> dict:
        kind = _choice(request, "kind", ("apercu", "restaurer"), None)
        options = request.get("options") or {}
        video = resolve_video(request.get("video"))
        analysis = self.analyze(video)
        plan = plan_from_options(analysis, options)
        fps = analysis.source.fps_num / analysis.source.fps_den
        with self._lock:
            if self.closing:
                raise RestorerError("L'interface se ferme.")
            if self.active:
                raise RestorerError("Un traitement est déjà en cours.")
            if kind == "apercu":
                length = max(1, round(_number(request, "duration", 0.5, MAX_PREVIEW_SECONDS, 5) * fps))
                start = min(round(_number(request, "start", 0, 1e6, 0) * fps), max(0, analysis.frames - length))
                job = Job(kind, str(video), self.previews / f"{uuid.uuid4().hex}.mp4")
                render = Render(job.output, start, min(analysis.frames, start + length), "pile")
            else:
                suffix = _choice(options, "container", (".mp4", ".mkv"), ".mp4")
                job = Job(kind, str(video), free_output(video, suffix))
                render = Render(job.output, 0, analysis.frames, "", _choice(options, "codec", ("h264", "hevc"), "h264"))
            job.total = output_frames(plan, render)
            self.jobs[job.id] = self.active = job
        threading.Thread(target=self._run, args=(job, analysis, plan, render), daemon=True).start()
        return job.snapshot()

    def _run(self, job: Job, analysis: Analysis, plan: Plan, render: Render) -> None:
        def progress(done: int, _total: int, seconds: float) -> None:
            job.done, job.seconds = done, seconds

        def started(cancel) -> None:
            with self._lock:
                self._cancel = cancel
                if job.cancelled:
                    cancel()

        state = "échec"
        try:
            job.seconds = render_clip(self.tools, analysis, plan, render, progress, started)
            job.done, state = job.total, "terminé"
            if job.kind == "apercu":
                self._drop_old_previews(job)
        except RestorerError as error:
            state, job.error = ("annulé", "") if job.cancelled else ("échec", str(error))
        except Exception as error:  # noqa: BLE001 - un fil d'arrière-plan ne doit jamais mourir en silence
            job.error = f"Erreur inattendue : {error}"
        finally:
            with self._lock:
                self.active = self._cancel = None
                job.state = state

    def _drop_old_previews(self, current: Job) -> None:
        for path in self.previews.glob("*.mp4"):
            if path != current.output:
                try:
                    path.unlink()
                except OSError:
                    pass  # encore lu par le navigateur : supprimé au prochain démarrage

    def job(self, job_id: str) -> Job:
        if job_id not in self.jobs:
            raise RestorerError("Traitement inconnu.")
        return self.jobs[job_id]

    def cancel(self, job_id: str) -> dict:
        job = self.job(job_id)
        with self._lock:
            if job is self.active:
                job.cancelled = True
                if self._cancel:
                    self._cancel()
        return job.snapshot()

    def prepare_to_close(self) -> None:
        with self._lock:
            if self.active:
                raise RestorerError("Un traitement est en cours.")
            self.closing = True

    def reveal(self, job_id: str) -> dict:
        job = self.job(job_id)
        if job.kind != "restaurer" or not job.output.is_file():
            raise RestorerError("Le fichier n'existe plus.")
        subprocess.Popen(f'explorer /select,"{job.output}"')
        return {}

    def still(self, video: Path, seconds: float) -> bytes:
        run = subprocess.run(
            [self.tools.ffmpeg, "-v", "error", "-ss", f"{seconds:.3f}", "-i", str(video), "-frames:v", "1"]
            + ["-vf", "scale=960:-2", "-q:v", "4", "-f", "mjpeg", "-"],
            capture_output=True,
            check=False,
        )
        if not run.stdout:
            raise RestorerError("Image indisponible à cet endroit.")
        return run.stdout


def parse_range(header: str | None, size: int) -> tuple[int, int] | None:
    """Intervalle demandé (bornes incluses) ; None = fichier entier ; ValueError = impossible."""
    match = re.fullmatch(r"bytes=(\d*)-(\d*)", (header or "").strip())
    if not match or not any(match.groups()):
        return None
    first, last = match.groups()
    if not first:
        start, end = max(0, size - int(last)), size - 1
    else:
        start, end = int(first), min(int(last or size - 1), size - 1)
    if start > end:
        raise ValueError(header)
    return start, end


class Handler(BaseHTTPRequestHandler):
    studio: Studio
    protocol_version = "HTTP/1.1"

    def log_message(self, *_args) -> None:
        pass

    def _allowed(self) -> bool:
        # Refuse les autres sites (rebinding DNS, requêtes forgées) : la page seule envoie cet en-tête.
        port = self.server.server_address[1]
        local = self.headers.get("Host") in {f"127.0.0.1:{port}", f"localhost:{port}"}
        return local and (self.command == "GET" or self.headers.get("X-Restaurer") == "1")

    def _send(self, body: bytes, kind: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, value: object, status: int = 200) -> None:
        self._send(json.dumps(value, ensure_ascii=False).encode(), "application/json; charset=utf-8", status)

    def _file(self, path: Path) -> None:
        size = path.stat().st_size
        try:
            wanted = parse_range(self.headers.get("Range"), size)
        except ValueError:
            self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
            self.send_header("Content-Range", f"bytes */{size}")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        start, end = wanted or (0, size - 1)
        self.send_response(HTTPStatus.PARTIAL_CONTENT if wanted else HTTPStatus.OK)
        self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if wanted:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        with path.open("rb") as handle:
            handle.seek(start)
            left = end - start + 1
            while left and (data := handle.read(min(left, 1 << 18))):
                self.wfile.write(data)
                left -= len(data)

    def _answer(self, action) -> None:
        if not self._allowed():
            # Vider la demande avant de répondre, sinon Windows coupe la connexion.
            self.rfile.read(min(int(self.headers.get("Content-Length") or 0), MAX_REQUEST))
            self.close_connection = True
            self._json({"error": "Accès refusé."}, 403)
            return
        try:
            action()
        except (ConnectionError, TimeoutError):
            self.close_connection = True  # le navigateur a interrompu la lecture
        except RestorerError as error:
            self._json({"error": str(error)}, 400)
        except (ValueError, TypeError, AttributeError):
            self._json({"error": "Demande invalide."}, 400)

    def do_GET(self) -> None:
        self._answer(self._get)

    def do_POST(self) -> None:
        self._answer(self._post)

    def _get(self) -> None:
        url = urlsplit(self.path)
        query = {key: values[0] for key, values in parse_qs(url.query).items()}
        if url.path == "/":
            self._send(self.studio.page, "text/html; charset=utf-8")
        elif url.path == "/comparer":
            self._send(self.studio.compare_page, "text/html; charset=utf-8")
        elif url.path == "/api/retrouver":
            self._json(self.studio.locate(query))
        elif url.path == "/api/versions":
            self._json(list_versions(resolve_video(query.get("video"))))
        elif url.path == "/api/comparaison":
            pair = resolve_video(query.get("video")), resolve_video(query.get("version"))
            self._json(self.studio.comparison(*pair))
        elif url.path == "/api/video":
            self._file(resolve_video(query.get("video")))
        elif url.path == "/api/videos":
            folder = Path(query.get("folder") or self.studio.folder)
            self._json({"folder": str(folder), "videos": list_videos(folder)})
        elif url.path == "/api/etat":
            active = self.studio.active
            self._json({"active": active.snapshot() if active else None, "version": self.studio.version})
        elif url.path == "/api/traitement":
            self._json(self.studio.job(query.get("id", "")).snapshot())
        elif url.path == "/api/image":
            seconds = max(0.0, float(query.get("t", 0)))
            self._send(self.studio.still(resolve_video(query.get("video")), seconds), "image/jpeg")
        elif url.path == "/api/fichier":
            job = self.studio.job(query.get("id", ""))
            if job.state != "terminé" or not job.output.is_file():
                raise RestorerError("Fichier indisponible.")
            self._file(job.output)
        else:
            self._json({"error": "Page inconnue."}, 404)

    def _post(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        url = urlsplit(self.path)
        if url.path == "/api/deposer":
            self.close_connection = True
            name = parse_qs(url.query).get("name", [""])[0]
            self._json(self.studio.receive(name, length, self.rfile))
            return
        if length > MAX_REQUEST:
            self.close_connection = True
            raise RestorerError("Demande trop longue.")
        data = json.loads(self.rfile.read(length) or b"{}")
        if self.path == "/api/diagnostic":
            analysis = self.studio.analyze(resolve_video(data.get("video")))
            self._json(diagnosis(analysis, data.get("options") or {}))
        elif self.path == "/api/lancer":
            self._json(self.studio.start(data))
        elif self.path == "/api/annuler":
            self._json(self.studio.cancel(str(data.get("id"))))
        elif self.path == "/api/montrer":
            self._json(self.studio.reveal(str(data.get("id"))))
        elif self.path == "/api/quitter":
            self.studio.prepare_to_close()
            self.close_connection = True
            self._json({})
            threading.Thread(target=self.server.shutdown, daemon=True).start()
        else:
            self._json({"error": "Page inconnue."}, 404)


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False  # sous Windows, sinon deux instances partageraient le port


def make_server(studio: Studio, port: int) -> Server:
    return Server(("127.0.0.1", port), type("StudioHandler", (Handler,), {"studio": studio}))


def compare_path(video: Path | None, version: Path | None) -> str:
    """Adresse du lecteur de comparaison pour ces fichiers ; sans fichier, on les y dépose."""
    if video is None:
        return "/comparer"
    video = resolve_video(video.resolve())
    if version is None and not restored_versions(video):
        raise RestorerError(f"Aucune version restaurée à côté de {video.name} : indiquez le fichier à comparer.")
    chosen = {"version": str(resolve_video(version.resolve()))} if version else {}
    return "/comparer?" + urlencode({"video": str(video), **chosen})


def _ask(url: str, body: dict | None = None) -> dict:
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data, {"X-Restaurer": "1", "Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=3) as response:
        return json.loads(response.read())


def join_running(port: int) -> bool:
    """Vrai si une interface à jour tourne déjà ; une interface périmée et inactive est fermée."""
    url = f"http://127.0.0.1:{port}"
    try:
        state = _ask(f"{url}/api/etat")
        if "active" not in state:
            return False
    except (OSError, ValueError, TypeError):
        return False  # rien sur ce port, ou un autre programme
    if state.get("version") == code_version():
        return True
    if state["active"]:
        raise RestorerError(
            "Une version précédente de l'interface termine un traitement. Attendez sa fin ou annulez-le, puis relancez."
        )
    try:
        _ask(f"{url}/api/quitter", {})
    except (OSError, ValueError) as error:
        raise RestorerError(
            "Une version précédente de l'interface est encore ouverte. Fermez sa fenêtre (ou Ctrl+C), puis relancez."
        ) from error
    for _ in range(50):
        try:
            _ask(f"{url}/api/etat")
        except (OSError, ValueError):
            break
        time.sleep(0.1)
    return False


def serve(tools: Tools, folder: Path, port: int, open_browser: bool = True, path: str = "") -> None:
    if port and join_running(port):
        print(f"Interface déjà ouverte : http://127.0.0.1:{port}")
        if open_browser:
            webbrowser.open(f"http://127.0.0.1:{port}{path}")
        return
    try:
        server = make_server(Studio(tools, folder.resolve()), port)
    except OSError as error:
        raise RestorerError(f"Port {port} déjà utilisé par un autre programme : {error}") from error
    studio = server.RequestHandlerClass.studio
    url = f"http://127.0.0.1:{server.server_address[1]}"
    print(f"Interface ouverte : {url}\nGardez cette fenêtre ouverte. Ctrl+C pour quitter.")
    if open_browser:
        webbrowser.open(url + path)
    try:
        server.serve_forever()
    finally:
        if job := studio.active:
            studio.cancel(job.id)
            for _ in range(50):
                if studio.active is None:
                    break
                threading.Event().wait(0.1)
        server.server_close()
