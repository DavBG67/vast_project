"""Diagnostic de la source : format, bandes noires, plans, blocs de compression et bruit."""

from __future__ import annotations

import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np

from clip_restorer import RestorerError
from clip_restorer.settings import Tools

ANALYSIS_VERSION = 2
SAMPLE_STEP = 12  # une image sur 12 est examinée en pleine résolution
THUMB = (160, 90)
MIN_SHOT_FRAMES = 8
BLACK_LEVEL = 40


@dataclass(frozen=True)
class Source:
    path: str
    width: int
    height: int
    fps_num: int
    fps_den: int
    variable_fps: bool
    duration: float
    video_start: float
    sar: float
    matrix: str
    full_range: bool
    interlaced: bool
    audio_codec: str | None


@dataclass(frozen=True)
class Shot:
    start: int
    end: int  # exclu
    blockiness: float
    noise: float = 0.0


@dataclass(frozen=True)
class Analysis:
    source: Source
    frames: int
    crop: tuple[int, int, int, int]  # gauche, haut, largeur, hauteur
    shots: list[Shot]


def _fraction(text: str | None, default: Fraction) -> Fraction:
    try:
        value = Fraction((text or "").replace(":", "/"))
    except (ValueError, ZeroDivisionError):
        return default
    return value if value > 0 else default


def parse_probe(payload: dict, path: Path) -> Source:
    streams = payload.get("streams", [])
    video = next(
        (s for s in streams if s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic")),
        None,
    )
    if video is None:
        raise RestorerError(f"Aucune piste vidéo dans {path}")
    if video.get("color_transfer") in {"smpte2084", "arib-std-b67"}:
        raise RestorerError("Les vidéos HDR ne sont pas prises en charge.")
    if any(abs(float(d.get("rotation", 0))) % 360 for d in video.get("side_data_list", [])):
        raise RestorerError("Les vidéos pivotées (téléphone) ne sont pas prises en charge.")
    height = int(video["height"])
    nominal = _fraction(video.get("r_frame_rate"), Fraction(25))
    average = _fraction(video.get("avg_frame_rate"), nominal)
    variable = abs(float(nominal / average) - 1) > 0.005
    # Cadence variable : on régularise à la cadence moyenne arrondie.
    fps = average.limit_denominator(1001) if variable else nominal
    space = video.get("color_space", "unknown")
    matrix = {"bt709": "709", "smpte170m": "170m", "bt470bg": "470bg"}.get(space, "709" if height > 576 else "170m")
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    duration = video.get("duration") or payload.get("format", {}).get("duration") or 0
    return Source(
        path=str(path),
        width=int(video["width"]),
        height=height,
        fps_num=fps.numerator,
        fps_den=fps.denominator,
        variable_fps=variable,
        duration=float(duration),
        video_start=float(video.get("start_time") or 0),
        sar=float(_fraction(video.get("sample_aspect_ratio"), Fraction(1))),
        matrix=matrix,
        full_range=video.get("color_range") == "pc",
        interlaced=video.get("field_order") in {"tt", "bb", "tb", "bt"},
        audio_codec=audio.get("codec_name") if audio else None,
    )


def probe(tools: Tools, path: Path) -> Source:
    run = subprocess.run(
        [tools.ffprobe, "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
        capture_output=True,
        check=False,
    )
    if run.returncode:
        raise RestorerError(f"Vidéo illisible : {run.stderr.decode('utf-8', 'replace').strip()}")
    return parse_probe(json.loads(run.stdout), path)


def _gray_frames(tools: Tools, source: Source, filters: list[str], width: int, height: int):
    chain = ([f"fps={source.fps_num}/{source.fps_den}"] if source.variable_fps else []) + filters
    cmd = [tools.ffmpeg, "-v", "error", "-i", source.path, "-map", "0:v:0", "-vf", ",".join(chain or ["null"])]
    cmd += ["-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    size = width * height
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=size) as process:
        while len(data := process.stdout.read(size)) == size:
            yield np.frombuffer(data, np.uint8).reshape(height, width)
    if process.returncode:
        raise RestorerError("FFmpeg n'a pas pu décoder toute la vidéo pendant l'analyse.")


def find_cuts(differences: np.ndarray) -> list[int]:
    """Indices des images qui ouvrent un plan ; differences[i] compare les images i et i+1."""
    cuts = [0]
    for i, value in enumerate(differences):
        around = np.concatenate([differences[max(0, i - 6) : i], differences[i + 1 : i + 7]])
        usual = float(np.median(around)) if around.size else 0.0
        if value > 12 and value > 3 * usual and i + 1 - cuts[-1] >= MIN_SHOT_FRAMES:
            cuts.append(i + 1)
    return cuts


def blockiness(frame: np.ndarray, area: tuple[int, int, int, int]) -> float:
    """Force de la grille 8x8 : sauts aux bords de blocs moins sauts ailleurs (0 = propre)."""
    left, top, width, height = area
    scores = []
    for image, low, high in (
        (frame, left, left + width),
        (frame.T, top, top + height),
    ):
        step = np.minimum(np.abs(np.diff(image.astype(np.float32), axis=1)), 12)
        jump = (step[:, 1:-1] - 0.5 * (step[:, :-2] + step[:, 2:])).mean(axis=0)
        position = np.arange(jump.size) + 2
        inside = (position > low + 4) & (position < high - 4)
        phases = [jump[inside & (position % 8 == k)] for k in range(8)]
        if any(p.size == 0 for p in phases):
            return 0.0
        means = np.array([p.mean() for p in phases])
        scores.append(means[0] - np.median(means))
    return float(np.mean(scores))


def noise_level(frame: np.ndarray) -> float | None:
    """Écart type du bruit (niveaux 0-255), estimé dans les zones les plus lisses."""
    f = frame.astype(np.float32)
    detail = (
        f[:-2, :-2] + f[:-2, 2:] + f[2:, :-2] + f[2:, 2:] + 4 * f[1:-1, 1:-1]
        - 2 * (f[:-2, 1:-1] + f[2:, 1:-1] + f[1:-1, :-2] + f[1:-1, 2:])
    )  # fmt: skip
    rows, columns = detail.shape[0] // 16, detail.shape[1] // 16

    def block_means(image: np.ndarray) -> np.ndarray:
        return image[: rows * 16, : columns * 16].reshape(rows, 16, columns, 16).mean(axis=(1, 3))

    light = block_means(f[1:-1, 1:-1])
    usable = (light > 35) & (light < 220)  # le bruit disparaît dans le noir et le blanc
    if usable.sum() < 50:
        return None
    return float(np.percentile(block_means(np.abs(detail))[usable], 25) * np.sqrt(np.pi / 2) / 6)


def crop_from_peaks(rows: np.ndarray, columns: np.ndarray) -> tuple[int, int, int, int]:
    """Zone jamais noire de toute la vidéo, alignée sur des nombres pairs."""
    height, width = rows.size, columns.size
    lit_rows, lit_columns = np.where(rows > BLACK_LEVEL)[0], np.where(columns > BLACK_LEVEL)[0]
    if lit_rows.size == 0 or lit_columns.size == 0:
        return 0, 0, width, height
    left, right = (int(lit_columns[0]) + 1) // 2 * 2, (int(lit_columns[-1]) + 1) // 2 * 2
    top, bottom = (int(lit_rows[0]) + 1) // 2 * 2, (int(lit_rows[-1]) + 1) // 2 * 2
    if right - left < width * 0.4 or bottom - top < height * 0.4:
        return 0, 0, width, height  # résultat douteux : ne rien couper
    return left, top, right - left, bottom - top


def _scan_shots(tools: Tools, source: Source) -> tuple[int, list[int]]:
    previous, count, differences = None, 0, []
    for frame in _gray_frames(tools, source, [f"scale={THUMB[0]}:{THUMB[1]}:flags=area"], *THUMB):
        current = frame.astype(np.int16)
        if previous is not None:
            differences.append(float(np.abs(current - previous).mean()))
        previous, count = current, count + 1
    return count, find_cuts(np.array(differences))


def _scan_quality(tools: Tools, source: Source):
    rows, columns = np.zeros(source.height, np.uint8), np.zeros(source.width, np.uint8)
    whole = (0, 0, source.width, source.height)
    samples = []
    select = [f"select='not(mod(n,{SAMPLE_STEP}))'"]
    for index, frame in enumerate(_gray_frames(tools, source, select, source.width, source.height)):
        # Le 98e centile ignore quelques pixels parasites dans les bandes noires.
        rows = np.maximum(rows, np.percentile(frame, 98, axis=1).astype(np.uint8))
        columns = np.maximum(columns, np.percentile(frame, 98, axis=0).astype(np.uint8))
        score = blockiness(frame, whole) if frame.std() > 12 else None  # images quasi unies ignorées
        samples.append((index * SAMPLE_STEP, score, noise_level(frame)))
    return crop_from_peaks(rows, columns), samples


def _median(values: list[float]) -> float:
    return round(float(np.median(values)), 3) if values else 0.0


def build_shots(cuts: list[int], frames: int, samples: list[tuple[int, float | None, float | None]]) -> list[Shot]:
    shots = []
    for start, end in zip(cuts, [*cuts[1:], frames], strict=True):
        inside = [sample for sample in samples if start <= sample[0] < end]
        blocks, noise = ([s[k] for s in inside if s[k] is not None] for k in (1, 2))
        shots.append(Shot(start, end, _median(blocks), _median(noise)))
    return shots


def cache_key(path: Path) -> str:
    stat = path.stat()
    text = f"{path}|{stat.st_size}|{stat.st_mtime_ns}|{ANALYSIS_VERSION}"
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def analyze(tools: Tools, path: Path) -> Analysis:
    path = path.resolve()
    if not path.is_file():
        raise RestorerError(f"Fichier introuvable : {path}")
    cached = tools.cache_dir / f"{cache_key(path)}.json"
    if cached.is_file():
        data = json.loads(cached.read_text(encoding="utf-8"))
        return Analysis(
            Source(**data["source"]), data["frames"], tuple(data["crop"]), [Shot(**s) for s in data["shots"]]
        )
    source = probe(tools, path)
    with ThreadPoolExecutor(2) as pool:
        shots_job = pool.submit(_scan_shots, tools, source)
        crop, samples = _scan_quality(tools, source)
        frames, cuts = shots_job.result()
    if frames == 0:
        raise RestorerError("Aucune image décodée.")
    result = Analysis(source, frames, crop, build_shots(cuts, frames, samples))
    cached.write_text(json.dumps(asdict(result), ensure_ascii=False, indent=1), encoding="utf-8")
    return result
