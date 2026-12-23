"""Lance vspipe et FFmpeg, suit la progression et livre un fichier complet ou rien."""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from clip_restorer import RestorerError
from clip_restorer.analysis import Analysis, cache_key
from clip_restorer.plan import DPIR_STRENGTH, Plan
from clip_restorer.settings import Tools

SCRIPT = Path(__file__).with_name("pipeline.vpy")
MP4_AUDIO_COPY = {"aac", "mp3", "ac3", "eac3"}
COLOR_TAGS = "setsar=1,setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709"
_PROGRESS = re.compile(r"Frame: (\d+)/(\d+)")


@dataclass(frozen=True)
class Render:
    output: Path
    start: int
    end: int
    compare: str = ""  # "", "cote" (moitiés côte à côte) ou "pile" (avant au-dessus, après en dessous)
    codec: str = "h264"
    crf: int = 17


def output_frames(plan: Plan, render: Render) -> int:
    return (render.end - render.start) * (2 if plan.double_fps else 1)


def job_payload(tools: Tools, analysis: Analysis, plan: Plan, render: Render) -> dict:
    source = analysis.source
    return {
        "source": source.path,
        "index": str(tools.cache_dir / f"{cache_key(Path(source.path))}.ffindex"),
        "vsmlrt_dir": str(tools.vsmlrt_dir),
        "span_model": str(tools.span_model),
        "fps": [source.fps_num, source.fps_den],
        "variable_fps": source.variable_fps,
        "frames": analysis.frames,
        "matrix": source.matrix,
        "full_range": source.full_range,
        "crop": list(plan.crop),
        "work_size": list(plan.work_size),
        "output_size": list(plan.output_size),
        "deblock_ranges": [list(r) for r in plan.deblock_ranges],
        "denoise_ranges": [list(r) for r in plan.denoise_ranges],
        "dpir_strength": DPIR_STRENGTH,
        "grain": plan.grain,
        "double_fps": plan.double_fps,
        "cuts": [shot.end - 1 for shot in analysis.shots],
        "segment": [render.start, render.end],
        "compare": render.compare,
        "ten_bits": render.codec == "hevc",
    }


def encode_command(tools: Tools, analysis: Analysis, render: Render, partial: Path) -> list[str]:
    source = analysis.source
    fps = source.fps_num / source.fps_den
    whole = render.start == 0 and render.end == analysis.frames
    cmd = [tools.ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", "-"]
    if source.audio_codec:
        # L'image démarre à 0 dans le tube : on décale l'audio d'autant.
        offset = source.video_start + render.start / fps
        cmd += ["-ss", f"{offset:.6f}"] if offset > 0 else []
        cmd += [] if whole else ["-t", f"{(render.end - render.start) / fps:.6f}"]
        cmd += ["-i", source.path, "-map", "0:v:0", "-map", "1:a:0"]
        copy = whole and (render.output.suffix.lower() == ".mkv" or source.audio_codec in MP4_AUDIO_COPY)
        cmd += ["-c:a", "copy"] if copy else ["-c:a", "aac", "-b:a", "256k"]
    if render.codec == "hevc":
        cmd += ["-c:v", "libx265", "-preset", "medium", "-crf", str(render.crf), "-x265-params", "log-level=error"]
        cmd += ["-tag:v", "hvc1"]
    else:
        cmd += ["-c:v", "libx264", "-preset", "slow", "-crf", str(render.crf), "-tune", "film"]
    cmd += ["-vf", COLOR_TAGS]
    if render.output.suffix.lower() == ".mp4":
        cmd += ["-movflags", "+faststart"]
    return [*cmd, str(partial)]


def _stop(*processes: subprocess.Popen) -> None:
    for process in processes:
        if process.poll() is None:
            process.kill()
        process.wait()


def _count_frames(tools: Tools, path: Path) -> int:
    run = subprocess.run(
        [tools.ffprobe, "-v", "error", "-select_streams", "v:0", "-count_packets"]
        + ["-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    digits = re.search(r"\d+", run.stdout)
    return int(digits.group()) if digits else 0


def render_clip(
    tools: Tools,
    analysis: Analysis,
    plan: Plan,
    render: Render,
    on_progress: Callable[[int, int, float], None] = lambda done, total, seconds: None,
    on_start: Callable[[Callable[[], None]], None] = lambda cancel: None,
) -> float:
    """Produit le fichier et renvoie la durée du traitement en secondes.

    on_start reçoit une fonction qui interrompt le rendu depuis un autre fil.
    """
    render.output.parent.mkdir(parents=True, exist_ok=True)
    partial = render.output.with_name(f"{render.output.stem}.partiel{render.output.suffix}")
    began = time.monotonic()
    tail: list[str] = []
    with tempfile.TemporaryDirectory(dir=tools.cache_dir) as folder:
        job = Path(folder) / "job.json"
        job.write_text(json.dumps(job_payload(tools, analysis, plan, render)), encoding="utf-8")
        with (Path(folder) / "ffmpeg.log").open("w+b") as log:
            pipe = subprocess.Popen(
                [str(tools.vspipe), "-c", "y4m", "-p", "-a", f"job={job}", str(SCRIPT), "-"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            encoder = subprocess.Popen(
                encode_command(tools, analysis, render, partial), stdin=pipe.stdout, stderr=log
            )
            pipe.stdout.close()
            try:
                on_start(pipe.kill)
                pending = b""
                while chunk := pipe.stderr.read1(4096):
                    *lines, pending = re.split(rb"[\r\n]+", pending + chunk)
                    for line in (raw.decode("utf-8", "replace") for raw in lines):
                        if match := _PROGRESS.search(line):
                            on_progress(int(match[1]), int(match[2]), time.monotonic() - began)
                        elif line.strip() and not line.startswith(("vstrt:", "Warning: Failed to load")):
                            tail = [*tail[-14:], line]
                codes = pipe.wait(), encoder.wait()
            except BaseException:
                _stop(pipe, encoder)
                partial.unlink(missing_ok=True)
                raise
            if any(codes):
                log.seek(0)
                details = "\n".join([*tail, log.read().decode("utf-8", "replace")[-1500:]]).strip()
                partial.unlink(missing_ok=True)
                raise RestorerError(f"Le traitement a échoué :\n{details}")
    expected, written = output_frames(plan, render), _count_frames(tools, partial)
    if written != expected:
        partial.unlink(missing_ok=True)
        raise RestorerError(f"Fichier incomplet : {written} images écrites sur {expected}.")
    partial.replace(render.output)
    return time.monotonic() - began
