"""Emplacements des outils, modifiables par variables d'environnement."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path

from clip_restorer import RestorerError

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Tools:
    vspipe: Path
    vsmlrt_dir: Path
    span_model: Path
    cache_dir: Path
    ffmpeg: str
    ffprobe: str


def default_video_dir() -> Path:
    chosen = Path(os.environ.get("CLIP_VIDEO_DIR") or r"K:\Video\videos")
    return chosen if chosen.is_dir() else ROOT / "video"


def find_tools() -> Tools:
    def path(variable: str, default: str | Path) -> Path:
        return Path(os.environ.get(variable) or default)

    tools = Tools(
        vspipe=path("CLIP_VSPIPE", shutil.which("vspipe") or r"K:\Video\VapourSynth\core\vspipe.exe"),
        vsmlrt_dir=path("CLIP_VSMLRT_DIR", r"K:\Video\vsmlrt"),
        span_model=path("CLIP_SPAN_MODEL", ROOT / "data" / "models" / "2xLiveActionV1_SPAN.onnx"),
        cache_dir=path("CLIP_CACHE_DIR", ROOT / "data" / "cache"),
        ffmpeg=shutil.which("ffmpeg") or "",
        ffprobe=shutil.which("ffprobe") or "",
    )
    missing = [
        label
        for label, found in (
            (f"vspipe ({tools.vspipe})", tools.vspipe.is_file()),
            (f"vsmlrt.py ({tools.vsmlrt_dir})", (tools.vsmlrt_dir / "vsmlrt.py").is_file()),
            (f"modèle SPAN ({tools.span_model})", tools.span_model.is_file()),
            ("ffmpeg", bool(tools.ffmpeg)),
            ("ffprobe", bool(tools.ffprobe)),
        )
        if not found
    ]
    if missing:
        raise RestorerError("Outils introuvables : " + ", ".join(missing))
    tools.cache_dir.mkdir(parents=True, exist_ok=True)
    return tools
