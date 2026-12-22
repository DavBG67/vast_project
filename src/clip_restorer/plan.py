"""Transforme le diagnostic en réglages concrets pour le moteur."""

from __future__ import annotations

from dataclasses import dataclass

from clip_restorer import RestorerError
from clip_restorer.analysis import Analysis

# Mesures du banc d'essai : sources propres < 0,1 ; très compressées > 0,25.
HEAVY_BLOCKS = 0.25
DPIR_STRENGTH = 25.0
# Bruit : clips YouTube habituels < 0,8 ; bruit ajouté léger 4,5.
VISIBLE_NOISE = 1.5
MAX_DENOISE = 50.0
MAX_NATIVE_HEIGHT = 900
# Au-delà, la vidéo est déjà fluide (50 ou 60 images/s).
MAX_DOUBLED_FPS = 31


@dataclass(frozen=True)
class Plan:
    crop: tuple[int, int, int, int]
    work_size: tuple[int, int]  # taille envoyée au modèle
    output_size: tuple[int, int]
    deblock_ranges: list[tuple[int, int]]
    denoise_ranges: list[tuple[int, int, float]]
    grain: float
    double_fps: bool = False


def _even(value: float) -> int:
    return max(2, round(value / 2) * 2)


def denoise_strength(noise: float) -> float:
    """Meilleurs dosages mesurés : 8 pour un bruit de 4, 30 pour un bruit de 11."""
    return round(min(MAX_DENOISE, noise * (1.7 + 0.085 * noise)), 1)


def build_plan(
    analysis: Analysis,
    *,
    target_height: int = 1080,
    real_height: int | None = None,
    crop: bool = True,
    deblock: str = "auto",
    denoise: float | None = None,
    grain: float = 4.0,
    double_fps: bool = False,
) -> Plan:
    source = analysis.source
    if real_height is not None and not 144 <= real_height <= source.height:
        raise RestorerError(f"--hauteur-reelle doit être comprise entre 144 et {source.height}.")
    if real_height is None and source.height > MAX_NATIVE_HEIGHT:
        raise RestorerError(
            f"La source fait {source.height} lignes. Si c'est une ancienne vidéo déjà agrandie, indiquez sa taille "
            "d'origine, par exemple --hauteur-reelle 480. Un vrai 1080p n'a rien à gagner avec cet outil."
        )
    fps = source.fps_num / source.fps_den
    if double_fps and fps > MAX_DOUBLED_FPS:
        raise RestorerError(f"La vidéo est déjà à {fps:.0f} images/s : le doublement est réservé aux clips à 30 ou moins.")
    area = analysis.crop if crop else (0, 0, source.width, source.height)
    _, _, width, height = area
    ratio = (real_height or source.height) / source.height
    work = (_even(width * ratio), _even(height * ratio)) if ratio < 1 else (width, height)

    # L'image utile remplit un cadre 16:9 de la hauteur demandée, sans déformation.
    shown_width = width * source.sar
    scale = min(target_height * 16 / 9 / shown_width, target_height / height)
    output = (_even(shown_width * scale), _even(height * scale))

    # denoise : None = automatique, 0 = jamais, sinon force imposée à toute la vidéo.
    # Après réduction, ni le bruit ni la grille de blocs mesurés ne sont encore valables.
    noisy: list[tuple[int, int, float]] = []
    if denoise:
        noisy = [(0, analysis.frames, min(MAX_DENOISE, denoise))]
    elif denoise is None and ratio == 1:
        noisy = [
            (shot.start, shot.end, denoise_strength(shot.noise))
            for shot in analysis.shots
            if shot.noise >= VISIBLE_NOISE
        ]
    ranges: list[tuple[int, int]] = []
    # Deux nettoyeurs plus SPAN saturent 6 Go de mémoire graphique : un seul par vidéo.
    if denoise:
        pass  # la force imposée l'emporte
    elif deblock == "toujours":
        noisy, ranges = [], [(0, analysis.frames)]
    elif deblock == "auto" and ratio == 1 and not noisy:
        for shot in analysis.shots:
            if shot.blockiness < HEAVY_BLOCKS:
                continue
            if ranges and ranges[-1][1] == shot.start:
                ranges[-1] = (ranges[-1][0], shot.end)
            else:
                ranges.append((shot.start, shot.end))
    return Plan(area, work, output, ranges, noisy, grain, double_fps)
