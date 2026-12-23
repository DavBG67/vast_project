"""Ligne de commande : analyser, apercu, restaurer."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from clip_restorer import RestorerError
from clip_restorer.analysis import Analysis, analyze
from clip_restorer.engine import Render, render_clip
from clip_restorer.plan import HEAVY_BLOCKS, VISIBLE_NOISE, Plan, build_plan
from clip_restorer.settings import default_video_dir, find_tools


def parse_time(text: str) -> float:
    try:
        parts = [float(p) for p in text.replace(",", ".").split(":")]
    except ValueError:
        parts = []
    if not 1 <= len(parts) <= 3 or any(p < 0 for p in parts):
        raise argparse.ArgumentTypeError(f"temps invalide : {text} (exemples : 75, 1:15, 0:01:15)")
    return sum(value * 60**power for power, value in enumerate(reversed(parts)))


def parse_strength(text: str) -> float | None:
    if text == "auto":
        return None
    try:
        value = float(text.replace(",", "."))
    except ValueError:
        value = -1
    if not 0 <= value <= 50:
        raise argparse.ArgumentTypeError(f"force invalide : {text} (auto, 0, ou 1 à 50)")
    return value


def clock(seconds: float) -> str:
    minutes, rest = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours} h {minutes:02d}" if hours else f"{minutes} min {rest:02d} s"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="restaurer", description="Restauration locale de clips vidéo.")
    commands = parser.add_subparsers(dest="command")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("video", type=Path)
    common.add_argument("--hauteur-reelle", type=int, help="taille d'origine d'une vidéo déjà agrandie (ex. 480)")
    common.add_argument("--hauteur", type=int, default=1080, choices=(720, 1080, 1440), help="hauteur de sortie")
    common.add_argument("--deblocage", default="auto", choices=("auto", "toujours", "jamais"))
    common.add_argument("--debruitage", type=parse_strength, default=None, help="auto (défaut), 0 = jamais, ou force 1-50")
    common.add_argument("--grain", type=float, default=4.0, help="0 = aucun (défaut : 4)")
    common.add_argument("--doubler-fps", action="store_true", help="créer une image intermédiaire entre deux images")
    common.add_argument("--garder-bandes", action="store_true", help="ne pas couper les bandes noires")
    commands.add_parser("analyser", parents=[common], help="diagnostic seul")
    writing = argparse.ArgumentParser(add_help=False)
    writing.add_argument("-o", "--sortie", type=Path)
    writing.add_argument("--codec", default="h264", choices=("h264", "hevc"), help="hevc = 10 bits")
    writing.add_argument("--crf", type=int, default=17, choices=range(10, 31), metavar="10-30")
    writing.add_argument("--ecraser", action="store_true", help="remplacer un résultat existant")
    preview = commands.add_parser("apercu", parents=[common, writing], help="avant/après sur quelques secondes")
    preview.add_argument("--debut", type=parse_time, default=None, help="ex. 1:15 (défaut : milieu)")
    preview.add_argument("--duree", type=parse_time, default=6.0)
    preview.add_argument("--sans-comparaison", action="store_true", help="résultat plein cadre")
    commands.add_parser("restaurer", parents=[common, writing], help="vidéo entière")
    page = commands.add_parser("interface", help="page locale dans le navigateur (par défaut)")
    page.add_argument("--dossier", type=Path, default=None, help="dossier des vidéos")
    page.add_argument("--port", type=int, default=8770)
    page.add_argument("--sans-navigateur", action="store_true")
    compare = commands.add_parser("comparer", help="original et version restaurée, synchronisés à l'image près")
    compare.add_argument("video", type=Path, nargs="?", help="vidéo originale (sinon, à déposer dans la page)")
    compare.add_argument("version", type=Path, nargs="?", help="défaut : la dernière restauration de cette vidéo")
    compare.add_argument("--port", type=int, default=8770)
    return parser


def describe(analysis: Analysis, plan: Plan) -> str:
    source, fps = analysis.source, analysis.source.fps_num / analysis.source.fps_den
    width, height = plan.crop[2:]
    heavy = sum(end - start for start, end in plan.deblock_ranges)
    noisy = sum(end - start for start, end, _ in plan.denoise_ranges)
    noise = max((s.noise for s in analysis.shots), default=0.0)
    worst = max((s.blockiness for s in analysis.shots), default=0.0)
    lines = [
        f"Source      : {source.width}x{source.height}, {fps:.3f} images/s, {analysis.frames} images",
        f"Plans       : {len(analysis.shots)}",
        f"Bandes      : {'aucune' if (width, height) == (source.width, source.height) else f'coupées, reste {width}x{height}'}",
        f"Compression : pire plan à {worst:.2f} (seuil de déblocage {HEAVY_BLOCKS})",
        f"Bruit       : pire plan à {noise:.1f} (seuil de débruitage {VISIBLE_NOISE})",
        f"Nettoyage   : déblocage sur {heavy} images, débruitage sur {noisy}, total {analysis.frames}",
        f"Traitement  : {plan.work_size[0]}x{plan.work_size[1]} -> {plan.output_size[0]}x{plan.output_size[1]}",
    ]
    if plan.double_fps:
        lines.append(f"Fluidité    : {fps:.3f} -> {2 * fps:.3f} images/s")
    if source.variable_fps:
        lines.append(f"Attention   : cadence variable, régularisée à {fps:.3f} images/s")
    if source.interlaced:
        lines.append("Attention   : vidéo entrelacée, non corrigée par cet outil")
    return "\n".join(lines)


def show_progress(done: int, total: int, seconds: float) -> None:
    speed = done / seconds if seconds else 0
    left = clock((total - done) / speed) if speed else "?"
    print(f"\r  {done}/{total} images  {speed:.1f} img/s  reste {left}      ", end="", flush=True)


def run(args: argparse.Namespace) -> None:
    tools = find_tools()
    output = None
    if args.command != "analyser":
        suffix = "restaure" if args.command == "restaurer" else "apercu"
        output = (args.sortie or args.video.with_name(f"{args.video.stem}-{suffix}.mp4")).resolve()
        if output.suffix.lower() not in {".mp4", ".mkv"}:
            raise RestorerError("La sortie doit être un fichier .mp4 ou .mkv.")
        if output == args.video.resolve():
            raise RestorerError("La sortie ne peut pas remplacer la source.")
        if output.exists() and not args.ecraser:
            raise RestorerError(f"{output} existe déjà (ajoutez --ecraser pour le remplacer).")
    print("Analyse...", flush=True)
    analysis = analyze(tools, args.video)
    plan = build_plan(
        analysis,
        target_height=args.hauteur,
        real_height=args.hauteur_reelle,
        crop=not args.garder_bandes,
        deblock=args.deblocage,
        denoise=args.debruitage,
        grain=max(0.0, args.grain),
        double_fps=args.doubler_fps,
    )
    print(describe(analysis, plan))
    if output is None:
        return
    start, end, compare = 0, analysis.frames, ""
    if args.command == "apercu":
        fps = analysis.source.fps_num / analysis.source.fps_den
        length = max(1, round(args.duree * fps))
        start = round(args.debut * fps) if args.debut is not None else max(0, (analysis.frames - length) // 2)
        if start >= analysis.frames:
            raise RestorerError("--debut dépasse la fin de la vidéo.")
        end, compare = min(analysis.frames, start + length), "" if args.sans_comparaison else "cote"
    render = Render(output, start, end, compare, args.codec, args.crf)
    seconds = render_clip(tools, analysis, plan, render, show_progress)
    print(f"\nTerminé en {clock(seconds)} : {output}")


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    args = build_parser().parse_args((sys.argv[1:] if argv is None else argv) or ["interface"])
    try:
        if args.command == "interface":
            from clip_restorer.web import serve

            serve(find_tools(), args.dossier or default_video_dir(), args.port, not args.sans_navigateur)
        elif args.command == "comparer":
            from clip_restorer.web import compare_path, serve

            path = compare_path(args.video, args.version)
            folder = args.video.resolve().parent if args.video else default_video_dir()
            serve(find_tools(), folder, args.port, True, path)
        else:
            run(args)
    except RestorerError as error:
        print(f"\nErreur : {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nInterrompu, fichier partiel supprimé.", file=sys.stderr)
        return 130
    return 0
