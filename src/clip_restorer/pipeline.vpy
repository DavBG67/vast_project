# Exécuté par vspipe ; reçoit le chemin d'un fichier JSON dans la variable « job ».
import json
import os
import sys
from statistics import median

import vapoursynth as vs

core = vs.core
core.num_threads = 4
with open(job, encoding="utf-8") as handle:  # noqa: F821
    J = json.load(handle)
sys.path.append(J["vsmlrt_dir"])
import vsmlrt  # noqa: E402
from vsmlrt import DPIR, Backend, DPIRModel, RIFEMerge, RIFEModel  # noqa: E402

rate = {"fpsnum": J["fps"][0], "fpsden": J["fps"][1]} if J["variable_fps"] else {}
clip = core.ffms2.Source(J["source"], cachefile=J["index"], **rate)
if abs(clip.num_frames - J["frames"]) > 2:
    raise RuntimeError(f"Nombre d'images incohérent : {clip.num_frames} au lieu de {J['frames']}")
# ffms2 déduit parfois une cadence fausse (fichiers mal coupés), ce qui décalerait le son.
clip = core.std.AssumeFPS(clip, fpsnum=J["fps"][0], fpsden=J["fps"][1])
left, top, width, height = J["crop"]
rgb = core.resize.Bicubic(
    clip, format=vs.RGBS, matrix_in_s=J["matrix"], range_in_s="full" if J["full_range"] else "limited"
)
rgb = core.std.CropAbs(rgb, width, height, left, top)
source = rgb
if [width, height] != J["work_size"]:
    rgb = core.resize.Bicubic(rgb, *J["work_size"], filter_param_a=0, filter_param_b=0.5)


def dpir(node, model, strength):
    """strength : nombre 0-255, ou clip GRAYS 0-1 de la taille complétée à un multiple de 8."""
    right, bottom = -node.width % 8, -node.height % 8
    size = (node.width + right, node.height + bottom)
    padded = core.resize.Point(node, *size, src_width=size[0], src_height=size[1])
    # Au-delà de 480p, l'image entière sature 6 Go de mémoire graphique : on la traite en 4 tuiles.
    options = {"backend": Backend.ORT_DML()}
    if size[0] * size[1] > 600_000:
        tile, overlap = vsmlrt.calc_tilesize(
            tiles=2, tilesize=None, width=size[0], height=size[1], multiple=8, overlap_w=16, overlap_h=16
        )
        options.update(tilesize=tile, overlap=overlap)
    if isinstance(strength, vs.VideoNode):
        # DPIR() exige le plugin akarin pour une force variable : on appelle le modèle directement.
        network = os.path.join(vsmlrt.models_path, "dpir", f"{model.name}.onnx")
        cleaned = vsmlrt.inference([core.std.Limiter(padded), strength], network, **options)
    else:
        cleaned = DPIR(padded, strength=strength, model=model, **options)
    return core.std.Crop(cleaned, right=right, bottom=bottom)


def splice(base, pieces):
    """Remplace dans base les intervalles (début, fin, clip) par les images du clip donné."""
    parts, position = [], 0
    for first, last, clean in sorted(pieces, key=lambda piece: piece[0]):
        last = min(last, base.num_frames)
        if first >= last:
            continue
        if first > position:
            parts.append(base[position:first])
        parts.append(clean[first:last])
        position = last
    if position < base.num_frames:
        parts.append(base[position:])
    return core.std.Splice(parts)


pieces = []
if J["deblock_ranges"]:
    clean = dpir(rgb, DPIRModel.drunet_deblocking_color, J["dpir_strength"])
    pieces += [(first, last, clean) for first, last in J["deblock_ranges"]]
if J["denoise_ranges"]:
    # Une seule instance du modèle : la force varie d'un plan à l'autre grâce à un clip.
    flat = core.std.BlankClip(rgb, width=rgb.width + -rgb.width % 8, height=rgb.height + -rgb.height % 8, format=vs.GRAYS)
    levels = [
        (first, last, core.std.BlankClip(flat, color=strength / 255, keep=True))
        for first, last, strength in J["denoise_ranges"]
    ]
    clean = dpir(rgb, DPIRModel.drunet_color, splice(flat, levels))
    pieces += [(first, last, clean) for first, last, _ in J["denoise_ranges"]]
if pieces:
    rgb = splice(rgb, pieces)

start, end = J["segment"]
rgb, source = rgb[start:end], source[start:end]
big = vsmlrt.inference(core.std.Limiter(rgb), J["span_model"], backend=Backend.ORT_DML())


# Écart moyen (0-1) entre deux images voisines. Au-dessus : coupe ou flash, le mélange serait une bouillie.
# En dessous : images identiques, inutile de solliciter la carte graphique.
SAME, TOO_DIFFERENT = 0.0005, 0.20
# Un saut isolé (coupe manquée à l'analyse, flash) dépasse nettement les écarts des images voisines.
JUMP, JUMP_RATIO, AROUND = 0.04, 2.2, 6


def following(node):
    """Chaque image remplacée par la suivante ; la dernière reste en place."""
    return node[1:] + node[-1] if node.num_frames > 1 else node


def double_fps(node, guide):
    """Insère après chaque image une image intermédiaire créée par RIFE, sauf aux changements de plan."""
    right, bottom = -node.width % 32, -node.height % 32
    size = (node.width + right, node.height + bottom)
    padded = core.std.Limiter(core.resize.Point(node, *size, src_width=size[0], src_height=size[1]))
    half = core.std.BlankClip(padded, format=vs.GRAYS, color=0.5, keep=True)
    created = RIFEMerge(padded, following(padded), half, model=RIFEModel.v4_6, backend=Backend.ORT_DML())
    created = core.std.Crop(created, right=right, bottom=bottom)
    small = core.resize.Bilinear(guide, 320, 180, format=vs.GRAY8, matrix_s="709")
    measured = core.std.PlaneStats(small, following(small))
    cuts = {cut - start for cut in J["cuts"]}
    reach = min(AROUND, node.num_frames - 1)
    shifts = [0, *(k for k in range(-reach, reach + 1) if k)]

    def shifted(k):
        if k > 0:
            return measured[k:] + measured[-1] * k
        return measured[0] * -k + measured[:k] if k else measured

    def choose(n, f):
        difference, *others = [frame.props["PlaneStatsDiff"] for frame in (f if isinstance(f, list) else [f])]
        # La dernière image n'a pas de suivante : son écart ne compte pas.
        near = [value for k, value in zip(shifts[1:], others, strict=True) if 0 <= n + k < node.num_frames - 1]
        jump = difference > JUMP and near and difference > JUMP_RATIO * median(near)
        usable = SAME < difference < TOO_DIFFERENT and n not in cuts and not jump
        return created if usable else node

    chosen = core.std.FrameEval(node, choose, prop_src=[shifted(k) for k in shifts], clip_src=[created, node])
    return core.std.Interleave([node, chosen])


if J["double_fps"]:
    # Après l'agrandissement, à la plus petite des deux tailles : SPAN ne traite que les vraies images.
    if big.height > J["output_size"][1]:
        big = core.resize.Lanczos(big, *J["output_size"])
    big = double_fps(big, source)
    source = core.std.Interleave([source, source])


def finish(node, deband):
    node = core.resize.Lanczos(
        core.std.Limiter(node), *J["output_size"], format=vs.YUV420P16, matrix_s="709", range_s="limited"
    )
    if deband:
        node = core.placebo.Deband(node, planes=1, iterations=1, threshold=3.0, radius=16.0, grain=J["grain"])
        node = core.placebo.Deband(node, planes=6, iterations=1, threshold=3.0, radius=16.0, grain=0.0)
    return core.resize.Point(
        node,
        format=vs.YUV420P10 if J["ten_bits"] else vs.YUV420P8,
        dither_type="error_diffusion",
    )


out = finish(big, True)
if J["compare"] == "pile":
    out = core.std.StackVertical([finish(source, False), out])
elif J["compare"] == "cote":
    half = out.width // 4 * 2
    offset = (out.width - half) // 4 * 2
    before = core.std.CropAbs(finish(source, False), half, out.height, offset, 0)
    after = core.std.CropAbs(out, half, out.height, offset, 0)
    out = core.std.StackHorizontal([core.text.Text(before, "AVANT", 7, 3), core.text.Text(after, "APRES", 7, 3)])
out.set_output()
