from __future__ import annotations

import argparse
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from clip_restorer import RestorerError
from clip_restorer.analysis import (
    Analysis,
    Shot,
    Source,
    blockiness,
    build_shots,
    crop_from_peaks,
    find_cuts,
    noise_level,
    parse_probe,
)
from clip_restorer.cli import build_parser, clock, main, parse_strength, parse_time
from clip_restorer.engine import Render, encode_command, job_payload, output_frames
from clip_restorer.plan import build_plan
from clip_restorer.settings import Tools

TOOLS = Tools(Path("vspipe"), Path("vsmlrt"), Path("span.onnx"), Path("cache"), "ffmpeg", "ffprobe")


def make_source(**changes) -> Source:
    values = {
        "path": "clip.mp4", "width": 854, "height": 480, "fps_num": 25, "fps_den": 1, "variable_fps": False,
        "duration": 4.0, "video_start": 0.0, "sar": 1.0, "matrix": "709", "full_range": False,
        "interlaced": False, "audio_codec": "aac",
    }  # fmt: skip
    return Source(**{**values, **changes})


def make_analysis(shots=None, crop=None, **changes) -> Analysis:
    source = make_source(**changes)
    return Analysis(source, 100, crop or (0, 0, source.width, source.height), shots or [Shot(0, 100, 0.0)])


def probe_payload(**video) -> dict:
    base = {"codec_type": "video", "width": 640, "height": 480, "r_frame_rate": "25/1", "avg_frame_rate": "25/1"}
    return {"streams": [{**base, **video}, {"codec_type": "audio", "codec_name": "opus"}], "format": {"duration": "4"}}


def test_probe_reads_format_and_defaults_unknown_sd_color_to_bt601() -> None:
    source = parse_probe(probe_payload(), Path("a.mp4"))
    assert (source.matrix, source.audio_codec, source.duration) == ("170m", "opus", 4.0)
    assert parse_probe(probe_payload(color_space="bt709"), Path("a.mp4")).matrix == "709"
    assert parse_probe(probe_payload(height=720), Path("a.mp4")).matrix == "709"


def test_probe_regularises_variable_frame_rate_only() -> None:
    steady = parse_probe(probe_payload(r_frame_rate="24000/1001", avg_frame_rate="479000/19977"), Path("a.mp4"))
    assert (steady.fps_num, steady.fps_den, steady.variable_fps) == (24000, 1001, False)
    assert parse_probe(probe_payload(r_frame_rate="60/1", avg_frame_rate="25/1"), Path("a.mp4")).variable_fps


def test_probe_refuses_unsupported_sources() -> None:
    for payload in ({"streams": []}, probe_payload(color_transfer="smpte2084"),
                    probe_payload(side_data_list=[{"rotation": -90}])):  # fmt: skip
        with pytest.raises(RestorerError):
            parse_probe(payload, Path("a.mp4"))


def test_cuts_found_but_steady_motion_ignored() -> None:
    differences = np.full(60, 3.0)
    differences[29] = 60
    assert find_cuts(differences) == [0, 30]
    assert find_cuts(np.full(60, 25.0)) == [0]


def test_blockiness_separates_block_grid_from_smooth_image() -> None:
    ramp = np.add.outer(np.arange(96), np.arange(128)).astype(np.uint8)
    blocky = np.kron(np.random.default_rng(1).integers(90, 110, (12, 16)), np.ones((8, 8))).astype(np.uint8)
    area = (0, 0, 128, 96)
    assert abs(blockiness(ramp, area)) < 0.05
    assert blockiness(blocky, area) > 1


def test_crop_is_even_and_refuses_doubtful_result() -> None:
    rows, columns = np.zeros(480), np.zeros(854)
    rows[11:470] = columns[7:849] = 200
    assert crop_from_peaks(rows, columns) == (8, 12, 840, 458)
    assert crop_from_peaks(np.zeros(480), columns) == (0, 0, 854, 480)
    columns[:] = 0
    columns[400:450] = 200
    assert crop_from_peaks(rows, columns) == (0, 0, 854, 480)


def test_shots_cover_every_frame_with_their_own_score() -> None:
    assert build_shots([0, 24], 48, [(0, 0.1, 2.0), (12, 0.3, 4.0), (24, None, None), (36, 0.5, None)]) == [
        Shot(0, 24, 0.2, 3.0),
        Shot(24, 48, 0.5),
    ]


def test_plan_deblocks_only_heavy_shots_and_merges_neighbours() -> None:
    shots = [Shot(0, 20, 0.0), Shot(20, 40, 0.3), Shot(40, 60, 0.5), Shot(60, 100, 0.1)]
    assert build_plan(make_analysis(shots)).deblock_ranges == [(20, 60)]
    assert build_plan(make_analysis(shots), deblock="jamais").deblock_ranges == []
    assert build_plan(make_analysis(shots), deblock="toujours").deblock_ranges == [(0, 100)]


def test_noise_level_measures_added_noise_and_skips_black_frames() -> None:
    noise = np.random.default_rng(1).normal(0, 5, (240, 320))
    assert noise_level(np.full((240, 320), 120, np.uint8)) == 0
    assert noise_level((120 + noise).astype(np.uint8)) == pytest.approx(5, abs=0.5)
    assert noise_level(np.zeros((240, 320), np.uint8)) is None


def test_plan_denoises_noisy_shots_and_loads_a_single_cleaner() -> None:
    shots = [Shot(0, 30, 0.5, 0.4), Shot(30, 60, 0.5, 4.0), Shot(60, 100, 0.0, 40.0)]
    plan = build_plan(make_analysis(shots))
    assert plan.denoise_ranges == [(30, 60, 8.2), (60, 100, 50.0)]
    assert plan.deblock_ranges == []
    never = build_plan(make_analysis(shots), denoise=0.0)
    assert (never.denoise_ranges, never.deblock_ranges) == ([], [(0, 60)])
    forced = build_plan(make_analysis(shots), denoise=6.0)
    assert (forced.denoise_ranges, forced.deblock_ranges) == ([(0, 100, 6.0)], [])
    always = build_plan(make_analysis(shots), deblock="toujours")
    assert (always.denoise_ranges, always.deblock_ranges) == ([], [(0, 100)])


def test_strength_option() -> None:
    assert [parse_strength(t) for t in ("auto", "0", "7,5")] == [None, 0, 7.5]
    for bad in ("fort", "60", "-1"):
        with pytest.raises(argparse.ArgumentTypeError):
            parse_strength(bad)


@pytest.mark.parametrize(
    ("size", "sar", "expected"),
    [((854, 480), 1.0, (1920, 1080)), ((640, 480), 1.0, (1440, 1080)), ((854, 360), 1.0, (1920, 810)),
     ((720, 576), 64 / 45, (1920, 1080))],
)  # fmt: skip
def test_output_keeps_shape_inside_frame(size, sar, expected) -> None:
    analysis = make_analysis(width=size[0], height=size[1], sar=sar)
    assert build_plan(analysis).output_size == expected


def test_1080_source_needs_real_height_and_then_skips_deblocking() -> None:
    analysis = make_analysis([Shot(0, 100, 0.9)], (240, 0, 1440, 1080), width=1920, height=1080)
    with pytest.raises(RestorerError, match="hauteur-reelle"):
        build_plan(analysis)
    plan = build_plan(analysis, real_height=480)
    assert (plan.work_size, plan.output_size, plan.deblock_ranges) == ((640, 480), (1440, 1080), [])
    with pytest.raises(RestorerError):
        build_plan(analysis, real_height=2000)


def test_audio_is_copied_only_when_safe() -> None:
    def audio(codec: str, name: str, start: int = 0) -> str:
        cmd = encode_command(TOOLS, make_analysis(audio_codec=codec), Render(Path(name), start, 100), Path("p"))
        return cmd[cmd.index("-c:a") + 1]

    assert audio("aac", "a.mp4") == "copy"
    assert audio("opus", "a.mp4") == "aac"
    assert audio("opus", "a.mkv") == "copy"
    assert audio("aac", "a.mp4", start=10) == "aac"


def test_audio_follows_segment_and_stream_offset() -> None:
    analysis = make_analysis(video_start=0.5)
    cmd = encode_command(TOOLS, analysis, Render(Path("a.mp4"), 50, 75), Path("p"))
    assert (cmd[cmd.index("-ss") + 1], cmd[cmd.index("-t") + 1]) == ("2.500000", "1.000000")
    silent = encode_command(TOOLS, make_analysis(audio_codec=None), Render(Path("a.mp4"), 0, 100), Path("p"))
    assert "-c:a" not in silent


def test_job_payload_matches_what_the_script_reads(tmp_path: Path) -> None:
    import re

    clip = tmp_path / "é clip.mp4"
    clip.write_bytes(b"x")
    analysis = make_analysis(path=str(clip))
    payload = job_payload(TOOLS, analysis, build_plan(analysis), Render(tmp_path / "o.mp4", 0, 100))
    script = Path("src/clip_restorer/pipeline.vpy").read_text(encoding="utf-8")
    assert set(re.findall(r'J\["(\w+)"\]', script)) | set(re.findall(r"J\['(\w+)'\]", script)) == set(payload)


def test_time_formats() -> None:
    assert [parse_time(t) for t in ("75", "1:15", "0:01:15,5")] == [75, 75, 75.5]
    for bad in ("abc", "-3", "1:2:3:4"):
        with pytest.raises(argparse.ArgumentTypeError):
            parse_time(bad)
    assert (clock(75), clock(3700)) == ("1 min 15 s", "1 h 01")


def test_never_overwrites_without_asking(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setattr("clip_restorer.cli.find_tools", lambda: TOOLS)
    source, output = tmp_path / "a.mp4", tmp_path / "b.mp4"
    source.write_bytes(b"s")
    output.write_bytes(b"keep")
    assert main(["restaurer", str(source), "-o", str(output)]) == 1
    assert main(["restaurer", str(source), "-o", str(source), "--ecraser"]) == 1
    assert output.read_bytes() == b"keep" and "existe déjà" in capsys.readouterr().err


def test_parser_defaults() -> None:
    args = build_parser().parse_args(["apercu", "a.mp4", "--debut", "1:15"])
    assert (args.debut, args.duree, args.hauteur, args.deblocage) == (75, 6, 1080, "auto")


def test_double_fps_doubles_frames_but_not_audio_length(tmp_path: Path) -> None:
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"x")
    analysis = make_analysis([Shot(0, 40, 0.0), Shot(40, 100, 0.0)], path=str(video))
    plan = build_plan(analysis, double_fps=True)
    render = Render(Path("o.mp4"), 25, 75)
    payload = job_payload(TOOLS, analysis, plan, render)
    assert (payload["double_fps"], payload["cuts"], output_frames(plan, render)) == (True, [39, 99], 100)
    command = encode_command(TOOLS, analysis, render, Path("p.mp4"))
    assert command[command.index("-t") + 1] == "2.000000"
    assert output_frames(build_plan(analysis), render) == 50


def test_double_fps_refuses_already_smooth_sources() -> None:
    assert build_plan(make_analysis(fps_num=30000, fps_den=1001), double_fps=True).double_fps
    with pytest.raises(RestorerError, match="50 images/s"):
        build_plan(make_analysis(fps_num=50), double_fps=True)
