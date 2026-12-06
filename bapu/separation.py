"""Run supported source separation models with local, verified weights."""

from dataclasses import dataclass
from fractions import Fraction
from math import ceil
from pathlib import Path

import numpy as np

from bapu.audio import AudioError, decode
from bapu.models import selected_models, valid

SAMPLE_RATE = 44100
DEMUCS_TRACKS = ("vocals", "drums", "bass", "guitar", "piano", "other")


@dataclass(frozen=True)
class SeparationMode:
    title: str
    model_id: str
    tracks: tuple[str, ...]


MODES = {
    "six": SeparationMode("Demucs · 六轨", "demucs", DEMUCS_TRACKS),
    "melband": SeparationMode("MelBandRoFormer · 人声和伴奏", "melband", ("vocals", "accompaniment")),
    "vocals": SeparationMode("Demucs · 人声和伴奏", "demucs", ("vocals", "accompaniment")),
    "guitar_three": SeparationMode("Demucs · 人声、吉他和其余伴奏", "demucs", ("vocals", "guitar", "background")),
    "guitar": SeparationMode("Demucs · 吉他和其余伴奏", "demucs", ("guitar", "background")),
    "bass": SeparationMode("Demucs · 贝斯和其余伴奏", "demucs", ("bass", "background")),
    "drums": SeparationMode("Demucs · 鼓和其余伴奏", "demucs", ("drums", "background")),
    "piano": SeparationMode("Demucs · 钢琴和其余伴奏", "demucs", ("piano", "background")),
}


def demucs_tracks(audio, weight, report):
    import torch
    from demucs.apply import apply_model
    from demucs.htdemucs import HTDemucs
    from demucs.states import load_model

    with torch.serialization.safe_globals([HTDemucs, Fraction]):
        model = load_model(torch.load(weight, map_location="cpu", weights_only=True))
    model.eval()
    mix = torch.from_numpy(audio)
    mono = mix.mean(dim=0)
    scale = mono.std(unbiased=False)
    if scale < 1e-6:
        scale = mix.std(unbiased=False).clamp_min(1e-6)
    offset = mono.mean()

    segment, overlap = 7, 0.25
    count = ceil(mix.shape[-1] / int(SAMPLE_RATE * segment * (1 - overlap)))
    completed = 0

    def progress(*_):
        nonlocal completed
        completed += 1
        report(12 + round(79 * completed / count), f"正在分轨 · {completed} / {count}")

    hook = model.register_forward_hook(progress)
    try:
        with torch.inference_mode():
            stems = apply_model(model, ((mix - offset) / scale)[None], shifts=0,
                                split=True, segment=segment, overlap=overlap, device="cpu")[0]
            stems.mul_(scale).add_(offset / len(model.sources))
    finally:
        hook.remove()
    return dict(zip(model.sources, stems.numpy()))


def melband_tracks(audio, weight, report):
    import torch
    from bapu._melband.mel_band_roformer import MelBandRoformer

    model = MelBandRoformer(
        dim=384, depth=6, stereo=True, num_stems=1, time_transformer_depth=1,
        freq_transformer_depth=1, linear_transformer_depth=0, num_bands=60,
        dim_head=64, heads=8, attn_dropout=0, ff_dropout=0, flash_attn=False,
        sample_rate=SAMPLE_RATE, stft_hop_length=441, mask_estimator_depth=2,
        match_input_audio_length=True,
    )
    weights = torch.load(weight, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(weights.get("state_dict", weights), strict=True, assign=True)
    model.eval()

    chunk = 8 * SAMPLE_RATE
    stride = chunk // 2
    fade = chunk // 10
    border = stride if audio.shape[-1] > stride else 0
    padded = np.pad(audio, ((0, 0), (border, border)), mode="reflect") if border else audio
    frames = padded.shape[-1]
    result = np.zeros_like(padded)
    coverage = np.zeros(frames, dtype=np.float32)
    window = np.ones(chunk, dtype=np.float32)
    window[:fade] = np.linspace(1 / fade, 1, fade)
    window[-fade:] = window[:fade][::-1]
    starts = range(0, max(0, frames - chunk) + stride, stride)
    with torch.inference_mode():
        for index, first in enumerate(starts):
            last = min(frames, first + chunk)
            length = last - first
            part = padded[:, first:last]
            if length < chunk:
                part = np.pad(part, ((0, 0), (0, chunk - length)), mode="reflect" if length > stride else "constant")
            signal = model(torch.from_numpy(part)[None])[0].numpy()
            taper = window[:length]
            result[:, first:last] += signal[:, :length] * taper
            coverage[first:last] += taper
            report(12 + round(79 * (index + 1) / len(starts)), f"正在分轨 · {index + 1} / {len(starts)}")
    vocals = result[:, border:border + audio.shape[-1]] / coverage[border:border + audio.shape[-1]]
    return {"vocals": vocals, "accompaniment": audio - vocals}


def separate(path: Path, mode_id: str, weight: Path, directory: Path, report) -> dict[str, str]:
    import soundfile as sf
    import soxr
    import torch

    mode = MODES[mode_id]
    model, = selected_models((mode.model_id,))
    if not valid(weight, model):
        raise AudioError(f"{model.name} 缺失或校验失败，请重新扫描本机模型")
    report(4, "正在解码 MP3 并加载分轨模型")
    audio, rate = decode(path)
    if audio.shape[1] == 1:
        audio = np.repeat(audio, 2, axis=1)
    if rate != SAMPLE_RATE:
        audio = soxr.resample(audio, rate, SAMPLE_RATE)
    mix = np.ascontiguousarray(audio.T)
    torch.set_num_threads(min(6, torch.get_num_threads()))

    stems = demucs_tracks(mix, weight, report) if mode.model_id == "demucs" else melband_tracks(mix, weight, report)
    remaining = [stem for name, stem in stems.items() if name not in mode.tracks]
    if remaining:
        merged_name = "accompaniment" if "accompaniment" in mode.tracks else "background"
        stems[merged_name] = sum(remaining)

    tracks = {name: stems[name] for name in mode.tracks}
    if any(stem.shape != mix.shape or not np.isfinite(stem).all() for stem in tracks.values()):
        raise AudioError("分轨引擎返回了长度不符或无效的音轨")
    gain = 0.999 / max(0.999, max(float(np.max(np.abs(stem))) for stem in tracks.values()))
    directory.mkdir()
    result = {}
    for index, (name, stem) in enumerate(tracks.items()):
        report(92 + round(7 * index / len(tracks)), f"正在保存音轨 · {index + 1} / {len(tracks)}")
        output = directory / f"{name}.flac"
        sf.write(output, stem.T * gain, SAMPLE_RATE, subtype="PCM_24")
        result[name] = str(output)
    return result
