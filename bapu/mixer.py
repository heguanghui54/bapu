"""Stream aligned stems through one output with a live track selection."""

from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, Thread

import numpy as np
import sounddevice as sd

from bapu.audio import AudioError, open_audio


class StemMixer:
    READ_FRAMES = 4096
    OUTPUT_FRAMES = 1024

    def __init__(self, tracks: dict[str, Path], selected: set[str], start: float, *,
                 accompaniment: Callable[[int, int, int], np.ndarray] | None = None,
                 accompaniment_gain: float = 1.0):
        self.tracks = tracks
        self.accompaniment = accompaniment
        self.accompaniment_gain = accompaniment_gain
        self.start = start
        self.rate = 0
        self.frame = 0
        self.end = 0
        self.error = None
        self.stream = None
        self.ready = Event()
        self.finished = Event()
        self.stopping = Event()
        self.blocks = Queue(maxsize=8)
        self.block = None
        self.offset = 0
        self.output_blocks = ()
        self.select(selected)
        self.gains = self.selection
        self.scratch = np.empty((self.OUTPUT_FRAMES, 2), dtype=np.float32)
        self.reader = Thread(target=self.read, name="Bapu stem decoder", daemon=True)
        self.reader.start()

    def select(self, selected: set[str]):
        self.selection = tuple(float(name in selected) for name in self.tracks)
        if self.accompaniment is not None:
            self.selection += (self.accompaniment_gain,)

    def set_accompaniment_gain(self, gain: float):
        self.accompaniment_gain = gain
        if self.accompaniment is not None:
            self.selection = (*self.selection[:-1], gain)

    @property
    def position(self) -> float:
        return self.frame / self.rate if self.ready.is_set() and self.rate else self.start

    @property
    def audible_position(self) -> float:
        """Report the source frame reaching the speakers, accounting for queued device buffers."""
        blocks = self.output_blocks
        if not blocks or self.stream is None:
            return self.position
        now = self.stream.time
        for when, first, count in reversed(blocks):
            if now >= when:
                return first / self.rate + min(count / self.rate, now - when)
        return blocks[0][1] / self.rate

    def read(self):
        try:
            with ExitStack() as files:
                tracks = [files.enter_context(open_audio(path)) for path in self.tracks.values()]
                self.rate = tracks[0].samplerate
                if any(track.samplerate != self.rate or track.channels not in (1, 2) for track in tracks):
                    raise AudioError("同步播放需要采样率一致的单声道或双声道音轨")
                self.end = max(track.frames for track in tracks)
                self.frame = min(self.end, max(0, round(self.start * self.rate)))
                self.fade = np.linspace(0, 1, min(self.OUTPUT_FRAMES, max(2, round(self.rate * 0.008))),
                                        dtype=np.float32)[:, None]
                for track in tracks:
                    track.seek(min(self.frame, track.frames))
                for first in range(self.frame, self.end, self.READ_FRAMES):
                    if self.stopping.is_set():
                        break
                    count = min(self.READ_FRAMES, self.end - first)
                    block = np.zeros((len(tracks) + int(self.accompaniment is not None), count, 2), dtype=np.float32)
                    for index, track in enumerate(tracks):
                        remaining = max(0, track.frames - first)
                        data = track.read(min(remaining, count), dtype="float32", always_2d=True)
                        block[index, :len(data)] = data
                    if self.accompaniment is not None:
                        block[-1] = self.accompaniment(first, count, self.rate)
                    while not self.stopping.is_set():
                        try:
                            self.blocks.put(block, timeout=0.05)
                            if self.blocks.qsize() >= 2:
                                self.ready.set()
                            break
                        except Full:
                            continue
        except (OSError, RuntimeError, ValueError) as exc:
            self.error = exc
        finally:
            self.ready.set()

    def open_output(self):
        try:
            self.stream = sd.OutputStream(samplerate=self.rate, channels=2, dtype="float32",
                                          blocksize=self.OUTPUT_FRAMES, callback=self.render,
                                          finished_callback=self.finished.set)
            self.stream.start()
        except sd.PortAudioError as exc:
            raise AudioError(str(exc)) from exc

    def render(self, out, frames, time_info, _status):
        out.fill(0)
        if self.error is not None:
            raise sd.CallbackAbort
        selected = self.selection
        first = self.frame
        written = 0
        fade = len(self.fade)
        while written < frames and self.frame < self.end:
            if self.block is None:
                try:
                    self.block = self.blocks.get_nowait()
                except Empty:
                    break
                self.offset = 0
            count = min(frames - written, self.block.shape[1] - self.offset)
            end = written + count
            output = out[written:end]
            for index, (before, after) in enumerate(zip(self.gains, selected)):
                samples = self.block[index, self.offset:self.offset + count]
                changing = min(count, max(0, fade - written)) if before != after else 0
                if changing:
                    ramp = before + (after - before) * self.fade[written:written + changing]
                    np.multiply(samples[:changing], ramp, out=self.scratch[:changing])
                    output[:changing] += self.scratch[:changing]
                if after == 1:
                    output[changing:] += samples[changing:]
                elif after:
                    np.multiply(samples[changing:], after, out=self.scratch[changing:count])
                    output[changing:] += self.scratch[changing:count]
            self.frame += count
            self.offset += count
            written = end
            if self.offset == self.block.shape[1]:
                self.block = None
        if written:
            self.gains = selected
        if time_info is not None and time_info.outputBufferDacTime > 0:
            self.output_blocks = (*self.output_blocks[-31:], (time_info.outputBufferDacTime, first, written))
        if self.accompaniment is not None:
            # Keep peaks smooth when a strong strum coincides with a vocal transient.
            loud = np.abs(out) > 0.88
            peaks = out[loud]
            out[loud] = np.copysign(0.88 + 0.11 * np.tanh((np.abs(peaks) - 0.88) / 0.11), peaks)
        else:
            np.clip(out, -1, 1, out=out)
        if self.frame >= self.end:
            raise sd.CallbackStop

    def close(self):
        self.stopping.set()
        if self.stream is not None:
            self.stream.close()
        self.reader.join()
