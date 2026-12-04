"""Public capture format for models/<name>.py inference adapters."""
from dataclasses import dataclass
from importlib import import_module
import re


QWEN_MODEL = 'qwen-audio-3.1-realtime-plus'
QWEN_DIRECTORY = 'qwen-audio-3.1-realtime'


@dataclass
class PlaybackChunk:
    """Mono little-endian PCM16 actually played, positioned on the input WAV's clock."""

    response_id: str
    start_frame: int
    pcm16: bytes


@dataclass
class Capture:
    """A completed observation. Times start at the first sample of the input WAV."""

    sample_rate: int
    observed_until_s: float
    chunks: list[PlaybackChunk]
    censored_response_ids: tuple[str, ...] = ()


def model_name(name):
    if name in (QWEN_MODEL, QWEN_DIRECTORY, 'qwen_audio'):
        return QWEN_MODEL
    if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_.-]*', name):
        raise ValueError(f'Invalid model name {name!r}. Use a model ID or a module name from models/.')
    return name


def load_adapter(name):
    module_name = name.replace('-', '_').replace('.', '_')
    path = f'models.{module_name}'
    try:
        module = import_module(path)
    except ModuleNotFoundError as exc:
        if exc.name == path:
            raise ValueError(f'Unknown model {name!r}. Add models/{module_name}.py with an infer function.') from None
        raise ValueError(f'Could not import {path}: missing dependency {exc.name!r}.') from exc
    if not callable(getattr(module, 'infer', None)):
        raise ValueError(f'{path} must define infer(audio_path, *, work_dir, tail_s).')
    return module
