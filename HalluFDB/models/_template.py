"""Copy to models/<name>.py and implement infer for your model."""
from pathlib import Path

from . import adapter


def infer(audio_path: Path, *, work_dir: Path, tail_s: float) -> adapter.Capture:
    """Run the WAV and observe another tail_s seconds. work_dir is unique per attempt.

    Convert the client's playback log to mono PCM16 blocks on the input WAV's clock.

        chunks = [adapter.PlaybackChunk(b.response_id, b.start_frame, b.pcm16)
                  for b in played_blocks]
        return adapter.Capture(output_rate, observed_until_s, chunks)

    Use an empty chunk list for a completed silent capture.
    """
    raise NotImplementedError('Implement infer with your model client or local checkpoint.')
