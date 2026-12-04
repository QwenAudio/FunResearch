"""Sample-domain reconstruction of a realtime client's FIFO audio player.

The user recording's first sample is t=0. Audio can play only after the client
receives it, and only after previously queued audio. A protocol interruption
discards *unplayed* audio. This isn't a reconstruction of an upstream clock.
"""
from __future__ import annotations

import math
import numpy as np
from scipy.signal import resample_poly


def frame_at(seconds: float, rate: int) -> int:
    # Earliest sample boundary at or after an event. The epsilon only compensates
    # floating-point representation at exact integer sample boundaries.
    return math.ceil(seconds * rate - 1e-8)


def resample_pcm16(pcm: bytes, source_rate: int, target_rate: int) -> np.ndarray:
    samples = np.frombuffer(pcm, dtype="<i2")
    if source_rate == target_rate or not len(samples):
        return samples.copy()
    divisor = math.gcd(source_rate, target_rate)
    # Resample the whole waveform, not individual chunks. resample_poly centers
    # its FIR, so it doesn't add an uncompensated group delay to the left track.
    values = resample_poly(samples.astype(np.float64), target_rate // divisor, source_rate // divisor)
    return np.rint(np.clip(values, -32768, 32767)).astype("<i2")


def playback_schedule(chunks: list[dict], resets: list[dict], origin_s: float, rate: int) -> dict:
    """Map response.wav frame ranges to the user's timeline, including cuts."""
    events = [(row["sequence"], "audio", i, row) for i, row in enumerate(chunks)]
    events += [(row["sequence"], "clear", i, row) for i, row in enumerate(resets)]
    events.sort(key=lambda event: event[0])
    segments, interruptions = [], []
    cursor = None
    for _, kind, index, event in events:
        when = frame_at(event["received_s"] - origin_s, rate)
        if kind == "clear":
            dropped = 0
            for segment in segments:
                old_end = segment["retained_end_frame"]
                cut = max(segment["scheduled_start_frame"], min(old_end, when))
                if cut < old_end:
                    dropped += old_end - cut
                    segment["retained_end_frame"] = cut
                    segment["cut_by"] = event["reason"]
            interruptions.append({**event, "combine_frame": when, "discarded_frames": dropped})
            # A clear stops an in-flight block at the sample boundary too. Audio
            # arriving later can play immediately; don't keep the discarded tail.
            cursor = when
            continue
        suppressed = event.get("playback_suppressed", False)
        start = when if cursor is None or suppressed else max(when, cursor)
        frames = event["frames"]
        if frames <= 0:
            raise ValueError("A playback chunk must contain at least one sample")
        segment = {
            "chunk_index": index, "received_s": event["received_s"],
            "response_id": event.get("response_id"),
            "source_start_frame": event["start_frame"], "source_frames": frames,
            "available_frame": when, "scheduled_start_frame": start,
            "scheduled_end_frame": start + frames,
            "retained_end_frame": start if suppressed else start + frames,
            "queue_delay_frames": start - when,
        }
        if suppressed:
            # A cancelled response may still have in-flight packets. Keep their
            # raw samples and audit rows without queueing or delaying new audio.
            segment["playback_suppressed"] = True
            segment["cut_by"] = event.get("suppression_reason", "cancelled response")
        segments.append(segment)
        if not suppressed:
            cursor = start + frames

    for segment in segments:
        start, end = segment["scheduled_start_frame"], segment["retained_end_frame"]
        retained = end - start
        before_origin = min(retained, max(0, -start))
        segment.update(
            combine_start_frame=max(0, start),
            combine_source_start_frame=segment["source_start_frame"] + before_origin,
            played_frames=retained - before_origin,
            discarded_before_origin_frames=before_origin,
            discarded_on_interrupt_frames=segment["source_frames"] - retained,
        )
    return {"segments": segments, "interruptions": interruptions}


def render_combine(input_pcm: bytes, input_rate: int, response_pcm: bytes, output_rate: int,
                   chunks: list[dict], resets: list[dict], origin_s: float | None,
                   sent_input_frames: int, observed_end_s: float) -> tuple[bytes | None, dict]:
    """Return interleaved stereo PCM16 plus a complete, auditable frame mapping."""
    info = {
        "schema_version": 1, "sample_rate": output_rate, "channels": ["user", "assistant"],
        "origin_client_elapsed_s": origin_s,
        "time_reference": "user sample 0 on the client monotonic capture clock",
        "playback_policy": "FIFO, zero prebuffer, silence on underrun, drain remaining queue at close",
        "timestamp_resolution_note": "event positions quantized upwards with error less than one output sample",
        "source_files": {"user": "input.wav", "assistant": "response.wav"},
        "not_measured": ["upstream audio generation clock", "physical loudspeaker/device latency"],
    }
    if origin_s is None:
        info.update(status="unavailable", reason="Input streaming never started; no measured common timeline.")
        return None, info
    sent_input_frames = min(sent_input_frames, len(input_pcm) // 2)
    user = resample_pcm16(input_pcm[:sent_input_frames * 2], input_rate, output_rate)
    assistant = np.frombuffer(response_pcm, dtype="<i2")
    schedule = playback_schedule(chunks, resets, origin_s, output_rate)
    observed_frames = max(0, frame_at(observed_end_s - origin_s, output_rate))
    frames = max(len(user), observed_frames)
    for segment in schedule["segments"]:
        if segment["played_frames"]:
            frames = max(frames, segment["combine_start_frame"] + segment["played_frames"])
    stereo = np.zeros((frames, 2), dtype="<i2")
    stereo[:len(user), 0] = user
    previous_end = 0
    for segment in schedule["segments"]:
        length = segment["played_frames"]
        if not length:
            continue
        begin, source = segment["combine_start_frame"], segment["combine_source_start_frame"]
        if source < 0 or source + length > len(assistant):
            raise ValueError("Playback source frame range exceeds response.wav")
        if begin < previous_end:
            raise ValueError("FIFO playback segments must not overlap")
        stereo[begin:begin + length, 1] = assistant[source:source + length]
        previous_end = begin + length
    info.update(
        status="rendered", frames=frames, duration_s=frames / output_rate,
        user_sent_frames=sent_input_frames, user_input_sample_rate=input_rate,
        user_combine_frames=len(user), observation_end_frame=observed_frames,
        raw_assistant_frames=len(assistant),
        played_assistant_frames=sum(s["played_frames"] for s in schedule["segments"]),
        discarded_on_interrupt_frames=sum(s["discarded_on_interrupt_frames"] for s in schedule["segments"]),
        discarded_before_origin_frames=sum(s["discarded_before_origin_frames"] for s in schedule["segments"]),
        max_queue_delay_s=max((s["queue_delay_frames"] / output_rate for s in schedule["segments"]), default=0),
        **schedule,
    )
    return stereo.tobytes(), info


def main():
    """Rebuild a saved Qwen session's full stereo playback from its packet log."""
    import argparse
    import json
    from pathlib import Path
    import soundfile as sf

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument('recording', type=Path, help='Native Qwen reference attempt directory')
    parser.add_argument('--output', type=Path, required=True, help='New stereo WAV')
    args = parser.parse_args()
    native = args.recording
    metrics = json.loads((native / 'metrics.json').read_text())
    chunks = json.loads((native / 'audio_chunks.json').read_text())
    timing = json.loads((native / 'alignment.json').read_text())
    source, rate = sf.read(native / 'input.wav', dtype='int16')
    output_rate = metrics['output_sample_rate']
    raw = b''
    if metrics['output_audio_bytes']:
        audio, raw_rate = sf.read(native / 'response.wav', dtype='int16')
        if raw_rate != output_rate:
            parser.error('response.wav sample rate differs from the recording')
        raw = audio.astype('<i2').tobytes()
    stereo, _ = render_combine(source.astype('<i2').tobytes(), rate, raw, output_rate,
                               chunks, timing['interruptions'], metrics['input_stream_started_s'],
                               metrics['sent_input_bytes'] // 2, metrics['observation_ended_s'])
    if stereo is None:
        parser.error('The session has no input capture origin')
    if args.output.exists():
        parser.error(f'Output already exists: {args.output}')
    sf.write(args.output, np.frombuffer(stereo, dtype='<i2').reshape(-1, 2),
             output_rate, format='WAV', subtype='PCM_16')


if __name__ == '__main__':
    main()
