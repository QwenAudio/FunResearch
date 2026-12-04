"""Run Python model adapters and bind their played audio to the benchmark clock."""
import asyncio
from concurrent.futures import as_completed, ThreadPoolExecutor
import inspect
import math
from pathlib import Path
import shutil
import time

import numpy as np
import soundfile as sf

from models.adapter import Capture
from .capture import WINDOW_POLICY, observation_tail_s, wav_samples
from .common import ROOT, digest, filehash, mono, read, sample_dir, write
from .inference import archive_previous, cache_valid


CLOCK = 'adapter_playback_on_input_clock_v1'


def input_track(source, rate, frames):
    samples, _ = mono(source, rate)
    samples = samples[:frames]
    track = np.zeros(frames, dtype='int16')
    track[:len(samples)] = np.clip(np.rint(samples * 32768), -32768, 32767)
    return track


def save_capture(capture, item, source, folder, tail):
    if not isinstance(capture, Capture):
        raise TypeError('infer must return models.adapter.Capture')
    rate = capture.sample_rate
    if not isinstance(rate, int) or rate <= 0:
        raise ValueError('Capture.sample_rate must be a positive integer')
    duration = sf.info(source).duration
    end = duration + tail
    frames = round(end * rate)
    if not math.isfinite(capture.observed_until_s) or round(capture.observed_until_s * rate) < frames:
        raise ValueError(f'Incomplete observation: expected at least {end:.6f} seconds')
    response = np.zeros(frames, dtype='int16')
    packets, turns = [], {}
    censored = set(capture.censored_response_ids)
    if isinstance(capture.censored_response_ids, str) or any(not isinstance(rid, str) or not rid for rid in censored):
        raise ValueError('censored_response_ids must be a sequence of response IDs')
    observed_frames = round(capture.observed_until_s * rate)
    previous_end = 0
    for chunk in capture.chunks:
        rid, start = chunk.response_id, chunk.start_frame
        if not isinstance(chunk.pcm16, (bytes, bytearray)) or len(chunk.pcm16) % 2:
            raise ValueError('PlaybackChunk.pcm16 must contain little-endian PCM16 bytes')
        pcm = np.frombuffer(chunk.pcm16, dtype='<i2')
        if not isinstance(rid, str) or not rid or not isinstance(start, int) or start < previous_end or not len(pcm):
            raise ValueError('Playback chunks need a response ID and ordered, nonoverlapping PCM16 frames')
        previous_end = start + len(pcm)
        if previous_end > observed_frames:
            raise ValueError('Playback extends beyond the reported observation')
        if previous_end > frames and (start < frames or rid in turns):
            censored.add(rid)
        if start >= frames:
            continue
        stop = min(previous_end, frames)
        response[start:stop] = pcm[:stop-start]
        packets.append({'response_id': rid, 'start_s': start/rate, 'end_s': stop/rate, 'frames': stop-start})
        turns[rid] = {'id': rid}

    audio = folder / 'audio'
    audio.mkdir(exist_ok=True)
    shutil.copyfile(source, audio/'input.wav')
    if filehash(audio/'input.wav') != item['audio_sha256']:
        raise ValueError('Dataset WAV changed during capture: ' + item['id'])
    stereo = np.column_stack((input_track(audio/'input.wav', rate, frames), response))
    sf.write(audio/'combine.wav', stereo, rate, subtype='PCM_16')
    sf.write(audio/'response.wav', response, rate, subtype='PCM_16')
    clock = {'basis': CLOCK, 'input_end_s': duration, 'source_input_duration_s': duration,
             'observed_until_s': end, 'observation_tail_s': tail, 'observation_policy': WINDOW_POLICY,
             'output_sample_rate': rate, 'output_packets': packets,
             'input_packets': [{'source_start_s': 0., 'source_end_s': duration,
                                'capture_start_s': 0., 'capture_end_s': duration}],
             'response_boundary_policy': 'adapter_response_ids'}
    write(folder/'alignment.json', clock)
    write(folder/'turns.json', list(turns.values()))
    files = ('audio/input.wav', 'audio/response.wav', 'audio/combine.wav', 'alignment.json', 'turns.json')
    return {'status': 'ok', 'source_audio_sha256': item['audio_sha256'], 'tail_s': tail,
            'observed_until_s': end, 'adapter_observed_until_s': float(capture.observed_until_s),
            'window_censoring': {'window_censored': bool(censored), 'response_ids': sorted(censored),
                                 'observation_end_s': end, 'policy': WINDOW_POLICY},
            'artifacts': {name: filehash(folder/name) for name in files}}


def run(args, adapter):
    parameters = getattr(adapter, 'PARAMETERS', {})
    if not isinstance(parameters, dict):
        raise ValueError(f'{adapter.__name__}.PARAMETERS must be a dictionary')
    config = {'model': args.model, 'input_clock_basis': CLOCK,
              'effective_parameters': parameters,
              'implementation_sha256': {'model': filehash(Path(adapter.__file__)),
                                        'interface': filehash(ROOT/'models/adapter.py'),
                                        'capture': filehash(Path(__file__))}}
    current = {'adapter': 'python', 'manifest_fingerprint': args.manifest['fingerprint'],
               'language': args.language, 'config': config}
    path = args.output/'run_config.json'
    if path.exists() and digest(read(path)) != digest(current):
        raise ValueError('Model, settings, adapter code or data changed. Choose a new output directory.')
    pending = []
    for item in args.manifest['items']:
        folder = sample_dir(args.output, item)
        state_path = folder/'inference.json'
        state = read(state_path) if state_path.is_file() else {}
        fingerprint = digest([item['fingerprint'], config])
        if state.get('fingerprint') not in (None, fingerprint):
            raise ValueError('Incompatible capture: ' + item['id'])
        if cache_valid(folder, state, fingerprint):
            print('cached', item['id'], flush=True)
        else:
            pending.append((item, folder, fingerprint))
    write(path, current)

    def run_sample(item, folder, fingerprint):
        state_path = folder/'inference.json'
        folder.mkdir(parents=True, exist_ok=True)
        archive_previous(folder)
        source = args.data/item['audio']
        tail = observation_tail_s(item['scenario'])
        for attempt in range(1, args.attempts + 1):
            work_dir = folder/'reference'/f'{time.time_ns()}-attempt-{attempt}'
            work_dir.mkdir(parents=True)
            state = {'model_id': args.model, 'fingerprint': fingerprint, 'attempt': attempt,
                     'reference_run': str(work_dir.relative_to(folder))}
            write(state_path, {**state, 'status': 'running'})
            try:
                capture = adapter.infer(source, work_dir=work_dir, tail_s=tail)
                if inspect.isawaitable(capture):
                    capture = asyncio.run(capture)
                result = save_capture(capture, item, source, folder, tail)
            except Exception as exc:
                write(state_path, {**state, 'status': 'error', 'error': str(exc)})
                if attempt == args.attempts:
                    raise RuntimeError(f'{args.model} failed on {item["id"]}: {exc}') from exc
                continue
            write(state_path, {**state, **result})
            print('done', args.model, item['id'], flush=True)
            return

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(run_sample, *sample) for sample in pending]
        try:
            for job in as_completed(jobs):
                job.result()
        finally:
            for job in jobs:
                job.cancel()


def capture_checks(data, item, folder, config):
    state = read(folder/'inference.json')
    clock = read(folder/'alignment.json')
    source = data/item['audio']
    response, rate = wav_samples(folder/'audio/response.wav')
    stereo, stereo_rate = wav_samples(folder/'audio/combine.wav', channels=2)
    tail = observation_tail_s(item['scenario'])
    end = sf.info(source).duration + tail
    frames = round(end * rate)
    checks = {
        'model_and_capture_artifacts': state['model_id'] == config['model']
            and cache_valid(folder, state, digest([item['fingerprint'], config])),
        'original_file_identity': filehash(source) == state['source_audio_sha256']
            == item['audio_sha256'] == filehash(folder/'audio/input.wav'),
        'benchmark_window_unchanged': clock['basis'] == config['input_clock_basis'] == CLOCK
            and state['tail_s'] == clock['observation_tail_s'] == tail
            and state['observed_until_s'] == clock['observed_until_s'] == end
            and round(state['adapter_observed_until_s'] * rate) >= frames,
        'aligned_playback': rate == stereo_rate == clock['output_sample_rate']
            and len(stereo) == len(response) == frames and np.array_equal(stereo[:, 1], response)
            and np.array_equal(stereo[:, 0], input_track(source, rate, frames)),
    }
    return [{'id': item['id'], 'check': name, 'passed': bool(ok)} for name, ok in checks.items()]
