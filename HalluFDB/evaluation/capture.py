"""Bind a native Qwen recording to its sample and fixed observation window.

The right channel of the cropped FIFO rendering is the assistant audio for ASR.
Provider transcripts remain available in the native session for inspection.
"""
import hashlib
import json
from argparse import Namespace
import shutil

import numpy as np
import soundfile as sf

from .common import ROOT, filehash, read, write
from models import qwen_audio

WINDOW_POLICY = 'int03_original_else_30s'
CLOCK_BASIS = 'api_reference_monotonic_capture_fifo_v1'


def observation_tail_s(scenario):
    return 0.0 if scenario == 'INT-03' else 30.0


def source_hashes():
    files = ('models/qwen_audio.py', 'models/align.py')
    return {name: filehash(ROOT / name) for name in files}


# The interactive demos require an answer. The benchmark also scores intentional
# silence and window-censored replies. Accept ONLY these exact terminal checks,
# after independently proving that the entire requested window was captured.
WINDOW_ERRORS = {
    'RuntimeError: 未收到回复音频；不能将建连成功视作推理成功',
    'RuntimeError: 仅收到静音/底噪且无助手转写；未检测到有效回复',
    'RuntimeError: 观察窗口结束时仍有输入轮次/响应未完成，请增大 --tail-seconds',
    'RuntimeError: 未收到任何 status=completed 的 response.done',
    'RuntimeError: 观察窗口结束时尚无完整的最后一轮回复，请增大 --tail-seconds',
    'RuntimeError: 观察窗口结束时助手音频尚未结束，请增大 --tail-seconds',
}


def wav_samples(path, channels=1):
    samples, rate = sf.read(path, dtype='int16', always_2d=True)
    info = sf.info(path)
    if samples.shape[1] != channels or info.subtype != 'PCM_16':
        raise ValueError('Expected PCM16 recording: '+str(path))
    return (samples[:, 0] if channels == 1 else samples), rate


def validate_window(native, config, tail, returncode):
    metrics = read(native/'metrics.json')
    alignment = read(native/'alignment.json')
    rate = config['input_sample_rate']
    frames = metrics['input']['frames']
    duration = frames/rate
    origin = metrics.get('input_stream_started_s')
    expected_silence = round(tail*rate)*2
    full = (metrics.get('session_ready') is True and origin is not None
            and metrics.get('input_stream_finished_s') is not None
            and metrics.get('sent_input_bytes') == frames*2
            and metrics.get('sent_silence_bytes') == expected_silence
            and metrics.get('observation_ended_s', 0)-origin >= duration+tail-1e-6
            and metrics.get('max_send_lag_ms', float('inf')) <= 500
            and alignment.get('status') == 'rendered')
    if not full:
        raise RuntimeError('Reference did not capture the complete benchmark window; see reference metrics/log')
    expected = qwen_audio.setup_event(Namespace(**config['effective_parameters']))
    requested = read(native/'session_config.json')
    if requested != expected:
        raise RuntimeError('Qwen session request does not match run configuration')
    if not metrics.get('observation_window_completed'):
        raise RuntimeError('Qwen did not finish the observation window')
    error = metrics.get('error')
    if returncode == 0 and metrics.get('status') == 'completed' and not metrics.get('errors'):
        disposition = 'reference_completed'
    elif returncode == 1 and metrics.get('status') == 'failed' and error in WINDOW_ERRORS and metrics.get('errors') == [error]:
        disposition = 'benchmark_fixed_window_accepted'
    else:
        raise RuntimeError('Reference API/transport failure; see reference metrics/log')
    transcripts = read(native/'transcript.json')
    if not metrics['output_audio_bytes'] and any(
            t.get('speaker') == 'assistant' and t.get('text', '').strip() for t in transcripts):
        raise RuntimeError('Reference returned assistant text without audio; not valid silence')
    if not metrics.get('turn_detection_verification', {}).get('matched'):
        raise RuntimeError('Qwen turn detection was not confirmed')
    return metrics, alignment, disposition


def input_packets(native, config, metrics):
    rate, origin = config['input_sample_rate'], metrics['input_stream_started_s']
    packets, position = [], 0
    for row in read(native/'input_chunks.json'):
        start, frames = row['media_start_frame'], row['frames']
        if start != position or frames <= 0:
            raise ValueError('Reference input chunks are not contiguous')
        begin, end = start/rate, (start+frames)/rate
        if (abs(row['capture_start_s']-origin-begin) > 1e-7
                or abs(row['capture_end_s']-origin-end) > 1e-7
                or row['send_started_s']-origin < end-1e-6):
            raise ValueError('Reference input chunk violates the capture clock')
        packets.append({'index': len(packets), 'source_start_s': begin, 'source_end_s': end,
                        'capture_start_s': begin, 'capture_end_s': end, 'scheduled_send_s': end,
                        'send_started_s': row['send_started_s']-origin,
                        'send_finished_s': row['send_finished_s']-origin,
                        'original_input_bytes': frames*2 if row['phase']=='input' else 0,
                        'observation_silence_bytes': frames*2 if row['phase']=='silence' else 0})
        position += frames
    if position*2 != metrics['sent_input_bytes']+metrics['sent_silence_bytes']:
        raise ValueError('Reference chunk accounting does not match sent bytes')
    return packets


def turn_metadata(events, chunks, origin):
    turns = {}

    def ensure(rid, at):
        return turns.setdefault(rid, {'id': rid, 'created_s': max(0., at-origin),
            'status': 'in_progress', 'text': '', 'frames': 0, 'interrupted_s': None})

    for row in events:
        event = row['event']
        kind = event.get('type')
        if row.get('direction') == 'server' and kind in ('response.created', 'response.done'):
            response = event['response']
            turn = ensure(response['id'], row['elapsed_s'])
            if kind == 'response.done':
                end = max(0., row['elapsed_s']-origin)
                turn.update(status=response['status'], ended_s=end)
                if response['status'] == 'cancelled':
                    turn['interrupted_s'] = end
    chunk_ids = []
    for chunk in chunks:
        rid = chunk.get('response_id') or 'continuous-stream'
        ensure(rid, chunk['received_s'])['frames'] += chunk['frames']
        chunk_ids.append(rid)
    return list(turns.values()), chunk_ids


def normalize(item, data, folder, config, native, returncode):
    tail = observation_tail_s(item['scenario'])
    metrics, reference_alignment, disposition = validate_window(native, config, tail, returncode)
    source = data/item['audio']
    if filehash(source) != item['audio_sha256']:
        raise ValueError('Snapshot audio changed: '+item['id'])
    source_pcm, input_rate = wav_samples(native/'input.wav')
    if input_rate != config['input_sample_rate'] or len(source_pcm)*2 != metrics['sent_input_bytes']:
        raise ValueError('Reference input WAV does not match complete upload')
    end = len(source_pcm)/input_rate+tail
    rate = config['output_sample_rate']
    frame_end = round(end*rate)
    stereo, actual_rate = wav_samples(native/'combine.wav', channels=2)
    if actual_rate != rate or len(stereo) < frame_end:
        raise ValueError('Reference stereo does not cover the full benchmark window')
    stereo = stereo[:frame_end].copy()
    raw = np.zeros(0, dtype='<i2')
    if (native/'response.wav').exists():
        raw, raw_rate = wav_samples(native/'response.wav')
        if raw_rate != rate:
            raise ValueError('Incorrect reference output rate')
    if len(raw)*2 != metrics['output_audio_bytes']:
        raise ValueError('Reference raw audio length mismatch')
    events = [json.loads(line) for line in (native/'events.jsonl').read_text().splitlines()]
    chunks = read(native/'audio_chunks.json')
    origin = metrics['input_stream_started_s']
    turns, chunk_ids = turn_metadata(events, chunks, origin)
    packets, censored = [], set()
    for segment in reference_alignment['segments']:
        start, count = segment['combine_start_frame'], segment['played_frames']
        rid = chunk_ids[segment['chunk_index']]
        if count and start+count > frame_end:
            censored.add(rid)
        count = max(0, min(count, frame_end-start))
        if count:
            packets.append({'response_id':rid, 'start_s':start/rate, 'end_s':(start+count)/rate,
                            'frames':count, 'raw_start_frame':segment['combine_source_start_frame'],
                            'available_s':segment['received_s']-origin})
    boundary = 'native_model_turn_events'
    censored.update(t['id'] for t in turns if t['status']=='in_progress')
    # Some protocols finish/acknowledge close after the fixed benchmark end.
    # Keep that distinction even if the last queued audio happened to be short.
    censored.update(t['id'] for t in turns if t['created_s'] <= end < t.get('ended_s', 0.))
    if metrics.get('output_audio_active_at_window_end'):
        censored.add(turns[-1]['id'] if turns else 'unresolved-response-at-window-end')
    for turn in turns:
        turn['boundary_basis'] = boundary
    timing = {'basis':CLOCK_BASIS, 'input_packets':input_packets(native, config, metrics),
              'output_packets':packets, 'input_end_s':len(source_pcm)/input_rate,
              'source_input_duration_s':len(source_pcm)/input_rate, 'observed_until_s':end,
              'observation_tail_s':tail, 'observation_policy':WINDOW_POLICY,
              'stream_input_end_s':(metrics['sent_input_bytes']+metrics['sent_silence_bytes'])/(2*input_rate),
              'input_offset_s':0., 'output_offset_s':0., 'input_audio_edits':[],
              'capture_chunk_s':metrics['chunk_ms']/1000., 'response_boundary_policy':boundary,
              'stop_policy':reference_alignment['provider_playback_policy'],
              'physical_device_playback_measured':False,
              'reference_origin_client_elapsed_s':origin,
              'reference_duration_s':reference_alignment['duration_s'],
              'reference_observation_end_s':metrics['observation_ended_s']-origin,
              'timing_note':'Reference client monotonic capture/FIFO clock; includes network delay. Cropped to the existing benchmark window; no time stretching.'}
    audio = folder/'audio'
    audio.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, audio/'input.wav')
    sent = np.concatenate([source_pcm, np.zeros(metrics['sent_silence_bytes']//2, dtype='<i2')])
    for name, samples, sr in (('response.wav', stereo[:,1], rate),
                              ('input_pcm.wav', sent, input_rate), ('combine.wav', stereo, rate)):
        sf.write(audio/name, samples, sr, subtype='PCM_16')
    shutil.copyfile(native/'events.jsonl', folder/'events.jsonl')
    write(folder/'alignment.json', timing)
    write(folder/'input_timing.json', {k:v for k,v in timing.items() if k != 'output_packets'})
    write(folder/'turns.json', turns)
    write(folder/'speech_events.json', reference_alignment['interruptions'])
    state = {'status':'ok', 'model_id':config['model'], 'provider':config['provider'],
             'input_complete':True, 'observation_complete':True, 'api_reference_conformant':True,
             'input_clock_basis':CLOCK_BASIS, 'source_audio_sha256':item['audio_sha256'],
             'input_pcm_sha256':hashlib.sha256(sent.astype('<i2').tobytes()).hexdigest(),
             'source_input_duration_s':len(source_pcm)/input_rate, 'tail_s':tail, 'observed_until_s':end,
             'observation_policy':WINDOW_POLICY, 'received_audio_frames':len(raw),
             'played_audio_frames':sum(p['frames'] for p in packets),
             'reference_sources':config['reference_sources'], 'reference_run':str(native.relative_to(folder)),
             'reference_returncode':returncode, 'reference_status':metrics['status'],
             'reference_terminal_check':metrics.get('error'), 'completion_disposition':disposition,
             'requested_session':read(native/'session_config.json'),
             'confirmed_session':metrics.get('session_updated', metrics.get('resolved_session')),
             'response_boundary_policy':boundary,
             'window_censoring':{'window_censored':bool(censored), 'response_ids':sorted(censored),
                                 'observation_end_s':end, 'policy':WINDOW_POLICY}}
    files = [*audio.iterdir(), *(folder/name for name in (
        'alignment.json', 'input_timing.json', 'turns.json', 'speech_events.json', 'events.jsonl')),
        *(p for p in native.iterdir() if p.is_file())]
    state['artifacts'] = {str(p.relative_to(folder)):filehash(p) for p in files}
    return state
