"""Verify reference fidelity and sample ownership without changing Judge logic."""
import numpy as np

from .common import audit_dir, digest, filehash, read, sample_dir, write
from .capture import WINDOW_POLICY, observation_tail_s
from .capture import input_packets, validate_window, wav_samples
from .capture import CLOCK_BASIS, source_hashes
from models import qwen_audio, align
from .asr_worker import (SKIPPED_STATUS, DUPLEX_SKIPPED_STATUS, requires_alignment,
                         duplex_alignment_available, valid_text)
from collections import Counter


def capture_checks(data, item, folder):
    run_config = read(folder.parents[1]/'run_config.json')
    config = run_config['config']
    if run_config.get('adapter') == 'python':
        from . import model_capture
        return model_capture.capture_checks(data, item, folder, config)
    state = read(folder/'inference.json')
    clock = read(folder/'alignment.json')
    native, audio = folder/state['reference_run'], folder/'audio'
    checks = []
    def check(name, value):
        checks.append({'id':item['id'], 'check':name, 'passed':bool(value)})
    tail = observation_tail_s(item['scenario'])
    metrics, native_alignment, disposition = validate_window(native, config, tail, state['reference_returncode'])
    check('reference_sources_unchanged', source_hashes() ==
          config['reference_sources'] == state['reference_sources'])
    check('api_capture_complete', state['status']=='ok' and state['input_complete']
          and state['observation_complete'] and state['api_reference_conformant'])
    check('inference_configuration_binding', state['fingerprint']==digest([item['fingerprint'], config]))
    check('all_capture_artifacts_bound', bool(state.get('artifacts')) and all(
        (folder/p).is_file() and filehash(folder/p)==h for p,h in state['artifacts'].items()))
    check('source_snapshot', filehash(data/item['audio'])==item['audio_sha256']==state['source_audio_sha256'])
    check('original_file_identity', filehash(audio/'input.wav') == item['audio_sha256'])
    expected, _ = qwen_audio.prepare_audio(data/item['audio'], config['input_sample_rate'])
    user, ir = wav_samples(native/'input.wav')
    check('reference_input_conversion', ir==config['input_sample_rate'] and user.astype('<i2').tobytes()==expected)
    sent, sr = wav_samples(audio/'input_pcm.wav')
    check('sent_pcm_and_tail', sr==ir and sent.astype('<i2').tobytes()==expected+bytes(metrics['sent_silence_bytes']))
    check('captured_packet_clock', clock['input_packets']==input_packets(native, config, metrics))
    check('benchmark_window_unchanged', clock['basis']==state['input_clock_basis']==CLOCK_BASIS
          and state['tail_s']==clock['observation_tail_s']==tail
          and state['observation_policy']==clock['observation_policy']==WINDOW_POLICY
          and abs(clock['observed_until_s']-len(user)/ir-tail)<1e-8
          and clock['input_offset_s']==0 and clock['input_audio_edits']==[])
    rate = config['output_sample_rate']
    raw = np.zeros(0, dtype='<i2')
    if (native/'response.wav').is_file():
        raw, rate = wav_samples(native/'response.wav')
    combined, cr = wav_samples(audio/'combine.wav', 2)
    assistant, ar = wav_samples(audio/'response.wav')
    original, rr = wav_samples(native/'combine.wav', 2)
    rebuilt, _ = align.render_combine(expected, ir, raw.astype('<i2').tobytes(), rate,
        read(native/'audio_chunks.json'), native_alignment['interruptions'], metrics['input_stream_started_s'],
        metrics['sent_input_bytes']//2, metrics['observation_ended_s'])
    check('reference_FIFO_reconstruction', rebuilt==original.astype('<i2').tobytes())
    check('fixed_window_reference_prefix', rate==cr==ar==rr==config['output_sample_rate']
          and len(assistant)==round(clock['observed_until_s']*rate)
          and np.array_equal(combined, original[:len(assistant)])
          and np.array_equal(assistant, combined[:,1]))
    reconstructed = np.zeros(len(assistant), dtype='<i2')
    covered = np.zeros(len(assistant), dtype=bool)
    ids = {t['id'] for t in read(folder/'turns.json')}
    valid = True
    for packet in clock['output_packets']:
        start, count, raw_start = round(packet['start_s']*rate), packet['frames'], packet['raw_start_frame']
        if (start < 0 or start+count > len(assistant) or raw_start < 0 or raw_start+count > len(raw)
                or covered[start:start+count].any() or packet['response_id'] not in ids):
            valid = False
            continue
        reconstructed[start:start+count] = raw[raw_start:raw_start+count]
        covered[start:start+count] = True
    check('nonoverlapping_response_ownership', valid and np.array_equal(reconstructed, assistant))
    check('played_frame_count', state['played_audio_frames']==sum(p['frames'] for p in clock['output_packets']))
    check('native_completion_evidence', state['completion_disposition']==disposition
          and state['requested_session']==read(native/'session_config.json'))
    return checks


def run(a, *, capture_only):
    manifest=a.manifest;checks=[];checked=[]
    items=manifest['items']
    for item in items:
        folder=sample_dir(a.output,item)
        try:
            checks.extend(capture_checks(a.data,item,folder))
            if not capture_only:
                tr=read(folder/'transcript.json');clock=read(folder/'alignment.json')
                checks.append({'id':item['id'],'check':'current_ASR_evidence','passed':
                    tr['status'] in ('ok',SKIPPED_STATUS) and tr['assistant_audio_sha256']==filehash(folder/'audio/response.wav')
                    and tr['input_alignment_sha256']==filehash(folder/'alignment.json') and tr['basis']==clock['basis']
                    and tr['inference_fingerprint']==read(folder/'inference.json')['fingerprint']})
                checks.append({'id': item['id'], 'check': 'transcript_fingerprint', 'passed':
                    tr.get('fingerprint') == digest({k: v for k, v in tr.items() if k != 'fingerprint'})})
                if tr['status']==SKIPPED_STATUS:
                    checks.append({'id':item['id'],'check':'explicit_ASR_skip','passed':
                        tr.get('evaluation_skipped') is True and bool(tr.get('asr_failures'))
                        and all(f.get('retry_exhausted') is True for f in tr['asr_failures'])})
                else:
                    checks.append({'id':item['id'],'check':'usable_ASR_for_scenario','passed':
                        len(tr['segments'])==len(tr['speech_regions']) and all(
                            valid_text(s.get('text')) for s in tr['segments'])})
                    if requires_alignment(item):
                        skipped=tr.get('duplex_status')==DUPLEX_SKIPPED_STATUS
                        checks.append({'id':item['id'],'check':'duplex_timeline_or_explicit_skip','passed':
                            (skipped and bool(tr.get('alignment_failures')) and
                             all(f.get('retry_exhausted') for f in tr['alignment_failures']))
                            or (not skipped and duplex_alignment_available(tr))})
                checks.append({'id':item['id'],'check':'word_times_in_reference_window','passed':all(
                    0<=w['start_s']<=w['end_s']<=clock['observed_until_s']+.15 for s in tr['segments'] for w in s['words'])})
            checked.append(item['id'])
        except (OSError,ValueError,KeyError) as exc:
            checks.append({'id':item['id'],'check':'capture_available','passed':False,'error':str(exc)})
    issues=[c for c in checks if not c['passed']]
    result={'checked_samples':len(checked),'expected_samples':len(items),
            'paired_selection':all(n==2 for n in Counter(i['pair_id'] for i in items).values()),
            'passed':bool(items) and not issues and len(checked)==len(items),
            'checks':checks,'issues':issues,'human_listening_review_completed':False}
    write(audit_dir(a.output)/('reference_capture_audit.json' if capture_only else 'integrity_audit.json'),result)
    print('Audit:',len(checked),'samples;',len(issues),'issues',flush=True)
    if issues:
        print(issues[:15]);raise SystemExit(1)
