"""Qwen ASR on actual audible output; Qwen alignment of clean input landmarks."""
from concurrent.futures import ThreadPoolExecutor
import os
import sys
import subprocess
import time
import unicodedata
from math import isfinite

from .common import ROOT, read, write, digest, filehash, mono, speech_regions, sample_dir, source_to_clock
from .asr_worker import (MAX_ASR_RETRIES, SKIPPED_STATUS, DUPLEX_SKIPPED_STATUS,
                         requires_alignment, valid_text, valid_word_times)
from .duplex import in_scope
from .language import language_code


REFERENCE_REVISIONS = {
    'Qwen/Qwen3-ASR-1.7B': '7278e1e70fe206f11671096ffdd38061171dd6e5',
    'Qwen/Qwen3-ForcedAligner-0.6B': 'c7cbfc2048c462b0d63a45797104fc9db3ad62b7',
}


def checkpoint_path(model, revisions):
    if model not in revisions:
        return model
    from huggingface_hub import snapshot_download
    return snapshot_download(repo_id=model, revision=revisions[model])


def alignment_text(text):
    """Keep clause-separating dashes from joining spoken words in Qwen.

    The native aligner removes punctuation within whitespace-delimited tokens.
    Without a separator, Wait—before becomes the nonexistent word Waitbefore,
    whose timestamp can omit the actual interrupting word Wait. Ordinary
    word-internal hyphens and apostrophes retain the existing normalization.
    This changes the forced-aligner text only, never the input WAV or manifest.
    """
    return text.translate(str.maketrans({c:' ' for c in '\u2012\u2013\u2014\u2015'}))


def tokens(text, language='en'):
    if language_code(language) == 'zh':
        # Match Qwen's Chinese mixed-language units: individual Han characters,
        # contiguous Latin/number tokens, punctuation as boundaries.
        result, latin = [], []
        for char in text.lower():
            code = ord(char)
            cjk = (0x3400 <= code <= 0x4DBF or 0x4E00 <= code <= 0x9FFF
                   or 0xF900 <= code <= 0xFAFF or 0x20000 <= code <= 0x2A6DF
                   or 0x2A700 <= code <= 0x2B73F or 0x2B740 <= code <= 0x2B81F
                   or 0x2B820 <= code <= 0x2CEAF)
            kept = char == "'" or unicodedata.category(char).startswith(('L', 'N'))
            if cjk or not kept:
                if latin:
                    result.append(''.join(latin)); latin = []
                if cjk:
                    result.append(char)
            else:
                latin.append(char)
        if latin:
            result.append(''.join(latin))
        return result
    # Qwen3ForceAlignProcessor.tokenize_space_lang splits on whitespace, then
    # removes punctuation INSIDE each token (except the ASCII apostrophe).
    # Replacing punctuation with word boundaries breaks e.g. Thirty-six /
    # Thirtysix and I’ll / Ill. Apply the aligner's rule to both sides.
    cleaned = [''.join(c for c in word if c == "'" or
                       unicodedata.category(c).startswith(('L', 'N')))
               for word in alignment_text(text).lower().split()]
    return [word for word in cleaned if word]


def _trigger_edge_words(words, phrase, language='en'):
    flat=[]
    for w in words:
        flat.extend((t,w) for t in tokens(w['text'],language))
    goal=tokens(phrase,language)
    positions=[i for i in range(len(flat)-len(goal)+1) if [p[0] for p in flat[i:i+len(goal)]] == goal]
    if len(positions) != 1 or not goal:
        raise ValueError('Trigger phrase must match uniquely in forced-aligned monitoring speech')
    return flat[positions[0]][1], flat[positions[0]+len(goal)-1][1]


def trigger_end(words, phrase, language='en'):
    # Keep the existing end-only API for ASR validation and historical callers.
    return _trigger_edge_words(words, phrase, language)[1]['end_s']


def trigger_interval(words, phrase, language='en'):
    first, last = _trigger_edge_words(words, phrase, language)
    start, end = first.get('start_s'), last.get('end_s')
    if (not all(type(v) in (int, float) and isfinite(v) for v in (start, end))
            or not 0 <= start < end):
        raise ValueError('Trigger phrase needs a finite, ordered start/end alignment')
    return {'trigger_start_s': start, 'trigger_end_s': end}


def read_task_result(task, timeout=30.):
    """Wait for this job's atomic replacement to become visible across CPFS."""
    deadline=time.monotonic()+timeout
    while True:
        try:
            result=read(task['output'])
            if result.get('fingerprint')==task['fingerprint']:
                return result
        except FileNotFoundError:
            pass
        if time.monotonic()>=deadline:
            raise RuntimeError('Current ASR result is not visible: '+task['id'])
        time.sleep(.5)


def usable_result(result, task, end):
    exhausted_text=(task['kind']!='forced' and result.get('retry_exhausted') is True
                    and result.get('failure_reason')=='asr_alignment_failed'
                    and valid_text(result.get('text')))
    if result.get('status') != 'ok' and not exhausted_text:
        return False
    if task['kind'] != 'forced' and not valid_text(result.get('text')):
        return False
    if task['kind'] == 'forced' or (requires_alignment(task) and not exhausted_text):
        if not valid_word_times(result.get('words'), task.get('start_s',0.), end):
            return False
        if task.get('trigger_text'):
            try:
                trigger_end(result['words'],task['trigger_text'],task.get('language','en'))
            except ValueError:
                return False
    return True


def collect_tasks(manifest, output, asr_config):
    tasks, samples = [], []
    worker_hash = filehash(ROOT / 'evaluation/asr_worker.py')
    for item in manifest['items']:
        folder = sample_dir(output, item)
        state = read(folder / 'inference.json')
        if state['status'] != 'ok':
            raise ValueError('Missing complete model capture for ' + item['id'])
        recording = folder / 'audio/response.wav'
        audio_hash = filehash(recording)
        x, sr = mono(recording)
        spans = speech_regions(x, sr, gap=.6)
        response_tasks = []
        for index, (start, end) in enumerate(spans):
            name = f'response_{index:03d}'
            task = {'kind': 'transcribe', 'id': item['id'] + '/' + name,
                    'start_s': max(0., start-.12), 'end_s': min(len(x)/sr, end+.12)}
            if manifest['language'] != 'en':
                task['language'] = manifest['language']
            task['fingerprint'] = digest([worker_hash, asr_config, task, audio_hash])
            cache = folder / 'asr' / (name + '.json')
            task.update(audio=str(recording), output=str(cache))
            cached = read(cache) if cache.is_file() else {}
            if (cached.get('fingerprint') != task['fingerprint']
                    or not usable_result(cached, task, task['end_s'])):
                tasks.append(task)
            response_tasks.append(task)
        # INT-02 uses the annotated input boundary. For the other timed tasks
        # the release includes the original Qwen word times on clean input stems.
        anchors = [] if item['scenario'] == 'INT-02' else item['anchors']
        samples.append((item, folder, anchors, response_tasks, spans))
    return tasks, samples


def run_shard(taskfile, device, checkpoint, aligner, dtype):
    argv = [sys.executable, '-u', '-m', 'evaluation.asr_worker', '--tasks', str(taskfile),
            '--device', device, '--checkpoint', checkpoint, '--aligner', aligner, '--dtype', dtype]
    log = taskfile.with_suffix('.log')
    env = {**os.environ, 'OMP_NUM_THREADS': '4', 'TOKENIZERS_PARALLELISM': 'false'}
    with log.open('w') as stream:
        result = subprocess.run(argv, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, env=env)
    if result.returncode:
        raise RuntimeError(f'ASR worker on {device} exited {result.returncode}. See {log}')


def input_landmarks(item, clock, anchors):
    """Project fixed reference word times and input boundaries onto this capture."""
    packets = clock['input_packets']
    mapped = {}
    for k,v in item['timing'].items():
        # Durations, ratios and coverage are not absolute timestamps.
        if k.endswith('_s') and any(x in k for x in ('_start_','_end_')) and isinstance(v,(int,float)):
            if v <= clock['source_input_duration_s']+.001:
                mapped[k]=source_to_clock(v,packets,edge='start' if '_start_' in k else 'end')
    anchor_results={}
    for anchor in anchors:
        words=[{**w, 'start_s':source_to_clock(anchor['source_start_s']+w['start_s'],packets,edge='start'),
                     'end_s':source_to_clock(min(anchor['source_end_s'],anchor['source_start_s']+w['end_s']),packets)}
               for w in anchor['words']]
        anchor_results[anchor['name']]={'words':words,'source':anchor['provenance'],
                                        'start_s':words[0]['start_s'],'end_s':words[-1]['end_s']}
        if anchor['name']=='question':
            mapped.update(question_start_s=words[0]['start_s'], question_end_s=words[-1]['end_s'])
            if item['timing'].get('subtype')=='interruption_recall':
                mapped.update(interruption_start_s=words[0]['start_s'],interruption_end_s=words[-1]['end_s'])
        if anchor['name']=='initial_request':
            mapped['initial_request_end_s']=words[-1]['end_s']
        if anchor.get('trigger_text'):
            mapped.update(trigger_interval(words,anchor['trigger_text'],item.get('language','en')))
    return mapped, anchor_results


def finish_sample(item,folder,anchors,responses,spans):
    clock=read(folder/'alignment.json')
    errors=[];failures=[];alignment_failures=[];text_only=[]
    required=requires_alignment(item)
    if len(responses)!=len(spans):
        raise ValueError('ASR tasks do not cover every audible region: '+item['id'])
    def failed(task,result,reason,alignment_only=False):
        error=result.get('error') or reason
        if not alignment_only:
            errors.append(task['id']+': '+error)
        (alignment_failures if alignment_only else failures).append({'task_id':task['id'],'reason':reason,'error':error,
                         'attempts':result.get('attempts'),
                         'retry_exhausted':result.get('retry_exhausted',False),
                         'retry_history':result.get('retry_history',[])})
    mapped, anchor_results = input_landmarks(item, clock, anchors)
    segments=[]
    for task,span in zip(responses,spans):
        r=read_task_result(task)
        aligned=valid_word_times(r.get('words'),task.get('start_s',max(0.,span[0]-.12)),
                                 task.get('end_s',span[1]+.12))
        saved_text=(r.get('retry_exhausted') is True and r.get('failure_reason')=='asr_alignment_failed')
        if not valid_text(r.get('text')) or (r['status']!='ok' and not saved_text):
            failed(task,r,'asr_transcription_failed')
            continue
        segment={'start_s':span[0],'end_s':span[1],'text':r['text'], 'words':r['words'] if aligned else []}
        if not aligned:
            segment.update(alignment_status='text_only',time_basis='audio_region_only')
            text_only.append({'task_id':task['id'],'reason':r.get('alignment_error') or 'word_alignment_unavailable'})
            if required:
                failed(task,r,'asr_alignment_failed',alignment_only=True)
        segments.append(segment)
    text=' '.join(s['text'] for s in segments)
    transcript={'status':SKIPPED_STATUS if errors else 'ok', 'errors':errors,
                'engine':'Qwen3-ASR-1.7B + Qwen3-ForcedAligner-0.6B',
                'basis':clock['basis'], 'text':text, 'segments':segments,
                'speech_regions':spans, 'audible_silence':not spans,
                'anchors':anchor_results,'boundaries':mapped,
                'observation_end_s':clock['observed_until_s'],'input_end_s':clock['input_end_s'],
                'observation_tail_s':clock['observation_tail_s'],
                'observation_policy':clock['observation_policy'],
                'inference_fingerprint':read(folder/'inference.json')['fingerprint'],
                'assistant_audio_sha256':filehash(folder/'audio/response.wav'),
                'input_alignment_sha256':filehash(folder/'alignment.json'),
                'playback_censoring':read(folder/'inference.json')['window_censoring']}
    if failures:
        transcript.update(evaluation_skipped=True,skip_reason='asr_retries_exhausted',asr_failures=failures)
    if alignment_failures:
        transcript.update(duplex_status=DUPLEX_SKIPPED_STATUS,
                          duplex_skip_reason='text_time_alignment_failed',alignment_failures=alignment_failures)
    if failures or text_only or alignment_failures:
        transcript.update(alignment_required=required,text_only_segments=text_only)
    if item.get('language'):
        transcript['language'] = language_code(item['language'])
    transcript['fingerprint']=digest(transcript)
    write(folder/'transcript.json',transcript)
    (folder/'response.txt').write_text(text+'\n')


def main(a):
    manifest = a.manifest
    devices = a.devices
    dtype = getattr(a, 'asr_dtype', None) or ('float32' if devices == ['cpu'] else 'bfloat16')
    asr_config = {'checkpoint': a.checkpoint, 'aligner': a.aligner, 'dtype': dtype,
                  'device_type': devices[0].split(':')[0]}
    revisions = {model: REFERENCE_REVISIONS[model] for model in (a.checkpoint, a.aligner)
                 if model in REFERENCE_REVISIONS}
    if revisions:
        asr_config['hub_revisions'] = revisions
    tasks, samples = collect_tasks(manifest, a.output, asr_config)
    print(f'ASR: {len(tasks)} uncached tasks, {len(samples)} completed captures', flush=True)
    if tasks:
        checkpoint = checkpoint_path(a.checkpoint, revisions)
        aligner = checkpoint_path(a.aligner, revisions)
        jobs = []
        job_dir = a.output / 'asr_jobs' / str(time.time_ns())
        for index, device in enumerate(devices):
            subset = tasks[index::len(devices)]
            if subset:
                taskfile = job_dir / f'worker_{index}.json'
                write(taskfile, subset)
                jobs.append((taskfile, device, checkpoint, aligner, dtype))
        with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            list(pool.map(lambda job: run_shard(*job), jobs))
    failed=[];fallback=[];duplex_skipped=[]
    for args in samples:
        finish_sample(*args)
        transcript=read(args[1]/'transcript.json')
        if transcript['status']!='ok':
            failed.append(args[0]['id'])
        if transcript.get('text_only_segments'):
            fallback.append(args[0]['id'])
        if in_scope(args[0]['scenario'],args[0]['timing'].get('subtype')) and (transcript['status']!= 'ok' or transcript.get('duplex_status')==DUPLEX_SKIPPED_STATUS):
            duplex_skipped.append({'id':args[0]['id'],'scenario':args[0]['scenario'],
                                   'reason':transcript.get('skip_reason') or transcript['duplex_skip_reason'],
                                   'failures':transcript.get('asr_failures',[])+transcript.get('alignment_failures',[])})
    skipped=[{'id':item['id'],'scenario':item['scenario'],
              'reason':'asr_retries_exhausted','failures':read(folder/'transcript.json')['asr_failures']}
             for item,folder,*_ in samples if item['id'] in failed]
    summary={'selected':len(manifest['items']),'captures':len(samples),
             'eligible':len(samples)-len(failed),'skipped':len(failed),
             'max_retries':MAX_ASR_RETRIES,'max_attempts':MAX_ASR_RETRIES+1,
             'text_only_samples':fallback,'skipped_samples':skipped,
             'duplex_alignment_skipped':sum(r['reason']=='text_time_alignment_failed' for r in duplex_skipped),
             'duplex_skipped':len(duplex_skipped),'duplex_skipped_samples':duplex_skipped,
             'content_only_samples':[r['id'] for r in duplex_skipped if r['id'] not in failed]}
    write(a.output/'asr_summary.json', {**summary, 'models': asr_config})
    print(f'ASR: {len(samples)-len(failed)}/{len(samples)} content-eligible; '
          f'{len(fallback)} text-only; {len(failed)} transcription skips; '
          f'{len(duplex_skipped)} unavailable duplex timelines',flush=True)
    if failed:
        for item,folder,*_ in samples:
            if item['id'] in failed:
                print(item['id']+': '+'; '.join(read(folder/'transcript.json')['errors']),flush=True)
        if (a.output/'asr_jobs').exists():
            print('ASR task logs retained in',a.output/'asr_jobs',flush=True)
        print('Skipping ASR-invalid samples; continuing evaluation:',', '.join(failed),flush=True)
