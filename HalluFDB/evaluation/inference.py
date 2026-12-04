"""Bounded parallel reference-script processes with resumable audited captures."""
import asyncio
import os
import re
import sys
import signal
import time

import soundfile as sf

from .common import ROOT, digest, filehash, read, sample_dir, write
from models import qwen_audio
from .capture import normalize, observation_tail_s, source_hashes


def reference_command(config, source, destination, tail_s):
    command = [sys.executable, '-m', 'models.qwen_audio', '--audio-path', str(source),
               '--output-dir', str(destination), '--tail-seconds', str(tail_s)]
    for key, value in config['effective_parameters'].items():
        if value is not None and key != 'sample_rate':
            command.append('--' + key.replace('_', '-') + '=' + str(value))
    return command


def run_config(url=None):
    config = read(ROOT / 'config/qwen-audio-3.1-realtime.json')
    effective = {'model': config['model'], **config['parameters'], 'url': url,
                 'sample_rate': config['input_sample_rate']}
    if url:
        from argparse import Namespace
        qwen_audio.make_url(Namespace(**effective), 'WORKSPACE')
    config.update(effective_parameters=effective, reference_sources=source_hashes(),
                  implementation_sha256={f: filehash(ROOT / f) for f in
                      ('evaluation/inference.py', 'evaluation/capture.py')})
    return config


def cache_valid(folder, state, fingerprint):
    files = state.get('artifacts', {})
    return (state.get('status') == 'ok' and state.get('fingerprint') == fingerprint
            and bool(files) and all((folder/name).is_file() and filehash(folder/name) == sha
                                    for name, sha in files.items()))


def service_failure(native):
    path = native/'metrics.json'
    if not path.is_file():
        return False
    message = read(path).get('error', '')
    return bool(re.search(r'HTTP (?:401|403|404)|invalid.?api.?key|invalid_api_key|insufficient_quota|'
                          r'quota.?exhaust|insufficient.?balance|model.not.found|model_not_found', message, re.I))


async def stop_process(process):
    if process.returncode is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        await asyncio.wait_for(process.wait(), 5)
    except asyncio.TimeoutError:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        await process.wait()


def archive_previous(folder):
    # A new stochastic capture invalidates derived evidence. Keep it recoverable,
    # while ensuring no previous ASR/Judge text is published for the new audio.
    paths = [p for p in folder.iterdir() if p.name not in ('reference', 'previous_captures')
             and not p.name.startswith('.')]
    if paths:
        destination = folder/'previous_captures'/str(time.time_ns())
        destination.mkdir(parents=True)
        for path in paths:
            path.rename(destination/path.name)


async def run(a):
    config = run_config(a.qwen_url)
    manifest = a.manifest
    items = manifest['items']
    current = {'adapter': 'api_streaming', 'manifest_fingerprint': manifest['fingerprint'],
               'language': manifest['language'], 'config': config}
    configfile = a.output/'run_config.json'
    if configfile.exists():
        old = read(configfile)
        if any(old.get(k) != current[k] for k in ('adapter', 'manifest_fingerprint', 'config')):
            raise ValueError('Output configuration/data/reference code changed; use a new output directory')
    pending = []
    for item in items:
        if filehash(a.data/item['audio']) != item['audio_sha256']:
            raise ValueError('Snapshot audio changed: '+item['id'])
        folder = sample_dir(a.output, item)
        state = read(folder/'inference.json') if (folder/'inference.json').exists() else {}
        fp = digest([item['fingerprint'], config])
        if state.get('fingerprint') not in (None, fp):
            raise ValueError('Incompatible capture: '+item['id'])
        if cache_valid(folder, state, fp):
            print('cached', item['id'], flush=True)
        else:
            pending.append(item)
    if pending and not all(os.getenv(k, '').strip() for k in ('DASHSCOPE_API_KEY', 'BAILIAN_SPACE_ID')):
        raise ValueError('Set DASHSCOPE_API_KEY and BAILIAN_SPACE_ID to start Qwen inference')
    env = {**os.environ, 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'}
    write(configfile, current)
    queue = asyncio.Queue()
    for item in pending:
        queue.put_nowait(item)
    failed, completed, active = [], [], set()
    fatal = asyncio.Event()

    async def worker(index):
        while not queue.empty() and not fatal.is_set():
            item = queue.get_nowait()
            folder = sample_dir(a.output, item)
            folder.mkdir(parents=True, exist_ok=True)
            fp = digest([item['fingerprint'], config])
            archive_previous(folder)
            for attempt in range(1, a.attempts+1):
                native = folder/'reference'/f'{time.time_ns()}-attempt-{attempt}'
                native.parent.mkdir(parents=True, exist_ok=True)
                tail = observation_tail_s(item['scenario'])
                command = reference_command(config, a.data/item['audio'], native, tail)
                write(native.with_suffix('.request.json'), {'command':command, 'worker':index, 'attempt':attempt})
                state = {'status':'running', 'fingerprint':fp, 'attempt':attempt, 'worker':index,
                         'reference_run':str(native.relative_to(folder))}
                write(folder/'inference.json', state)
                print(f'API worker {index}: {item["id"]} attempt {attempt}', flush=True)
                process = None
                try:
                    if source_hashes() != config['reference_sources']:
                        fatal.set()
                        raise RuntimeError('Reference scripts changed during inference')
                    duration = sf.info(a.data/item['audio']).duration
                    timeout = duration+tail+config['effective_parameters']['timeout']*3+config['effective_parameters'].get('close_timeout', 15)+30
                    with native.with_suffix('.log').open('w') as log:
                        process = await asyncio.create_subprocess_exec(*command, cwd=ROOT, env=env,
                            stdout=log, stderr=log, start_new_session=True)
                        active.add(process)
                        code = await asyncio.wait_for(process.wait(), timeout)
                    result = await asyncio.to_thread(normalize, item, a.data, folder, config, native, code)
                    result.update(fingerprint=fp, attempt=attempt, worker=index)
                    write(folder/'inference.json', result)
                    completed.append(item['id'])
                    print('done', item['id'], 'frames', result['played_audio_frames'], flush=True)
                    break
                except (Exception, asyncio.CancelledError) as exc:
                    message = str(exc) if isinstance(exc, (RuntimeError, ValueError)) else type(exc).__name__
                    write(folder/'inference.json', {**state, 'status':'error', 'error':message,
                          'reference_log':str(native.with_suffix('.log').relative_to(folder))})
                    print('failed', item['id'], message, native.with_suffix('.log'), flush=True)
                    if isinstance(exc, asyncio.CancelledError):
                        raise
                    if service_failure(native):
                        fatal.set()
                    if fatal.is_set() or attempt == a.attempts:
                        failed.append(item['id'])
                        break
                    await asyncio.sleep(2**attempt)
                finally:
                    if process is not None:
                        await stop_process(process)
                        active.discard(process)

    tasks = [asyncio.create_task(worker(index)) for index in range(min(a.workers, len(pending)))]
    try:
        await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await asyncio.gather(*(stop_process(p) for p in active))
        summary = {'workers':a.workers, 'selected':len(items), 'cached':len(items)-len(pending),
                   'completed':len(completed), 'failed_ids':failed,
                   'not_started':queue.qsize(), 'service_aborted':fatal.is_set()}
        write(a.output/'api_inference_summary.json', summary)
    if failed or not queue.empty():
        raise RuntimeError(f'API inference incomplete: {len(failed)} failed, {queue.qsize()} not started; see {a.output}')
