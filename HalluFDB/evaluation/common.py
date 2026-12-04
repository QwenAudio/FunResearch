import hashlib
import json
import math
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[1]


def audit_dir(output):
    return Path(output) / 'audits'


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def filehash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def mono(path, rate=None):
    x, sr = sf.read(path, dtype='float32', always_2d=True)
    x = x.mean(axis=1)
    if rate and sr != rate:
        g = math.gcd(sr, rate)
        x = resample_poly(x, rate // g, sr // g)
        sr = rate
    return x, sr


def speech_regions(x, rate, gap=.25, minimum=.08):
    """Energy segmentation of CLEAN generated speech, never of mixed user input."""
    hop = max(1, round(rate * .01))
    a = np.pad(x, (0, (-len(x)) % hop))
    if not len(a):
        return []
    rms = np.sqrt(np.mean(a.reshape(-1, hop).astype(float) ** 2, axis=1))
    threshold = max(.001, float(rms.max()) * .015)
    active = np.flatnonzero(rms > threshold)
    if not len(active):
        return []
    groups = np.split(active, np.flatnonzero(np.diff(active) * .01 > gap) + 1)
    return [[float(g[0] * hop / rate), min(len(x) / rate, float((g[-1] + 1) * hop / rate))]
            for g in groups if (g[-1] - g[0] + 1) * hop / rate >= minimum]


def sample_dir(output, item):
    return Path(output) / item['scenario'] / item['id']


def source_to_clock(t, packets, edge='end'):
    """Use the adapter's declared sample map; Qwen reference uses identity."""
    if edge not in ('start','end'):
        raise ValueError('edge must be start or end')
    for p in packets:
        # Starts at a shared boundary belong to the next packet. Apply the
        # same tolerance to both ends so roundoff cannot leave an unmapped gap.
        inside=(p['source_start_s']-1e-9 <= t < p['source_end_s']-1e-9 if edge=='start'
                else p['source_start_s'] <= t <= p['source_end_s']+1e-9)
        if inside:
            # A start rounded just below this packet must not map before its
            # capture start, especially when the capture clock has a pause.
            source_t=max(t,p['source_start_s']) if edge=='start' else t
            return p['capture_start_s'] + source_t - p['source_start_s']
    if packets and abs(t - packets[-1]['source_end_s']) < .002:
        p = packets[-1]
        return p['capture_start_s'] + p['source_end_s'] - p['source_start_s']
    raise ValueError(f'Time {t} is outside captured input')
