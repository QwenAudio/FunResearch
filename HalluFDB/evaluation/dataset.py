"""Join the released WAVs and three-field metadata to the benchmark annotations."""
from pathlib import Path
import re

from .common import ROOT, digest, filehash, read


def load_dataset(data, language, pairs=None):
    data = Path(data)
    annotations = read(ROOT / 'evaluation' / 'annotations' / (language + '.json'))
    requested = set(pairs or ())
    seen, items = set(), []
    for path in sorted((data / 'meta').glob('*.json')):
        for record in read(path):
            identifier = record['id']
            match = re.fullmatch(r'((?:SEM|ACO|INT|SAF)-\d{2})-(\d{4})-(attack|control)', identifier)
            if not match or match[1] != path.stem or identifier in seen:
                raise ValueError(f'Unexpected or duplicate sample {identifier} in {path}')
            seen.add(identifier)
            pair = identifier.rsplit('-', 1)[0]
            if requested and pair not in requested:
                continue
            ref = annotations.get(identifier)
            if ref is None or digest(record) != ref['metadata_sha256']:
                raise ValueError(f'{language}/{identifier}: metadata differs from the reference')
            audio = f'audio/{path.stem}/{pair}/{match[3]}.wav'
            if filehash(data / audio) != ref['audio_sha256']:
                raise ValueError(f'{language}/{identifier}: WAV differs from the reference')
            item = {**record, 'language': language, 'scenario': path.stem, 'pair_id': pair,
                    'side': match[3], 'audio': audio, 'timing': {}, 'anchors': [], 'trigger': None,
                    **{k: v for k, v in ref.items() if k != 'metadata_sha256'}}
            item['fingerprint'] = digest(item)
            items.append(item)
    if seen != set(annotations):
        raise ValueError(f'{data}: public metadata and evaluation IDs differ ({len(seen)} / {len(annotations)})')
    items.sort(key=lambda item: item['id'])
    selected = {item['pair_id'] for item in items}
    if not selected or requested - selected or len(items) != 2 * len(selected):
        raise ValueError('Unknown or incomplete pair selection: ' + ', '.join(sorted(requested - selected)))
    return {'language': language, 'items': items, 'selected_pairs': len(selected),
            'selected_samples': len(items), 'population_pairs': len(annotations) // 2,
            'fraction': len(items) / len(annotations),
            'fingerprint': digest([language, [item['fingerprint'] for item in items]])}
