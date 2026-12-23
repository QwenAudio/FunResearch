#!/usr/bin/env python3
"""Offline checks for the release assets; no network or GPU access."""
import argparse
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
AUDIO = re.compile(r'<\|startofspeech\|>!([^<]+)<\|endofspeech\|>')


def check(root=ROOT):
    root = Path(root).resolve()
    # Probe headers before parsing manifests: metadata and JSONL are LFS assets too.
    pointers = []
    for directory in ('runtime/search-asr', 'runtime/benchmarks'):
        for asset in (root / directory).rglob('*'):
            if asset.is_file() and asset.stat().st_size <= 1024:
                with asset.open('rb') as stream:
                    if stream.readline(128).strip() == b'version https://git-lfs.github.com/spec/v1':
                        pointers.append(asset.relative_to(root))
    if pointers:
        raise ValueError(f'{len(pointers)} unmaterialized Git LFS pointers '
                         f'(e.g. {min(pointers)}). Run git lfs install && git lfs pull, then retry.')
    for rel in ('runtime/private', 'runtime/training_data_20261027', 'runtime/experiments'):
        if (root / rel).exists():
            raise ValueError(f'Private/non-release directory remains: {rel}')
    for rel in ('LICENSE', 'PROVENANCE.json', 'examples/search_asr/prompts/search_asr.txt',
                'runtime/vendor/WeTextProcessing/LICENSE'):
        if not (root / rel).is_file():
            raise ValueError(f'Missing release file: {rel}')
    model = root / 'runtime/search-asr'
    if not (model / 'model.safetensors.index.json').is_file():
        raise ValueError('Model is not downloaded. Follow README.md to download '
                         'Gatsby1984/Search-ASR into runtime/search-asr; '
                         'private models require an authorized Hugging Face login.')
    index = json.loads((model / 'model.safetensors.index.json').read_text())
    shards = sorted(set(index['weight_map'].values()))
    for name in shards:
        if Path(name).name != name or not (model / name).is_file():
            raise ValueError(f'Missing/unsafe model shard: {name}')
    for name in ('config.json', 'args.json', 'tokenizer_config.json', 'tokenizer.json',
                 'chat_template.jinja', 'preprocessor_config.json', 'processor_config.json'):
        if not (model / name).is_file():
            raise ValueError(f'Missing HF metadata: {name}')
    args = json.loads((model / 'args.json').read_text())
    if args.get('dataset') or args.get('external_plugins') or args.get('model'):
        raise ValueError('Training source/plugin paths remain in model args.json')
    data = {}
    for lang, expected in (('zh', 395), ('en', 498)):
        source = root / f'runtime/benchmarks/{lang}.jsonl'
        rows = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
        if len(rows) != expected:
            raise ValueError(f'{lang}: expected {expected} samples, got {len(rows)}')
        ids = [row['sentence_id'] for row in rows]
        if len(set(ids)) != expected:
            raise ValueError(f'{lang}: duplicate sentence IDs')
        paths = []
        for row in rows:
            users = [m for m in row['messages'] if m['role'] == 'user']
            if len(users) != 1:
                raise ValueError(f'{lang}: expected one audio user message')
            matches = AUDIO.findall(users[0]['content'])
            if len(matches) != 1:
                raise ValueError(f'{lang}: expected one audio path')
            rel = Path(matches[0])
            if rel.is_absolute() or '..' in rel.parts:
                raise ValueError(f'{lang}: non-portable audio path')
            path = (source.parent / rel).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                raise ValueError(f'{lang}: audio is missing or outside release')
            paths.append(str(path))
        data[lang] = {'rows': len(rows), 'audio_references': len(paths), 'all_audio_present': True}
    # This is a targeted literal-key check, not a claim of exhaustive DLP scanning.
    checked = 0
    for base in (root / 'examples/search_asr', root / 'swift', root / 'tools', model):
        for f in base.rglob('*'):
            if not f.is_file() or f.suffix not in ('.py', '.sh', '.json', '.md', '.txt', '.toml', '.yaml', '.yml'):
                continue
            if f.stat().st_size > 3_000_000:
                continue
            if re.search(r'sk-[A-Za-z0-9_-]{20,}', f.read_text(errors='replace')):
                raise ValueError(f'Key-like literal found; value not displayed: {f.relative_to(root)}')
            checked += 1
    return {'model_shards': len(shards), 'model_weight_bytes': sum((model / s).stat().st_size for s in shards),
            'benchmarks': data, 'text_files_scanned': checked,
            'gpu_used': False, 'external_api_called': False,
            'note': 'Static/offline checks only; not a fresh GPU or API reproduction.'}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=ROOT)
    a = p.parse_args()
    print(json.dumps(check(a.root), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

