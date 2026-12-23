#!/usr/bin/env python3
"""Export an allowlisted standalone bundle; never archive all of runtime/."""
import argparse
import json
from pathlib import Path
import shutil

from check_release import ROOT, check

ALLOW = ('README.md', 'LICENSE', 'PROVENANCE.json', '.gitignore', '.gitattributes', 'pyproject.toml',
         'requirements.txt', 'swift', 'examples/search_asr', 'tools',
         'runtime/search-asr', 'runtime/benchmarks', 'runtime/vendor/WeTextProcessing')


def selected(root):
    out = []
    for rel in ALLOW:
        p = root / rel
        if not p.exists():
            raise ValueError(f'Missing allowlisted path: {rel}')
        candidates = [p] if p.is_file() else p.rglob('*')
        for f in candidates:
            parts = f.relative_to(root).parts
            if any(x in ('.git', '__pycache__', '.pytest_cache') for x in parts):
                continue
            if f.name.startswith('._') or f.name == '.DS_Store' or f.suffix == '.pyc':
                continue
            if f.name.startswith('.env') and f.name != '.env.example':
                raise ValueError('A non-example .env file must not be packaged')
            if f.is_symlink():
                # Official WeText shares five test helpers via relative symlinks.
                # Export their contents, never a link to an external/private tree.
                vendor = (root / 'runtime/vendor/WeTextProcessing').resolve()
                if not (f.is_relative_to(vendor) and f.resolve().is_relative_to(vendor) and f.resolve().is_file()):
                    raise ValueError(f'Unsafe release symlink: {f.relative_to(root)}')
            if f.is_file():
                out.append(f)
    return sorted(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    dest = a.output.expanduser().resolve()
    if dest.exists() or dest == ROOT or dest.is_relative_to(ROOT):
        raise ValueError('Use a NEW destination outside this repository; nothing will be overwritten')
    check(ROOT)
    files = selected(ROOT)
    report = {'files': len(files), 'bytes': sum(f.stat().st_size for f in files),
              'allowlist': list(ALLOW), 'excludes': ['local binary environments', 'caches', 'logs', 'predictions', 'private data'],
              'dry_run': a.dry_run}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if a.dry_run:
        return
    dest.mkdir(parents=True, exist_ok=False)
    try:
        for f in files:
            to = dest / f.relative_to(ROOT)
            to.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, to)
        check(dest)
        (dest / 'RELEASE_COMPLETE.json').write_text(json.dumps(report, indent=2) + '\n')
    except Exception:
        # Keep incomplete exports for inspection; never delete a user directory.
        (dest / 'RELEASE_INCOMPLETE.txt').write_text('Export failed; inspect the original error.\n')
        raise


if __name__ == '__main__':
    main()

