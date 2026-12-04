"""Read the judge key from the environment or an explicitly supplied dotenv file."""
import os
from pathlib import Path
import re


def load_key(path=None):
    names = ('EVAL_JUDGE_API_KEY', 'JUDGE_API_KEY')
    key = next((os.environ[name] for name in names if os.environ.get(name)), None)
    if not key and path:
        from dotenv import dotenv_values
        if not Path(path).is_file():
            raise ValueError(f'Judge credentials file does not exist: {path}')
        values = dotenv_values(path, interpolate=False)
        key = next((values[name] for name in names if values.get(name)), None)
    if not key or not key.strip():
        raise ValueError('Set EVAL_JUDGE_API_KEY or supply it in --judge-key-file')
    return re.sub(r'^Bearer\s+', '', key.strip(), flags=re.I)
