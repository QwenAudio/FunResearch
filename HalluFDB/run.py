"""Run the HalluFDB benchmark on the released English or Chinese data."""
import argparse
import asyncio
import fcntl
import os
from pathlib import Path

from evaluation import align, audit, inference, model_capture, report, score
from evaluation.common import ROOT, read
from evaluation.dataset import load_dataset
from models.adapter import QWEN_DIRECTORY, QWEN_MODEL, load_adapter, model_name


STAGES = ('validate', 'infer', 'asr', 'score', 'report', 'evaluate', 'all')


def devices(value):
    if value == 'cpu':
        return ['cpu']
    ids = value.split(',')
    if any(not token.isdecimal() for token in ids) or len(set(map(int, ids))) != len(ids):
        raise argparse.ArgumentTypeError('use cpu or distinct CUDA indices, e.g. 0,1')
    return [f'cuda:{int(token)}' for token in ids]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', nargs='?', choices=STAGES, help='Defaults to infer when --models is given')
    parser.add_argument('--models', nargs='+', action='extend', metavar='MODEL',
                        help=f'Model adapter names, e.g. --models my_model (default: {QWEN_MODEL})')
    parser.add_argument('--language', choices=('en', 'zh'), default='en')
    default_data = ROOT/'data'
    if not default_data.is_dir() and (ROOT.parent/'data').is_dir():
        default_data = ROOT.parent/'data'
    parser.add_argument('--data', type=Path, default=default_data, help='Released data root containing en/ and zh/')
    parser.add_argument('--output', type=Path, help='Run directory, or parent directory for multiple models')
    parser.add_argument('--pairs', nargs='+', metavar='PAIR_ID', help='Select complete attack/control pairs')
    parser.add_argument('--workers', type=int, default=8, help='Concurrent inference calls per model')
    parser.add_argument('--attempts', type=int, default=2, help='Maximum inference attempts per sample')
    parser.add_argument('--qwen-url', help='Override the realtime endpoint for the Qwen adapter')
    parser.add_argument('--devices', type=devices, default='0', help='Local ASR devices, e.g. 0,1 or cpu')
    parser.add_argument('--asr-dtype', choices=('bfloat16', 'float32'),
                        help='ASR and aligner precision (default: bfloat16 on accelerators, float32 on CPU)')
    parser.add_argument('--checkpoint', default='Qwen/Qwen3-ASR-1.7B', help='ASR model ID or local directory')
    parser.add_argument('--aligner', default='Qwen/Qwen3-ForcedAligner-0.6B', help='Forced aligner ID or local directory')
    parser.add_argument('--judge-model', default=os.getenv('JUDGE_MODEL') or 'deepseek-flash')
    parser.add_argument('--judge-workers', type=int, default=8)
    parser.add_argument('--judge-base-url', default=os.getenv('JUDGE_BASE_URL'),
                        help='OpenAI-compatible API root serving the judge model')
    parser.add_argument('--judge-key-file', type=Path, help='Optional dotenv file containing the judge API key')
    args = parser.parse_args(argv)
    if args.stage is None:
        if not args.models:
            parser.error('specify a stage or --models MODEL')
        # A trailing stage can be consumed by the variable-length --models option.
        args.stage = args.models.pop() if len(args.models) > 1 and args.models[-1] in STAGES else 'infer'
    selected = args.models
    if not selected and args.output and args.stage in ('asr', 'evaluate', 'score', 'report'):
        saved_config = args.output/'run_config.json'
        if saved_config.is_file():
            selected = [read(saved_config)['config']['model']]
    try:
        names = [model_name(name) for name in selected or [QWEN_MODEL]]
        if len(names) != len(set(names)):
            parser.error('each model may be selected only once')
        adapters = {name: load_adapter(name) for name in names
                    if name != QWEN_MODEL and args.stage in ('infer', 'all')}
    except ValueError as exc:
        parser.error(str(exc))
    if min(args.workers, args.attempts, args.judge_workers) < 1:
        parser.error('Worker counts and inference attempts must be positive')
    for field in ('checkpoint', 'aligner'):
        path = Path(getattr(args, field)).expanduser()
        if path.is_dir():
            setattr(args, field, str(path.resolve()))
    if args.judge_base_url:
        args.judge_base_url = args.judge_base_url.rstrip('/')
    args.data = (args.data / args.language).resolve()
    manifest = args.manifest = load_dataset(args.data, args.language, args.pairs)
    print(f"{args.language}: {manifest['selected_samples']} samples in {manifest['selected_pairs']} pairs", flush=True)
    if args.stage == 'validate':
        print('Reference metadata and WAV checksums verified.')
        return
    for name in names:
        run = argparse.Namespace(**vars(args))
        run.model = name
        directory = QWEN_DIRECTORY if name == QWEN_MODEL else name
        if args.output is None:
            run.output = ROOT / 'outputs' / args.language / directory
            if args.pairs:
                run.output /= 'pairs-' + manifest['fingerprint'][:12]
        elif len(names) > 1:
            run.output = args.output / directory
        run.output = run.output.resolve()
        run_model(run, adapters.get(name), parser)


def run_model(args, adapter, parser):
    if args.output.is_relative_to(args.data.parent):
        parser.error('Choose a run directory outside the input data')
    config = args.output / 'run_config.json'
    if args.stage not in ('infer', 'all') and not config.is_file():
        parser.error(f'No capture in {args.output}. Run infer with the same model and data first.')
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / '.run.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f'Another process is using {args.output}')
        if config.is_file():
            saved = read(config)
            if saved['config']['model'] != args.model:
                parser.error(f"{args.output} contains {saved['config']['model']}, selected {args.model}")
            if saved['manifest_fingerprint'] != args.manifest['fingerprint']:
                parser.error('The run was captured with different data, language or pairs')
        if args.stage in ('infer', 'all'):
            if args.model == QWEN_MODEL:
                asyncio.run(inference.run(args))
            else:
                model_capture.run(args, adapter)
            audit.run(args, capture_only=True)
        if args.stage in ('asr', 'evaluate', 'all'):
            align.main(args)
        if args.stage in ('score', 'evaluate', 'all'):
            audit.run(args, capture_only=False)
            score.main(args)
        if args.stage == 'report':
            audit.run(args, capture_only=False)
        if args.stage in ('report', 'score', 'evaluate', 'all'):
            report.main(args)


if __name__ == '__main__':
    main()
