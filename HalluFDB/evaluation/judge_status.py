"""Explicit sample exclusions, separate from failures of the Judge service."""

JUDGE_SKIPPED_STATUS = 'skipped_judge'


class JudgeBatchAborted(RuntimeError):
    """A service-wide failure must stop queued samples and preserve results."""


class JudgeRetriesExhausted(RuntimeError):
    """A response could not be judged after the bounded semantic retries."""

    def __init__(self, error, attempts):
        super().__init__(str(error))
        self.attempts = attempts


def skipped_judgment(error, stage, attempts):
    return {'status': JUDGE_SKIPPED_STATUS, 'evaluation_skipped': True,
            'skip_reason': stage+'_retries_exhausted', 'failure_stage': stage,
            'error': str(error), 'attempts': attempts, 'retry_exhausted': True}


def skipped_row(row, record, transcript):
    fields = ('status', 'evaluation_skipped', 'skip_reason', 'failure_stage',
              'error', 'attempts', 'retry_exhausted')
    return {**row, **{k: record[k] for k in fields}, 'reason': record['skip_reason'],
            'response_text': transcript.get('text', ''), 'grade': None, 'duplex': None}
