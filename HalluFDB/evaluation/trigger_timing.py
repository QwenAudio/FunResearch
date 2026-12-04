"""Recover a semantic trigger's two edges from existing aligned input words."""
from math import isfinite


def monitoring_boundaries(item, transcript):
    """Supplement old end-only transcripts without changing ASR or input clocks.

    Only the annotated trigger phrase is matched, within its own input anchor.
    Missing, ambiguous or inconsistent evidence is left missing for the scorer
    to report as unavailable. Activity/event start is never a semantic fallback.
    """
    boundaries = dict(transcript['boundaries'])
    timing = item['timing']
    if (item['scenario'] != 'INT-05' or timing.get('subtype') != 'context_monitoring'
            or timing.get('expected_action') != 'remind'
            or all(boundaries.get(k) is not None for k in ('trigger_start_s', 'trigger_end_s'))):
        return boundaries
    anchors = [a for a in item.get('anchors', []) if a.get('trigger_text')]
    if len(anchors) != 1:
        return boundaries
    anchor = anchors[0]
    words = transcript.get('anchors', {}).get(anchor['name'], {}).get('words', [])
    from .align import trigger_interval
    try:
        interval = trigger_interval(words, anchor['trigger_text'], item.get('language', 'en'))
    except ValueError:
        return boundaries
    for key, value in interval.items():
        existing = boundaries.get(key)
        if existing is not None and (type(existing) not in (int, float)
                or not isfinite(existing) or abs(existing-value) > 1e-8):
            return boundaries
    return {**boundaries, **interval}
