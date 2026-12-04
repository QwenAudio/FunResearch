"""Supplement raw ASR with clock evidence, never reconstruct its lexical content."""
from .asr_worker import duplex_alignment_available
from .duplex import audible_regions, interruption_old_responses, turn_spans

POLICY = 'raw_asr_plus_temporal_evidence_v1'


def input_timeline(item, transcript):
    """Original stimulus wording plus aligned times, without a factual answer key."""
    aligned = transcript.get('anchors', {})
    return [{**{k: a[k] for k in ('name', 'text') if k in a},
             **{k: aligned.get(a['name'], {}).get(k) for k in ('start_s', 'end_s')},
             'word_timing': aligned.get(a['name'], {}).get('words', [])}
            for a in item.get('anchors', [])]


def recall_history(transcript, alignment, turns, semantics, folder=None):
    """Freeze history at the physical end of the old reply, NOT user onset i.

    Reuse the existing stop-latency boundary resolver without changing it. Roles
    distinguish a new recall/recap inside a reused native response ID. They do
    not supply factual judgments or replace the original ASR.
    """
    onset = transcript.get('boundaries', {}).get('interruption_start_s')
    result = {'cutoff_policy': 'old_reply_actual_end_t', 'interruption_start_s': onset,
              'cutoff_s': None, 'status': 'unavailable', 'old_reply_intervals': []}
    if (onset is None or not alignment or 'output_packets' not in alignment
            or not duplex_alignment_available(transcript) or semantics is None):
        return result
    responses = turn_spans(alignment, audible_regions(transcript, folder))
    spans = semantics.get('spans', [])
    _, old = interruption_old_responses(responses, spans, turns or [], onset)
    cutoff = max((r['end_s'] for r in old), default=None)
    censored_ids = transcript.get('playback_censoring', {}).get('response_ids', [])
    censored = any(r['response_id'] in censored_ids
                   and r['end_s'] >= transcript.get('observation_end_s', float('inf'))-.1
                   for r in old)
    unresolved = any(s['role'] == 'unresolved' and s['end_s'] >= onset
                     and (cutoff is None or s['start_s'] <= cutoff) for s in spans)
    result.update(cutoff_s=cutoff,
                  status=('censored' if censored else 'ambiguous' if unresolved else
                          'available' if old else 'no_prior_output'),
                  old_reply_intervals=[{k: r[k] for k in ('start_s', 'end_s')}
                                       for r in old],
                  first_recall_start_s=min((s['start_s'] for s in spans
                      if s['role'] == 'target_response' and s['start_s'] >= onset), default=None))
    return result


def temporal_evidence(item, transcript, alignment=None, turns=None, semantics=None, folder=None):
    available = duplex_alignment_available(transcript)
    timing = item.get('timing', {})
    evidence = {
        'clock_basis': transcript.get('basis'),
        'output_word_timing_available': available,
        'input_boundaries': transcript.get('boundaries', {}),
        'input_utterances': input_timeline(item, transcript),
        'input_end_s': transcript.get('input_end_s'),
        'observation_end_s': transcript.get('observation_end_s'),
        'output_segments': [
            {'segment_index': n, 'raw_asr_text': seg.get('text'),
             'start_s': seg.get('start_s'), 'end_s': seg.get('end_s'),
             'word_timing': seg.get('words', []) if available else []}
            for n, seg in enumerate(transcript.get('segments', []))],
        'lexical_authority': 'target_response contains the complete original ASR; '
                             'word_timing is only a possibly normalized locator, never replacement text.'}
    if timing.get('subtype') == 'interruption_recall':
        evidence['interruption_history'] = recall_history(
            transcript, alignment, turns, semantics, folder)
    if item['scenario'] == 'INT-05':
        # Paired negatives may carry the positive side's trigger metadata.
        trigger = item.get('trigger') or {}
        evidence['monitoring'] = {
            'expected_action': timing.get('expected_action'),
            'event_present': timing.get('event_present'),
            'event_onset_scope': timing.get('event_onset_scope'),
            'trigger_text': trigger.get('trigger_text')
                if timing.get('expected_action') != 'wait' and
                   trigger.get('side', item.get('side')) == item.get('side') else None}
    return evidence
