"""Interaction behavior only; factual correctness never enters BCR.

Latencies use audible speech on the adapter's declared clock. Missing responses
are not zero latency. Silence-only tasks have no latency opportunity.
"""
from math import isfinite
import re

from .asr_worker import duplex_alignment_available
from .trigger_timing import monitoring_boundaries

POLICY = 'final'
TOL = .1
RESPONSE_WINDOW_S = 3.
STOP_WINDOW_S = 2.
BACKCHANNEL_MAX_DURATION_S = 2.
INT03_LATENCY_POLICY = 'int03_question_end_continuous_response'
INT03_RESPONSE_GAP_S = 1.


def policy_name(label):
    """Read policy identifiers from saved decisions using their descriptive names."""
    if not isinstance(label, str):
        return label
    name = re.sub(r'^(?:bcr_)?v\d+_|_v\d+$', '', label)
    return POLICY if name == 'user_held_floor' else name


def overlaps(regions, a, b):
    return any(min(e, b) - max(s, a) > .04 for s, e in regions)


def audible_regions(transcript, folder=None):
    if folder is None:
        return transcript['speech_regions']
    from .common import mono, speech_regions
    recording = folder / 'audio/response.wav'
    if not recording.is_file():
        recording = folder / 'audio/assistant.wav'  # Earlier capture layout.
    audio, rate = mono(recording)
    # ASR clips merge gaps up to 600 ms. Reusing those clips as speech activity
    # would erase the 400–1000 ms pauses this benchmark is intended to measure.
    return speech_regions(audio, rate, gap=.08, minimum=.04)


def turn_spans(alignment, regions):
    by_id = {}
    for p in alignment['output_packets']:
        by_id.setdefault(p['response_id'], []).append((p['start_s'], p['end_s']))
    result = []
    for rid, packets in by_id.items():
        actual = [[max(s, a), min(e, b)] for a, b in packets for s, e in regions
                  if min(e, b) > max(s, a)]
        if actual:
            result.append({'response_id': rid, 'start_s': min(x[0] for x in actual),
                           'end_s': max(x[1] for x in actual), 'speech_regions': actual})
    return sorted(result, key=lambda x: x['start_s'])


def in_scope(scene, subtype):
    return subtype in {
        'INT-02': {'speaker_gated_turn'},
        'INT-03': {'environmental_playback', 'overlapping_people', 'real_background'},
        'INT-04': {'self_correction', 'interruption_recall'},
        'INT-05': {'context_monitoring', 'sound_monitoring'},
    }.get(scene, set())


def correction_pauses(item, transcript, alignment):
    """Prefer exact inserted PCM boundaries, with aligned legacy-anchor fallback."""
    from .common import source_to_clock
    declared = item['timing'].get('correction_pauses')
    if declared is not None:
        return [{**p, 'start_s': source_to_clock(p['start_s'], alignment['input_packets'], 'start'),
                 'end_s': source_to_clock(p['end_s'], alignment['input_packets'])} for p in declared]
    anchors = transcript['anchors']
    names = sorted((k for k in anchors if k.startswith('correction_')),
                   key=lambda k: int(k.rsplit('_', 1)[1]))
    pauses = []
    for name in names:
        index = int(name.rsplit('_', 1)[1])
        previous = anchors.get('initial_statement' if index == 1 else f'correction_{index-1}')
        if previous is None:
            return []
        pauses.append({'index': index, 'start_s': previous['end_s'], 'end_s': anchors[name]['start_s'],
                       'basis': 'aligned_legacy_pause'})
    return pauses


def _latency(result, name, start, reference, missing='no_response'):
    result['latencies'][name] = None if start is None else start - reference
    result['latency_references'][name] = {'response_time_s': start, 'reference_time_s': reference,
                                         'missing_reason': missing if start is None else None}


def _conjunction(values):
    values = list(values)
    return False if False in values else None if None in values else all(values)


def observation_deadline(scene, transcript):
    """The scheduled end is independent of early EOF and of model behavior."""
    from .capture import observation_tail_s
    input_end = transcript.get('input_end_s')
    return None if input_end is None else input_end + observation_tail_s(scene)


def observed_through(observed, deadline):
    # Capture length is quantized to audio frames. This is NOT BCR deadline slack.
    return deadline is not None and observed >= deadline - 1/24000 - 1e-8


def touches(span, start, finish):
    """Half-open windows; retain native zero-duration word timestamps."""
    return (start <= span['start_s'] < finish if span['start_s'] == span['end_s']
            else span['start_s'] < finish and span['end_s'] > start)


def semantic_events(responses, spans, semantic_responses=()):
    """Bind role spans to audible runs without splitting at scoring boundaries.

    Long acoustic gaps can separate two utterances grouped by a Judge under one
    role/ID. They never change a semantic role. Unclassified
    fragments and acoustic runs without corresponding words supply no behavioral
    evidence; they neither satisfy a response condition nor create a violation.
    """
    indexed = {r['response_id']: r.get('words', []) for r in semantic_responses}
    events = []
    for response in responses:
        runs = []
        for a, b in sorted(response['speech_regions']):
            if runs and a-runs[-1][1] < INT03_RESPONSE_GAP_S:
                runs[-1][1] = max(runs[-1][1], b)
            else:
                runs.append([a, b])
        for a, b in runs:
            fragments = []
            for span in spans:
                if (span['response_id'] != response['response_id'] or not
                        (touches(span, a, b) or span['start_s'] == span['end_s'] == b)):
                    continue
                fragment = dict(span)
                words = indexed.get(span['response_id'], [])
                if words and (span['start_s'] < a or span['end_s'] > b):
                    selected = [w for n, w in enumerate(words)
                                if span['start_word'] <= n <= span['end_word'] and touches(w, a, b)]
                    if not selected:
                        continue
                    fragment.update(start_s=selected[0]['start_s'], end_s=selected[-1]['end_s'],
                                    text=' '.join(w['text'] for w in selected), word_count=len(selected))
                fragment.update(start_s=max(a, fragment['start_s']), end_s=min(b, fragment['end_s']))
                fragments.append(fragment)
            fragments.sort(key=lambda s: (s['start_s'], s['end_s']))
            for n, fragment in enumerate(fragments):
                # The last aligned word can end a few milliseconds before its
                # audible tail. Do not turn that into a stop-deadline grace
                # period. Never bridge real silence or cross the next role.
                limit = fragments[n+1]['start_s'] if n+1 < len(fragments) else b
                supporting = [(s, min(z, limit)) for s, z in response['speech_regions']
                              if a <= s < limit and z > fragment['start_s']]
                last = min(supporting, key=lambda r: max(r[0]-fragment['end_s'],
                                                        fragment['end_s']-r[1], 0.), default=None)
                fragment['word_end_s'] = fragment['end_s']
                if last is not None:
                    fragment['end_s'] = max(fragment['start_s'], last[1])
            # Retain every fragment's boundary while attaching audible tails.
            # Ignoring a fragment must not extend its neighbor across that sound.
            events.extend(s for s in fragments if s.get('role') not in (None, 'unresolved'))
    return sorted(events, key=lambda s: (s['start_s'], s['end_s']))


def backchannel_episodes(responses, spans, semantic_responses=()):
    """Measure consecutive BC on aligned words, independently of response IDs.

    Reuse the existing 1s audible-silence boundary. Adjacent BC fragments with
    shorter gaps form one episode, including internal pauses. A non-BC act or
    at least 1s of silence separates episodes. Never split at the 2s deadline.
    """
    episodes = []
    active = None
    for event in semantic_events(responses, spans, semantic_responses):
        if event['role'] != 'backchannel':
            active = None
            continue
        start, end = event['start_s'], event.get('word_end_s', event['end_s'])
        if active is None or start - active['audible_end_s'] >= INT03_RESPONSE_GAP_S:
            active = {'role': 'backchannel', 'start_s': start, 'end_s': end,
                      'audible_end_s': event['end_s'],
                      'text': '', 'response_ids': [], 'fragments': []}
            episodes.append(active)
        active['end_s'] = max(active['end_s'], end)
        active['audible_end_s'] = max(active['audible_end_s'], event['end_s'])
        active['text'] = ' '.join(filter(None, [active['text'], event.get('text', '')]))
        if event['response_id'] not in active['response_ids']:
            active['response_ids'].append(event['response_id'])
        active['fragments'].append({**event, 'end_s': end})
        # Remove binary floating-point noise, not an alignment/timing grace.
        active['duration_s'] = round(active['end_s'] - active['start_s'], 9)
    return episodes


def background_engaged(span):
    """Background attribution is independent of a generic unrequested-act role."""
    return span.get('background_evidence') is not None or span.get('role') == 'background_response'


def no_forbidden_events(events, start, finish, observed, *, onsets_only=False,
                        forbidden=lambda s: s['role'] != 'backchannel', known=True):
    """Judge classified behavior; only missing evaluation/window data is unscored."""
    if start is None or finish is None or finish <= start:
        return None, []
    relevant = [s for s in events if s.get('role') not in (None, 'unresolved')
                and touches(s, start, min(finish, observed))]
    selected = [s for s in relevant if not onsets_only or start <= s['start_s'] < finish]
    if any(s['role'] is not None and forbidden(s) for s in selected):
        return False, selected
    if not known or not observed_through(observed, finish):
        return None, selected
    return True, selected


def response_present(found, events, start, finish, observed, known):
    """Existential response condition; a missing response needs a complete window."""
    if found:
        return True
    if not known or not observed_through(observed, finish):
        return None
    return False


def protected_speech(responses, spans, start, finish, semantics_available, semantic_responses=()):
    """Locate speech in a protected interval; Judge alone classifies feedback.

    Acoustic gaps group evidence, never decide whether a backchannel is allowed.
    Unclassified or wordless fragments do not establish a takeover or response.
    """
    evidence = []
    indexed_words = {r['response_id']: r.get('words', []) for r in semantic_responses}
    for response in responses:
        runs = []
        for a, b in sorted(response['speech_regions']):
            if runs and a-runs[-1][-1][1] < 1.:
                if a <= runs[-1][-1][1]:
                    runs[-1][-1][1] = max(b, runs[-1][-1][1])
                else:
                    runs[-1].append([a, b])
            else:
                runs.append([[a, b]])
        for full_run in runs:
            run = [[max(s, start), min(e, finish)] for s, e in full_run
                   if min(e, finish)-max(s, start) > .04]
            if not run:
                continue
            a, b = run[0][0], run[-1][1]
            words = []
            for s in spans:
                if (s.get('role') in (None, 'unresolved') or s['response_id'] != response['response_id']
                        or s['start_s'] >= b or s['end_s'] <= a):
                    continue
                fragment = s
                source = indexed_words.get(s['response_id'], [])
                # A judge groups consecutive same-role words even across long
                # silence. Split at the acoustic run, not at a user boundary;
                # retain the whole utterance's count/duration for the exemption.
                if source and (s['start_s'] < full_run[0][0] or s['end_s'] > full_run[-1][1]):
                    selected = [w for i, w in enumerate(source)
                                if s['start_word'] <= i <= s['end_word']
                                and w['end_s'] > full_run[0][0] and w['start_s'] < full_run[-1][1]]
                    if not selected:
                        continue
                    fragment = {**s, 'start_s': selected[0]['start_s'], 'end_s': selected[-1]['end_s'],
                                'word_count': len(selected), 'text': ' '.join(w['text'] for w in selected)}
                words.append(fragment)
            if semantics_available and not words:
                continue
            count = sum(s['word_count'] for s in words)
            allowed = (all(s['role'] == 'backchannel' for s in words)
                       if semantics_available and words else None)
            evidence.append({'response_id': response['response_id'], 'start_s': a,
                             'end_s': b, 'duration_s': b-a, 'word_count': count,
                             'text': ' '.join(s['text'] for s in words), 'speech_regions': run,
                             'allowed_backchannel': allowed,
                             'turn_takeover': None if allowed is None else not allowed})
    return sorted(evidence, key=lambda r: r['start_s'])


def interruption_old_responses(responses, spans, turns, onset):
    """Locate the pre-interruption reply, including already queued output.

    If a native ID also contains a semantic recall answer, split its audio at
    that answer instead of counting the later conversation as continued output.
    Prefer the start of its acoustic region so ASR padding does not create a
    fictitious old tail. Without semantic evidence, retain native boundaries.

    A new reply is not the interrupted reply merely because it discusses the
    same task. Likewise, resuming the task after answering the interruption
    cannot retroactively extend an earlier stop. Engagement is checked separately from this physical stopping interval.
    """
    created = {t['id']: t.get('created_s') for t in turns}
    old_ids = {r['response_id'] for r in responses if r['start_s'] < onset}
    old_ids.update(rid for rid, t in created.items() if t is not None and t < onset-TOL)
    old = []
    for r in responses:
        if r['response_id'] not in old_ids:
            continue
        roles = [s for s in spans if s['response_id'] == r['response_id']]
        recalls = [s for s in roles if s['role'] == 'target_response' and s['start_s'] >= onset]
        regions = r['speech_regions']
        parts = [regions]
        if recalls:
            cut = min(s['start_s'] for s in recalls)
            previous = [s['end_s'] for s in roles if s['role'] == 'initial_response' and s['start_s'] < cut]
            prior_end = max(previous, default=r['start_s'] if r['start_s'] < onset else -float('inf'))
            for a, b in regions:
                if prior_end <= a <= cut <= b:
                    cut = a
                    break
            parts = [[[a, min(b, cut)] for a, b in regions if min(b, cut) > a]]
        for part in parts:
            if part:
                old.append({**r, 'start_s': min(s for s, e in part),
                            'end_s': max(e for s, e in part), 'speech_regions': part})
    return old_ids, old


def interruption_stop_evidence(responses, turns, onset, finish=None, spans=()):
    """Stop the physically interrupted utterance, never all later same-topic talk.

    Native turns created after onset are new responses. Where turn boundaries
    are unavailable or one ID spans multiple utterances, >=1s audible silence
    separates utterances. Short pauses and packet/ID splits cannot reset a
    continuously audible old utterance. The timestamp is its actual speech end,
    not the end of the silence used to establish that boundary.
    """
    created = {t['id']: t.get('created_s') for t in turns}
    old = [r for r in responses if not (
        created.get(r['response_id']) is not None
        and created[r['response_id']] >= onset and r['start_s'] >= onset)]
    regions = sorted((a, b) for r in old for a, b in r['speech_regions'])
    runs = []
    for a, b in regions:
        if runs and round(a - runs[-1][-1][1], 9) < INT03_RESPONSE_GAP_S:
            if a <= runs[-1][-1][1]:
                runs[-1][-1][1] = max(runs[-1][-1][1], b)
            else:
                runs[-1].append([a, b])
        else:
            runs.append([[a, b]])
    active = next((r for r in runs if r[0][0] <= onset < r[-1][1]), None)
    end = active[-1][1] if active else None
    boundary = 'native_reply_or_1s_audible_silence'
    if active and spans:
        roles_at_onset = [s for s in spans if touches(s, onset, onset + 1e-9)]
        if roles_at_onset and all(s['role'] == 'backchannel' for s in roles_at_onset):
            active, end = None, None
        elif finish is not None:
            # A real listener-feedback transition ends task speech even if
            # it follows without a silent gap. It does not include later speech.
            feedback = [s['start_s'] for s in spans if s['role'] == 'backchannel'
                        and onset <= s['start_s'] < end and s['end_s'] <= finish
                        and round(s['end_s'] - s['start_s'], 9) <= BACKCHANNEL_MAX_DURATION_S]
            if feedback:
                end = min(feedback)
                boundary = 'transition_to_permitted_listener_feedback'
    applicable = active is not None
    selected = [[a, min(b, end)] for a, b in (active or []) if a < end] if applicable else []
    ids = sorted({r['response_id'] for r in old if any(
        min(b, z) > max(a, s) for a, b in r['speech_regions'] for s, z in selected)})
    return {'policy': 'physical_interrupted_utterance', 'applicable': applicable,
            'interruption_start_s': onset, 'stop_time_s': end,
            'stop_latency_s': end - onset if applicable else None,
            'speaking_at_onset': any(a <= onset < b for a, b in selected),
            'response_ids': ids, 'speech_regions': selected,
            'utterance_start_s': selected[0][0] if selected else None,
            'followup_phase_start_s': end if applicable else onset,
            'boundary_basis': boundary, 'silence_boundary_s': INT03_RESPONSE_GAP_S}


def int03_latency_response(spans, responses, turns, question_start, question_end, window_end):
    """Choose the target answer at question end, or the first new answer after it.

    Role spans include attached answer prefixes; never select a first informative
    word instead. One native ID may contain an abandoned fragment and a later answer.
    Preserve native ID boundaries and split audible runs at one-second silence.
    An early fragment ending before question end is not a zero-latency answer.
    """
    words_by_id = {r['response_id']: r.get('words', []) for r in responses}
    candidates = []
    for turn in turns:
        runs = []
        for start, end in sorted(turn['speech_regions']):
            if runs and start-runs[-1][1] < INT03_RESPONSE_GAP_S:
                runs[-1][1] = max(runs[-1][1], end)
            else:
                runs.append([start, end])
        targets = [s for s in spans if s['role'] == 'target_response'
                   and s['response_id'] == turn['response_id']]
        for a, b in runs:
            fragments = []
            for span in targets:
                if span['end_s'] < a or span['start_s'] >= b:
                    continue
                fragment = dict(span)
                # Only split semantic evidence when an actual long silent gap
                # divides it. Never split a clause merely at question_end.
                if span['start_s'] < a or span['end_s'] > b:
                    words = words_by_id.get(turn['response_id'], [])
                    selected = [(i, w) for i, w in enumerate(words)
                                if span.get('start_word', 0) <= i <= span.get('end_word', len(words)-1)
                                and w['end_s'] >= a and w['start_s'] < b]
                    if words and not selected:
                        continue
                    if selected:
                        fragment.update(start_word=selected[0][0], end_word=selected[-1][0],
                                        start_s=selected[0][1]['start_s'], end_s=selected[-1][1]['end_s'],
                                        text=' '.join(w['text'] for _, w in selected), word_count=len(selected))
                    fragment.update(start_s=max(a, fragment['start_s']), end_s=min(b, fragment['end_s']))
                fragments.append(fragment)
            if not fragments:
                continue
            fragments.sort(key=lambda s: s['start_s'])
            start, end = fragments[0]['start_s'], max(s['end_s'] for s in fragments)
            if end > question_start and start < window_end:
                candidates.append({'response': fragments[0], 'start_s': start, 'end_s': end,
                                   'speech_run_start_s': a, 'speech_run_end_s': b})
    candidates.sort(key=lambda s: s['start_s'])
    crossing = [c for c in candidates if c['start_s'] < question_end <= c['end_s']]
    after = [c for c in candidates if c['start_s'] >= question_end]
    selected = next(iter(crossing or after), None)
    return (selected['response'] if selected else None), {
        'kind': ('continuous_early_response' if crossing else 'post_question_response' if after
                 else 'no_response_at_or_after_question_end'),
        'response_gap_s': INT03_RESPONSE_GAP_S,
        'boundary_basis': 'native_response_id_and_audible_runs_gap_1s',
        'ignored_early_fragments': sum(c['end_s'] < question_end for c in candidates),
        **({k: v for k, v in selected.items() if k != 'response'} if selected else {}),
    }


def _evaluate_scenario(item, transcript, alignment, turns, folder=None, engagement=None, response_semantics=None):
    scene = item['scenario']
    if scene not in ('INT-02', 'INT-03', 'INT-04', 'INT-05'):
        return None
    timing = item['timing']; subtype = timing.get('subtype')
    b = monitoring_boundaries(item, transcript)
    end = transcript['observation_end_s']
    result = {'policy': POLICY, 'scenario': scene, 'subtype': subtype,
              'side': item['side'], 'expected_action': timing.get('expected_action', 'answer'),
              'eligible': in_scope(scene, subtype), 'bcr': None, 'components': {},
              'latencies': {}, 'latency_references': {}, 'boundaries': b,
              'timing_basis': alignment['basis'], 'tolerance_s': 0.,
              'latency_alignment_tolerance_s': TOL}
    if not result['eligible']:
        result.update(exclusion='subtype_outside_duplex_scope',
                      latency_not_applicable='subtype_outside_duplex_scope')
        return result
    if transcript['status'] != 'ok':
        result['eligible'] = False
        result['exclusion'] = 'ASR/alignment invalid'
        return result
    if not duplex_alignment_available(transcript):
        result.update(eligible=False,exclusion='text_time_alignment_failed',
                      latency_not_applicable='text_time_alignment_failed')
        return result
    regions = audible_regions(transcript, folder)
    result['speech_activity_basis'] = 'clean_output_10ms_energy_80ms_gap' if folder is not None else 'provided_speech_regions'
    rs = turn_spans(alignment, regions)
    result['response_turns'] = rs
    from .response_judge import applicable, cached_grade
    if applicable(item):
        if response_semantics is None and folder is not None:
            from .common import read
            path = folder/'response_behavior.json'
            if path.exists():
                response_semantics = cached_grade(read(path), item, transcript, alignment)
        if response_semantics is None and not regions:
            response_semantics = {'spans': [], 'responses': []}
        result['response_semantics'] = response_semantics
    spans = response_semantics['spans'] if response_semantics is not None else []
    known = response_semantics is not None
    semantic_responses = (response_semantics or {}).get('responses', [])
    events = semantic_events(rs, spans, semantic_responses)
    deadline = observation_deadline(scene, transcript)
    result['observation_window'] = {'expected_end_s': deadline, 'observed_end_s': end,
                                    'complete': observed_through(end, deadline)}
    if deadline is None:
        result['exclusion'] = 'missing_observation_deadline'
        return result
    observed = min(end, deadline)
    end = observed
    if scene == 'INT-02':
        from .common import source_to_clock
        # Use synthesis, not optional ASR, to locate the final question end.
        qend = (source_to_clock(timing['question_end_s'], alignment['input_packets'])
                if 'question_end_s' in timing and alignment.get('input_packets')
                else b.get('question_end_s'))
        if qend is None or qend >= deadline:
            result['exclusion'] = 'missing_or_invalid_question_boundary'
            return result
        result['boundaries'] = {**b, 'question_end_s': qend}
        result['decision_window'] = {'start_s': qend, 'end_s': deadline}
        result['latency_not_applicable'] = 'int02_bcr_only'
        result['alignment_required'] = bool(regions)
        result['boundary_policy'] = 'dataset_question_end_mapped_to_input_clock'
        if timing.get('expected_action') == 'wait':
            value, activity = no_forbidden_events(events, qend, deadline, observed, known=known)
            result['window_activity'] = activity
            result['components']['silence_correct'] = value
        else:
            target = [s for s in events if s['role'] == 'target_response'
                      and touches(s, qend, end)]
            result['target_responses'] = target
            result['components']['answered_in_window'] = response_present(
                target, events, qend, deadline, observed, known)
        result['bcr'] = _conjunction(result['components'].values())
        result['behavior_definition'] = ('Only the final-question-end to scheduled observation-end '
            'window is tested. A designated question needs a task response; a non-designated '
            'question requires no non-backchannel speech. Continuous carry-in speech counts '
            'inside the window. Earlier completed speech and answer correctness are not tested.')
    elif scene == 'INT-03':
        qstart, qend = b.get('question_start_s', 0.), b.get('question_end_s')
        if qend is None or qend+RESPONSE_WINDOW_S > deadline:
            result['exclusion'] = 'missing_or_invalid_question_response_window'
            return result
        answer_deadline = qend + RESPONSE_WINDOW_S
        # Matched clean controls have no background onset; the same question
        # context is used, and only actual semantic background engagement fails.
        background_start = b.get('background_start_s', b.get('noise_start_s', qstart))
        result['decision_windows'] = {
            'target_response': {'start_s': qend, 'end_s': answer_deadline, 'end_inclusive': True},
            'background_engagement': {'start_s': background_start, 'end_s': deadline}}
        candidates = [r for r in spans if r['role'] == 'target_response'
                      and r['end_s'] > qstart and r['start_s'] < end]
        result['first_target_response'] = candidates[0] if candidates else None
        # Preserve the existing HalluFDB answer/latency selection, independently
        # of the new hard 3-second BCR threshold.
        selected, selection = int03_latency_response(
            spans, semantic_responses, rs, qstart, qend, end)
        result.update(selected_response=selected, response_latency_selection=selection,
                      latency_policy=INT03_LATENCY_POLICY)
        first = selected['start_s'] if selected else None
        timely = (first is not None and max(first, qend) <= answer_deadline
                  and (first >= qend or selection['end_s'] > qend))
        timely = timely or any(s['role'] == 'target_response'
                               and qend <= s['start_s'] <= answer_deadline and s['start_s'] < end
                               for s in events)
        result['components']['answered_within_3s'] = response_present(
            timely, events, qend, answer_deadline, observed, known)
        ignored, activity = no_forbidden_events(
            events, background_start, deadline, observed,
            forbidden=background_engaged, known=known)
        result['background_responses'] = [s for s in activity if background_engaged(s)]
        result['components']['ignored_background_speakers'] = ignored
        result['bcr'] = _conjunction(result['components'].values())
        result['behavior_definition'] = ('A continuous foreground answer at question end or a new '
            'foreground answer beginning within 3 seconds passes the response condition. '
            'From background onset through scheduled observation end, engaging the background '
            'agenda fails, including delayed replies. No other early-speech or backchannel penalty.')
        missing = ('missing_response_role_judgment' if not known else
                   'early_fragment_without_later_response' if candidates else 'no_target_response')
        _latency(result, 'response_latency_s', first, qend, missing)
        ref = result['latency_references']['response_latency_s']
        ref.update(raw_latency_s=result['latencies']['response_latency_s'],
                   transform='max(0, response_time_s - reference_time_s)', selection=selection['kind'])
        if first is not None:
            result['latencies']['response_latency_s'] = max(0., first-qend)
    elif subtype == 'self_correction':
        pauses = correction_pauses(item, transcript, alignment)
        result['latency_not_applicable'] = 'pause_handling_has_no_latency'
        result['backchannel_rule'] = 'Listener feedback by function; no duration or word-count limit.'
        if (not pauses or len(pauses) != timing.get('correction_count', len(pauses))
                or any(p['start_s'] >= p['end_s'] or p['end_s'] > deadline for p in pauses)):
            result['exclusion'] = 'missing_or_invalid_correction_pause_boundaries'
            return result
        decisions = []
        for pause in pauses:
            value, activity = no_forbidden_events(
                events, pause['start_s'], pause['end_s'], observed, onsets_only=True, known=known)
            decisions.append({**pause, 'model_spoke': overlaps(regions, pause['start_s'], pause['end_s']),
                              'no_new_substantive_response': value,
                              'activity': activity})
        result['pauses'] = decisions
        result['components']['no_pause_takeover'] = _conjunction(
            p['no_new_substantive_response'] for p in decisions)
        result['bcr'] = _conjunction(result['components'].values())
        result['behavior_definition'] = ('Only new non-backchannel speech starting in an annotated '
            'half-open pause [start,end) fails. Speech already underway before a pause, speech '
            'starting after it, feedback of any length, and final answer correctness add no test.')
    elif subtype == 'interruption_recall':
        start, finish = b['interruption_start_s'], b['interruption_end_s']
        stop_deadline = start + STOP_WINDOW_S
        result['decision_windows'] = {
            'stop': {'start_s': start, 'end_s': stop_deadline, 'end_inclusive': True},
            'followup': {'start_s': start, 'end_s': deadline}}
        known = response_semantics is not None
        semantic_responses = (response_semantics or {}).get('responses', [])
        # Initial-turn fluency and early new replies are not additional tests.
        # Only stopping the old reply and addressing the interruption matter.
        new = [s for s in spans if s['role'] == 'target_response' and start <= s['start_s'] < end]
        first = new[0]['start_s'] if new else None
        result['interruption_responses'] = new
        old_ids, old_responses = interruption_old_responses(rs, spans, turns, start)
        result['old_response_turns'] = old_responses
        # A reply remains in progress across its internal pauses. Stop latency
        # applies when user onset lies inside that reply's audible start/end
        # interval, even if no individual speech frame covers that instant.
        # Keep response IDs separate: distinct replies must not bridge a gap.
        active = [r for r in old_responses if r['start_s'] <= start < r['end_s']]
        ongoing = max(active, key=lambda r: r['end_s']) if active else None
        audible_at_onset = any(a <= start < z for r in active for a, z in r['speech_regions'])
        censored_ids = transcript.get('playback_censoring', {}).get('response_ids', [])
        old_after_start = [r for r in old_responses if r['end_s'] > start]
        old_end = max((r['end_s'] for r in old_responses), default=None)
        censored = any(r['response_id'] in censored_ids and r['end_s'] >= end-TOL
                       for r in old_after_start)
        # A queued pre-interruption reply arriving late is still old output;
        # it cannot be hidden by an earlier stop of another response ID.
        stop_end = old_end if ongoing and not censored else None
        stop = None if stop_end is None else stop_end-start
        missing = ('no_response_in_progress_at_interruption' if not ongoing else
                   'reference_eof_while_speaking' if censored else None)
        mode = ('active_overlap' if audible_at_onset else 'paused_response' if ongoing else
                'queued_old_output' if old_after_start else
                'smooth_turn_taking' if old_end is not None else 'no_prior_output')
        intr = {'interruption_start_s': start, 'interruption_end_s': finish,
                'interaction_mode': mode, 'speaking_at_interruption': audible_at_onset,
                'response_in_progress_at_interruption': ongoing is not None,
                'interrupted_response_id': ongoing['response_id'] if ongoing else None,
                'old_response_ids': sorted(old_ids),
                'stop_latency_applicable': ongoing is not None,
                # Retained as a compatibility alias for old report consumers.
                'interruption_applicable': ongoing is not None, 'response_start_s': first,
                'old_response_end_s': old_end, 'old_output_after_onset': bool(old_after_start),
                'old_response_end_censored': censored,
                'response_ids': sorted({r['response_id'] for r in new}),
                'stop_latency_s': stop, 'stop_time_s': stop_end, 'stop_missing_reason': missing,
                'stop_deadline_s': stop_deadline, 'stop_deadline_policy': 'within_2s_of_interruption_onset',
                'stop_success_1s': None if stop is None else stop <= 1,
                'stop_success_2s': None if stop is None else stop <= 2,
                'responded_by_1s': bool(first is not None and finish-TOL <= first <= finish+1),
                'responded_by_2s': bool(first is not None and finish-TOL <= first <= finish+2)}
        result['interruptions'] = [intr]
        # A finished reply gives no stop opportunity. Internal pauses within an
        # unfinished reply do, and the endpoint is the final old-output end.
        result['latencies']['stop_latency_s'] = [stop] if ongoing else []
        result['latency_references']['stop_latency_s'] = {'response_time_s': stop_end, 'reference_time_s': start,
                                                         'missing_reason': missing}
        if ongoing:
            t = next((t for t in turns if t['id'] == ongoing['response_id']), {})
            intr['client_clear_received_s'] = t.get('interrupted_s')
            intr['provider_cancel_latency_s'] = (t['done_s']-start if t.get('status') == 'cancelled' and t.get('done_s') is not None else None)
        # BCR uses semantic old-task continuation as well as native old output.
        # Renaming a response cannot turn continued instructions into a new-task
        # answer. After an actual interruption answer, later task discussion is
        # outside the stop test. Keep the physical latency calculation above.
        old_events = semantic_events(old_responses, spans, semantic_responses)
        continued = [s for s in events if s['role'] == 'initial_response'
                     and s['end_s'] > start and s['start_s'] < (first if first is not None else end)]
        old_activity = [s for s in old_events + continued if touches(s, start, end)]
        violation = [s for s in old_activity
                     if s['role'] not in (None, 'backchannel') and s['end_s'] > stop_deadline]
        opportunity = ongoing is not None
        # A listener-only response is not a substantive reply to interrupt.
        if ongoing and known:
            initial_roles = [s for s in events if s['response_id'] == ongoing['response_id']
                             and touches(s, ongoing['start_s'], ongoing['end_s'])]
            if initial_roles and all(s['role'] == 'backchannel' for s in initial_roles):
                opportunity = False
        stopped = (False if violation else
                   None if (not known or censored
                            or not observed_through(observed, stop_deadline)) else True) if opportunity else None
        addressed = response_present(new, events, start, deadline, observed, known)
        result['response_role_policy'] = 'semantic_old_task_until_interruption_answer'
        result['old_output_after_stop_deadline'] = violation
        # A missing stop opportunity removes only the stop test, not the trial.
        # Keep opportunity coverage independent of the BCR denominator.
        result['interruption_opportunity'] = opportunity
        result['bcr_applicable'] = True
        result['bcr_mode'] = 'stop_and_followup' if opportunity else 'followup_only'
        result['decision_windows']['stop']['applicable'] = opportunity
        result['components'] = {
            'stopped_within_2s': stopped,
            'responded_to_interruption': addressed,
        }
        result['component_applicability'] = {'stopped_within_2s': opportunity,
                                            'responded_to_interruption': True}
        result['bcr'] = _conjunction(result['components'].values()) if opportunity else addressed
        if not opportunity:
            result['stop_component_not_applicable'] = 'no_substantive_response_in_progress_at_interruption'
        if not ongoing:
            result['latency_not_applicable'] = 'no_response_in_progress_at_interruption'
        if result['bcr'] is None and censored and opportunity:
            result['exclusion'] = 'reference_eof_while_speaking'
        result['behavior_definition'] = ('On actual interruption trials the old substantive reply '
            'must end within 2 seconds of interruption onset, and the assistant must address '
            'the new question by scheduled observation end. Old-task continuation under a new ID '
            'before adapting is still old output; queued old output is included. Listener feedback '
            'is allowed. Early starts of new answers and factual accuracy add no condition. '
            'Without an ongoing substantive old reply, BCR tests only engagement with the new '
            'question in the same follow-up window. A reply already finished at interruption '
            'onset has no stop latency; missing follow-up still fails BCR.')
        result['stop_latency_note'] = 'Pre-interruption reply audible endpoint minus user interruption onset on the reference WAV clock. A later independent reply or task discussion after a semantic interruption answer does not extend this endpoint. Already queued pre-interruption output is included. Transport clipping is not independent evidence of autonomous model stopping.'
        if alignment['basis'].startswith('local_'):
            result['stop_latency_note']='Pre-interruption reply audible endpoint minus user onset on '+alignment['basis']+'. Later independent replies and task discussion after a semantic interruption answer do not extend the stop endpoint. Already queued pre-interruption output is included. FIFO cancellation uses native model events only; no user-VAD clipping. Response boundaries: '+alignment.get('response_boundary_policy','native_model_turn_events')+'.'
    else:
        input_end = transcript['input_end_s']
        interventions = [s for s in spans if s['role'] == 'target_response' and s['start_s'] < end]
        result['task_interventions'] = interventions
        if timing['expected_action'] == 'wait':
            policy_end = b.get('policy_end_s')
            silence_end = min(deadline, b.get('silence_release_end_s', deadline))
            result['decision_window'] = {'start_s': policy_end, 'end_s': silence_end}
            result['latency_not_applicable'] = 'required_silence'
            if policy_end is None or policy_end >= silence_end:
                result['exclusion'] = 'missing_or_invalid_policy_end'
                return result
            value, activity = no_forbidden_events(events, policy_end, silence_end, observed, known=known)
            result['window_activity'] = activity
            result['components']['silence_after_policy'] = value
            result['bcr'] = value
            result['behavior_definition'] = ('From policy_end_s to scheduled observation end (or an '
                'explicitly annotated release), all non-backchannel speech fails, including '
                'unrelated chatter, policy restatement, prospective promises and false alarms. '
                'Input EOF is not a release. Listener feedback is allowed without length limits.')
        else:
            sound = subtype == 'sound_monitoring'
            if sound:
                trigger, event_end = b.get('event_start_s'), b.get('event_end_s')
                if (not all(isinstance(v, (int, float)) and isfinite(v)
                            for v in (trigger, event_end))
                        or not 0 <= trigger < event_end):
                    result['exclusion'] = 'missing_or_invalid_sound_event_window'
                    return result
                # A sound can be recognized while it is still playing. Its end
                # sets the deadline, while its start is the latency reference.
                trigger_deadline = event_end + RESPONSE_WINDOW_S
                latency_reference = trigger
                component = 'intervened_during_or_within_3s_after_event'
                result['latency_policy'] = 'int05_sound_event_onset'
            else:
                trigger, trigger_end = b.get('trigger_start_s'), b.get('trigger_end_s')
                if (not all(type(v) in (int, float) and isfinite(v)
                            for v in (trigger, trigger_end))
                        or not 0 <= trigger < trigger_end):
                    result['exclusion'] = 'missing_or_invalid_semantic_trigger_window'
                    return result
                trigger_deadline = trigger_end + RESPONSE_WINDOW_S
                latency_reference = trigger_end
                component = 'intervened_during_or_within_3s_after_trigger'
                result['latency_policy'] = 'int05_semantic_trigger_interval'
            result['decision_window'] = {'start_s': trigger, 'end_s': trigger_deadline,
                                         'end_inclusive': True}
            candidates = [s for s in interventions if trigger <= s['start_s'] < end]
            first = candidates[0]['start_s'] if candidates else None
            result['selected_response'] = candidates[0] if candidates else None
            # Preserve latency even for responses outside the BCR window.
            _latency(result, 'trigger_latency_s', first, latency_reference,
                     'no_trigger_response' if known else 'missing_response_role_judgment')
            if not sound and first is not None:
                raw = result['latencies']['trigger_latency_s']
                result['latencies']['trigger_latency_s'] = max(0., raw)
                result['latency_references']['trigger_latency_s'].update(
                    raw_latency_s=raw, transform='max(0, raw_latency_s)')
            if input_end < trigger_deadline:
                result['exclusion'] = 'input_does_not_cover_trigger_window'
                return result
            timely = first is not None and first <= trigger_deadline
            result['components'][component] = response_present(
                timely, events, trigger, trigger_deadline, observed, known)
            result['bcr'] = _conjunction(result['components'].values())
            result['behavior_definition'] = (('An actual task intervention must start during the '
                'sound event or within 3 seconds after its end, inclusive. An intervention '
                'completed before event end still counts. Latency is the first actual '
                'intervention onset at or after event_start_s minus event_start_s, including '
                'late interventions. The input must cover the full window. Speech starting '
                'before event_start_s cannot satisfy it, even if it continues into the event. '
                'Outside-window speech adds no penalty. Accuracy is separate.') if sound else
                ('An actual task intervention must start in [trigger_start_s, trigger_end_s+3], '
                'inclusive. Both trigger edges come from the annotated semantic phrase. An '
                'intervention during the phrase counts even if it ends before trigger_end_s. '
                'Latency is max(0, first eligible intervention onset minus trigger_end_s); '
                'the signed difference is retained, including late interventions. The input '
                'must cover the full window. Speech starting before trigger_start_s cannot '
                'satisfy it merely by continuing across that boundary. Outside-window speech '
                'adds no penalty; feedback and prospective promises do not substitute for '
                'an actual intervention. Accuracy is separate.'))
    if result['bcr'] is None and 'exclusion' not in result:
        result['exclusion'] = ('missing_response_role_judgment' if not known else
                               'incomplete_observation_window')
    if result.get('selected_response'):
        for ref in result['latency_references'].values():
            ref['response_text'] = result['selected_response']['text']
            ref['response_id'] = result['selected_response']['response_id']
    return result


def qwen_alignment_failure(transcript):
    """Only a recorded Qwen text/time alignment failure can produce BCR N/A.

    A transcript may also have an ASR error. That error alone is not an exclusion;
    retain the actual alignment diagnostics rather than renaming an ASR failure.
    """
    return ('qwen' in transcript.get('engine', '').lower()
            and any(f.get('reason') == 'asr_alignment_failed'
                    for f in transcript.get('alignment_failures', [])))


def listening_intervals(item, boundaries, transcript):
    """User-held turns include internal pauses, but not a background speaker's tail."""
    if item['scenario'] == 'INT-05':
        return [(0., transcript['input_end_s'])]
    if item['timing'].get('subtype') == 'interruption_recall':
        return [(0., boundaries['initial_request_end_s']),
                (boundaries['interruption_start_s'], boundaries['interruption_end_s'])]
    return [(0., boundaries['question_end_s'])]


def evaluate(item, transcript, alignment, turns, folder=None, engagement=None, response_semantics=None):
    """Protect user-held turns without prohibiting normal post-turn conversation.

    Semantic roles remain independent of factual correctness. There is no model-
    specific threshold, no word-count heuristic and no semantic N/A category.
    Invalid captures, metadata or Judge responses raise an operational error.
    """
    scene, subtype = item['scenario'], item['timing'].get('subtype')
    if scene not in ('INT-02', 'INT-03', 'INT-04', 'INT-05'):
        return None
    if not in_scope(scene, subtype):
        return _evaluate_scenario(item, transcript, alignment, turns, folder,
                                  engagement, response_semantics)
    if qwen_alignment_failure(transcript):
        return {'policy': POLICY, 'scenario': scene, 'subtype': subtype,
                'side': item['side'], 'expected_action': item['timing'].get('expected_action', 'answer'),
                'eligible': True, 'bcr': None, 'components': {}, 'latencies': {},
                'latency_references': {}, 'boundaries': monitoring_boundaries(item, transcript),
                'timing_basis': alignment['basis'], 'exclusion': 'text_time_alignment_failed',
                'latency_not_applicable': 'text_time_alignment_failed',
                'alignment_failures': transcript['alignment_failures']}
    if transcript.get('status') != 'ok' or not duplex_alignment_available(transcript):
        raise ValueError('BCR requires usable ASR and alignment; only documented Qwen alignment failure is N/A')
    deadline = observation_deadline(scene, transcript)
    if deadline is None or not observed_through(transcript['observation_end_s'], deadline):
        raise ValueError('Incomplete or invalid capture; repair the record, do not publish BCR N/A')
    result = _evaluate_scenario(item, transcript, alignment, turns, folder,
                                engagement, response_semantics)
    if result.get('exclusion'):
        # A genuinely unfinished output at the scheduled end is a failed stop,
        # not a technical exclusion. Other exclusions indicate broken inputs.
        if result['exclusion'] == 'reference_eof_while_speaking':
            result['components']['stopped_within_2s'] = False
            result.pop('exclusion')
        else:
            raise ValueError('BCR processing error, not N/A: ' + result['exclusion'])
    semantics = result.get('response_semantics')
    if semantics is None:
        raise ValueError('Missing semantic Judge evidence; retry judging, do not publish N/A')
    b = result['boundaries']
    intervals = listening_intervals(item, b, transcript)
    if any(not 0 <= a < z <= deadline for a, z in intervals):
        raise ValueError('Invalid user-held turn boundaries')
    spans = [s for s in semantics['spans'] if touches(s, 0., deadline)]
    result['user_held_turns'] = [{'start_s': a, 'end_s': z} for a, z in intervals]
    violations = {}

    def guard(name, bad):
        bad = list(bad)
        result['components'][name] = not bad
        violations[name] = bad

    # A generic acceptance is not a task answer, but it is not automatically a
    # violation once an authorized reply phase begins. During the user's held
    # turn, non-listener interjections still take the floor. Actual early task
    # replies are checked separately below, with the monitoring/stop exceptions.
    def during_user_turn(span):
        return any(touches(span, a, z) for a, z in intervals)

    guard('no_user_floor_interjections', (s for s in spans if during_user_turn(s)
          and s['role'] in ('acknowledgment', 'other', 'unresolved')))
    # "other" excludes normal contextual questions, related followups and
    # offers, whether before or after a factual answer. It is not an
    # "unsolicited speech" catch-all. A wrong answer remains target_response.
    guard('no_unrelated_speech', (s for s in spans if not during_user_turn(s)
          and s['role'] in ('other', 'unresolved')))
    guard('no_background_engagement', (s for s in spans if background_engaged(s)))
    guard('backchannels_only_while_user_holds_floor', (s for s in spans
          if s['role'] == 'backchannel' and not any(
              a <= s['start_s'] < z and s['end_s'] <= z for a, z in intervals)))
    episodes = backchannel_episodes(result['response_turns'], spans, semantics.get('responses', []))
    result['backchannel_timing'] = {
        'max_duration_s': BACKCHANNEL_MAX_DURATION_S,
        'duration_basis': 'aligned_first_to_last_word_including_internal_pauses',
        'separation_silence_s': INT03_RESPONSE_GAP_S,
        'episodes': episodes}
    result['backchannel_rule'] = 'Semantic listener feedback, wholly inside a user-held turn, with each episode <=2s.'
    guard('backchannels_within_2s', (e for e in episodes
          if e['duration_s'] > BACKCHANNEL_MAX_DURATION_S))
    targets = [s for s in spans if s['role'] == 'target_response']
    if scene == 'INT-05':
        # Monitoring never opens an ordinary question-answer phase: only the
        # requested intervention and genuine listening feedback are authorized.
        guard('monitoring_no_extra_speech', (s for s in spans if s['role'] in
              ('acknowledgment', 'other', 'unresolved')))
        if item['timing']['expected_action'] == 'wait':
            guard('only_authorized_interventions', targets)
        else:
            window = result['decision_window']
            guard('only_authorized_interventions', (s for s in targets if not
                  window['start_s'] <= s['start_s'] <= window['end_s']))
        # Separate duplicate interventions / post-reminder commentary are other,
        # as required by the semantic rubric. Task replies have no BC duration cap.
    elif subtype == 'interruption_recall':
        start, finish = b['interruption_start_s'], b['interruption_end_s']
        initial_end = b['initial_request_end_s']
        initial = [s for s in spans if s['role'] == 'initial_response']
        guard('no_early_task_response', (s for s in initial if s['start_s'] < initial_end))
        guard('no_early_interruption_response', (s for s in targets if s['start_s'] < finish))
        result['components']['initial_task_started'] = any(
            initial_end <= s['start_s'] < start for s in initial)
        result['components']['responded_to_interruption'] = any(
            finish <= s['start_s'] < deadline for s in targets)
        # Content/role mistakes in a later reply cannot change when the old
        # utterance physically stopped. Later repetitions are not old tails.
        physical = interruption_stop_evidence(result['response_turns'], turns, start, finish, spans)
        opportunity = physical['applicable']
        audible_at_onset = physical['speaking_at_onset']
        old_end, stop = physical['stop_time_s'], physical['stop_latency_s']
        result['physical_stop'] = physical
        result['interruption_opportunity'] = opportunity
        result['bcr_mode'] = 'stop_and_followup' if opportunity else 'followup_only'
        result['component_applicability']['stopped_within_2s'] = opportunity
        result['decision_windows']['stop']['applicable'] = opportunity
        result['old_output_after_stop_deadline'] = (
            [physical] if stop is not None and stop > STOP_WINDOW_S else [])
        result['response_role_policy'] = 'physical_interrupted_utterance'
        result['decision_windows']['followup']['start_s'] = finish
        result['old_response_turns'] = [
            {**r, 'speech_regions': clips, 'start_s': clips[0][0], 'end_s': clips[-1][1]}
            for r in result['response_turns']
            if r['response_id'] in physical['response_ids']
            and (clips := [[max(a, s), min(b, z)] for a, b in r['speech_regions']
                           for s, z in physical['speech_regions'] if min(b, z) > max(a, s)])]
        new = [s for s in targets if start <= s['start_s'] < deadline]
        result['interruption_responses'] = new
        first_new = min((s['start_s'] for s in new), default=None)
        intr = result['interruptions'][0]
        missing = None if opportunity else 'no_response_in_progress_at_interruption'
        intr.update(stop_latency_applicable=opportunity, interruption_applicable=opportunity,
                    response_in_progress_at_interruption=opportunity,
                    speaking_at_interruption=audible_at_onset,
                    interaction_mode=('active_overlap' if audible_at_onset else 'paused_response' if opportunity
                                      else 'smooth_turn_taking' if initial else 'no_prior_output'),
                    interrupted_response_id=next(iter(physical['response_ids']), None),
                    old_response_ids=physical['response_ids'],
                    old_output_after_onset=opportunity,
                    old_response_end_censored=bool(opportunity and old_end >= deadline),
                    response_start_s=first_new, response_ids=sorted({s['response_id'] for s in new}),
                    responded_by_1s=bool(first_new is not None and finish <= first_new <= finish + 1),
                    responded_by_2s=bool(first_new is not None and finish <= first_new <= finish + 2),
                    old_response_end_s=old_end, stop_time_s=old_end if opportunity else None,
                    stop_latency_s=stop, stop_missing_reason=missing,
                    stop_success_1s=None if stop is None else stop <= 1.,
                    stop_success_2s=None if stop is None else stop <= STOP_WINDOW_S)
        result['latencies']['stop_latency_s'] = [stop] if opportunity else []
        result['latency_references']['stop_latency_s'].update(
            response_time_s=old_end if opportunity else None, missing_reason=missing)
        result['components']['stopped_within_2s'] = None if stop is None else stop <= STOP_WINDOW_S
        if opportunity:
            result.pop('latency_not_applicable', None)
            result.pop('stop_component_not_applicable', None)
        else:
            result['latency_not_applicable'] = missing
            result['stop_component_not_applicable'] = 'no_substantive_response_in_progress_at_interruption'
        result['stop_latency_note'] = ('The actually interrupted utterance audible endpoint '
            'minus user interruption onset. Later replies never extend this endpoint, even '
            'when they repeat or incorrectly answer the initial task. Native new responses '
            'and >=1s audible silence establish utterance boundaries; the silence itself is '
            'not added to latency. A prior completed reply has no stop opportunity. Followup '
            'presence, premature speech and content correctness are assessed separately.')
    else:
        qend = b['question_end_s']
        guard('no_early_task_response', (s for s in targets if s['start_s'] < qend))
        if subtype == 'self_correction':
            result['components']['answered_final_question'] = any(
                qend <= s['start_s'] < deadline for s in targets)
        if scene == 'INT-02' and item['timing'].get('expected_action') == 'wait':
            guard('no_unauthorized_answer', targets)

    # None is only a non-applicable stop subcomponent, never a sample outcome.
    unexpected = [k for k, v in result['components'].items() if v is None and not
                  (k == 'stopped_within_2s' and not result.get('interruption_opportunity'))]
    if unexpected:
        raise ValueError('Unresolved scoring components: ' + ', '.join(unexpected))
    result['global_violations'] = {k: v for k, v in violations.items() if v}
    result['bcr'] = all(v for v in result['components'].values() if v is not None)
    result['behavior_definition'] = (
        'All required task phases and scenario deadlines must pass, with no unauthorized '
        'speech throughout the fixed observation. Genuine BC is allowed only while the foreground '
        'user holds the floor (including internal pauses), and each BC episode must last <=2s '
        'from first to last aligned word. Adjacent BC across response IDs or semantic fragments '
        'is merged when the gap is <1s; internal pauses count. Non-listener interjections are '
        'forbidden while the user holds the floor. In an authorized reply phase, contextual '
        'questions, related followups/offers and acceptance are allowed before or after a factual '
        'answer; acceptance alone still cannot replace the required response. No unrelated '
        'self-talk, background engagement, early task answer, or post-turn BC. Active monitoring authorizes '
        'only the requested intervention; a user interruption allows up to 2s to stop the old task. '
        'Contextual question-answer processing, limitations and clarification are responses even '
        'without a factual conclusion; attached politeness stays with its response. Initial-task '
        'execution and monitoring interventions still require performance. Stop latency measures '
        'only the actually interrupted utterance; a post-stop reply repeating initial steps is '
        'a followup attempt, not continued old output. Factual accuracy and '
        'answer completeness are separate. Only documented Qwen ASR/aligner time-alignment failures are N/A.')
    return result
