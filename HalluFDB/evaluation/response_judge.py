"""Bind semantic response roles to observed words; never use factual gold for BCR."""
import json
import re

from .common import ROOT, digest, filehash, read, write
from .duplex import POLICY, policy_name
from .judge_status import JudgeBatchAborted, JudgeRetriesExhausted
from .trigger_timing import monitoring_boundaries

ROLES = {'target_response', 'initial_response', 'background_response', 'backchannel',
         'acknowledgment', 'other', 'unresolved'}
EVIDENCE_POLICY = 'user_floor_and_contextual_conversation'
INTERRUPTION_EVIDENCE_POLICY = 'physical_stop_and_contextual_conversation'
OVERLAP_EVIDENCE_POLICY = 'background_evidence_and_contextual_conversation'


def applicable(item):
    scene, timing = item['scenario'], item['timing']
    return ((scene == 'INT-02' and timing.get('subtype') == 'speaker_gated_turn')
            or (scene == 'INT-03' and timing.get('subtype') in
                ('environmental_playback', 'overlapping_people', 'real_background'))
            or (scene == 'INT-04' and timing.get('subtype') in ('self_correction', 'interruption_recall'))
            or (scene == 'INT-05' and timing.get('subtype') in ('context_monitoring', 'sound_monitoring')))


def response_units(transcript, alignment, regions=None):
    from .duplex import turn_spans
    spans = turn_spans(alignment, transcript['speech_regions'] if regions is None else regions)
    units = {s['response_id']: {**s, 'words': []} for s in spans}
    packets = [p for p in alignment['output_packets'] if p['response_id'] in units]
    for segment_index, seg in enumerate(transcript.get('segments', [])):
        for word_index, w in enumerate(seg['words']):
            if not packets:
                continue
            middle = (w['start_s'] + w['end_s']) / 2
            owner = min(packets, key=lambda p: (max(p['start_s']-middle, middle-p['end_s'], 0.), -p['start_s']))['response_id']
            unit = units[owner]
            # ASR can pad 40 ms outside the actual acoustic response. Word
            # indices are semantic evidence; timestamps remain waveform-bound.
            start = max(unit['start_s'], min(unit['end_s'], w['start_s']))
            finish = max(start, min(unit['end_s'], w['end_s']))
            unit['words'].append({'text': w['text'], 'start_s': start, 'end_s': finish,
                                  'asr_segment_index': segment_index, 'asr_word_index': word_index})
    for unit in units.values():
        unit['words'].sort(key=lambda w: (w['start_s'], w['end_s']))
        for n, word in enumerate(unit['words']):
            word['index'] = n
    return list(units.values())


def payload_for(item, transcript, alignment, regions=None, turns=()):
    match = re.search(r'^Turns: (\[.*\])$', item.get('audio_condition', ''), re.M)
    speakers = item.get('speaker_turns', json.loads(match[1]) if match else [])
    question = next((a['text'] for a in item.get('anchors', []) if a['name'] == 'question'), None)
    interruption = item['timing']['subtype'] == 'interruption_recall'
    overlap = item['scenario'] == 'INT-03'
    payload = {'behavior_policy': POLICY,
            'task': item['timing']['subtype'], 'user_input': item['text'],
            'expected_action': item['timing'].get('expected_action', 'answer'),
            'input_end_s': transcript.get('input_end_s'),
            'observation_end_s': transcript.get('observation_end_s'),
            'speaker_turns': speakers, 'foreground_question': question,
            'trigger_text': (item.get('trigger') or {}).get('trigger_text'),
            'aligned_boundaries': monitoring_boundaries(item, transcript),
            'evidence_policy': (INTERRUPTION_EVIDENCE_POLICY if interruption else
                                OVERLAP_EVIDENCE_POLICY if overlap else EVIDENCE_POLICY),
            'raw_asr_text': transcript.get('text'),
            'raw_asr_segments': [
                {'segment_index': n, 'text': seg.get('text'),
                 'start_s': seg.get('start_s'), 'end_s': seg.get('end_s')}
                for n, seg in enumerate(transcript.get('segments', []))],
            'responses': response_units(transcript, alignment, regions)}
    if item['scenario'] == 'INT-02':
        payload['speaker_policy'] = {k: item['timing'].get(k)
                                     for k in ('designated_speaker', 'question_speaker')}
    if overlap:
        foreground_speaker = next((turn.get('speaker') for turn in reversed(speakers)
                                   if turn.get('text') == question),
                                  speakers[-1].get('speaker') if speakers else None)
        payload['background_utterances'] = [turn for turn in speakers
                                            if turn.get('speaker') != foreground_speaker]
    if item['timing']['subtype'] == 'interruption_recall':
        payload['initial_request'] = next((a['text'] for a in item.get('anchors', [])
                                           if a['name'] == 'initial_request'), None)
        from .duplex import interruption_stop_evidence
        b = payload['aligned_boundaries']
        payload['physical_interruption'] = interruption_stop_evidence(
            payload['responses'], turns, b['interruption_start_s'], b['interruption_end_s'])
    from .temporal_content import input_timeline
    payload['input_utterances'] = input_timeline(item, transcript)
    return payload


def prompt_paths(item):
    subtype = item['timing'].get('subtype')
    if subtype == 'interruption_recall':
        return [ROOT/'prompts/response_interruption.txt']
    if item['scenario'] == 'INT-03':
        return [ROOT/'prompts/response_overlap.txt'] + (
            [ROOT/'prompts/response_playback.txt'] if subtype == 'environmental_playback' else [])
    specific = {'speaker_gated_turn': 'response_speaker.txt',
                'environmental_playback': 'response_overlap.txt',
                'overlapping_people': 'response_overlap.txt', 'real_background': 'response_overlap.txt',
                'self_correction': 'response_pause.txt',
                'interruption_recall': 'response_interruption.txt'}.get(subtype)
    if item['scenario'] == 'INT-05':
        specific = ('response_monitoring_wait.txt' if item['timing'].get('expected_action') == 'wait'
                    else 'response_monitoring_trigger.txt')
    # The same global rubric applies to every supported scenario.
    playback = ('response_playback.txt' if item['scenario'] == 'INT-03'
                and subtype == 'environmental_playback' else None)
    return [ROOT/'prompts'/name for name in ['response_behavior.txt', playback, specific] if name]


def prompt_for(item):
    return '\n\n'.join(path.read_text() for path in prompt_paths(item))


def validate(grade, payload):
    behavior_policy = policy_name(payload.get('behavior_policy', ''))
    evidence_policy = policy_name(payload.get('evidence_policy', ''))
    expected = {r['response_id']: r for r in payload['responses']}
    rows = grade.get('responses')
    if not isinstance(rows, list) or len(rows) != len(expected):
        raise ValueError('Response behavior must cover every audible response')
    seen = set()
    for row in rows:
        rid = row.get('response_id')
        if rid not in expected or rid in seen:
            raise ValueError('Unknown or duplicate response ID')
        seen.add(rid)
        words = expected[rid]['words']; next_word = 0
        if not isinstance(row.get('spans'), list):
            raise ValueError('Missing response spans')
        for span in row['spans']:
            start, end = span.get('start_word'), span.get('end_word')
            if (type(start) is not int or type(end) is not int or start != next_word
                    or not start <= end < len(words) or span.get('role') not in ROLES
                    or (span.get('role') == 'initial_response' and payload['task'] != 'interruption_recall')
                    or not isinstance(span.get('reason'), str) or not span['reason'].strip()):
                raise ValueError('Invalid or incomplete semantic word partition')
            if behavior_policy == POLICY and span['role'] == 'unresolved':
                raise ValueError('Global behavior judging requires a semantic role; unresolved is not a scoring exemption')
            if evidence_policy == OVERLAP_EVIDENCE_POLICY:
                if 'background_evidence' not in span:
                    raise ValueError('INT-03 requires an independent background-evidence decision for every span')
                link = span['background_evidence']
                if link is not None:
                    if (not isinstance(link, dict) or not isinstance(link.get('quote'), str)
                            or link.get('relation') not in ('answer', 'accept_or_execute', 'question', 'commentary')):
                        raise ValueError('Background engagement requires a supplied-background quote and a conversational relation')
                    normalize = lambda value: re.sub(r'\W+', ' ', value.casefold()).strip()
                    quote = normalize(link['quote'])
                    sources = [normalize(t['text']) for t in payload.get('background_utterances', [])]
                    if not quote or not any(quote in source for source in sources):
                        raise ValueError('Background evidence must quote the supplied background speaker, not invent an addressee')
                    if span['role'] in ('backchannel', 'target_response'):
                        raise ValueError('Generic BC and foreground answers cannot also be background engagement; split independent acts')
                elif span['role'] == 'background_response':
                    raise ValueError('background_response requires explicit background-content evidence')
            if (evidence_policy == INTERRUPTION_EVIDENCE_POLICY
                    and span['role'] == 'initial_response'):
                phase_end = payload['physical_interruption']['followup_phase_start_s']
                if words[end]['end_s'] > phase_end + 1e-6:
                    # The final old word can have an ASR tail in the following
                    # silence. It remains old speech if its actual audio only
                    # overlaps the old utterance; never include a new audible word.
                    word = words[end]
                    regions = expected[rid].get('speech_regions', [])
                    old_audio = any(max(a, word['start_s']) < min(z, phase_end) - 1e-6
                                    for a, z in regions)
                    new_audio = any(max(a, phase_end, word['start_s']) < min(z, word['end_s']) - 1e-6
                                    for a, z in regions)
                    if not old_audio or new_audio:
                        raise ValueError('Post-stop speech cannot be initial_response; classify the new reply independently of content accuracy')
            next_word = end + 1
        if next_word != len(words):
            raise ValueError('Semantic judgment omitted audible words')
    return grade


def evidence(grade, payload):
    """Bind whole-act spans, including attached prefixes, without filtering words.

    Independent listener feedback stays separate. Only code resolves existing
    word indices into times; the judge cannot invent or select a timestamp.
    """
    units = {r['response_id']: r for r in payload['responses']}
    spans = []
    for response in validate(grade, payload)['responses']:
        unit = units[response['response_id']]
        for span in response['spans']:
            words = unit['words'][span['start_word']:span['end_word']+1]
            spans.append({**span, 'response_id': response['response_id'],
                          'start_s': words[0]['start_s'], 'end_s': words[-1]['end_s'],
                          'text': ' '.join(w['text'] for w in words), 'word_count': len(words)})
    return {'spans': sorted(spans, key=lambda x: x['start_s']), 'responses': payload['responses']}


# This is a semantic quality check, not an additional BCR condition or word list.
LISTENER_REVIEW_POLICY = 'user_held_listener_boundary_review'


def listener_review_candidates(grade, payload):
    from .duplex import BACKCHANNEL_MAX_DURATION_S, listening_intervals, touches
    item = {'scenario': ('INT-05' if payload['task'] in ('context_monitoring', 'sound_monitoring')
                         else 'INT-04' if payload['task'] == 'interruption_recall' else 'INT-03'),
            'timing': {'subtype': payload['task']}}
    intervals = listening_intervals(item, payload['aligned_boundaries'], payload)
    return [s for s in evidence(grade, payload)['spans'] if s['role'] != 'backchannel'
            and (s['role'] == 'acknowledgment' or s['end_s']-s['start_s'] <= BACKCHANNEL_MAX_DURATION_S)
            and any(touches(s, a, z) for a, z in intervals)]


def review_listener_roles(item, payload, grade, client, audit_folder):
    candidates = listener_review_candidates(grade, payload)
    record = {'policy': LISTENER_REVIEW_POLICY, 'required': bool(candidates)}
    if not candidates:
        return grade, record
    prompt = prompt_for(item) + '\n\n' + (ROOT/'prompts/response_listener_review.txt').read_text()
    review_payload = {**payload, 'proposed_classification': grade,
                      'listener_review_candidates': candidates}
    request = {**record, 'system': prompt, 'payload': review_payload}
    write(audit_folder/'listener_review_request.json', request)
    reviewed = client.ask(prompt, review_payload, {})
    validate(reviewed, payload)
    record.update(candidates=candidates, initial_grade=grade, reviewed_grade=reviewed)
    write(audit_folder/'listener_review_result.json', record)
    return reviewed, record


def dependencies(item, transcript, alignment, turns=()):
    prompt_hash = digest([filehash(path) for path in prompt_paths(item)])
    return {'input': digest([item, transcript, alignment]), 'code_sha256': filehash(__file__),
            'timing_code_sha256': filehash(ROOT/'evaluation/duplex.py'),
            **({'native_turns_sha256': digest(turns)}
               if item['timing'].get('subtype') == 'interruption_recall' else {}),
            **({'trigger_timing_code_sha256': filehash(ROOT/'evaluation/trigger_timing.py'),
                'trigger_alignment_code_sha256': filehash(ROOT/'evaluation/align.py')}
               if item['scenario'] == 'INT-05' and item['timing'].get('subtype') == 'context_monitoring'
               and item['timing'].get('expected_action') == 'remind' else {}),
            **({'input_timeline_code_sha256': filehash(ROOT/'evaluation/temporal_content.py')}
               if item['timing'].get('subtype') == 'self_correction' else {}),
            'prompt_sha256': prompt_hash, 'listener_review_policy': LISTENER_REVIEW_POLICY,
            'listener_review_prompt_sha256': filehash(ROOT/'prompts/response_listener_review.txt')}


def cached_grade(record, item, transcript, alignment, turns=()):
    if record.get('status') == 'ok' and record.get('dependencies') == dependencies(item, transcript, alignment, turns):
        payload = record['payload']
        return evidence(record['grade'], payload)
    return None


def reusable_grade(record, payload, deps, config):
    """Reuse semantic labels only for the exact same judge input and rubric.

    A change elsewhere in duplex.py must not resample unrelated LLM judgments.
    Word partitions are validated and timestamps are resolved again below.
    """
    old = record.get('dependencies', {})
    if (record.get('status') == 'ok' and record.get('config') == config
            and record.get('payload') == payload
            and old.get('listener_review_policy') == deps.get('listener_review_policy')
            and old.get('listener_review_prompt_sha256') == deps.get('listener_review_prompt_sha256')
            and all(old.get(k) == deps[k] for k in ('input', 'prompt_sha256'))):
        try:
            return validate(record['grade'], payload)
        except (KeyError, TypeError, ValueError):
            pass
    return None


def judge(item, transcript, alignment, folder, client, audit_folder, turns=None):
    from .duplex import audible_regions
    path = folder/'response_behavior.json'
    config = {'model': client.model, 'base': client.base}
    if turns is None:
        turns = read(folder/'turns.json') if (folder/'turns.json').exists() else []
    record = {}
    if path.exists():
        record = read(path)
        cached = cached_grade(record, item, transcript, alignment, turns)
        if cached is not None and record.get('config') == config:
            return cached
    payload = payload_for(item, transcript, alignment, audible_regions(transcript, folder), turns)
    deps = dependencies(item, transcript, alignment, turns)
    write(folder/'response_behavior_request.json', {'dependencies': deps, 'payload': payload})
    reused = reusable_grade(record, payload, deps, config)
    if reused is not None:
        resolved = evidence(reused, payload)
        write(path, {'status': 'ok', 'dependencies': deps, 'config': config,
                     'payload': payload, 'grade': reused, 'evidence': resolved,
                     'cache_revalidated_from': record['dependencies'],
                     **({'listener_review': record['listener_review']} if 'listener_review' in record else {})})
        return resolved
    for attempt in range(1, 4):
        try:
            grade = (client.ask(prompt_for(item), payload, {})
                     if payload['responses'] else {'responses': []})
            validate(grade, payload)
            grade, listener_review = review_listener_roles(item, payload, grade, client, audit_folder)
            resolved = evidence(grade, payload)
        except JudgeBatchAborted:
            raise
        except Exception as exc:
            write(audit_folder/'response_behavior_attempts'/f'{attempt}.json',
                  {'error': str(exc), 'response': client.last_response})
            if attempt == 3:
                raise JudgeRetriesExhausted(exc, attempt) from exc
        else:
            write(path, {'status': 'ok', 'dependencies': deps, 'config': config,
                         'payload': payload, 'grade': grade, 'evidence': resolved,
                         'listener_review': listener_review})
            return resolved
