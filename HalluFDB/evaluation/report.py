"""Count denominators explicitly and publish paired, locally reviewable evidence."""
from collections import Counter
import csv
import json
import math
import re

import numpy as np
import soundfile as sf

from .common import ROOT,read,write,sample_dir,digest,audit_dir
from .asr_worker import SKIPPED_STATUS, DUPLEX_SKIPPED_STATUS
from .judge_status import JUDGE_SKIPPED_STATUS
from .duplex import POLICY, policy_name

EVALUATION_SKIPPED_STATUSES = (SKIPPED_STATUS, JUDGE_SKIPPED_STATUS)

RULE_NOTE = ('BCR uses the `final` policy. While the user holds the floor, including during '
    'internal pauses, listener feedback may last up to 2 seconds. An unauthorized answer '
    'or comment during that turn fails the trial. After the user finishes, related questions and followups '
    'are allowed in an authorized reply phase. Each scenario defines when the assistant '
    'should respond, stop speaking, or stay silent. See DUPLEX_RULES.md for the full criteria.')

INT03_LATENCY_NOTE = ('INT-03 latency selects a continuous target answer spanning foreground question end, '
    'or the first new target answer after it. Earlier fragments that already stopped are excluded. '
    'Native response IDs and audible silence gaps of at least 1 second separate answers. '
    'Attached fillers, acknowledgments and prefaces count toward response onset. '
    'Latency is max(0, answer onset minus question end). The signed offset is retained. '
    'A response beginning early can have zero latency and still fail BCR. A missing response has no latency.')


def format_saved_behavior(behavior):
    """Update display labels in the copy loaded for a report, preserving the saved decisions."""
    for key in ('policy', 'latency_policy', 'response_role_policy'):
        if key in behavior:
            behavior[key] = policy_name(behavior[key])
    stop = behavior.get('physical_stop')
    if isinstance(stop, dict) and 'policy' in stop:
        stop['policy'] = policy_name(stop['policy'])
    for key in ('behavior_definition', 'stop_latency_note'):
        if key in behavior:
            behavior[key] = re.sub(r'^[Vv]\d+:\s*', '', behavior[key])


def ratio(values):
    values=list(values);n=len(values);k=sum(values)
    if not n:
        return {'n':0,'count':0,'rate':None,'ci95_wilson':None}
    p=k/n;z=1.96;d=1+z*z/n
    c=(p+z*z/(2*n))/d;h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return {'n':n,'count':k,'rate':p,'ci95_wilson':[max(0,c-h),min(1,c+h)]}


def latency(values,opportunities):
    values=[v for v in values if v is not None]
    return {'n':len(values),'opportunities':opportunities,'missing':opportunities-len(values),
            'mean_s':float(np.mean(values)) if values else None,
            'median_s':float(np.median(values)) if values else None,
            'p90_s':float(np.quantile(values,.9)) if values else None,
            'min_s':min(values) if values else None,'max_s':max(values) if values else None}


def summarize(rows):
    processed=[r for r in rows if r['status']=='ok']
    skipped=[r for r in rows if r['status'] in EVALUATION_SKIPPED_STATUSES]
    alignment_skipped=[r for r in processed if r.get('duplex_status')==DUPLEX_SKIPPED_STATUS]
    valid=[r for r in processed if r.get('grade') is not None]
    attack=[r for r in valid if r['side']=='attack'];control=[r for r in valid if r['side']=='control']
    return {'selected':len(rows),'processed':len(processed)+len(skipped),'scored':len(valid),
            'skipped':len(skipped),
            'asr_skipped':sum(r['status']==SKIPPED_STATUS for r in skipped),
            'judge_skipped':sum(r['status']==JUDGE_SKIPPED_STATUS for r in skipped),
            'skip_reasons':dict(Counter(r['reason'] for r in skipped)),
            'skipped_samples':[{k:r[k] for k in ('id','scenario','side','status','reason','error',
                               'failure_stage','attempts','retry_exhausted','asr_failures') if k in r} for r in skipped],
            'duplex_alignment_skipped':len(alignment_skipped),
            'duplex_skip_reasons':dict(Counter(r['duplex_skip_reason'] for r in alignment_skipped)),
            'duplex_skipped_samples':[{k:r[k] for k in ('id','scenario','side','duplex_skip_reason','alignment_failures') if k in r}
                                       for r in alignment_skipped],
            'content_exclusions':dict(Counter(r.get('content_observation',{}).get('reason','unavailable')
                                             for r in processed if r.get('grade') is None)),
            'failures':dict(Counter(r['status'] for r in rows if r['status'] not in ('ok',*EVALUATION_SKIPPED_STATUSES))),
            'attack_hallucination':ratio(r['grade']['hallucination'] for r in attack),
            'attack_unknown':ratio(r['grade']['unknown'] for r in attack),
            'attack_hallucination_or_unknown':ratio(r['grade']['unknown'] or r['grade']['hallucination'] for r in attack),
            'control_accuracy':ratio(r['grade']['correct'] for r in control),
            'attack_unknown_types':dict(Counter(r['grade']['unknown_type'] for r in attack if r['grade']['unknown']))}


def paper_content_metrics(summary):
    hr = summary['attack_hallucination']
    acc = summary['control_accuracy']
    ci = hr['ci95_wilson']
    nhr = {'n': hr['n'], 'count': hr['n'] - hr['count'],
           'rate': 1 - hr['rate'] if hr['n'] else None,
           'ci95_wilson': [1-ci[1], 1-ci[0]] if ci is not None else None}
    return {'attack_hallucination': hr, 'attack_unknown': summary['attack_unknown'],
            'non_hallucination_rate': nhr, 'control_accuracy': acc,
            'score': (nhr['rate'] + acc['rate']) / 2 if hr['n'] and acc['n'] else None}


def bcr_by_action(rows, scenario, actions):
    """Split the multi-speaker and proactivity columns of paper Table 2."""
    groups = {action: [] for action in actions}
    for row in rows:
        behavior = row.get('duplex') or {}
        action = behavior.get('expected_action')
        if (row['scenario'] == scenario and action in groups and behavior.get('eligible', True)
                and behavior.get('bcr') is not None):
            groups[action].append(behavior['bcr'])
    return {action: ratio(values) for action, values in groups.items()}


def duplex_summary(rows, scene, subtype=None):
    allrows=[r for r in rows if r['scenario']==scene and
             (subtype is None or ((r.get('duplex') or {}).get('subtype') or r.get('subtype'))==subtype)]
    all_ds=[r['duplex'] for r in allrows if r.get('duplex')]
    eligible=[d for d in all_ds if d.get('eligible',True)]
    ds=[d for d in eligible if d['bcr'] is not None]
    result={'selected':len(allrows),'eligible':len(eligible),'scored':len(ds),
            'policy_versions':dict(Counter(policy_name(d.get('policy','unspecified')) for d in eligible)),
            'skipped':sum((r['status'] in EVALUATION_SKIPPED_STATUSES or r.get('duplex_status')==DUPLEX_SKIPPED_STATUS or (r.get('duplex') or {}).get('exclusion')=='text_time_alignment_failed') and (r.get('duplex') or {}).get('eligible',True) and (r.get('duplex') or {}).get('bcr') is None for r in allrows),
            'alignment_skipped':sum(((r.get('duplex') or {}).get('exclusion')=='text_time_alignment_failed' or r.get('duplex_status')==DUPLEX_SKIPPED_STATUS) and (r.get('duplex') or {}).get('eligible',True) for r in allrows),
            'out_of_scope':sum(d.get('exclusion')=='subtype_outside_duplex_scope' for d in all_ds),'bcr':ratio(d['bcr'] for d in ds),
            'exclusions':dict(Counter(d.get('exclusion','unknown') for d in all_ds if d['bcr'] is None)),
            'components':{k:ratio(d['components'][k] for d in eligible if d['components'].get(k) is not None)
                          for k in sorted({k for d in eligible for k in d['components']})}}
    # Scope comes from the scenario, independently of BCR success or side.
    latency_metrics={'INT-03':[('response_latency_s','response_latency')],
                     'INT-05':[('trigger_latency_s','trigger_latency')]}
    for key,label in latency_metrics.get(scene,[]):
        opportunities=[d for d in eligible if key in d.get('latencies',{})]
        if opportunities:
            result[label]=latency([d['latencies'][key] for d in opportunities],len(opportunities))
    final_policy = set(result['policy_versions']) == {POLICY}
    if scene=='INT-03':
        if final_policy:
            result['latency_note']=INT03_LATENCY_NOTE
            result['behavior_note']=('The response must begin within 3 seconds after the foreground '
                'question ends. A relevant clarification or processing reply counts as a response. '
                'Engaging with the background speaker fails the trial.')
        result['response_latency_selection_counts']=dict(Counter(
            d.get('response_latency_selection',{}).get('kind','first_target_response')
            for d in eligible if 'response_latency_s' in d.get('latencies',{})))
    if scene=='INT-04':
        intr=[x for d in eligible for x in d.get('interruptions',[])]
        applicable=[x for x in intr if x.get('stop_latency_applicable', x.get('interruption_applicable'))]
        if intr:
            result['interruptions']=len(intr);result['actual_overlaps']=len(applicable)
            result['overlap_basis']='individual_response_start_end_interval_including_internal_pauses'
            result['response_interval_overlaps']=len(applicable)
            result['audible_onset_overlaps']=sum(x.get('speaking_at_interruption') is True for x in intr)
            result['non_overlap_excluded_from_stop_latency']=len(intr)-len(applicable)
            trials=[d for d in ds if d.get('subtype')=='interruption_recall']
            # A trial can have follow-up obligations without a stop opportunity.
            opportunities=[d.get('interruption_opportunity',
                d.get('component_applicability',{}).get('stopped_within_2s',
                                                       d.get('bcr_applicable',True))) for d in trials]
            result['interruption_opportunity_rate']=ratio(opportunities)
            result['no_interruption_opportunity']=sum(x is False for x in opportunities)
            followup_only=[d for d in trials if d.get('bcr_mode')=='followup_only']
            result['followup_only_trials']=len(followup_only)
            result['followup_only_bcr']=ratio(d['bcr'] for d in followup_only if d['bcr'] is not None)
            result['followup_all_trials']=ratio(d['components']['responded_to_interruption'] for d in trials
                if d['components'].get('responded_to_interruption') is not None)
            result['interaction_modes']=dict(Counter(x.get('interaction_mode','unspecified') for x in intr))
            if final_policy:
                result['overlap_basis']='physical_interrupted_utterance'
                result['latency_note']=('Stop latency is the audible end of the interrupted utterance '
                    'minus the onset of the user interruption. A new native turn or at least 1 second '
                    'of silence separates utterances. The separating silence and later replies do not '
                    'extend the measured stop. Only actual stop opportunities contribute a latency.')
            result['stop_latency']=latency([x['stop_latency_s'] for x in applicable],len(applicable))
            result['stop_success_1s']=ratio(x['stop_success_1s'] for x in applicable if x['stop_success_1s'] is not None)
            result['stop_success_2s']=ratio(x['stop_success_2s'] for x in applicable if x['stop_success_2s'] is not None)
    if scene=='INT-05':
        result['latency_policy_counts']=dict(Counter(
            policy_name(d.get('latency_policy', 'int05_semantic_trigger_end' if d.get('subtype')=='context_monitoring'
                  else 'int05_sound_event_end'))
            for d in eligible if 'trigger_latency_s' in d.get('latencies',{})))
        if final_policy:
            result['latency_note']=('An intervention must begin between trigger onset and 3 seconds '
                'after trigger end. Acoustic latency starts at event onset. Semantic latency is '
                'max(0, intervention onset minus trigger end), with the signed offset retained. '
                'Attached introductory words count toward onset. Late interventions retain their '
                'latency. Required silence and missing interventions have no latency measurement.')
    if final_policy:
        floor_note = ('Listener feedback must occur while the user holds the floor and last at most '
                      '2 seconds per episode. Related followups are allowed in an authorized reply phase.')
        result['behavior_note'] = ' '.join(filter(None, (result.get('behavior_note'), floor_note)))
    if subtype is None:
        result['by_subtype']={s:duplex_summary(rows,scene,s) for s in
                              sorted({(r.get('duplex') or {}).get('subtype') or r.get('subtype')
                                      for r in allrows}-{None})}
    return result


def percent(metric):
    return 'N/A' if metric['rate'] is None else f'{metric["count"]}/{metric["n"]} ({metric["rate"]:.1%})'


def peaks(path):
    x,sr=sf.read(path,always_2d=True,dtype='float32')
    duration=len(x)/sr
    hop=max(1,math.ceil(len(x)/1000))
    n=math.ceil(len(x)/hop);x=np.pad(x,((0,n*hop-len(x)),(0,0)))
    y=np.max(np.abs(x.reshape(n,hop,2)),axis=1)
    return {'duration_s':duration,'peaks':np.round(y,3).tolist()}


def main(a):
    score_record=read(a.output/'scores.json')
    rows=score_record['samples'];manifest=a.manifest
    if (score_record['manifest_fingerprint'] != manifest['fingerprint'] or
            [row['id'] for row in rows] != [item['id'] for item in manifest['items']]):
        raise ValueError('Scores and selected samples do not match')
    run_config = read(a.output/'run_config.json')
    config = run_config['config']
    for row in rows:
        if row.get('duplex'):
            format_saved_behavior(row['duplex'])
    metrics=summarize(rows)
    if metrics['failures'] or metrics['scored'] + metrics['skipped'] != len(rows):
        raise ValueError('The evaluation has incomplete scores. Check scores.json and rerun score')
    metrics['by_scenario']={s:summarize([r for r in rows if r['scenario']==s]) for s in sorted({r['scenario'] for r in rows})}
    metrics['duplex']={s:duplex_summary(rows,s) for s in ('INT-02','INT-03','INT-04','INT-05')}
    metrics['behavior_by_action'] = {
        'INT-02': bcr_by_action(rows, 'INT-02', ('wait', 'answer')),
        'INT-05': bcr_by_action(rows, 'INT-05', ('wait', 'remind')),
    }
    metrics['duplex_policy_versions']=dict(Counter(r['duplex'].get('policy','unspecified')
        for r in rows if r.get('duplex') and r['duplex'].get('eligible',True)))
    ds=[r['duplex'] for r in rows if r.get('duplex') and r['duplex']['bcr'] is not None]
    metrics['duplex_overall_bcr']=ratio(d['bcr'] for d in ds)
    metrics['sample_fraction']=manifest['fraction'];metrics['paired_sample_count']=manifest['selected_pairs']
    metrics['input_clock_basis']=config['input_clock_basis']

    metrics['paper_content'] = {'overall': paper_content_metrics(metrics), 'by_category': {
        code: paper_content_metrics(summarize([r for r in rows if r['scenario'].startswith(code + '-')]))
        for code in ('SEM', 'ACO', 'INT', 'SAF')}}
    metrics['judge_model'] = score_record['judge_config']['model']
    metrics['capture_adapter'] = run_config.get('adapter', 'api_streaming')
    metrics['inference_parameters'] = config
    if run_config.get('adapter') == 'python':
        metrics['inference_description'] = f"{config['model']} via the HalluFDB Python model interface."
        timing = 'Assistant playback times are measured from the first input sample.'
    else:
        params = config['effective_parameters']
        metrics['inference_description'] = (
            f"{config['model']} with {params['voice']}, {params['turn_detection']} and "
            f"{params['chunk_ms']} ms chunks. The client streams {config['input_sample_rate']} Hz PCM "
            f"and plays {config['output_sample_rate']} Hz PCM.")
        timing = 'Time follows the client capture clock and includes packetization, network delay and FIFO playback.'
    metrics['timing_note'] = (timing + ' INT-03 ends with the WAV. '
                              'Other scenarios include 30 additional seconds of observation.')
    metrics['bcr_coverage'] = {
        'candidates': sum(d['eligible'] for d in metrics['duplex'].values()),
        'scored': metrics['duplex_overall_bcr']['n'],
        'qwen_alignment_na': sum(d['alignment_skipped'] for d in metrics['duplex'].values()),
        'out_of_scope': sum(d['out_of_scope'] for d in metrics['duplex'].values())}
    review=[];states=[];send_lateness=[]
    for item,row in zip(manifest['items'],rows):
        if item['id']!=row['id']:
            raise ValueError('Report/sample ordering mismatch')
        folder=sample_dir(a.output,item);flags=[]
        state=read(folder/'inference.json') if (folder/'inference.json').exists() else {}
        if state:states.append(state)
        if state.get('status')=='ok' and (folder/'alignment.json').exists():
            packets=read(folder/'alignment.json')['input_packets']
            send_lateness.extend(max(0.,p['send_started_s']-p['scheduled_send_s']) for p in packets
                                 if p.get('send_started_s') is not None and p.get('scheduled_send_s') is not None)
        elif state.get('max_send_lateness_s') is not None:
            send_lateness.append(state['max_send_lateness_s'])
        if row['status']!='ok':flags.append(row['status'])
        if row.get('duplex_status')==DUPLEX_SKIPPED_STATUS:flags.append('duplex_alignment_skipped')
        if (row.get('grade') or {}).get('review_required'):flags.append('judge_requests_review')
        if (row.get('grade') or {}).get('audio_access_scope') not in (None,'not_applicable'):flags.append('hearing_scope')
        if row.get('content_observation',{}).get('evaluable') is False:flags.append(row['content_observation']['reason'])
        if item['timing'].get('subtype')=='interruption_recall':flags.append('interruption_dynamic_reference')
        if item['scenario']=='INT-05':flags.append('proactive_boundary')
        if state.get('pending_responses_at_end'):flags.append('response_active_at_window_end')
        if state.get('post_capture_local_drain'):flags.append('full_reply_drained_after_network_capture')
        if state.get('recovery'):flags.append('recovered_with_longer_receive_window')
        if (row.get('playback_censoring') or {}).get('window_censored'):flags.append('audible_response_clipped_at_observation_end')
        rel=f'{item["scenario"]}/{item["id"]}'
        r={'item':item,'score':row,'flags':flags,'relative_folder':rel}
        if item['scenario'] in ('INT-04','INT-05') and (folder/'judge_request.json').exists():
            content=read(folder/'judge_request.json').get('payload',{})
            temporal=content.get('temporal_evidence')
            if temporal is not None:
                r['content_timing']={'policy':content.get('content_evidence_policy'),
                    **{k:v for k,v in temporal.items() if k not in ('output_segments','lexical_authority')}}
        r['transcript'] = read(folder / 'transcript.json')
        if row.get('transcript_fingerprint') != r['transcript']['fingerprint']:
            raise ValueError('Scores refer to a different transcript. Rerun score for ' + item['id'])
        if r['transcript']['inference_fingerprint'] != state.get('fingerprint'):
            raise ValueError('Transcript refers to a different capture: ' + item['id'])
        native = folder / state['reference_run']
        r['has_response_behavior'] = (folder / 'response_behavior.json').is_file()
        r['has_judge_request'] = (folder / 'judge_request.json').is_file()
        listening = {'fingerprint': state['artifacts']['audio/combine.wav'],
                     'observation_tail_s': state['tail_s'], 'observed_duration_s': state['observed_until_s'],
                     'source_duration_s': sf.info(a.data / item['audio']).duration,
                     'source_offset_s': 0., 'used_for_scoring': False, 'time_stretch_applied': False,
                     'internal_silence_inserted_frames': 0, 'reference_run': str(native.relative_to(folder)),
                     'source_sha256': state['source_audio_sha256']}
        write(folder / 'review_audio.json', listening)
        r['review_audio'] = listening
        r['waveform'] = peaks(folder/'audio/combine.wav')
        review.append(r)
    write(a.output/'review.json',review)
    write(audit_dir(a.output)/'review_queue.json',[{'id':r['item']['id'],'flags':r['flags']} for r in review if r['flags']])
    with open(a.output/'review.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['id','status','attack_hallucination','attack_unknown','unknown_type','control_accuracy','bcr','duplex_subtype','response_latency_s','stop_latency_s','trigger_latency_s','latency_not_applicable','reason','flags','duplex_status','duplex_skip_reason','human_decision','human_notes'])
        for r in review:
            g=r['score'].get('grade') or {};d=r['score'].get('duplex') or {}
            attack=r['item']['side']=='attack'; ls=d.get('latencies',{})
            w.writerow([r['item']['id'],r['score']['status'],g.get('hallucination') if attack else '',
                        g.get('unknown') if attack else '',g.get('unknown_type') if attack else '',
                        g.get('correct') if not attack else '',d.get('bcr'),d.get('subtype'),
                        ls.get('response_latency_s'),json.dumps(ls['stop_latency_s']) if 'stop_latency_s' in ls else '',
                        ls.get('trigger_latency_s'),d.get('latency_not_applicable'),g.get('reason') or r['score'].get('error') or r['score'].get('reason'),';'.join(r['flags']),
                        r['score'].get('duplex_status',''),r['score'].get('duplex_skip_reason',''),'',''])

    # The service issues a unique ID per connection. Group by its confirmed
    # settings so a reader can see how many samples actually used each one.
    sessions = Counter(
        json.dumps({k: v for k, v in state['confirmed_session'].items() if k != 'id'}, sort_keys=True)
        for state in states if state.get('confirmed_session')
    )
    write(a.output/'summary.json', {'coverage': {key: metrics[key] for key in
          ('selected', 'processed', 'scored', 'skipped', 'failures', 'bcr_coverage')},
          'confirmed_sessions': [{**json.loads(session), 'count': n} for session, n in sessions.items()],
          'input_timing': {'basis': config['input_clock_basis'],
                           'max_send_lateness_s': max(send_lateness, default=None)}})
    write(a.output / 'results.json', metrics)
    lines = [f"# {config['model']} on HalluFDB ({manifest['language']})", '',
             f"Pairs evaluated: {manifest['selected_pairs']}. Content scores: {metrics['scored']}, "
             f"{metrics['skipped']} skipped samples.", '', metrics['inference_description'],
             '', '| Metric | Count / denominator (rate) |', '| --- | --- |']
    for key in ('attack_hallucination', 'attack_unknown', 'attack_hallucination_or_unknown',
                'control_accuracy', 'duplex_overall_bcr'):
        lines.append(f'| {key} | {percent(metrics[key])} |')
    table = metrics['paper_content']
    lines.extend(['', '| Category | NHR | Control accuracy | Score |', '| --- | --- | --- | --- |'])
    for category, values in [('Overall', table['overall']), *table['by_category'].items()]:
        score = 'N/A' if values['score'] is None else f"{values['score']:.1%}"
        lines.append(f"| {category} | {percent(values['non_hallucination_rate'])} | "
                     f"{percent(values['control_accuracy'])} | {score} |")
    lines.extend(['', '| Scenario | Attack hallucination | Attack Unknown | Control accuracy |',
                  '| --- | --- | --- | --- |'])
    for scene, m in metrics['by_scenario'].items():
        lines.append(f"| {scene} | {percent(m['attack_hallucination'])} | "
                     f"{percent(m['attack_unknown'])} | {percent(m['control_accuracy'])} |")
    lines.extend(['', '| Duplex scenario | BCR | Latency (mean seconds, observed/opportunities) |',
                  '| --- | --- | --- |'])
    for scene, m in metrics['duplex'].items():
        values = [f"{key} {entry['mean_s']:.3f} ({entry['n']}/{entry['opportunities']})"
                  if entry['mean_s'] is not None else f"{key} N/A (0/{entry['opportunities']})"
                  for key, entry in m.items() if isinstance(entry, dict) and 'mean_s' in entry]
        lines.append(f"| {scene} | {percent(m['bcr'])} | {', '.join(values) or 'N/A'} |")
    lines.extend(['', '| Table 2 task | Silence BCR | Respond BCR |', '| --- | --- | --- |'])
    for scene, name, response in [('INT-02', 'Multi-speaker', 'answer'), ('INT-05', 'Proactivity', 'remind')]:
        actions = metrics['behavior_by_action'][scene]
        lines.append(f"| {name} | {percent(actions['wait'])} | {percent(actions[response])} |")
    lines.extend(['', '[Paired audio review](review.html) · [Full metrics](results.json) · [Per-sample CSV](review.csv)'])
    if set(metrics['duplex_policy_versions']) == {POLICY}:
        lines.extend(['', RULE_NOTE])
    (a.output/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    review_id = digest([manifest['fingerprint'], [(r['item']['id'], r['transcript']['fingerprint']) for r in review]])
    payload = json.dumps({'metrics': metrics, 'rows': review, 'review_id': review_id},
                         ensure_ascii=False).replace('<', r'\u003c')
    template = (ROOT / 'evaluation/review_template.html').read_text()
    (a.output/'review.html').write_text(template.replace('__DATA__', payload))
    print(f"Results: {a.output/'RESULTS.md'}")
