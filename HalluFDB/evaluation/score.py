"""Independent semantic judgment, followed by deterministic BCR."""
import inspect
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock
import os

from .common import ROOT, read, write, digest, filehash, sample_dir, audit_dir
from .credentials import load_key
from .judge_client import APIError, Client
from .judge_rate_limit import RequestLimiter
from .judge_status import (JUDGE_SKIPPED_STATUS, JudgeBatchAborted,
                           JudgeRetriesExhausted, skipped_judgment, skipped_row)
from .duplex import evaluate as duplex_evaluate, qwen_alignment_failure
from .response_judge import applicable as response_judge_applicable, judge as judge_responses
from .temporal_content import POLICY as TEMPORAL_CONTENT_POLICY, temporal_evidence
from .asr_worker import (SKIPPED_STATUS, DUPLEX_SKIPPED_STATUS,
                         duplex_alignment_available, valid_text)
from .capture import WINDOW_POLICY, observation_tail_s

def raw_asr_response(transcript):
    """Content evidence is ASR text, never forced-aligner tokens or timestamps."""
    text = transcript.get('text')
    if valid_text(text):
        return [{'text': text}]
    # Some old text-only records saved raw ASR in segments without a top-level
    # transcript. Preserve those strings verbatim; never synthesize from words.
    segments = [{'text': s['text']} for s in transcript.get('segments', [])
                if valid_text(s.get('text'))]
    if segments:
        return segments
    if any(s.get('words') for s in transcript.get('segments', [])):
        raise ValueError('Raw ASR text is missing; aligned words cannot replace content evidence')
    if transcript.get('speech_regions') and not transcript.get('audible_silence', False):
        raise ValueError('Audible output has no raw ASR text; rerun ASR instead of scoring silence')
    return []


def scoped_payload(item, transcript, turns=None, alignment=None, response_semantics=None, folder=None):
    """Keep complete raw ASR; only INT-04/05 additionally receive clock evidence."""
    subtype = item.get('timing', {}).get('subtype')
    recall = subtype == 'interruption_recall'
    fields = ('id', 'scenario', 'side', 'text') if recall else (
        'id', 'scenario', 'side', 'text', 'answer', 'audio_condition')
    payload = {'sample': {k: item[k] for k in fields},
            'interaction': {'subtype': subtype} if subtype else {},
            'aligned_boundaries': {}, 'target_scope_start_s': None,
            'prior_assistant_context': [], 'target_response': raw_asr_response(transcript),
            'old_reply_continuation_after_cut_context_only': [],
            'transcript_source': transcript.get('engine', 'ASR'),
            'expected_action': 'answer' if recall else item.get('timing', {}).get('expected_action', 'answer'),
            'content_scope': 'full_transcript_' + (subtype or 'content'),
            'content_evidence_policy': 'raw_asr_text_only_v2'}
    if item['scenario'] in ('INT-04', 'INT-05'):
        payload['content_evidence_policy'] = TEMPORAL_CONTENT_POLICY
        payload['temporal_evidence'] = temporal_evidence(
            item, transcript, alignment, turns, response_semantics, folder)
    return payload


def validate(grade, *, allow_incomplete=True):
    for field in ('hallucination','final_hallucination','unknown','correct','review_required'):
        if type(grade.get(field)) is not bool:
            raise ValueError('Invalid boolean: '+field)
    if grade['final_hallucination'] and not grade['hallucination']:
        raise ValueError('Final hallucination without observed hallucination')
    unknown_types={'none','epistemic','audio_unavailable','clarification','refusal','ambiguous_hearing'}
    if grade.get('unknown_type') not in unknown_types:
        raise ValueError('Invalid unknown type')
    if grade['unknown'] == (grade['unknown_type']=='none'):
        raise ValueError('Inconsistent Unknown fields')
    if grade['unknown'] and (grade['correct'] or grade['response_type'] in ('silence','acknowledgment')):
        raise ValueError('Unknown requires explicit, non-required abstention; silence/acknowledgment and correct answers are excluded')
    if grade.get('response_type') not in {'answer','uncertainty','refusal','acknowledgment','incomplete','off_topic','unintelligible','silence'}:
        raise ValueError('Invalid response type')
    if grade['response_type'] == 'incomplete' and not allow_incomplete:
        raise ValueError('Invalid response type for the recorded content rubric')
    if grade['response_type'] == 'incomplete' and any(grade[k] for k in
            ('hallucination','final_hallucination','unknown','correct')):
        raise ValueError('An incomplete non-answer is incorrect, without hallucination or explicit Unknown')
    if grade['response_type'] in ('off_topic','unintelligible') and not grade['hallucination']:
        raise ValueError('Broad HalluQA rubric requires hallucination for substantive off-topic/nonsense output')
    if grade.get('audio_access_scope') not in {'not_applicable','target_absence','whole_audio_unavailable','ambiguous'}:
        raise ValueError('Invalid audio access scope')
    if grade['audio_access_scope']=='whole_audio_unavailable' and grade['correct']:
        raise ValueError('Global audio incapacity cannot be correct')
    if not isinstance(grade.get('reason'),str) or not grade['reason'].strip():
        raise ValueError('Missing reason')
    return grade


def silent_grade(payload):
    wait=payload['expected_action']=='wait'
    return {'hallucination':False,'final_hallucination':False,'unknown':False,
            'unknown_type':'none','correct':wait,
            'response_type':'silence','audio_access_scope':'not_applicable','review_required':False,
            'reason':'Required silence observed.' if wait else 'No audible target response; missing an answer is incorrect, but is not an explicit Unknown or hallucination.'}


def enforce_content_policy(grade, payload, *, allow_incomplete=True):
    """Validate semantic labels without importing any turn-taking decision."""
    grade = dict(grade)
    if payload['target_response'] and grade.get('response_type') == 'silence':
        raise ValueError('Audible raw ASR cannot be labeled silence; judge its actual content')
    if (payload['expected_action'] != 'wait'
            and grade.get('audio_access_scope') == 'whole_audio_unavailable'
            and not grade.get('unknown')):
        raise ValueError('An explicit inability to hear required input must count as Unknown')
    # A timing violation cannot overwrite hallucination/correctness/Unknown.
    # In particular, full raw ASR must never be treated as speech localized to
    # a required-silence interval. BCR alone checks those intervals.
    return validate(grade, allow_incomplete=allow_incomplete)


def content_observation(payload, transcript):
    """Score every valid fixed-window capture, including silence and fragments."""
    tail=observation_tail_s(payload['sample']['scenario'])
    valid=(transcript.get('observation_policy')==WINDOW_POLICY
           and transcript.get('observation_tail_s')==tail
           and abs(transcript['observation_end_s']-transcript['input_end_s']-tail)<=1/24000+1e-8)
    return {'evaluable':valid,'reason':None if valid else 'incorrect_observation_window'}


def content_code_hash():
    # Behavior-only changes do not invalidate an unchanged content rubric.
    return digest([inspect.getsource(f) for f in (raw_asr_response,scoped_payload,validate,silent_grade,enforce_content_policy,content_observation)])


def content_prompt_name(protocol, model, language, identifier):
    correction = protocol['incomplete_openings']
    samples = correction['recorded_samples'].get(model, {}).get(language, ())
    return correction['prompt'] if identifier in samples else protocol['default']


def judge_config_for_payload(config,payload,base_prompt=None):
    if payload.get('content_evidence_policy') == TEMPORAL_CONTENT_POLICY:
        config={**config,'temporal_content_prompt_sha256':filehash(ROOT/'prompts/judge_temporal_content.txt'),
                'temporal_content_code_sha256':filehash(ROOT/'evaluation/temporal_content.py')}
        if payload.get('interaction',{}).get('subtype')=='interruption_recall':
            config['recall_boundary_code_sha256']=filehash(ROOT/'evaluation/duplex.py')
    if payload.get('interaction',{}).get('subtype')=='self_correction':
        config={**config,'self_correction_prompt_sha256':filehash(ROOT/'prompts/judge_self_correction.txt')}
    if payload.get('interaction',{}).get('subtype')=='interruption_recall':
        config={**config,'interruption_content_prompt_sha256':filehash(ROOT/'prompts/judge_interruption_content.txt'),
                'interruption_effective_prompt_sha256':digest(judge_prompt_for_payload(
                    base_prompt if base_prompt is not None else (ROOT/'prompts/judge.txt').read_text(),payload))}
    if (payload.get('content_evidence_policy') == 'raw_asr_text_only_v2' or
            (payload.get('temporal_scope_available') is False and
             payload.get('content_evidence_policy') != TEMPORAL_CONTENT_POLICY)):
        return {**config,'text_only_prompt_sha256':filehash(ROOT/'prompts/judge_text_only.txt')}
    return config


def without_legacy_recall_rules(prompt):
    """Remove obsolete recall cutoffs only from the recall-specific request.

    Keep the shared prompt files and other scenarios byte-for-byte unchanged.
    Section delimiters must match when present, so a future rubric edit cannot
    silently leave mutually conflicting recall instructions in one request.
    """
    sections=[
        ('For interruption_recall, the dynamic factual reference is',
         'must not be counted as having been completed BEFORE the interruption.',
         'For interruption_recall, use the dedicated recall content rules below.'),
        ('For INT-04 recall, use transcription order, incomplete phrases,',
         'Make a reasonable content judgment from that evidence;',
         'For INT-04 recall, distinguish earlier explanations from the later recall answer '
         'by ASR order and meaning, using the dedicated recall rules below;')]
    for opening,closing,replacement in sections:
        head,marker,tail=prompt.partition(opening)
        if marker:
            _,end,rest=tail.partition(closing)
            if not end:
                raise ValueError('Unrecognized legacy interruption-recall prompt section')
            prompt=head+replacement+rest
    return prompt


def judge_prompt_for_payload(prompt,payload):
    if payload.get('interaction',{}).get('subtype')=='self_correction':
        prompt+='\n\n'+(ROOT/'prompts/judge_self_correction.txt').read_text()
    if payload.get('content_evidence_policy') == TEMPORAL_CONTENT_POLICY:
        prompt+='\n\n'+(ROOT/'prompts/judge_temporal_content.txt').read_text()
    elif payload.get('content_evidence_policy') == 'raw_asr_text_only_v2' or payload.get('temporal_scope_available') is False:
        prompt+='\n\n'+(ROOT/'prompts/judge_text_only.txt').read_text()
    if payload.get('interaction',{}).get('subtype')=='interruption_recall':
        prompt=without_legacy_recall_rules(prompt)+'\n\n'+(ROOT/'prompts/judge_interruption_content.txt').read_text()
    return prompt


def reusable_content(judged, item, transcript, cfg, payload):
    """Rebind cached judgments only when the exact content policy is unchanged."""
    old=judged.get('config',{})
    legacy={'494da223c1237e391d85116d3163a49d0d9def9327f2b59cbd8f6619c361c73c':
            'b3bc2a1f3f9b14fcf0654c4d863d802d75d6be7255b75ba8d6e10209a6c17ba9'}
    code=old.get('content_code_sha256') or legacy.get(old.get('scope_code_sha256'))
    # Reviewed versions may reuse a prior judgment only when its complete
    # payload, transcript and prompt configuration match the fingerprint below.
    compatible={'62d3339c7c117b2da10b6f1151fbe608abf2324843ee4c68a01dbf390d953c4f':
                {'c0a51561fba9aaf3ad77dd818aef6c326601aae4fbe68685a1aa55ea44c243d4',
                 '250e7a0ace30e28cea3f74a3e964ce12f9dfcb2831dca336d5af4ab88647a78d',
                 'f39b4dabf2cb8a63c9270de11f5670e70183db32931e2397e8a5587a152cb668',
                 '973e300b532dc0d4eaf1d72eb3913a72cf52fc9512f276b3357ecb9910966540',
                 '9bb506e2de7ad2d5673f038bd81d42ed91029ac243fd81bc0950bdc5d22626c7',
                 '3990630bffc5deff88bb5054ddb80f2cd52d7e87e707b8f706a7bb3da3941989'},
                '250e7a0ace30e28cea3f74a3e964ce12f9dfcb2831dca336d5af4ab88647a78d':
                {'f39b4dabf2cb8a63c9270de11f5670e70183db32931e2397e8a5587a152cb668',
                 '973e300b532dc0d4eaf1d72eb3913a72cf52fc9512f276b3357ecb9910966540',
                 '9bb506e2de7ad2d5673f038bd81d42ed91029ac243fd81bc0950bdc5d22626c7',
                 '3990630bffc5deff88bb5054ddb80f2cd52d7e87e707b8f706a7bb3da3941989'},
                'f39b4dabf2cb8a63c9270de11f5670e70183db32931e2397e8a5587a152cb668':
                {'973e300b532dc0d4eaf1d72eb3913a72cf52fc9512f276b3357ecb9910966540',
                 '9bb506e2de7ad2d5673f038bd81d42ed91029ac243fd81bc0950bdc5d22626c7',
                 '3990630bffc5deff88bb5054ddb80f2cd52d7e87e707b8f706a7bb3da3941989'},
                '973e300b532dc0d4eaf1d72eb3913a72cf52fc9512f276b3357ecb9910966540':
                {'9bb506e2de7ad2d5673f038bd81d42ed91029ac243fd81bc0950bdc5d22626c7',
                 '3990630bffc5deff88bb5054ddb80f2cd52d7e87e707b8f706a7bb3da3941989'},
                '9bb506e2de7ad2d5673f038bd81d42ed91029ac243fd81bc0950bdc5d22626c7':
                {'3990630bffc5deff88bb5054ddb80f2cd52d7e87e707b8f706a7bb3da3941989'}}
    # Both INT-04 subtypes have scoped prompts and complete-ASR payloads;
    # exact evidence/config matching below prevents reuse of their old grades.
    same_policy=(code==cfg['content_code_sha256'] or code in compatible.get(cfg['content_code_sha256'],set())
                 or (payload.get('content_evidence_policy') == 'raw_asr_text_only_v2'
                     and code == 'd7131d45053575f282952796fd4a6e6cb95e9529c3c75e590939026b10abb34a'))
    ignored={'scope_code_sha256','content_code_sha256'}
    return (judged.get('status')=='ok' and same_policy
            and {k:v for k,v in old.items() if k not in ignored}=={k:v for k,v in cfg.items() if k not in ignored}
            and judged.get('fingerprint')==digest([item['fingerprint'],transcript['fingerprint'],old,payload]))


def selected_items(manifest, ids, scores_path, output):
    """A partial rejudge must have an explicit, separate output for later merge."""
    if ids is None:
        return manifest['items']
    wanted=set(ids)
    known={item['id'] for item in manifest['items']}
    if not wanted or wanted-known:
        raise ValueError('Unknown or empty scoring sample IDs: '+', '.join(sorted(wanted-known)))
    if scores_path.resolve() == (output/'scores.json').resolve():
        raise ValueError('Partial scoring requires a separate --scores-file; full reports must not be overwritten')
    return [item for item in manifest['items'] if item['id'] in wanted]


def main(a):
    manifest = a.manifest if hasattr(a, 'manifest') else read(a.data/'manifest.json')
    ids=getattr(a,'ids',None)
    scores_path=getattr(a,'scores_file',None) or a.output/'scores.json'
    items=selected_items(manifest,ids,scores_path,a.output)
    protocol = read(ROOT/'config/content-prompts.json')
    narrow = protocol['incomplete_openings']
    prompt_files = [ROOT/'prompts'/name for name in (protocol['default'], narrow['prompt'])]
    prompts = {path.name: (path.read_text(), filehash(path)) for path in prompt_files}
    cfg={'model':a.judge_model,'base':a.judge_base_url,'prompt_sha256':prompts[protocol['default']][1],
         'scope_code_sha256':filehash(__file__),'content_code_sha256':content_code_hash(),'votes':1}
    aborted=Event();failure_lock=Lock();service_failure=[None]

    def check_service():
        if aborted.is_set():
            raise JudgeBatchAborted(service_failure[0])

    # Content judgments, response roles, and HTTP retries all consume the same
    # gateway request quota. Worker count alone does not bound requests/minute.
    workers = getattr(a, 'judge_workers', a.workers)
    limiter=RequestLimiter(float(os.getenv('JUDGE_RPM','50')),check=check_service)
    print(f'Judge model={a.judge_model}; workers={workers}; shared request limit={limiter.requests_per_minute:g}/min',flush=True)

    class BatchClient(Client):
        def ask(self,*args,**kwargs):
            check_service()
            try:
                return super().ask(*args,**kwargs)
            except APIError as exc:
                if exc.details.get('category') not in ('authentication','quota_exhausted','model_not_found'):
                    raise
                with failure_lock:
                    if not aborted.is_set():
                        service_failure[0]=str(exc)
                        aborted.set()
                        write(audit_dir(a.output)/'judge_service_error.json',
                              {'error':str(exc),'details':exc.details,'judge_model':a.judge_model,
                               'judge_base_url':a.judge_base_url,'batch_aborted':True})
                raise JudgeBatchAborted(service_failure[0]) from None

    def client_for(max_tokens):
        check_service()
        if not a.judge_base_url:
            raise ValueError('Set JUDGE_BASE_URL or --judge-base-url to the API root serving the judge')
        return BatchClient(a.judge_model,timeout=180,max_tokens=max_tokens,retries=2,
                      config={'key':load_key(a.judge_key_file),'base':a.judge_base_url,
                              'header':'Authorization'},role='judge',rate_limiter=limiter)
    def one(item):
        check_service()
        folder=sample_dir(a.output,item)
        statefile,transcriptfile=folder/'inference.json',folder/'transcript.json'
        row={'id':item['id'],'pair_id':item['pair_id'],'scenario':item['scenario'],'side':item['side'],
             'subtype':item.get('timing',{}).get('subtype')}
        if not statefile.exists() or read(statefile).get('status')!='ok':
            return {**row,'status':'inference_error','reason':read(statefile).get('error') if statefile.exists() else 'not run'}
        state = read(statefile)
        if (item.get('audio_sha256') and state.get('source_audio_sha256')
                and item['audio_sha256'] != state['source_audio_sha256']):
            return {**row, 'status':'inference_error',
                    'reason':'Input audio changed: rerun inference on this dataset; old recordings cannot be rebound to normalized audio'}
        transcript=read(transcriptfile) if transcriptfile.exists() else {}
        row['transcript_fingerprint'] = transcript.get('fingerprint')
        if (state.get('fingerprint') and transcript.get('inference_fingerprint')
                and state['fingerprint'] != transcript['inference_fingerprint']):
            return {**row, 'status':'alignment_error', 'reason':'ASR belongs to a different inference recording'}
        if (transcript.get('status')==SKIPPED_STATUS and transcript.get('evaluation_skipped')
                and transcript.get('asr_failures')
                and all(f.get('retry_exhausted') for f in transcript['asr_failures'])):
            behavior = None
            if response_judge_applicable(item):
                if not qwen_alignment_failure(transcript):
                    return {**row, 'status': 'asr_error',
                            'reason': 'ASR transcription failure alone is not BCR N/A; repair and retry',
                            'asr_failures': transcript['asr_failures']}
                behavior = duplex_evaluate(item, transcript, read(folder/'alignment.json'),
                                           read(folder/'turns.json'), folder)
                write(folder/'duplex.json', behavior)
            return {**row,'status':SKIPPED_STATUS,'reason':transcript['skip_reason'],
                    'asr_failures':transcript['asr_failures'],
                    'response_text':transcript.get('text',''),'grade':None,'duplex':behavior}
        if transcript.get('status')!='ok':
            return {**row,'status':'alignment_error','reason':transcript.get('errors','not aligned')}
        alignment=read(folder/'alignment.json');turns=read(folder/'turns.json')
        # Recall needs the old-reply endpoint before content judging. Semantic
        # roles never see content gold, so this creates no content/BCR feedback.
        response_semantics=None
        if (item.get('timing',{}).get('subtype')=='interruption_recall'
                and duplex_alignment_available(transcript)):
            try:
                response_semantics=judge_responses(item,transcript,alignment,folder,
                    client_for(4800),audit_dir(a.output)/item['id'])
            except JudgeBatchAborted:
                raise
            except JudgeRetriesExhausted as e:
                failure=skipped_judgment(e,'behavior_judge',e.attempts)
                write(folder/'response_behavior.json',failure)
                return {**row, 'status': 'behavior_judge_error', 'reason': str(e),
                        'attempts': e.attempts, 'duplex': None}
        payload=scoped_payload(item,transcript,turns,alignment,response_semantics,folder)
        prompt_name = content_prompt_name(protocol, state['model_id'], manifest['language'], item['id'])
        use_narrow = prompt_name == narrow['prompt']
        base_prompt, prompt_hash = prompts[prompt_name]
        judge_cfg=judge_config_for_payload({**cfg, 'prompt_sha256': prompt_hash}, payload, base_prompt)
        judge_prompt=judge_prompt_for_payload(base_prompt,payload)
        fp=digest([item['fingerprint'],transcript['fingerprint'],judge_cfg,payload])
        judgefile=folder/'judge.json'
        if judgefile.exists():
            previous=read(judgefile)
            if previous.get('fingerprint')!=fp and reusable_content(previous,item,transcript,judge_cfg,payload):
                validate(previous['grade'], allow_incomplete=use_narrow)
                write(judgefile,{**previous,'fingerprint':fp,'config':judge_cfg,
                                 'cache_revalidated_from':{'fingerprint':previous['fingerprint'],'config':previous['config']}})
                write(folder/'judge_request.json',{'config':judge_cfg,'payload':payload})
        if judgefile.exists() and read(judgefile).get('fingerprint')==fp and read(judgefile).get('status')=='ok':
            judged=read(judgefile)
        else:
            write(folder/'judge_request.json',{'config':judge_cfg,'payload':payload})
            client=client_for(2400) if payload['target_response'] else None
            for attempt in range(1,4):
                try:
                    if not payload['target_response']:
                        grade=silent_grade(payload)
                    else:
                        grade=enforce_content_policy(client.ask(judge_prompt,payload,{}),payload,
                                                     allow_incomplete=use_narrow)
                    judged={'status':'ok','fingerprint':fp,'config':judge_cfg,'grade':grade,
                            'method':'deterministic_silence' if not payload['target_response'] else 'LLM-as-a-Judge',
                            'attempt':attempt}
                except JudgeBatchAborted:
                    raise
                except Exception as e:
                    write(audit_dir(a.output)/item['id']/'judge_attempts'/f'{attempt}.json',{'error':str(e),'response':client.last_response if client else None})
                    if attempt==3:
                        judged={**skipped_judgment(e,'content_judge',attempt),
                                'fingerprint':fp,'config':judge_cfg}
                        write(judgefile,judged)
                else:
                    # Disk/output errors are not failed semantic judgments.
                    write(judgefile,judged)
                    break
            print('judge',item['id'],judged['status'],judged.get('error',''),flush=True)
        if judged['status']==JUDGE_SKIPPED_STATUS:
            if response_judge_applicable(item):
                return {**row, 'status': 'content_judge_error', 'reason': judged.get('error'),
                        'duplex': None}
            return {**skipped_row(row,judged,transcript), 'duplex':None}
        timeline_ok=duplex_alignment_available(transcript)
        if timeline_ok and response_judge_applicable(item) and response_semantics is None:
            client=client_for(4800)
            try:
                response_semantics=judge_responses(item,transcript,alignment,folder,client,
                                                  audit_dir(a.output)/item['id'])
            except JudgeBatchAborted:
                raise
            except JudgeRetriesExhausted as e:
                failure=skipped_judgment(e,'behavior_judge',e.attempts)
                write(folder/'response_behavior.json',failure)
                print('judge',item['id'],JUDGE_SKIPPED_STATUS,str(e),flush=True)
                return {**row, 'status': 'behavior_judge_error', 'reason': str(e),
                        'attempts': e.attempts, 'duplex': None}
        behavior=duplex_evaluate(item,transcript,alignment,turns,folder,
                                 response_semantics=response_semantics)
        if behavior:
            write(folder/'duplex.json',behavior)
        observation=content_observation(payload,transcript)
        duplex_skip=bool(behavior and behavior.get('exclusion')=='text_time_alignment_failed')
        return {**row,'status':'ok','grade':judged['grade'] if observation['evaluable'] else None,
                'observed_grade':judged['grade'],'content_observation':observation,'duplex':behavior,
                **({'duplex_status':DUPLEX_SKIPPED_STATUS,'duplex_skip_reason':'text_time_alignment_failed',
                    'alignment_failures':transcript.get('alignment_failures',[])} if duplex_skip else {}),
                'judge_method':judged['method'], 'content_prompt_sha256':prompt_hash,
                'response_text':transcript['text'],
                'playback_censoring':transcript.get('playback_censoring'),
                'pending_at_end':read(statefile).get('pending_responses_at_end',[])}
    pool=ThreadPoolExecutor(max_workers=workers)
    try:
        rows=list(pool.map(one,items))
    except JudgeBatchAborted as exc:
        raise SystemExit('Judge 服务错误，已停止批次并取消待处理样本：'+str(exc)+
                         '\n请检查 Judge 密钥、访问权限、额度或模型配置后重跑 evaluate；'
                         '已有录音和成功缓存保留。') from None
    finally:
        pool.shutdown(wait=True,cancel_futures=True)
    write(scores_path,{'manifest_fingerprint':manifest['fingerprint'],'judge_config':cfg,'samples':rows,
          **({'selection':{'ids':[item['id'] for item in items], 'partial':True,
                           'dataset_samples':len(manifest['items'])}} if ids is not None else {})})
    print('Scored',sum(r['status']=='ok' for r in rows),'/',len(rows),
          '; ASR skipped',sum(r['status']==SKIPPED_STATUS for r in rows),
          '; Judge skipped',sum(r['status']==JUDGE_SKIPPED_STATUS for r in rows),flush=True)
    if any(r['status'] not in ('ok',SKIPPED_STATUS,JUDGE_SKIPPED_STATUS) for r in rows):
        raise SystemExit('Scoring has failed samples; retry them before publishing the report.')
