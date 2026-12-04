"""PPU worker; initialized once per shard. No API credentials are needed here."""
import argparse
import math
from pathlib import Path

from .common import read, write, mono
from .language import ASR_LANGUAGES, language_code


MAX_ASR_RETRIES = 3  # Three retries AFTER the initial attempt.
TIMED_SCENARIOS = frozenset(('INT-02', 'INT-03', 'INT-04', 'INT-05'))
SKIPPED_STATUS = 'skipped_asr'
DUPLEX_SKIPPED_STATUS = 'skipped_alignment'


def requires_alignment(item):
    return item.get('scenario', item.get('id', '')[:6]) in TIMED_SCENARIOS


def valid_text(text):
    return isinstance(text, str) and any(c.isalnum() for c in text)


class AlignmentFailure(ValueError):
    def __init__(self, message, text=''):
        super().__init__(message)
        self.text = text


def timestamp_words(result, offset):
    return [{'text':w.text,'start_s':float(w.start_time)+offset,
             'end_s':float(w.end_time)+offset} for w in (result or [])]


def valid_word_times(words, start, end):
    if not words:
        return False
    try:
        return (all(valid_text(w['text']) and math.isfinite(w['start_s']) and math.isfinite(w['end_s'])
                    and max(0., start-.03) <= w['start_s'] <= w['end_s'] <= end+.15 for w in words)
                and all(a['start_s'] <= b['start_s'] for a, b in zip(words, words[1:])))
    except (KeyError, TypeError, ValueError):
        return False


def duplex_alignment_available(transcript):
    """Text availability and timeline availability are independent evidence."""
    return (transcript.get('status', 'ok') == 'ok'
            and transcript.get('duplex_status') != DUPLEX_SKIPPED_STATUS
            and not transcript.get('alignment_failures')
            and all(valid_word_times(s.get('words'), 0., transcript.get('observation_end_s', math.inf))
                    for s in transcript.get('segments', []) if valid_text(s.get('text')) or s.get('words')))


def transcribe_window(model, audio, sr, start, end, language='en'):
    """Retry invalid crop alignment with existing left context, never new audio."""
    crop=audio[round(start*sr):round(end*sr)]
    asr_language = ASR_LANGUAGES[language_code(language)]
    try:
        result=model.transcribe(audio=(crop,sr),language=asr_language,return_time_stamps=True)[0]
    except Exception as exc:
        # The combined API can raise inside its aligner AFTER recognizing text.
        # Request plain ASR in the same retry round so that it is not lost.
        raw=model.transcribe(audio=(crop,sr),language=asr_language,return_time_stamps=False)[0].text
        if not valid_text(raw):
            raise ValueError('ASR returned no usable text for an audible crop') from exc
        raise AlignmentFailure('Combined ASR/alignment failed: '+str(exc),raw) from exc
    if not valid_text(result.text):
        raise ValueError('ASR returned no usable text for an audible crop')
    raw_text=result.text
    try:
        words=timestamp_words(result.time_stamps,start)
    except (AttributeError, TypeError, ValueError, OverflowError):
        words=[]
    if valid_word_times(words,start,end):
        return result.text,words,start
    # Preserve the original attempts first. A long prefix can swallow a very
    # short backchannel; try nearby existing context only after those fail.
    # Keep the right boundary fixed, including at the observation cutoff.
    for context_start in dict.fromkeys((max(0.,start-10.),0.,
                                        max(0.,start-.5),max(0.,start-1.))):
        if context_start==start:
            continue
        try:
            result=model.transcribe(audio=(audio[round(context_start*sr):round(end*sr)],sr),
                                    language=asr_language,return_time_stamps=True)[0]
            words=[w for w in timestamp_words(result.time_stamps,context_start)
                   if w['start_s']>=start-.03]
        except Exception:
            # A bad context must not prevent the remaining bounded attempts.
            continue
        # Context is exclusively a timestamp recovery mechanism. Keep the
        # crop's original ASR, including punctuation/decimals, for content.
        # Context words are separately retained for behavior alignment only.
        if words and valid_word_times(words,start,end):
            return raw_text,words,context_start
    raise AlignmentFailure('Qwen aligner produced invalid timestamps after context retry', raw_text)


def process_task(model, task, retries=MAX_ASR_RETRIES):
    """Isolate sample failures; never turn an audible ASR failure into silence.

    Content-only tasks save plain ASR before optional forced alignment. Timed
    tasks rerun the native ASR+alignment path, including its bounded left-context
    recovery, retaining raw text even if every alignment fails. Input anchors
    have known text and retry alignment of that text;
    recognizing it again must not replace the benchmark's input landmarks.
    """
    language = language_code(task.get('language', 'en'))
    asr_language = ASR_LANGUAGES[language]
    x, sr = mono(task['audio'])  # Missing/corrupt audio is an infrastructure error.
    start, end = task.get('start_s', 0.), task.get('end_s', len(x)/sr)
    crop = x[round(start*sr):round(end*sr)]
    if not len(crop):
        raise ValueError('Empty ASR crop: '+task['id'])
    required = task['kind'] == 'forced' or requires_alignment(task)
    history, last_text = [], ''
    base = {'fingerprint':task['fingerprint'], 'kind':task['kind'],
            'engine':'Qwen3-ASR-1.7B + Qwen3-ForcedAligner-0.6B',
            'audio_offset_s':start, 'alignment_required':required,
            'asr_text_policy':'raw_crop_asr_v2',
            'max_retries':retries}
    if language != 'en':
        base['language'] = language
    for attempt in range(1, retries+2):
        context_start, alignment_error = start, None
        try:
            if task['kind'] == 'forced':
                text = task['text']
                result = model.forced_aligner.align(audio=(crop,sr),text=text,language=asr_language)[0]
                words = timestamp_words(result,start)
                if not valid_text(text) or not valid_word_times(words,start,end):
                    raise AlignmentFailure('Invalid input anchor timestamps', text)
                if task.get('trigger_text'):
                    from .align import trigger_end
                    trigger_end(words,task['trigger_text'],language)
            elif required:
                text, words, context_start = transcribe_window(model,x,sr,start,end,language)
            else:
                text = model.transcribe(audio=(crop,sr),language=asr_language,return_time_stamps=False)[0].text
                if not valid_text(text):
                    raise ValueError('ASR returned no usable text for an audible crop')
                # Text survives an aligner exception, empty result, or bad times.
                try:
                    result = model.forced_aligner.align(audio=(crop,sr),text=text,language=asr_language)[0]
                    words = timestamp_words(result,start)
                    if not valid_word_times(words,start,end):
                        raise AlignmentFailure('Invalid optional word timestamps')
                except Exception as exc:
                    alignment_error = type(exc).__name__+': '+str(exc)
                    words = []
            return {**base, 'status':'ok', 'text':text, 'words':words,
                    'alignment_status':'aligned' if words else 'text_only',
                    'alignment_error':alignment_error, 'attempts':attempt,
                    'retry_history':history, 'asr_context_start_s':context_start,
                    'timestamp_context_retry':context_start<start}
        except Exception as exc:
            last_text = getattr(exc, 'text', '') or last_text
            error = type(exc).__name__+': '+str(exc)
            history.append({'attempt':attempt, 'error':error})
            print('asr_attempt_failed',task['id'],f'{attempt}/{retries+1}',error,flush=True)
    text_only=task['kind']!='forced' and valid_text(last_text)
    return {**base, 'status':'ok' if text_only else 'error', 'text':last_text, 'words':[],
            'alignment_status':'text_only' if text_only else 'failed', 'attempts':retries+1,
            'alignment_error':history[-1]['error'] if text_only else None,
            'retry_exhausted':True, 'retry_history':history, 'error':history[-1]['error'],
            'failure_reason':('anchor_alignment_failed' if task['kind']=='forced' else
                              'asr_alignment_failed' if text_only else 'asr_transcription_failed')}


def main(a):
    import torch
    from qwen_asr import Qwen3ASRModel
    torch.set_num_threads(4)
    precision = getattr(a, 'dtype', None) or ('float32' if a.device == 'cpu' else 'bfloat16')
    dtype = getattr(torch, precision)
    model = Qwen3ASRModel.from_pretrained(
        str(a.checkpoint), dtype=dtype, device_map=a.device,
        attn_implementation='sdpa', max_inference_batch_size=4, max_new_tokens=1024,
        forced_aligner=str(a.aligner),
        forced_aligner_kwargs={'dtype':dtype,'device_map':a.device,
                               'attn_implementation':'sdpa'})
    for task in read(a.tasks):
        result = process_task(model,task)
        write(task['output'],result)
        print('asr_done' if result['status']=='ok' else 'asr_failed',task['id'],
              result['alignment_status'],result['attempts'],flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tasks',type=Path,required=True)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--dtype', choices=('bfloat16', 'float32'))
    p.add_argument('--checkpoint',default='Qwen/Qwen3-ASR-1.7B')
    p.add_argument('--aligner',default='Qwen/Qwen3-ForcedAligner-0.6B')
    main(p.parse_args())
