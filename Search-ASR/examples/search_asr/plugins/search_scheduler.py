"""Search-ASR inference scheduler extracted from the validated plugin.
No reward classes, training data, credentials or internal RAG implementation.
Legacy response formatting and budgets are retained.
"""
from __future__ import annotations
import fcntl, hashlib, json, os, random, re, socket, threading
import json as _json
import random as _random
import time as _time
from typing import Any, Dict, List, Optional, Tuple
from swift.rollout.multi_turn import MultiTurnScheduler, multi_turns
from swift.utils import get_logger
logger = get_logger()
_TRAJECTORY_MARKER = '\n\n<!-- [trajectory] -->\n'
_THINK_RE = re.compile(r'<think>.*?</think>', re.DOTALL)
_TRANSCRIPT_PATTERN = re.compile(r'<transcript>(.*?)</transcript>', re.DOTALL)
def _build_trajectory_text(messages: List[Dict[str, Any]]) -> str:
    """Join assistant and tool messages from a multi-turn rollout into a
    single string that LOOKS like the continuation pattern's assistant
    content. Tool messages are wrapped in <tool_response>...</tool_response>
    so all regex-based rewards continue to match without modification.

    System and user messages are intentionally excluded (rewards never need
    them).
    """
    parts: List[str] = []
    for m in messages:
        role = m.get('role')
        content = m.get('content')
        if not isinstance(content, str):
            continue
        if role == 'assistant':
            parts.append(content)
        elif role == 'tool':
            parts.append(f'<tool_response>\n{content}\n</tool_response>')
    return '\n'.join(parts)

def _strip_think(text: str) -> str:
    if not text:
        return text or ''
    return _THINK_RE.sub('', text)

class _JsonlCache:

    def __init__(self, path: str):
        self.path = path
        self._mem: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._load()

    def _load(self) -> None:
        if not self.path or not os.path.isfile(self.path):
            return
        (n_ok, n_bad) = (0, 0)
        try:
            with open(self.path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        entry = json.loads(line)
                    except (json.JSONDecodeError, TypeError):
                        n_bad += 1
                        continue
                    if not isinstance(entry, dict):
                        n_bad += 1
                        continue
                    key = entry.get('key')
                    if not isinstance(key, str):
                        n_bad += 1
                        continue
                    self._mem[key] = entry
                    n_ok += 1
        except OSError as e:
            logger.warning(f'[jsonl cache] load failed for {self.path}: {e}')
            return
        logger.info(f'[jsonl cache] loaded {n_ok} entries from {self.path} (skipped {n_bad} corrupted)')

    def __len__(self) -> int:
        return len(self._mem)

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        return self._mem.get(key)

    def put(self, key: str, entry: Dict[str, Any]) -> None:
        if not self.path:
            return
        if key in self._mem:
            return
        entry = dict(entry)
        entry['key'] = key
        try:
            line = json.dumps(entry, ensure_ascii=False)
        except (TypeError, ValueError) as e:
            logger.warning(f'[jsonl cache] cannot serialize entry for {self.path}: {type(e).__name__}: {e}')
            return
        with self._lock:
            try:
                parent = os.path.dirname(self.path)
                if parent:
                    os.makedirs(parent, exist_ok=True)
                with open(self.path, 'a', encoding='utf-8') as f:
                    fcntl.flock(f.fileno(), fcntl.LOCK_EX)
                    try:
                        f.write(line + '\n')
                        f.flush()
                    finally:
                        fcntl.flock(f.fileno(), fcntl.LOCK_UN)
                self._mem[key] = entry
            except OSError as e:
                logger.warning(f'[jsonl cache] write failed for {self.path}: {type(e).__name__}: {e}')

class SerperASRRefinerScheduler(MultiTurnScheduler):
    """
    Multi-turn scheduler for the agentic ASR refiner task.

    Designed for the data format of:
        agentic_asr_refiner/data/data_msswift/final_asr_refine_*.msswift.json

    Workflow expected by the prompt in the dataset:
        - The model receives an audio (and optionally an "original label").
        - When uncertain about an entity word, the model emits
              <tool_call>SEARCH KEYWORD</tool_call>
          to invoke a web search (Google via Serper).
        - We extract the latest <tool_call> from the model's response,
          query Serper, and append the result wrapped in
              <tool_response> ... </tool_response>
          to the same assistant message (continuation pattern).
        - The model is allowed at most ``max_search_calls`` searches
          (defaults to 2, matching the dataset prompt).
        - The model finally emits the recognized text inside
              <answer> ... </answer>
          which the ``external_r1v_acc`` reward function will compare
          against the ``solution`` field of the dataset.

    Termination conditions (any one will stop the rollout):
        1. <answer>...</answer> appears in the assistant text.
        2. The latest model response contains no <tool_call>
           (i.e. the model decided not to search and gave no further input).
        3. The number of executed searches has reached ``max_search_calls``.
        4. Default conditions of MultiTurnScheduler (finish_reason == 'length'
           or current_turn >= max_turns).

    Loss-mask handling:
        Tokens corresponding to <tool_response> observations are appended to
        ``response_token_ids`` with ``response_loss_mask = 0`` so that the
        model is not optimized against text it did not generate.

    Configuration via environment variables:
        SERPER_API_KEY     Serper.dev API key (required for real queries).
                           Falls back to the key used in
                           agentic_asr_refiner/code/test_serper_v2.py
                           so the scheduler is runnable out of the box.
        SERPER_NUM         Number of organic results to keep (default: 3).
        SERPER_TIMEOUT     HTTP timeout in seconds (default: 20).
        SERPER_MAX_CALLS   Max search calls per trajectory (default: 2).
        SERPER_OBS_MAX_CHARS
                           Max char length of one observation block (default: 1500).
    """
    SERPER_URL = 'https://google.serper.dev/search'
    DEFAULT_API_KEY = ''
    _TOOL_CALL_PATTERN = re.compile('<tool_call>(.*?)</tool_call>', re.DOTALL)
    _ANSWER_PATTERN = re.compile('<answer>(.*?)</answer>', re.DOTALL)
    _TOOL_RESPONSE_PATTERN = re.compile('<tool_response>.*?</tool_response>', re.DOTALL)
    _UNCLOSED_TOOL_CALL_PATTERN = re.compile('<tool_call>([^<]*?)(?:<\\|im_end\\|>|\\Z)', re.DOTALL)
    _TRAILING_JUNK_PATTERN = re.compile('[\\s\\*,，。;；·\\-]+$')
    _serper_cache_shared: Any = None
    _serper_cache_initialized: bool = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.api_key = os.environ.get('SERPER_API_KEY', self.DEFAULT_API_KEY)
        self.search_num = int(os.environ.get('SERPER_NUM', '5'))
        self.search_timeout = float(os.environ.get('SERPER_TIMEOUT', '20'))
        self.max_search_calls = int(os.environ.get('SERPER_MAX_CALLS', '4'))
        self.observation_max_chars = int(os.environ.get('SERPER_OBS_MAX_CHARS', '1500'))
        self._serper_cache = self._init_serper_cache_singleton()
        self._serper_cache_verbose = os.getenv('SERPER_CACHE_VERBOSE', '').strip() == '1'

    @classmethod
    def _init_serper_cache_singleton(cls):
        """Open (once per process) the JSONL-backed Serper cache shared
        across all SerperASRRefinerScheduler instances. Returns None if
        init fails — callers must treat None as 'cache disabled, behave
        like the original'."""
        if cls._serper_cache_initialized:
            return cls._serper_cache_shared
        cls._serper_cache_initialized = True
        path = os.getenv('SERPER_CACHE_PATH', './runtime/cache/serper.jsonl')
        try:
            cache = _JsonlCache(path)
        except Exception as e:
            logger.warning(f'[serper cache] failed to open at {path}: {type(e).__name__}: {e}; running with no cache.')
            cls._serper_cache_shared = None
            return None
        logger.info(f"[serper cache] enabled path={path} entries={len(cache)} verbose={os.getenv('SERPER_CACHE_VERBOSE', '').strip() == '1'}")
        cls._serper_cache_shared = cache
        return cache

    def _make_serper_cache_key(self, query: str) -> str:
        """Cache key spans the query AND the parameters that affect the
        formatted return string. SERPER_NUM changes the result count;
        SERPER_OBS_MAX_CHARS changes truncation. Both belong in the key
        so changing them won't return a stale value from a prior run."""
        key_blob = json.dumps({'query': query, 'num': self.search_num, 'obs_max_chars': self.observation_max_chars}, sort_keys=True, ensure_ascii=False)
        return 'serper:' + hashlib.sha256(key_blob.encode('utf-8')).hexdigest()

    @staticmethod
    def _safe_str(value) -> str:
        if value is None:
            return ''
        if isinstance(value, str):
            return value
        return str(value)

    def _extract_latest_query(self, text: str):
        text = self._safe_str(text)
        matches = list(self._TOOL_CALL_PATTERN.finditer(text))
        if matches:
            last = matches[-1]
            tail = text[last.end():]
            if '<tool_call>' not in tail:
                return last.group(1).strip()
        salvage = self._UNCLOSED_TOOL_CALL_PATTERN.findall(text)
        if salvage:
            cand = salvage[-1]
            cand = self._TRAILING_JUNK_PATTERN.sub('', cand).strip()
            if cand:
                return cand
        return None

    def _has_answer(self, text: str) -> bool:
        return bool(self._ANSWER_PATTERN.search(self._safe_str(text)))

    def _count_tool_responses(self, text: str) -> int:
        return len(self._TOOL_RESPONSE_PATTERN.findall(self._safe_str(text)))

    def _serper_search(self, query: str) -> str:
        cache_key: Optional[str] = None
        if self._serper_cache is not None:
            try:
                cache_key = self._make_serper_cache_key(query)
                hit = self._serper_cache.get(cache_key)
                if hit is not None:
                    if self._serper_cache_verbose:
                        logger.info(f'[serper cache] HIT key={cache_key[:18]} q={query!r}')
                    return hit['result']
                if self._serper_cache_verbose:
                    logger.info(f'[serper cache] MISS key={cache_key[:18]} q={query!r}')
            except Exception as e:
                logger.warning(f'[serper cache] lookup failed: {type(e).__name__}: {e}; falling through to live Serper call')
                cache_key = None
        try:
            import requests
            payload = {'q': query, 'num': self.search_num}
            headers = {'X-API-KEY': self.api_key, 'Content-Type': 'application/json'}
            resp = requests.post(self.SERPER_URL, headers=headers, json=payload, timeout=self.search_timeout)
            resp.raise_for_status()
            result_text = self._format_search_results(resp.json())
        except Exception as e:
            return f'[search error] {type(e).__name__}: {e}'
        if self._serper_cache is not None and cache_key is not None and (result_text != '[no search results]') and (not result_text.startswith('[search error]')):
            try:
                self._serper_cache.put(cache_key, {'query': query, 'num': self.search_num, 'obs_max_chars': self.observation_max_chars, 'result': result_text})
            except Exception as e:
                logger.warning(f'[serper cache] write failed: {type(e).__name__}: {e}')
        return result_text

    def _format_search_results(self, data) -> str:
        if not isinstance(data, dict):
            return '[no search results]'
        lines: List[str] = []
        kg = data.get('knowledgeGraph')
        if isinstance(kg, dict):
            kg_title = self._safe_str(kg.get('title')).strip()
            kg_desc = self._safe_str(kg.get('description')).strip()
            kg_text = (kg_title + (': ' + kg_desc if kg_desc else '')).strip()
            if kg_text:
                lines.append(f'[KG] {kg_text}')
        organic = data.get('organic')
        if isinstance(organic, list):
            kept = 0
            for item in organic:
                if not isinstance(item, dict):
                    continue
                title = self._safe_str(item.get('title')).strip()
                snippet = self._safe_str(item.get('snippet')).strip()
                if not title and (not snippet):
                    continue
                kept += 1
                lines.append(f'[{kept}] {title} | {snippet}'.strip(' |'))
                if kept >= self.search_num:
                    break
        if not lines:
            return '[no search results]'
        result = '\n'.join(lines)
        if len(result) > self.observation_max_chars:
            result = result[:self.observation_max_chars] + '...'
        return result

    def _get_assistant_text(self, infer_request: 'RolloutInferRequest', fallback: str) -> str:
        msgs = infer_request.messages
        if msgs and msgs[-1].get('role') == 'assistant':
            content = msgs[-1].get('content')
            if isinstance(content, str):
                return content
        return self._safe_str(fallback)

    def check_finished(self, infer_request: 'RolloutInferRequest', response_choice: 'ChatCompletionResponseChoice', current_turn: int) -> bool:
        full_assistant_text = self._get_assistant_text(infer_request, response_choice.message.content)
        latest_completion = self._safe_str(response_choice.message.content)
        if self._has_answer(full_assistant_text):
            return True
        if self._extract_latest_query(latest_completion) is None:
            return True
        if self._count_tool_responses(full_assistant_text) >= self.max_search_calls:
            return True
        return super().check_finished(infer_request, response_choice, current_turn)

    def step(self, infer_request: 'RolloutInferRequest', response_choice: 'ChatCompletionResponseChoice', current_turn: int) -> Dict:
        completion = self._safe_str(response_choice.message.content)
        token_ids = list(response_choice.token_ids) if response_choice.token_ids else []
        loss_mask = [1] * len(token_ids)
        query = self._extract_latest_query(completion)
        if query is None:
            return {'infer_request': infer_request, 'response_token_ids': token_ids, 'response_loss_mask': loss_mask, 'rollout_infos': {'num_turns': current_turn}}
        result_text = self._serper_search(query)
        observation = f'\n<tool_response>\n{result_text}\n</tool_response>\n'
        if infer_request.messages and infer_request.messages[-1].get('role') == 'assistant':
            existing = self._safe_str(infer_request.messages[-1].get('content'))
            infer_request.messages[-1]['content'] = existing + observation
        else:
            infer_request.messages.append({'role': 'assistant', 'content': observation})
        tokenizer = self.tokenizer
        if tokenizer is not None:
            obs_tokens = tokenizer.encode(observation, add_special_tokens=False)
            token_ids.extend(obs_tokens)
            loss_mask.extend([0] * len(obs_tokens))
        cur_assistant_text = self._safe_str(infer_request.messages[-1].get('content'))
        return {'infer_request': infer_request, 'response_token_ids': token_ids, 'response_loss_mask': loss_mask, 'rollout_infos': {'search_query': query, 'num_searches': self._count_tool_responses(cur_assistant_text), 'num_turns': current_turn}}

class SerperASRRefinerSchedulerToolRole(SerperASRRefinerScheduler):
    _RETRY_STATUS = {403, 429, 500, 502, 503, 504}
    _MAX_RETRIES = 3
    _BASE_BACKOFF = 0.6

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        env_key = os.environ.get('SERPER_API_KEY', '').strip()
        self.api_key = env_key or self.DEFAULT_API_KEY
        self.max_search_calls = int(os.environ.get('SERPER_MAX_CALLS', '3'))
        logger.info('Search-ASR search scheduler initialized')

    def _extract_latest_query(self, text: str):
        """Accept BOTH legacy {"query": "..."} and Qwen-native
        {"name":"search","arguments":{"query":"..."}}. Fallback: raw string."""
        raw = super()._extract_latest_query(text)
        if raw is None:
            return None
        try:
            obj = _json.loads(raw)
            if isinstance(obj, dict):
                if 'name' in obj and 'arguments' in obj:
                    args = obj.get('arguments') or {}
                    if isinstance(args, dict) and 'query' in args:
                        return str(args['query']).strip()
                if 'query' in obj:
                    return str(obj['query']).strip()
        except (ValueError, TypeError, AttributeError):
            pass
        return raw

    def _serper_search(self, query: str) -> str:
        """Retry-with-backoff wrapper around Serper. Verbose logging on every
        fallback path. Returns '[no search results]' on persistent failure.

        Cache: result-bearing responses are persisted to the JSONL cache
        keyed on (query, num, obs_max_chars). '[no search results]' and
        '[search error]' are NEVER cached (we don't want to lock in a
        transient failure)."""
        cache_key: Optional[str] = None
        if self._serper_cache is not None:
            try:
                cache_key = self._make_serper_cache_key(query)
                hit = self._serper_cache.get(cache_key)
                if hit is not None:
                    if self._serper_cache_verbose:
                        logger.info(f'[serper cache] HIT key={cache_key[:18]} q={query!r}')
                    return hit['result']
                if self._serper_cache_verbose:
                    logger.info(f'[serper cache] MISS key={cache_key[:18]} q={query!r}')
            except Exception as e:
                logger.warning(f'[serper cache] lookup failed: {type(e).__name__}: {e}; falling through to live Serper call')
                cache_key = None
        import requests
        payload = {'q': query, 'num': self.search_num}
        headers = {'X-API-KEY': self.api_key, 'Content-Type': 'application/json'}
        for attempt in range(self._MAX_RETRIES + 1):
            try:
                resp = requests.post(self.SERPER_URL, headers=headers, json=payload, timeout=self.search_timeout)
                if resp.status_code in self._RETRY_STATUS:
                    body_snip = (resp.text or '')[:200].replace('\n', ' ')
                    if attempt < self._MAX_RETRIES:
                        sleep_s = self._BASE_BACKOFF * 2 ** attempt + _random.uniform(0, 0.3)
                        logger.warning(f'[serper] retry attempt={attempt} status={resp.status_code} sleep={sleep_s:.2f}s body={body_snip!r} q={query!r}')
                        _time.sleep(sleep_s)
                        continue
                    logger.warning(f'[serper] EXHAUSTED status={resp.status_code} body={body_snip!r} q={query!r}')
                    return '[no search results]'
                resp.raise_for_status()
                result_text = self._format_search_results(resp.json())
                if self._serper_cache is not None and cache_key is not None and (result_text != '[no search results]'):
                    try:
                        self._serper_cache.put(cache_key, {'query': query, 'num': self.search_num, 'obs_max_chars': self.observation_max_chars, 'result': result_text})
                    except Exception as e:
                        logger.warning(f'[serper cache] write failed: {type(e).__name__}: {e}')
                return result_text
            except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
                kind = type(e).__name__
                if attempt < self._MAX_RETRIES:
                    sleep_s = self._BASE_BACKOFF * 2 ** attempt + _random.uniform(0, 0.3)
                    logger.warning(f'[serper] retry attempt={attempt} kind={kind} sleep={sleep_s:.2f}s q={query!r}')
                    _time.sleep(sleep_s)
                    continue
                logger.warning(f'[serper] EXHAUSTED kind={kind} q={query!r}')
                return '[no search results]'
            except Exception as e:
                logger.warning(f'[serper] non-retryable {type(e).__name__} for q={query!r}: {e}')
                return '[no search results]'
        return '[no search results]'

    def check_finished(self, infer_request, response_choice, current_turn):
        """Same termination logic as parent, but the max_search_calls cap is
        counted from role='tool' messages (parent's <tool_response> regex
        match always returns 0 under this scheduler)."""
        full_assistant_text = self._get_assistant_text(infer_request, response_choice.message.content)
        latest_completion = self._safe_str(response_choice.message.content)
        finished = False
        if self._has_answer(full_assistant_text):
            finished = True
        elif self._extract_latest_query(latest_completion) is None:
            finished = True
        else:
            n_tool_msgs = sum((1 for m in infer_request.messages if m.get('role') == 'tool'))
            if n_tool_msgs >= self.max_search_calls:
                finished = True
            else:
                finished = MultiTurnScheduler.check_finished(self, infer_request, response_choice, current_turn)
        if finished and infer_request.messages and (infer_request.messages[-1].get('role') == 'assistant'):
            prior_traj = _build_trajectory_text(infer_request.messages[:-1])
            if prior_traj:
                cur = infer_request.messages[-1].get('content', '')
                if not isinstance(cur, str):
                    cur = self._safe_str(cur)
                infer_request.messages[-1]['content'] = cur + _TRAJECTORY_MARKER + prior_traj
        return finished

    def step(self, infer_request, response_choice, current_turn):
        """Append the search reply as an independent role='tool' message.
        Do NOT continuation-append into messages[-1].
        Do NOT manually encode the tool segment into response_token_ids --
        swift will render the boundary + tool block in the next turn's
        prefill, and that prefill is NOT part of the response."""
        completion = self._safe_str(response_choice.message.content)
        token_ids = list(response_choice.token_ids) if response_choice.token_ids else []
        loss_mask = [1] * len(token_ids)
        query = self._extract_latest_query(completion)
        if query is None:
            return {'infer_request': infer_request, 'response_token_ids': token_ids, 'response_loss_mask': loss_mask, 'rollout_infos': {'num_turns': current_turn}}
        result_text = self._serper_search(query)
        infer_request.messages.append({'role': 'tool', 'content': result_text})
        n_searches = sum((1 for m in infer_request.messages if m.get('role') == 'tool'))
        return {'infer_request': infer_request, 'response_token_ids': token_ids, 'response_loss_mask': loss_mask, 'rollout_infos': {'search_query': query, 'num_searches': n_searches, 'num_turns': current_turn}}

class SerperASRRefinerSchedulerNativeThink(SerperASRRefinerSchedulerToolRole):
    """Toolrole scheduler with <think>-aware tool_call / answer extraction.

    Two overrides only. Everything else (Serper client, retry/backoff,
    role='tool' message construction, max_search_calls cap, trajectory
    marker stamping) is inherited unchanged from the toolrole parent.
    """

    def _extract_latest_query(self, text: str):
        return super()._extract_latest_query(_strip_think(self._safe_str(text)))

    def _has_answer(self, text: str) -> bool:
        return super()._has_answer(_strip_think(self._safe_str(text)))

class _RagSearchMixin:
    """Mixin providing _rag_search() via TCP connection to rag_daemon.

    Environment variables:
        RAG_DAEMON_HOST  Daemon TCP host (default: 127.0.0.1).
        RAG_DAEMON_PORT  Daemon TCP port (default: 9527).
        RAG_HOTWORD_PATH Path to the hotword list file (for cache key only).
        RAG_CACHE_PATH   JSONL cache file path.
        RAG_CACHE_VERBOSE  '1' for HIT/MISS logging.
        RAG_TIMEOUT      TCP timeout in seconds (default: 10).
        RAG_MAX_CALLS    Max RAG search calls per trajectory (default: 3).
    """
    _rag_cache_shared: Any = None
    _rag_cache_initialized: bool = False

    def _init_rag(self):
        exp_root = './runtime'
        self.rag_daemon_host = os.environ.get('RAG_DAEMON_HOST', '127.0.0.1')
        self.rag_daemon_port = int(os.environ.get('RAG_DAEMON_PORT', '9527'))
        self.rag_hotword_path = os.environ.get('RAG_HOTWORD_PATH', f'{exp_root}/hotwords/entity_only_v4.txt')
        self.rag_timeout = float(os.environ.get('RAG_TIMEOUT', '10'))
        self.max_rag_calls = int(os.environ.get('RAG_MAX_CALLS', '3'))
        self._rag_cache = self._init_rag_cache_singleton()
        self._rag_cache_verbose = os.getenv('RAG_CACHE_VERBOSE', '').strip() == '1'
        self._rag_daemon_ok = self._ping_rag_daemon()
        logger.info(f'[2tool] RAG init: daemon={self.rag_daemon_host}:{self.rag_daemon_port} alive={self._rag_daemon_ok} max_calls={self.max_rag_calls} timeout={self.rag_timeout}')

    @classmethod
    def _init_rag_cache_singleton(cls):
        if cls._rag_cache_initialized:
            return cls._rag_cache_shared
        cls._rag_cache_initialized = True
        path = os.getenv('RAG_CACHE_PATH', './runtime/cache/rag.jsonl')
        try:
            cache = _JsonlCache(path)
        except Exception as e:
            logger.warning(f'[rag cache] failed to open at {path}: {type(e).__name__}: {e}; running with no cache.')
            cls._rag_cache_shared = None
            return None
        logger.info(f'[rag cache] enabled path={path} entries={len(cache)}')
        cls._rag_cache_shared = cache
        return cache

    def _make_rag_cache_key(self, query: str) -> str:
        key_blob = json.dumps({'query': query, 'hotword_path': self.rag_hotword_path}, sort_keys=True, ensure_ascii=False)
        return 'rag:' + hashlib.sha256(key_blob.encode('utf-8')).hexdigest()

    def _ping_rag_daemon(self) -> bool:
        """Check if the RAG daemon is reachable."""
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.settimeout(2.0)
            s.connect((self.rag_daemon_host, self.rag_daemon_port))
            s.sendall(b'PING\n')
            data = s.recv(64)
            s.close()
            return data.strip() == b'PONG'
        except Exception:
            return False

    def _rag_daemon_query(self, query: str) -> str:
        """Send a query to the RAG daemon and return the raw result."""
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(self.rag_timeout)
        s.connect((self.rag_daemon_host, self.rag_daemon_port))
        s.sendall((query.replace('\n', ' ').replace('\r', ' ') + '\n').encode('utf-8'))
        chunks = []
        while True:
            chunk = s.recv(4096)
            if not chunk:
                break
            chunks.append(chunk)
        s.close()
        return b''.join(chunks).decode('utf-8', errors='replace').strip()

    def _rag_search(self, query: str) -> str:
        cache_key: Optional[str] = None
        if self._rag_cache is not None:
            try:
                cache_key = self._make_rag_cache_key(query)
                hit = self._rag_cache.get(cache_key)
                if hit is not None:
                    if self._rag_cache_verbose:
                        logger.info(f'[rag cache] HIT key={cache_key[:18]} q={query!r}')
                    return hit['result']
                if self._rag_cache_verbose:
                    logger.info(f'[rag cache] MISS key={cache_key[:18]} q={query!r}')
            except Exception as e:
                logger.warning(f'[rag cache] lookup failed: {type(e).__name__}: {e}')
                cache_key = None
        try:
            raw = self._rag_daemon_query(query)
            if not raw:
                return '[no rag results]'
            seen = set()
            candidates = []
            for w in raw.split('|'):
                w = w.strip()
                if w and w not in seen:
                    seen.add(w)
                    candidates.append(w)
            if not candidates:
                return '[no rag results]'
            result_text = '|'.join(candidates)
            if self._rag_cache is not None and cache_key is not None:
                try:
                    self._rag_cache.put(cache_key, {'query': query, 'hotword_path': self.rag_hotword_path, 'result': result_text})
                except Exception as e:
                    logger.warning(f'[rag cache] write failed: {type(e).__name__}: {e}')
            return result_text
        except socket.timeout:
            logger.warning(f'[rag] daemon timeout {self.rag_timeout}s for q={query!r}')
            return '[no rag results]'
        except ConnectionRefusedError:
            logger.warning(f'[rag] daemon not running at {self.rag_daemon_host}:{self.rag_daemon_port}')
            return '[no rag results]'
        except Exception as e:
            logger.warning(f'[rag] {type(e).__name__}: {e} for q={query!r}')
            return '[no rag results]'

class SerperASRRefinerScheduler2Tool(_RagSearchMixin, SerperASRRefinerSchedulerNativeThink):
    """NativeThink scheduler with web_search + rag_search, parallel calls.

    The model can issue 1 or 2 <tool_call> blocks per turn:
      - One web_search only
      - One rag_search only
      - Both web_search + rag_search in the same turn (parallel)

    Each tool_call is executed independently. Results are appended as
    separate role='tool' messages (one per tool call), aligned with
    Qwen3's native multi-tool-response format.

    Independent limits:
        - web_search:  SERPER_MAX_CALLS (default 3)
        - rag_search:  RAG_MAX_CALLS    (default 3)
    """
    _ALL_TOOL_CALLS_RE = re.compile('<tool_call>(.*?)</tool_call>', re.DOTALL)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._init_rag()
        logger.info(f'[2tool scheduler] web_search_max={self.max_search_calls} rag_max={self.max_rag_calls}')

    def _parse_tool_call(self, raw_content: str):
        """Parse a single tool_call content into (tool_name, query).

        Accepts:
          {"name":"web_search","arguments":{"query":"..."}}
          {"name":"rag_search","arguments":{"query":"..."}}
          {"query":"..."}  (legacy, treated as web_search)
          plain string     (legacy, treated as web_search)
        """
        raw = raw_content.strip()
        tool_name = 'web_search'
        query = raw
        try:
            obj = _json.loads(raw)
            if isinstance(obj, dict):
                if 'name' in obj and 'arguments' in obj:
                    tool_name = str(obj.get('name', 'web_search')).strip()
                    if tool_name == 'search':
                        tool_name = 'web_search'
                    args = obj.get('arguments') or {}
                    if isinstance(args, dict) and 'query' in args:
                        query = str(args['query']).strip()
                    else:
                        query = raw
                elif 'query' in obj:
                    query = str(obj['query']).strip()
        except (ValueError, TypeError, AttributeError):
            pass
        return (tool_name, query)

    def _extract_all_tool_calls(self, text: str):
        """Extract ALL tool_call blocks from the completion text.

        Returns a list of (tool_name, query) tuples. Empty list if none found.
        Also handles unclosed <tool_call>X<|im_end|> as a fallback for the
        last tool_call (same salvage logic as the parent).
        """
        text = _strip_think(self._safe_str(text))
        results = []
        for m in self._ALL_TOOL_CALLS_RE.finditer(text):
            (tool_name, query) = self._parse_tool_call(m.group(1))
            if query:
                results.append((tool_name, query))
        if results:
            last_closed_end = max((m.end() for m in self._ALL_TOOL_CALLS_RE.finditer(text)))
            tail = text[last_closed_end:]
        else:
            tail = text
        salvage = self._UNCLOSED_TOOL_CALL_PATTERN.findall(tail)
        if salvage:
            cand = salvage[-1]
            cand = self._TRAILING_JUNK_PATTERN.sub('', cand).strip()
            if cand:
                (tool_name, query) = self._parse_tool_call(cand)
                if query:
                    results.append((tool_name, query))
        return results

    def _count_tool_messages_by_name(self, messages, name: str) -> int:
        """Count role='tool' messages belonging to a specific tool.

        Each tool message carries a 'tool_name' metadata field set during
        step(). Falls back to legacy [TOOL:<name>] parsing for old data."""
        count = 0
        for m in messages:
            if m.get('role') != 'tool':
                continue
            if 'tool_name' in m:
                if m['tool_name'] == name:
                    count += 1
            else:
                content = self._safe_str(m.get('content', ''))
                count += len(re.findall(f'\\[TOOL:{re.escape(name)}\\]', content))
                if not re.search('\\[TOOL:\\w+\\]', content) and name == 'web_search':
                    count += 1
        return count

    def check_finished(self, infer_request, response_choice, current_turn):
        """Termination with independent limits + parallel call awareness."""
        full_assistant_text = self._get_assistant_text(infer_request, response_choice.message.content)
        latest_completion = self._safe_str(response_choice.message.content)
        finished = False
        if self._has_answer(full_assistant_text):
            finished = True
        else:
            calls = self._extract_all_tool_calls(latest_completion)
            if not calls:
                finished = True
            else:
                n_web = self._count_tool_messages_by_name(infer_request.messages, 'web_search')
                n_rag = self._count_tool_messages_by_name(infer_request.messages, 'rag_search')
                executable = []
                for (tool_name, query) in calls:
                    if tool_name == 'web_search' and n_web >= self.max_search_calls:
                        continue
                    if tool_name == 'rag_search' and n_rag >= self.max_rag_calls:
                        continue
                    executable.append((tool_name, query))
                    if tool_name == 'web_search':
                        n_web += 1
                    elif tool_name == 'rag_search':
                        n_rag += 1
                if not executable:
                    finished = True
                else:
                    finished = MultiTurnScheduler.check_finished(self, infer_request, response_choice, current_turn)
        if finished and infer_request.messages and (infer_request.messages[-1].get('role') == 'assistant'):
            prior_traj = _build_trajectory_text(infer_request.messages[:-1])
            if prior_traj:
                cur = infer_request.messages[-1].get('content', '')
                if not isinstance(cur, str):
                    cur = self._safe_str(cur)
                infer_request.messages[-1]['content'] = cur + _TRAJECTORY_MARKER + prior_traj
        return finished

    def step(self, infer_request, response_choice, current_turn):
        """Execute all tool calls (1 or 2) from the current completion."""
        completion = self._safe_str(response_choice.message.content)
        token_ids = list(response_choice.token_ids) if response_choice.token_ids else []
        loss_mask = [1] * len(token_ids)
        calls = self._extract_all_tool_calls(completion)
        if not calls:
            return {'infer_request': infer_request, 'response_token_ids': token_ids, 'response_loss_mask': loss_mask, 'rollout_infos': {'num_turns': current_turn}}
        n_web = self._count_tool_messages_by_name(infer_request.messages, 'web_search')
        n_rag = self._count_tool_messages_by_name(infer_request.messages, 'rag_search')
        executed_calls = []
        for (tool_name, query) in calls:
            if tool_name == 'web_search' and n_web >= self.max_search_calls:
                continue
            if tool_name == 'rag_search' and n_rag >= self.max_rag_calls:
                continue
            if tool_name == 'rag_search':
                result_text = self._rag_search(query)
                n_rag += 1
            else:
                result_text = self._serper_search(query)
                n_web += 1
            infer_request.messages.append({'role': 'tool', 'content': result_text, 'tool_name': tool_name})
            executed_calls.append((tool_name, query))
        return {'infer_request': infer_request, 'response_token_ids': token_ids, 'response_loss_mask': loss_mask, 'rollout_infos': {'tool_calls': [{'name': n, 'query': q} for (n, q) in executed_calls], 'num_tool_calls_this_turn': len(executed_calls), 'num_web_searches': n_web, 'num_rag_searches': n_rag, 'num_turns': current_turn}}

class SerperASRTranscriptScheduler2Tool(SerperASRRefinerScheduler2Tool):
    """2-tool scheduler that terminates only after a closed transcript tag."""
    _ANSWER_PATTERN = _TRANSCRIPT_PATTERN

multi_turns['serper_asr_2tool_transcript_nativethink_scheduler'] = SerperASRTranscriptScheduler2Tool
multi_turns['serper_asr_2tool_nativethink_scheduler'] = SerperASRTranscriptScheduler2Tool
