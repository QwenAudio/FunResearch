#!/usr/bin/env python3
"""
Agentic ASR Refiner inference client — v145 / nativethink / SERVER-MODE.

Same task as ``infer_vllm_v145.py``, but uses swift rollout's SERVER-SIDE
multi-turn scheduler (the same code path training uses):

  - rollout server is launched with
        --multi_turn_scheduler serper_asr_nativethink_scheduler
        --external_plugins .../plugin_0602_nativethink_parallel_search.py
        --max_turns 4
  - this client sends EXACTLY ONE /infer/ request per sample, carrying
        messages=[system, user]  + audios=[wav]  + tools=[search]
  - the server runs the full think → tool_call → tool_response → answer
    loop in-process (no HTTP between turns) and returns:
        response.choices[0].message.content   # final assistant turn
        messages                              # full trajectory
        rollout_infos = {num_searches, num_turns, search_queries}
  - the client extracts <transcript> (think-stripped) and the trajectory.

Why server-mode: the client-side multi-turn loop in infer_vllm_v145.py
issues N HTTP calls per sample (one per turn). Under concurrency=16, this
exposed the swift uvicorn / vLLM v1 boundary to occasional TCP RST mid-
response (we saw 36 / 499 = 7.2% ConnectionError on the first full run).
Training never sees this because it uses the server-side scheduler — same
fix here.

Output shape matches infer_vllm_v145.py so compute_metrics.py and
p0_llm_judge.py keep working unchanged.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests


# ---------------------------------------------------------------------------
# Audio path + transcript-extraction helpers (kept self-contained — no plugin
# import required, since the server is doing the heavy lifting now).
# ---------------------------------------------------------------------------
SPEECH_PAT = re.compile(r"<\|startofspeech\|>(.+?)<\|endofspeech\|>", re.DOTALL)
FINAL_PAT = re.compile(r"<(answer|transcript)>(.*?)</\1>", re.DOTALL)
THINK_PAT = re.compile(r"<think>.*?</think>", re.DOTALL)
TOOL_RESP_PAT = re.compile(r"<tool_response>.*?</tool_response>", re.DOTALL)


def oss_to_local(path: str) -> str:
    if path.startswith("!"):
        return oss_to_local(path[1:])
    if '://' in path:
        raise ValueError('Use an explicit server-local audio path; cloud mounts are not bundled')
    return path


def extract_audio_path(user_content: str, base_dir: Optional[Path] = None) -> Optional[str]:
    m = SPEECH_PAT.search(user_content)
    if not m:
        return None
    audio_path = oss_to_local(m.group(1).strip())
    if base_dir is not None and not Path(audio_path).is_absolute():
        return str((Path(base_dir) / audio_path).resolve())
    return audio_path


def extract_answer(text: str) -> str:
    """Final ASR text after stripping <think>…</think> blocks (mirrors
    the plugin's defensive logic — a literal final tag inside reasoning
    must not match)."""
    if not text:
        return ""
    cleaned = THINK_PAT.sub("", text)
    m = FINAL_PAT.search(cleaned)
    return (m.group(2).strip() if m else "").strip()


# ---------------------------------------------------------------------------
# Default training-time prompts and tool schema
# ---------------------------------------------------------------------------
DEFAULT_ASR_SYSTEM = (
    "你是专业的语音识别（ASR）助手。忠实于音频内容，严禁臆造。\n\n"
    "[--system-prompt-file 缺失：请加载 asr_1tool_nativethink.txt]"
)

DEFAULT_USER_PROMPT = "请根据系统指令转写下列音频。\n<audio>"

DEFAULT_SEARCH_TOOL: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "search",
        "description": "联网搜索，用于核对音频中读音相近但写法不确定的实体词的标准写法。",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": ("搜索关键词，建议「确定范围词 + 不确定片段」组合；"
                                    "中文不确定字可用拼音+类目；英文按读音拼写。"),
                }
            },
            "required": ["query"],
        },
    },
}


# ---------------------------------------------------------------------------
# swift /infer/ client — single shot, server-side multi-turn
# ---------------------------------------------------------------------------
def call_swift_infer_once(
    session: requests.Session,
    infer_url: str,
    system_prompt: str,
    user_prompt: str,
    audio_path: str,
    tools: Optional[List[Dict[str, Any]]],
    *,
    temperature: float,
    top_p: float,
    top_k: int,
    max_tokens: int,
    timeout: float,
    n_retries: int = 3,
    base_backoff: float = 1.5,
) -> Dict[str, Any]:
    """Send ONE request. The server's multi_turn_scheduler does the rest.

    Belt-and-suspenders: even though server-mode greatly reduces TCP RST
    surface (one request per sample instead of N), we still wrap retries
    on transient ConnectionError — long rollouts (search × 3) can take
    20-30s and a flaky uvicorn under concurrency could still drop a
    connection mid-response. Costs nothing if no error happens.
    """
    req: Dict[str, Any] = {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "audios": [audio_path],
    }
    if tools:
        req["tools"] = tools
    body = {
        "infer_requests": [req],
        "request_config": {
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "max_tokens": max_tokens,
            "n": 1,
            "stream": False,
        },
    }

    last_err: Optional[Exception] = None
    for attempt in range(n_retries + 1):
        try:
            resp = session.post(infer_url, json=body, timeout=timeout)
            resp.raise_for_status()
            out = resp.json()
            if not isinstance(out, list) or not out:
                raise RuntimeError(f"unexpected /infer/ payload: {str(out)[:300]}")
            return out[0]
        except (requests.exceptions.ConnectionError,
                requests.exceptions.ChunkedEncodingError) as e:
            last_err = e
            if attempt < n_retries:
                sleep_s = base_backoff * (2 ** attempt)
                time.sleep(sleep_s)
                continue
            raise
        except requests.exceptions.Timeout as e:
            # Don't retry timeouts — server may still be processing; retrying
            # spawns a duplicate rollout and burns more time.
            raise
    if last_err:
        raise last_err  # unreachable, here to satisfy type checker
    raise RuntimeError("call_swift_infer_once exited the retry loop")


# ---------------------------------------------------------------------------
# Per-sample logic
# ---------------------------------------------------------------------------
def run_one(
    session: requests.Session,
    infer_url: str,
    sample: Dict[str, Any],
    *,
    system_prompt: str,
    user_prompt: str,
    tools: List[Dict[str, Any]],
    max_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    request_timeout: float,
    audio_base_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    msgs_in = sample.get("messages", [])
    user_raw = next((m.get("content") for m in msgs_in if m.get("role") == "user"), "")
    audio_path = extract_audio_path(user_raw, audio_base_dir) if isinstance(user_raw, str) else None
    gt_text = ""
    for m in msgs_in:
        if m.get("role") == "assistant":
            gt_text = (m.get("content") or "").strip()
            break

    result: Dict[str, Any] = {
        "audio_path": audio_path,
        "ground_truth": gt_text,
        "hyp_answer": "",
        "num_searches": 0,
        "num_turns": 0,
        "turns": [],
        "messages_final": None,
        "error": None,
        "finish_reason": None,
        "raw_sample": {
            "speech_length": sample.get("speech_length"),
            "text_length": sample.get("text_length"),
            "setName": next((m.get("setName") for m in msgs_in if m.get("setName")), None),
        },
    }

    if not audio_path:
        result["error"] = "audio path not found in sample"
        return result
    if not os.path.exists(audio_path):
        result["error"] = f"audio file missing: {audio_path}"
        return result

    try:
        out = call_swift_infer_once(
            session, infer_url, system_prompt, user_prompt, audio_path, tools,
            temperature=temperature, top_p=top_p, top_k=top_k,
            max_tokens=max_tokens, timeout=request_timeout,
        )
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"
        return result

    response = out.get("response") or {}
    choices = response.get("choices") or []
    if not choices:
        result["error"] = f"missing choices in response: {str(out)[:300]}"
        return result
    choice = choices[0]
    final_assistant = (choice.get("message") or {}).get("content") or ""
    result["finish_reason"] = choice.get("finish_reason")

    # The server returns the FULL multi-turn trajectory in `messages`. Each
    # assistant turn is one entry; tool turns carry the search responses.
    messages_final = out.get("messages") or []
    result["messages_final"] = messages_final

    rollout_infos = out.get("rollout_infos") or {}
    # Prefer scheduler's own counts (authoritative) — fall back to inferring
    # from messages_final if missing.
    num_searches = rollout_infos.get("num_searches")
    if num_searches is None:
        num_searches = sum(1 for m in messages_final if m.get("role") == "tool")
    num_turns = rollout_infos.get("num_turns")
    if num_turns is None:
        num_turns = sum(1 for m in messages_final if m.get("role") == "assistant")

    result["num_searches"] = int(num_searches)
    result["num_turns"] = int(num_turns)

    # Reconstruct per-turn records (assistant content + corresponding tool
    # response if any) so the downstream analysis scripts have the same
    # shape as in the client-side multi-turn variant.
    turns: List[Dict[str, Any]] = []
    cur_idx = 0  # turn id (0-based) for assistant turns
    pending_assistant: Optional[Dict[str, Any]] = None
    for m in messages_final:
        role = m.get("role")
        if role == "assistant":
            if pending_assistant is not None:
                turns.append(pending_assistant)
            pending_assistant = {
                "turn": cur_idx,
                "completion": m.get("content") or "",
                "finish_reason": None,  # not per-turn in server mode
                "usage": None,
            }
            cur_idx += 1
        elif role == "tool" and pending_assistant is not None:
            pending_assistant["tool_response"] = m.get("content") or ""
    if pending_assistant is not None:
        turns.append(pending_assistant)
    # Annotate the final turn's finish_reason from the response choice.
    if turns:
        turns[-1]["finish_reason"] = result["finish_reason"]
        turns[-1]["usage"] = response.get("usage")
    # Search queries the scheduler captured (only the LATEST set; useful as
    # a sanity check, not authoritative across turns).
    if "search_queries" in rollout_infos and turns:
        turns[-1]["search_queries"] = rollout_infos.get("search_queries")
        turns[-1]["num_parallel_queries"] = rollout_infos.get("num_parallel_queries")
    result["turns"] = turns

    # The "final" hyp comes from the LAST assistant content. Fall back to
    # response.choices[0].message.content (which the swanlab monkey-patch
    # may have rewritten to include the trajectory marker — strip it just
    # in case before extracting answer).
    last_assistant_content = ""
    for m in reversed(messages_final):
        if m.get("role") == "assistant":
            last_assistant_content = m.get("content") or ""
            break
    if not last_assistant_content:
        last_assistant_content = final_assistant
    # Belt-and-suspenders: strip any trailing trajectory marker before regex.
    marker = "\n\n<!-- [trajectory] -->\n"
    idx = last_assistant_content.find(marker)
    if idx >= 0:
        last_assistant_content = last_assistant_content[:idx].rstrip()
    result["hyp_answer"] = extract_answer(last_assistant_content)
    result["produced_answer"] = bool(result["hyp_answer"])
    return result


# ---------------------------------------------------------------------------
# Driver — async dispatch over a thread pool (requests is sync)
# ---------------------------------------------------------------------------
async def amain(args):
    in_path = Path(args.input).expanduser().resolve()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "results.jsonl"

    if not args.system_prompt_file or not Path(args.system_prompt_file).is_file():
        raise ValueError('An existing --system-prompt-file is required')
    system_prompt = Path(args.system_prompt_file).read_text(encoding="utf-8")
    user_prompt = args.user_prompt or DEFAULT_USER_PROMPT
    if args.tools_file and os.path.exists(args.tools_file):
        with open(args.tools_file, "r", encoding="utf-8") as tf:
            tools = json.load(tf)
    else:
        raise ValueError('An existing --tools-file is required; no implicit tool schema fallback')

    samples: List[Dict[str, Any]] = []
    with in_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            samples.append(json.loads(line))
    if args.limit > 0:
        samples = samples[: args.limit]

    done_indexes = set()
    if args.resume and out_path.exists():
        with out_path.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    j = json.loads(line)
                    if "index" in j and not j.get("error"):
                        done_indexes.add(j["index"])
                except Exception:
                    continue
        print(f"[infer-server] resume: {len(done_indexes)} already done")

    pending = [(i, s) for i, s in enumerate(samples) if i not in done_indexes]
    print(f"[infer-server] total={len(samples)} pending={len(pending)} "
          f"concurrency={args.concurrency} endpoint={args.base_url.rstrip('/')}/infer/")
    tool_names = [t.get("function", {}).get("name", "?") for t in tools]
    print(f"[infer-server] system_prompt_file={args.system_prompt_file or '(default)'}, "
          f"tools={tool_names}, MULTI-TURN HANDLED SERVER-SIDE")

    infer_url = args.base_url.rstrip("/") + "/infer/"

    sessions: Dict[int, requests.Session] = {}
    def get_session() -> requests.Session:
        import threading
        tid = threading.get_ident()
        if tid not in sessions:
            sessions[tid] = requests.Session()
        return sessions[tid]

    sem = asyncio.Semaphore(args.concurrency)
    lock = asyncio.Lock()
    progress = {"done": 0, "with_search": 0, "with_answer": 0, "errors": 0}
    total = len(pending)

    out_fp = out_path.open("a", encoding="utf-8")

    async def process(idx: int, sample: Dict[str, Any]):
        async with sem:
            t0 = time.time()
            try:
                rec = await asyncio.to_thread(
                    run_one, get_session(), infer_url, sample,
                    system_prompt=system_prompt, user_prompt=user_prompt, tools=tools,
                    max_tokens=args.max_tokens, temperature=args.temperature,
                    top_p=args.top_p, top_k=args.top_k,
                    request_timeout=args.request_timeout,
                    audio_base_dir=in_path.parent,
                )
            except Exception as e:
                rec = {"error": f"task: {type(e).__name__}: {e}",
                       "audio_path": None, "ground_truth": "", "hyp_answer": ""}
            rec["index"] = idx
            rec["latency_s"] = round(time.time() - t0, 3)
            async with lock:
                out_fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out_fp.flush()
                progress["done"] += 1
                if rec.get("num_searches", 0) > 0:
                    progress["with_search"] += 1
                if rec.get("hyp_answer"):
                    progress["with_answer"] += 1
                if rec.get("error"):
                    progress["errors"] += 1
                if progress["done"] % 10 == 0 or progress["done"] == total:
                    print(f"[infer-server] {progress['done']}/{total} "
                          f"(idx={idx}, n_search={rec.get('num_searches', 0)}, "
                          f"answer={'Y' if rec.get('hyp_answer') else 'N'}, "
                          f"used_search={progress['with_search']}, "
                          f"with_answer={progress['with_answer']}, "
                          f"errors={progress['errors']})", flush=True)

    tasks = [asyncio.create_task(process(i, s)) for i, s in pending]
    try:
        await asyncio.gather(*tasks)
    finally:
        out_fp.close()
        for s in sessions.values():
            try:
                s.close()
            except Exception:
                pass

    print(f"[infer-server] done. results written to {out_path}")


def main():
    ap = argparse.ArgumentParser(
        description="Agentic ASR refiner v145: SERVER-MODE client for swift-rollout /infer/")
    ap.add_argument("--input", required=True, help="input jsonl (each line: messages + speech tag)")
    ap.add_argument("--output-dir", required=True, help="dir to write results.jsonl")
    ap.add_argument("--model", default="", help="(ignored)")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--concurrency", type=int, default=8)
    # In server mode the client doesn't enforce these caps — they live on
    # the rollout server (--max_turns, SERPER_MAX_CALLS). Kept here so the
    # run script and the client-mode script have the same interface.
    ap.add_argument("--max-search-calls", type=int, default=3,
                    help="(server-side; only logged here)")
    ap.add_argument("--max-turns", type=int, default=4,
                    help="(server-side; only logged here)")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=-1)
    ap.add_argument("--audio-mode", default="ignored")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--request-timeout", type=float, default=900.0,
                    help="full-rollout timeout — must be > sum of all turn-time + searches")
    ap.add_argument("--system-prompt-file", default="")
    ap.add_argument("--user-prompt", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--tools-file", default="",
                    help="JSON file with tool schemas (list of dicts); overrides DEFAULT_SEARCH_TOOL")
    args = ap.parse_args()

    if args.base_url.rstrip("/").endswith("/v1"):
        args.base_url = args.base_url.rstrip("/")[: -len("/v1")]

    asyncio.run(amain(args))


if __name__ == "__main__":
    main()
