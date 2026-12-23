#!/usr/bin/env python3
import argparse
import asyncio
import json
import os
import time
from collections import Counter
from pathlib import Path

from openai import AsyncOpenAI

VALID_SCORES = {0.0, 0.5, 1.0}
EXPECTED_ROWS = {"zh": 395, "en": 498}


def load_jsonl(path):
    rows = []
    with Path(path).open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except Exception as exc:
                    raise RuntimeError(f"{path}:{lineno}: {exc}") from exc
    return rows


def parse_result(text):
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("response contains no JSON object")
    result = json.loads(text[start:end + 1])
    score = result.get("score")
    if not isinstance(score, (int, float)) or float(score) not in VALID_SCORES:
        raise ValueError(f"invalid score: {score!r}")
    result["score"] = float(score)
    return result


def validate_inputs(eval_root, manifest):
    total = 0
    loaded = {}
    for model in manifest:
        for lang in ("zh", "en"):
            path = eval_root / model[lang]
            if not path.is_file():
                raise FileNotFoundError(path)
            rows = load_jsonl(path)
            if len(rows) != EXPECTED_ROWS[lang]:
                raise RuntimeError(
                    f"{model['id']}/{lang}: expected {EXPECTED_ROWS[lang]}, got {len(rows)}"
                )
            indices = [row.get("index") for row in rows]
            if len(set(indices)) != len(rows):
                raise RuntimeError(f"{model['id']}/{lang}: duplicate index")
            for i, row in enumerate(rows):
                if "ground_truth" not in row or "hyp_answer" not in row:
                    raise RuntimeError(
                        f"{model['id']}/{lang}/row{i}: missing ground_truth or hyp_answer"
                    )
            loaded[(model["id"], lang)] = (path, rows)
            total += len(rows)
    return loaded, total


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-root", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--model", default="qwen3.6-plus")
    parser.add_argument("--concurrency", type=int, default=128)
    parser.add_argument("--retries", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    api_key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("DASHSCOPE_API_KEY is not configured")

    eval_root = Path(args.eval_root)
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    template = Path(args.prompt).read_text(encoding="utf-8")
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    loaded, total = validate_inputs(eval_root, manifest)
    print(f"[validate] models={len(manifest)} inputs={len(loaded)} rows={total}", flush=True)

    client = AsyncOpenAI(
        api_key=api_key,
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        timeout=args.timeout,
    )
    sem = asyncio.Semaphore(args.concurrency)
    locks = {}
    handles = {}
    pending = []

    for model in manifest:
        for lang in ("zh", "en"):
            key = (model["id"], lang)
            _, rows = loaded[key]
            out_dir = output_root / model["id"] / lang
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / "judge.jsonl"
            done = set()
            if args.resume and out_path.exists():
                for row in load_jsonl(out_path):
                    judge = row.get("llm_judge_score") or {}
                    if not judge.get("error") and judge.get("score") in VALID_SCORES:
                        done.add(row.get("index"))
            locks[key] = asyncio.Lock()
            handles[key] = out_path.open(
                "a" if args.resume and out_path.exists() else "w", encoding="utf-8"
            )
            for row in rows:
                if row.get("index") not in done:
                    pending.append((model, lang, row))

    print(
        f"[judge] model={args.model} concurrency={args.concurrency} "
        f"pending={len(pending)}/{total}",
        flush=True,
    )
    progress = {"done": 0, "ok": 0, "error": 0}
    progress_lock = asyncio.Lock()
    started = time.time()

    async def call_one(model, lang, row):
        reference = str(row.get("ground_truth") or "").strip()
        hypothesis = str(row.get("hyp_answer") or "").strip()
        prompt = template.replace("{reference}", reference).replace(
            "{hypothesis}", hypothesis
        )
        last_error = None
        result = None
        raw_text = ""
        async with sem:
            for attempt in range(1, args.retries + 1):
                try:
                    response = await client.chat.completions.create(
                        model=args.model,
                        messages=[{"role": "user", "content": prompt}],
                        temperature=0,
                        max_tokens=256,
                        extra_body={"enable_thinking": False},
                    )
                    raw_text = response.choices[0].message.content or ""
                    result = parse_result(raw_text)
                    result["source"] = args.model
                    result["attempts"] = attempt
                    break
                except Exception as exc:
                    last_error = f"{type(exc).__name__}: {exc}"
                    if attempt < args.retries:
                        await asyncio.sleep(min(0.5 * (2 ** (attempt - 1)), 8))
        if result is None:
            result = {
                "error": last_error or "unknown error",
                "source": args.model,
                "raw_text": raw_text,
                "attempts": args.retries,
            }
        output = {
            "model_id": model["id"],
            "model_name": model["name"],
            "lang": lang,
            "index": row.get("index"),
            "sentence_id": row.get("sentence_id"),
            "keyword": row.get("keyword"),
            "ground_truth": reference,
            "hyp_answer": hypothesis,
            "llm_judge_score": result,
        }
        key = (model["id"], lang)
        async with locks[key]:
            handles[key].write(json.dumps(output, ensure_ascii=False) + "\n")
            handles[key].flush()
        async with progress_lock:
            progress["done"] += 1
            progress["ok" if not result.get("error") else "error"] += 1
            if progress["done"] % 200 == 0 or progress["done"] == len(pending):
                elapsed = time.time() - started
                rate = progress["done"] / elapsed if elapsed else 0
                print(
                    f"[progress] {progress['done']}/{len(pending)} "
                    f"ok={progress['ok']} error={progress['error']} "
                    f"rate={rate:.2f}/s",
                    flush=True,
                )

    await asyncio.gather(*(call_one(*item) for item in pending))
    for handle in handles.values():
        handle.close()

    all_summaries = []
    for model in manifest:
        for lang in ("zh", "en"):
            out_dir = output_root / model["id"] / lang
            rows = load_jsonl(out_dir / "judge.jsonl")
            by_index = {}
            for row in rows:
                judge = row.get("llm_judge_score") or {}
                if not judge.get("error") and judge.get("score") in VALID_SCORES:
                    by_index[row.get("index")] = row
            valid = list(by_index.values())
            scores = [row["llm_judge_score"]["score"] for row in valid]
            summary = {
                "model_id": model["id"],
                "model_name": model["name"],
                "lang": lang,
                "n_expected": EXPECTED_ROWS[lang],
                "n_valid": len(valid),
                "n_invalid": EXPECTED_ROWS[lang] - len(valid),
                "mean_llm_judge_score": sum(scores) / len(scores) if scores else None,
                "score_distribution": dict(Counter(str(score) for score in scores)),
                "judge_model": args.model,
                "prompt": str(Path(args.prompt)),
                "input": str(loaded[(model["id"], lang)][0]),
            }
            (out_dir / "summary.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            all_summaries.append(summary)
    (output_root / "all_summaries.json").write_text(
        json.dumps(all_summaries, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[done] summaries={len(all_summaries)} output={output_root}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
