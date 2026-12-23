#!/usr/bin/env python3
"""Compute ASR metrics after official WeTextProcessing ITN."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import unicodedata
from pathlib import Path

from itn.chinese.inverse_normalizer import InverseNormalizer as ZhInverseNormalizer
from itn.english.inverse_normalizer import InverseNormalizer as EnInverseNormalizer


def remove_space_and_punctuation(text: str) -> str:
    return "".join(
        char
        for char in text
        if not char.isspace() and not unicodedata.category(char).startswith("P")
    )


def normalized(text: str, normalizer, *, casefold: bool) -> tuple[str, str, str]:
    source_text = str(text or "")
    error = ""
    try:
        itn_text = normalizer.normalize(source_text) if source_text else ""
    except Exception as exc:
        # Official grammars can have no valid path for some OOV/punctuation
        # combinations. Preserve the original text and make every fallback
        # auditable instead of dropping the sample.
        itn_text = source_text
        error = f"{type(exc).__name__}: {exc}"
    value = unicodedata.normalize("NFKC", itn_text)
    if casefold:
        value = value.casefold()
    return itn_text, remove_space_and_punctuation(value), error


def edit_distance(left: str, right: str) -> int:
    previous = list(range(len(right) + 1))
    for i, left_char in enumerate(left, 1):
        current = [i]
        for j, right_char in enumerate(right, 1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[j] + 1,
                    previous[j - 1] + (left_char != right_char),
                )
            )
        previous = current
    return previous[-1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--lang", required=True, choices=("zh", "en"))
    parser.add_argument("--cache-root", required=True)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--perline", required=True)
    args = parser.parse_args()

    cache_dir = Path(args.cache_root) / args.lang
    cache_dir.mkdir(parents=True, exist_ok=True)
    if args.lang == "zh":
        normalizer = ZhInverseNormalizer(
            cache_dir=str(cache_dir),
            enable_0_to_9=False,
        )
    else:
        normalizer = EnInverseNormalizer(cache_dir=str(cache_dir))

    rows = [
        json.loads(line)
        for line in Path(args.input).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    dataset = [
        json.loads(line)
        for line in Path(args.dataset).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    totals = {
        "scored": 0,
        "failed": 0,
        "cer_edits": 0,
        "cer_ref": 0,
        "exact": 0,
        "strict_entity": 0,
        "entity_total": 0,
        "itn_fallback_reference": 0,
        "itn_fallback_hypothesis": 0,
        "itn_fallback_keyword": 0,
    }
    details = []

    for row in rows:
        if row.get("error") or not row.get("produced_answer"):
            totals["failed"] += 1
            continue
        index = row.get("index")
        keyword = row.get("keyword", "")
        if not keyword and isinstance(index, int) and 0 <= index < len(dataset):
            keyword = dataset[index].get("keyword", "")
        reference = row.get("ground_truth", "")
        hypothesis = row.get("hyp_answer", "")
        ref_itn, ref_norm, ref_itn_error = normalized(reference, normalizer, casefold=True)
        hyp_itn, hyp_norm, hyp_itn_error = normalized(hypothesis, normalizer, casefold=True)
        totals["itn_fallback_reference"] += int(bool(ref_itn_error))
        totals["itn_fallback_hypothesis"] += int(bool(hyp_itn_error))
        edits = edit_distance(ref_norm, hyp_norm)

        strict = False
        keyword_itn = ""
        keyword_norm = ""
        keyword_itn_error = ""
        if keyword:
            keyword_itn, keyword_norm, keyword_itn_error = normalized(
                keyword, normalizer, casefold=False
            )
            totals["itn_fallback_keyword"] += int(bool(keyword_itn_error))
            # Strict means exact substring matching, not case-sensitive matching.
            strict = keyword_norm.casefold() in hyp_norm
            totals["entity_total"] += 1
            totals["strict_entity"] += int(strict)

        totals["scored"] += 1
        totals["cer_edits"] += edits
        totals["cer_ref"] += len(ref_norm)
        totals["exact"] += int(edits == 0)
        details.append(
            {
                **row,
                "reference_official_wetext_itn": ref_itn,
                "hypothesis_official_wetext_itn": hyp_itn,
                "keyword_official_wetext_itn": keyword_itn,
                "reference_official_wetext_normalized": ref_norm,
                "hypothesis_official_wetext_normalized": hyp_norm,
                "keyword_official_wetext_normalized": keyword_norm,
                "reference_official_wetext_error": ref_itn_error,
                "hypothesis_official_wetext_error": hyp_itn_error,
                "keyword_official_wetext_error": keyword_itn_error,
                "cer_official_wetext": edits / len(ref_norm) if ref_norm else float(bool(hyp_norm)),
                "strict_entity_correct_official_wetext": strict,
            }
        )

    rate = lambda numerator, denominator: numerator / denominator if denominator else 0.0
    summary = {
        "input": args.input,
        "dataset": args.dataset,
        "lang": args.lang,
        "n_rows": len(rows),
        "n_scored": totals["scored"],
        "n_failed": totals["failed"],
        "failure_rate": rate(totals["failed"], len(rows)),
        "cer": rate(totals["cer_edits"], totals["cer_ref"]),
        "exact_match_rate": rate(totals["exact"], totals["scored"]),
        "entity_strict_recall": rate(totals["strict_entity"], totals["entity_total"]),
        "entity_total": totals["entity_total"],
        "itn_fallback_counts": {
            "reference": totals["itn_fallback_reference"],
            "hypothesis": totals["itn_fallback_hypothesis"],
            "keyword": totals["itn_fallback_keyword"],
        },
        "normalization": "official WeTextProcessing language-specific ITN + NFKC + remove whitespace/punctuation; CER and strict recall casefolded",
        "entity_recall_definition": {
            "strict": "official-WeText-normalized case-insensitive exact substring; no fuzzy spelling or semantic matching",
        },
        "wetext": {
            "package": "WeTextProcessing",
            "version": importlib.metadata.version("WeTextProcessing"),
            "repository_commit": "039007e6b819bd40c4c4a0644f3939da1da47e44",
            "operator": "itn",
            "language": args.lang,
            "enable_0_to_9": False if args.lang == "zh" else None,
            "cache_dir": str(cache_dir),
        },
    }

    summary_path = Path(args.summary)
    perline_path = Path(args.perline)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    perline_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    with perline_path.open("w", encoding="utf-8") as output:
        for detail in details:
            output.write(json.dumps(detail, ensure_ascii=False) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
