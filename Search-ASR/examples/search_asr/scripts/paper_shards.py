"""Prepare/merge alternating paper benchmark shards. No internal path dependencies."""
import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

def write(path, data):
    with path.open("x", encoding="utf-8") as out:
        for row in data:
            print(json.dumps(row, ensure_ascii=False), file=out)

def run(mode, work):
    for lang,n in (("zh",395),("en",498)):
        source = ROOT / "runtime/benchmarks" / (lang+".jsonl")
        data = rows(source)
        if len(data)!=n:
            raise ValueError(f"{lang}: expected {n} references")
        merged = []
        for k in range(2):
            folder = work / f"{lang}_{k}"
            if mode=="prepare":
                folder.mkdir(parents=True, exist_ok=False)
                shard = data[k::2]
                for row in shard:
                    msg = next(m for m in row["messages"] if m["role"]=="user")
                    match = re.search(r"<\|startofspeech\|>!(.*?)<\|endofspeech\|>",msg["content"])
                    if not match: raise ValueError("Missing benchmark audio")
                    audio = (source.parent / match[1]).resolve(strict=True)
                    msg["content"] = msg["content"][:match.start(1)] + str(audio) + msg["content"][match.end(1):]
                write(folder/"input.jsonl",shard)
            else:
                pred = rows(folder/"infer/results.jsonl")
                if sorted(r["index"] for r in pred)!=list(range(len(data[k::2]))):
                    raise ValueError(f"{lang}_{k}: missing or duplicate rows")
                for r in pred:
                    i=2*r["index"]+k
                    ref=data[i]
                    if r["ground_truth"]!=next(m["content"] for m in ref["messages"] if m["role"]=="assistant").strip():
                        raise ValueError(f"{lang}/{i}: reference mismatch")
                    merged.append(dict(r,shard_index=r["index"],index=i,keyword=ref["keyword"],sentence_id=ref["sentence_id"]))
        if mode=="merge":
            write(work/(lang+".jsonl"),sorted(merged,key=lambda x:x["index"]))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["prepare","merge"])
    p.add_argument("work",type=Path)
    a=p.parse_args()
    run(a.mode,a.work)
