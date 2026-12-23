"""Score full Search-ASR paper predictions. No credentials are stored in reports."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

def rows(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]

def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("zh", "en", "output"):
        p.add_argument("--"+name, required=True, type=Path)
    p.add_argument("--itn-python", required=True)
    p.add_argument("--judge-python", default=sys.executable)
    p.add_argument("--concurrency", type=int, default=16)
    args = p.parse_args()
    if not os.environ.get("DASHSCOPE_API_KEY"):
        p.error("Set DASHSCOPE_API_KEY for the paper Judge")
    out = args.output.resolve()
    paths = {lang: getattr(args,lang).resolve() for lang in ("zh","en")}
    for lang,n in (("zh",395),("en",498)):
        refs = rows(ROOT/"runtime"/"benchmarks"/(lang+".jsonl"))
        pred = rows(paths[lang])
        if len(refs)!=n or len(pred)!=n or {r["index"] for r in pred}!=set(range(n)):
            raise ValueError(f"{lang}: expected {n} unique indexed predictions")
        for r in pred:
            ref = refs[r["index"]]
            text = next(m["content"] for m in ref["messages"] if m["role"]=="assistant")
            if r.get("ground_truth")!=text.strip() or (r.get("keyword") and r["keyword"]!=ref["keyword"]):
                raise ValueError(f"{lang}/{r['index']}: benchmark mismatch")
            if r.get("error") or not r.get("produced_answer") or not r.get("hyp_answer","").strip():
                raise ValueError(f"{lang}/{r['index']}: incomplete prediction; not reporting partial scores")
    out.mkdir(parents=True,exist_ok=False)
    manifest = out/"manifest.json"
    manifest.write_text(json.dumps([dict(id="search_asr",name="Search-ASR",**{k:str(v) for k,v in paths.items()})]))
    report = {}
    for lang,path in paths.items():
        summary,perline = out/(lang+"_summary.json"),out/(lang+"_perline.jsonl")
        env = dict(os.environ,PYTHONPATH=str(ROOT/"runtime/vendor/WeTextProcessing"),PYTHONDONTWRITEBYTECODE="1")
        subprocess.run([args.itn_python,"-B",HERE/"compute_metrics_official_wetext.py","--input",path,"--dataset",ROOT/"runtime/benchmarks"/(lang+".jsonl"),"--lang",lang,"--cache-root",out/"fst","--summary",summary,"--perline",perline],check=True,env=env)
        s = json.loads(summary.read_text())
        if s["n_failed"] or s["entity_total"]!=s["n_rows"]:
            raise ValueError("Incomplete metric denominator")
        report[lang] = dict(n=s["n_rows"],entity_recall_percent=100*s["entity_strict_recall"],itn_fallback_counts=s["itn_fallback_counts"])
        if lang=="zh":
            report[lang]["cer_percent"]=100*s["cer"]
        else:
            report[lang].update(json.loads(subprocess.check_output([sys.executable,HERE/"english_wer.py",perline])))
    subprocess.run([args.judge_python,HERE/"run_full_llm_judge_score.py","--eval-root",out,"--manifest",manifest,"--prompt",HERE/"llm_judge_score_prompt_v2.txt","--output-root",out/"judge","--concurrency",str(args.concurrency)],check=True)
    for s in json.loads((out/"judge/all_summaries.json").read_text()):
        if s["n_invalid"]: raise RuntimeError(f"Incomplete Judge results: {s['lang']} has {s['n_invalid']} invalid")
        report[s["lang"]]["judge"]=s["mean_llm_judge_score"]
    (out/"paper_scores.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))

if __name__=="__main__": main()
