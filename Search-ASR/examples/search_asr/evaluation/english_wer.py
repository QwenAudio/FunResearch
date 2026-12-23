"""Corpus English WER on the official WeText per-line output."""
import argparse
import json
import unicodedata
from pathlib import Path

def words(s):
 s=unicodedata.normalize('NFKC',s).casefold().replace('’',"'").replace('‘',"'")
 out=[]
 for i,c in enumerate(s):
  if unicodedata.category(c).startswith('P'):
   if c=='.' and 0<i<len(s)-1 and s[i-1].isdigit() and s[i+1].isdigit():out.append(c)
   elif c=="'" and 0<i<len(s)-1 and s[i-1].isalnum() and s[i+1].isalnum():out.append(c)
   else:out.append(' ')
  else:out.append(c)
 return ''.join(out).split()

def align(a,b):
 # tuple = total edits, substitutions, deletions, insertions.
 prev=[(j,0,0,j) for j in range(len(b)+1)]
 for i,x in enumerate(a,1):
  cur=[(i,0,i,0)]
  for j,y in enumerate(b,1):
   if x==y:cur.append(prev[j-1]);continue
   v=prev[j-1];sub=(v[0]+1,v[1]+1,v[2],v[3])
   v=prev[j];delete=(v[0]+1,v[1],v[2]+1,v[3])
   v=cur[j-1];insert=(v[0]+1,v[1],v[2],v[3]+1)
   cur.append(min([sub,delete,insert],key=lambda v:v[0]))
  prev=cur
 return prev[-1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("perline", type=Path)
    p.add_argument("--expected", type=int, default=498)
    args = p.parse_args()
    rows = [json.loads(line) for line in args.perline.read_text().splitlines() if line.strip()]
    if len(rows) != args.expected or len({Path(r["audio_path"]).stem for r in rows}) != args.expected:
        p.error("Missing or duplicate benchmark rows")
    counts = [0] * 4
    n = 0
    for r in rows:
        if r.get("error") or not r.get("produced_answer", True):
            p.error("Incomplete inference; refusing to report a partial paper WER")
        a = words(r["reference_official_wetext_itn"])
        b = words(r["hypothesis_official_wetext_itn"])
        if not a:
            p.error("Empty reference")
        counts = [x+y for x,y in zip(counts,align(a,b))]
        n += len(a)
    print(json.dumps(dict(n=len(rows), reference_words=n, word_edits=counts[0], S=counts[1], D=counts[2], I=counts[3], wer_percent=100*counts[0]/n)))

if __name__ == "__main__":
    main()
