"""Explicit resource and real-tool checks. Never logs credentials."""
import argparse, importlib.metadata, json, os, socket
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['web_only','legacy_empty_rag','rag_web'],required=True);a=p.parse_args()
    for package,expected in [('ms-swift','4.1.3+searchasr.1'),('vllm','0.19.1'),('transformers','5.6.2'),('torch','2.10.0')]:
        actual=importlib.metadata.version(package)
        if actual.split('+')[0]!=expected.split('+')[0]:raise SystemExit(f'{package}: expected {expected}, found {actual}')
        print(package,actual)
    model=Path(os.environ['MODEL_PATH'])
    for name in ['config.json','tokenizer_config.json','preprocessor_config.json']:
        if not (model/name).is_file():raise SystemExit(f'Missing model artifact: {name}')
    idx=model/'model.safetensors.index.json'
    if idx.exists():
        missing=[n for n in set(json.loads(idx.read_text())['weight_map'].values()) if not (model/n).is_file()]
        if missing:raise SystemExit(f'Missing model weight shards: {missing}')
    elif not (model/'model.safetensors').is_file():raise SystemExit('Missing safetensors weights')
    key=os.environ.get('SERPER_API_KEY','').strip()
    if not key:raise SystemExit('SERPER_API_KEY is required; no fallback key is bundled')
    import requests
    response=requests.post('https://google.serper.dev/search',headers={'X-API-KEY':key},json={'q':'Qwen3 Omni official','num':5},timeout=30)
    response.raise_for_status()
    if not response.json().get('organic'):raise SystemExit('Serper preflight returned no organic results; inspect before inference')
    print('Real Serper request passed (one billable request).')
    if a.mode=='rag_web':
        host=os.environ.get('RAG_DAEMON_HOST','127.0.0.1');port=int(os.environ.get('RAG_DAEMON_PORT','9527'))
        with socket.create_connection((host,port),timeout=5) as s:
            s.sendall(b'PING\n')
            if s.recv(64).strip()!=b'PONG':raise SystemExit('RAG PING failed')
        q=os.environ.get('RAG_PROBE_QUERY')
        if not q:raise SystemExit('Set RAG_PROBE_QUERY to a known word in your lexicon to verify non-empty retrieval')
        with socket.create_connection((host,port),timeout=10) as s:
            s.sendall((q.replace('\n',' ')+'\n').encode());parts=[]
            while True:
                data=s.recv(4096)
                if not data:break
                parts.append(data)
        if not b''.join(parts).strip():raise SystemExit('RAG probe returned empty results')
        print('Real RAG query passed.')
    import torch
    tp=int(os.environ.get('TP_SIZE','2'))
    if torch.cuda.device_count()<tp:raise SystemExit(f'Need {tp} visible GPUs')
    for i in range(tp):
        free,total=torch.cuda.mem_get_info(i);print(f'GPU {i}: free={free/2**30:.1f} GiB / {total/2**30:.1f} GiB')

if __name__=='__main__':main()
