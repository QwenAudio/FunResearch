"""Explicit web-only mode: no RAG tool is advertised or executed."""
import importlib.util
from pathlib import Path
spec=importlib.util.spec_from_file_location('search_asr_scheduler',Path(__file__).with_name('search_scheduler.py'))
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
class WebOnly(mod.SerperASRTranscriptScheduler2Tool):
    def _init_rag(self):
        self.max_rag_calls=0
        self._rag_cache=None
        self._rag_daemon_ok=False
    def _rag_search(self,query):
        raise RuntimeError('RAG is disabled; this server only accepts web_search')
mod.multi_turns['search_asr_web_only']=WebOnly
