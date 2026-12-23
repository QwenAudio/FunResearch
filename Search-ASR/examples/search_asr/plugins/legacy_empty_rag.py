"""Historical Web-only evaluation: advertise both tools, return empty RAG evidence."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    'search_asr_scheduler', Path(__file__).with_name('search_scheduler.py')
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


class LegacyEmptyRag(mod.SerperASRTranscriptScheduler2Tool):
    def _init_rag(self):
        self.max_rag_calls = int(mod.os.environ.get('RAG_MAX_CALLS', '3'))
        self._rag_cache = None
        self._rag_daemon_ok = False

    def _rag_search(self, query):
        return '[no rag results]'


mod.multi_turns['search_asr_legacy_empty_rag'] = LegacyEmptyRag
