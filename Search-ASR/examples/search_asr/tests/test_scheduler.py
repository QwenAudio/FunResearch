"""Offline contract tests. No GPU, network, weights, or API credentials used."""
import importlib.util, json, sys, types, unittest
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
class Base:
    def check_finished(self,req,choice,turn):return turn>=7

def module(filename='search_scheduler.py'):
    multi=types.ModuleType('swift.rollout.multi_turn');multi.MultiTurnScheduler=Base;multi.multi_turns={}
    utils=types.ModuleType('swift.utils')
    import logging
    utils.get_logger=lambda:logging.getLogger('test')
    with patch.dict(sys.modules,{'swift':types.ModuleType('swift'),'swift.rollout':types.ModuleType('swift.rollout'),'swift.rollout.multi_turn':multi,'swift.utils':utils}):
        s=importlib.util.spec_from_file_location('test_search',ROOT/'plugins'/filename)
        m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

class TestScheduler(unittest.TestCase):
    def setUp(self):
        self.mod=module();self.obj=self.mod.SerperASRTranscriptScheduler2Tool.__new__(self.mod.SerperASRTranscriptScheduler2Tool)
        self.obj.max_search_calls=3;self.obj.max_rag_calls=3
    def test_parse_two_tools(self):
        text='<think>private draft</think><tool_call>{"name":"rag_search","arguments":{"query":"Foo"}}</tool_call><tool_call>{"name":"web_search","arguments":{"query":"Foo company"}}</tool_call>'
        self.assertEqual(self.obj._extract_all_tool_calls(text),[('rag_search','Foo'),('web_search','Foo company')])
    def test_think_is_not_executed(self):
        self.assertEqual(self.obj._extract_all_tool_calls('<think><tool_call>{"query":"fake"}</tool_call></think>'),[])
    def test_transcript(self):
        self.assertTrue(self.obj._has_answer('<think>x</think><transcript>Hello.</transcript>'))
        self.assertFalse(self.obj._has_answer('<think><transcript>fake</transcript></think>'))
    def test_actual_tool_messages(self):
        self.obj._rag_search=lambda q:'Foo|Fou';self.obj._serper_search=lambda q:'[1] Foo company'
        text='<tool_call>{"name":"rag_search","arguments":{"query":"Foo"}}</tool_call><tool_call>{"name":"web_search","arguments":{"query":"Foo"}}</tool_call>'
        req=types.SimpleNamespace(messages=[]);choice=types.SimpleNamespace(message=types.SimpleNamespace(content=text),token_ids=None)
        self.obj.step(req,choice,1)
        self.assertEqual([m['tool_name'] for m in req.messages],['rag_search','web_search'])
        self.assertTrue(all(m['role']=='tool' for m in req.messages))
    def test_independent_budget(self):
        self.obj._serper_search=lambda q:self.fail('Web budget exhausted')
        req=types.SimpleNamespace(messages=[{'role':'tool','content':'x','tool_name':'web_search'}]*3)
        choice=types.SimpleNamespace(message=types.SimpleNamespace(content='<tool_call>{"name":"web_search","arguments":{"query":"Foo"}}</tool_call>'),token_ids=[])
        self.obj.step(req,choice,1);self.assertEqual(len(req.messages),3)
    def test_no_default_secret(self):
        self.assertEqual(self.obj.DEFAULT_API_KEY,'')
    def test_web_schema(self):
        schema=json.loads((ROOT/'configs/tools_web_only.json').read_text())
        self.assertEqual([x['function']['name'] for x in schema],['web_search'])
    def test_historical_web_mode_advertises_both_but_returns_empty_rag(self):
        schema=json.loads((ROOT/'configs/tools.json').read_text())
        self.assertEqual([x['function']['name'] for x in schema],['web_search','rag_search'])
        legacy=module('legacy_empty_rag.py')
        obj=legacy.LegacyEmptyRag.__new__(legacy.LegacyEmptyRag)
        obj._init_rag()
        self.assertEqual(obj.max_rag_calls,3)
        self.assertEqual(obj._rag_search('Claude'),'[no rag results]')
        self.assertIs(legacy.mod.multi_turns['search_asr_legacy_empty_rag'],legacy.LegacyEmptyRag)
        self.assertIs(legacy.mod.multi_turns['serper_asr_2tool_nativethink_scheduler'],legacy.mod.SerperASRTranscriptScheduler2Tool)
        self.assertTrue(obj._has_answer('<think>x</think><transcript>Hello.</transcript>'))
    def test_original_alias_stops_on_transcript_even_with_trailing_tool_call(self):
        scheduler=self.mod.multi_turns['serper_asr_2tool_nativethink_scheduler']
        obj=scheduler.__new__(scheduler)
        obj.max_search_calls=3;obj.max_rag_calls=3
        text='<think>done</think><transcript>Hello.</transcript><tool_call>{"name":"web_search","arguments":{"query":"unused"}}</tool_call>'
        req=types.SimpleNamespace(messages=[{'role':'assistant','content':text}])
        choice=types.SimpleNamespace(message=types.SimpleNamespace(content=text))
        self.assertTrue(obj.check_finished(req,choice,1))

if __name__=='__main__':unittest.main()
