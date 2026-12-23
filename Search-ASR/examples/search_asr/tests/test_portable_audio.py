"""Offline packaging checks: relative paths and no reference in model input."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

MODULE_PATH = Path(__file__).resolve().parents[1] / 'infer.py'
spec = importlib.util.spec_from_file_location('search_asr_release_client', MODULE_PATH)
client = importlib.util.module_from_spec(spec)
spec.loader.exec_module(client)


class TestPortableAudio(unittest.TestCase):
    def test_dataset_relative_audio(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            text = 'Speech transcription:<|startofspeech|>!zh/audio/example.wav<|endofspeech|>'
            self.assertEqual(client.extract_audio_path(text, base), str(base / 'zh/audio/example.wav'))

    def test_absolute_audio_unchanged(self):
        text = 'Speech transcription:<|startofspeech|>!/tmp/example.wav<|endofspeech|>'
        self.assertEqual(client.extract_audio_path(text, Path('/unused')), '/tmp/example.wav')

    def test_cloud_path_is_not_silently_rewritten(self):
        with self.assertRaises(ValueError):
            client.extract_audio_path('<|startofspeech|>!oss://private/example.wav<|endofspeech|>', Path('/tmp'))

    def test_reference_not_passed_to_model(self):
        with tempfile.TemporaryDirectory() as d:
            audio = Path(d) / 'example.wav'
            audio.touch()
            sample = {'messages': [
                {'role': 'user', 'content': 'Speech transcription:<|startofspeech|>!example.wav<|endofspeech|>'},
                {'role': 'assistant', 'content': 'PRIVATE_GOLD_SENTINEL'},
            ]}
            with patch.object(client, 'call_swift_infer_once', side_effect=RuntimeError('intentional offline stop')) as call:
                result = client.run_one(None, 'http://unused/infer/', sample,
                    system_prompt='ASR instruction', user_prompt=client.DEFAULT_USER_PROMPT,
                    tools=[], max_tokens=4096, temperature=0, top_p=1, top_k=-1,
                    request_timeout=900, audio_base_dir=Path(d))
            self.assertEqual(call.call_args.args[4], str(audio))
            self.assertNotIn('PRIVATE_GOLD_SENTINEL', str(call.call_args))
            self.assertEqual(result['ground_truth'], 'PRIVATE_GOLD_SENTINEL')


if __name__ == '__main__':
    unittest.main()
