"""Stream a WAV to Qwen-Audio 3.1 Realtime and record its client-side playback."""

from __future__ import annotations

import argparse
import asyncio
import base64
from collections import Counter
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
import wave

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
from websockets.legacy.client import connect

if __package__:
    from .align import render_combine
else:
    from align import render_combine

MODEL = "qwen-audio-3.1-realtime-plus"
PLAYBACK_POLICY = (
    "FIFO on client capture clock; clear unplayed audio on speech_started or current-response cancellation; "
    "suppress late packets of interrupted responses; completed/audio.done never clear playback."
)


def field(obj: dict, name: str, default=None):
    first, *rest = name.split("_")
    camel = first + "".join(word.capitalize() for word in rest)
    return obj.get(name, obj.get(camel, default))


def prepare_audio(path: Path, rate: int) -> tuple[bytes, dict]:
    samples, source_rate = sf.read(str(path), dtype="float32", always_2d=True)
    if not samples.size or not np.isfinite(samples).all():
        raise ValueError("输入音频为空或包含非有限采样值")
    mono = samples.mean(axis=1)
    if source_rate != rate:
        divisor = math.gcd(source_rate, rate)
        mono = resample_poly(mono, rate // divisor, source_rate // divisor)
    pcm = np.rint(np.clip(mono, -1, 32767 / 32768) * 32768).astype("<i2").tobytes()
    return pcm, {
        "path": str(path), "source_sample_rate": source_rate,
        "source_channels": samples.shape[1], "source_frames": len(samples),
        "source_duration_s": len(samples) / source_rate,
        "sample_rate": rate, "channels": 1, "sample_width_bytes": 2,
        "frames": len(pcm) // 2, "duration_s": len(pcm) / (2 * rate),
    }


def write_wav(path: Path, pcm: bytes, rate: int, channels: int = 1) -> None:
    with wave.open(str(path), "wb") as output:
        output.setnchannels(channels)
        output.setsampwidth(2)
        output.setframerate(rate)
        output.writeframes(pcm)


def compact_event(value, kind=""):
    if isinstance(value, dict):
        kind = value.get("type", kind)
        result = {}
        for key, item in value.items():
            is_audio = key in {"audio", "data"} or (key == "delta" and "audio.delta" in kind)
            if isinstance(item, str) and is_audio:
                result[key + "_base64_chars"] = len(item)
            elif key in {"thoughtSignature", "thought_signature", "client_secret"}:
                result[key] = "[omitted]"
            else:
                result[key] = compact_event(item, kind)
        return result
    if isinstance(value, list):
        return [compact_event(item, kind) for item in value]
    return value


class Recording:
    def __init__(self, directory: Path, key: str, metadata: dict, output_rate: int, input_pcm: bytes = b""):
        self.directory, self.key, self.output_rate = directory, key, output_rate
        self.started = time.monotonic()
        self.events = (directory / "events.jsonl").open("x", encoding="utf-8")
        self.audio = bytearray()
        self.audio_chunks: list[dict] = []
        self.input_pcm = input_pcm
        self.input_chunks: list[dict] = []
        self.playback_resets: list[dict] = []
        self.timeline_sequence = 0
        self.received_s: float | None = None
        self.transcripts: list[dict] = []
        self.counts: Counter = Counter()
        self.metrics = {
            "status": "running", "started_at": datetime.now(timezone.utc).isoformat(),
            "input": metadata, "errors": [], "warnings": [],
            "input_stream_started_s": None, "input_stream_finished_s": None,
            "sent_input_bytes": 0, "sent_input_chunks": 0,
            "sent_silence_bytes": 0, "sent_silence_chunks": 0,
            "first_output_audio_s": None, "first_non_silent_audio_s": None,
            "session_ready": False, "session_finalized": False,
            "max_send_lag_ms": 0.0,
        }

    def elapsed(self):
        return time.monotonic() - self.started

    def redact(self, text: str) -> str:
        return text.replace(self.key, "[REDACTED]") if self.key else text

    def save_json(self, name, value):
        (self.directory / name).write_text(
            self.redact(json.dumps(value, ensure_ascii=False, indent=2)) + "\n", encoding="utf-8")

    def log(self, direction, event, elapsed_s=None, **extra):
        self.counts[direction + ":" + event.get("type", next(iter(event), "empty"))] += 1
        row = {"elapsed_s": self.elapsed() if elapsed_s is None else elapsed_s, "direction": direction,
               "event": compact_event(event), **extra}
        self.events.write(self.redact(json.dumps(row, ensure_ascii=False)) + "\n")
        self.events.flush()

    def receive(self, event, received_s=None):
        self.received_s = self.elapsed() if received_s is None else received_s
        if not isinstance(event, dict):
            raise ValueError("服务端消息不是 JSON 对象")
        self.log("server", event, elapsed_s=self.received_s)
        gateway = field(event, "routify_response")
        if gateway is not None:
            self.metrics["gateway"] = gateway
            if isinstance(gateway, dict) and gateway.get("success") is False:
                raise RuntimeError("Routify 错误: " + self.redact(json.dumps(gateway, ensure_ascii=False)))
        # Metadata can coexist with useful protocol content. Never return early.
        if event.get("type") == "error" or event.get("error") is not None:
            raise RuntimeError("API 错误: " + self.redact(json.dumps(event.get("error", event), ensure_ascii=False)))

    def add_audio(self, encoded: str, rate: int, **extra):
        if rate != self.output_rate:
            raise ValueError(f"回复采样率 {rate} 与已配置的 {self.output_rate} 不符")
        chunk = base64.b64decode(encoded, validate=True)
        if len(chunk) % 2:
            raise ValueError("收到不完整的 PCM16 采样")
        if not chunk:
            return
        now = self.elapsed() if self.received_s is None else self.received_s
        samples = np.frombuffer(chunk, dtype="<i2").astype(np.float64)
        non_silent = bool(np.sqrt(np.mean(samples ** 2)) > 32768 * 10 ** (-50 / 20))
        self.timeline_sequence += 1
        self.audio_chunks.append({"received_s": now, "sequence": self.timeline_sequence,
                                  "start_frame": len(self.audio) // 2,
                                  "frames": len(chunk) // 2, "non_silent": non_silent, **extra})
        self.audio.extend(chunk)
        if self.metrics["first_output_audio_s"] is None:
            self.metrics["first_output_audio_s"] = now
        if non_silent and self.metrics["first_non_silent_audio_s"] is None:
            self.metrics["first_non_silent_audio_s"] = now
            print(f"[{now:.2f}s] 收到非静音回复音频。", flush=True)

    def clear_playback(self, reason: str):
        self.timeline_sequence += 1
        self.playback_resets.append({
            "sequence": self.timeline_sequence, "reason": reason,
            "received_s": self.elapsed() if self.received_s is None else self.received_s,
        })

    def add_text(self, speaker, text, source="speech", segment=None, final=False, **extra):
        if not isinstance(text, str):
            raise ValueError("转写文本不是字符串")
        self.transcripts.append({"speaker": speaker, "text": text, "source": source,
                                 "segment": segment, "final": final, "received_s": self.elapsed(), **extra})

    def text(self, speaker, source="speech"):
        segments = {}
        for index, row in enumerate(self.transcripts):
            if row["speaker"] != speaker or row["source"] != source:
                continue
            identity = row["segment"] if row["segment"] is not None else f"delta_{index}"
            group = segments.setdefault(identity, {"deltas": [], "final": None})
            if row["final"]:
                group["final"] = row["text"]
            else:
                group["deltas"].append(row["text"])
        return "".join(group["final"] if group["final"] is not None else "".join(group["deltas"])
                       for group in segments.values())

    def validate_audio(self):
        if not self.audio:
            raise RuntimeError("未收到回复音频；不能将建连成功视作推理成功")
        if self.metrics["first_non_silent_audio_s"] is None:
            if not self.text("assistant").strip():
                raise RuntimeError("仅收到静音/底噪且无助手转写；未检测到有效回复")
            self.metrics["warnings"].append("有助手转写，但音频 RMS 均低于 -50 dBFS，请试听确认")

    def finish(self):
        observation_end = self.metrics.setdefault("observation_ended_s", self.elapsed())
        self.events.close()
        if self.audio:
            write_wav(self.directory / "response.wav", bytes(self.audio), self.output_rate)
        for speaker, name in (("user", "input_transcript.txt"), ("assistant", "output_transcript.txt")):
            text = self.redact(self.text(speaker))
            (self.directory / name).write_text(text, encoding="utf-8")
            if text:
                print(f"{'用户' if speaker == 'user' else '助手'}: {text}", flush=True)
        model_text = self.text("assistant", "model_text")
        if model_text:
            (self.directory / "model_text.txt").write_text(self.redact(model_text), encoding="utf-8")
        self.save_json("transcript.json", self.transcripts)
        self.save_json("audio_chunks.json", self.audio_chunks)
        self.save_json("input_chunks.json", self.input_chunks)
        combined, alignment = render_combine(
            self.input_pcm, self.metrics["input"].get("sample_rate", self.output_rate),
            bytes(self.audio), self.output_rate, self.audio_chunks, self.playback_resets,
            self.metrics["input_stream_started_s"], self.metrics["sent_input_bytes"] // 2, observation_end,
        )
        alignment["provider_playback_policy"] = self.metrics.get("playback_policy")
        alignment["playback_interruption_mode"] = self.metrics.get("playback_interruption_mode")
        self.save_json("alignment.json", alignment)
        if combined is not None:
            write_wav(self.directory / "combine.wav", combined, self.output_rate, channels=2)
            self.metrics.update(combine_audio_duration_s=alignment["duration_s"],
                                discarded_playback_frames=alignment["discarded_on_interrupt_frames"])
        begin, end = self.metrics["input_stream_started_s"], self.metrics["input_stream_finished_s"]
        overlap = [row for row in self.audio_chunks if begin is not None and end is not None
                   and begin <= row["received_s"] < end]
        self.metrics.update(
            elapsed_s=self.elapsed(), output_audio_bytes=len(self.audio),
            output_sample_rate=self.output_rate, output_audio_duration_s=len(self.audio) / (2 * self.output_rate),
            output_chunks_during_input=len(overlap),
            non_silent_output_chunks_during_input=sum(row["non_silent"] for row in overlap),
            input_send_elapsed_s=(end - begin) if end is not None and begin is not None else None,
            event_counts=dict(self.counts),
        )
        self.save_json("metrics.json", self.metrics)


async def paced_chunks(pcm: bytes, rate: int, chunk_ms: int, send_chunk, recording: Recording,
                       tail_seconds: float = 0):
    """Absolute monotonic deadlines avoid accumulating one sleep's drift per chunk."""
    size = rate * chunk_ms // 1000 * 2
    start = time.monotonic()
    sent = 0
    recording.metrics["input_stream_started_s"] = start - recording.started
    for phase, data in (("input", pcm), ("silence", bytes(round(tail_seconds * rate) * 2))):
        for offset in range(0, len(data), size):
            chunk = data[offset:offset + size]  # Keep the final partial PCM block.
            # A real microphone cannot send a chunk until its last sample has
            # been captured. All models use the same sample-zero capture origin.
            deadline = start + (sent + len(chunk)) / (2 * rate)
            await asyncio.sleep(max(0, deadline - time.monotonic()))
            lag = max(0, time.monotonic() - deadline)
            recording.metrics["max_send_lag_ms"] = max(recording.metrics["max_send_lag_ms"], lag * 1000)
            # Do not burst an accumulated backlog into a realtime model.
            if lag > 0.5:
                raise RuntimeError(f"音频发送落后实时节奏 {lag:.3f}s；终止测试以避免突发补发影响结果")
            await send_chunk(chunk, phase)
            sent += len(chunk)
            recording.metrics[f"sent_{phase}_bytes"] += len(chunk)
            recording.metrics[f"sent_{phase}_chunks"] += 1
        await asyncio.sleep(max(0, start + sent / (2 * rate) - time.monotonic()))
        if phase == "input":
            recording.metrics["input_stream_finished_s"] = recording.elapsed()
            print(f"[{recording.elapsed():.2f}s] 输入音频发送完毕，继续接收回复。", flush=True)


class QwenRecording(Recording):
    def __init__(self, directory, key, metadata, input_pcm, workspace=""):
        self.workspace = workspace
        super().__init__(directory, key, metadata, 24000, input_pcm)

    def redact(self, value):
        value = super().redact(value)
        return value.replace(self.workspace, "[WORKSPACE]") if self.workspace else value


def make_url(args, workspace):
    if args.url:
        parts = urlsplit(args.url)
        local = parts.hostname in {"127.0.0.1", "localhost", "::1"}
        if parts.scheme != "wss" and not (parts.scheme == "ws" and local):
            raise ValueError("--url 必须使用 wss://（本地模拟服务允许 ws://）")
        if not parts.hostname or parts.username or parts.password or parts.fragment:
            raise ValueError("--url 格式无效")
        query = dict(parse_qsl(parts.query, keep_blank_values=True))
        if set(query) - {"model"}:
            raise ValueError("--url 只接受 model 查询参数，鉴权通过请求头发送")
        query["model"] = args.model
        return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query), ""))
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]{0,62}", workspace):
        raise ValueError("BAILIAN_SPACE_ID 缺失或不能用于业务空间域名")
    return f"wss://{workspace}.{args.region}.maas.aliyuncs.com/api-ws/v1/realtime?{urlencode({'model': args.model})}"


def setup_event(args):
    turn = {"type": args.turn_detection}
    # Semantic modes use model defaults; acoustic VAD tuning is server_vad-only.
    if args.turn_detection == "server_vad":
        turn.update(threshold=args.vad_threshold, silence_duration_ms=args.silence_duration_ms)
    session = {
        "modalities": ["text", "audio"], "voice": args.voice,
        "input_audio_format": "pcm", "output_audio_format": "pcm",
        "turn_detection": turn,
    }
    if args.instructions is not None:
        session["instructions"] = args.instructions
    if args.input_language:
        session["input_audio_transcription"] = {"language": args.input_language}
    if args.output_language:
        session["output_audio"] = {"language": args.output_language}
    return {"type": "session.update", "event_id": "setup", "session": session}


class QwenProtocol:
    def __init__(self):
        self.active = set()
        self.seen = set()
        self.suppressed = set()
        self.current = None
        self.speaking = False
        self.awaiting_response = False
        self.completed = 0

    @staticmethod
    def segment(event):
        return f"{event.get('response_id', '')}/{event.get('item_id', '')}/{event.get('content_index', 0)}"

    def receive(self, event, rec):
        kind = event.get("type", "")
        if kind in {"session.created", "session.updated"}:
            rec.metrics[kind.replace(".", "_")] = event.get("session", {})
            if kind == "session.updated":
                session = event.get("session", {})
                for field in ("input_audio_format", "output_audio_format"):
                    if field in session and session[field] != "pcm":
                        raise ValueError(f"服务端 {field} 未使用请求的 PCM 格式")
        elif kind == "input_audio_buffer.speech_started":
            self.speaking = True
            self.suppressed.update(self.seen)
            rec.clear_playback("qwen.input_audio_buffer.speech_started")
            rec.metrics.setdefault("speech_events", []).append({
                "type": kind, "received_s": rec.received_s,
                "audio_start_ms": event.get("audio_start_ms"), "item_id": event.get("item_id"),
            })
        elif kind == "input_audio_buffer.speech_stopped":
            self.speaking = False
            self.awaiting_response = event.get("reason") != "turn_invalid"
            rec.metrics.setdefault("speech_events", []).append({
                "type": kind, "received_s": rec.received_s,
                "audio_end_ms": event.get("audio_end_ms"), "reason": event.get("reason"),
            })
        elif kind == "input_audio_buffer.committed":
            self.awaiting_response = True
        elif kind == "response.created":
            response_id = event["response"]["id"]
            self.current = response_id
            self.seen.add(response_id)
            self.active.add(response_id)
            self.awaiting_response = False
        elif kind == "response.audio.delta":
            response_id = event.get("response_id", self.current)
            if not response_id:
                raise ValueError("音频缺少可追踪的 response_id，无法准确处理打断")
            self.seen.add(response_id)
            suppressed = response_id in self.suppressed
            rec.add_audio(event["delta"], 24000, response_id=response_id,
                          item_id=event.get("item_id"), playback_suppressed=suppressed,
                          suppression_reason="qwen.late_audio_of_interrupted_response" if suppressed else None)
        elif kind == "response.done":
            response = event["response"]
            response_id, status = response["id"], response["status"]
            self.active.discard(response_id)
            rec.metrics.setdefault("responses", []).append({
                "id": response_id, "status": status, "received_s": rec.received_s,
                "status_details": response.get("status_details"), "usage": response.get("usage"),
            })
            if status == "cancelled":
                # speech_started already cut this response. A late cancellation
                # ACK must not clear the new response that followed it.
                if response_id not in self.suppressed and response_id == self.current:
                    rec.clear_playback("qwen.response.cancelled")
                self.suppressed.add(response_id)
            elif status == "completed":
                self.completed += 1
            else:
                raise RuntimeError(f"模型回复未正常完成: {status}: {response.get('status_details')}")
        elif kind.startswith("conversation.item.input_audio_transcription."):
            final = kind.endswith(".completed")
            if kind.endswith(".failed"):
                raise RuntimeError(f"输入转写失败: {event.get('error')}")
            rec.add_text("user", event.get("transcript", "") if final else event.get("text", ""),
                         segment=self.segment(event), final=final, stash=event.get("stash"))
        elif kind.startswith("conversation.item.ambient_audio_transcription."):
            final = kind.endswith(".completed")
            rec.add_text("user", event.get("transcript", "") if final else event.get("text", ""),
                         source="ambient", segment=self.segment(event), final=final, stash=event.get("stash"))
        elif kind in {"response.audio_transcript.delta", "response.audio_transcript.done"}:
            final = kind.endswith(".done")
            rec.add_text("assistant", event.get("transcript", "") if final else event.get("delta", ""),
                         segment=self.segment(event), final=final)
        elif kind in {"response.text.delta", "response.text.done"}:
            final = kind.endswith(".done")
            rec.add_text("assistant", event.get("text", "") if final else event.get("delta", ""),
                         source="model_text", segment=self.segment(event), final=final)
        elif kind.startswith("response.function_call_arguments."):
            raise RuntimeError("收到未配置处理器的工具调用")
        # response.audio.done/content_part.done do not indicate playback ended.

    def validate(self, rec):
        rec.metrics.update(active_responses=sorted(self.active), completed_responses=self.completed,
                           speech_active_at_window_end=self.speaking,
                           awaiting_response_at_window_end=self.awaiting_response)
        if self.active or self.speaking or self.awaiting_response:
            raise RuntimeError("观察窗口结束时仍有输入轮次/响应未完成，请增大 --tail-seconds")
        if not self.completed:
            raise RuntimeError("未收到任何 status=completed 的 response.done")
        rec.validate_audio()


async def stream_session(args, url, key, workspace, pcm, rec):
    protocol = QwenProtocol()
    created, ready = asyncio.Event(), asyncio.Event()
    intentional_close = False
    headers = {"Authorization": f"Bearer {key}"}
    if workspace:
        headers["X-DashScope-WorkSpace"] = workspace
    async with connect(url, extra_headers=headers, open_timeout=args.timeout, close_timeout=5,
                       ping_interval=20, ping_timeout=20, max_size=16 * 1024 * 1024) as ws:
        rec.metrics["http_status"] = 101
        for name in ("x-request-id", "x-dashscope-request-id"):
            if name in ws.response_headers:
                rec.metrics[name] = ws.response_headers[name]

        async def send(event, **extra):
            before = rec.elapsed()
            await asyncio.wait_for(ws.send(json.dumps(event, ensure_ascii=False)), args.timeout)
            after = rec.elapsed()
            rec.log("client", event, **extra)
            return before, after

        async def receive():
            async for raw in ws:
                received_s = rec.elapsed()
                event = json.loads(raw)
                rec.receive(event, received_s)
                protocol.receive(event, rec)
                if event.get("type") == "session.created":
                    created.set()
                elif event.get("type") == "session.updated":
                    requested = setup_event(args)["session"]["turn_detection"]
                    applied = event.get("session", {}).get("turn_detection")
                    # Validate only fields we sent. Semantic-mode defaults in
                    # the full server reply are informational, not overrides.
                    matched = isinstance(applied, dict) and all(
                        applied.get(name) == value for name, value in requested.items()
                    )
                    rec.metrics["turn_detection_verification"] = {
                        "requested": requested, "applied": applied, "matched": matched,
                    }
                    if not matched:
                        raise RuntimeError(
                            "服务端轮次配置与请求不一致，已停止音频上传："
                            f"请求={json.dumps(requested, ensure_ascii=False)}；"
                            f"回执={json.dumps(applied, ensure_ascii=False)}"
                        )
                    ready.set()
                    rec.metrics.update(session_ready=True, session_ready_s=received_s)
                    print(f"[{received_s:.2f}s] 会话配置已确认，开始实时输入。", flush=True)
            if not intentional_close:
                raise RuntimeError(f"WebSocket 提前关闭：code={ws.close_code}, reason={ws.close_reason!r}")

        async def send_chunk(data, phase):
            frame = (rec.metrics["sent_input_bytes"] + rec.metrics["sent_silence_bytes"]) // 2
            frames = len(data) // 2
            event = {"type": "input_audio_buffer.append", "audio": base64.b64encode(data).decode("ascii")}
            before, after = await send(event, phase=phase, audio_bytes=len(data),
                                       media_start_frame=frame, media_end_frame=frame + frames)
            origin = rec.metrics["input_stream_started_s"]
            rec.input_chunks.append({
                "phase": phase, "media_start_frame": frame, "frames": frames,
                "capture_start_s": origin + frame / 16000,
                "capture_end_s": origin + (frame + frames) / 16000,
                "send_started_s": before, "send_finished_s": after,
            })

        async def drive():
            await asyncio.wait_for(created.wait(), args.timeout)
            await send(setup_event(args))
            await asyncio.wait_for(ready.wait(), args.timeout)
            await paced_chunks(pcm, 16000, args.chunk_ms, send_chunk, rec, args.tail_seconds)
            rec.metrics["observation_window_completed"] = True
            protocol.validate(rec)

        receiver, driver = asyncio.create_task(receive()), asyncio.create_task(drive())
        try:
            done, _ = await asyncio.wait((receiver, driver), return_when=asyncio.FIRST_COMPLETED)
            if receiver in done:
                await receiver  # Propagate errors without finishing the upload.
            await driver
            # Transport teardown can take seconds even after a normal Close.
            # It is not part of the input + tail observation window. Audio
            # received during closing is still recorded and the FIFO is drained.
            rec.metrics["observation_ended_s"] = rec.elapsed()
            intentional_close = True
            # Qwen-Audio closes via WebSocket, not session.close/session.finish.
            await ws.close()
            await receiver
            protocol.validate(rec)
            rec.metrics["session_finalized"] = True
        finally:
            for task in (driver, receiver):
                task.cancel()
            await asyncio.gather(driver, receiver, return_exceptions=True)
            rec.metrics.setdefault("observation_ended_s", rec.elapsed())
            rec.metrics.update(transport_ended_s=rec.elapsed(), websocket_close_code=ws.close_code,
                               websocket_close_reason=ws.close_reason)


def build_parser():
    parser = argparse.ArgumentParser(description="Qwen-Audio 3.1 Realtime 分块双向音频测试与时间对齐")
    parser.add_argument("--audio-path", "--audio", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--voice", default="longanqian_v3.1")
    parser.add_argument("--region", choices=("cn-beijing", "ap-southeast-1"), default="cn-beijing")
    parser.add_argument("--url", help="可选完整 WebSocket 地址；默认业务空间专属域名")
    parser.add_argument("--turn-detection", choices=("server_vad", "smart_turn_v2"), default="smart_turn_v2")
    parser.add_argument("--vad-threshold", type=float, default=.5,
                        help="仅 server_vad 发送此阈值；语义模式不发送")
    parser.add_argument("--silence-duration-ms", type=int, default=800,
                        help="仅 server_vad 发送此静音时长，默认 800 ms；语义模式使用服务端默认值")
    parser.add_argument("--input-language", default=None)
    parser.add_argument("--output-language", default=None)
    parser.add_argument("--instructions", default=None,
                        help="可选系统提示词；默认不发送，沿用官方服务默认配置")
    parser.add_argument("--chunk-ms", type=int, default=100, help="按真实采集时长发送，默认每包 100 ms")
    parser.add_argument("--tail-seconds", type=float, default=None, help="观察窗口，HalluFDB 的 INT-03 为 0 秒，其余场景为 30 秒")
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--prepare-only", action="store_true", help="仅转换输入和保存配置，不加载凭证、不访问网络")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if not 1 <= args.chunk_ms <= 200:
        parser.error("--chunk-ms 必须为 1 至 200")
    if args.tail_seconds is None:
        args.tail_seconds = 0.0 if "INT-03" in args.audio_path.parts else 30.0
    if not math.isfinite(args.tail_seconds) or args.tail_seconds < 0:
        parser.error("--tail-seconds 必须为有限非负数")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout 必须为有限正数")
    if args.turn_detection == "server_vad" and (
        not -1 <= args.vad_threshold <= 1 or not 200 <= args.silence_duration_ms <= 6000
    ):
        parser.error("VAD threshold 范围 [-1,1]，silence-duration-ms 范围 [200,6000]")
    args.audio_path, args.output_dir = args.audio_path.expanduser().resolve(), args.output_dir.expanduser().resolve()
    rec, key, workspace, result = None, "", "", 0
    try:
        if not args.prepare_only:
            key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
            workspace = os.environ.get("BAILIAN_SPACE_ID", "").strip()
            if not key or not workspace:
                raise ValueError("缺少 DASHSCOPE_API_KEY / BAILIAN_SPACE_ID")
            if any(c.isspace() for c in key + workspace):
                raise ValueError("凭证环境变量格式不正确")
        url = make_url(args, workspace or "WORKSPACE")
        pcm, metadata = prepare_audio(args.audio_path, 16000)
        if args.output_dir.exists() and any(args.output_dir.iterdir()):
            raise FileExistsError("输出目录非空，请指定新的 --output-dir")
        args.output_dir.mkdir(parents=True, exist_ok=True)
        rec = QwenRecording(args.output_dir, key, metadata, pcm, workspace)
        rec.metrics.update(model=args.model, endpoint=rec.redact(url), region=args.region,
                           chunk_ms=args.chunk_ms, tail_seconds=args.tail_seconds, realtime_pacing=True,
                           turn_detection=args.turn_detection, playback_policy=PLAYBACK_POLICY)
        rec.save_json("session_config.json", setup_event(args))
        write_wav(args.output_dir / "input.wav", pcm, 16000)
        print(f"模型: {args.model}；模式: {args.turn_detection}\n"
              f"音频: {args.audio_path}\n时长: {metadata['duration_s']:.4f}s；16 kHz/mono/PCM16；每 {args.chunk_ms} ms 实时发送\n"
              f"输出目录: {args.output_dir}", flush=True)
        if args.prepare_only:
            rec.metrics["status"] = "prepared"
        else:
            asyncio.run(stream_session(args, url, key, workspace, pcm, rec))
            rec.metrics["status"] = "completed"
    except KeyboardInterrupt:
        result = 130
        if rec:
            rec.metrics["status"] = "interrupted"
        print("测试中断，保留已发送和接收的录音。", file=sys.stderr)
    except Exception as exc:
        result = 1
        message = f"{type(exc).__name__}: {exc}"
        for value in (key, workspace):
            if value:
                message = message.replace(value, "[REDACTED]")
        if rec:
            rec.metrics.update(status="failed", error=message)
            rec.metrics["errors"].append(message)
        print("测试失败: " + message, file=sys.stderr)
    finally:
        if rec:
            rec.finish()
            print(f"结果已保存: {args.output_dir}", flush=True)
    return result


if __name__ == "__main__":
    raise SystemExit(main())
