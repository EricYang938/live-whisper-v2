#!/usr/bin/env python3
"""Isolated CPU/INT8 Faster-Whisper benchmark runner for Live Whisper v2."""
import argparse
import json
import os
import threading
import time
from pathlib import Path

from faster_whisper import WhisperModel


def read_temperature_c() -> float | None:
    try:
        return int(Path("/sys/class/thermal/thermal_zone0/temp").read_text().strip()) / 1000
    except (OSError, ValueError):
        return None


def read_meminfo() -> dict[str, int]:
    values: dict[str, int] = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, value, *_ = line.replace(":", "").split()
        values[key] = int(value)
    return values


class Monitor:
    def __init__(self) -> None:
        self.stop = threading.Event()
        self.max_temp_c: float | None = None
        self.max_swap_used_kib = 0
        self.max_rss_kib = 0
        self.thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self) -> None:
        while not self.stop.is_set():
            try:
                status = Path("/proc/self/status").read_text()
                rss_line = next(line for line in status.splitlines() if line.startswith("VmRSS:"))
                self.max_rss_kib = max(self.max_rss_kib, int(rss_line.split()[1]))
                meminfo = read_meminfo()
                self.max_swap_used_kib = max(
                    self.max_swap_used_kib,
                    meminfo.get("SwapTotal", 0) - meminfo.get("SwapFree", 0),
                )
                temp_c = read_temperature_c()
                if temp_c is not None:
                    self.max_temp_c = max(self.max_temp_c or temp_c, temp_c)
            except OSError:
                pass
            self.stop.wait(0.5)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join(timeout=2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", type=float, required=True)
    parser.add_argument("--end", type=float, required=True)
    args = parser.parse_args()

    if args.end <= args.start:
        raise SystemExit("--end must be greater than --start")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    clip_seconds = args.end - args.start
    prompt = "以下為繁體中文語音轉錄，保留英文、數字、品牌與產品料號，不要翻譯或改寫。術語：設備、設備部、AL-205、AL-206、NAS、Excel。"
    started = time.perf_counter()
    with Monitor() as monitor:
        load_started = time.perf_counter()
        model = WhisperModel(args.model, device="cpu", compute_type="int8", cpu_threads=2, num_workers=1)
        load_seconds = time.perf_counter() - load_started
        transcribe_started = time.perf_counter()
        segments, info = model.transcribe(
            str(args.audio), language="zh", task="transcribe", vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 500, "speech_pad_ms": 220},
            initial_prompt=prompt, beam_size=5, condition_on_previous_text=False,
            clip_timestamps=f"{args.start},{args.end}",
        )
        rows = [
            {"start": round(float(segment.start), 3), "end": round(float(segment.end), 3), "text": segment.text.strip()}
            for segment in segments if segment.text.strip()
        ]
        transcribe_seconds = time.perf_counter() - transcribe_started
    total_seconds = time.perf_counter() - started
    result = {
        "model": args.model,
        "audio": str(args.audio),
        "clip_start_seconds": args.start,
        "clip_end_seconds": args.end,
        "clip_seconds": clip_seconds,
        "language_probability": getattr(info, "language_probability", None),
        "load_seconds": round(load_seconds, 3),
        "transcribe_seconds": round(transcribe_seconds, 3),
        "total_seconds": round(total_seconds, 3),
        "rtf_transcribe": round(transcribe_seconds / clip_seconds, 5),
        "rtf_end_to_end": round(total_seconds / clip_seconds, 5),
        "max_rss_kib": monitor.max_rss_kib,
        "max_swap_used_kib": monitor.max_swap_used_kib,
        "max_temp_c": monitor.max_temp_c,
        "segments": rows,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "segments"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
