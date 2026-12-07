import asyncio
import av
import json
import logging
import os
import re
import shutil
import sqlite3
import subprocess
import tempfile
import time
import uuid
import wave
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import sherpa_onnx
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from pydantic import BaseModel
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from faster_whisper import WhisperModel
from opencc import OpenCC

BASE = Path(__file__).parent
STATIC = BASE
SAMPLE_RATE = 16000
ZIPFORMER_DIR = Path(os.getenv("ZIPFORMER_DIR", "/opt/sherpa-onnx/zipformer-small-bilingual-zh-en-2023-02-16"))
HOTWORDS_FILE = Path(os.getenv("HOTWORDS_FILE", str(BASE / "hotwords.txt")))
DATA_DIR = Path(os.getenv("DATA_DIR", str(BASE / "data")))
DB_PATH = DATA_DIR / "company_vocab.sqlite3"
TRANSCRIPT_DIR = DATA_DIR / "transcripts"
RECORDING_DIR = DATA_DIR / "recordings"
NAS_ENV_FILE = Path(os.getenv("NAS_ENV_FILE", "/home/user/.config/live-whisper-v2/nas.env"))
SMALL_MODEL = os.getenv("WHISPER_MODEL", "small")
WHISPER_MODEL_LABEL = os.getenv("WHISPER_MODEL_LABEL", "small")
APP_VERSION = "2.3.0"
APP_BUILD_DATE = "2026-12-07"
SPEAKER_MODEL_DIR = Path(os.getenv("SPEAKER_MODEL_DIR", str(BASE / "models")))
SPEAKER_SEGMENTATION_MODEL = SPEAKER_MODEL_DIR / "sherpa-onnx-pyannote-segmentation-3-0" / "model.onnx"
SPEAKER_EMBEDDING_MODEL = SPEAKER_MODEL_DIR / "3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx"
ENDPOINT_SILENCE = float(os.getenv("ENDPOINT_SILENCE", "1.2"))
MAX_UPLOAD_SECONDS = 60 * 60
# A size cap also prevents an arbitrarily large upload before its duration can be inspected.
MAX_UPLOAD_BYTES = 150 * 1024 * 1024
ALLOWED_AUDIO_SUFFIXES = {".mp3", ".aac", ".opus", ".m4a"}
LOG = logging.getLogger("live_whisper_v2")
converter = OpenCC("s2twp")
zipformer = None
small_model = None
speaker_diarizer = None
zipformer_lock = asyncio.Lock()
small_lock = asyncio.Lock()
speaker_lock = asyncio.Lock()
decode_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="asr")
refine_queue: asyncio.Queue | None = None
refine_worker_task: asyncio.Task | None = None

app = FastAPI(title="Live Subtitle v2")
app.mount("/static", StaticFiles(directory=STATIC), name="static")

SEED_VOCAB = [
    ("設備", "設備；設被", "設備維護、採購與會議", "realtime_hotword"),
    ("設備部", "設備部", "部門名稱", "background_only"),
    ("AL-205", "AL 二零五；AL 205", "產品料號", "background_only"),
    ("AL-206", "AL 二零六；AL 206", "產品料號（誤套檢查）", "background_only"),
    ("NAS", "N A S；nas", "儲存系統", "background_only"),
    ("Excel", "Excel；EXCEL", "試算表軟體", "background_only"),
]

# 每個場景都有 5 個日常通用詞與 5 個領域常用詞。
SCENE_VOCABS = {
    "business": {"label": "商業", "terms": ["會議", "決議", "客戶", "專案", "時程", "報價", "合約", "營收", "成本", "供應商"]},
    "medical": {"label": "醫學", "terms": ["會議", "紀錄", "時間", "確認", "後續", "病歷", "診斷", "治療", "藥物", "檢查"]},
    "engineering": {"label": "科技／工程", "terms": ["討論", "問題", "確認", "資料", "安排", "系統", "規格", "測試", "程式", "伺服器"]},
    "film": {"label": "影視", "terms": ["討論", "時間", "安排", "確認", "現場", "劇本", "導演", "演員", "鏡頭", "剪輯"]},
    "public": {"label": "日常生活／公共事務", "terms": ["今天", "明天", "時間", "地點", "聯絡", "交通", "申請", "服務", "通知", "活動"]},
}


@contextmanager
def db():
    """Open one SQLite connection per operation and always release its file handle."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db():
    with db() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS company_vocab (
              id INTEGER PRIMARY KEY, correct_term TEXT UNIQUE NOT NULL,
              pronunciations TEXT NOT NULL DEFAULT '', contexts TEXT NOT NULL DEFAULT '',
              active INTEGER NOT NULL DEFAULT 1, realtime_support TEXT NOT NULL, scene_id TEXT NOT NULL DEFAULT 'all',
              created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
              updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS corrections (
              id INTEGER PRIMARY KEY, session_id TEXT NOT NULL, segment_id INTEGER NOT NULL,
              zipformer_text TEXT NOT NULL DEFAULT '', small_text TEXT NOT NULL DEFAULT '',
              corrected_text TEXT NOT NULL, suggested_term TEXT,
              created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS vocab_feedback_rules (
              id INTEGER PRIMARY KEY, vocab_id INTEGER NOT NULL REFERENCES company_vocab(id),
              wrong_text TEXT NOT NULL, correct_text TEXT NOT NULL, contexts TEXT NOT NULL DEFAULT '',
              active INTEGER NOT NULL DEFAULT 1, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
              updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
              UNIQUE(vocab_id, wrong_text, correct_text, contexts)
            );
            CREATE TABLE IF NOT EXISTS session_audit (
              session_id TEXT PRIMARY KEY, started_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
              vocab_version TEXT NOT NULL, decoding_method TEXT NOT NULL,
              hotwords_json TEXT NOT NULL, rules_json TEXT NOT NULL, events_json TEXT NOT NULL DEFAULT '[]',
              scene_id TEXT NOT NULL DEFAULT 'business', scene_label TEXT NOT NULL DEFAULT '商業'
            );
            CREATE TABLE IF NOT EXISTS session_segments (
              session_id TEXT NOT NULL, segment_id INTEGER NOT NULL,
              zipformer_raw_text TEXT NOT NULL DEFAULT '', zipformer_text TEXT NOT NULL DEFAULT '',
              small_raw_text TEXT NOT NULL DEFAULT '', small_text TEXT NOT NULL DEFAULT '',
              manual_text TEXT NOT NULL DEFAULT '', feedback_json TEXT NOT NULL DEFAULT '[]',
              start_seconds REAL, end_seconds REAL, speaker_id INTEGER,
              status TEXT NOT NULL DEFAULT 'final', updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
              PRIMARY KEY(session_id, segment_id)
            );
            CREATE TABLE IF NOT EXISTS vocab_change_log (
              id INTEGER PRIMARY KEY, action TEXT NOT NULL, vocab_id INTEGER, detail_json TEXT NOT NULL,
              created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
        """)
        columns = {row[1] for row in conn.execute("PRAGMA table_info(corrections)")}
        if "test_phase" not in columns:
            conn.execute("ALTER TABLE corrections ADD COLUMN test_phase TEXT NOT NULL DEFAULT ''")
        segment_columns = {row[1] for row in conn.execute("PRAGMA table_info(session_segments)")}
        for column, definition in (("start_seconds", "REAL"), ("end_seconds", "REAL"), ("speaker_id", "INTEGER")):
            if column not in segment_columns:
                conn.execute(f"ALTER TABLE session_segments ADD COLUMN {column} {definition}")
        audit_columns = {row[1] for row in conn.execute("PRAGMA table_info(session_audit)")}
        vocab_columns = {row[1] for row in conn.execute("PRAGMA table_info(company_vocab)")}
        if "scene_id" not in vocab_columns:
            conn.execute("ALTER TABLE company_vocab ADD COLUMN scene_id TEXT NOT NULL DEFAULT 'all'")
        if "scene_id" not in audit_columns:
            conn.execute("ALTER TABLE session_audit ADD COLUMN scene_id TEXT NOT NULL DEFAULT 'business'")
        if "scene_label" not in audit_columns:
            conn.execute("ALTER TABLE session_audit ADD COLUMN scene_label TEXT NOT NULL DEFAULT '商業'")
        conn.executemany("""INSERT OR IGNORE INTO company_vocab
          (correct_term, pronunciations, contexts, realtime_support) VALUES (?, ?, ?, ?)""", SEED_VOCAB)
        if not conn.execute("SELECT 1 FROM vocab_change_log LIMIT 1").fetchone():
            snapshot = {
                "terms": [dict(row) for row in conn.execute("SELECT * FROM company_vocab ORDER BY id")],
                "rules": [dict(row) for row in conn.execute("SELECT * FROM vocab_feedback_rules ORDER BY id")],
            }
            conn.execute("INSERT INTO vocab_change_log (action, detail_json) VALUES (?, ?)",
                         ("migration_snapshot", json.dumps(snapshot, ensure_ascii=False)))


def feedback_rules(scene_id: str | None = None):
    scene_id, _ = scene_info(scene_id)
    with db() as conn:
        rows = conn.execute("""SELECT r.*, v.correct_term FROM vocab_feedback_rules r
          JOIN company_vocab v ON v.id=r.vocab_id WHERE r.active=1 AND v.active=1
          AND v.scene_id IN ('all', ?) ORDER BY r.id""", (scene_id,)).fetchall()
    return [dict(row) for row in rows]


def scene_info(scene_id: str | None) -> tuple[str, dict]:
    selected = scene_id if scene_id in SCENE_VOCABS else "business"
    return selected, SCENE_VOCABS[selected]


def vocabulary_snapshot(scene_id: str | None = None):
    scene_id, scene = scene_info(scene_id)
    vocab = [dict(row) for row in list_vocab(scene_id) if row["active"]]
    rules = feedback_rules(scene_id)
    hotwords = HOTWORDS_FILE.read_text(encoding="utf-8").splitlines() if HOTWORDS_FILE.exists() else []
    content = json.dumps({"scene": scene_id, "sceneTerms": scene["terms"], "vocab": vocab, "rules": rules, "hotwords": hotwords}, ensure_ascii=False, sort_keys=True)
    return str(uuid.uuid5(uuid.NAMESPACE_OID, content)), vocab, rules, hotwords, scene_id, scene


def apply_feedback(text: str, scene_id: str | None = None) -> tuple[str, list[dict]]:
    """Apply only enabled exact phrase corrections; preserve the ASR text separately."""
    output, applied = text, []
    for rule in feedback_rules(scene_id):
        if rule["wrong_text"] and rule["wrong_text"] in output:
            output = output.replace(rule["wrong_text"], rule["correct_text"])
            applied.append({"rule_id": rule["id"], "wrong_text": rule["wrong_text"], "correct_text": rule["correct_text"], "context": rule["contexts"]})
    return output, applied


def audit_vocab_change(action: str, vocab_id: int | None, detail: dict):
    with db() as conn:
        conn.execute("INSERT INTO vocab_change_log (action, vocab_id, detail_json) VALUES (?, ?, ?)",
                     (action, vocab_id, json.dumps(detail, ensure_ascii=False)))


def persist_segment(session_id: str, item: dict):
    with db() as conn:
        conn.execute("""INSERT INTO session_segments
          (session_id, segment_id, zipformer_raw_text, zipformer_text, small_raw_text, small_text, manual_text, feedback_json, start_seconds, end_seconds, speaker_id, status, updated_at)
          VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
          ON CONFLICT(session_id,segment_id) DO UPDATE SET zipformer_raw_text=excluded.zipformer_raw_text,
          zipformer_text=excluded.zipformer_text, small_raw_text=excluded.small_raw_text, small_text=excluded.small_text,
          feedback_json=excluded.feedback_json, start_seconds=excluded.start_seconds, end_seconds=excluded.end_seconds,
          speaker_id=excluded.speaker_id, status=excluded.status, updated_at=CURRENT_TIMESTAMP""",
          (session_id, item["segment_id"], item.get("zipformer_raw_text", ""), item.get("zipformer_text", item.get("text", "")),
           item.get("small_raw_text", ""), item.get("small_text", ""), item.get("manual_text", ""),
           json.dumps(item.get("feedback_applied", []), ensure_ascii=False), item.get("start"), item.get("end"),
           item.get("speaker_id"), item.get("status", "final")))


def list_vocab(scene_id: str | None = None):
    scene_id, _ = scene_info(scene_id)
    with db() as conn:
        return [dict(row) for row in conn.execute("SELECT * FROM company_vocab WHERE scene_id IN ('all', ?) ORDER BY active DESC, correct_term", (scene_id,))]


def active_terms(scene_id: str | None = None):
    scene_id, _ = scene_info(scene_id)
    with db() as conn:
        return [row[0] for row in conn.execute("SELECT correct_term FROM company_vocab WHERE active=1 AND scene_id IN ('all', ?) ORDER BY id", (scene_id,))]


def term_prompt(scene_id: str | None = None):
    _, scene = scene_info(scene_id)
    terms = "、".join(dict.fromkeys([*scene["terms"], *active_terms(scene_id)]))
    return f"術語：{terms}。" if terms else ""


def refresh_hotwords():
    global zipformer
    # This model's vocabulary supports only this verified CJK hotword. Other terms remain background-only.
    with db() as conn:
        enabled = conn.execute("SELECT 1 FROM company_vocab WHERE correct_term='設備' AND active=1").fetchone()
    HOTWORDS_FILE.write_text("设 备\n" if enabled else "", encoding="utf-8")
    # Existing sessions keep their own stream; new sessions receive the revised vocabulary.
    zipformer = None


class VocabInput(BaseModel):
    correct_term: str
    pronunciations: str = ""
    contexts: str = ""
    active: bool = True
    scene_id: str = "all"


class CorrectionInput(BaseModel):
    session_id: str
    segment_id: int
    zipformer_text: str = ""
    small_text: str = ""
    corrected_text: str
    suggested_term: str | None = None
    test_phase: str = ""


class FeedbackRuleInput(BaseModel):
    correct_term: str
    wrong_text: str
    correct_text: str
    contexts: str = ""
    active: bool = True


def get_zipformer():
    global zipformer
    if zipformer is None:
        tokens = ZIPFORMER_DIR / "tokens.txt"
        encoder = ZIPFORMER_DIR / "encoder-epoch-99-avg-1.int8.onnx"
        decoder = ZIPFORMER_DIR / "decoder-epoch-99-avg-1.onnx"
        joiner = ZIPFORMER_DIR / "joiner-epoch-99-avg-1.int8.onnx"
        required = [tokens, encoder, decoder, joiner]
        missing = [str(p) for p in required if not p.exists()]
        if missing:
            raise RuntimeError("Zipformer model files missing: " + ", ".join(missing))
        zipformer = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=str(tokens), encoder=str(encoder), decoder=str(decoder), joiner=str(joiner),
            num_threads=2, sample_rate=SAMPLE_RATE, feature_dim=80,
            decoding_method="modified_beam_search", max_active_paths=4,
            hotwords_file=str(HOTWORDS_FILE) if HOTWORDS_FILE.exists() else "",
            hotwords_score=1.5, modeling_unit="cjkchar",
            enable_endpoint_detection=True,
            rule1_min_trailing_silence=ENDPOINT_SILENCE,
            rule2_min_trailing_silence=0.7,
            rule3_min_utterance_length=20.0,
        )
    return zipformer


def get_small():
    global small_model
    if small_model is None:
        small_model = WhisperModel(SMALL_MODEL, device="cpu", compute_type="int8", cpu_threads=2, num_workers=1)
    return small_model


def get_speaker_diarizer():
    """Lazy-load the local Chinese speaker models; ASR remains available if absent."""
    global speaker_diarizer
    if speaker_diarizer is None:
        if not SPEAKER_SEGMENTATION_MODEL.is_file() or not SPEAKER_EMBEDDING_MODEL.is_file():
            raise RuntimeError("speaker diarization models are not installed")
        config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
            segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
                pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                    model=str(SPEAKER_SEGMENTATION_MODEL), window_shift_ratio=0.1),
                num_threads=2, provider="cpu"),
            embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model=str(SPEAKER_EMBEDDING_MODEL), num_threads=2, provider="cpu"),
            clustering=sherpa_onnx.FastClusteringConfig(num_clusters=0, threshold=0.5, compute_confidence=True),
            min_duration_on=0.4, min_duration_off=0.5)
        if not config.validate():
            raise RuntimeError("invalid speaker diarization model configuration")
        speaker_diarizer = sherpa_onnx.OfflineSpeakerDiarization(config)
    return speaker_diarizer


def diarize_samples(samples: np.ndarray) -> list[dict]:
    if len(samples) < SAMPLE_RATE:
        return []
    result = get_speaker_diarizer().process(samples.astype(np.float32) / 32768.0).sort_by_start_time()
    return [{"start": float(item.start), "end": float(item.end), "speaker_id": int(item.speaker)} for item in result]


def decode_audio_samples(path: Path) -> np.ndarray:
    parts = []
    resampler = av.audio.resampler.AudioResampler(format="flt", layout="mono", rate=SAMPLE_RATE)
    with av.open(str(path)) as container:
        for frame in container.decode(audio=0):
            for converted in resampler.resample(frame):
                parts.append(converted.to_ndarray().reshape(-1))
        for converted in resampler.resample(None):
            parts.append(converted.to_ndarray().reshape(-1))
    return np.concatenate(parts).astype(np.float32) * 32768.0 if parts else np.empty(0, dtype=np.float32)


def assign_speakers(items: list[dict], diarization: list[dict]):
    """Attach the speaker with the largest time overlap to each transcript span."""
    for item in items:
        start = float(item.get("start", item.get("start_seconds", 0)) or 0)
        end = float(item.get("end", item.get("end_seconds", 0)) or 0)
        overlaps = {}
        for speaker in diarization:
            overlap = max(0.0, min(end, speaker["end"]) - max(start, speaker["start"]))
            if overlap:
                overlaps[speaker["speaker_id"]] = overlaps.get(speaker["speaker_id"], 0.0) + overlap
        if overlaps:
            item["speaker_id"] = max(overlaps, key=overlaps.get)


def speaker_label(speaker_id: int | None) -> str:
    return chr(ord("A") + speaker_id) if speaker_id is not None and 0 <= speaker_id < 26 else "?"


def format_timestamp(seconds: float | None) -> str:
    whole = max(0, int(seconds or 0))
    return f"{whole // 3600:02}:{(whole % 3600) // 60:02}:{whole % 60:02}"


def write_transcript(session_id: str):
    TRANSCRIPT_DIR.mkdir(parents=True, exist_ok=True)
    with db() as conn:
        rows = conn.execute("SELECT * FROM session_segments WHERE session_id=? ORDER BY segment_id", (session_id,)).fetchall()
    lines = []
    for row in rows:
        item = dict(row)
        text = item["manual_text"] or item["small_text"] or item["zipformer_text"]
        if text:
            lines.append(f"[{format_timestamp(item['start_seconds'])} - {format_timestamp(item['end_seconds'])}] {speaker_label(item['speaker_id'])}：{text}")
    (TRANSCRIPT_DIR / f"{session_id}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def write_recording(session_id: str, samples: np.ndarray) -> Path:
    RECORDING_DIR.mkdir(parents=True, exist_ok=True)
    path = RECORDING_DIR / f"{session_id}.wav"
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1); out.setsampwidth(2); out.setframerate(SAMPLE_RATE)
        out.writeframes(samples.astype("<i2", copy=False).tobytes())
    return path


def sync_to_nas(session_id: str, source: str, audio_path: Path | None):
    """Copy each completed session to NAS; a failed copy never deletes local evidence."""
    if not NAS_ENV_FILE.is_file():
        LOG.warning("NAS sync skipped: configuration missing")
        return
    values = dict(line.strip().split("=", 1) for line in NAS_ENV_FILE.read_text().splitlines() if "=" in line)
    required = ("NAS_HOST", "NAS_USER", "NAS_BASE", "NAS_PASSWORD")
    if not all(values.get(key) for key in required):
        LOG.warning("NAS sync skipped: incomplete configuration")
        return
    day = time.strftime("%Y-%m-%d")
    remote = f"{values['NAS_BASE']}/{day}/{source}/{session_id}"
    env = {**os.environ, "SSHPASS": values["NAS_PASSWORD"]}
    ssh = ["sshpass", "-e", "ssh", "-F", "/dev/null", "-o", "StrictHostKeyChecking=accept-new", f"{values['NAS_USER']}@{values['NAS_HOST']}"]
    subprocess.run([*ssh, f"mkdir -p '{remote}'"], env=env, check=True, timeout=30)
    files = [TRANSCRIPT_DIR / f"{session_id}.txt"] + ([audio_path] if audio_path and audio_path.is_file() else [])
    # Synology's SSH service exposes legacy SCP but not the default SFTP subsystem.
    subprocess.run(["sshpass", "-e", "scp", "-O", "-q", "-F", "/dev/null", "-o", "StrictHostKeyChecking=accept-new", *map(str, files), f"{values['NAS_USER']}@{values['NAS_HOST']}:{remote}/"], env=env, check=True, timeout=120)
    LOG.info("NAS sync complete: %s", remote)


async def sync_to_nas_background(session_id: str, source: str, audio_path: Path | None):
    try:
        await asyncio.get_running_loop().run_in_executor(decode_pool, sync_to_nas, session_id, source, audio_path)
    except Exception:
        LOG.exception("NAS sync failed for %s", session_id)


def clean(text: str) -> str:
    value = converter.convert(text).strip()
    # Only normalize a fully observed code; never turn another AL code into AL-205.
    value = re.sub(r"(?i)\bA\s*L\s*[- ]?\s*2\s*0\s*5\b", "AL-205", value)
    value = re.sub(r"(?i)\bA\s*L\s*[- ]?\s*2\s*0\s*6\b", "AL-206", value)
    value = re.sub(r"(?i)\bN\s*A\s*S\b", "NAS", value)
    value = re.sub(r"(?i)\bE\s*X\s*C\s*E\s*L\b", "Excel", value)
    return value


def wav_path(samples: np.ndarray) -> Path:
    handle = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    path = Path(handle.name)
    try:
        with wave.open(handle, "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(SAMPLE_RATE)
            out.writeframes(samples.astype("<i2", copy=False).tobytes())
    except Exception:
        path.unlink(missing_ok=True)
        raise
    return path


def redo_small(samples: np.ndarray, scene_id: str = "business") -> tuple[str, str, list[dict]]:
    path = wav_path(samples)
    try:
        segments, _ = get_small().transcribe(
            str(path), language="zh", task="transcribe", vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 500, "speech_pad_ms": 220},
            initial_prompt="以下為繁體中文語音轉錄，保留英文、數字、品牌與產品料號，不要翻譯或改寫。" + term_prompt(scene_id),
            beam_size=5, condition_on_previous_text=False,
        )
        raw = clean("".join(s.text for s in segments))
        processed, applied = apply_feedback(raw, scene_id)
        return raw, processed, applied
    finally:
        path.unlink(missing_ok=True)


def probe_audio_duration(path: Path) -> float:
    """Read container metadata locally; do not trust the browser supplied duration."""
    with av.open(str(path)) as container:
        if container.duration is not None:
            return float(container.duration / av.time_base)
        durations = [
            float(stream.duration * stream.time_base)
            for stream in container.streams.audio
            if stream.duration is not None
        ]
    if not durations:
        raise ValueError("無法讀取音檔時長")
    return max(durations)


def transcribe_uploaded_file(path: Path, scene_id: str = "business") -> list[dict]:
    segments, _ = get_small().transcribe(
        str(path), language="zh", task="transcribe", vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 500, "speech_pad_ms": 220},
        initial_prompt="以下為繁體中文語音轉錄，保留英文、數字、品牌與產品料號，不要翻譯或改寫。" + term_prompt(scene_id),
        beam_size=5, condition_on_previous_text=False,
    )
    output = []
    for segment in segments:
        raw = clean(segment.text)
        if not raw:
            continue
        text, applied = apply_feedback(raw, scene_id)
        output.append({"raw": raw, "text": text, "feedback_applied": applied,
                       "start": round(float(segment.start), 3), "end": round(float(segment.end), 3)})
    return output


class StreamSession:
    """Owns one online recognizer stream; no ASR state crosses browser sessions."""
    def __init__(self, scene_id: str = "business"):
        self.id = uuid.uuid4().hex[:12]
        self.recognizer = get_zipformer()
        self.stream = self.recognizer.create_stream()
        self.segment_id = 1
        self.active = {"segment_id": self.segment_id, "text": "", "status": "partial"}
        self.segments = []
        self.segment_start_sample = 0
        self.audio = np.empty(0, dtype=np.int16)
        self.rate = SAMPLE_RATE
        self.seq = 0
        self.started_at = time.time()
        self.trace = []
        self.last_partial = ""
        self.last_raw_partial = ""
        self.finished = False
        self.vocab_version, self.vocab_snapshot, self.rule_snapshot, self.hotword_snapshot, self.scene_id, self.scene = vocabulary_snapshot(scene_id)
        with db() as conn:
            conn.execute("""INSERT INTO session_audit
              (session_id, vocab_version, decoding_method, hotwords_json, rules_json, scene_id, scene_label)
              VALUES (?, ?, ?, ?, ?, ?, ?)""", (self.id, self.vocab_version, "modified_beam_search",
              json.dumps(self.hotword_snapshot, ensure_ascii=False), json.dumps(self.rule_snapshot, ensure_ascii=False), self.scene_id, self.scene["label"]))

    def event(self, name, **data):
        value = {"event": name, "serverAt": round(time.time() * 1000), **data}
        self.trace.append(value)
        self.trace = self.trace[-120:]
        with db() as conn:
            conn.execute("UPDATE session_audit SET events_json=? WHERE session_id=?",
                         (json.dumps(self.trace, ensure_ascii=False), self.id))
        LOG.info(json.dumps({"sessionId": self.id, **value}, ensure_ascii=False))

    def accept(self, raw: bytes, meta: dict):
        pcm = np.frombuffer(raw, dtype="<i2").copy()
        source_rate = int(meta.get("sampleRate") or SAMPLE_RATE)
        if source_rate != SAMPLE_RATE and len(pcm):
            count = max(1, round(len(pcm) * SAMPLE_RATE / source_rate))
            pcm = np.interp(np.linspace(0, len(pcm) - 1, count), np.arange(len(pcm)), pcm).astype(np.int16)
        floats = pcm.astype(np.float32) / 32768.0
        self.stream.accept_waveform(SAMPLE_RATE, floats)
        self.audio = np.concatenate((self.audio, pcm))
        peak = float(np.max(np.abs(pcm))) / 32768 if len(pcm) else 0.0
        rms = float(np.sqrt(np.mean(floats * floats))) if len(floats) else 0.0
        self.seq = int(meta.get("seq", self.seq))
        self.event("audio_received", seq=self.seq, sampleRate=source_rate, acceptedSamples=len(pcm),
                   rms=round(rms, 5), peak=round(peak, 5), clipped=int(np.count_nonzero(np.abs(pcm) >= 32760)),
                   clientSentAt=meta.get("clientSentAt"))

    def decode(self):
        while self.recognizer.is_ready(self.stream):
            self.recognizer.decode_stream(self.stream)
        result = self.recognizer.get_result(self.stream)
        # sherpa-onnx 2.x returns a string; older releases returned an object.
        raw_text = clean(result if isinstance(result, str) else result.text)
        text, applied = apply_feedback(raw_text)
        endpoint = self.recognizer.is_endpoint(self.stream)
        changed = text != self.last_partial
        if changed:
            self.last_partial = text
            self.last_raw_partial = raw_text
            self.active["text"] = text
            self.active["zipformer_raw_text"] = raw_text
            self.active["zipformer_text"] = text
            self.active["feedback_applied"] = applied
            self.event("partial", segment_id=self.segment_id, raw_text=raw_text, text=text,
                       postprocessed_text=text, feedback_applied=applied, seq=self.seq)
        if endpoint:
            self.finalize("endpoint")
        return changed, endpoint

    def finalize(self, reason: str):
        text = self.last_partial.strip()
        if text:
            item = {"segment_id": self.segment_id, "text": text, "zipformer_text": text,
                    "zipformer_raw_text": self.last_raw_partial, "feedback_applied": self.active.get("feedback_applied", []),
                    "status": "final", "source": "zipformer",
                    "start": round(self.segment_start_sample / SAMPLE_RATE, 3),
                    "end": round(len(self.audio) / SAMPLE_RATE, 3),
                    "_start": self.segment_start_sample}
            self.segments.append(item)
            persist_segment(self.id, item)
            self.event("final", segment_id=self.segment_id, raw_text=self.last_raw_partial, text=text,
                       postprocessed_text=text, feedback_applied=item["feedback_applied"], reason=reason)
        self.recognizer.reset(self.stream)
        self.segment_id += 1
        self.segment_start_sample = len(self.audio)
        self.active = {"segment_id": self.segment_id, "text": "", "status": "partial"}
        self.last_partial = ""
        self.last_raw_partial = ""

    def flush(self):
        self.decode()
        if self.last_partial:
            self.finalize("stop")
        self.finished = True

    def payload(self, event: str):
        visible = [{k: v for k, v in item.items() if not k.startswith("_")} for item in self.segments]
        return {"event": event, "session_id": self.id, "segment": self.active,
                "segments": visible, "diagnostics": self.trace[-40:],
                "vocab_version": self.vocab_version, "decoding_method": "modified_beam_search",
                "hotwords": self.hotword_snapshot, "feedback_rules": self.rule_snapshot, "scene": {"id": self.scene_id, **self.scene},
                "audio_seconds": round(len(self.audio) / SAMPLE_RATE, 3)}

    def segment_samples(self, segment_id: int) -> np.ndarray:
        index = next(i for i, item in enumerate(self.segments) if item["segment_id"] == segment_id)
        end = len(self.audio) if index + 1 == len(self.segments) else self.segments[index + 1].get("_start", len(self.audio))
        return self.audio[self.segments[index].get("_start", 0):end].copy()


async def refine_session_in_background(session: StreamSession):
    """Runs after the WebSocket is closed; it may only persist results for its own session."""
    try:
        async with speaker_lock:
            diarization = await asyncio.get_running_loop().run_in_executor(decode_pool, diarize_samples, session.audio)
        assign_speakers(session.segments, diarization)
        for item in session.segments:
            persist_segment(session.id, item)
    except Exception:
        LOG.exception("speaker diarization failed for session %s; transcript remains usable without labels", session.id)
    for item in session.segments:
        samples = session.segment_samples(item["segment_id"])
        if not len(samples):
            continue
        try:
            async with small_lock:
                raw_refined, refined, applied = await asyncio.get_running_loop().run_in_executor(decode_pool, redo_small, samples, session.scene_id)
            if refined:
                item["small_raw_text"] = raw_refined
                item["small_text"] = refined
                item["small_feedback_applied"] = applied
                persist_segment(session.id, item)
                session.event("refined", segment_id=item["segment_id"], raw_text=raw_refined,
                              text=refined, postprocessed_text=refined, feedback_applied=applied)
        except Exception:
            LOG.exception("background refine failed for session %s segment %s", session.id, item["segment_id"])
    write_transcript(session.id)
    audio_path = write_recording(session.id, session.audio)
    await sync_to_nas_background(session.id, "realtime", audio_path)


async def refine_worker():
    while True:
        session = await refine_queue.get()
        try:
            await refine_session_in_background(session)
        finally:
            refine_queue.task_done()


def launch_background_refine(session: StreamSession):
    if refine_queue is None:
        raise RuntimeError("refine worker is not running")
    refine_queue.put_nowait(session)


@app.on_event("startup")
async def startup():
    global refine_queue, refine_worker_task
    init_db()
    refresh_hotwords()
    await asyncio.get_running_loop().run_in_executor(decode_pool, get_zipformer)
    refine_queue = asyncio.Queue()
    refine_worker_task = asyncio.create_task(refine_worker(), name="small-refine-worker")


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health():
    return {"ok": True, "streaming": True, "liveModel": ZIPFORMER_DIR.name,
            "finalModel": SMALL_MODEL, "finalModelName": WHISPER_MODEL_LABEL, "sampleRate": SAMPLE_RATE, "storage": "Pi 5 SQLite (vocabulary, history, transcripts)",
            "hotwords": HOTWORDS_FILE.read_text().splitlines() if HOTWORDS_FILE.exists() else [],
            "decodingMethod": "modified_beam_search", "feedbackRules": len(feedback_rules())}


@app.get("/api/scenes")
def get_scenes():
    return {"default": "business", "items": [{"id": key, **value} for key, value in SCENE_VOCABS.items()]}


@app.get("/api/version")
def version():
    return {"version": APP_VERSION, "buildDate": APP_BUILD_DATE,
            "changes": ["新增五類場景詞庫下拉選單", "即時錄音與音檔匯入皆套用所選場景", "網站左下角顯示版本紀錄"]}


@app.get("/api/vocab")
def get_vocab(scene_id: str = "business"):
    scene_id, scene = scene_info(scene_id)
    items = list_vocab(scene_id)
    rules = feedback_rules(scene_id)
    for item in items:
        item["feedback_rules"] = [rule for rule in rules if rule["vocab_id"] == item["id"]]
    return {"scene": {"id": scene_id, **scene}, "items": items}


def support_for(term: str) -> str:
    return "realtime_hotword" if term.strip() == "設備" else "background_only"


@app.post("/api/vocab")
def create_vocab(item: VocabInput):
    term = item.correct_term.strip()
    if not term:
        raise HTTPException(422, "correct_term is required")
    with db() as conn:
        try:
            conn.execute("""INSERT INTO company_vocab
              (correct_term, pronunciations, contexts, active, realtime_support, scene_id, updated_at)
              VALUES (?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)""",
              (term, item.pronunciations.strip(), item.contexts.strip(), int(item.active), support_for(term), item.scene_id if item.scene_id in SCENE_VOCABS else "all"))
        except sqlite3.IntegrityError:
            raise HTTPException(409, "term already exists")
    refresh_hotwords()
    audit_vocab_change("create_term", None, item.model_dump())
    return {"ok": True, "items": list_vocab()}


@app.post("/api/vocab/rules")
def create_feedback_rule(item: FeedbackRuleInput):
    term, wrong, correct = item.correct_term.strip(), item.wrong_text.strip(), item.correct_text.strip()
    if not term or not wrong or not correct:
        raise HTTPException(422, "correct_term, wrong_text and correct_text are required")
    with db() as conn:
        vocab = conn.execute("SELECT id FROM company_vocab WHERE correct_term=?", (term,)).fetchone()
        if not vocab:
            raise HTTPException(404, "company term not found")
        conn.execute("""INSERT INTO vocab_feedback_rules
          (vocab_id, wrong_text, correct_text, contexts, active, updated_at) VALUES (?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
          ON CONFLICT(vocab_id, wrong_text, correct_text, contexts) DO UPDATE SET active=excluded.active, updated_at=CURRENT_TIMESTAMP""",
          (vocab["id"], wrong, correct, item.contexts.strip(), int(item.active)))
    audit_vocab_change("upsert_feedback_rule", vocab["id"], item.model_dump())
    return {"ok": True, "rule": {"correct_term": term, "wrong_text": wrong, "correct_text": correct, "contexts": item.contexts.strip()}}


@app.put("/api/vocab/{vocab_id}")
def update_vocab(vocab_id: int, item: VocabInput):
    term = item.correct_term.strip()
    if not term:
        raise HTTPException(422, "correct_term is required")
    with db() as conn:
        found = conn.execute("""UPDATE company_vocab SET correct_term=?, pronunciations=?, contexts=?, active=?,
          realtime_support=?, updated_at=CURRENT_TIMESTAMP WHERE id=?""",
          (term, item.pronunciations.strip(), item.contexts.strip(), int(item.active), support_for(term), vocab_id))
        if not found.rowcount:
            raise HTTPException(404, "term not found")
    refresh_hotwords()
    audit_vocab_change("update_term", vocab_id, item.model_dump())
    return {"ok": True, "items": list_vocab()}


@app.post("/api/vocab/{vocab_id}/toggle")
def toggle_vocab(vocab_id: int):
    with db() as conn:
        found = conn.execute("""UPDATE company_vocab SET active=CASE active WHEN 1 THEN 0 ELSE 1 END,
          updated_at=CURRENT_TIMESTAMP WHERE id=?""", (vocab_id,))
        if not found.rowcount:
            raise HTTPException(404, "term not found")
    refresh_hotwords()
    audit_vocab_change("toggle_term", vocab_id, {})
    return {"ok": True, "items": list_vocab()}


@app.post("/api/vocab/import")
async def import_vocab(file: UploadFile = File(...)):
    import csv
    try:
        rows = list(csv.DictReader((await file.read()).decode("utf-8-sig").splitlines()))
    except UnicodeDecodeError:
        raise HTTPException(415, "CSV must be UTF-8")
    inserted = 0
    with db() as conn:
        for row in rows:
            term = (row.get("correct_term") or row.get("正確詞") or "").strip()
            if not term:
                continue
            conn.execute("""INSERT INTO company_vocab
              (correct_term, pronunciations, contexts, active, realtime_support, updated_at)
              VALUES (?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
              ON CONFLICT(correct_term) DO UPDATE SET pronunciations=excluded.pronunciations,
              contexts=excluded.contexts, active=excluded.active, updated_at=CURRENT_TIMESTAMP""",
              (term, (row.get("pronunciations") or row.get("常用念法") or "").strip(),
               (row.get("contexts") or row.get("適用情境") or "").strip(),
               int(str(row.get("active", "1")).lower() not in ("0", "false", "停用")), support_for(term)))
            inserted += 1
    refresh_hotwords()
    audit_vocab_change("import_csv", None, {"imported": inserted})
    return {"ok": True, "imported": inserted, "items": list_vocab()}


@app.get("/api/corrections")
def get_corrections(limit: int = 100):
    with db() as conn:
        rows = conn.execute("SELECT * FROM corrections ORDER BY id DESC LIMIT ?", (max(1, min(limit, 500)),)).fetchall()
    return {"items": [dict(row) for row in rows]}


@app.get("/api/sessions/{session_id}")
def get_session_audit(session_id: str):
    with db() as conn:
        row = conn.execute("SELECT * FROM session_audit WHERE session_id=?", (session_id,)).fetchone()
    if not row:
        raise HTTPException(404, "session audit not found")
    value = dict(row)
    for key in ("hotwords_json", "rules_json", "events_json"):
        value[key.removesuffix("_json")] = json.loads(value.pop(key))
    return value


@app.get("/api/transcripts")
def get_transcripts(limit: int = 20):
    with db() as conn:
        sessions = conn.execute("SELECT * FROM session_audit ORDER BY started_at DESC LIMIT ?", (max(1, min(limit, 100)),)).fetchall()
        result = []
        for row in sessions:
            item = dict(row)
            item["segments"] = [dict(segment) for segment in conn.execute(
                "SELECT * FROM session_segments WHERE session_id=? ORDER BY segment_id", (item["session_id"],))]
            result.append(item)
    return {"items": result}


@app.get("/api/transcripts/{session_id}/export.txt")
def export_transcript(session_id: str):
    with db() as conn:
        if not conn.execute("SELECT 1 FROM session_audit WHERE session_id=?", (session_id,)).fetchone():
            raise HTTPException(404, "transcript not found")
    path = TRANSCRIPT_DIR / f"{session_id}.txt"
    if not path.is_file():
        write_transcript(session_id)
    if not path.is_file():
        raise HTTPException(404, "transcript not found")
    return FileResponse(path, media_type="text/plain; charset=utf-8", filename=f"逐字稿_{session_id}.txt")


@app.get("/api/vocab/history")
def vocab_history(limit: int = 100):
    with db() as conn:
        rows = conn.execute("SELECT * FROM vocab_change_log ORDER BY id DESC LIMIT ?", (max(1, min(limit, 500)),)).fetchall()
    return {"items": [{**dict(row), "detail": json.loads(row["detail_json"])} for row in rows]}


@app.get("/api/term-metrics")
def term_metrics():
    with db() as conn:
        rows = conn.execute("""SELECT suggested_term, test_phase, zipformer_text, small_text
          FROM corrections WHERE suggested_term IS NOT NULL AND suggested_term != ''""").fetchall()
    groups = {}
    for row in rows:
        term, phase = row["suggested_term"], row["test_phase"] or "unlabeled"
        item = groups.setdefault((term, phase), {"term": term, "phase": phase, "samples": 0, "zipformer_hits": 0, "small_hits": 0})
        item["samples"] += 1
        item["zipformer_hits"] += int(term.lower() in clean(row["zipformer_text"]).lower())
        item["small_hits"] += int(term.lower() in clean(row["small_text"]).lower())
    for item in groups.values():
        item["zipformer_rate"] = round(item["zipformer_hits"] / item["samples"], 3)
        item["small_rate"] = round(item["small_hits"] / item["samples"], 3)
    return {"items": sorted(groups.values(), key=lambda x: (x["term"], x["phase"]))}


@app.post("/api/corrections")
def save_correction(item: CorrectionInput):
    corrected = item.corrected_text.strip()
    if not corrected:
        raise HTTPException(422, "corrected_text is required")
    with db() as conn:
        conn.execute("""INSERT INTO corrections
          (session_id, segment_id, zipformer_text, small_text, corrected_text, suggested_term, test_phase)
          VALUES (?, ?, ?, ?, ?, ?, ?)""",
          (item.session_id, item.segment_id, item.zipformer_text, item.small_text, corrected,
           item.suggested_term, item.test_phase.strip()))
        conn.execute("UPDATE session_segments SET manual_text=?, updated_at=CURRENT_TIMESTAMP WHERE session_id=? AND segment_id=?",
                     (corrected, item.session_id, item.segment_id))
    write_transcript(item.session_id)
    return {"ok": True}


@app.post("/api/transcribe")
async def transcribe(file: UploadFile = File(...), scene_id: str = "business"):
    """Import a short audio file as its own persistent transcript session."""
    filename = Path(file.filename or "").name
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_AUDIO_SUFFIXES:
        raise HTTPException(415, "僅支援 .mp3、.aac、.opus、.m4a 音檔")

    path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp:
            path = Path(temp.name)
            received = 0
            while chunk := await file.read(1024 * 1024):
                received += len(chunk)
                if received > MAX_UPLOAD_BYTES:
                    raise HTTPException(413, "音檔過大（上限 150 MB）")
                temp.write(chunk)
        if not path.stat().st_size:
            raise HTTPException(422, "音檔不可為空白")
        try:
            duration = await asyncio.get_running_loop().run_in_executor(decode_pool, probe_audio_duration, path)
        except Exception as exc:
            raise HTTPException(422, f"無法讀取音檔：{exc}") from exc
        if duration > MAX_UPLOAD_SECONDS:
            raise HTTPException(422, "音檔時長超過 60 分鐘上限")

        session_id = uuid.uuid4().hex[:12]
        RECORDING_DIR.mkdir(parents=True, exist_ok=True)
        stored_audio = RECORDING_DIR / f"{session_id}{suffix}"
        shutil.copy2(path, stored_audio)
        vocab_version, _, rules, hotwords, scene_id, scene = vocabulary_snapshot(scene_id)
        with db() as conn:
            conn.execute("""INSERT INTO session_audit
              (session_id, vocab_version, decoding_method, hotwords_json, rules_json, events_json, scene_id, scene_label)
              VALUES (?, ?, ?, ?, ?, ?, ?, ?)""", (session_id, vocab_version, f"uploaded_file_whisper_{WHISPER_MODEL_LABEL}",
              json.dumps(hotwords, ensure_ascii=False), json.dumps(rules, ensure_ascii=False), json.dumps([{
                  "event": "uploaded_audio", "filename": filename, "durationSeconds": round(duration, 3),
                  "contentType": file.content_type or "", "serverAt": round(time.time() * 1000), "scene": scene["label"],
              }], ensure_ascii=False), scene_id, scene["label"]))
        async with small_lock:
            decoded = await asyncio.get_running_loop().run_in_executor(decode_pool, transcribe_uploaded_file, path, scene_id)
        try:
            async with speaker_lock:
                diarization = await asyncio.get_running_loop().run_in_executor(decode_pool, diarize_samples, decode_audio_samples(path))
            assign_speakers(decoded, diarization)
        except Exception:
            LOG.exception("speaker diarization failed for uploaded file %s", filename)
        items = []
        for number, value in enumerate(decoded, start=1):
            item = {"segment_id": number, "status": "final", "source": "uploaded_audio",
                    "zipformer_raw_text": "", "zipformer_text": "", "small_raw_text": value["raw"],
                    "small_text": value["text"], "feedback_applied": value["feedback_applied"],
                    "start": value["start"], "end": value["end"], "speaker_id": value.get("speaker_id")}
            persist_segment(session_id, item)
            items.append(item)
        with db() as conn:
            events = [{"event": "uploaded_audio", "filename": filename, "durationSeconds": round(duration, 3),
                       "contentType": file.content_type or "", "serverAt": round(time.time() * 1000)},
                      {"event": "final", "source": "uploaded_audio", "segments": len(items),
                       "serverAt": round(time.time() * 1000)}]
            conn.execute("UPDATE session_audit SET events_json=? WHERE session_id=?",
                         (json.dumps(events, ensure_ascii=False), session_id))
        write_transcript(session_id)
        asyncio.create_task(sync_to_nas_background(session_id, "uploaded", stored_audio))
        return {"ok": True, "event": "final", "source": "uploaded_audio", "session_id": session_id,
                "filename": filename, "durationSeconds": round(duration, 3), "segments": items,
                "vocab_version": vocab_version, "scene": {"id": scene_id, **scene}, "diagnostics": events}
    finally:
        if path is not None:
            path.unlink(missing_ok=True)


@app.websocket("/api/stream")
async def stream(websocket: WebSocket):
    await websocket.accept()
    try:
        async with zipformer_lock:
            session = StreamSession(websocket.query_params.get("scene_id", "business"))
        await websocket.send_json(session.payload("ready"))
        pending_meta = {}
        while True:
            message = await websocket.receive()
            if message.get("text"):
                command = json.loads(message["text"])
                if command.get("type") == "audio":
                    pending_meta = command
                elif command.get("type") == "stop":
                    async with zipformer_lock:
                        session.flush()
                    await websocket.send_json(session.payload("final"))
                    launch_background_refine(session)
                    # Explicitly complete the WebSocket lifecycle so the browser can start a fresh session.
                    await websocket.close(code=1000)
                    break
            elif message.get("bytes") is not None:
                async with zipformer_lock:
                    session.accept(message["bytes"], pending_meta)
                    changed, endpoint = session.decode()
                if changed or endpoint:
                    await websocket.send_json(session.payload("final" if endpoint else "partial"))
    except WebSocketDisconnect:
        return
    except Exception as exc:
        LOG.exception("stream failed")
        await websocket.send_json({"event": "error", "detail": str(exc)})
        await websocket.close(code=1011)
