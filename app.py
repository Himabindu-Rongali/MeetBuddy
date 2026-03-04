import os
import tempfile
import traceback

# Suppress HuggingFace symlink warning on Windows (files still cache correctly)
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

# ── Ensure ffmpeg is on PATH (required by Whisper to decode audio) ───────────
_FFMPEG_BIN = r"C:\Users\dell\AppData\Local\Temp\WinGet\Gyan.FFmpeg.8.0.1\extracted\ffmpeg-8.0.1-full_build\bin"
if os.path.isdir(_FFMPEG_BIN) and _FFMPEG_BIN not in os.environ.get("PATH", ""):
    os.environ["PATH"] = _FFMPEG_BIN + os.pathsep + os.environ["PATH"]

from faster_whisper import WhisperModel
from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# ── Model name mapping: frontend label → Whisper model id ───────
MODEL_MAP = {
    "whisper medium":   "medium",
    "whisper large v3": "large-v3",
}
DEFAULT_MODEL = os.environ.get("WHISPER_MODEL", "medium")

# ── Quantization: int8 cuts RAM by ~4x, allowing large/large-v3 on CPU ──────
COMPUTE_TYPE = os.environ.get("WHISPER_COMPUTE_TYPE", "int8")

# ── Model cache: keep only ONE model loaded at a time to avoid OOM ───────
_model_cache: dict = {}

def get_model(name: str):
    if name not in _model_cache:
        # Evict any other loaded model first to free RAM before loading a new one
        for old_name in list(_model_cache.keys()):
            print(f"[MeetBuddy] Evicting model '{old_name}' from cache to free RAM...")
            del _model_cache[old_name]
        print(f"[MeetBuddy] Loading faster-whisper model '{name}' (compute={COMPUTE_TYPE})...")
        _model_cache[name] = WhisperModel(name, device="cpu", compute_type=COMPUTE_TYPE)
        print(f"[MeetBuddy] faster-whisper '{name}' ready.")
    return _model_cache[name]

# Pre-load the default model at startup (skip for large-v3 to save startup time)
if DEFAULT_MODEL != "large-v3":
    get_model(DEFAULT_MODEL)


# ── /transcribe ──────────────────────────────────────────────────
@app.route("/transcribe", methods=["POST"])
def transcribe():
    """Receive an audio blob and optional model name, run Whisper, return transcript."""
    if "audio" not in request.files:
        return jsonify({"error": "No audio file provided"}), 400

    # Resolve model: form field 'model' → mapped id → fallback to default
    raw = request.form.get("model", "").strip().lower()
    model_id = MODEL_MAP.get(raw, DEFAULT_MODEL)

    audio_file = request.files["audio"]
    suffix = ".webm"
    # On Windows, NamedTemporaryFile cannot be opened by a second process while
    # still held open, so we close it first before writing the uploaded data.
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp_path = tmp.name
    audio_file.save(tmp_path)

    try:
        model = get_model(model_id)
        # faster-whisper returns a generator of segments + info
        segments, _info = model.transcribe(tmp_path, beam_size=5)
        text = " ".join(seg.text for seg in segments).strip()
        return jsonify({"text": text, "model": model_id})
    except Exception as e:
        traceback.print_exc()          # prints full stack trace to server console
        return jsonify({"error": str(e)}), 500
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


# ── Health check ─────────────────────────────────────────────────
@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "loaded_models": list(_model_cache.keys())})


if __name__ == "__main__":
    app.run(debug=True, port=5000, use_reloader=False)
