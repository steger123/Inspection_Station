"""
Paperless Inspection Station — Flask backend  (v2 + voice input)
Converted from PyQt6 insp_v4.py
Voice: faster-whisper base.en, CPU int8 quantisation (AMD Ryzen 7000)
"""

import io
import math
import re
import tempfile
import os
import logging
from dataclasses import dataclass
from enum import Enum
from flask import Flask, jsonify, request, render_template, session

# ── faster-whisper — loaded ONCE at startup ───────────────────────────────────
from faster_whisper import WhisperModel

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

log.info("Loading faster-whisper base.en (int8, CPU) — first run downloads ~150 MB …")
_whisper = WhisperModel(
    "base.en",
    device="cpu",
    compute_type="int8",   # fastest on Ryzen; use "float32" if you hit issues
    num_workers=2,         # two parallel decode workers — good for Ryzen 7000
)
log.info("faster-whisper ready.")

# ── Flask app ─────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = "insp_v4_secret_key_2025"

# ── Validation ────────────────────────────────────────────────────────────────
_MEAS_REGEX     = re.compile(r"^[+-]?\d{1,6}(\.\d{1,4})?$")
_MEAS_RANGE_MIN = -9_999.0
_MEAS_RANGE_MAX =  9_999.0

# ── SPC constants ─────────────────────────────────────────────────────────────
SPC_MIN_PARTS = 5
CPK_GREEN     = 1.33
CPK_AMBER     = 1.00

# ── Inspection state machine ──────────────────────────────────────────────────
class InspectionState(str, Enum):
    READY       = "READY"
    IN_PROGRESS = "IN_PROGRESS"
    COMPLETED   = "COMPLETED"


# ── Feature spec (static plan) ────────────────────────────────────────────────
@dataclass(frozen=True)
class Feature:
    row:        int
    name:       str
    instrument: str
    nominal:    float
    lsl:        float
    usl:        float

    def evaluate(self, value: float) -> bool:
        return self.lsl <= value <= self.usl


PLAN_DATA = [
    ("Diameter", "Micrometer", 10.000, -0.100, +0.100),
    ("Length",   "Digital Verinier",    60.000, -0.500, +0.500),
    ("Width",    "Digital Verinier",    20.000, -0.300, +0.300),
    ("Depth",    "Digital Verinier",       5.000, -0.200, +0.200),
]

FEATURES: list[Feature] = []
for _row, (_name, _instr, _nom, _min_tol, _max_tol) in enumerate(PLAN_DATA):
    _lsl = _nom + _min_tol
    _usl = _nom + _max_tol
    FEATURES.append(Feature(row=_row, name=_name, instrument=_instr,
                             nominal=_nom, lsl=_lsl, usl=_usl))


# ── SPC stats ─────────────────────────────────────────────────────────────────
def _spc_stats(values: list[float], lsl: float, usl: float) -> dict:
    n = len(values)
    mean = sum(values) / n if n else 0.0
    if n < 2:
        std_dev = cp = cpk = None
    else:
        std_dev = math.sqrt(sum((x - mean) ** 2 for x in values) / (n - 1))
        if std_dev == 0:
            cp = cpk = None
        else:
            cp  = (usl - lsl) / (6.0 * std_dev)
            cpu = (usl - mean) / (3.0 * std_dev)
            cpl = (mean - lsl) / (3.0 * std_dev)
            cpk = min(cpu, cpl)
    return dict(n=n, mean=mean, std_dev=std_dev, cp=cp, cpk=cpk)


# ── Spoken-to-number cleanup ──────────────────────────────────────────────────
_WORD_MAP = {
    'zero':'0','one':'1','two':'2','three':'3','four':'4',
    'five':'5','six':'6','seven':'7','eight':'8','nine':'9',
    'ten':'10','eleven':'11','twelve':'12','thirteen':'13',
    'fourteen':'14','fifteen':'15','sixteen':'16','seventeen':'17',
    'eighteen':'18','nineteen':'19','twenty':'20','thirty':'30',
    'forty':'40','fifty':'50','sixty':'60','seventy':'70',
    'eighty':'80','ninety':'90','hundred':'100',
    'oh':'0', 'o':'0',
}

def spoken_to_number(text: str) -> str | None:
    """
    Convert a Whisper transcript to a numeric string accepted by _validate().
    Handles:
      - Pure digits already:  "10.005"         → "10.005"
      - Spoken words:         "ten point zero zero five" → "10.005"
      - Negative:             "minus 5.02"     → "-5.020"
      - Plus sign:            "plus 10.01"     → "+10.01"
    Returns None if no valid numeric form is found.
    """
    t = text.strip().lower()

    # Sign words
    negative = bool(re.search(r'\b(minus|negative)\b', t))
    positive = bool(re.search(r'\b(plus|positive)\b', t))
    t = re.sub(r'\b(minus|negative|plus|positive)\b', '', t)

    # Decimal separator words
    t = re.sub(r'\s*(point|dot)\s*', '.', t)

    # Replace word → digit (longest first to avoid partial matches)
    for word, digit in sorted(_WORD_MAP.items(), key=lambda x: -len(x[0])):
        t = re.sub(rf'\b{word}\b', digit, t)

    # Keep only digits, dot, space
    t = re.sub(r'[^\d.\s]', '', t).strip()
    if not t:
        return None

    # Reassemble around decimal point if present
    if '.' in t:
        left, _, right = t.partition('.')
        left  = ''.join(left.split())
        right = ''.join(right.split())
        t = f"{left or '0'}.{right}"
    else:
        t = ''.join(t.split())

    sign   = '-' if negative else ('+' if positive else '')
    result = sign + t

    if _MEAS_REGEX.match(result):
        return result
    return None


# ── Measurement validation ────────────────────────────────────────────────────
def _validate(raw: str) -> float | None:
    raw = raw.strip().replace(",", ".")
    if not _MEAS_REGEX.match(raw):
        return None
    value = float(raw)
    if not (_MEAS_RANGE_MIN < value < _MEAS_RANGE_MAX):
        return None
    return value


# ── Session helpers ───────────────────────────────────────────────────────────
def _init_session() -> None:
    session["state"]           = InspectionState.READY.value
    session["current_row"]     = 0
    session["parts_completed"] = 0
    session["last_measured"]   = 0.0
    session["rows"]            = [{"measured": None, "result": None} for _ in FEATURES]
    session["spc_values"]      = [[] for _ in FEATURES]
    session.modified = True


def _init_session_keep_spc() -> None:
    spc_values      = session.get("spc_values",      [[] for _ in FEATURES])
    parts_completed = session.get("parts_completed", 0)
    _init_session()
    session["spc_values"]      = spc_values
    session["parts_completed"] = parts_completed
    session.modified = True


def _session_to_client() -> dict:
    rows_out = []
    for i, feat in enumerate(FEATURES):
        r = session["rows"][i]
        rows_out.append({
            "nr":         i + 1,
            "name":       feat.name,
            "instrument": feat.instrument,
            "nominal":    f"{feat.nominal:.3f}",
            "lsl":        f"{feat.lsl:.3f}",
            "usl":        f"{feat.usl:.3f}",
            "min_tol":    f"{feat.lsl - feat.nominal:+.3f}",
            "max_tol":    f"{feat.usl - feat.nominal:+.3f}",
            "measured":   r["measured"],
            "result":     r["result"],
        })

    spc_rows = []
    spc_values: list[list[float]] = session.get("spc_values", [[] for _ in FEATURES])
    for i, feat in enumerate(FEATURES):
        stats = _spc_stats(spc_values[i], feat.lsl, feat.usl)
        cpk   = stats["cpk"]
        if cpk is None:
            status, status_class = "Insufficient data", "nodata"
        elif cpk >= CPK_GREEN:
            status, status_class = "● Capable",   "capable"
        elif cpk >= CPK_AMBER:
            status, status_class = "▲ Marginal",  "marginal"
        else:
            status, status_class = "✘ Incapable", "incapable"
        spc_rows.append({
            "name":       feat.name,
            "n":          stats["n"],
            "mean":       f"{stats['mean']:.3f}"    if stats["n"] >= 1            else "—",
            "std_dev":    f"{stats['std_dev']:.3f}" if stats["std_dev"] is not None else "—",
            "cp":         f"{stats['cp']:.2f}"      if stats["cp"]  is not None   else "—",
            "cpk":        f"{stats['cpk']:.2f}"     if stats["cpk"] is not None   else "—",
            "status":     status,
            "status_cls": status_class,
        })

    return {
        "state":           session["state"],
        "current_row":     session["current_row"],
        "parts_completed": session["parts_completed"],
        "last_measured":   session["last_measured"],
        "rows":            rows_out,
        "spc_rows":        spc_rows,
        "spc_visible":     session["parts_completed"] >= SPC_MIN_PARTS,
    }


# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    if "state" not in session:
        _init_session()
    return render_template("index.html")


@app.route("/api/state")
def api_state():
    if "state" not in session:
        _init_session()
    return jsonify(_session_to_client())


@app.route("/api/record", methods=["POST"])
def api_record():
    if "state" not in session:
        _init_session()

    data = request.get_json(force=True)
    raw  = str(data.get("measurement", "")).strip()

    value = _validate(raw)
    if value is None:
        return jsonify({
            "ok":    False,
            "error": (f'"{raw}" is not valid. '
                      f'Expected a number between {_MEAS_RANGE_MIN} and '
                      f'{_MEAS_RANGE_MAX} mm with up to 4 decimal places (e.g. 10.050).'),
        })

    current = session["current_row"]
    if current >= len(FEATURES):
        return jsonify({"ok": False, "error": "Inspection plan already completed."})

    if session["state"] == InspectionState.READY.value:
        session["state"] = InspectionState.IN_PROGRESS.value

    session["last_measured"] = round(value, 3)

    feature = FEATURES[current]
    passed  = feature.evaluate(value)

    rows = session["rows"]
    rows[current]["measured"] = f"{value:.3f}"
    rows[current]["result"]   = "OK" if passed else "NOK"
    session["rows"] = rows

    verdict = None

    if current < len(FEATURES) - 1:
        session["current_row"] = current + 1
    else:
        session["state"] = InspectionState.COMPLETED.value

        spc_values: list[list[float]] = session["spc_values"]
        for i, row in enumerate(session["rows"]):
            if row["measured"] is not None and row["result"] in ("OK", "NOK"):
                spc_values[i].append(float(row["measured"]))
        session["spc_values"] = spc_values

        session["parts_completed"] = session.get("parts_completed", 0) + 1
        all_ok = all(r["result"] == "OK" for r in session["rows"])
        verdict = {
            "passed":      all_ok,
            "part_number": session["parts_completed"],
            "message":     ("All features passed. Part is ACCEPTED."
                            if all_ok else
                            "One or more features failed. Part is REJECTED."),
        }

    session.modified = True
    payload = _session_to_client()
    payload["ok"]            = True
    payload["last_result"]   = rows[current]["result"]
    payload["last_measured"] = f"{value:.3f}"
    if verdict:
        payload["verdict"] = verdict
    return jsonify(payload)


@app.route("/api/skip", methods=["POST"])
def api_skip():
    if "state" not in session:
        _init_session()

    if session["state"] == InspectionState.COMPLETED.value:
        _init_session_keep_spc()
    else:
        cur = session["current_row"]
        if cur < len(FEATURES) - 1:
            session["current_row"] = cur + 1
        session["last_measured"] = 0.0
        session["state"]         = InspectionState.IN_PROGRESS.value
        session.modified         = True

    return jsonify({"ok": True, **_session_to_client()})


# ── Delete / clear current cell ──────────────────────────────────────────────
@app.route("/api/delete", methods=["POST"])
def api_delete():
    """
    Voice command: DELETE

    Behaviour:
      • Current cell has a value  → clear measured + result, stay on same row.
      • Current cell is empty     → step back one row, clear that row's value,
                                    make it the active row.
      • Already on row 0 AND empty → do nothing (nowhere to go back).

    Response: { "ok": true, "action": "cleared"|"went_back"|"nothing", ...state }
    """
    if "state" not in session:
        _init_session()

    # A completed inspection must be reset before anything else can be deleted.
    if session["state"] == InspectionState.COMPLETED.value:
        return jsonify({
            "ok":    False,
            "error": "Inspection is completed. Start a new part before deleting.",
            **_session_to_client(),
        })

    current = session["current_row"]
    rows    = session["rows"]

    if rows[current]["measured"] is not None:
        # ── Case 1: current cell has a value — clear it, stay here ───────────
        rows[current]["measured"] = None
        rows[current]["result"]   = None
        session["rows"]           = rows
        session["last_measured"]  = 0.0
        # If this was the very first row and it's now empty, reset to READY
        if current == 0:
            session["state"] = InspectionState.READY.value
        session.modified = True
        log.info("DELETE: cleared row %d, staying on same row.", current)
        return jsonify({"ok": True, "action": "cleared", **_session_to_client()})

    elif current > 0:
        # ── Case 2: current cell is empty — go back one row and clear it ─────
        prev = current - 1
        rows[prev]["measured"] = None
        rows[prev]["result"]   = None
        session["rows"]        = rows
        session["current_row"] = prev
        session["last_measured"] = 0.0
        session["state"]       = InspectionState.IN_PROGRESS.value
        session.modified = True
        log.info("DELETE: current row %d empty → went back to row %d and cleared it.", current, prev)
        return jsonify({"ok": True, "action": "went_back", **_session_to_client()})

    else:
        # ── Case 3: row 0 is already empty — nothing to delete ───────────────
        log.info("DELETE: row 0 is already empty, nothing to do.")
        return jsonify({"ok": True, "action": "nothing", **_session_to_client()})


# ── Voice transcription route ─────────────────────────────────────────────────
@app.route("/api/transcribe", methods=["POST"])
def api_transcribe():
    """
    Receive a WebM/WAV audio blob from the browser MediaRecorder,
    transcribe with faster-whisper base.en, clean up the transcript,
    and return the numeric string ready for the measurement input.

    Request:  multipart/form-data  field "audio"  (webm or wav blob)
    Response: { "ok": true,  "text": "10.005", "raw": "ten point zero zero five" }
           or { "ok": true,  "command": "DELETE", "raw": "delete" }
           or { "ok": false, "error": "…" }
    """
    if "audio" not in request.files:
        return jsonify({"ok": False, "error": "No audio file received."})

    audio_file = request.files["audio"]

    # Write to a named temp file — faster-whisper needs a real path
    suffix = ".webm" if "webm" in (audio_file.content_type or "") else ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp_path = tmp.name
        audio_file.save(tmp_path)

    try:
        segments, info = _whisper.transcribe(
            tmp_path,
            language="en",
            beam_size=1,          # fastest for short utterances
            best_of=1,
            temperature=0.0,      # deterministic — no creative guessing
            vad_filter=True,      # skip silence at start/end
            vad_parameters=dict(
                min_silence_duration_ms=300,
                speech_pad_ms=100,
            ),
            condition_on_previous_text=False,
            without_timestamps=True,
        )
        raw_text = " ".join(seg.text for seg in segments).strip()
        log.info("Whisper raw: %r", raw_text)

        # ── Command detection (checked before numeric conversion) ─────────────
        if re.search(r'\bdelete\b', raw_text, re.IGNORECASE):
            log.info("Voice command detected: DELETE")
            return jsonify({"ok": True, "command": "DELETE", "raw": raw_text})

        numeric = spoken_to_number(raw_text)
        if numeric is None:
            return jsonify({
                "ok":    False,
                "raw":   raw_text,
                "error": (f'Could not extract a number from "{raw_text}". '
                          f'Try saying e.g. "ten point zero zero five".'),
            })

        return jsonify({"ok": True, "text": numeric, "raw": raw_text})

    except Exception as exc:
        log.exception("Transcription error")
        return jsonify({"ok": False, "error": f"Transcription failed: {exc}"})

    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


if __name__ == "__main__":
    # threaded=True so the mic POST doesn't block other requests
    app.run(debug=True, port=5000, threaded=True)



