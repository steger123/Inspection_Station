"""
Paperless Inspection Station — Flask backend  (v2 + voice input)
Converted from PyQt6 insp_v4.py
Voice: faster-whisper base.en, CPU int8 quantisation (AMD Ryzen 7000)
"""

import io
import json
import math
import re
import tempfile
import os
import logging
from datetime import date
from dataclasses import dataclass
from enum import Enum
from flask import Flask, jsonify, request, render_template, session, send_from_directory
import os, csv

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
INSPECTIONS_DIR = os.path.join(os.path.dirname(__file__), "inspections")
INSPECTORS_DIR = os.path.join(os.path.dirname(__file__), "inspectors")

# ── Flask app ─────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = "insp_v4_secret_key_2025"

# ── Inspections output folder (created next to app_flask.py if missing) ──────
INSPECTIONS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "inspections")
os.makedirs(INSPECTIONS_DIR, exist_ok=True)

# ── Persistent SPC store — survives browser/server restarts ──────────────────
SPC_FILE = os.path.join(INSPECTIONS_DIR, "_spc_store.json")

def _load_spc() -> dict:
    """
    Load persisted SPC data from disk.
    Returns a dict keyed by feature name:
      { "Diameter": [9.998, 10.001, ...], "Length": [...], ... }
    Returns empty dict if the file doesn't exist yet.
    """
    if not os.path.exists(SPC_FILE):
        return {}
    try:
        with open(SPC_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        log.warning("Could not read SPC store — starting fresh.")
        return {}

def _save_spc(spc_by_name: dict) -> None:
    """Persist SPC data dict to disk atomically."""
    try:
        tmp_path = SPC_FILE + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(spc_by_name, f)
        os.replace(tmp_path, SPC_FILE)
    except OSError:
        log.exception("Could not save SPC store.")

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
    IN_PROGRESS = "IN-PROGRESS"
    COMPLETED   = "COMPLETED"


# ── Feature spec (dynamic — loaded from plan file per session) ────────────────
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


def _parse_plan_file(filepath: str) -> list[Feature]:
    """
    Parse a plan .txt file into a list of Feature objects.

    Each line: Feature <sep> Instrument <sep> Nominal <sep> MinTol <sep> MaxTol
    Separator: tab or comma (auto-detected per line).
    Decimal:   dot or comma (comma replaced with dot before float conversion).
    Min/Max Tol are relative offsets from Nominal:
      LSL = Nominal + MinTol
      USL = Nominal + MaxTol

    Skips blank lines and lines that cannot be parsed.
    """
    features = []
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            lines = f.readlines()
    except OSError as exc:
        log.error("Cannot open plan file %s: %s", filepath, exc)
        return []

    for line in lines:
        line = line.strip()
        if not line:
            continue

        # Auto-detect separator: tab preferred, fall back to comma
        if "\t" in line:
            parts = line.split("\t")
        else:
            parts = line.split(",")

        parts = [p.strip() for p in parts]
        if len(parts) < 5:
            log.warning("Skipping malformed plan line: %r", line)
            continue

        name, instrument = parts[0], parts[1]

        # Normalise decimal separator: replace comma with dot in numeric fields
        try:
            nominal = float(parts[2].replace(",", "."))
            min_tol = float(parts[3].replace(",", "."))
            max_tol = float(parts[4].replace(",", "."))
        except ValueError:
            log.warning("Skipping line with non-numeric values: %r", line)
            continue

        lsl = round(nominal + min_tol, 6)
        usl = round(nominal + max_tol, 6)
        features.append(Feature(
            row=len(features),
            name=name,
            instrument=instrument,
            nominal=nominal,
            lsl=lsl,
            usl=usl,
        ))

    return features


def _session_features() -> list[Feature]:
    """
    Reconstruct Feature objects from session-stored feature dicts.
    Returns empty list if no features are in session.
    """
    raw = session.get("features", [])
    return [
        Feature(
            row=f["row"],
            name=f["name"],
            instrument=f["instrument"],
            nominal=f["nominal"],
            lsl=f["lsl"],
            usl=f["usl"],
        )
        for f in raw
    ]


def _features_to_session(features: list[Feature]) -> list[dict]:
    """Serialise Feature objects to plain dicts for session storage."""
    return [
        {
            "row":        f.row,
            "name":       f.name,
            "instrument": f.instrument,
            "nominal":    f.nominal,
            "lsl":        f.lsl,
            "usl":        f.usl,
        }
        for f in features
    ]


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
    """
    Full reset — clears everything including SPC (Option B).
    features list must already be set in session before calling,
    OR will default to empty list for a brand-new session.
    """
    features = _session_features()
    session["state"]           = InspectionState.READY.value
    session["current_row"]     = 0
    session["parts_completed"] = 0
    session["last_measured"]   = 0.0
    session["rows"]            = [{"measured": None, "result": None} for _ in features]
    session["spc_values"]      = [[] for _ in features]   # Option B: always reset SPC
    session["session_started"] = False
    session.modified = True


def _init_session_keep_spc() -> None:
    """Reset inspection rows but preserve SPC accumulation within same plan session."""
    features        = _session_features()
    spc_values      = session.get("spc_values", [[] for _ in features])
    parts_completed = session.get("parts_completed", 0)
    _init_session()
    session["spc_values"]      = spc_values
    session["parts_completed"] = parts_completed
    session["session_started"] = True   # keep tab unlocked for next part
    session.modified = True


def _session_to_client() -> dict:
    features = _session_features()
    rows_out = []
    for i, feat in enumerate(features):
        r = session["rows"][i] if i < len(session.get("rows", [])) else {"measured": None, "result": None}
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

    spc_rows   = []
    spc_values = session.get("spc_values", [[] for _ in features])
    for i, feat in enumerate(features):
        vals  = spc_values[i] if i < len(spc_values) else []
        stats = _spc_stats(vals, feat.lsl, feat.usl)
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
            "mean":       f"{stats['mean']:.3f}"    if stats["n"] >= 1             else "—",
            "std_dev":    f"{stats['std_dev']:.3f}" if stats["std_dev"] is not None else "—",
            "cp":         f"{stats['cp']:.2f}"      if stats["cp"]  is not None    else "—",
            "cpk":        f"{stats['cpk']:.2f}"     if stats["cpk"] is not None    else "—",
            "status":     status,
            "status_cls": status_class,
        })

    return {
        "state":            session["state"],
        "current_row":      session["current_row"],
        "parts_completed":  session["parts_completed"],
        "last_measured":    session["last_measured"],
        "rows":             rows_out,
        "spc_rows":         spc_rows,
        "spc_visible":      session["parts_completed"] >= SPC_MIN_PARTS,
        "session_started":  session.get("session_started", False),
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

    features = _session_features()
    if not features:
        return jsonify({"ok": False, "error": "No inspection plan loaded. Please click ▶ Start first."})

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
    if current >= len(features):
        return jsonify({"ok": False, "error": "Inspection plan already completed."})

    if session["state"] == InspectionState.READY.value:
        session["state"] = InspectionState.IN_PROGRESS.value

    session["last_measured"] = round(value, 3)

    feature = features[current]
    passed  = feature.evaluate(value)

    rows = session["rows"]
    rows[current]["measured"] = f"{value:.3f}"
    rows[current]["result"]   = "OK" if passed else "NOK"
    session["rows"] = rows

    verdict = None

    if current < len(features) - 1:
        session["current_row"] = current + 1
    else:
        session["state"] = InspectionState.COMPLETED.value

        spc_values: list[list[float]] = session["spc_values"]
        for i, row in enumerate(session["rows"]):
            if row["measured"] is not None and row["result"] in ("OK", "NOK"):
                spc_values[i].append(float(row["measured"]))
        session["spc_values"] = spc_values

        # Persist SPC to disk
        spc_by_name = {features[i].name: spc_values[i] for i in range(len(features))}
        _save_spc(spc_by_name)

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

    features = _session_features()
    if session["state"] == InspectionState.COMPLETED.value:
        _init_session_keep_spc()
    else:
        cur = session["current_row"]
        if cur < len(features) - 1:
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

        if re.search(r'\bskip\b', raw_text, re.IGNORECASE):
            log.info("Voice command detected: SKIP")
            return jsonify({"ok": True, "command": "SKIP", "raw": raw_text})

        if re.search(r'\bnew\b', raw_text, re.IGNORECASE):
            log.info("Voice command detected: NEW")
            return jsonify({"ok": True, "command": "NEW", "raw": raw_text})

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


# ── Load plan file data ───────────────────────────────────────────────────────
@app.route("/api/plan_data", methods=["POST"])
def api_plan_data():
    """
    Called before /api/start when the operator clicks ▶ Start.
    Reconstructs the filename from part_number + operation + part_name,
    reads and parses the .txt file from the plans/ folder,
    and returns the feature list.

    Body: { "part_number": "PN-001", "operation": "OP-010", "part_name": "BOLZEN" }

    Returns:
    {
      "ok": true,
      "filename": "PN-001_OP-010_BOLZEN.txt",
      "features": [
        {"row":0, "name":"Diameter", "instrument":"Micrometer",
         "nominal":10.0, "lsl":9.9, "usl":10.1},
        ...
      ]
    }
    """
    data        = request.get_json(force=True)
    part_number = str(data.get("part_number", "")).strip()
    operation   = str(data.get("operation",   "")).strip()
    part_name   = str(data.get("part_name",   "")).strip()

    filename = f"{part_number}_{operation}_{part_name}.txt"
    filepath = os.path.join(PLANS_DIR, filename)

    if not os.path.exists(filepath):
        return jsonify({"ok": False, "error": f"Plan file not found: {filename}"})

    features = _parse_plan_file(filepath)
    if not features:
        return jsonify({"ok": False, "error": f"Plan file is empty or could not be parsed: {filename}"})

    return jsonify({
        "ok":       True,
        "filename": filename,
        "features": _features_to_session(features),
    })


# ── Start inspection session ──────────────────────────────────────────────────
@app.route("/api/start", methods=["POST"])
def api_start():
    """
    Called after /api/plan_data when the operator clicks ▶ Start.

    Body: {
      "part_number": "PN-001",
      "operation":   "OP-010",
      "features":    [ {row, name, instrument, nominal, lsl, usl}, ... ]
    }

    Stores features + context in session, fully resets inspection state
    (SPC reset — Option B), resolves CSV filename counter.

    Returns: { "ok": true, "csv_filename": "me_PN-001_OP-010_2026-03-17_1.csv",
               "session_started": true }
    """
    data        = request.get_json(force=True)
    part_number = str(data.get("part_number", "unknown")).strip()
    operation   = str(data.get("operation",   "unknown")).strip()
    features_in = data.get("features", [])

    # Store features in session BEFORE _init_session so it can size rows/spc
    session["features"] = features_in

    # Full reset including SPC (Option B)
    _init_session()

    # Store context
    session["part_number"]    = part_number
    session["operation"]      = operation
    session["session_started"] = True

    # ── Resolve CSV counter ───────────────────────────────────────────────────
    today  = date.today().strftime("%Y-%m-%d")
    prefix = f"me_{part_number}_{operation}_{today}_"
    existing = [
        f for f in os.listdir(INSPECTIONS_DIR)
        if f.startswith(prefix) and f.endswith(".csv")
    ]
    counters = []
    for f in existing:
        stem = f[len(prefix):-4]
        if stem.isdigit():
            counters.append(int(stem))
    counter = (max(counters) + 1) if counters else 1

    csv_filename = f"{prefix}{counter}.csv"
    session["csv_filename"] = csv_filename
    session.modified = True

    log.info("Inspection started: %s %s → %s (%d features)",
             part_number, operation, csv_filename, len(features_in))
    return jsonify({
        "ok":             True,
        "csv_filename":   csv_filename,
        "session_started": True,
    })


# ── Save measured row to CSV ──────────────────────────────────────────────────
@app.route("/api/save_csv", methods=["POST"])
def api_save_csv():
    """
    Called automatically by the frontend when data.state === "COMPLETED".

    Appends one tab-separated row of measured values to the session's CSV file
    inside the inspections/ folder.  Each call = one completed part = one row.

    Row format (tab-separated, no header):
      9.998\t60.012\t19.995\t4.987

    Returns: { "ok": true, "csv_filename": "...", "row": "9.998\t60.012\t..." }
          or { "ok": false, "error": "…" }
    """
    if "state" not in session:
        return jsonify({"ok": False, "error": "No active inspection session."})

    if session.get("state") != "COMPLETED":
        return jsonify({"ok": False, "error": "Inspection is not completed yet."})

    csv_filename = session.get("csv_filename")
    if not csv_filename:
        return jsonify({"ok": False, "error": "No CSV filename in session. "
                                              "Please start inspection from inspPlans."})

    # Collect measured values in feature order
    measured_values = []
    for row in session.get("rows", []):
        val = row.get("measured")
        measured_values.append(val if val is not None else "")

    if not any(measured_values):
        return jsonify({"ok": False, "error": "No measured values to save."})

    csv_row = "\t".join(measured_values)
    csv_path = os.path.join(INSPECTIONS_DIR, csv_filename)

    try:
        with open(csv_path, "a", encoding="utf-8") as f:
            f.write(csv_row + "\n")
        log.info("CSV row appended → %s : %s", csv_filename, csv_row)
        return jsonify({"ok": True, "csv_filename": csv_filename, "row": csv_row})
    except OSError as exc:
        log.exception("Failed to write CSV")
        return jsonify({"ok": False, "error": f"File write error: {exc}"})


# ── Latest CSV for runChart ───────────────────────────────────────────────────
@app.route("/api/latest_csv", methods=["GET"])
def api_latest_csv():
    """
    Finds the most recently modified .csv file in the inspections/ folder,
    reads it, and returns its contents together with feature spec data so the
    frontend can draw one run chart per feature.

    Response:
    {
      "ok": true,
      "filename": "me_PN-001_OP-10_2026-03-17_1.csv",
      "features": [
        {"name": "Diameter", "nominal": 10.0, "lsl": 9.9, "usl": 10.1},
        ...
      ],
      "rows": [
        ["9.998", "60.012", "19.995", "4.987"],   ← part 1
        ["10.001", "59.998", "20.003", "5.001"],  ← part 2
        ...
      ]
    }
    or { "ok": false, "message": "No CSV files found." }
    """
    try:
        csv_files = [
            f for f in os.listdir(INSPECTIONS_DIR)
            if f.endswith(".csv")
        ]
    except OSError as exc:
        return jsonify({"ok": False, "message": f"Cannot read inspections folder: {exc}"})

    if not csv_files:
        return jsonify({"ok": False, "message": "No inspection data found. Complete an inspection first."})

    # Pick the most recently modified file
    csv_files_full = [os.path.join(INSPECTIONS_DIR, f) for f in csv_files]
    latest_path    = max(csv_files_full, key=os.path.getmtime)
    latest_name    = os.path.basename(latest_path)

    # Read rows — each line is tab-separated measured values
    rows = []
    try:
        with open(latest_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(line.split("\t"))
    except OSError as exc:
        return jsonify({"ok": False, "message": f"Cannot read file: {exc}"})

    if not rows:
        return jsonify({"ok": False, "message": "CSV file exists but contains no data yet."})

    # Build feature spec info from session features (same order as CSV columns)
    features = _session_features()
    features_out = [
        {
            "name":    feat.name,
            "nominal": feat.nominal,
            "lsl":     round(feat.lsl, 4),
            "usl":     round(feat.usl, 4),
        }
        for feat in features
    ]

    return jsonify({
        "ok":       True,
        "filename": latest_name,
        "features": features_out,
        "rows":     rows,
    })


# ── Plans folder ─────────────────────────────────────────────────────────────
PLANS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plans")
os.makedirs(PLANS_DIR, exist_ok=True)


# ── Scan plans folder and return parsed plan list ─────────────────────────────
@app.route("/api/plans", methods=["GET"])
def api_plans():
    """
    Scans the plans/ folder for .txt files.
    Filename format:  <PART_NUMBER>_<OPERATION>_<PART_NAME>.txt
    Example:          PN-002_OP-010_BRACKET.txt
      → part_number = "PN-002"
      → operation   = "OP-010"
      → part_name   = "BRACKET"

    Returns:
    {
      "ok": true,
      "plans": [
        {"nr": 1, "part_number": "PN-002", "operation": "OP-010", "part_name": "BRACKET"},
        ...
      ]
    }
    or { "ok": false, "message": "..." }
    """
    try:
        files = sorted([
            f for f in os.listdir(PLANS_DIR)
            if f.lower().endswith(".txt")
        ])
    except OSError as exc:
        return jsonify({"ok": False, "message": f"Cannot read plans folder: {exc}"})

    plans = []
    for i, fname in enumerate(files):
        stem   = fname[:-4]          # strip .txt
        parts  = stem.split("_", 2)  # split on _ max 2 times → 3 parts
        if len(parts) == 3:
            part_number, operation, part_name = parts
        elif len(parts) == 2:
            part_number, operation = parts
            part_name = ""
        else:
            part_number = stem
            operation   = ""
            part_name   = ""

        plans.append({
            "nr":          i + 1,
            "part_number": part_number.strip(),
            "operation":   operation.strip(),
            "part_name":   part_name.strip(),
        })

    return jsonify({"ok": True, "plans": plans})

@app.route("/api/inspection_files")
def api_inspection_files():
    """Return sorted list of CSV files in the inspections/ folder."""
    try:
        files = sorted(
            f for f in os.listdir(INSPECTIONS_DIR)
            if f.lower().endswith(".csv")
        )
        return jsonify({"ok": True, "files": files})
    except Exception as e:
        return jsonify({"ok": False, "message": str(e), "files": []})


@app.route("/api/inspection_csv")
def api_inspection_csv():
    filename = request.args.get("file", "")
    if not filename or ".." in filename or "/" in filename:
        return jsonify({"ok": False, "message": "Invalid filename."})

    path = os.path.join(INSPECTIONS_DIR, filename)
    if not os.path.isfile(path):
        return jsonify({"ok": False, "message": "File not found."})

    try:
        with open(path, newline="", encoding="utf-8") as f:
            reader = list(csv.reader(f, delimiter='\t'))   # ← TAB delimiter

        # Filter out completely empty rows
        data_rows = [row for row in reader if any(c.strip() for c in row)]

        if not data_rows:
            return jsonify({"ok": False, "message": "File has no data."})

        # Count columns from the widest row
        num_cols = max(len(row) for row in data_rows)

        # Build one feature entry per column
        features = [{"name": f"Feature {i + 1}", "nominal": None,
                     "lsl": None, "usl": None}
                    for i in range(num_cols)]

        return jsonify({"ok": True, "filename": filename,
                        "features": features, "rows": data_rows})
    except Exception as e:
        return jsonify({"ok": False, "message": str(e)})


@app.route("/api/inspectors")
def api_inspectors():
    """Return sorted list of image files in the inspectors/ folder."""
    try:
        allowed = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp"}
        files = sorted(
            f for f in os.listdir(INSPECTORS_DIR)
            if os.path.splitext(f)[1].lower() in allowed
        )
        return jsonify({"ok": True, "files": files})
    except Exception as e:
        return jsonify({"ok": False, "files": [], "message": str(e)})


@app.route("/inspectors/<path:filename>")
def serve_inspector_image(filename):
    """Serve an image file from the inspectors/ folder."""
    return send_from_directory(INSPECTORS_DIR, filename)


# ── Inspector name recognition via voice ──────────────────────────────────────
@app.route("/api/transcribe_name", methods=["POST"])
def api_transcribe_name():
    """
    Accepts a recorded audio blob, transcribes it with faster-whisper,
    then tries to find a matching image file in the inspectors/ folder.

    Matching logic (case-insensitive, tolerant of spaces/underscores/dashes):
      - File stem (filename without extension) is normalised to lowercase words.
      - Transcript is cleaned to lowercase words.
      - A match is found when ALL words in the transcript appear in the stem
        (order-independent), OR the stem contains the full transcript as a
        contiguous substring after normalisation.

    Returns:
      { "ok": true,  "name": "John Smith", "image_url": "/inspectors/John_Smith.jpg" }
      { "ok": false, "error": "No operator found in the database" }
      { "ok": false, "error": "Could not transcribe audio." }
    """
    if "audio" not in request.files:
        return jsonify({"ok": False, "error": "No audio file received."})

    audio_file = request.files["audio"]
    suffix = ".webm"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        audio_file.save(tmp.name)
        tmp_path = tmp.name

    try:
     #   segments, _ = _whisper.transcribe(tmp_path, beam_size=5)
        segments, info = _whisper.transcribe(
            tmp_path,
            language="en",
            beam_size=1,          # 1 fastest for short utterances
            best_of=1,
            temperature=0.0,      # deterministic — no creative guessing
            vad_filter=True,      # skip silence at start/end
            vad_parameters=dict(
                min_silence_duration_ms=500,
                speech_pad_ms=200,
            ),
            condition_on_previous_text=False,
            without_timestamps=True,
        )

        transcript = " ".join(seg.text for seg in segments).strip()
        log.info("Inspector name transcript: %r", transcript)
    except Exception as exc:
        log.exception("Transcription failed")
        return jsonify({"ok": False, "error": f"Transcription error: {exc}"})
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass

    if not transcript:
        return jsonify({"ok": False, "error": "Could not transcribe audio."})

    # Normalise transcript: lowercase, keep only letters and spaces
    def normalise(text: str) -> str:
        return re.sub(r"[^a-z\s]", "", text.lower()).split()

    transcript_words = normalise(transcript)
    if not transcript_words:
        return jsonify({"ok": False, "error": "Could not understand the name spoken."})

    # Scan inspectors folder for image files
    allowed_ext = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp"}
    try:
        candidates = [
            f for f in os.listdir(INSPECTORS_DIR)
            if os.path.splitext(f)[1].lower() in allowed_ext
        ]
    except OSError:
        return jsonify({"ok": False, "error": "Cannot read inspectors folder."})

    best_match = None
    for filename in candidates:
        stem = os.path.splitext(filename)[0]
        stem_words = normalise(stem)
        # Match: every spoken word must appear in the stem words
        if all(w in stem_words for w in transcript_words):
            best_match = filename
            break
        # Fallback: contiguous substring match on joined words
        stem_joined       = " ".join(stem_words)
        transcript_joined = " ".join(transcript_words)
        if transcript_joined and transcript_joined in stem_joined:
            best_match = filename
            break

    if not best_match:
        return jsonify({"ok": False, "error": "No operator found in the database"})

    # Build a display name from the file stem (replace _ and - with spaces, title-case)
    display_name = re.sub(r"[_\-]+", " ", os.path.splitext(best_match)[0]).strip().title()

    return jsonify({
        "ok":        True,
        "name":      display_name,
        "image_url": f"/inspectors/{best_match}",
        "raw":       transcript,
    })


if __name__ == "__main__":
    # threaded=True so the mic POST doesn't block other requests
    app.run(debug=True, port=5000, threaded=True)


