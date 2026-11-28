"""
Paperless Inspection Station — Flask backend
Converted from PyQt6 insp_v4.py
"""

import math
import re
from dataclasses import dataclass, asdict
from enum import Enum, auto
from flask import Flask, jsonify, request, render_template, session

app = Flask(__name__)
app.secret_key = "insp_v4_secret_key_2025"

# ── Validation ────────────────────────────────────────────────────────────────
_MEAS_REGEX     = re.compile(r"^[+-]?\d{1,6}(\.\d{1,4})?$")
_MEAS_RANGE_MIN = -9_999.0
_MEAS_RANGE_MAX =  9_999.0

# ── SPC constants ─────────────────────────────────────────────────────────────
SPC_MIN_PARTS     = 5
CPK_GREEN         = 1.33
CPK_AMBER         = 1.00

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
    ("Diameter", "Micrometer", 10.000, -0.010, +0.010),
    ("Length",   "Caliper",    50.000, -0.050, +0.050),
    ("Width",    "Caliper",    20.000, -0.030, +0.030),
    ("Depth",    "Gauge",       5.000, -0.020, +0.020),
]

FEATURES: list[Feature] = []
for _row, (_name, _instr, _nom, _min_tol, _max_tol) in enumerate(PLAN_DATA):
    _lsl = _nom + _min_tol
    _usl = _nom + _max_tol
    FEATURES.append(Feature(row=_row, name=_name, instrument=_instr,
                             nominal=_nom, lsl=_lsl, usl=_usl))


# ── SPC stats (per-feature accumulator, stored in session) ───────────────────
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


# ── Helpers ───────────────────────────────────────────────────────────────────
def _validate(raw: str) -> float | None:
    raw = raw.strip().replace(",", ".")
    if not _MEAS_REGEX.match(raw):
        return None
    value = float(raw)
    if not (_MEAS_RANGE_MIN < value < _MEAS_RANGE_MAX):
        return None
    return value


def _init_session() -> None:
    """Seed a fresh inspection session."""
    session["state"]           = InspectionState.READY.value
    session["current_row"]     = 0
    session["parts_completed"] = 0
    session["last_measured"]   = 0.0
    # rows: list of {measured: str|None, result: "OK"|"NOK"|None}
    session["rows"] = [{"measured": None, "result": None}
                       for _ in FEATURES]
    # SPC accumulator: list of lists (one per feature)
    session["spc_values"] = [[] for _ in FEATURES]
    session.modified = True


def _session_to_client() -> dict:
    """Build the full state payload sent to the browser."""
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
            "min_tol":    f"{feat.nominal - feat.lsl:+.3f}",
            "max_tol":    f"{feat.usl - feat.nominal:+.3f}",
            "measured":   r["measured"],
            "result":     r["result"],
        })

    spc_rows = []
    spc_values: list[list[float]] = session.get("spc_values", [[] for _ in FEATURES])
    for i, feat in enumerate(FEATURES):
        stats = _spc_stats(spc_values[i], feat.lsl, feat.usl)
        cpk = stats["cpk"]
        if cpk is None:
            status = "Insufficient data"
            status_class = "nodata"
        elif cpk >= CPK_GREEN:
            status = "● Capable"
            status_class = "capable"
        elif cpk >= CPK_AMBER:
            status = "▲ Marginal"
            status_class = "marginal"
        else:
            status = "✘ Incapable"
            status_class = "incapable"
        spc_rows.append({
            "name":       feat.name,
            "n":          stats["n"],
            "mean":       f"{stats['mean']:.3f}"    if stats["n"] >= 1 else "—",
            "std_dev":    f"{stats['std_dev']:.3f}" if stats["std_dev"] is not None else "—",
            "cp":         f"{stats['cp']:.2f}"      if stats["cp"]  is not None else "—",
            "cpk":        f"{stats['cpk']:.2f}"     if stats["cpk"] is not None else "—",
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

    # [2.1] Validate
    value = _validate(raw)
    if value is None:
        return jsonify({
            "ok":    False,
            "error": (f'"{raw}" is not valid. '
                      f'Expected a number between {_MEAS_RANGE_MIN} and {_MEAS_RANGE_MAX} mm '
                      f'with up to 4 decimal places (e.g. 10.050).'),
        })

    # [2.2] Guard — plan finished
    current = session["current_row"]
    if current >= len(FEATURES):
        return jsonify({"ok": False, "error": "Inspection plan already completed."})

    # [2.3] Transition READY → IN_PROGRESS
    if session["state"] == InspectionState.READY.value:
        session["state"] = InspectionState.IN_PROGRESS.value

    session["last_measured"] = round(value, 3)

    feature = FEATURES[current]
    passed  = feature.evaluate(value)

    rows = session["rows"]
    rows[current]["measured"] = f"{value:.3f}"
    rows[current]["result"]   = "OK" if passed else "NOK"
    session["rows"] = rows

    verdict = None  # populated when last row is done

    # [2.2] Advance / [2.3] complete
    if current < len(FEATURES) - 1:
        session["current_row"] = current + 1
    else:
        # ── Enter COMPLETED ──────────────────────────────────────────────────
        session["state"] = InspectionState.COMPLETED.value

        # [5] Harvest values into SPC accumulators
        spc_values: list[list[float]] = session["spc_values"]
        for i, row in enumerate(session["rows"]):
            if row["measured"] is not None and row["result"] in ("OK", "NOK"):
                spc_values[i].append(float(row["measured"]))
        session["spc_values"] = spc_values

        session["parts_completed"] = session.get("parts_completed", 0) + 1

        all_ok  = all(r["result"] == "OK" for r in session["rows"])
        verdict = {
            "passed":       all_ok,
            "part_number":  session["parts_completed"],
            "message":      ("All features passed. Part is ACCEPTED."
                             if all_ok else
                             "One or more features failed. Part is REJECTED."),
        }

    session.modified = True
    payload = _session_to_client()
    payload["ok"]              = True
    payload["last_result"]     = rows[current]["result"]
    payload["last_measured"]   = f"{value:.3f}"
    if verdict:
        payload["verdict"] = verdict
    return jsonify(payload)


@app.route("/api/skip", methods=["POST"])
def api_skip():
    """Skip current row (mid-plan) or start a new part (post-completion)."""
    if "state" not in session:
        _init_session()

    if session["state"] == InspectionState.COMPLETED.value:
        # Reset for next part
        _init_session_keep_spc()
    else:
        # Mid-plan skip — advance without recording
        cur = session["current_row"]
        if cur < len(FEATURES) - 1:
            session["current_row"] = cur + 1
        session["last_measured"] = 0.0
        session["state"]         = InspectionState.IN_PROGRESS.value
        session.modified         = True

    return jsonify({"ok": True, **_session_to_client()})


def _init_session_keep_spc():
    """Reset inspection rows/state but preserve SPC accumulators and parts_completed."""
    spc_values      = session.get("spc_values",      [[] for _ in FEATURES])
    parts_completed = session.get("parts_completed", 0)
    _init_session()
    session["spc_values"]      = spc_values
    session["parts_completed"] = parts_completed
    session.modified = True


if __name__ == "__main__":
    app.run(debug=True, port=5000)
