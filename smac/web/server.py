"""Loopback-only web prototype for a single S-MAC examination.

Run with python -m smac.web.server. The interface opens in preview mode
unless a trusted, locally supplied S-MAC checkpoint is configured.
"""
import argparse
import math
import os
from pathlib import Path
import re
import threading
import unicodedata

from flask import Flask, Response, jsonify, request, send_from_directory
from werkzeug.exceptions import HTTPException
from werkzeug.serving import make_server, WSGIRequestHandler

from . import encoder
from .inputs import FIELDS, GROUPS

SITE = Path(__file__).resolve().parent / "site"
STATIC = {"app.js", "styles.css", "icons.js", "mark.svg"}
app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 1024 * 1024
app.json.sort_keys = False
model_lock = threading.Lock()


def local_engine():
    full = os.getenv("SMAC_FULL_CHECKPOINT")
    no_text = os.getenv("SMAC_NO_TEXT_CHECKPOINT")
    if not full and not no_text:
        return None
    from smac.inference import Engine
    model = Engine(Path(full).expanduser() if full else None,
                   Path(no_text).expanduser() if no_text else None)
    if model.features != [f["feature"] for f in FIELDS] or model.groups != GROUPS:
        raise RuntimeError("Checkpoint and web input dictionaries differ.")
    return model


engine = local_engine()


@app.before_request
def local():
    if not re.fullmatch(r"(127\.0\.0\.1|localhost)(:\d{1,5})?", request.host):
        return Response(status=403)
    origin = request.headers.get("Origin")
    if origin and origin != "http://" + request.host:
        return Response(status=403)
    if request.method == "POST":
        if request.headers.get("X-SMAC") != "local" or not request.is_json:
            return Response(status=403)


@app.after_request
def protect(resp):
    resp.headers.update({
        "Cache-Control": "no-store",
        "X-Content-Type-Options": "nosniff",
        "Referrer-Policy": "no-referrer",
        "X-Frame-Options": "DENY",
        "Content-Security-Policy": (
            "default-src 'self'; object-src 'none'; base-uri 'none'; "
            "frame-ancestors 'none'; style-src 'self' 'unsafe-inline'; "
            "img-src 'self'; form-action 'self'; connect-src 'self'"
        ),
    })
    return resp


class InputError(Exception):
    """A public error message that contains no user input."""


@app.errorhandler(Exception)
def error(ex):
    if isinstance(ex, InputError):
        return jsonify(error=str(ex)), 400
    if isinstance(ex, HTTPException):
        return jsonify(error="Invalid request."), ex.code
    # Never echo request values, paths or model errors back to the page.
    return jsonify(error="Calculation failed. Check the local model configuration."), 500


@app.get("/")
def home():
    return send_from_directory(SITE, "index.html")


@app.get("/site/<filename>")
def assets(filename):
    if filename not in STATIC:
        return Response(status=404)
    return send_from_directory(SITE, filename)


@app.get("/api/schema")
def schema():
    return jsonify(
        fields=FIELDS,
        groups=GROUPS,
        ready=engine is not None,
        full=engine is not None and engine.has_full,
        no_text=engine is not None and engine.has_no_text,
        encoder=engine is not None and encoder.available(),
    )


# These checks only catch some obvious cues. The operator must de-identify
# each report in advance and exclude information added after the examination.
IDENTIFIER = re.compile(
    r"出生(?:年月|日期|年|时间)|身份证|患者编号|病案号|姓名|手机号|检查号|住院号|门诊号|"
    r"(?<!\d)\d{1,3}(?:\.\d+)?\s*[- ]?(?:周?岁|years?\s*[- ]?(?:old|of age)|y/o|yo\b)|"
    r"\b(?:dob|date of birth|patient id|name|mrn)\b|(?:年龄|\bage(?:d)?)\s*[:=, ]*\d|"
    r"(?<!\d)(?:19|20)\d{2}[-./年]\d{1,2}[-./月]\d{1,2}|(?<!\d)\d{11,18}[xX]?(?!\d)|"
    r"\b(?:egfr|[zt][\s-]?score)\b|估算肾小球滤过率|骨密度[ZT]值", re.I,
)


def finite(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def report_embedding(mode, report):
    if mode in ("text", "vector") and not engine.has_full:
        raise InputError("A full-model checkpoint is required.")
    if mode == "text":
        if not isinstance(report, str) or not report.strip() or len(report) > encoder.MAX_CHARS:
            raise InputError("Use a de-identified report of up to 4,096 characters.")
        text = report.strip()
        if IDENTIFIER.search(unicodedata.normalize("NFKC", text)):
            raise InputError("Remove ages, identifiers, dates and age-derived scores.")
        if not encoder.available():
            raise InputError("Install Qwen3 locally or choose the report vector option.")
        try:
            return encoder.encode(text)
        except ValueError:
            raise InputError("Check the report and the 1,024-token limit.") from None
    if mode == "vector":
        if (not isinstance(report, list) or len(report) != 2560
                or not all(map(finite, report)) or not any(report)):
            raise InputError("Supply a nonzero JSON array of 2,560 finite numbers.")
        return report
    if mode == "no_text" and report is None and engine.has_no_text:
        return None
    raise InputError("Check the selected model and report.")


@app.post("/api/predict")
def predict():
    data = request.get_json()
    if not isinstance(data, dict) or set(data) != {"sex", "values", "mode", "report"}:
        raise InputError("Only sex, measurements, model selection and the report are accepted.")
    if engine is None:
        return jsonify(error="Preview only. Configure local S-MAC weights."), 503
    sex, values = data["sex"], data["values"]
    if sex not in ("F", "M", None):
        raise InputError("Choose a sex or leave it unrecorded.")
    if (not isinstance(values, list) or len(values) != len(FIELDS)
            or not all(x is None or finite(x) for x in values)):
        raise InputError("Check the clinical measurements.")
    if sum(x is not None for x in values) < 5:
        raise InputError("Enter at least five measurements.")
    with model_lock:
        embedding = report_embedding(data["mode"], data["report"])
        return jsonify(ages=engine.predict(values, sex, embedding))


class Quiet(WSGIRequestHandler):
    def log(self, *args, **kwargs):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    server = make_server("127.0.0.1", args.port, app, threaded=True, request_handler=Quiet)
    state = "Local inference" if engine is not None else "Preview only"
    print(f"{state} at http://127.0.0.1:{server.server_port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        encoder.close()


if __name__ == "__main__":
    main()
