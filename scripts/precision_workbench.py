"""Build or serve the local precision-model workbench."""
import argparse
import csv
import io
import json
import math
from contextlib import redirect_stdout
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

import joblib
import numpy as np

from precision_onset import RAIN, features, update
from rainfall_baseline import ROOT

ARTIFACT = ROOT / "outputs/precision_onset_model.joblib"
REPORT = ROOT / "outputs/precision_onset_report.json"
PAGE = ROOT / "outputs/precision_model_workbench.html"
TEMPLATE = ROOT / "simulator/precision_workbench.html"
FEEDBACK_DIR = ROOT / "work/precision_feedback"
FEEDBACK_FIELDS = ("district", *RAIN, "target_end", "verified_at", "source", "observed_target_mm", "issued_alert")


def render_page(model, report):
    published = {
        "variant": model["variant"], "thresholds": model["thresholds"], "cutoff": model["cutoff"],
        "mean": model["scaler"].mean_.tolist(), "scale": model["scaler"].scale_.tolist(),
        "weights": model["classifier"].coef_[0].tolist(),
        "intercept": float(model["classifier"].intercept_[0]),
        "benchmark": report["model"]["test"], "variant_version": model["version"],
    }
    return TEMPLATE.read_text(encoding="utf-8").replace(
        "__PRECISION_MODEL__", json.dumps(published, allow_nan=False).replace("<", "\\u003c")
    )


class FeedbackWorkspace:
    def __init__(self, folder, base_artifact, active):
        self.folder = Path(folder)
        self.base_artifact = Path(base_artifact)
        self.active = active

    def batches(self):
        return sorted(path for path in self.folder.glob("batch-*") if path.is_dir())

    def status(self):
        batches = self.batches()
        if not batches:
            return {"verified_updates": 0}
        model = joblib.load(batches[-1] / "candidate.joblib")
        return {"verified_updates": model["verified_updates"], "candidate_version": model["version"]}

    def train(self, submission):
        if not isinstance(submission, dict) or submission.get("confirmed") is not True:
            raise ValueError("Confirm that the observed rainfall was checked against the source.")
        district, rain, source = (submission.get(key) for key in ("district", "rain", "source"))
        if not isinstance(district, str) or district not in self.active["thresholds"]:
            raise ValueError("Choose a district.")
        if not isinstance(rain, list) or len(rain) != 6:
            raise ValueError("Enter six completed rainfall amounts.")
        rain = [float(value) for value in rain]
        observed = float(submission.get("observed_target_mm", "nan"))
        if any(not math.isfinite(v) or v < 0 or v > 1000 for v in [*rain, observed]):
            raise ValueError("Rainfall values must be between 0 and 1,000 mm.")
        if not isinstance(source, str) or not 2 <= len(source.strip()) <= 240:
            raise ValueError("Enter the observation source or record ID (2–240 characters).")
        target = submission.get("target_end")
        if not isinstance(target, str) or len(target) != 16:
            raise ValueError("Enter the target hour ending in IST.")
        threshold = self.active["thresholds"][district]
        if rain[-1] >= threshold:
            raise ValueError("The latest hour is already extreme, so this row cannot train an episode start.")
        cutoff = self.active["cutoff"]
        if cutoff is None:
            raise ValueError("The active model has no calibrated cutoff.")
        totals = np.asarray([[sum(rain[-n:]) for n in (1, 3, 6)]])
        values = features(totals, np.asarray([threshold]), self.active["variant"])
        score = float(self.active["classifier"].decision_function(self.active["scaler"].transform(values))[0])
        issued = score >= cutoff
        self.folder.mkdir(parents=True, exist_ok=True)
        batches = self.batches()
        source_model = batches[-1] / "candidate.joblib" if batches else self.base_artifact
        destination = self.folder / f"batch-{len(batches)+1:06d}"
        with TemporaryDirectory(prefix=".pending-", dir=self.folder) as temp:
            pending = Path(temp)
            reading = pending / "feedback.csv"
            with reading.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(FEEDBACK_FIELDS)
                writer.writerow((district, *rain, target + "+05:30", datetime.now(timezone.utc).isoformat(),
                                 source.strip(), observed, str(issued).lower()))
            log = io.StringIO()
            with redirect_stdout(log):
                update(argparse.Namespace(model=source_model, feedback=reading, output=pending / "candidate.joblib"))
            result = json.loads(log.getvalue())
            result["candidate"] = str(destination / "candidate.joblib")
            (pending / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
            pending.rename(destination)
        return {**result, **self.status(), "observed_start": observed >= threshold}


def make_handler(page, workspace, port):
    host = f"127.0.0.1:{port}"
    origin = f"http://{host}"

    class Handler(BaseHTTPRequestHandler):
        def send_body(self, status, body, media):
            self.send_response(status)
            self.send_header("Content-Type", media)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def json_body(self, status, value):
            self.send_body(status, json.dumps(value).encode(), "application/json")

        def do_GET(self):
            if self.headers.get("Host") != host:
                self.send_error(403)
                return
            path = urlsplit(self.path).path
            if path in {"/", "/precision_model_workbench.html"}:
                self.send_body(200, page, "text/html; charset=utf-8")
            elif path == "/api/precision-status":
                self.json_body(200, workspace.status())
            else:
                self.send_error(404)

        def do_POST(self):
            if (self.path != "/api/precision-feedback" or self.headers.get("Host") != host
                    or self.headers.get("Origin") != origin
                    or self.headers.get_content_type() != "application/json"):
                self.json_body(403, {"error": "Submit feedback from the local model workbench."})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 8192:
                    raise ValueError("Invalid feedback size.")
                result = workspace.train(json.loads(self.rfile.read(length)))
            except (TypeError, ValueError, OSError) as error:
                self.json_body(400, {"error": str(error)})
                return
            self.json_body(201, result)

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serve", action="store_true", help="Enable verified feedback training over loopback.")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    active = joblib.load(ARTIFACT)
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    html = render_page(active, report)
    PAGE.write_text(html, encoding="utf-8")
    print(f"Built {PAGE}", flush=True)
    if args.serve:
        workspace = FeedbackWorkspace(FEEDBACK_DIR, ARTIFACT, active)
        handler = make_handler(html.encode(), workspace, args.port)
        print(f"Open http://127.0.0.1:{args.port}/ for verified feedback training.", flush=True)
        with HTTPServer(("127.0.0.1", args.port), handler) as server:
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass


if __name__ == "__main__":
    main()
