import argparse
import csv
import io
import json
import mimetypes
import random
import threading
import time
import webbrowser
from collections import deque
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Deque, Dict, List, Optional
from urllib.parse import parse_qs, urlparse

from ai.inference import DefectClassifier
from scada.plc import ConveyorPLC, PLCState

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
DASHBOARD_PATH = Path(__file__).resolve().parent / "dashboard.html"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class InspectionStation:
    """Connects the simulated PLC, dataset feeder, and ResNet18 vision model."""

    def __init__(self, defect_rate: float = 0.15):
        self.lock = threading.Lock()
        self.classifier = DefectClassifier()
        self.plc = ConveyorPLC(self.classifier.class_names)

        self.defect_rate = defect_rate
        self.queued_defects = 0
        self.last_probabilities: Dict[str, float] = {c: 0.0 for c in self.classifier.class_names}
        self.last_image_rel: Optional[str] = None

        self.started_at = time.monotonic()
        self.pass_bin_count = 0
        self.reject_bin_count = 0
        self.bin_capacity = 20
        self.latency_sum = 0.0
        self.latency_count = 0
        self.yield_trend: Deque[dict] = deque(maxlen=40)

        self._pulse_until = 0.0
        self._next_cycle_at = 0.0
        self._stop_event = threading.Event()

        self.good_samples, self.defect_samples = self._index_dataset()
        self._worker = threading.Thread(target=self._run_loop, daemon=True)
        self._worker.start()

    def _index_dataset(self) -> tuple[List[Path], List[Path]]:
        good_files: List[Path] = []
        defect_files: List[Path] = []

        if not DATA_DIR.exists():
            return good_files, defect_files

        for class_dir in DATA_DIR.iterdir():
            if not class_dir.is_dir():
                continue
            files = [p for p in class_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
            if class_dir.name.lower() == "good":
                good_files.extend(files)
            else:
                defect_files.extend(files)

        return good_files, defect_files

    def _pick_sample(self, force_defect: bool = False) -> Path:
        use_defect = force_defect or (random.random() < self.defect_rate)
        if use_defect and self.defect_samples:
            return random.choice(self.defect_samples)
        if self.good_samples:
            return random.choice(self.good_samples)
        if self.defect_samples:
            return random.choice(self.defect_samples)
        raise RuntimeError(f"No sample images found under {DATA_DIR}")

    def _inspect_one_locked(self, force_defect: bool = False):
        sample = self._pick_sample(force_defect=force_defect)
        rel_path = sample.relative_to(PROJECT_ROOT).as_posix()
        prediction = self.classifier.predict(sample)
        record = self.plc.process_inspection(prediction, rel_path)

        if record.is_defect:
            self.reject_bin_count += 1
        else:
            self.pass_bin_count += 1

        self.latency_sum += record.inference_ms
        self.latency_count += 1
        self.yield_trend.append({
            "id": record.item_id,
            "yield": round(self.plc.yield_rate, 1),
            "ms": round(record.inference_ms, 1),
        })

        self.last_probabilities = prediction.probabilities
        self.last_image_rel = rel_path
        self._pulse_until = time.monotonic() + 0.45

    def _run_loop(self):
        while not self._stop_event.is_set():
            now = time.monotonic()
            with self.lock:
                if self._pulse_until and now >= self._pulse_until:
                    self.plc.clear_pulses()
                    self._pulse_until = 0.0

                if self.plc.state == PLCState.RUNNING and now >= self._next_cycle_at:
                    force_defect = self.queued_defects > 0
                    if force_defect:
                        self.queued_defects -= 1
                    self._inspect_one_locked(force_defect=force_defect)
                    interval = max(0.55, min(2.8, 1.05 / max(self.plc.belt_speed_mps, 0.2)))
                    self._next_cycle_at = time.monotonic() + interval

            time.sleep(0.05)

    def handle_control(self, action: str):
        with self.lock:
            if action == "start":
                if self.plc.start():
                    self._next_cycle_at = time.monotonic() + 0.3
            elif action == "stop":
                self.plc.stop()
            elif action == "estop":
                self.plc.emergency_stop()
            elif action == "reset_fault":
                self.plc.reset_fault()
                self.queued_defects = 0
            elif action == "reset_counters":
                self.plc.reset_counters()
                self.last_probabilities = {c: 0.0 for c in self.classifier.class_names}
                self.last_image_rel = None
                self.pass_bin_count = 0
                self.reject_bin_count = 0
                self.latency_sum = 0.0
                self.latency_count = 0
                self.yield_trend.clear()
            elif action == "empty_bins":
                self.pass_bin_count = 0
                self.reject_bin_count = 0
                self.plc._log_alarm("INFO", "OP-005", "Pass and reject sorting bins emptied by operator.")
            elif action == "trip_fault":
                self.plc.state = PLCState.FAULT
                self.plc.coil_motor_run = False
                self.plc.coil_camera_trigger = False
                self.plc.coil_rejector_valve = False
                self.plc.coil_alarm_beacon = True
                self.plc._log_alarm("CRITICAL", "SIM-401", "Simulated PLC hardware fault latched from simulation panel.")
            elif action == "step":
                if self.plc.state not in (PLCState.FAULT, PLCState.E_STOP):
                    self._inspect_one_locked(force_defect=False)
            elif action == "inject_defect":
                if self.plc.state == PLCState.RUNNING:
                    self.queued_defects += 1
                    self._next_cycle_at = min(self._next_cycle_at, time.monotonic() + 0.15)
                elif self.plc.state == PLCState.STOPPED:
                    self._inspect_one_locked(force_defect=True)

    def update_settings(self, payload: dict):
        with self.lock:
            if "belt_speed_mps" in payload:
                speed = float(payload["belt_speed_mps"])
                self.plc.belt_speed_mps = max(0.2, min(1.5, speed))
            if "confidence_threshold" in payload:
                thresh = float(payload["confidence_threshold"])
                self.plc.confidence_threshold = max(0.50, min(0.99, thresh))
            if "defect_rate" in payload:
                rate = float(payload["defect_rate"])
                self.defect_rate = max(0.0, min(1.0, rate))

    def snapshot(self) -> dict:
        with self.lock:
            latest = self.plc.history[0] if self.plc.history else None
            avg_ms = (self.latency_sum / self.latency_count) if self.latency_count else 0.0
            return {
                "plc": {
                    "state": self.plc.state.value,
                    "belt_speed_mps": round(self.plc.belt_speed_mps, 2),
                    "confidence_threshold": round(self.plc.confidence_threshold, 2),
                    "defect_rate": round(self.defect_rate, 2),
                    "max_consecutive_defects": self.plc.max_consecutive_defects,
                    "consecutive_defects": self.plc.consecutive_defects,
                    "queued_defects": self.queued_defects,
                    "inputs": {
                        "start_pb": self.plc.state == PLCState.RUNNING,
                        "stop_pb": self.plc.state == PLCState.STOPPED,
                        "estop_nc": self.plc.state != PLCState.E_STOP,
                        "photo_sensor": self.plc.coil_camera_trigger,
                        "reject_confirm": self.plc.coil_rejector_valve,
                        "bin_full": self.reject_bin_count >= self.bin_capacity,
                    },
                    "coils": {
                        "motor_run": self.plc.coil_motor_run,
                        "camera_trigger": self.plc.coil_camera_trigger,
                        "rejector_valve": self.plc.coil_rejector_valve,
                        "alarm_beacon": self.plc.coil_alarm_beacon,
                    },
                },
                "bins": {
                    "pass_count": self.pass_bin_count,
                    "reject_count": self.reject_bin_count,
                    "capacity": self.bin_capacity,
                },
                "model": {
                    "architecture": "ResNet18",
                    "device": str(self.classifier.device).upper(),
                    "classes": self.classifier.class_names,
                    "avg_inference_ms": round(avg_ms, 2),
                    "good_samples": len(self.good_samples),
                    "defect_samples": len(self.defect_samples),
                },
                "uptime_s": int(time.monotonic() - self.started_at),
                "counters": {
                    "total": self.plc.total_inspected,
                    "good": self.plc.good_count,
                    "reject": self.plc.reject_count,
                    "yield_rate": round(self.plc.yield_rate, 2),
                    "defects": dict(self.plc.defect_counts),
                },
                "yield_trend": list(self.yield_trend),
                "latest": (
                    {
                        "item_id": latest.item_id,
                        "timestamp": latest.timestamp,
                        "image_path": latest.image_path,
                        "label": latest.label,
                        "confidence": round(latest.confidence * 100.0, 2),
                        "is_defect": latest.is_defect,
                        "action": latest.action,
                        "inference_ms": round(latest.inference_ms, 2),
                        "probabilities": {
                            k: round(v * 100.0, 2) for k, v in self.last_probabilities.items()
                        },
                    }
                    if latest
                    else None
                ),
                "history": [
                    {
                        "item_id": r.item_id,
                        "timestamp": r.timestamp,
                        "label": r.label,
                        "confidence": round(r.confidence * 100.0, 1),
                        "action": r.action,
                        "is_defect": r.is_defect,
                        "inference_ms": round(r.inference_ms, 1),
                    }
                    for r in list(self.plc.history)[:30]
                ],
                "alarms": [
                    {
                        "timestamp": a.timestamp,
                        "severity": a.severity,
                        "code": a.code,
                        "message": a.message,
                    }
                    for a in list(self.plc.alarms)[:50]
                ],
            }

    def evaluation_summary(self) -> dict:
        metrics = {}
        report = "Classification report not found in results/."
        metrics_file = RESULTS_DIR / "metrics.json"
        report_file = RESULTS_DIR / "classification_report.txt"
        if metrics_file.is_file():
            try:
                metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
            except ValueError:
                metrics = {}
        if report_file.is_file():
            report = report_file.read_text(encoding="utf-8")
        return {"metrics": metrics, "report": report}

    def export_csv(self) -> bytes:
        with self.lock:
            buf = io.StringIO()
            writer = csv.writer(buf)
            writer.writerow(["item_id", "timestamp", "label", "confidence_pct", "action", "inference_ms", "image_path"])
            for r in reversed(self.plc.history):
                writer.writerow([
                    r.item_id,
                    r.timestamp,
                    r.label,
                    f"{r.confidence * 100:.2f}",
                    r.action,
                    f"{r.inference_ms:.2f}",
                    r.image_path,
                ])
            return buf.getvalue().encode("utf-8")

    def shutdown(self):
        self._stop_event.set()


def build_handler(station: InspectionStation):
    data_root = DATA_DIR.resolve()
    results_root = RESULTS_DIR.resolve()

    class SCADAHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def _send_json(self, data: dict, status: int = HTTPStatus.OK):
            body = json.dumps(data).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict:
            length = int(self.headers.get("Content-Length", 0))
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def _send_file(self, target: Path, allowed_root: Path):
            resolved = target.resolve()
            if not resolved.is_file() or allowed_root not in resolved.parents:
                self.send_error(HTTPStatus.NOT_FOUND, "File not found")
                return
            mime, _ = mimetypes.guess_type(str(resolved))
            payload = resolved.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", mime or "application/octet-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            parsed = urlparse(self.path)

            if parsed.path in ("/", "/index.html"):
                html = DASHBOARD_PATH.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return

            if parsed.path == "/api/state":
                self._send_json(station.snapshot())
                return

            if parsed.path == "/api/eval":
                self._send_json(station.evaluation_summary())
                return

            if parsed.path == "/api/export":
                csv_bytes = station.export_csv()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/csv; charset=utf-8")
                self.send_header("Content-Disposition", 'attachment; filename="inspection_log.csv"')
                self.send_header("Content-Length", str(len(csv_bytes)))
                self.end_headers()
                self.wfile.write(csv_bytes)
                return

            if parsed.path == "/api/image":
                rel = parse_qs(parsed.query).get("path", [""])[0]
                self._send_file(PROJECT_ROOT / rel, data_root)
                return

            if parsed.path == "/api/result":
                name = parse_qs(parsed.query).get("file", [""])[0]
                self._send_file(RESULTS_DIR / name, results_root)
                return

            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self):
            parsed = urlparse(self.path)
            try:
                payload = self._read_json()
            except (ValueError, UnicodeDecodeError):
                self.send_error(HTTPStatus.BAD_REQUEST, "Invalid JSON")
                return

            if parsed.path == "/api/control":
                action = str(payload.get("action", ""))
                station.handle_control(action)
                self._send_json(station.snapshot())
                return

            if parsed.path == "/api/settings":
                station.update_settings(payload)
                self._send_json(station.snapshot())
                return

            self.send_error(HTTPStatus.NOT_FOUND)

    return SCADAHandler


def main():
    parser = argparse.ArgumentParser(description="Run the Web SCADA HMI server.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080)")
    parser.add_argument("--no-browser", action="store_true", help="Do not open browser automatically")
    args = parser.parse_args()

    print("Loading ResNet18 inspection model...")
    station = InspectionStation()
    server = ThreadingHTTPServer((args.host, args.port), build_handler(station))
    url = f"http://{args.host}:{args.port}"
    print(f"SCADA HMI active at {url} (Ctrl+C to stop)")

    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down SCADA server...")
    finally:
        station.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()