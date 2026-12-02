from collections import deque
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Deque, Dict, List

from ai.inference import Prediction


class PLCState(Enum):
    STOPPED = "STOPPED"
    RUNNING = "RUNNING"
    FAULT = "FAULT"
    E_STOP = "E-STOP"


@dataclass
class AlarmEvent:
    timestamp: str
    severity: str
    code: str
    message: str


@dataclass
class InspectionRecord:
    item_id: int
    timestamp: str
    image_path: str
    label: str
    confidence: float
    is_defect: bool
    action: str
    inference_ms: float


class ConveyorPLC:
    """
    Simulated PLC controller for an inline vision inspection station.
    Tracks digital I/O coils, production counters, rejector actuation,
    and consecutive-defect line interlocks.
    """

    def __init__(
        self,
        class_names: List[str],
        belt_speed_mps: float = 0.6,
        confidence_threshold: float = 0.70,
        max_consecutive_defects: int = 3,
    ):
        self.state = PLCState.STOPPED
        self.belt_speed_mps = belt_speed_mps
        self.confidence_threshold = confidence_threshold
        self.max_consecutive_defects = max_consecutive_defects

        # Digital outputs (coils)
        self.coil_motor_run = False
        self.coil_camera_trigger = False
        self.coil_rejector_valve = False
        self.coil_alarm_beacon = False

        # Holding registers / counters
        self.total_inspected = 0
        self.good_count = 0
        self.reject_count = 0
        self.consecutive_defects = 0
        self.defect_counts: Dict[str, int] = {c: 0 for c in class_names if c.lower() != "good"}

        self.history: Deque[InspectionRecord] = deque(maxlen=200)
        self.alarms: Deque[AlarmEvent] = deque(maxlen=100)
        self._log_alarm("INFO", "SYS-001", "PLC initialized in STOPPED state.")

    @staticmethod
    def _now() -> str:
        return datetime.now().strftime("%H:%M:%S")

    def _log_alarm(self, severity: str, code: str, message: str):
        self.alarms.appendleft(AlarmEvent(self._now(), severity, code, message))

    @property
    def yield_rate(self) -> float:
        if self.total_inspected == 0:
            return 100.0
        return (self.good_count / self.total_inspected) * 100.0

    def start(self) -> bool:
        if self.state in (PLCState.FAULT, PLCState.E_STOP):
            self._log_alarm("WARN", "INT-101", "Cannot start line while fault or E-STOP is latched.")
            return False
        if self.state != PLCState.RUNNING:
            self.state = PLCState.RUNNING
            self.coil_motor_run = True
            self.coil_alarm_beacon = False
            self._log_alarm("INFO", "OP-001", f"Conveyor started ({self.belt_speed_mps:.2f} m/s).")
        return True

    def stop(self):
        if self.state == PLCState.RUNNING:
            self.state = PLCState.STOPPED
            self.coil_motor_run = False
            self.coil_camera_trigger = False
            self.coil_rejector_valve = False
            self._log_alarm("INFO", "OP-002", "Conveyor stopped by operator.")

    def emergency_stop(self):
        self.state = PLCState.E_STOP
        self.coil_motor_run = False
        self.coil_camera_trigger = False
        self.coil_rejector_valve = False
        self.coil_alarm_beacon = True
        self._log_alarm("CRITICAL", "SAF-999", "EMERGENCY STOP engaged. All actuators de-energized.")

    def reset_fault(self):
        if self.state in (PLCState.FAULT, PLCState.E_STOP):
            self.state = PLCState.STOPPED
            self.consecutive_defects = 0
            self.coil_alarm_beacon = False
            self.coil_rejector_valve = False
            self._log_alarm("INFO", "OP-003", "Fault/E-STOP latch reset. Ready to start.")

    def reset_counters(self):
        self.total_inspected = 0
        self.good_count = 0
        self.reject_count = 0
        self.consecutive_defects = 0
        for key in self.defect_counts:
            self.defect_counts[key] = 0
        self.history.clear()
        self._log_alarm("INFO", "OP-004", "Batch production counters cleared.")

    def clear_pulses(self):
        self.coil_camera_trigger = False
        self.coil_rejector_valve = False

    def process_inspection(self, prediction: Prediction, image_path: str) -> InspectionRecord:
        self.total_inspected += 1
        self.coil_camera_trigger = True

        low_conf = prediction.confidence < self.confidence_threshold
        rejected = prediction.is_defect or low_conf

        if rejected:
            self.reject_count += 1
            self.consecutive_defects += 1
            self.coil_rejector_valve = True

            if prediction.label in self.defect_counts:
                self.defect_counts[prediction.label] += 1

            if low_conf and not prediction.is_defect:
                action = "REJECT (LOW CONF)"
                self._log_alarm(
                    "WARN",
                    "VIS-202",
                    f"Item #{self.total_inspected} diverted due to low confidence ({prediction.confidence * 100:.1f}%).",
                )
            else:
                action = "REJECT"
                self._log_alarm(
                    "WARN",
                    "VIS-201",
                    f"Defect '{prediction.label}' ({prediction.confidence * 100:.1f}%) on item #{self.total_inspected}. Rejector fired.",
                )

            if self.consecutive_defects >= self.max_consecutive_defects:
                self.state = PLCState.FAULT
                self.coil_motor_run = False
                self.coil_alarm_beacon = True
                self._log_alarm(
                    "CRITICAL",
                    "INT-301",
                    f"Line interlock tripped: {self.consecutive_defects} consecutive rejects. Inspection required.",
                )
        else:
            self.good_count += 1
            self.consecutive_defects = 0
            self.coil_rejector_valve = False
            action = "PASS"

        record = InspectionRecord(
            item_id=self.total_inspected,
            timestamp=self._now(),
            image_path=image_path,
            label=prediction.label,
            confidence=prediction.confidence,
            is_defect=rejected,
            action=action,
            inference_ms=prediction.inference_ms,
        )
        self.history.appendleft(record)
        return record