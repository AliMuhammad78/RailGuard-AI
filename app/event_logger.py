import csv
import json

from pathlib import Path
from datetime import datetime, timezone
from collections import Counter

import cv2

from app.config import (
    PROJECT_NAME,
    PROJECT_VERSION,
    DEVELOPER,
    ROOT_DIR,
    REPORTS_DIR,
    SCREENSHOTS_DIR,
    SAVE_SCREENSHOTS,
    SAVE_JSON_REPORT,
    SAVE_CSV_REPORT,
    EVENT_COOLDOWN_SECONDS,
)


# =====================================================
# EVENT LOGGER
# =====================================================

class EventLogger:

    def __init__(self, video_path: Path):

        self.video_path = Path(video_path)

        self.video_name = self.video_path.name
        self.video_stem = self.video_path.stem

        # Unique run identifier prevents previous
        # processing results from being overwritten.
        self.run_id = datetime.now(
            timezone.utc
        ).strftime("%Y%m%d_%H%M%S_%f")

        self.screenshot_dir = (
            SCREENSHOTS_DIR
            / self.video_stem
            / self.run_id
        )

        self.report_name = (
            f"{self.video_stem}_{self.run_id}"
        )

        self.json_path = (
            REPORTS_DIR / f"{self.report_name}.json"
        )

        self.csv_path = (
            REPORTS_DIR / f"{self.report_name}.csv"
        )

        self.events = []

        self.event_counter = 0

        self.screenshot_counter = 0

        self.last_screenshot_times = {}

        self.started_at = datetime.now(
            timezone.utc
        ).isoformat()

        REPORTS_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        if SAVE_SCREENSHOTS:

            self.screenshot_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

        print("[LOGGER] Event logger initialized.")
        print(f"[LOGGER] Video: {self.video_name}")
        print(f"[LOGGER] Run ID: {self.run_id}")

    # -------------------------------------------------
    # GENERATE EVENT ID
    # -------------------------------------------------

    def generate_event_id(self) -> str:

        self.event_counter += 1

        return f"EVT-{self.event_counter:05d}"

    # -------------------------------------------------
    # CHECK SCREENSHOT COOLDOWN
    # -------------------------------------------------

    def can_save_screenshot(
        self,
        event: dict,
    ) -> bool:

        if not SAVE_SCREENSHOTS:
            return False

        level = event.get("level")

        if level not in ("WARNING", "CRITICAL"):
            return False

        code = event.get("code", "UNKNOWN")

        timestamp = float(
            event.get("timestamp", 0.0)
        )

        # Critical escalation uses a separate key
        # and is never suppressed by a warning.
        key = (level, code)

        last_saved = self.last_screenshot_times.get(
            key,
        )

        if last_saved is None:
            return True

        return (
            timestamp - last_saved
            >= EVENT_COOLDOWN_SECONDS
        )

    # -------------------------------------------------
    # SAVE EVENT SCREENSHOT
    # -------------------------------------------------

    def save_screenshot(
        self,
        frame,
        event: dict,
    ):

        if frame is None or frame.size == 0:
            return None

        event_id = event["event_id"]

        level = event.get(
            "level",
            "UNKNOWN",
        ).lower()

        timestamp = float(
            event.get("timestamp", 0.0)
        )

        filename = (
            f"{event_id}_{level}_{timestamp:.2f}s.jpg"
        )

        output_path = (
            self.screenshot_dir / filename
        )

        success = cv2.imwrite(
            str(output_path),
            frame,
            [
                cv2.IMWRITE_JPEG_QUALITY,
                95,
            ],
        )

        if not success:

            print(
                "[LOGGER] Warning: Unable to save "
                f"screenshot: {output_path}"
            )

            return None

        self.screenshot_counter += 1

        key = (
            event.get("level"),
            event.get("code", "UNKNOWN"),
        )

        self.last_screenshot_times[key] = timestamp

        print(
            f"[SCREENSHOT] {filename}"
        )

        return str(
            output_path.relative_to(ROOT_DIR)
        )

    # -------------------------------------------------
    # RECORD INDIVIDUAL EVENT
    # -------------------------------------------------

    def record_event(
        self,
        event: dict,
        source: str,
        frame_number: int,
        frame=None,
    ) -> dict:

        record = event.copy()

        record["event_id"] = (
            self.generate_event_id()
        )

        record["source"] = source

        record["frame_number"] = int(
            frame_number
        )

        record["video"] = self.video_name

        record["screenshot"] = None

        # Capture warning and critical events.
        if (
            source == "risk_engine"
            and self.can_save_screenshot(record)
        ):

            record["screenshot"] = (
                self.save_screenshot(
                    frame,
                    record,
                )
            )

        self.events.append(record)

        # Display important events in terminal.
        level = record.get("level")

        if level in ("WARNING", "CRITICAL"):

            print(
                f"[{level}] "
                f"{record.get('timestamp', 0):.2f}s | "
                f"{record.get('message', '')}"
            )

        return record

    # -------------------------------------------------
    # RECORD ALL EVENTS FROM CURRENT FRAME
    # -------------------------------------------------

    def log_frame(
        self,
        frame_number: int,
        frame,
        zone_result: dict,
        train_result: dict,
        risk_result: dict,
    ) -> list[dict]:

        frame_events = []

        sources = [
            ("zone_manager", zone_result),
            ("train_monitor", train_result),
            ("risk_engine", risk_result),
        ]

        for source_name, result in sources:

            for event in result.get("events", []):

                record = self.record_event(
                    event=event,
                    source=source_name,
                    frame_number=frame_number,
                    frame=frame,
                )

                frame_events.append(record)

        return frame_events

    # -------------------------------------------------
    # GET EVENT STATISTICS
    # -------------------------------------------------

    def get_statistics(self) -> dict:

        event_types = Counter(
            event.get("type", "unknown")
            for event in self.events
        )

        risk_events = [
            event
            for event in self.events
            if event["source"] == "risk_engine"
        ]

        risk_levels = Counter(
            event.get("level", "UNKNOWN")
            for event in risk_events
        )

        return {
            "total_events": len(self.events),

            "screenshots_saved": (
                self.screenshot_counter
            ),

            "zone_entry_events": event_types.get(
                "zone_entry",
                0,
            ),

            "zone_exit_events": event_types.get(
                "zone_exit",
                0,
            ),

            "track_lost_events": event_types.get(
                "track_lost",
                0,
            ),

            "train_state_changes": event_types.get(
                "train_state_change",
                0,
            ),

            "risk_state_changes": event_types.get(
                "risk_state_change",
                0,
            ),

            "warning_events": risk_levels.get(
                "WARNING",
                0,
            ),

            "critical_events": risk_levels.get(
                "CRITICAL",
                0,
            ),

            "event_types": dict(event_types),

            "risk_levels": dict(risk_levels),
        }

    # -------------------------------------------------
    # SAVE JSON REPORT
    # -------------------------------------------------

    def save_json_report(
        self,
        summary: dict,
        tracks=None,
    ) -> Path:

        report = {
            "project": PROJECT_NAME,

            "version": PROJECT_VERSION,

            "developer": DEVELOPER,

            "run_id": self.run_id,

            "video": self.video_name,

            "started_at": self.started_at,

            "completed_at": datetime.now(
                timezone.utc
            ).isoformat(),

            "summary": summary,

            "event_statistics": (
                self.get_statistics()
            ),

            "tracks": (
                tracks if tracks is not None else []
            ),

            "events": self.events,
        }

        with open(
            self.json_path,
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                report,
                file,
                indent=4,
                ensure_ascii=False,
            )

        print(
            f"[LOGGER] JSON report: {self.json_path}"
        )

        return self.json_path

    # -------------------------------------------------
    # SAVE CSV REPORT
    # -------------------------------------------------

    def save_csv_report(self) -> Path:

        fieldnames = [
            "event_id",
            "video",
            "frame_number",
            "timestamp",
            "source",
            "type",
            "level",
            "previous_level",
            "code",
            "message",
            "zone",
            "track_id",
            "class_name",
            "duration",
            "state",
            "previous_state",
            "object_ids",
            "screenshot",
        ]

        with open(
            self.csv_path,
            "w",
            newline="",
            encoding="utf-8",
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames,
                extrasaction="ignore",
            )

            writer.writeheader()

            for event in self.events:

                row = event.copy()

                object_ids = row.get(
                    "object_ids",
                    [],
                )

                row["object_ids"] = ", ".join(
                    str(track_id)
                    for track_id in object_ids
                )

                writer.writerow(row)

        print(
            f"[LOGGER] CSV report: {self.csv_path}"
        )

        return self.csv_path

    # -------------------------------------------------
    # SAVE ALL REPORTS
    # -------------------------------------------------

    def save_reports(
        self,
        summary: dict,
        tracks=None,
    ) -> dict:

        paths = {}

        if SAVE_JSON_REPORT:

            paths["json"] = str(
                self.save_json_report(
                    summary,
                    tracks,
                )
            )

        if SAVE_CSV_REPORT:

            paths["csv"] = str(
                self.save_csv_report()
            )

        if SAVE_SCREENSHOTS:

            paths["screenshots"] = str(
                self.screenshot_dir
            )

        print("\n[LOGGER] All enabled reports saved.")

        return paths

    # -------------------------------------------------
    # GET ALL EVENTS
    # -------------------------------------------------

    def get_events(self) -> list[dict]:

        return self.events.copy()