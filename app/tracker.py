"""
RailGuard AI - Object Tracking
Version: 1.2.0
Developer: Muhammad Ali

Tracking pipeline:
    YOLO26s
        -> BoT-SORT
        -> Confidence Filtering
        -> Duplicate Suppression
        -> Stable ID Assignment
        -> Track History Management
"""

import math
import json

from pathlib import Path
from dataclasses import dataclass, field, replace
from collections import Counter, deque
from typing import Dict, List, Optional, Tuple

from app import config as cfg
from app.detector import ObjectDetector, Detection


# ============================================================
# TRACK RECORD
# ============================================================

@dataclass
class TrackRecord:

    track_id: int

    class_id: int

    class_name: str

    first_seen: float

    last_seen: float

    bbox: Tuple[int, int, int, int]

    confidence: float

    frames_seen: int = 0

    raw_ids: set = field(default_factory=set)

    history: deque = field(

        default_factory=lambda: deque(

            maxlen=getattr(
                cfg,
                "TRACK_HISTORY_LENGTH",
                50,
            )

        )

    )

    @property
    def duration(self):

        return max(
            0.0,
            self.last_seen - self.first_seen,
        )

    @property
    def center(self):

        x1, y1, x2, y2 = self.bbox

        return (
            (x1 + x2) // 2,
            (y1 + y2) // 2,
        )

    @property
    def bottom_center(self):

        x1, y1, x2, y2 = self.bbox

        return (
            (x1 + x2) // 2,
            y2,
        )

    def to_dict(self):

        return {

            "track_id": self.track_id,

            "class_id": self.class_id,

            "class_name": self.class_name,

            "confidence": round(
                self.confidence,
                4,
            ),

            "bbox": list(self.bbox),

            "center": list(self.center),

            "bottom_center": list(
                self.bottom_center
            ),

            "first_seen": round(
                self.first_seen,
                3,
            ),

            "last_seen": round(
                self.last_seen,
                3,
            ),

            "duration": round(
                self.duration,
                3,
            ),

            "frames_seen": self.frames_seen,

            "raw_track_ids": sorted(
                self.raw_ids
            ),

            "history": [

                list(point)

                for point in self.history

            ],

        }


# ============================================================
# OBJECT TRACKER
# ============================================================

class ObjectTracker:

    def __init__(
        self,
        detector: Optional[ObjectDetector] = None,
        tracker_config=None,
    ):

        self.detector = (

            detector

            if detector is not None

            else ObjectDetector()

        )

        self.model = self.detector.model

        self.tracker_config = Path(

            tracker_config

            if tracker_config is not None

            else cfg.TRACKER_CONFIG

        )

        if not self.tracker_config.is_file():

            raise FileNotFoundError(

                f"Tracker configuration not found: "
                f"{self.tracker_config}"

            )

        # ====================================================
        # TRACKING PARAMETERS
        # ====================================================

        self.tracking_confidence = getattr(

            cfg,

            "TRACKING_CONFIDENCE_THRESHOLD",

            0.10,

        )

        self.lost_timeout = getattr(

            cfg,

            "TRACK_LOST_TIMEOUT",

            1.0,

        )

        self.history_length = getattr(

            cfg,

            "TRACK_HISTORY_LENGTH",

            50,

        )

        # Duplicate suppression parameters.

        self.duplicate_iou_threshold = 0.60

        self.duplicate_containment_threshold = 0.85

        self.established_track_frames = 3

        # Short-term ID recovery parameters.

        self.recovery_timeout = 0.65

        self.recovery_min_score = 0.45

        self.recovery_margin = 0.12

        self.raw_id_timeout = 3.0

        self.reset()

    # ========================================================
    # RESET TRACKING STATISTICS
    # ========================================================

    def reset(self):

        self.tracks: Dict[int, TrackRecord] = {}

        self.raw_to_stable = {}

        self.active_track_ids = set()

        self.next_track_id = 1

        self.processed_frames = 0

        self.timestamp = 0.0

        self.last_timestamp = None

        self.raw_detections = 0

        self.accepted_detections = 0

        self.rejected_detections = 0

        self.duplicate_detections = 0

        self.recovered_ids = 0

        self.accepted_by_class = Counter()

        self.rejected_by_class = Counter()

        self.rejection_reasons = Counter()

    # ========================================================
    # BOUNDING BOX UTILITIES
    # ========================================================

    @staticmethod
    def _box_area(bbox):

        x1, y1, x2, y2 = bbox

        return (

            max(0, x2 - x1)

            * max(0, y2 - y1)

        )

    @staticmethod
    def _intersection(box_a, box_b):

        x1 = max(box_a[0], box_b[0])

        y1 = max(box_a[1], box_b[1])

        x2 = min(box_a[2], box_b[2])

        y2 = min(box_a[3], box_b[3])

        return (

            max(0, x2 - x1)

            * max(0, y2 - y1)

        )

    @classmethod
    def _iou(cls, box_a, box_b):

        intersection = cls._intersection(

            box_a,

            box_b,

        )

        union = (

            cls._box_area(box_a)

            + cls._box_area(box_b)

            - intersection

        )

        return (

            intersection / union

            if union > 0

            else 0.0

        )

    @classmethod
    def _containment(cls, box_a, box_b):

        minimum_area = min(

            cls._box_area(box_a),

            cls._box_area(box_b),

        )

        if minimum_area <= 0:
            return 0.0

        return (

            cls._intersection(box_a, box_b)

            / minimum_area

        )

    @staticmethod
    def _center_distance(box_a, box_b):

        ax = (box_a[0] + box_a[2]) / 2
        ay = (box_a[1] + box_a[3]) / 2

        bx = (box_b[0] + box_b[2]) / 2
        by = (box_b[1] + box_b[3]) / 2

        return math.hypot(

            ax - bx,

            ay - by,

        )

    @staticmethod
    def _normalized_center_distance(
        box_a,
        box_b,
    ):

        ax = (box_a[0] + box_a[2]) / 2
        ay = (box_a[1] + box_a[3]) / 2

        bx = (box_b[0] + box_b[2]) / 2
        by = (box_b[1] + box_b[3]) / 2

        width = max(

            box_a[2] - box_a[0],

            box_b[2] - box_b[0],

            1,

        )

        height = max(

            box_a[3] - box_a[1],

            box_b[3] - box_b[1],

            1,

        )

        return (

            abs(ax - bx) / width,

            abs(ay - by) / height,

        )

    # ========================================================
    # RECORD REJECTED DETECTION
    # ========================================================

    def _reject(
        self,
        detection,
        reason,
    ):

        self.rejected_detections += 1

        self.rejected_by_class[

            detection.class_name

        ] += 1

        self.rejection_reasons[
            reason
        ] += 1

    # ========================================================
    # CONFIDENCE THRESHOLDS
    # ========================================================

    def _confidence_threshold(
        self,
        detection,
    ):

        class_thresholds = getattr(

            cfg,

            "CLASS_CONFIDENCE_THRESHOLDS",

            {

                0: 0.25,

                6: 0.35,

                16: 0.15,

            },

        )

        untracked_thresholds = getattr(

            cfg,

            "UNTRACKED_CLASS_CONFIDENCE_THRESHOLDS",

            getattr(

                cfg,

                "UNTRACKED_CONFIDENCE_THRESHOLDS",

                {

                    0: 0.40,

                    6: 0.50,

                    16: 0.25,

                },

            ),

        )

        if detection.track_id is None:

            thresholds = untracked_thresholds

            default = 0.40

        else:

            thresholds = class_thresholds

            default = getattr(

                cfg,

                "CONFIDENCE_THRESHOLD",

                0.25,

            )

        return float(

            thresholds.get(

                detection.class_id,

                thresholds.get(

                    detection.class_name,

                    default,

                ),

            )

        )

    # ========================================================
    # FILTER INVALID DETECTIONS
    # ========================================================

    def _filter_detections(
        self,
        detections,
    ):

        filtered = []

        for detection in detections:

            if detection.class_id not in cfg.CLASS_IDS:

                self._reject(

                    detection,

                    "unsupported_class",

                )

                continue

            confidence = float(
                detection.confidence
            )

            if not math.isfinite(confidence):

                self._reject(

                    detection,

                    "invalid_confidence",

                )

                continue

            x1, y1, x2, y2 = detection.bbox

            width = x2 - x1

            height = y2 - y1

            if (

                width < getattr(
                    cfg,
                    "MIN_BOX_WIDTH",
                    4,
                )

                or height < getattr(
                    cfg,
                    "MIN_BOX_HEIGHT",
                    4,
                )

            ):

                self._reject(

                    detection,

                    "small_or_invalid_box",

                )

                continue

            if getattr(

                cfg,

                "ENABLE_CLASS_CONFIDENCE_FILTER",

                True,

            ):

                threshold = (

                    self._confidence_threshold(
                        detection
                    )

                )

                if confidence < threshold:

                    self._reject(

                        detection,

                        "low_confidence",

                    )

                    continue

            filtered.append(detection)

        return filtered

    # ========================================================
    # LOOK UP STABLE TRACK ID
    # ========================================================

    def _lookup_stable_id(
        self,
        detection,
    ):

        if detection.track_id is None:
            return None

        key = (

            int(detection.class_id),

            int(detection.track_id),

        )

        entry = self.raw_to_stable.get(key)

        if entry is None:
            return None

        stable_id, last_seen = entry

        if (

            self.timestamp - last_seen

            > self.raw_id_timeout

        ):

            return None

        record = self.tracks.get(
            stable_id
        )

        if record is None:
            return None

        if record.class_id != detection.class_id:

            return None

        return stable_id

    # ========================================================
    # CHECK ESTABLISHED TRACK
    # ========================================================

    def _is_established(
        self,
        detection,
    ):

        stable_id = self._lookup_stable_id(
            detection
        )

        if stable_id is None:
            return False

        return (

            self.tracks[stable_id].frames_seen

            >= self.established_track_frames

        )

    # ========================================================
    # DUPLICATE DETECTION CHECK
    # ========================================================

    def _is_duplicate(
        self,
        primary,
        candidate,
    ):

        # Never suppress different object classes.

        if primary.class_id != candidate.class_id:

            return False

        primary_id = self._lookup_stable_id(
            primary
        )

        candidate_id = self._lookup_stable_id(
            candidate
        )

        primary_established = self._is_established(
            primary
        )

        candidate_established = self._is_established(
            candidate
        )

        # Two established, independent tracks should
        # not be merged solely because they overlap.

        if (

            primary_id is not None

            and candidate_id is not None

            and primary_id != candidate_id

            and primary_established

            and candidate_established

        ):

            return False

        box_a = primary.bbox

        box_b = candidate.bbox

        iou = self._iou(
            box_a,
            box_b,
        )

        containment = self._containment(

            box_a,

            box_b,

        )

        dx, dy = self._normalized_center_distance(

            box_a,

            box_b,

        )

        # Same raw tracker identity.

        if (

            primary.track_id is not None

            and primary.track_id
            == candidate.track_id

            and containment >= 0.30

        ):

            return True

        # Strong spatial overlap.

        if iou >= self.duplicate_iou_threshold:

            return True

        # One bounding box is contained within another.

        if (

            containment
            >= self.duplicate_containment_threshold

            and dx <= 0.40

            and dy <= 0.30

        ):

            return True

        # A lower-confidence, provisional detection
        # close to an established track may be a
        # duplicate of the same object.
        #
        # Conservative geometry and confidence
        # conditions reduce false suppression.

        if (

            primary_established

            and not candidate_established

            and containment >= 0.30

            and dx <= 0.55

            and dy <= 0.25

            and candidate.confidence

            <= primary.confidence * 0.75

        ):

            area_a = self._box_area(box_a)

            area_b = self._box_area(box_b)

            area_ratio = (

                min(area_a, area_b)

                / max(area_a, area_b, 1)

            )

            if area_ratio >= 0.45:

                return True

        return False

    # ========================================================
    # DUPLICATE SUPPRESSION
    # ========================================================

    def _suppress_duplicates(
        self,
        detections,
    ):

        # Prefer higher confidence with a small bonus
        # for established tracking identities.

        def priority(detection):

            bonus = (

                0.08

                if self._is_established(detection)

                else 0.0

            )

            return float(

                detection.confidence

            ) + bonus

        ordered = sorted(

            detections,

            key=priority,

            reverse=True,

        )

        retained = []

        for detection in ordered:

            duplicate = any(

                self._is_duplicate(

                    existing,

                    detection,

                )

                for existing in retained

            )

            if duplicate:

                self.duplicate_detections += 1

                self._reject(

                    detection,

                    "duplicate_detection",

                )

                continue

            retained.append(detection)

        return retained

    # ========================================================
    # SHORT-TERM ID RECOVERY SCORE
    # ========================================================

    def _recovery_score(
        self,
        detection,
        track,
    ):

        if detection.class_id != track.class_id:

            return None

        elapsed = (

            self.timestamp - track.last_seen

        )

        if elapsed < 0:

            return None

        if elapsed > self.recovery_timeout:

            return None

        box_a = detection.bbox

        box_b = track.bbox

        iou = self._iou(

            box_a,

            box_b,

        )

        dx, dy = self._normalized_center_distance(

            box_a,

            box_b,

        )

        area_a = self._box_area(box_a)

        area_b = self._box_area(box_b)

        size_ratio = (

            min(area_a, area_b)

            / max(area_a, area_b, 1)

        )

        if size_ratio < 0.45:

            return None

        if dx > 0.60 or dy > 0.50:

            return None

        if iou < 0.25:

            return None

        proximity = max(

            0.0,

            1.0 - math.hypot(dx, dy),

        )

        score = (

            0.70 * iou

            + 0.30 * proximity

        )

        if score < self.recovery_min_score:

            return None

        return score

    # ========================================================
    # RECOVER MISSING TRACK IDENTITIES
    # ========================================================

    def _recover_assignments(
        self,
        detections,
        assignments,
        used_ids,
    ):

        proposals = []

        for index, detection in enumerate(
            detections
        ):

            if index in assignments:
                continue

            candidates = []

            for track_id, track in (
                self.tracks.items()
            ):

                if track_id in used_ids:
                    continue

                score = self._recovery_score(

                    detection,

                    track,

                )

                if score is not None:

                    candidates.append(

                        (score, track_id)

                    )

            candidates.sort(reverse=True)

            if not candidates:

                continue

            best_score, best_id = candidates[0]

            # Reject ambiguous identity recovery.

            if len(candidates) > 1:

                second_score = candidates[1][0]

                if (

                    best_score - second_score

                    < self.recovery_margin

                ):

                    continue

            proposals.append(

                (best_score, index, best_id)

            )

        # Multiple new detections must not recover
        # the same previous tracking identity.

        grouped = {}

        for score, index, track_id in proposals:

            grouped.setdefault(

                track_id,

                [],

            ).append(

                (score, index)

            )

        for track_id, options in grouped.items():

            options.sort(reverse=True)

            best_score, index = options[0]

            if len(options) > 1:

                second_score = options[1][0]

                if (

                    best_score - second_score

                    < self.recovery_margin

                ):

                    continue

            if index in assignments:

                continue

            if track_id in used_ids:

                continue

            assignments[index] = track_id

            used_ids.add(track_id)

            self.recovered_ids += 1

    # ========================================================
    # ASSIGN STABLE TRACK IDs
    # ========================================================

    def _assign_stable_ids(
        self,
        detections,
    ):

        assignments = {}

        used_ids = set()

        # Step 1: Preserve previously assigned IDs.

        for index, detection in enumerate(

            detections

        ):

            stable_id = self._lookup_stable_id(

                detection

            )

            if stable_id is None:

                continue

            if stable_id in used_ids:

                continue

            assignments[index] = stable_id

            used_ids.add(stable_id)

        # Step 2: Recover recent tracks when raw IDs
        # change or temporarily disappear.

        self._recover_assignments(

            detections,

            assignments,

            used_ids,

        )

        # Step 3: Allocate IDs for genuinely new tracks.

        for index, detection in enumerate(

            detections

        ):

            if index in assignments:

                continue

            # A valid but untracked detection remains
            # untracked unless recovery was successful.

            if detection.track_id is None:

                continue

            stable_id = self.next_track_id

            self.next_track_id += 1

            assignments[index] = stable_id

            used_ids.add(stable_id)

        return assignments

    # ========================================================
    # UPDATE TRACK RECORD
    # ========================================================

    def _update_track_record(

        self,

        detection,

        stable_id,

        raw_id,

    ):

        record = self.tracks.get(
            stable_id
        )

        if record is None:

            record = TrackRecord(

                track_id=stable_id,

                class_id=int(
                    detection.class_id
                ),

                class_name=detection.class_name,

                first_seen=self.timestamp,

                last_seen=self.timestamp,

                bbox=tuple(
                    detection.bbox
                ),

                confidence=float(

                    detection.confidence

                ),

                history=deque(

                    maxlen=self.history_length

                ),

            )

            self.tracks[stable_id] = record

        record.last_seen = self.timestamp

        record.bbox = tuple(
            detection.bbox
        )

        record.confidence = float(

            detection.confidence

        )

        record.frames_seen += 1

        record.history.append(

            record.bottom_center

        )

        if raw_id is not None:

            raw_id = int(raw_id)

            record.raw_ids.add(raw_id)

            key = (

                int(detection.class_id),

                raw_id,

            )

            self.raw_to_stable[key] = (

                stable_id,

                self.timestamp,

            )

        self.active_track_ids.add(
            stable_id
        )

    # ========================================================
    # PROCESS DETECTIONS
    # ========================================================

    def _process_detections(
        self,
        detections,
    ):

        self.raw_detections += len(
            detections
        )

        # Stage 1: Confidence filtering.

        detections = self._filter_detections(

            detections

        )

        # Stage 2: Duplicate suppression.

        detections = self._suppress_duplicates(

            detections

        )

        # Stage 3: Application-level stable IDs.

        assignments = self._assign_stable_ids(

            detections

        )

        final_detections = []

        self.active_track_ids.clear()

        for index, detection in enumerate(

            detections

        ):

            raw_id = detection.track_id

            stable_id = assignments.get(
                index
            )

            # Preserve the original Detection interface.

            output_detection = replace(

                detection,

                track_id=stable_id,

            )

            if stable_id is not None:

                self._update_track_record(

                    output_detection,

                    stable_id,

                    raw_id,

                )

            final_detections.append(

                output_detection

            )

            self.accepted_detections += 1

            self.accepted_by_class[

                detection.class_name

            ] += 1

        # Remove expired raw ID mappings.
        # Track records remain available for reports.

        expired_keys = [

            key

            for key, (_, last_seen) in

            self.raw_to_stable.items()

            if (

                self.timestamp - last_seen

                > self.raw_id_timeout

            )

        ]

        for key in expired_keys:

            del self.raw_to_stable[key]

        return final_detections

    # ========================================================
    # MAIN TRACKING UPDATE
    # ========================================================

    def update(
        self,
        frame,
        timestamp=0.0,
    ) -> List[Detection]:

        if frame is None or frame.size == 0:

            raise ValueError(

                "Cannot track objects in an empty frame."

            )

        timestamp = float(timestamp)

        if not math.isfinite(timestamp):

            raise ValueError(

                "Timestamp must be finite."

            )

        if (

            self.last_timestamp is not None

            and timestamp < self.last_timestamp

        ):

            raise ValueError(

                "Tracking timestamps must be "
                "non-decreasing."

            )

        self.timestamp = timestamp

        self.last_timestamp = timestamp

        self.processed_frames += 1

        # Obtain inference settings from ObjectDetector.

        options = dict(

            self.detector.get_inference_options()

        )

        options.pop("source", None)

        options.update({

            "conf": self.tracking_confidence,

            "tracker": str(
                self.tracker_config
            ),

            "persist": getattr(

                cfg,

                "PERSIST_TRACKS",

                True,

            ),

            "verbose": False,

            "stream": False,

        })

        # Only one model inference per frame.

        results = self.model.track(

            source=frame,

            **options,

        )

        if results is None or len(results) == 0:

            return self._process_detections([])

        detections = self.detector.parse_result(

            results[0],

            frame.shape,

        )

        return self._process_detections(

            list(detections)

        )

    # ========================================================
    # GET TRACK HISTORY
    # ========================================================

    def get_track_history(
        self,
        track_id,
    ):

        record = self.tracks.get(

            int(track_id)

        )

        if record is None:

            return []

        return list(record.history)

    # ========================================================
    # GET SINGLE TRACK
    # ========================================================

    def get_track(
        self,
        track_id,
    ):

        record = self.tracks.get(

            int(track_id)

        )

        return (

            record.to_dict()

            if record is not None

            else None

        )

    # ========================================================
    # GET ACTIVE TRACKS
    # ========================================================

    def get_active_tracks(self):

        return [

            self.tracks[track_id].to_dict()

            for track_id in sorted(

                self.active_track_ids

            )

        ]

    # ========================================================
    # GET RECENTLY LOST TRACKS
    # ========================================================

    def get_recently_lost_tracks(
        self,
        timeout=None,
    ):

        timeout = (

            self.lost_timeout

            if timeout is None

            else float(timeout)

        )

        lost_tracks = []

        for track_id, track in (

            self.tracks.items()

        ):

            if track_id in self.active_track_ids:

                continue

            lost_seconds = (

                self.timestamp - track.last_seen

            )

            if 0 <= lost_seconds <= timeout:

                item = track.to_dict()

                item["lost_seconds"] = round(

                    lost_seconds,

                    3,

                )

                item["status"] = "temporarily_lost"

                lost_tracks.append(item)

        return lost_tracks

    # ========================================================
    # COUNT UNIQUE OBJECTS
    # ========================================================

    def count_unique_objects(
        self,
        class_name=None,
    ):

        counts = Counter(

            track.class_name

            for track in self.tracks.values()

        )

        if class_name is not None:

            return counts.get(

                class_name,

                0,

            )

        return dict(counts)

    # ========================================================
    # TRACKING STATISTICS
    # ========================================================

    def get_statistics(self):

        active_objects = Counter(

            self.tracks[track_id].class_name

            for track_id in self.active_track_ids

        )

        return {

            "processed_frames": (

                self.processed_frames

            ),

            "timestamp": round(

                self.timestamp,

                3,

            ),

            "active_tracks": len(

                self.active_track_ids

            ),

            "total_tracks": len(

                self.tracks

            ),

            "active_objects": dict(

                active_objects

            ),

            "unique_objects": (

                self.count_unique_objects()

            ),

            "recently_lost_tracks": len(

                self.get_recently_lost_tracks()

            ),

            "duplicate_detections": (

                self.duplicate_detections

            ),

            "recovered_ids": (

                self.recovered_ids

            ),

        }

    # ========================================================
    # DETECTION FILTER STATISTICS
    # ========================================================

    def get_filter_statistics(self):

        rejection_rate = (

            100.0

            * self.rejected_detections

            / self.raw_detections

            if self.raw_detections > 0

            else 0.0

        )

        return {

            "raw_detections": (

                self.raw_detections

            ),

            "accepted_detections": (

                self.accepted_detections

            ),

            "rejected_detections": (

                self.rejected_detections

            ),

            "duplicate_detections": (

                self.duplicate_detections

            ),

            "recovered_ids": (

                self.recovered_ids

            ),

            "rejection_rate": round(

                rejection_rate,

                2,

            ),

            "accepted_by_class": dict(

                self.accepted_by_class

            ),

            "rejected_by_class": dict(

                self.rejected_by_class

            ),

            "rejection_reasons": dict(

                self.rejection_reasons

            ),

        }

    # ========================================================
    # EXPORT TRACK HISTORY
    # ========================================================

    def export_tracks(
        self,
        output_path=None,
    ):

        exported = []

        for track_id in sorted(self.tracks):

            track = self.tracks[track_id]

            item = track.to_dict()

            item["status"] = (

                "active"

                if track_id in self.active_track_ids

                else "inactive"

            )

            exported.append(item)

        if output_path is not None:

            path = Path(output_path)

            path.parent.mkdir(

                parents=True,

                exist_ok=True,

            )

            with path.open(

                "w",

                encoding="utf-8",

            ) as file:

                json.dump(

                    exported,

                    file,

                    indent=4,

                )

        return exported


# Backward-compatible class name.

MultiObjectTracker = ObjectTracker