import math

from enum import Enum
from typing import Optional

from shapely.geometry import box
from shapely.ops import unary_union

from app.detector import Detection
from app.zone_manager import ZoneManager

from app.config import (
    TRAIN_CLASS_ID,
    TRAIN_MIN_CONFIDENCE,
    TRAIN_CONFIRM_FRAMES,
    TRAIN_STATE_CONFIRM_FRAMES,
    TRAIN_LOST_TIMEOUT,
    TRAIN_CROSSING_OVERLAP_THRESHOLD,
    TRAIN_APPROACH_OVERLAP_THRESHOLD,
)


# =====================================================
# TRAIN STATES
# =====================================================

class TrainState(str, Enum):

    NO_TRAIN = "NO_TRAIN_DETECTED"

    VISIBLE = "TRAIN_VISIBLE"

    APPROACHING = "APPROACHING"

    PASSING = "PASSING"

    DEPARTING = "DEPARTING"

    TEMPORARILY_LOST = "TEMPORARILY_LOST"


# =====================================================
# TRAIN MONITOR
# =====================================================

class TrainMonitor:

    def __init__(self, zone_manager: ZoneManager):

        self.zone_manager = zone_manager

        self.state = TrainState.NO_TRAIN

        self.previous_state = TrainState.NO_TRAIN

        self.last_visible_state = TrainState.NO_TRAIN

        self.current_time = 0.0

        self.first_seen: Optional[float] = None

        self.last_seen: Optional[float] = None

        self.candidate_first_seen: Optional[float] = None

        # Train confirmation state
        self.train_confirmed = False

        self.crossing_observed = False

        self.consecutive_detections = 0

        self.missing_frames = 0

        # Pending train-state confirmation
        self.pending_state = None

        self.pending_state_frames = 0

        self.events = []

        self.latest_result = {}

        self.minimum_confidence = (
            TRAIN_MIN_CONFIDENCE
        )

        self.confirm_frames = max(
            1,
            TRAIN_CONFIRM_FRAMES,
        )

        self.state_confirm_frames = max(
            1,
            TRAIN_STATE_CONFIRM_FRAMES,
        )

        self.lost_timeout = TRAIN_LOST_TIMEOUT

        self.crossing_threshold = (
            TRAIN_CROSSING_OVERLAP_THRESHOLD
        )

        self.approach_threshold = (
            TRAIN_APPROACH_OVERLAP_THRESHOLD
        )

        # Use the intersection of the rail zone
        # and pedestrian crossing.
        self.crossing_polygon = (
            zone_manager.polygons["crossing_zone"]
            .intersection(
                zone_manager.polygons["rail_zone"]
            )
        )

        if self.crossing_polygon.area <= 0:

            raise ValueError(
                "Crossing and rail zones must overlap."
            )

        self.approach_polygon = (
            zone_manager.polygons["approach_zone"]
        )

        print("[TRAIN] Optimized train monitor initialized.")

        print(
            f"[TRAIN] Minimum confidence: "
            f"{self.minimum_confidence}"
        )

        print(
            f"[TRAIN] Confirmation frames: "
            f"{self.confirm_frames}"
        )

        print(
            f"[TRAIN] State confirmation frames: "
            f"{self.state_confirm_frames}"
        )

    # -------------------------------------------------
    # FILTER VALID TRAIN DETECTIONS
    # -------------------------------------------------

    def get_train_detections(
        self,
        detections: list[Detection],
    ) -> list[Detection]:

        return [
            detection

            for detection in detections

            if detection.class_id == TRAIN_CLASS_ID

            and detection.confidence
            >= self.minimum_confidence

            and detection.area > 0
        ]

    # -------------------------------------------------
    # COMBINE TRAIN BOUNDING BOXES
    # -------------------------------------------------

    @staticmethod
    def get_train_geometry(
        train_detections: list[Detection],
    ):

        geometries = [
            box(*detection.bbox)

            for detection in train_detections

            if detection.area > 0
        ]

        if not geometries:
            return None

        return unary_union(geometries)

    # -------------------------------------------------
    # CALCULATE ZONE OVERLAP
    # -------------------------------------------------

    @staticmethod
    def calculate_overlap(
        train_geometry,
        zone_polygon,
    ) -> float:

        if (
            train_geometry is None
            or zone_polygon.area <= 0
        ):

            return 0.0

        intersection_area = (
            train_geometry
            .intersection(zone_polygon)
            .area
        )

        return float(
            intersection_area / zone_polygon.area
        )

    # -------------------------------------------------
    # ESTIMATE CURRENT GEOMETRIC TRAIN STATE
    # -------------------------------------------------

    def estimate_state(
        self,
        crossing_overlap: float,
        approach_overlap: float,
    ) -> TrainState:

        # Train occupies the crossing.
        if crossing_overlap >= self.crossing_threshold:

            return TrainState.PASSING

        # Previously observed crossing passage.
        if self.crossing_observed:

            return TrainState.DEPARTING

        # Train occupies the approach region.
        if approach_overlap >= self.approach_threshold:

            return TrainState.APPROACHING

        return TrainState.VISIBLE

    # -------------------------------------------------
    # UPDATE PENDING STATE CONFIRMATION
    # -------------------------------------------------

    def update_pending_state(
        self,
        estimated_state: TrainState,
    ):

        if estimated_state == self.pending_state:

            self.pending_state_frames += 1

        else:

            self.pending_state = estimated_state

            self.pending_state_frames = 1

    # -------------------------------------------------
    # CONFIRMED STATE CHANGE EVENT
    # -------------------------------------------------

    def change_state(
        self,
        new_state: TrainState,
        timestamp: float,
    ) -> Optional[dict]:

        if new_state == self.state:

            return None

        self.previous_state = self.state

        self.state = new_state

        event = {
            "type": "train_state_change",

            "previous_state": self.previous_state.value,

            "state": new_state.value,

            "timestamp": round(timestamp, 3),
        }

        self.events.append(event)

        return event

    # -------------------------------------------------
    # RESET TRAIN EPISODE
    # -------------------------------------------------

    def reset_episode(self):

        self.train_confirmed = False

        self.crossing_observed = False

        self.consecutive_detections = 0

        self.missing_frames = 0

        self.first_seen = None

        self.last_seen = None

        self.candidate_first_seen = None

        self.pending_state = None

        self.pending_state_frames = 0

        self.last_visible_state = TrainState.NO_TRAIN

    # -------------------------------------------------
    # UPDATE TRAIN MONITOR
    # -------------------------------------------------

    def update(
        self,
        detections: list[Detection],
        timestamp: float,
    ) -> dict:

        timestamp = float(timestamp)

        if not math.isfinite(timestamp):

            raise ValueError(
                "Invalid video timestamp."
            )

        if timestamp < self.current_time:

            raise ValueError(
                "Video timestamps must be increasing."
            )

        self.current_time = timestamp

        train_detections = (
            self.get_train_detections(
                detections
            )
        )

        candidate_visible = bool(
            train_detections
        )

        crossing_overlap = 0.0

        approach_overlap = 0.0

        estimated_state = TrainState.NO_TRAIN

        new_state = self.state

        frame_events = []

        # =============================================
        # VALID TRAIN DETECTIONS PRESENT
        # =============================================

        if candidate_visible:

            self.missing_frames = 0

            if self.consecutive_detections == 0:

                self.candidate_first_seen = timestamp

            self.consecutive_detections += 1

            train_geometry = (
                self.get_train_geometry(
                    train_detections
                )
            )

            crossing_overlap = self.calculate_overlap(
                train_geometry,
                self.crossing_polygon,
            )

            approach_overlap = self.calculate_overlap(
                train_geometry,
                self.approach_polygon,
            )

            estimated_state = self.estimate_state(
                crossing_overlap,
                approach_overlap,
            )

            self.update_pending_state(
                estimated_state
            )

            # -----------------------------------------
            # CONFIRM NEW TRAIN EPISODE
            # -----------------------------------------

            if not self.train_confirmed:

                if (
                    self.consecutive_detections
                    >= self.confirm_frames
                ):

                    self.train_confirmed = True

                    self.first_seen = (
                        self.candidate_first_seen
                    )

                    self.last_seen = timestamp

                    if (
                        self.pending_state_frames
                        >= self.state_confirm_frames
                    ):

                        new_state = estimated_state

                    else:

                        new_state = TrainState.VISIBLE

                else:

                    # Do not create a confirmed train
                    # event from isolated predictions.
                    new_state = TrainState.NO_TRAIN

            # -----------------------------------------
            # UPDATE CONFIRMED TRAIN EPISODE
            # -----------------------------------------

            if self.train_confirmed:

                self.last_seen = timestamp

                # Restore the previous visible state
                # after recovering a temporarily lost train.
                if self.state == TrainState.TEMPORARILY_LOST:

                    new_state = self.last_visible_state

                # Confirm actual state transitions.
                if (
                    self.pending_state_frames
                    >= self.state_confirm_frames
                ):

                    new_state = estimated_state

                if new_state == TrainState.PASSING:

                    self.crossing_observed = True

                self.last_visible_state = new_state

        # =============================================
        # NO VALID TRAIN DETECTIONS
        # =============================================

        else:

            self.consecutive_detections = 0

            self.candidate_first_seen = None

            self.pending_state = None

            self.pending_state_frames = 0

            if (
                self.train_confirmed
                and self.last_seen is not None
            ):

                self.missing_frames += 1

                time_since_seen = (
                    timestamp - self.last_seen
                )

                # -------------------------------------
                # CONFIRMED TRAIN DETECTION TIMEOUT
                # -------------------------------------

                if time_since_seen > self.lost_timeout:

                    new_state = TrainState.NO_TRAIN

                    self.reset_episode()

                # -------------------------------------
                # PREVIOUSLY OBSERVED DEPARTURE
                # -------------------------------------

                elif (
                    self.last_visible_state
                    == TrainState.DEPARTING
                ):

                    # Retain departure status briefly
                    # rather than displaying flickering
                    # temporary-loss alerts.
                    new_state = TrainState.DEPARTING

                # -------------------------------------
                # SHORT DETECTION INTERRUPTION
                # -------------------------------------

                elif (
                    self.missing_frames
                    < self.state_confirm_frames
                ):

                    # Preserve the last stable state for
                    # very short detection interruptions.
                    new_state = self.last_visible_state

                # -------------------------------------
                # POSSIBLE OCCLUSION
                # -------------------------------------

                else:

                    new_state = (
                        TrainState.TEMPORARILY_LOST
                    )

            else:

                new_state = TrainState.NO_TRAIN

                self.reset_episode()

        # =============================================
        # RECORD CONFIRMED STATE CHANGES
        # =============================================

        event = self.change_state(
            new_state,
            timestamp,
        )

        if event is not None:

            frame_events.append(event)

        # =============================================
        # CALCULATE TRAIN STATISTICS
        # =============================================

        visible_duration = 0.0

        if (
            self.first_seen is not None
            and self.last_seen is not None
        ):

            visible_duration = max(
                0.0,
                self.last_seen - self.first_seen,
            )

        track_ids = sorted({
            detection.track_id

            for detection in train_detections

            if detection.track_id is not None
        })

        max_confidence = max(
            (
                detection.confidence

                for detection in train_detections
            ),

            default=0.0,
        )

        time_since_seen = (

            round(
                timestamp - self.last_seen,
                3,
            )

            if self.last_seen is not None

            else None
        )

        # =============================================
        # BUILD FINAL RESULT
        # =============================================

        self.latest_result = {

            "timestamp": round(timestamp, 3),

            "state": self.state.value,

            "previous_state": self.previous_state.value,

            "last_visible_state": (
                self.last_visible_state.value
            ),

            "estimated_state": (
                estimated_state.value
            ),

            "train_confirmed": self.train_confirmed,

            "candidate_visible": candidate_visible,

            "train_visible": (
                self.train_confirmed
                and candidate_visible
            ),

            "potentially_present": (
                self.train_confirmed
                or candidate_visible
            ),

            "approaching": (
                self.state == TrainState.APPROACHING
            ),

            "passing": (
                self.state == TrainState.PASSING
            ),

            "departing": (
                self.state == TrainState.DEPARTING
            ),

            # Immediate geometric evidence, available
            # to the upcoming risk engine without
            # waiting for a stable state transition.
            "passing_evidence": (
                candidate_visible
                and crossing_overlap
                >= self.crossing_threshold
            ),

            "approaching_evidence": (
                candidate_visible

                and approach_overlap
                >= self.approach_threshold

                and not self.crossing_observed
            ),

            "crossing_overlap": round(
                crossing_overlap,
                4,
            ),

            "approach_overlap": round(
                approach_overlap,
                4,
            ),

            "visible_duration": round(
                visible_duration,
                3,
            ),

            "consecutive_detections": (
                self.consecutive_detections
            ),

            "pending_state_frames": (
                self.pending_state_frames
            ),

            "missing_frames": self.missing_frames,

            "time_since_seen": time_since_seen,

            "detection_count": len(train_detections),

            "track_ids": track_ids,

            "confidence": round(
                max_confidence,
                4,
            ),

            "events": frame_events,
        }

        return self.latest_result

    # -------------------------------------------------
    # GET CURRENT TRAIN STATE
    # -------------------------------------------------

    def get_state(self) -> dict:

        return self.latest_result.copy()

    # -------------------------------------------------
    # GET ALL TRAIN EVENTS
    # -------------------------------------------------

    def get_events(self) -> list[dict]:

        return self.events.copy()