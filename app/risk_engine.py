"""
RailGuard AI - Risk Engine
Version: 1.2.0
Developer: Muhammad Ali

Responsibilities:
    - Evaluate railway crossing conditions
    - Combine train and zone observations
    - Handle unresolved crossing occupancy
    - Distinguish visible and uncertain users
    - Stabilize risk transitions
    - Generate individual zone risk levels
    - Maintain warning and critical event statistics
"""

import math

from enum import Enum
from copy import deepcopy
from typing import Dict, List, Optional


from app.config import (
    OCCUPANCY_WARNING_SECONDS,
    OCCUPANCY_ALERT_SECONDS,
    RISK_CONFIRM_FRAMES,
    CRITICAL_RISK_CONFIRM_FRAMES,
    RISK_CLEAR_DELAY_SECONDS,
)


# ============================================================
# RISK LEVELS
# ============================================================

class RiskLevel(str, Enum):

    NORMAL = "NORMAL"
    OCCUPIED = "OCCUPIED"
    UNKNOWN = "UNKNOWN"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"


RISK_PRIORITY = {

    RiskLevel.NORMAL: 0,

    RiskLevel.OCCUPIED: 1,

    RiskLevel.UNKNOWN: 2,

    RiskLevel.WARNING: 3,

    RiskLevel.CRITICAL: 4,

}


# ============================================================
# RISK ENGINE
# ============================================================

class RiskEngine:

    def __init__(self):

        self.reset()

    # ========================================================
    # RESET ENGINE
    # ========================================================

    def reset(self):

        self.current_level = RiskLevel.NORMAL

        self.previous_level = RiskLevel.NORMAL

        self.current_code = "INITIALIZED"

        self.current_message = (

            "Monitoring initialized."

        )

        self.pending_level = None

        self.pending_code = None

        self.pending_frames = 0

        self.pending_since = None

        self.warning_count = 0

        self.critical_count = 0

        self.total_state_changes = 0

        self.processed_frames = 0

        self.last_timestamp = None

        self.events = []

        self.latest_state = {}

        self.frames_by_level = {

            level.value: 0

            for level in RiskLevel

        }

    # ========================================================
    # OBJECT IDENTIFICATION
    # ========================================================

    @staticmethod
    def _object_key(obj):

        track_id = obj.get("track_id")

        if track_id is not None:

            return (

                "track",

                int(track_id),

            )

        return (

            "untracked",

            obj.get("class_id"),

            tuple(obj.get("bbox", [])),

        )

    # ========================================================
    # REMOVE DUPLICATE OBJECTS
    # ========================================================

    def _unique_objects(self, *groups):

        unique = {}

        for group in groups:

            for obj in group:

                key = self._object_key(obj)

                if key not in unique:

                    unique[key] = dict(obj)

                else:

                    old = unique[key]

                    old_duration = float(

                        old.get("duration") or 0.0

                    )

                    new_duration = float(

                        obj.get("duration") or 0.0

                    )

                    old["duration"] = max(

                        old_duration,

                        new_duration,

                    )

                    # Preserve unresolved-user information.

                    for name in (

                        "last_known_zones",

                        "visibility",

                        "lost_seconds",

                        "current_bbox",

                        "current_bottom_center",

                    ):

                        if name in obj:

                            old.setdefault(

                                name,

                                obj[name],

                            )

        return list(unique.values())

    # ========================================================
    # MAXIMUM OCCUPANCY DURATION
    # ========================================================

    @staticmethod
    def _max_duration(objects):

        return max(

            (

                float(

                    obj.get("duration") or 0.0

                )

                for obj in objects

            ),

            default=0.0,

        )

    # ========================================================
    # CREATE RISK DECISION
    # ========================================================

    @staticmethod
    def _decision(

        level,

        code,

        message,

        objects=None,

    ):

        return {

            "level": level,

            "code": code,

            "message": message,

            "affected_objects": (

                objects if objects is not None else []

            ),

        }

    # ========================================================
    # COLLECT CURRENT SCENE
    # ========================================================

    def _collect_scene(

        self,

        zone_result,

        train_result,

    ):

        zones = zone_result.get(

            "zones",

            {},

        )

        crossing = zones.get(

            "crossing_zone",

            {},

        )

        rail = zones.get(

            "rail_zone",

            {},

        )

        approach = zones.get(

            "approach_zone",

            {},

        )

        observed_exits = zone_result.get(

            "observed_exits",

            [],

        )

        exit_ids = {

            int(track_id)

            for track_id in zone_result.get(

                "observed_exit_ids",

                [],

            )

            if track_id is not None

        }

        # ----------------------------------------------------
        # Currently visible users
        # ----------------------------------------------------

        crossing_users = self._unique_objects(

            crossing.get("users", [])

        )

        rail_users = self._unique_objects(

            rail.get("users", [])

        )

        approach_users = self._unique_objects(

            approach.get("users", [])

        )

        def exclude_confirmed_exits(objects):

            return [

                obj

                for obj in objects

                if (

                    obj.get("track_id") is None

                    or int(obj["track_id"])

                    not in exit_ids

                )

            ]

        crossing_users = exclude_confirmed_exits(

            crossing_users

        )

        approach_users = exclude_confirmed_exits(

            approach_users

        )

        # Visible rail occupancy always takes priority.
        # Never remove it simply because an exit ID exists.

        monitored_users = self._unique_objects(

            crossing_users,

            rail_users,

        )

        visible_keys = {

            self._object_key(obj)

            for obj in monitored_users

        }

        # ----------------------------------------------------
        # Temporarily lost users
        # ----------------------------------------------------

        lost_crossing_users = self._unique_objects(

            crossing.get(

                "recently_lost_users",

                [],

            )

        )

        lost_rail_users = self._unique_objects(

            rail.get(

                "recently_lost_users",

                [],

            )

        )

        # ----------------------------------------------------
        # Long-term unresolved crossing users
        # ----------------------------------------------------

        unresolved_users = self._unique_objects(

            zone_result.get(

                "unresolved_users",

                [],

            ),

            crossing.get(

                "unresolved_users",

                [],

            ),

            rail.get(

                "unresolved_users",

                [],

            ),

        )

        # ----------------------------------------------------
        # Remove resolved or currently observed users
        # ----------------------------------------------------

        def filter_uncertain(objects):

            result = []

            for obj in objects:

                track_id = obj.get("track_id")

                if (

                    track_id is not None

                    and int(track_id) in exit_ids

                ):

                    continue

                if self._object_key(obj) in visible_keys:

                    continue

                result.append(dict(obj))

            return result

        lost_crossing_users = filter_uncertain(

            lost_crossing_users

        )

        lost_rail_users = filter_uncertain(

            lost_rail_users

        )

        unresolved_users = filter_uncertain(

            unresolved_users

        )

        recently_lost_users = self._unique_objects(

            lost_crossing_users,

            lost_rail_users,

        )

        # A user can exist in both lists.
        # Count each stable identity only once.

        uncertain_users = self._unique_objects(

            unresolved_users,

            recently_lost_users,

        )

        # ----------------------------------------------------
        # Rail intrusions outside the marked crossing
        # ----------------------------------------------------

        crossing_keys = {

            self._object_key(obj)

            for obj in crossing_users

        }

        rail_intrusions = [

            obj

            for obj in rail_users

            if self._object_key(obj) not in crossing_keys

        ]

        # ----------------------------------------------------
        # Rail-related unresolved occupancy
        # ----------------------------------------------------

        unresolved_rail_users = [

            obj

            for obj in unresolved_users

            if "rail_zone" in obj.get(

                "last_known_zones",

                [],

            )

        ]

        uncertain_rail_users = self._unique_objects(

            lost_rail_users,

            unresolved_rail_users,

        )

        # ----------------------------------------------------
        # Train information
        # ----------------------------------------------------

        train_state = train_result.get(

            "state",

            "NO_TRAIN_DETECTED",

        )

        if isinstance(train_state, Enum):

            train_state = train_state.value

        train_confirmed = bool(

            train_result.get(

                "train_confirmed",

                False,

            )

        )

        train_visible = bool(

            train_result.get(

                "train_visible",

                False,

            )

        )

        train_candidate = bool(

            train_result.get(

                "candidate_visible",

                False,

            )

        )

        train_present = bool(

            train_result.get(

                "potentially_present",

                False,

            )

            or train_confirmed

            or train_visible

            or train_candidate

            or train_state not in (

                "NO_TRAIN_DETECTED",

                "NO_TRAIN",

            )

        )

        current_train_evidence = (

            train_visible

            or train_candidate

        )

        passing_evidence = bool(

            train_result.get(

                "passing_evidence",

                train_state == "PASSING",

            )

        )

        approaching_evidence = bool(

            train_result.get(

                "approaching_evidence",

                train_state == "APPROACHING",

            )

        )

        passing_now = (

            current_train_evidence

            and passing_evidence

        )

        approaching_now = (

            current_train_evidence

            and approaching_evidence

        )

        return {

            "zones": zones,

            "crossing_users": crossing_users,

            "rail_users": rail_users,

            "approach_users": approach_users,

            "monitored_users": monitored_users,

            "uncertain_users": uncertain_users,

            "recently_lost_users": recently_lost_users,

            "unresolved_users": unresolved_users,

            "uncertain_rail_users": uncertain_rail_users,

            "rail_intrusions": rail_intrusions,

            "observed_exits": observed_exits,

            "total_confirmed_exits": (

                zone_result.get(

                    "total_confirmed_exits",

                    0,

                )

            ),

            "open_crossing_visits": (

                zone_result.get(

                    "open_crossing_visits",

                    0,

                )

            ),

            "train_state": train_state,

            "train_present": train_present,

            "train_confirmed": train_confirmed,

            "train_visible": train_visible,

            "train_candidate": train_candidate,

            "passing_now": passing_now,

            "approaching_now": approaching_now,

            "max_duration": self._max_duration(

                monitored_users

            ),

        }

    # ========================================================
    # CALCULATE FRAME-LEVEL RISK
    # ========================================================

    def _calculate_risk(

        self,

        scene,

    ):

        crossing_users = scene["crossing_users"]

        rail_users = scene["rail_users"]

        approach_users = scene["approach_users"]

        monitored_users = scene["monitored_users"]

        uncertain_users = scene["uncertain_users"]

        unresolved_users = scene["unresolved_users"]

        uncertain_rail_users = (

            scene["uncertain_rail_users"]

        )

        rail_intrusions = scene["rail_intrusions"]

        train_present = scene["train_present"]

        train_state = scene["train_state"]

        passing_now = scene["passing_now"]

        approaching_now = scene["approaching_now"]

        max_duration = scene["max_duration"]

        visible_count = len(monitored_users)

        uncertain_count = len(uncertain_users)

        # ====================================================
        # CRITICAL: VISIBLE POTENTIAL CONFLICT
        # ====================================================

        if passing_now and rail_users:

            return self._decision(

                RiskLevel.CRITICAL,

                "POTENTIAL_TRAIN_USER_CONFLICT",

                "Potential conflict: visible user and "
                "passing train in rail area.",

                rail_users,

            )

        # ====================================================
        # WARNING: TRAIN PASSING WITH UNRESOLVED USERS
        # ====================================================

        if passing_now and uncertain_users:

            affected = self._unique_objects(

                uncertain_rail_users,

                uncertain_users,

                monitored_users,

            )

            return self._decision(

                RiskLevel.WARNING,

                "TRAIN_PASSING_UNRESOLVED_OCCUPANCY",

                f"Train passing. {uncertain_count} "
                "user location(s) unresolved.",

                affected,

            )

        # ====================================================
        # WARNING: CROSSING USERS NEAR PASSING TRAIN
        # ====================================================

        if passing_now and crossing_users:

            return self._decision(

                RiskLevel.WARNING,

                "CROSSING_OCCUPIED_DURING_PASSAGE",

                "User detected near passing train.",

                crossing_users,

            )

        # ====================================================
        # WARNING: APPROACHING TRAIN
        # ====================================================

        if approaching_now and monitored_users:

            message = (

                f"Train approaching. {visible_count} "

                "crossing user(s) detected."

            )

            if uncertain_count > 0:

                message = (

                    f"Train approaching. "

                    f"{visible_count} visible, "

                    f"{uncertain_count} unresolved."

                )

            return self._decision(

                RiskLevel.WARNING,

                "TRAIN_APPROACHING_OCCUPIED_CROSSING",

                message,

                self._unique_objects(

                    monitored_users,

                    uncertain_users,

                ),

            )

        # ====================================================
        # WARNING: TRAIN ACTIVITY WITH UNRESOLVED USERS
        # ====================================================

        if train_present and uncertain_users:

            return self._decision(

                RiskLevel.WARNING,

                "TRAIN_PRESENT_UNRESOLVED_OCCUPANCY",

                f"Train activity. Exit not confirmed "

                f"for {uncertain_count} user(s).",

                self._unique_objects(

                    uncertain_users,

                    monitored_users,

                ),

            )

        # ====================================================
        # WARNING: USER IN APPROACH AREA
        # ====================================================

        if approaching_now and approach_users:

            return self._decision(

                RiskLevel.WARNING,

                "USER_IN_TRAIN_APPROACH_AREA",

                "User detected in train approach area.",

                approach_users,

            )

        # ====================================================
        # WARNING: OTHER TRAIN ACTIVITY
        # ====================================================

        if train_present and monitored_users:

            return self._decision(

                RiskLevel.WARNING,

                "TRAIN_PRESENT_CROSSING_OCCUPIED",

                "Train activity with crossing users present.",

                monitored_users,

            )

        # ====================================================
        # WARNING: POSSIBLE RAIL INTRUSION
        # ====================================================

        if rail_intrusions:

            return self._decision(

                RiskLevel.WARNING,

                "POSSIBLE_RAIL_INTRUSION",

                "User observed in rail zone outside "

                "marked crossing.",

                rail_intrusions,

            )

        # ====================================================
        # WARNING: EXTENDED OCCUPANCY
        # ====================================================

        if (

            monitored_users

            and max_duration

            >= OCCUPANCY_ALERT_SECONDS

        ):

            return self._decision(

                RiskLevel.WARNING,

                "EXTENDED_CROSSING_OCCUPANCY",

                f"Extended occupancy: "

                f"{max_duration:.1f}s.",

                monitored_users,

            )

        if (

            monitored_users

            and max_duration

            >= OCCUPANCY_WARNING_SECONDS

        ):

            return self._decision(

                RiskLevel.WARNING,

                "PROLONGED_CROSSING_OCCUPANCY",

                f"Prolonged occupancy: "

                f"{max_duration:.1f}s.",

                monitored_users,

            )

        # ====================================================
        # UNKNOWN: UNRESOLVED CROSSING OCCUPANCY
        # ====================================================

        if unresolved_users:

            return self._decision(

                RiskLevel.UNKNOWN,

                "CROSSING_EXIT_NOT_CONFIRMED",

                f"Exit not confirmed for "

                f"{len(unresolved_users)} user(s).",

                unresolved_users,

            )

        # ====================================================
        # UNKNOWN: TEMPORARY USER TRACK LOSS
        # ====================================================

        if uncertain_users:

            return self._decision(

                RiskLevel.UNKNOWN,

                "USER_LOCATION_UNCERTAIN",

                f"{uncertain_count} user location(s) "

                "temporarily uncertain.",

                uncertain_users,

            )

        # ====================================================
        # UNKNOWN: TRAIN PASSING WITHOUT DETECTED USERS
        # ====================================================

        if train_present:

            if (

                passing_now

                or train_state == "PASSING"

            ):

                return self._decision(

                    RiskLevel.UNKNOWN,

                    "TRAIN_PASSING_NO_USERS_DETECTED",

                    "Train passing. "

                    "No crossing users detected.",

                )

            if (

                approaching_now

                or train_state == "APPROACHING"

            ):

                return self._decision(

                    RiskLevel.UNKNOWN,

                    "TRAIN_APPROACHING_NO_USERS_DETECTED",

                    "Train approaching. "

                    "No crossing users detected.",

                )

            if train_state == "DEPARTING":

                return self._decision(

                    RiskLevel.UNKNOWN,

                    "TRAIN_DEPARTING",

                    "Train departing. Monitoring crossing.",

                )

            if train_state == "TEMPORARILY_LOST":

                return self._decision(

                    RiskLevel.UNKNOWN,

                    "TRAIN_VISIBILITY_LOST",

                    "Train visibility temporarily lost.",

                )

            return self._decision(

                RiskLevel.UNKNOWN,

                "TRAIN_ACTIVITY_DETECTED",

                "Train activity detected.",

            )

        # ====================================================
        # OCCUPIED: NORMAL CROSSING ACTIVITY
        # ====================================================

        if monitored_users:

            return self._decision(

                RiskLevel.OCCUPIED,

                "CROSSING_OCCUPIED",

                f"{visible_count} crossing user(s) detected.",

                monitored_users,

            )

        # ====================================================
        # NORMAL: NO DETECTED HAZARD OR UNRESOLVED USER
        # ====================================================

        return self._decision(

            RiskLevel.NORMAL,

            "NO_HAZARD_DETECTED",

            "No relevant hazard detected.",

        )

    # ========================================================
    # CLEAR PENDING RISK TRANSITION
    # ========================================================

    def _clear_pending(self):

        self.pending_level = None

        self.pending_code = None

        self.pending_frames = 0

        self.pending_since = None

    # ========================================================
    # STABILIZE RISK TRANSITIONS
    # ========================================================

    def _stabilize(

        self,

        decision,

        timestamp,

    ):

        raw_level = decision["level"]

        raw_code = decision["code"]

        self.previous_level = self.current_level

        # When severity is unchanged, immediately update
        # the reason and message to match current evidence.
        # This prevents stale occupancy messages.

        if raw_level == self.current_level:

            self.current_code = raw_code

            self.current_message = decision["message"]

            self._clear_pending()

            return []

        # Track consecutive observations of a new severity.

        if self.pending_level == raw_level:

            self.pending_frames += 1

            self.pending_code = raw_code

        else:

            self.pending_level = raw_level

            self.pending_code = raw_code

            self.pending_frames = 1

            self.pending_since = timestamp

        current_priority = RISK_PRIORITY[

            self.current_level

        ]

        raw_priority = RISK_PRIORITY[

            raw_level

        ]

        escalating = (

            raw_priority > current_priority

        )

        deescalating = (

            raw_priority < current_priority

        )

        # Critical escalation uses its own confirmation
        # threshold.

        if (

            escalating

            and raw_level == RiskLevel.CRITICAL

        ):

            required_frames = max(

                1,

                CRITICAL_RISK_CONFIRM_FRAMES,

            )

        else:

            required_frames = max(

                1,

                RISK_CONFIRM_FRAMES,

            )

        if self.pending_frames < required_frames:

            return []

        # Lowering a risk level requires stable evidence
        # over the configured clearance delay.

        if deescalating:

            elapsed = (

                timestamp

                - self.pending_since

            )

            if elapsed < RISK_CLEAR_DELAY_SECONDS:

                return []

        # Commit new severity.

        old_level = self.current_level

        self.current_level = raw_level

        self.current_code = raw_code

        self.current_message = decision["message"]

        self._clear_pending()

        self.total_state_changes += 1

        if self.current_level == RiskLevel.WARNING:

            self.warning_count += 1

        elif self.current_level == RiskLevel.CRITICAL:

            self.critical_count += 1

        object_ids = sorted({

            int(obj["track_id"])

            for obj in decision["affected_objects"]

            if obj.get("track_id") is not None

        })

        event = {

            "type": "risk_state_change",

            "timestamp": round(timestamp, 3),

            "previous_level": old_level.value,

            "level": self.current_level.value,

            "code": self.current_code,

            "message": self.current_message,

            "object_ids": object_ids,

        }

        self.events.append(event)

        return [event]

    # ========================================================
    # BUILD INDIVIDUAL ZONE RISK LEVELS
    # ========================================================

    def _calculate_zone_risks(

        self,

        scene,

        decision,

    ):

        result = {}

        raw_level = decision["level"]

        affected_keys = {

            self._object_key(obj)

            for obj in decision["affected_objects"]

        }

        for zone_name, state in (

            scene["zones"].items()

        ):

            users = state.get("users", [])

            lost_users = state.get(

                "recently_lost_users",

                [],

            )

            unresolved_users = state.get(

                "unresolved_users",

                [],

            )

            train_count = state.get(

                "train_count",

                0,

            )

            current_keys = {

                self._object_key(obj)

                for obj in users

            }

            uncertain_keys = {

                self._object_key(obj)

                for obj in (

                    lost_users

                    + unresolved_users

                )

            }

            current_affected = bool(

                current_keys.intersection(

                    affected_keys

                )

            )

            uncertain_affected = bool(

                uncertain_keys.intersection(

                    affected_keys

                )

            )

            # Exit zones retain their own visual style.

            if zone_name.startswith("exit_zone"):

                level = (

                    RiskLevel.OCCUPIED

                    if users

                    else RiskLevel.NORMAL

                )

            # Critical color applies only to a zone
            # containing a currently visible affected user.

            elif (

                raw_level == RiskLevel.CRITICAL

                and current_affected

            ):

                level = RiskLevel.CRITICAL

            # Warning color applies to affected zones.

            elif (

                raw_level == RiskLevel.WARNING

                and (

                    current_affected

                    or uncertain_affected

                )

            ):

                level = RiskLevel.WARNING

            # Uncertain user location.

            elif lost_users or unresolved_users:

                level = RiskLevel.UNKNOWN

            # Train presence is not itself a critical alert.

            elif train_count > 0:

                level = RiskLevel.UNKNOWN

            elif users:

                level = RiskLevel.OCCUPIED

            else:

                level = RiskLevel.NORMAL

            result[zone_name] = level.value

        return result

    # ========================================================
    # BUILD DISPLAY STATUS
    # ========================================================

    def _status_label(

        self,

        scene,

        holding_previous_alert=False,

    ):

        if holding_previous_alert:

            return (

                f"HOLDING "

                f"{self.current_level.value} STATUS"

            )

        if self.current_level == RiskLevel.CRITICAL:

            return "CRITICAL ALERT"

        if self.current_level == RiskLevel.WARNING:

            return "WARNING"

        if scene["passing_now"]:

            return "TRAIN PASSING"

        if scene["approaching_now"]:

            return "TRAIN APPROACHING"

        if scene["train_state"] == "DEPARTING":

            return "TRAIN DEPARTING"

        if (

            scene["train_state"]

            == "TEMPORARILY_LOST"

        ):

            return "TRAIN VISIBILITY LOST"

        if scene["unresolved_users"]:

            return "EXIT UNCONFIRMED"

        if scene["train_present"]:

            return "TRAIN DETECTED"

        if self.current_level == RiskLevel.UNKNOWN:

            return "LOCATION UNCERTAIN"

        if self.current_level == RiskLevel.OCCUPIED:

            return "CROSSING OCCUPIED"

        return "MONITORING"

    # ========================================================
    # MAIN RISK EVALUATION
    # ========================================================

    def evaluate(

        self,

        zone_result: Dict,

        train_result: Dict,

        timestamp: Optional[float] = None,

    ):

        if timestamp is None:

            timestamp = zone_result.get(

                "timestamp",

                train_result.get(

                    "timestamp",

                    0.0,

                ),

            )

        timestamp = float(timestamp)

        if not math.isfinite(timestamp):

            raise ValueError(

                "Risk evaluation timestamp must be finite."

            )

        if (

            self.last_timestamp is not None

            and timestamp < self.last_timestamp

        ):

            raise ValueError(

                "Risk timestamps must be non-decreasing."

            )

        self.last_timestamp = timestamp

        self.processed_frames += 1

        # ====================================================
        # ANALYZE SCENE
        # ====================================================

        scene = self._collect_scene(

            zone_result,

            train_result,

        )

        # ====================================================
        # CALCULATE RAW RISK
        # ====================================================

        decision = self._calculate_risk(

            scene

        )

        # ====================================================
        # STABILIZE RISK
        # ====================================================

        frame_events = self._stabilize(

            decision,

            timestamp,

        )

        # ====================================================
        # DETERMINE WHETHER RISK IS BEING HELD
        # ====================================================

        holding_previous_alert = (

            RISK_PRIORITY[self.current_level]

            > RISK_PRIORITY[decision["level"]]

        )

        pending_escalation = (

            RISK_PRIORITY[self.current_level]

            < RISK_PRIORITY[decision["level"]]

        )

        # Always display the current observation.
        # The stable risk level can remain temporarily held.

        message = decision["message"]

        if holding_previous_alert:

            message = (

                f"Status held. {message}"

            )

        elif pending_escalation:

            message = (

                f"Confirming: {message}"

            )

        self.frames_by_level[

            self.current_level.value

        ] += 1

        # ====================================================
        # CALCULATE INDIVIDUAL ZONE RISKS
        # ====================================================

        zone_risk_levels = (

            self._calculate_zone_risks(

                scene,

                decision,

            )

        )

        # ====================================================
        # BUILD FINAL RESULT
        # ====================================================

        result = {

            "timestamp": round(

                timestamp,

                3,

            ),

            "level": self.current_level.value,

            "previous_level": self.previous_level.value,

            "code": self.current_code,

            "message": message,

            "status_label": self._status_label(

                scene,

                holding_previous_alert,

            ),

            # -----------------------------------------------
            # Train information
            # -----------------------------------------------

            "train_state": scene["train_state"],

            "train_present": scene["train_present"],

            "train_confirmed": scene["train_confirmed"],

            "train_candidate": scene["train_candidate"],

            "train_visible": scene["train_visible"],

            # -----------------------------------------------
            # Visible occupancy
            # -----------------------------------------------

            "crossing_users": len(

                scene["crossing_users"]

            ),

            "rail_users": len(

                scene["rail_users"]

            ),

            "approach_users": len(

                scene["approach_users"]

            ),

            "monitored_users": len(

                scene["monitored_users"]

            ),

            "rail_intrusions": len(

                scene["rail_intrusions"]

            ),

            # -----------------------------------------------
            # Uncertain occupancy
            # -----------------------------------------------

            "uncertain_users": len(

                scene["uncertain_users"]

            ),

            "recently_lost_users": len(

                scene["recently_lost_users"]

            ),

            "unresolved_users": len(

                scene["unresolved_users"]

            ),

            "unresolved_objects": deepcopy(

                scene["unresolved_users"]

            ),

            "uncertain_rail_users": len(

                scene["uncertain_rail_users"]

            ),

            # -----------------------------------------------
            # Exit information
            # -----------------------------------------------

            "exit_users": len(

                scene["observed_exits"]

            ),

            "total_confirmed_exits": (

                scene["total_confirmed_exits"]

            ),

            "open_crossing_visits": (

                scene["open_crossing_visits"]

            ),

            # -----------------------------------------------
            # Occupancy duration
            # -----------------------------------------------

            "max_occupancy_duration": round(

                scene["max_duration"],

                3,

            ),

            # -----------------------------------------------
            # Object and zone risk information
            # -----------------------------------------------

            "affected_objects": decision[

                "affected_objects"

            ],

            "zone_risk_levels": zone_risk_levels,

            # -----------------------------------------------
            # Raw risk information
            # -----------------------------------------------

            "raw_level": decision["level"].value,

            "raw_code": decision["code"],

            "raw_message": decision["message"],

            "pending_transition": (

                self.pending_level.value

                if self.pending_level is not None

                else None

            ),

            "holding_previous_alert": (

                holding_previous_alert

            ),

            "pending_escalation": pending_escalation,

            # -----------------------------------------------
            # Event information
            # -----------------------------------------------

            "warning_count": self.warning_count,

            "critical_count": self.critical_count,

            "events": frame_events,

            "recent_events": deepcopy(

                self.events[-4:]

            ),

        }

        self.latest_state = deepcopy(result)

        return result

    # ========================================================
    # UPDATE ALIAS
    # ========================================================

    def update(

        self,

        zone_result,

        train_result,

        timestamp=None,

    ):

        return self.evaluate(

            zone_result,

            train_result,

            timestamp,

        )

    # ========================================================
    # GET CURRENT RISK STATE
    # ========================================================

    def get_state(self):

        return deepcopy(

            self.latest_state

        )

    # ========================================================
    # GET EVENT HISTORY
    # ========================================================

    def get_events(

        self,

        limit=None,

    ):

        if limit is None:

            return deepcopy(self.events)

        if limit <= 0:

            return []

        return deepcopy(

            self.events[-limit:]

        )

    # ========================================================
    # GET STATISTICS
    # ========================================================

    def get_statistics(self):

        return {

            "processed_frames": (

                self.processed_frames

            ),

            "current_level": (

                self.current_level.value

            ),

            "current_code": (

                self.current_code

            ),

            "warning_count": (

                self.warning_count

            ),

            "critical_count": (

                self.critical_count

            ),

            "total_state_changes": (

                self.total_state_changes

            ),

            "unresolved_users": (

                self.latest_state.get(

                    "unresolved_users",

                    0,

                )

            ),

            "total_confirmed_exits": (

                self.latest_state.get(

                    "total_confirmed_exits",

                    0,

                )

            ),

            "frames_by_level": dict(

                self.frames_by_level

            ),

        }