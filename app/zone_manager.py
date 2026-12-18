"""
RailGuard AI - Zone Management
Version: 1.2.0
Developer: Muhammad Ali

Responsibilities:
    - Load and validate railway crossing zones
    - Determine object occupancy using polygon geometry
    - Detect and confirm crossing exits
    - Maintain occupancy duration
    - Track temporarily missing users
    - Preserve unresolved crossing occupancy
    - Generate zone events
"""

import json
import math

from copy import deepcopy
from pathlib import Path
from collections import Counter
from typing import Dict, List, Optional, Tuple

from shapely.geometry import Polygon, Point, box

from app import config as cfg
from app.detector import Detection


# ============================================================
# ZONE MANAGER
# ============================================================

class ZoneManager:

    MONITORED_ZONES = (

        "crossing_zone",

        "rail_zone",

    )

    EXIT_ZONES = (

        "exit_zone_left",

        "exit_zone_right",

    )

    # ========================================================
    # INITIALIZATION
    # ========================================================

    def __init__(
        self,
        zone_config=None,
        config_path=None,
    ):

        if zone_config is None:

            zone_config = config_path

        if zone_config is None:

            zone_config = cfg.ZONE_CONFIG

        self.config_path = Path(zone_config)

        self.zone_config = self.config_path

        if not self.config_path.is_file():

            raise FileNotFoundError(

                f"Zone configuration not found: "
                f"{self.config_path}"

            )

        self.required_zones = list(

            cfg.ZONE_TYPES

        )

        self.optional_zones = list(

            getattr(

                cfg,

                "OPTIONAL_ZONE_TYPES",

                self.EXIT_ZONES,

            )

        )

        self.lost_timeout = getattr(

            cfg,

            "USER_TRACK_LOST_TIMEOUT",

            1.0,

        )

        self.exit_boundary_tolerance = max(

            0.0,

            float(

                getattr(

                    cfg,

                    "EXIT_BOUNDARY_TOLERANCE_PIXELS",

                    6.0,

                )

            ),

        )

        self.exit_confirm_frames = max(

            1,

            int(

                getattr(

                    cfg,

                    "EXIT_CONFIRM_FRAMES",

                    2,

                )

            ),

        )

        self.enable_exit_zones = getattr(

            cfg,

            "ENABLE_EXIT_ZONES",

            True,

        )

        self.config = {}

        self.zones = {}

        self.zone_points = self.zones

        self.polygons = {}

        self.exit_polygons = {}

        self.frame_width = 0

        self.frame_height = 0

        self._load_configuration()

        self.reset()

    # ========================================================
    # LOAD ZONE CONFIGURATION
    # ========================================================

    def _load_configuration(self):

        with self.config_path.open(

            "r",

            encoding="utf-8",

        ) as file:

            self.config = json.load(file)

        self.frame_width = int(

            self.config.get(

                "frame_width",

                0,

            )

        )

        self.frame_height = int(

            self.config.get(

                "frame_height",

                0,

            )

        )

        if (

            self.frame_width <= 0

            or self.frame_height <= 0

        ):

            raise ValueError(

                "Invalid frame dimensions in "
                "zone configuration."

            )

        raw_zones = self.config.get(

            "zones",

            {},

        )

        for zone_name in self.required_zones:

            if zone_name not in raw_zones:

                raise ValueError(

                    f"Required zone missing: "
                    f"{zone_name}"

                )

        allowed_zones = [

            *self.required_zones,

            *self.optional_zones,

        ]

        for zone_name in allowed_zones:

            if zone_name not in raw_zones:

                continue

            if (

                zone_name in self.EXIT_ZONES

                and not self.enable_exit_zones

            ):

                continue

            points = self._clean_points(

                raw_zones[zone_name]

            )

            polygon = Polygon(points)

            if polygon.is_empty:

                raise ValueError(

                    f"Empty polygon: {zone_name}"

                )

            if not polygon.is_valid:

                raise ValueError(

                    f"Invalid polygon: {zone_name}. "

                    "Check point ordering and "
                    "intersecting edges."

                )

            if polygon.area <= 0:

                raise ValueError(

                    f"Polygon has zero area: "
                    f"{zone_name}"

                )

            self.zones[zone_name] = points

            self.polygons[zone_name] = polygon

            # Exit polygons receive a small boundary
            # tolerance without changing the saved
            # calibration coordinates.

            if zone_name in self.EXIT_ZONES:

                self.exit_polygons[zone_name] = (

                    polygon.buffer(

                        self.exit_boundary_tolerance

                    )

                )

    # ========================================================
    # CLEAN POLYGON POINTS
    # ========================================================

    @staticmethod
    def _clean_points(
        points,
    ):

        cleaned = []

        for point in points:

            if len(point) != 2:

                raise ValueError(

                    "Zone points must contain x and y."

                )

            x = float(point[0])

            y = float(point[1])

            if not (

                math.isfinite(x)

                and math.isfinite(y)

            ):

                raise ValueError(

                    "Zone coordinates must be finite."

                )

            coordinate = (

                int(round(x)),

                int(round(y)),

            )

            if (

                not cleaned

                or coordinate != cleaned[-1]

            ):

                cleaned.append(
                    coordinate
                )

        if (

            len(cleaned) > 1

            and cleaned[0] == cleaned[-1]

        ):

            cleaned.pop()

        if len(set(cleaned)) < 3:

            raise ValueError(

                "A zone requires at least "
                "three distinct points."

            )

        return cleaned

    # ========================================================
    # RESET TEMPORAL STATE
    # ========================================================

    def reset(self):

        self.timestamp = 0.0

        self.last_timestamp = None

        self.processed_frames = 0

        self.events = []

        # Active and recently lost occupancy per zone.

        self.occupancy_records = {

            name: {}

            for name in self.zones

        }

        # A crossing visit remains open until a confirmed
        # exit observation resolves the tracked user's visit.

        self.open_visits = {}

        # Consecutive exit observations.

        self.exit_candidates = {}

        self.confirmed_exits = set()

        self.total_confirmed_exits = 0

        self.latest_result = {}

    # ========================================================
    # VALIDATE INPUT FRAME
    # ========================================================

    def validate_frame(
        self,
        frame,
    ):

        shape = (

            frame.shape

            if hasattr(frame, "shape")

            else frame

        )

        height, width = shape[:2]

        if (

            width != self.frame_width

            or height != self.frame_height

        ):

            raise ValueError(

                "Video resolution does not match "
                "zone calibration.\n"

                f"Expected: {self.frame_width} x "
                f"{self.frame_height}\n"

                f"Received: {width} x {height}"

            )

        return True

    # ========================================================
    # BASIC ZONE ACCESS
    # ========================================================

    def has_zone(
        self,
        zone_name,
    ):

        return zone_name in self.polygons

    def get_zone_points(
        self,
        zone_name,
    ):

        points = self.zones.get(

            zone_name,

            None,

        )

        return (

            list(points)

            if points is not None

            else None

        )

    def get_all_zones(self):

        return deepcopy(self.zones)

    def get_zone_polygon(
        self,
        zone_name,
    ):

        return self.polygons.get(
            zone_name
        )

    # Compatibility alias.

    get_polygon = get_zone_polygon

    # ========================================================
    # POINT-IN-POLYGON CHECK
    # ========================================================

    def is_point_in_zone(
        self,
        point,
        zone_name,
    ):

        # Accept either argument order for compatibility.

        if isinstance(point, str):

            point, zone_name = (

                zone_name,

                point,

            )

        polygon = self.polygons.get(
            zone_name
        )

        if polygon is None:

            return False

        geometry = (

            point

            if isinstance(point, Point)

            else Point(

                float(point[0]),

                float(point[1]),

            )

        )

        # covers() includes polygon boundary points.
        # contains() excludes points exactly on edges.

        return bool(

            polygon.covers(geometry)

        )

    point_in_zone = is_point_in_zone

    contains_point = is_point_in_zone

    # ========================================================
    # GET ALL ZONES CONTAINING A POINT
    # ========================================================

    def get_zones_for_point(
        self,
        point,
    ):

        return [

            zone_name

            for zone_name in self.polygons

            if self.is_point_in_zone(

                point,

                zone_name,

            )

        ]

    # ========================================================
    # BOUNDING BOX OVERLAP
    # ========================================================

    def get_bbox_overlap(
        self,
        bbox,
        zone_name,
    ):

        if isinstance(bbox, str):

            bbox, zone_name = (

                zone_name,

                bbox,

            )

        if hasattr(bbox, "bbox"):

            bbox = bbox.bbox

        elif isinstance(bbox, dict):

            bbox = bbox["bbox"]

        polygon = self.polygons.get(
            zone_name
        )

        if polygon is None:

            return 0.0

        x1, y1, x2, y2 = map(

            float,

            bbox,

        )

        if x2 <= x1 or y2 <= y1:

            return 0.0

        bounding_box = box(

            x1,

            y1,

            x2,

            y2,

        )

        intersection = (

            bounding_box.intersection(

                polygon

            ).area

        )

        return float(

            intersection

            / bounding_box.area

        )

    # Compatibility aliases for TrainMonitor.

    calculate_bbox_overlap = get_bbox_overlap

    get_overlap_ratio = get_bbox_overlap

    bbox_overlap_ratio = get_bbox_overlap

    calculate_overlap = get_bbox_overlap

    get_zone_overlap = get_bbox_overlap

    get_train_overlap = get_bbox_overlap

    # ========================================================
    # GET FRACTION OF A ZONE COVERED BY A BOX
    # ========================================================

    def get_zone_coverage(
        self,
        bbox,
        zone_name,
    ):

        polygon = self.polygons.get(

            zone_name

        )

        if polygon is None or polygon.area <= 0:

            return 0.0

        if hasattr(bbox, "bbox"):

            bbox = bbox.bbox

        elif isinstance(bbox, dict):

            bbox = bbox["bbox"]

        x1, y1, x2, y2 = map(

            float,

            bbox,

        )

        if x2 <= x1 or y2 <= y1:

            return 0.0

        bounding_box = box(

            x1,

            y1,

            x2,

            y2,

        )

        return float(

            polygon.intersection(

                bounding_box

            ).area / polygon.area

        )

    # ========================================================
    # DETECTION CONVERSION
    # ========================================================

    @staticmethod
    def _detection_dict(
        detection,
    ):

        if isinstance(detection, dict):

            result = dict(detection)

        else:

            result = detection.to_dict()

        x1, y1, x2, y2 = result["bbox"]

        result["bbox"] = [

            int(x1),

            int(y1),

            int(x2),

            int(y2),

        ]

        result.setdefault(

            "center",

            [

                (x1 + x2) // 2,

                (y1 + y2) // 2,

            ],

        )

        result.setdefault(

            "bottom_center",

            [

                (x1 + x2) // 2,

                y2,

            ],

        )

        if result.get("track_id") is not None:

            result["track_id"] = int(

                result["track_id"]

            )

        return result

    # ========================================================
    # DETERMINE EXIT ZONE
    # ========================================================

    def _find_exit_zone(
        self,
        user,
    ):

        if not self.enable_exit_zones:

            return None

        point = Point(

            *user["bottom_center"]

        )

        # Never classify a user as having exited
        # while their bottom-center point is still
        # inside the calibrated rail zone.

        rail_polygon = self.polygons.get(

            "rail_zone"

        )

        if (

            rail_polygon is not None

            and rail_polygon.covers(point)

        ):

            return None

        candidates = []

        for zone_name, polygon in (

            self.exit_polygons.items()

        ):

            if polygon.covers(point):

                original_polygon = self.polygons[

                    zone_name

                ]

                distance = (

                    original_polygon.distance(

                        point

                    )

                )

                candidates.append(

                    (distance, zone_name)

                )

        if not candidates:

            return None

        candidates.sort()

        return candidates[0][1]

    # ========================================================
    # CONFIRM EXIT OBSERVATION
    # ========================================================

    def _confirm_exit(
        self,
        user,
        exit_zone,
    ):

        track_id = user.get(
            "track_id"
        )

        if track_id is None:

            # An untracked observation cannot confirm
            # the departure of a previously tracked user.

            return False

        if exit_zone is None:

            self.exit_candidates.pop(

                track_id,

                None,

            )

            self.confirmed_exits.discard(

                track_id

            )

            return False

        previous = self.exit_candidates.get(

            track_id

        )

        if (

            previous is not None

            and previous["zone"] == exit_zone

            and previous["frame"]
            == self.processed_frames - 1

        ):

            count = (

                previous["count"] + 1

            )

        else:

            count = 1

        self.exit_candidates[track_id] = {

            "zone": exit_zone,

            "count": count,

            "frame": self.processed_frames,

        }

        if count < self.exit_confirm_frames:

            return False

        self.confirmed_exits.add(

            track_id

        )

        return True

    # ========================================================
    # CREATE EVENT
    # ========================================================

    def _event(
        self,
        event_type,
        zone_name,
        user,
        duration=0.0,
        **extra,
    ):

        return {

            "type": event_type,

            "zone": zone_name,

            "track_id": user.get(

                "track_id"

            ),

            "class_name": user.get(

                "class_name",

                "unknown",

            ),

            "timestamp": round(

                self.timestamp,

                3,

            ),

            "duration": round(

                max(0.0, float(duration)),

                3,

            ),

            **extra,

        }

    # ========================================================
    # UPDATE CROSSING VISITS
    # ========================================================

    def _update_crossing_visit(
        self,
        user,
        memberships,
        confirmed_exit,
        frame_events,
    ):

        track_id = user.get(
            "track_id"
        )

        if track_id is None:

            return

        monitored_memberships = [

            zone_name

            for zone_name in memberships

            if zone_name in self.MONITORED_ZONES

        ]

        visit = self.open_visits.get(
            track_id
        )

        # Confirmed exit closes an existing crossing visit.

        if confirmed_exit is not None:

            if visit is not None:

                duration = (

                    self.timestamp

                    - visit["first_seen"]

                )

                event = self._event(

                    "crossing_exit_confirmed",

                    "crossing_zone",

                    user,

                    duration,

                    destination_zone=confirmed_exit,

                )

                frame_events.append(event)

                self.total_confirmed_exits += 1

                del self.open_visits[track_id]

            return

        # User is currently observed on the crossing
        # or inside the calibrated rail zone.

        if monitored_memberships:

            if visit is None:

                visit = {

                    "first_seen": self.timestamp,

                    "last_seen": self.timestamp,

                    "last_known_zones": [],

                    "last_observation": {},

                }

                self.open_visits[track_id] = visit

            visit["last_seen"] = self.timestamp

            visit["last_known_zones"] = (

                monitored_memberships

            )

            visit["last_observation"] = dict(

                user

            )

    # ========================================================
    # CLASSIFY CURRENT USER OBSERVATIONS
    # ========================================================

    def _classify_users(
        self,
        users,
        frame_events,
    ):

        users_by_zone = {

            zone_name: []

            for zone_name in self.zones

        }

        observed_exits = []

        observed_exit_ids = set()

        visible_by_id = {}

        currently_monitored_ids = set()

        exit_candidate_ids = set()

        for user in users:

            track_id = user.get(
                "track_id"
            )

            if track_id is not None:

                visible_by_id[track_id] = user

            point = user["bottom_center"]

            memberships = self.get_zones_for_point(

                point

            )

            # Exit membership is evaluated separately
            # with the small boundary tolerance.

            memberships = [

                zone_name

                for zone_name in memberships

                if zone_name not in self.EXIT_ZONES

            ]

            exit_zone = self._find_exit_zone(

                user

            )

            exit_confirmed = self._confirm_exit(

                user,

                exit_zone,

            )

            if exit_zone is not None:

                memberships.append(
                    exit_zone
                )

                if track_id is not None:

                    exit_candidate_ids.add(

                        track_id

                    )

            if exit_confirmed:

                # An exit only overrides crossing
                # occupancy after confirmation and
                # the rail-zone check.

                memberships = [

                    zone_name

                    for zone_name in memberships

                    if zone_name not in (

                        "crossing_zone",

                        "approach_zone",

                    )

                ]

                exit_observation = dict(user)

                exit_observation["exit_zone"] = (

                    exit_zone

                )

                exit_observation["exit_confirmed"] = (

                    True

                )

                observed_exits.append(

                    exit_observation

                )

                observed_exit_ids.add(

                    track_id

                )

            if (

                track_id is not None

                and any(

                    zone_name in self.MONITORED_ZONES

                    for zone_name in memberships

                )

            ):

                currently_monitored_ids.add(

                    track_id

                )

            # Preserve crossing visit information.

            self._update_crossing_visit(

                user,

                memberships,

                exit_zone if exit_confirmed else None,

                frame_events,

            )

            for zone_name in memberships:

                item = dict(user)

                if zone_name in self.EXIT_ZONES:

                    item["exit_confirmed"] = (

                        exit_confirmed

                    )

                users_by_zone[zone_name].append(

                    item

                )

        # Exit confirmation requires consecutive
        # visible observations.

        for track_id in list(

            self.exit_candidates

        ):

            if track_id not in exit_candidate_ids:

                self.exit_candidates.pop(

                    track_id,

                    None,

                )

                self.confirmed_exits.discard(

                    track_id

                )

        return (

            users_by_zone,

            visible_by_id,

            currently_monitored_ids,

            observed_exits,

            observed_exit_ids,

        )

    # ========================================================
    # CLASSIFY TRAINS
    # ========================================================

    def _classify_trains(
        self,
        trains,
    ):

        trains_by_zone = {

            zone_name: []

            for zone_name in self.zones

        }

        for train in trains:

            for zone_name in self.zones:

                if zone_name in self.EXIT_ZONES:

                    continue

                overlap = self.get_bbox_overlap(

                    train["bbox"],

                    zone_name,

                )

                if overlap <= 0.0:

                    continue

                item = dict(train)

                item["zone_overlap"] = round(

                    overlap,

                    4,

                )

                item["zone_coverage"] = round(

                    self.get_zone_coverage(

                        train["bbox"],

                        zone_name,

                    ),

                    4,

                )

                trains_by_zone[zone_name].append(

                    item

                )

        return trains_by_zone

    # ========================================================
    # UPDATE INDIVIDUAL ZONE OCCUPANCY
    # ========================================================

    def _update_zone_occupancy(

        self,

        zone_name,

        current_users,

        visible_by_id,

        observed_exit_ids,

        observed_exits,

        frame_events,

    ):

        records = self.occupancy_records[

            zone_name

        ]

        updated_users = []

        current_ids = set()

        for user in current_users:

            item = dict(user)

            track_id = item.get(
                "track_id"
            )

            if track_id is None:

                item["duration"] = None

                updated_users.append(item)

                continue

            current_ids.add(
                track_id
            )

            record = records.get(
                track_id
            )

            if record is None:

                record = {

                    "first_seen": self.timestamp,

                    "last_seen": self.timestamp,

                    "observation": dict(item),

                }

                records[track_id] = record

                frame_events.append(

                    self._event(

                        "zone_enter",

                        zone_name,

                        item,

                    )

                )

            record["last_seen"] = self.timestamp

            duration = (

                self.timestamp

                - record["first_seen"]

            )

            item["duration"] = round(

                duration,

                3,

            )

            record["observation"] = dict(

                item

            )

            updated_users.append(item)

        # Check previous occupants no longer
        # observed within this polygon.

        recently_lost_users = []

        for track_id in list(records):

            if track_id in current_ids:

                continue

            record = records[track_id]

            observation = record["observation"]

            last_seen = record["last_seen"]

            duration = (

                last_seen

                - record["first_seen"]

            )

            lost_seconds = (

                self.timestamp - last_seen

            )

            # A confirmed exit resolves prior occupancy.

            if track_id in observed_exit_ids:

                destination_zone = next(

                    (

                        item.get("exit_zone")

                        for item in observed_exits

                        if item.get("track_id")
                        == track_id

                    ),

                    None,

                )

                frame_events.append(

                    self._event(

                        "zone_exit",

                        zone_name,

                        observation,

                        duration,

                        destination_zone=destination_zone,

                        reason="confirmed_exit",

                    )

                )

                del records[track_id]

                continue

            # User is visible, but outside this specific
            # polygon. This is not necessarily a complete
            # railway crossing exit.

            if track_id in visible_by_id:

                frame_events.append(

                    self._event(

                        "zone_exit",

                        zone_name,

                        observation,

                        duration,

                        reason="observed_outside_polygon",

                    )

                )

                del records[track_id]

                continue

            # User is no longer visible.

            if lost_seconds <= self.lost_timeout:

                item = dict(

                    observation

                )

                item["last_seen"] = round(

                    last_seen,

                    3,

                )

                item["duration"] = round(

                    duration,

                    3,

                )

                item["lost_seconds"] = round(

                    lost_seconds,

                    3,

                )

                item["visibility"] = (

                    "temporarily_lost"

                )

                recently_lost_users.append(

                    item

                )

            else:

                # Expiry removes short-term occupancy,
                # but does not resolve the crossing visit.

                frame_events.append(

                    self._event(

                        "track_lost",

                        zone_name,

                        observation,

                        duration,

                        reason="visibility_timeout",

                    )

                )

                del records[track_id]

        return (

            updated_users,

            recently_lost_users,

        )

    # ========================================================
    # GET UNRESOLVED CROSSING USERS
    # ========================================================

    def _get_unresolved_users(

        self,

        currently_monitored_ids,

        visible_by_id,

    ):

        unresolved = []

        for track_id, visit in (

            self.open_visits.items()

        ):

            if track_id in currently_monitored_ids:

                continue

            item = dict(

                visit["last_observation"]

            )

            item["last_known_zones"] = list(

                visit["last_known_zones"]

            )

            item["first_seen"] = round(

                visit["first_seen"],

                3,

            )

            item["last_seen"] = round(

                visit["last_seen"],

                3,

            )

            item["lost_seconds"] = round(

                self.timestamp

                - visit["last_seen"],

                3,

            )

            item["duration"] = round(

                visit["last_seen"]

                - visit["first_seen"],

                3,

            )

            item["exit_confirmed"] = False

            if track_id in visible_by_id:

                item["visibility"] = (

                    "visible_outside_monitored_zones"

                )

                item["current_bbox"] = (

                    visible_by_id[track_id]["bbox"]

                )

                item["current_bottom_center"] = (

                    visible_by_id[track_id][

                        "bottom_center"

                    ]

                )

            else:

                item["visibility"] = (

                    "unresolved_location"

                )

            unresolved.append(item)

        return unresolved

    # ========================================================
    # BUILD ZONE STATE
    # ========================================================

    def _build_zone_state(

        self,

        zone_name,

        users,

        trains,

        lost_users,

        unresolved_users,

    ):

        class_counts = Counter(

            user.get(

                "class_name",

                "unknown",

            )

            for user in users

        )

        zone_unresolved_users = [

            user

            for user in unresolved_users

            if zone_name in user.get(

                "last_known_zones",

                [],

            )

        ]

        duration_values = [

            float(

                user.get("duration") or 0.0

            )

            for user in users + lost_users

        ]

        return {

            "users": users,

            "trains": trains,

            "recently_lost_users": (

                lost_users

            ),

            "unresolved_users": (

                zone_unresolved_users

            ),

            "user_count": len(users),

            "train_count": len(trains),

            "lost_user_count": len(

                lost_users

            ),

            "unresolved_user_count": len(

                zone_unresolved_users

            ),

            "occupied": bool(users),

            "potentially_occupied": bool(

                users

                or lost_users

                or zone_unresolved_users

            ),

            "is_exit_zone": (

                zone_name in self.EXIT_ZONES

            ),

            "class_counts": dict(

                class_counts

            ),

            "max_occupancy_duration": round(

                max(

                    duration_values,

                    default=0.0,

                ),

                3,

            ),

        }

    # ========================================================
    # MAIN ZONE UPDATE
    # ========================================================

    def update(

        self,

        detections: List[Detection],

        timestamp: float,

    ):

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

                "Zone timestamps must be "
                "non-decreasing."

            )

        self.timestamp = timestamp

        self.last_timestamp = timestamp

        self.processed_frames += 1

        frame_events = []

        users = []

        trains = []

        # ====================================================
        # SEPARATE TRAIN AND CROSSING USER DETECTIONS
        # ====================================================

        for detection in detections:

            item = self._detection_dict(

                detection

            )

            class_id = item["class_id"]

            if class_id == cfg.TRAIN_CLASS_ID:

                trains.append(item)

            elif class_id in cfg.CROSSING_USER_CLASSES:

                users.append(item)

        # ====================================================
        # CLASSIFY USERS AND CONFIRM EXITS
        # ====================================================

        (

            users_by_zone,

            visible_by_id,

            currently_monitored_ids,

            observed_exits,

            observed_exit_ids,

        ) = self._classify_users(

            users,

            frame_events,

        )

        # ====================================================
        # CLASSIFY TRAINS
        # ====================================================

        trains_by_zone = self._classify_trains(

            trains

        )

        # ====================================================
        # GET UNRESOLVED CROSSING USERS
        # ====================================================

        unresolved_users = self._get_unresolved_users(

            currently_monitored_ids,

            visible_by_id,

        )

        # ====================================================
        # UPDATE ALL ZONE STATES
        # ====================================================

        zone_states = {}

        for zone_name in self.zones:

            (

                current_users,

                lost_users,

            ) = self._update_zone_occupancy(

                zone_name,

                users_by_zone[zone_name],

                visible_by_id,

                observed_exit_ids,

                observed_exits,

                frame_events,

            )

            zone_states[zone_name] = (

                self._build_zone_state(

                    zone_name,

                    current_users,

                    trains_by_zone[zone_name],

                    lost_users,

                    unresolved_users,

                )

            )

        # ====================================================
        # SAVE FRAME EVENTS
        # ====================================================

        self.events.extend(

            frame_events

        )

        # ====================================================
        # BUILD FINAL RESULT
        # ====================================================

        result = {

            "timestamp": round(

                timestamp,

                3,

            ),

            "zones": zone_states,

            "observed_exits": observed_exits,

            "observed_exit_ids": sorted(

                observed_exit_ids

            ),

            "exit_user_count": len(

                observed_exits

            ),

            "total_confirmed_exits": (

                self.total_confirmed_exits

            ),

            "unresolved_users": (

                unresolved_users

            ),

            "unresolved_user_count": len(

                unresolved_users

            ),

            "open_crossing_visits": len(

                self.open_visits

            ),

            "events": frame_events,

        }

        self.latest_result = deepcopy(

            result

        )

        return result

    # ========================================================
    # GET SPECIFIC ZONE STATE
    # ========================================================

    def get_zone_state(
        self,
        zone_name=None,
    ):

        zones = self.latest_result.get(

            "zones",

            {},

        )

        if zone_name is None:

            return deepcopy(zones)

        return deepcopy(

            zones.get(zone_name, {})

        )

    # ========================================================
    # GET ALL ZONE STATES
    # ========================================================

    def get_all_zone_states(self):

        return self.get_zone_state()

    # ========================================================
    # GET ZONE EVENTS
    # ========================================================

    def get_events(
        self,
        limit=None,
    ):

        if limit is None:

            return deepcopy(

                self.events

            )

        if limit <= 0:

            return []

        return deepcopy(

            self.events[-limit:]

        )

    # ========================================================
    # GET STATISTICS
    # ========================================================

    def get_statistics(self):

        zones = self.latest_result.get(

            "zones",

            {},

        )

        zone_statistics = {}

        for zone_name, state in (

            zones.items()

        ):

            zone_statistics[zone_name] = {

                "user_count": state[

                    "user_count"

                ],

                "train_count": state[

                    "train_count"

                ],

                "lost_user_count": state[

                    "lost_user_count"

                ],

                "unresolved_user_count": state[

                    "unresolved_user_count"

                ],

                "occupied": state[

                    "occupied"

                ],

            }

        return {

            "processed_frames": (

                self.processed_frames

            ),

            "timestamp": round(

                self.timestamp,

                3,

            ),

            "total_zones": len(

                self.zones

            ),

            "open_crossing_visits": len(

                self.open_visits

            ),

            "total_confirmed_exits": (

                self.total_confirmed_exits

            ),

            "unresolved_user_count": (

                self.latest_result.get(

                    "unresolved_user_count",

                    0,

                )

            ),

            "total_zone_events": len(

                self.events

            ),

            "zones": zone_statistics,

        }