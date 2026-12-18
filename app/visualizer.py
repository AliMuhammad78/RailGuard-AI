"""
RailGuard AI - Video Visualizer
Version: 1.2.0
Developer: Muhammad Ali

Responsibilities:
    - Dynamic per-zone risk visualization
    - Object detection and tracking overlays
    - Confirmed exit visualization
    - Unresolved occupancy indicators
    - Train monitoring dashboard
    - Risk and exit event timeline
    - Processing FPS and video progress
"""

from collections import deque

import cv2
import numpy as np

from app import config as cfg


# ============================================================
# VIDEO VISUALIZER
# ============================================================

class VideoVisualizer:

    FONT = cv2.FONT_HERSHEY_SIMPLEX

    BASE_WIDTH = 1280
    BASE_HEIGHT = 720

    # OpenCV colors use BGR ordering.

    BACKGROUND = (24, 21, 18)
    PANEL = (37, 32, 28)
    PANEL_LIGHT = (46, 41, 36)
    BORDER = (65, 59, 53)

    WHITE = (245, 245, 245)
    MUTED = (180, 170, 160)

    PRIMARY = (220, 185, 75)
    EXIT_COLOR = (160, 195, 50)

    RISK_COLORS = {

        "NORMAL": (115, 195, 100),

        "OCCUPIED": (219, 163, 54),

        "UNKNOWN": (182, 168, 154),

        "WARNING": (54, 191, 255),

        "CRITICAL": (77, 77, 237),

    }

    # Neutral zone colors.
    # Red and yellow are reserved for risk alerts.

    ZONE_COLORS = {

        "crossing_zone": (205, 160, 75),

        "rail_zone": (165, 155, 145),

        "approach_zone": (185, 165, 125),

        "exit_zone_left": (140, 170, 115),

        "exit_zone_right": (140, 170, 115),

    }

    ZONE_LABELS = {

        "crossing_zone": "CROSSING",

        "rail_zone": "RAIL ZONE",

        "approach_zone": "APPROACH",

        "exit_zone_left": "EXIT L",

        "exit_zone_right": "EXIT R",

    }

    OBJECT_COLORS = {

        "person": (100, 225, 110),

        "dog": (210, 150, 235),

        "train": (245, 185, 50),

        "vehicle": (220, 165, 110),

    }

    ZONE_PRIORITY = {

        "NORMAL": 0,

        "OCCUPIED": 1,

        "UNKNOWN": 2,

        "WARNING": 3,

        "CRITICAL": 4,

    }

    # ========================================================
    # INITIALIZATION
    # ========================================================

    def __init__(self, zone_manager):

        self.zone_manager = zone_manager

        self.output_size = (

            cfg.OUTPUT_WIDTH,

            cfg.OUTPUT_HEIGHT,

        )

        self.zone_names = [

            *cfg.ZONE_TYPES,

            *getattr(

                cfg,

                "OPTIONAL_ZONE_TYPES",

                [],

            ),

        ]

        self.timeline = deque(

            maxlen=max(

                4,

                int(

                    getattr(

                        cfg,

                        "MAX_TIMELINE_EVENTS",

                        4,

                    )

                ),

            )

        )

    # ========================================================
    # GENERAL UTILITIES
    # ========================================================

    @staticmethod
    def _value(

        obj,

        name,

        default=None,

    ):

        if isinstance(obj, dict):

            return obj.get(name, default)

        return getattr(

            obj,

            name,

            default,

        )

    @staticmethod
    def _flag(name, default=True):

        return bool(

            getattr(cfg, name, default)

        )

    def _risk_color(self, level):

        return self.RISK_COLORS.get(

            level,

            self.MUTED,

        )

    def _object_color(self, class_name):

        return self.OBJECT_COLORS.get(

            class_name,

            self.OBJECT_COLORS["vehicle"],

        )

    @staticmethod
    def _object_key(obj):

        if isinstance(obj, dict):

            track_id = obj.get("track_id")

            class_id = obj.get("class_id")

            bbox = obj.get("bbox", [])

        else:

            track_id = getattr(

                obj,

                "track_id",

                None,

            )

            class_id = getattr(

                obj,

                "class_id",

                None,

            )

            bbox = getattr(

                obj,

                "bbox",

                [],

            )

        if track_id is not None:

            return (

                "track",

                int(track_id),

            )

        return (

            "untracked",

            class_id,

            tuple(bbox),

        )

    # ========================================================
    # TEXT RENDERING
    # ========================================================

    def _text(

        self,

        image,

        text,

        position,

        scale=0.5,

        color=None,

        thickness=1,

        max_width=None,

    ):

        text = str(text)

        color = color or self.WHITE

        if max_width is not None:

            while (

                cv2.getTextSize(

                    text,

                    self.FONT,

                    scale,

                    thickness,

                )[0][0] > max_width

                and scale > 0.36

            ):

                scale -= 0.025

            if cv2.getTextSize(

                text,

                self.FONT,

                scale,

                thickness,

            )[0][0] > max_width:

                while len(text) > 3:

                    text = text[:-1]

                    candidate = text + "..."

                    text_width = cv2.getTextSize(

                        candidate,

                        self.FONT,

                        scale,

                        thickness,

                    )[0][0]

                    if text_width <= max_width:

                        text = candidate

                        break

        cv2.putText(

            image,

            text,

            tuple(map(int, position)),

            self.FONT,

            scale,

            color,

            thickness,

            cv2.LINE_AA,

        )

    # ========================================================
    # PANEL DRAWING
    # ========================================================

    def _panel(

        self,

        canvas,

        x,

        y,

        width,

        height,

        background=None,

    ):

        background = background or self.PANEL

        cv2.rectangle(

            canvas,

            (x, y),

            (x + width, y + height),

            background,

            -1,

        )

        cv2.rectangle(

            canvas,

            (x, y),

            (x + width, y + height),

            self.BORDER,

            1,

        )

    # ========================================================
    # COORDINATE TRANSFORMATION
    # ========================================================

    @staticmethod
    def _transform_point(

        point,

        scale_x,

        scale_y,

        width,

        height,

    ):

        x = int(round(point[0] * scale_x))

        y = int(round(point[1] * scale_y))

        return (

            max(0, min(width - 1, x)),

            max(0, min(height - 1, y)),

        )

    # ========================================================
    # GET ZONE POINTS
    # ========================================================

    def _get_zone_points(self, zone_name):

        if not self.zone_manager.has_zone(

            zone_name

        ):

            return None

        points = self.zone_manager.get_zone_points(

            zone_name

        )

        if points is None:

            return None

        points = np.asarray(

            points,

            dtype=np.float32,

        ).reshape(-1, 2)

        if len(points) < 3:

            return None

        return points

    # ========================================================
    # DYNAMIC ZONE STYLE
    # ========================================================

    def _zone_style(

        self,

        zone_name,

        zone_state,

        risk_result,

    ):

        base_color = self.ZONE_COLORS.get(

            zone_name,

            self.MUTED,

        )

        zone_risks = risk_result.get(

            "zone_risk_levels",

            {},

        )

        level = zone_risks.get(

            zone_name,

            "NORMAL",

        )

        user_count = zone_state.get(

            "user_count",

            0,

        )

        lost_count = zone_state.get(

            "lost_user_count",

            0,

        )

        unresolved_count = zone_state.get(

            "unresolved_user_count",

            0,

        )

        train_count = zone_state.get(

            "train_count",

            0,

        )

        idle_thickness = getattr(

            cfg,

            "ZONE_IDLE_THICKNESS",

            1,

        )

        active_thickness = getattr(

            cfg,

            "ZONE_ACTIVE_THICKNESS",

            2,

        )

        # ====================================================
        # EXIT ZONES
        # ====================================================

        if zone_name.startswith("exit_zone"):

            confirmed = any(

                user.get(

                    "exit_confirmed",

                    False,

                )

                for user in zone_state.get(

                    "users",

                    [],

                )

            )

            if confirmed:

                return (

                    self.EXIT_COLOR,

                    0.15,

                    active_thickness,

                    "OCCUPIED",

                )

            if user_count > 0:

                return (

                    base_color,

                    0.06,

                    active_thickness,

                    "OCCUPIED",

                )

            return (

                base_color,

                0.0,

                idle_thickness,

                "NORMAL",

            )

        # ====================================================
        # CRITICAL ZONE
        # ====================================================

        if level == "CRITICAL":

            return (

                self._risk_color("CRITICAL"),

                getattr(

                    cfg,

                    "ZONE_CRITICAL_OPACITY",

                    0.24,

                ),

                active_thickness,

                level,

            )

        # ====================================================
        # WARNING ZONE
        # ====================================================

        if level == "WARNING":

            return (

                self._risk_color("WARNING"),

                getattr(

                    cfg,

                    "ZONE_WARNING_OPACITY",

                    0.20,

                ),

                active_thickness,

                level,

            )

        # ====================================================
        # UNCERTAIN ZONE
        # ====================================================

        if (

            lost_count > 0

            or unresolved_count > 0

        ):

            return (

                self._risk_color("UNKNOWN"),

                getattr(

                    cfg,

                    "ZONE_UNKNOWN_OPACITY",

                    0.09,

                ),

                idle_thickness,

                "UNKNOWN",

            )

        # Train presence uses a neutral color rather
        # than displaying a critical-looking rail zone.

        if train_count > 0:

            return (

                base_color,

                0.07,

                active_thickness,

                "UNKNOWN",

            )

        # ====================================================
        # OCCUPIED ZONE
        # ====================================================

        if user_count > 0:

            return (

                self._risk_color("OCCUPIED"),

                getattr(

                    cfg,

                    "ZONE_OCCUPIED_OPACITY",

                    0.13,

                ),

                active_thickness,

                "OCCUPIED",

            )

        # ====================================================
        # IDLE ZONE
        # ====================================================

        return (

            base_color,

            0.0,

            idle_thickness,

            "NORMAL",

        )

    # ========================================================
    # PREPARE ZONE VISUALIZATION
    # ========================================================

    def _prepare_zones(

        self,

        image,

        zone_result,

        risk_result,

        scale_x,

        scale_y,

    ):

        height, width = image.shape[:2]

        zone_states = zone_result.get(

            "zones",

            {},

        )

        prepared = []

        for zone_name in self.zone_names:

            points = self._get_zone_points(

                zone_name

            )

            if points is None:

                continue

            transformed = np.array(

                [

                    self._transform_point(

                        point,

                        scale_x,

                        scale_y,

                        width,

                        height,

                    )

                    for point in points

                ],

                dtype=np.int32,

            )

            state = zone_states.get(

                zone_name,

                {},

            )

            color, opacity, thickness, level = (

                self._zone_style(

                    zone_name,

                    state,

                    risk_result,

                )

            )

            prepared.append({

                "name": zone_name,

                "points": transformed,

                "color": color,

                "opacity": max(

                    0.0,

                    min(1.0, float(opacity)),

                ),

                "thickness": thickness,

                "level": level,

            })

        # Higher-priority zones are rendered last.

        prepared.sort(

            key=lambda item: self.ZONE_PRIORITY.get(

                item["level"],

                0,

            )

        )

        return prepared

    # ========================================================
    # DRAW NON-STACKING POLYGON FILLS
    # ========================================================

    def _draw_zone_fills(

        self,

        image,

        prepared_zones,

    ):

        active_zones = [

            item

            for item in prepared_zones

            if item["opacity"] > 0

        ]

        if not active_zones:

            return

        height, width = image.shape[:2]

        overlay = np.zeros_like(image)

        alpha_mask = np.zeros(

            (height, width),

            dtype=np.float32,

        )

        # On overlapping pixels, the highest-priority
        # zone replaces the previous color and opacity.

        for zone in active_zones:

            cv2.fillPoly(

                overlay,

                [zone["points"]],

                zone["color"],

            )

            cv2.fillPoly(

                alpha_mask,

                [zone["points"]],

                float(zone["opacity"]),

            )

        alpha = alpha_mask[:, :, None]

        blended = (

            image.astype(np.float32)

            * (1.0 - alpha)

            + overlay.astype(np.float32)

            * alpha

        )

        image[:] = np.clip(

            blended,

            0,

            255,

        ).astype(np.uint8)

    # ========================================================
    # DRAW ZONE LABEL
    # ========================================================

    def _draw_zone_label(

        self,

        image,

        zone,

        occupied_rectangles,

    ):

        height, width = image.shape[:2]

        points = zone["points"]

        moments = cv2.moments(points)

        if moments["m00"] != 0:

            center_x = int(

                moments["m10"] / moments["m00"]

            )

            center_y = int(

                moments["m01"] / moments["m00"]

            )

        else:

            center_x, center_y = np.mean(

                points,

                axis=0,

            ).astype(int)

        label = self.ZONE_LABELS.get(

            zone["name"],

            zone["name"].upper(),

        )

        label_width = cv2.getTextSize(

            label,

            self.FONT,

            0.39,

            1,

        )[0][0] + 12

        x = max(

            2,

            min(

                width - label_width - 2,

                center_x - label_width // 2,

            ),

        )

        for offset in (

            0,

            -20,

            20,

            -40,

            40,

        ):

            y = max(

                2,

                min(

                    height - 20,

                    center_y + offset,

                ),

            )

            rect = (

                x,

                y,

                x + label_width,

                y + 18,

            )

            overlaps = any(

                rect[0] < old[2]

                and rect[2] > old[0]

                and rect[1] < old[3]

                and rect[3] > old[1]

                for old in occupied_rectangles

            )

            if not overlaps:

                break

        else:

            return

        occupied_rectangles.append(rect)

        cv2.rectangle(

            image,

            (rect[0], rect[1]),

            (rect[2], rect[3]),

            self.BACKGROUND,

            -1,

        )

        self._text(

            image,

            label,

            (

                rect[0] + 6,

                rect[1] + 13,

            ),

            scale=0.39,

            color=zone["color"],

        )

    # ========================================================
    # DRAW COMPLETE ZONES
    # ========================================================

    def _draw_zones(

        self,

        image,

        zone_result,

        risk_result,

        scale_x,

        scale_y,

    ):

        if not self._flag("SHOW_ZONES"):

            return

        prepared = self._prepare_zones(

            image,

            zone_result,

            risk_result,

            scale_x,

            scale_y,

        )

        self._draw_zone_fills(

            image,

            prepared,

        )

        # Draw outlines after the transparent fills.

        for zone in prepared:

            cv2.polylines(

                image,

                [zone["points"]],

                True,

                zone["color"],

                zone["thickness"],

                cv2.LINE_AA,

            )

        if self._flag("SHOW_ZONE_LABELS"):

            occupied_rectangles = []

            for zone in prepared:

                self._draw_zone_label(

                    image,

                    zone,

                    occupied_rectangles,

                )

    # ========================================================
    # DRAW TRACKING TRAILS
    # ========================================================

    def _draw_trails(

        self,

        image,

        detections,

        tracker,

        scale_x,

        scale_y,

    ):

        if not self._flag("SHOW_TRACK_TRAILS"):

            return

        if tracker is None:

            return

        height, width = image.shape[:2]

        for detection in detections:

            track_id = self._value(

                detection,

                "track_id",

            )

            class_name = self._value(

                detection,

                "class_name",

                "object",

            )

            if (

                track_id is None

                or class_name == "train"

            ):

                continue

            history = tracker.get_track_history(

                track_id

            )

            if history is None:

                continue

            if isinstance(history, dict):

                history = history.get(

                    "positions",

                    history.get("history", []),

                )

            points = []

            for item in list(history)[-25:]:

                if isinstance(item, dict):

                    point = item.get(

                        "bottom_center",

                        item.get(

                            "center",

                            item.get("position"),

                        ),

                    )

                else:

                    point = item

                if point is None:

                    continue

                if len(point) < 2:

                    continue

                if not np.isfinite(

                    point[:2]

                ).all():

                    continue

                points.append(

                    self._transform_point(

                        point,

                        scale_x,

                        scale_y,

                        width,

                        height,

                    )

                )

            if len(points) < 2:

                continue

            color = self._object_color(

                class_name

            )

            for index in range(

                1,

                len(points),

            ):

                intensity = (

                    0.35

                    + 0.65 * index / len(points)

                )

                trail_color = tuple(

                    int(channel * intensity)

                    for channel in color

                )

                cv2.line(

                    image,

                    points[index - 1],

                    points[index],

                    trail_color,

                    getattr(

                        cfg,

                        "TRAIL_THICKNESS",

                        2,

                    ),

                    cv2.LINE_AA,

                )

    # ========================================================
    # DRAW OBJECT DETECTIONS
    # ========================================================

    def _draw_detections(

        self,

        image,

        detections,

        zone_result,

        risk_result,

        scale_x,

        scale_y,

    ):

        if not self._flag("SHOW_BOUNDING_BOXES"):

            return

        height, width = image.shape[:2]

        raw_level = risk_result.get(

            "raw_level",

            risk_result.get(

                "level",

                "NORMAL",

            ),

        )

        affected_keys = {

            self._object_key(item)

            for item in risk_result.get(

                "affected_objects",

                [],

            )

        }

        exit_ids = {

            int(track_id)

            for track_id in zone_result.get(

                "observed_exit_ids",

                [],

            )

            if track_id is not None

        }

        # Large train boxes are drawn first.

        def detection_area(detection):

            bbox = self._value(

                detection,

                "bbox",

                [0, 0, 0, 0],

            )

            return (

                max(

                    0,

                    bbox[2] - bbox[0],

                )

                * max(

                    0,

                    bbox[3] - bbox[1],

                )

            )

        ordered = sorted(

            detections,

            key=detection_area,

            reverse=True,

        )

        for detection in ordered:

            bbox = self._value(

                detection,

                "bbox",

            )

            if bbox is None:

                continue

            class_name = self._value(

                detection,

                "class_name",

                "object",

            )

            confidence = float(

                self._value(

                    detection,

                    "confidence",

                    0.0,

                ) or 0.0

            )

            track_id = self._value(

                detection,

                "track_id",

            )

            x1, y1 = self._transform_point(

                bbox[:2],

                scale_x,

                scale_y,

                width,

                height,

            )

            x2, y2 = self._transform_point(

                bbox[2:],

                scale_x,

                scale_y,

                width,

                height,

            )

            if x2 <= x1 or y2 <= y1:

                continue

            color = self._object_color(

                class_name

            )

            at_exit = (

                track_id is not None

                and int(track_id) in exit_ids

            )

            affected = (

                self._object_key(detection)

                in affected_keys

            )

            if (

                affected

                and raw_level in (

                    "WARNING",

                    "CRITICAL",

                )

            ):

                color = self._risk_color(

                    raw_level

                )

            elif at_exit:

                color = self.EXIT_COLOR

            cv2.rectangle(

                image,

                (x1, y1),

                (x2, y2),

                color,

                getattr(

                    cfg,

                    "BOX_THICKNESS",

                    2,

                ),

                cv2.LINE_AA,

            )

            # Build compact object label.

            label = class_name.upper()

            if (

                self._flag("SHOW_TRACK_IDS")

                and track_id is not None

            ):

                label += f" #{track_id}"

            if self._flag("SHOW_CONFIDENCE"):

                label += f" {confidence:.0%}"

            if at_exit:

                label += " EXIT"

            font_scale = 0.42

            label_width = cv2.getTextSize(

                label,

                self.FONT,

                font_scale,

                1,

            )[0][0] + 10

            label_x = max(

                0,

                min(

                    x1,

                    width - label_width,

                ),

            )

            label_y = y1 - 20

            if label_y < 0:

                label_y = min(

                    height - 20,

                    y2 + 3,

                )

            cv2.rectangle(

                image,

                (label_x, label_y),

                (

                    min(

                        width - 1,

                        label_x + label_width,

                    ),

                    min(

                        height - 1,

                        label_y + 19,

                    ),

                ),

                color,

                -1,

            )

            self._text(

                image,

                label,

                (

                    label_x + 5,

                    label_y + 14,

                ),

                scale=font_scale,

                color=(18, 18, 18),

                max_width=label_width - 10,

            )

            # Display the occupancy reference point.

            if class_name != "train":

                cv2.circle(

                    image,

                    (

                        (x1 + x2) // 2,

                        y2,

                    ),

                    3,

                    color,

                    -1,

                    cv2.LINE_AA,

                )

    # ========================================================
    # DRAW RECENTLY LOST USER MARKERS
    # ========================================================

    def _draw_lost_users(

        self,

        image,

        zone_result,

        detections,

        scale_x,

        scale_y,

    ):

        if not self._flag(

            "SHOW_LOST_USER_MARKERS",

            True,

        ):

            return

        height, width = image.shape[:2]

        visible_ids = {

            int(

                self._value(

                    detection,

                    "track_id",

                )

            )

            for detection in detections

            if self._value(

                detection,

                "track_id",

            ) is not None

        }

        exit_ids = {

            int(track_id)

            for track_id in zone_result.get(

                "observed_exit_ids",

                [],

            )

            if track_id is not None

        }

        displayed = set()

        zones = zone_result.get(

            "zones",

            {},

        )

        for zone_name in (

            "crossing_zone",

            "rail_zone",

        ):

            state = zones.get(

                zone_name,

                {},

            )

            for obj in state.get(

                "recently_lost_users",

                [],

            ):

                track_id = obj.get(

                    "track_id"

                )

                if track_id is None:

                    continue

                track_id = int(track_id)

                if (

                    track_id in visible_ids

                    or track_id in exit_ids

                    or track_id in displayed

                ):

                    continue

                point = obj.get(

                    "bottom_center"

                )

                if point is None:

                    continue

                x, y = self._transform_point(

                    point,

                    scale_x,

                    scale_y,

                    width,

                    height,

                )

                color = self._risk_color(

                    "UNKNOWN"

                )

                # Mark the last detected position only.
                # Do not draw an artificial current box.

                cv2.circle(

                    image,

                    (x, y),

                    7,

                    color,

                    1,

                    cv2.LINE_AA,

                )

                label = "LAST SEEN"

                if self._flag("SHOW_TRACK_IDS"):

                    label += f" #{track_id}"

                lost_seconds = obj.get(

                    "lost_seconds",

                    0.0,

                )

                label += f" {lost_seconds:.1f}s"

                self._text(

                    image,

                    label,

                    (

                        max(

                            2,

                            min(

                                width - 145,

                                x + 9,

                            ),

                        ),

                        max(14, y - 8),

                    ),

                    scale=0.35,

                    color=color,

                    max_width=145,

                )

                displayed.add(track_id)

        # Long-term unresolved users remain in the
        # dashboard counters, not as stale video boxes.

    # ========================================================
    # DRAW HEADER
    # ========================================================

    def _draw_header(self, canvas):

        cv2.rectangle(

            canvas,

            (0, 0),

            (1280, 72),

            self.PANEL,

            -1,

        )

        cv2.rectangle(

            canvas,

            (18, 16),

            (23, 55),

            self.PRIMARY,

            -1,

        )

        self._text(

            canvas,

            "RAILGUARD AI",

            (35, 34),

            scale=0.92,

            thickness=2,

        )

        self._text(

            canvas,

            "RAILWAY CROSSING INTELLIGENCE SYSTEM",

            (36, 55),

            scale=0.40,

            color=self.MUTED,

        )

        self._text(

            canvas,

            "RECORDED VIDEO ANALYSIS",

            (1004, 29),

            scale=0.48,

            color=self.PRIMARY,

            max_width=255,

        )

        self._text(

            canvas,

            f"Version {cfg.PROJECT_VERSION}",

            (1004, 51),

            scale=0.42,

            color=self.MUTED,

        )

        cv2.line(

            canvas,

            (0, 72),

            (1280, 72),

            self.BORDER,

            1,

        )

    # ========================================================
    # DRAW MAIN VIDEO
    # ========================================================

    def _draw_video(

        self,

        canvas,

        frame,

        detections,

        tracker,

        zone_result,

        risk_result,

    ):

        x, y = 18, 89

        available_width = 890

        available_height = 501

        source_height, source_width = (

            frame.shape[:2]

        )

        scale = min(

            available_width / source_width,

            available_height / source_height,

        )

        resized_width = max(

            1,

            int(

                round(source_width * scale)

            ),

        )

        resized_height = max(

            1,

            int(

                round(source_height * scale)

            ),

        )

        scale_x = (

            resized_width / source_width

        )

        scale_y = (

            resized_height / source_height

        )

        image = cv2.resize(

            frame,

            (

                resized_width,

                resized_height,

            ),

            interpolation=(

                cv2.INTER_AREA

                if scale < 1.0

                else cv2.INTER_LINEAR

            ),

        )

        self._draw_zones(

            image,

            zone_result,

            risk_result,

            scale_x,

            scale_y,

        )

        self._draw_trails(

            image,

            detections,

            tracker,

            scale_x,

            scale_y,

        )

        self._draw_detections(

            image,

            detections,

            zone_result,

            risk_result,

            scale_x,

            scale_y,

        )

        self._draw_lost_users(

            image,

            zone_result,

            detections,

            scale_x,

            scale_y,

        )

        offset_x = (

            available_width - resized_width

        ) // 2

        offset_y = (

            available_height - resized_height

        ) // 2

        canvas[

            y + offset_y:

            y + offset_y + resized_height,

            x + offset_x:

            x + offset_x + resized_width

        ] = image

        cv2.rectangle(

            canvas,

            (x - 1, y - 1),

            (

                x + available_width,

                y + available_height,

            ),

            self.BORDER,

            1,

        )

    # ========================================================
    # DRAW RISK STATUS PANEL
    # ========================================================

    def _draw_status_panel(

        self,

        canvas,

        risk_result,

    ):

        x, y = 924, 89

        width, height = 338, 90

        self._panel(

            canvas,

            x,

            y,

            width,

            height,

        )

        level = risk_result.get(

            "level",

            "NORMAL",

        )

        color = self._risk_color(level)

        cv2.rectangle(

            canvas,

            (x, y),

            (x + 4, y + height),

            color,

            -1,

        )

        self._text(

            canvas,

            "RISK STATUS",

            (x + 16, y + 19),

            scale=0.42,

            color=self.MUTED,

        )

        self._text(

            canvas,

            level,

            (x + 16, y + 50),

            scale=0.96,

            thickness=2,

            color=color,

            max_width=305,

        )

        status = risk_result.get(

            "status_label",

            "MONITORING",

        )

        if risk_result.get(

            "pending_escalation",

            False,

        ):

            status = (

                "CONFIRMING "

                + str(

                    risk_result.get(

                        "raw_level",

                        "STATUS",

                    )

                )

            )

        self._text(

            canvas,

            status,

            (x + 16, y + 75),

            scale=0.42,

            max_width=305,

        )

    # ========================================================
    # DRAW INDIVIDUAL STATISTIC
    # ========================================================

    def _statistic(

        self,

        canvas,

        x,

        y,

        label,

        value,

        color=None,

    ):

        self._text(

            canvas,

            label,

            (x, y),

            scale=0.40,

            color=self.MUTED,

            max_width=145,

        )

        self._text(

            canvas,

            value,

            (x, y + 23),

            scale=0.73,

            thickness=2,

            color=color or self.WHITE,

        )

    # ========================================================
    # DRAW CROSSING STATISTICS
    # ========================================================

    def _draw_statistics(

        self,

        canvas,

        risk_result,

    ):

        if not self._flag("SHOW_STATISTICS"):

            return

        x, y = 924, 187

        width, height = 338, 172

        self._panel(

            canvas,

            x,

            y,

            width,

            height,

        )

        self._text(

            canvas,

            "CROSSING ACTIVITY",

            (x + 15, y + 21),

            scale=0.48,

        )

        crossing_users = risk_result.get(

            "crossing_users",

            0,

        )

        rail_users = risk_result.get(

            "rail_users",

            0,

        )

        uncertain_users = risk_result.get(

            "uncertain_users",

            0,

        )

        unresolved_users = risk_result.get(

            "unresolved_users",

            0,

        )

        exit_users = risk_result.get(

            "exit_users",

            0,

        )

        total_exits = risk_result.get(

            "total_confirmed_exits",

            0,

        )

        # First row.

        self._statistic(

            canvas,

            x + 16,

            y + 42,

            "Crossing users",

            crossing_users,

        )

        self._statistic(

            canvas,

            x + 179,

            y + 42,

            "Rail users",

            rail_users,

        )

        # Second row.

        self._statistic(

            canvas,

            x + 16,

            y + 87,

            "Uncertain users",

            uncertain_users,

            self._risk_color("WARNING")

            if uncertain_users

            else self.WHITE,

        )

        self._statistic(

            canvas,

            x + 179,

            y + 87,

            "Unresolved exits",

            unresolved_users,

            self._risk_color("UNKNOWN")

            if unresolved_users

            else self.WHITE,

        )

        # Third row.

        self._statistic(

            canvas,

            x + 16,

            y + 132,

            "Users at exits",

            exit_users,

            self.EXIT_COLOR

            if exit_users

            else self.WHITE,

        )

        self._statistic(

            canvas,

            x + 179,

            y + 132,

            "Confirmed exits",

            total_exits,

            self.EXIT_COLOR

            if total_exits

            else self.WHITE,

        )

    # ========================================================
    # DRAW TRAIN STATUS PANEL
    # ========================================================

    def _draw_train_panel(

        self,

        canvas,

        train_result,

    ):

        x, y = 924, 367

        width, height = 338, 80

        self._panel(

            canvas,

            x,

            y,

            width,

            height,

        )

        self._text(

            canvas,

            "TRAIN MONITOR",

            (x + 15, y + 19),

            scale=0.46,

        )

        state = train_result.get(

            "state",

            "NO_TRAIN_DETECTED",

        )

        if hasattr(state, "value"):

            state = state.value

        candidate = bool(

            train_result.get(

                "candidate_visible",

                False,

            )

        )

        confirmed = bool(

            train_result.get(

                "train_confirmed",

                False,

            )

        )

        visible = bool(

            train_result.get(

                "train_visible",

                False,

            )

        )

        if candidate and not confirmed:

            display = "CANDIDATE DETECTION"

            color = self._risk_color("UNKNOWN")

        elif state in (

            "PASSING",

            "APPROACHING",

        ):

            display = state

            color = self._risk_color("WARNING")

        elif state == "DEPARTING":

            display = "DEPARTING"

            color = self.PRIMARY

        elif state == "TEMPORARILY_LOST":

            display = "VISIBILITY LOST"

            color = self._risk_color("UNKNOWN")

        elif visible:

            display = "TRAIN VISIBLE"

            color = self.PRIMARY

        elif confirmed:

            display = state.replace("_", " ")

            color = self.MUTED

        else:

            display = "NO TRAIN DETECTED"

            color = self.MUTED

        self._text(

            canvas,

            display,

            (x + 15, y + 44),

            scale=0.62,

            thickness=2,

            color=color,

            max_width=305,

        )

        confidence = train_result.get(

            "confidence"

        )

        if (

            visible or candidate

        ) and confidence is not None:

            detail = (

                f"Detection confidence: "

                f"{float(confidence):.0%}"

            )

        elif confirmed and not visible:

            detail = "Maintaining prior train state"

        else:

            detail = "No current confirmed observation"

        self._text(

            canvas,

            detail,

            (x + 15, y + 66),

            scale=0.39,

            color=self.MUTED,

            max_width=305,

        )

    # ========================================================
    # FORMAT VIDEO TIMESTAMP
    # ========================================================

    @staticmethod
    def _format_time(seconds):

        seconds = max(

            0.0,

            float(seconds),

        )

        return (

            f"{int(seconds // 60):02d}:"

            f"{seconds % 60:04.1f}"

        )

    # ========================================================
    # UPDATE COMBINED EVENT TIMELINE
    # ========================================================

    def _update_timeline(

        self,

        zone_result,

        risk_result,

    ):

        frame_events = []

        for event in zone_result.get(

            "events",

            [],

        ):

            if event.get("type") == (

                "crossing_exit_confirmed"

            ):

                frame_events.append(

                    dict(event)

                )

        frame_events.extend(

            risk_result.get(

                "events",

                [],

            )

        )

        for event in frame_events:

            event_key = (

                event.get("type"),

                event.get("timestamp"),

                event.get("track_id"),

                event.get("level"),

            )

            existing_keys = {

                (

                    item.get("type"),

                    item.get("timestamp"),

                    item.get("track_id"),

                    item.get("level"),

                )

                for item in self.timeline

            }

            if event_key not in existing_keys:

                self.timeline.append(

                    dict(event)

                )

    # ========================================================
    # DRAW EVENT TIMELINE
    # ========================================================

    def _draw_event_timeline(

        self,

        canvas,

        risk_result,

    ):

        if not self._flag(

            "SHOW_EVENT_TIMELINE"

        ):

            return

        x, y = 924, 455

        width, height = 338, 208

        self._panel(

            canvas,

            x,

            y,

            width,

            height,

        )

        self._text(

            canvas,

            "RECENT EVENTS",

            (x + 15, y + 22),

            scale=0.48,

        )

        warning_count = risk_result.get(

            "warning_count",

            0,

        )

        critical_count = risk_result.get(

            "critical_count",

            0,

        )

        self._text(

            canvas,

            f"Warnings: {warning_count}",

            (x + 15, y + 44),

            scale=0.42,

            color=self._risk_color("WARNING"),

        )

        self._text(

            canvas,

            f"Critical: {critical_count}",

            (x + 182, y + 44),

            scale=0.42,

            color=self._risk_color("CRITICAL"),

        )

        cv2.line(

            canvas,

            (x + 14, y + 55),

            (x + width - 14, y + 55),

            self.BORDER,

            1,

        )

        max_events = min(

            4,

            max(

                1,

                int(

                    getattr(

                        cfg,

                        "MAX_TIMELINE_EVENTS",

                        4,

                    )

                ),

            ),

        )

        events = list(

            self.timeline

        )[-max_events:]

        if not events:

            self._text(

                canvas,

                "No events recorded yet.",

                (x + 15, y + 82),

                scale=0.43,

                color=self.MUTED,

            )

            return

        for index, event in enumerate(

            reversed(events)

        ):

            row_y = (

                y + 74 + index * 33

            )

            timestamp = event.get(

                "timestamp",

                0.0,

            )

            if event.get("type") == (

                "crossing_exit_confirmed"

            ):

                color = self.EXIT_COLOR

                label = "EXIT CONFIRMED"

                class_name = event.get(

                    "class_name",

                    "user",

                ).capitalize()

                track_id = event.get(

                    "track_id",

                    "?",

                )

                destination = event.get(

                    "destination_zone",

                    "exit",

                )

                destination = (

                    destination.replace(

                        "_",

                        " ",

                    )

                )

                message = (

                    f"{class_name} #{track_id} "

                    f"observed at {destination}."

                )

            else:

                label = event.get(

                    "level",

                    "UNKNOWN",

                )

                color = self._risk_color(

                    label

                )

                message = event.get(

                    "message",

                    "",

                )

            cv2.circle(

                canvas,

                (x + 18, row_y - 4),

                3,

                color,

                -1,

                cv2.LINE_AA,

            )

            self._text(

                canvas,

                self._format_time(timestamp),

                (x + 29, row_y),

                scale=0.40,

                color=self.MUTED,

            )

            self._text(

                canvas,

                label,

                (x + 101, row_y),

                scale=0.42,

                color=color,

                max_width=222,

            )

            self._text(

                canvas,

                message,

                (x + 29, row_y + 15),

                scale=0.36,

                color=self.MUTED,

                max_width=292,

            )

    # ========================================================
    # DRAW MAIN ALERT BANNER
    # ========================================================

    def _draw_alert_banner(

        self,

        canvas,

        risk_result,

    ):

        x, y = 18, 600

        width, height = 890, 63

        self._panel(

            canvas,

            x,

            y,

            width,

            height,

        )

        level = risk_result.get(

            "level",

            "NORMAL",

        )

        color = self._risk_color(level)

        cv2.rectangle(

            canvas,

            (x, y),

            (x + 5, y + height),

            color,

            -1,

        )

        label = risk_result.get(

            "status_label",

            "MONITORING",

        )

        if risk_result.get(

            "pending_escalation",

            False,

        ):

            label = (

                "CONFIRMING "

                + risk_result.get(

                    "raw_level",

                    "STATUS",

                )

            )

        self._text(

            canvas,

            label,

            (x + 17, y + 23),

            scale=0.56,

            color=color,

            max_width=850,

        )

        # Risk engine provides a message based on the
        # latest evidence, even while severity is held.

        self._text(

            canvas,

            risk_result.get(

                "message",

                "Monitoring crossing.",

            ),

            (x + 17, y + 46),

            scale=0.49,

            max_width=850,

        )

    # ========================================================
    # DRAW FOOTER
    # ========================================================

    def _draw_footer(

        self,

        canvas,

        risk_result,

        processing_fps,

        frame_number,

        total_frames,

    ):

        cv2.line(

            canvas,

            (18, 676),

            (1262, 676),

            self.BORDER,

            1,

        )

        timestamp = risk_result.get(

            "timestamp",

            0.0,

        )

        self._text(

            canvas,

            f"VIDEO TIME  {self._format_time(timestamp)}",

            (18, 695),

            scale=0.42,

            color=self.MUTED,

        )

        total_label = (

            str(total_frames)

            if total_frames > 0

            else "?"

        )

        self._text(

            canvas,

            f"FRAME  {frame_number}/{total_label}",

            (250, 695),

            scale=0.42,

            color=self.MUTED,

        )

        if self._flag("SHOW_FPS"):

            self._text(

                canvas,

                f"PROCESSING  {processing_fps:.1f} FPS",

                (475, 695),

                scale=0.42,

                color=self.PRIMARY,

            )

        if self._flag("SHOW_WATERMARK"):

            self._text(

                canvas,

                f"Developed by {cfg.DEVELOPER}",

                (1010, 695),

                scale=0.40,

                color=self.MUTED,

                max_width=250,

            )

        progress = (

            frame_number / total_frames

            if total_frames > 0

            else 0.0

        )

        progress = max(

            0.0,

            min(1.0, progress),

        )

        cv2.rectangle(

            canvas,

            (18, 706),

            (1262, 710),

            self.PANEL_LIGHT,

            -1,

        )

        if progress > 0:

            cv2.rectangle(

                canvas,

                (18, 706),

                (

                    18 + int(1244 * progress),

                    710,

                ),

                self.PRIMARY,

                -1,

            )

    # ========================================================
    # MAIN RENDER FUNCTION
    # ========================================================

    def render(

        self,

        frame,

        detections,

        tracker,

        zone_result,

        train_result,

        risk_result,

        processing_fps=0.0,

        frame_number=0,

        total_frames=0,

    ):

        if frame is None or frame.size == 0:

            raise ValueError(

                "Cannot visualize an empty frame."

            )

        detections = list(

            detections

        )

        canvas = np.full(

            (

                self.BASE_HEIGHT,

                self.BASE_WIDTH,

                3,

            ),

            self.BACKGROUND,

            dtype=np.uint8,

        )

        # Update risk and exit event timeline.

        self._update_timeline(

            zone_result,

            risk_result,

        )

        # Draw header.

        self._draw_header(canvas)

        # Main annotated video.

        self._draw_video(

            canvas,

            frame,

            detections,

            tracker,

            zone_result,

            risk_result,

        )

        # Monitoring panels.

        self._draw_status_panel(

            canvas,

            risk_result,

        )

        self._draw_statistics(

            canvas,

            risk_result,

        )

        self._draw_train_panel(

            canvas,

            train_result,

        )

        self._draw_event_timeline(

            canvas,

            risk_result,

        )

        # Main alert banner.

        self._draw_alert_banner(

            canvas,

            risk_result,

        )

        # Footer and progress.

        self._draw_footer(

            canvas,

            risk_result,

            processing_fps,

            frame_number,

            total_frames,

        )

        # Support configurable output resolution.

        if self.output_size != (

            self.BASE_WIDTH,

            self.BASE_HEIGHT,

        ):

            canvas = cv2.resize(

                canvas,

                self.output_size,

                interpolation=cv2.INTER_LINEAR,

            )

        return canvas