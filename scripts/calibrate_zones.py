import sys
import json
import argparse
import math

from pathlib import Path

import cv2
import numpy as np

from shapely.geometry import Polygon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import (
    DEFAULT_VIDEO,
    ZONES_DIR,
    ZONE_TYPES,
    OPTIONAL_ZONE_TYPES,
    ENABLE_EXIT_ZONES,
    COLORS,
)


# =====================================================
# CALIBRATION SETTINGS
# =====================================================

ZONE_LABELS = {
    "crossing_zone": "CROSSING ZONE",

    "rail_zone": "RAIL ZONE",

    "approach_zone": "TRAIN APPROACH ZONE",

    "exit_zone_left": "LEFT EXIT ZONE",

    "exit_zone_right": "RIGHT EXIT ZONE",
}

WINDOW_NAME = "RailGuard AI - Zone Calibration"

HEADER_HEIGHT = 85

FOOTER_HEIGHT = 70

FONT = cv2.FONT_HERSHEY_SIMPLEX


# =====================================================
# ZONE CALIBRATOR
# =====================================================

class ZoneCalibrator:

    def __init__(
        self,
        video_path: Path,
        reference_time: float = 12.0,
        scale: float = 1.0,
        reuse: bool = False,
        include_exits: bool = True,
    ):

        self.video_path = Path(video_path)

        self.reference_time = reference_time

        self.scale = scale

        self.frame = self.load_reference_frame()

        self.height, self.width = (
            self.frame.shape[:2]
        )

        self.display_width = int(
            self.width * scale
        )

        self.display_height = int(
            self.height * scale
        )

        self.scale_x = (
            self.display_width / self.width
        )

        self.scale_y = (
            self.display_height / self.height
        )

        self.zone_names = list(
            ZONE_TYPES
        )

        if include_exits and ENABLE_EXIT_ZONES:

            self.zone_names.extend(
                OPTIONAL_ZONE_TYPES
            )

        self.zone_points = {
            name: []
            for name in self.zone_names
        }

        self.zone_index = 0

        self.review_mode = False

        self.show_other_zones = True

        self.message = (
            "Click the polygon boundary points."
        )

        self.output_path = (
            ZONES_DIR
            / f"{self.video_path.stem}.json"
        )

        if reuse:

            self.load_existing_configuration()

    # -------------------------------------------------
    # CURRENT ZONE
    # -------------------------------------------------

    @property
    def current_zone(self):

        return self.zone_names[
            self.zone_index
        ]

    @property
    def current_points(self):

        return self.zone_points[
            self.current_zone
        ]

    # -------------------------------------------------
    # LOAD VIDEO REFERENCE FRAME
    # -------------------------------------------------

    def load_reference_frame(self):

        if not self.video_path.is_file():

            raise FileNotFoundError(
                f"Video not found: {self.video_path}"
            )

        cap = cv2.VideoCapture(
            str(self.video_path)
        )

        if not cap.isOpened():

            cap.release()

            raise RuntimeError(
                "Unable to open input video."
            )

        cap.set(
            cv2.CAP_PROP_POS_MSEC,
            self.reference_time * 1000,
        )

        success, frame = cap.read()

        cap.release()

        if not success:

            raise RuntimeError(
                "Unable to read reference frame."
            )

        return frame

    # -------------------------------------------------
    # LOAD EXISTING CALIBRATION
    # -------------------------------------------------

    def load_existing_configuration(self):

        if not self.output_path.exists():

            print(
                "[CALIBRATION] Existing config not found."
            )

            return

        with open(
            self.output_path,
            "r",
            encoding="utf-8",
        ) as file:

            config = json.load(file)

        if (
            config["frame_width"] != self.width

            or config["frame_height"] != self.height
        ):

            raise ValueError(
                "Existing calibration resolution "
                "does not match the video."
            )

        for name, points in config["zones"].items():

            if name not in self.zone_points:
                continue

            clean_points = []

            for point in points:

                point = tuple(map(int, point))

                if point not in clean_points:

                    clean_points.append(point)

            self.zone_points[name] = clean_points

        print(
            "[CALIBRATION] Existing polygons loaded."
        )

        self.message = (
            "Existing calibration loaded. Press R to redraw."
        )

    # -------------------------------------------------
    # CONVERT DISPLAY COORDINATES TO FRAME COORDINATES
    # -------------------------------------------------

    def display_to_frame(self, x, y):

        display_y = y - HEADER_HEIGHT

        if not (
            0 <= x < self.display_width

            and 0 <= display_y < self.display_height
        ):

            return None

        frame_x = int(
            x / self.scale_x
        )

        frame_y = int(
            display_y / self.scale_y
        )

        return (
            min(frame_x, self.width - 1),
            min(frame_y, self.height - 1),
        )

    # -------------------------------------------------
    # CONVERT FRAME COORDINATES TO DISPLAY COORDINATES
    # -------------------------------------------------

    def scale_points(self, points):

        return np.array(
            [
                (
                    int(x * self.scale_x),

                    int(y * self.scale_y),
                )

                for x, y in points
            ],

            dtype=np.int32,
        )

    # -------------------------------------------------
    # MOUSE CALLBACK
    # -------------------------------------------------

    def mouse_callback(
        self,
        event,
        x,
        y,
        flags,
        param,
    ):

        if self.review_mode:

            return

        if event == cv2.EVENT_LBUTTONDOWN:

            point = self.display_to_frame(
                x,
                y,
            )

            if point is None:
                return

            # Prevent duplicate or extremely close points.
            for existing in self.current_points:

                distance = math.dist(
                    point,
                    existing,
                )

                if distance < 3:

                    self.message = (
                        "Duplicate point ignored."
                    )

                    return

            self.current_points.append(
                point
            )

            self.message = (
                f"Added point {len(self.current_points)}"
                f": {point}"
            )

            print(
                f"[{self.current_zone}] {point}"
            )

        elif event == cv2.EVENT_RBUTTONDOWN:

            self.undo_point()

    # -------------------------------------------------
    # UNDO LAST POINT
    # -------------------------------------------------

    def undo_point(self):

        if self.current_points:

            self.current_points.pop()

            self.message = "Last point removed."

    # -------------------------------------------------
    # RESET CURRENT ZONE
    # -------------------------------------------------

    def reset_zone(self):

        self.current_points.clear()

        self.message = (
            f"{ZONE_LABELS[self.current_zone]} reset."
        )

    # -------------------------------------------------
    # VALIDATE INDIVIDUAL ZONE
    # -------------------------------------------------

    def validate_zone(self, zone_name):

        points = self.zone_points[zone_name]

        if (
            not points

            and zone_name in OPTIONAL_ZONE_TYPES
        ):

            return True, ""

        if len(set(points)) < 3:

            return False, (
                f"{zone_name}: At least 3 points required."
            )

        for x, y in points:

            if not (
                0 <= x < self.width

                and 0 <= y < self.height
            ):

                return False, (
                    f"{zone_name}: Point outside frame."
                )

        polygon = Polygon(points)

        if not polygon.is_valid:

            return False, (
                f"{zone_name}: Polygon lines intersect."
            )

        if polygon.area < 10:

            return False, (
                f"{zone_name}: Polygon is too small."
            )

        return True, ""

    # -------------------------------------------------
    # VALIDATE ALL ZONES
    # -------------------------------------------------

    def validate_all_zones(self):

        for name in self.zone_names:

            valid, message = self.validate_zone(
                name
            )

            if not valid:

                self.zone_index = (
                    self.zone_names.index(name)
                )

                return False, message

        crossing = Polygon(
            self.zone_points["crossing_zone"]
        )

        rail = Polygon(
            self.zone_points["rail_zone"]
        )

        approach = Polygon(
            self.zone_points["approach_zone"]
        )

        # Crossing must intersect the rail corridor.
        if crossing.intersection(rail).area <= 0:

            self.zone_index = (
                self.zone_names.index("crossing_zone")
            )

            return False, (
                "Crossing zone must overlap the rail zone."
            )

        # Approach region must include railway tracks.
        if approach.intersection(rail).area <= 0:

            self.zone_index = (
                self.zone_names.index("approach_zone")
            )

            return False, (
                "Approach zone must overlap the rail zone."
            )

        # Exit zones should remain outside the rails.
        for name in OPTIONAL_ZONE_TYPES:

            points = self.zone_points.get(
                name,
                [],
            )

            if not points:
                continue

            exit_polygon = Polygon(points)

            rail_overlap = (
                exit_polygon.intersection(rail).area
                / exit_polygon.area
            )

            if rail_overlap > 0.01:

                self.zone_index = (
                    self.zone_names.index(name)
                )

                return False, (
                    f"{ZONE_LABELS[name]} overlaps the rails."
                    " Redraw outside the rail zone."
                )

        return True, ""

    # -------------------------------------------------
    # DRAW LABEL WITH DARK BACKGROUND
    # -------------------------------------------------

    @staticmethod
    def draw_label(
        frame,
        text,
        position,
        color,
    ):

        height, width = frame.shape[:2]

        scale = 0.42

        text_width, text_height = (
            cv2.getTextSize(
                text,
                FONT,
                scale,
                1,
            )[0]
        )

        x = max(
            0,
            min(
                int(position[0]),
                width - text_width - 8,
            ),
        )

        y = max(
            text_height + 6,
            min(
                int(position[1]),
                height - 5,
            ),
        )

        cv2.rectangle(
            frame,

            (x, y - text_height - 5),

            (x + text_width + 8, y + 3),

            (20, 20, 20),

            -1,
        )

        cv2.putText(
            frame,
            text,
            (x + 4, y),
            FONT,
            scale,
            color,
            1,
            cv2.LINE_AA,
        )

    # -------------------------------------------------
    # DRAW ZONE POLYGON
    # -------------------------------------------------

    def draw_polygon(
        self,
        frame,
        points,
        name,
        active=False,
    ):

        if not points:
            return

        polygon = self.scale_points(
            points
        )

        color = COLORS.get(
            name,
            (255, 255, 255),
        )

        if len(points) >= 2:

            cv2.polylines(
                frame,

                [polygon],

                len(points) >= 3,

                color,

                2 if active else 1,

                cv2.LINE_AA,
            )

        if active:

            for index, point in enumerate(polygon):

                x, y = map(int, point)

                cv2.circle(
                    frame,
                    (x, y),
                    5,
                    color,
                    -1,
                )

                cv2.circle(
                    frame,
                    (x, y),
                    6,
                    (255, 255, 255),
                    1,
                )

                cv2.putText(
                    frame,
                    str(index + 1),
                    (x + 8, y - 8),
                    FONT,
                    0.50,
                    color,
                    1,
                    cv2.LINE_AA,
                )

        elif len(points) >= 3:

            self.draw_label(
                frame,
                ZONE_LABELS[name],
                polygon[0],
                color,
            )

    # -------------------------------------------------
    # RENDER CALIBRATION INTERFACE
    # -------------------------------------------------

    def render(self):

        frame = cv2.resize(
            self.frame,

            (
                self.display_width,
                self.display_height,
            ),

            interpolation=cv2.INTER_LINEAR,
        )

        overlay = frame.copy()

        visible_zones = [

            name

            for name in self.zone_names

            if self.review_mode

            or self.show_other_zones

            or name == self.current_zone
        ]

        # Draw transparent fills.
        for name in visible_zones:

            points = self.zone_points[name]

            if len(points) < 3:
                continue

            polygon = self.scale_points(
                points
            )

            cv2.fillPoly(
                overlay,
                [polygon],
                COLORS[name],
            )

        cv2.addWeighted(
            overlay,
            0.16,
            frame,
            0.84,
            0,
            frame,
        )

        # Draw outlines and numbered points.
        for name in visible_zones:

            self.draw_polygon(
                frame,

                self.zone_points[name],

                name,

                active=(
                    not self.review_mode
                    and name == self.current_zone
                ),
            )

        canvas = np.full(
            (
                self.display_height
                + HEADER_HEIGHT
                + FOOTER_HEIGHT,

                self.display_width,

                3,
            ),

            (20, 20, 20),

            dtype=np.uint8,
        )

        canvas[
            HEADER_HEIGHT:
            HEADER_HEIGHT + self.display_height,
            :
        ] = frame

        # Header
        cv2.putText(
            canvas,

            "RAILGUARD AI | CALIBRATION",

            (15, 28),

            FONT,

            0.70,

            (210, 225, 65),

            2,

            cv2.LINE_AA,
        )

        if self.review_mode:

            status = (
                "FINAL REVIEW | ENTER: SAVE CONFIGURATION"
            )

            color = (0, 220, 100)

        else:

            status = (
                f"{self.zone_index + 1}/"
                f"{len(self.zone_names)} | "
                f"{ZONE_LABELS[self.current_zone]} | "
                f"Points: {len(self.current_points)}"
            )

            color = COLORS[self.current_zone]

        cv2.putText(
            canvas,

            status,

            (15, 57),

            FONT,

            0.52,

            color,

            1,

            cv2.LINE_AA,
        )

        footer_y = (
            HEADER_HEIGHT + self.display_height
        )

        controls = [

            "Click: Add | Right click/U: Undo | R: Reset",

            "ENTER: Next/Save | B: Back | S: Skip optional",

            "H: Toggle other zones | V: Review | ESC: Cancel",
        ]

        for index, line in enumerate(controls):

            cv2.putText(
                canvas,

                line,

                (
                    10,
                    footer_y + 15 + index * 16,
                ),

                FONT,

                0.40,

                (220, 220, 220),

                1,

                cv2.LINE_AA,
            )

        cv2.putText(
            canvas,

            self.message,

            (10, footer_y + 63),

            FONT,

            0.40,

            (0, 220, 255),

            1,

            cv2.LINE_AA,
        )

        return canvas

    # -------------------------------------------------
    # OPEN FINAL REVIEW
    # -------------------------------------------------

    def open_review(self):

        valid, message = (
            self.validate_all_zones()
        )

        if not valid:

            self.review_mode = False

            self.message = message

            return

        self.review_mode = True

        self.message = (
            "Review polygons. Press ENTER to save."
        )

    # -------------------------------------------------
    # ADVANCE TO NEXT ZONE
    # -------------------------------------------------

    def next_zone(self):

        valid, message = self.validate_zone(
            self.current_zone
        )

        if not valid:

            self.message = message

            return

        if self.zone_index < len(self.zone_names) - 1:

            self.zone_index += 1

            self.message = (
                "Draw or edit the selected zone."
            )

        else:

            self.open_review()

    # -------------------------------------------------
    # RETURN TO PREVIOUS ZONE
    # -------------------------------------------------

    def previous_zone(self):

        if self.review_mode:

            self.review_mode = False

            self.zone_index = (
                len(self.zone_names) - 1
            )

        else:

            self.zone_index = max(
                0,
                self.zone_index - 1,
            )

        self.message = (
            f"Editing {ZONE_LABELS[self.current_zone]}"
        )

    # -------------------------------------------------
    # SAVE JSON CONFIGURATION
    # -------------------------------------------------

    def save_configuration(self):

        valid, message = (
            self.validate_all_zones()
        )

        if not valid:

            self.message = message

            self.review_mode = False

            return False

        ZONES_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        configuration = {
            "video": self.video_path.name,

            "frame_width": self.width,

            "frame_height": self.height,

            "reference_time": self.reference_time,

            "zones": {
                name: [
                    list(point)

                    for point in points
                ]

                for name, points
                in self.zone_points.items()

                if len(points) >= 3
            },
        }

        # Replace the existing file only after
        # the new configuration is written.
        temp_path = self.output_path.with_suffix(
            ".tmp"
        )

        with open(
            temp_path,
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                configuration,
                file,
                indent=4,
            )

        temp_path.replace(
            self.output_path
        )

        print("\n" + "=" * 60)

        print("ZONE CALIBRATION COMPLETED")

        for name, points in configuration["zones"].items():

            print(
                f"{name:<20}: {len(points)} points"
            )

        print(
            f"\nSaved to: {self.output_path}"
        )

        print("=" * 60)

        return True

    # -------------------------------------------------
    # RUN CALIBRATION WINDOW
    # -------------------------------------------------

    def run(self):

        cv2.namedWindow(
            WINDOW_NAME,
            cv2.WINDOW_AUTOSIZE,
        )

        cv2.setMouseCallback(
            WINDOW_NAME,
            self.mouse_callback,
        )

        try:

            while True:

                cv2.imshow(
                    WINDOW_NAME,
                    self.render(),
                )

                key = cv2.waitKey(20) & 0xFF

                # ESC
                if key == 27:

                    print("Calibration cancelled.")

                    break

                # ENTER
                elif key in (10, 13):

                    if self.review_mode:

                        if self.save_configuration():
                            break

                    else:

                        self.next_zone()

                # Reset current zone
                elif (
                    key in (ord("r"), ord("R"))
                    and not self.review_mode
                ):

                    self.reset_zone()

                # Undo last point
                elif (
                    key in (ord("u"), ord("U"))
                    and not self.review_mode
                ):

                    self.undo_point()

                # Previous zone
                elif key in (ord("b"), ord("B")):

                    self.previous_zone()

                # Toggle other zones
                elif key in (ord("h"), ord("H")):

                    self.show_other_zones = (
                        not self.show_other_zones
                    )

                # Skip optional zone
                elif (
                    key in (ord("s"), ord("S"))

                    and not self.review_mode
                ):

                    if (
                        self.current_zone
                        in OPTIONAL_ZONE_TYPES
                    ):

                        self.reset_zone()

                        self.next_zone()

                    else:

                        self.message = (
                            "Required zones cannot be skipped."
                        )

                # Open final review
                elif key in (ord("v"), ord("V")):

                    self.open_review()

                # Select a zone directly using 1 to 5.
                elif ord("1") <= key <= ord("5"):

                    index = key - ord("1")

                    if index < len(self.zone_names):

                        self.review_mode = False

                        self.zone_index = index

                if cv2.getWindowProperty(
                    WINDOW_NAME,
                    cv2.WND_PROP_VISIBLE,
                ) < 1:

                    break

        finally:

            cv2.destroyAllWindows()


# =====================================================
# MAIN ENTRY POINT
# =====================================================

def main():

    parser = argparse.ArgumentParser(
        description="RailGuard AI Zone Calibration"
    )

    parser.add_argument(
        "--video",
        type=Path,
        default=DEFAULT_VIDEO,
    )

    parser.add_argument(
        "--at",
        type=float,
        default=12.0,
        help="Reference timestamp in seconds.",
    )

    parser.add_argument(
        "--scale",
        type=float,
        default=1.0,
        help="Calibration window zoom scale.",
    )

    parser.add_argument(
        "--reuse",
        action="store_true",
        help="Load and edit existing polygons.",
    )

    parser.add_argument(
        "--no-exits",
        action="store_true",
        help="Calibrate only the three required zones.",
    )

    args = parser.parse_args()

    if not 0.8 <= args.scale <= 1.6:

        parser.error(
            "--scale must be between 0.8 and 1.6."
        )

    if (
        not math.isfinite(args.at)
        or args.at < 0
    ):

        parser.error(
            "--at must be a non-negative timestamp."
        )

    print("=" * 60)

    print("RAILGUARD AI - ADVANCED ZONE CALIBRATION")

    print("=" * 60)

    calibrator = ZoneCalibrator(
        video_path=args.video,

        reference_time=args.at,

        scale=args.scale,

        reuse=args.reuse,

        include_exits=not args.no_exits,
    )

    calibrator.run()


if __name__ == "__main__":

    main()