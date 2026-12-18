"""
RailGuard AI - Project Configuration
Version: 1.2.0
Developer: Muhammad Ali

Central configuration for:
    - Project paths
    - YOLO object detection
    - GPU inference
    - Multi-object tracking
    - Railway crossing zones
    - Train monitoring
    - Occupancy and risk evaluation
    - Visualization
    - Event logging and video export
"""

import os

from pathlib import Path

import torch


# ============================================================
# PROJECT INFORMATION
# ============================================================

PROJECT_NAME = "RAILGUARD AI"

PROJECT_VERSION = "1.2.0"

PROJECT_DESCRIPTION = (

    "Railway Crossing Intelligence System"

)

DEVELOPER = "Muhammad Ali"


# ============================================================
# PROJECT ROOT
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[1]

BASE_DIR = ROOT_DIR

PROJECT_ROOT = ROOT_DIR


# ============================================================
# APPLICATION DIRECTORIES
# ============================================================

APP_DIR = ROOT_DIR / "app"

SCRIPTS_DIR = ROOT_DIR / "scripts"

TESTS_DIR = ROOT_DIR / "tests"


# ============================================================
# CONFIGURATION DIRECTORIES
# ============================================================

CONFIGS_DIR = ROOT_DIR / "configs"

CONFIG_DIR = CONFIGS_DIR

ZONES_DIR = CONFIGS_DIR / "zones"

TRACKER_CONFIG = CONFIGS_DIR / "tracker.yaml"


# ============================================================
# DATA DIRECTORIES
# ============================================================

DATA_DIR = ROOT_DIR / "data"

VIDEOS_DIR = DATA_DIR / "videos"

TESTING_DIR = VIDEOS_DIR / "testing"

DEMO_DIR = VIDEOS_DIR / "demo"


# ============================================================
# MODEL DIRECTORY
# ============================================================

MODELS_DIR = ROOT_DIR / "models"


# ============================================================
# OUTPUT DIRECTORIES
# ============================================================

OUTPUTS_DIR = ROOT_DIR / "outputs"

OUTPUT_DIR = OUTPUTS_DIR

OUTPUT_VIDEOS_DIR = OUTPUTS_DIR / "videos"

BASELINE_DIR = OUTPUT_VIDEOS_DIR / "baseline"

VISUALIZED_DIR = OUTPUT_VIDEOS_DIR / "visualized"

REPORTS_DIR = OUTPUTS_DIR / "reports"

SCREENSHOTS_DIR = OUTPUTS_DIR / "screenshots"

CACHE_DIR = OUTPUTS_DIR / "cache"


# ============================================================
# DEFAULT INPUT VIDEO
# ============================================================

DEFAULT_VIDEO = (

    TESTING_DIR

    / "railway_01_clip.mp4"

)

ZONE_CONFIG = (

    ZONES_DIR

    / "railway_01_clip.json"

)

VIDEO_EXTENSIONS = (

    ".mp4",

    ".avi",

    ".mkv",

    ".mov",

    ".webm",

    ".m4v",

)


# ============================================================
# YOLO MODEL CONFIGURATION
# ============================================================

MODEL_NAME = "yolo26s.pt"

MODEL_PATH = MODELS_DIR / MODEL_NAME

# Reuse an existing model from the project root,
# if it has not been moved to the models directory.

if (

    not MODEL_PATH.is_file()

    and (ROOT_DIR / MODEL_NAME).is_file()

):

    MODEL_PATH = ROOT_DIR / MODEL_NAME


# ============================================================
# DEVICE CONFIGURATION
# ============================================================

CUDA_AVAILABLE = torch.cuda.is_available()

DEVICE = (

    "cuda:0"

    if CUDA_AVAILABLE

    else "cpu"

)

# Half precision is enabled only on CUDA.

HALF_PRECISION = DEVICE.startswith("cuda")


# ============================================================
# INFERENCE CONFIGURATION
# ============================================================

# Default: 1280 for improved small-object detection.
#
# Override from the terminal:
#
# RAILGUARD_IMAGE_SIZE=960 python -m app.main ...

IMAGE_SIZE = int(

    os.getenv(

        "RAILGUARD_IMAGE_SIZE",

        "1280",

    )

)

if IMAGE_SIZE <= 0 or IMAGE_SIZE % 32 != 0:

    raise ValueError(

        "RAILGUARD_IMAGE_SIZE must be a positive "

        "multiple of 32."

    )

CONFIDENCE_THRESHOLD = 0.25

IOU_THRESHOLD = 0.45

MAX_DETECTIONS = 100

TRACKING_CONFIDENCE_THRESHOLD = 0.10


# ============================================================
# TARGET OBJECT CLASSES
# ============================================================

# Standard COCO class IDs used by the pretrained model.

TARGET_CLASSES = {

    0: "person",

    1: "bicycle",

    2: "car",

    3: "motorcycle",

    5: "bus",

    6: "train",

    7: "truck",

    16: "dog",

}

CLASS_IDS = list(

    TARGET_CLASSES.keys()

)

PERSON_CLASS_ID = 0

TRAIN_CLASS_ID = 6

DOG_CLASS_ID = 16

VEHICLE_CLASSES = [

    1,

    2,

    3,

    5,

    7,

]

CROSSING_USER_CLASSES = [

    0,

    1,

    2,

    3,

    5,

    7,

    16,

]


# ============================================================
# CLASS-SPECIFIC CONFIDENCE FILTERING
# ============================================================

ENABLE_CLASS_CONFIDENCE_FILTER = True

# Tracked observations can use lower thresholds
# because track continuity provides additional context.

CLASS_CONFIDENCE_THRESHOLDS = {

    0: 0.25,    # Person

    1: 0.30,    # Bicycle

    2: 0.30,    # Car

    3: 0.30,    # Motorcycle

    5: 0.30,    # Bus

    6: 0.35,    # Train

    7: 0.30,    # Truck

    16: 0.15,   # Dog

}

# Stronger confidence requirements for detections
# that have not received a tracking identity.

UNTRACKED_CLASS_CONFIDENCE_THRESHOLDS = {

    0: 0.40,

    1: 0.45,

    2: 0.45,

    3: 0.45,

    5: 0.45,

    6: 0.50,

    7: 0.45,

    16: 0.25,

}

# Backward compatibility.

UNTRACKED_CONFIDENCE_THRESHOLDS = (

    UNTRACKED_CLASS_CONFIDENCE_THRESHOLDS

)

MIN_BOX_WIDTH = 4

MIN_BOX_HEIGHT = 4


# ============================================================
# MULTI-OBJECT TRACKING
# ============================================================

PERSIST_TRACKS = True

TRACK_HISTORY_LENGTH = 50

TRACK_LOST_TIMEOUT = 1.0

USER_TRACK_LOST_TIMEOUT = 1.0

# Duplicate suppression and stable ID recovery
# parameters are currently defined in tracker.py.


# ============================================================
# TRAIN MONITORING
# ============================================================

TRAIN_CONFIRM_FRAMES = 3

TRAIN_STATE_CONFIRM_FRAMES = 3

TRAIN_LOST_TIMEOUT = 0.75

TRAIN_MIN_CONFIDENCE = (

    CLASS_CONFIDENCE_THRESHOLDS[

        TRAIN_CLASS_ID

    ]

)

# Bounding box intersection thresholds.

TRAIN_CROSSING_OVERLAP_THRESHOLD = 0.04

TRAIN_APPROACH_OVERLAP_THRESHOLD = 0.02


# ============================================================
# REQUIRED MONITORING ZONES
# ============================================================

ZONE_TYPES = [

    "crossing_zone",

    "rail_zone",

    "approach_zone",

]


# ============================================================
# OPTIONAL EXIT ZONES
# ============================================================

OPTIONAL_ZONE_TYPES = [

    "exit_zone_left",

    "exit_zone_right",

]

ENABLE_EXIT_ZONES = True

# Tolerance is measured in original source-video pixels.
# Our current railway video is 854 x 480.

EXIT_BOUNDARY_TOLERANCE_PIXELS = 6.0

# Requires consecutive observations before an exit
# is considered confirmed by the vision system.

EXIT_CONFIRM_FRAMES = 2


# ============================================================
# OCCUPANCY CONFIGURATION
# ============================================================

OCCUPANCY_WARNING_SECONDS = 8.0

OCCUPANCY_ALERT_SECONDS = 12.0

# Long-term unresolved visits are maintained by
# zone_manager.py until a tracked exit is observed.


# ============================================================
# RISK ENGINE CONFIGURATION
# ============================================================

RISK_CONFIRM_FRAMES = 3

CRITICAL_RISK_CONFIRM_FRAMES = 1

RISK_CLEAR_DELAY_SECONDS = 0.50

EVENT_COOLDOWN_SECONDS = 2.0

RISK_LEVELS = [

    "NORMAL",

    "OCCUPIED",

    "UNKNOWN",

    "WARNING",

    "CRITICAL",

]


# ============================================================
# BARRIER MONITORING
# ============================================================

# Our current source video has pedestrian gates,
# not conventional automatic barrier arms.

ENABLE_BARRIER_MONITORING = False


# ============================================================
# OUTPUT VIDEO CONFIGURATION
# ============================================================

OUTPUT_WIDTH = 1280

OUTPUT_HEIGHT = 720

OUTPUT_RESOLUTION = (

    OUTPUT_WIDTH,

    OUTPUT_HEIGHT,

)

VIDEO_CODEC = "mp4v"

# VideoProcessor converts the temporary OpenCV
# video into H.264 using FFmpeg.


# ============================================================
# VISUALIZATION SETTINGS
# ============================================================

SHOW_BOUNDING_BOXES = True

SHOW_CONFIDENCE = True

SHOW_TRACK_IDS = True

SHOW_TRACK_TRAILS = True

SHOW_ZONES = True

SHOW_ZONE_LABELS = True

SHOW_STATISTICS = True

SHOW_FPS = True

SHOW_WATERMARK = True

SHOW_EVENT_TIMELINE = True

SHOW_LOST_USER_MARKERS = True


# ============================================================
# ZONE TRANSPARENCY
# ============================================================

ZONE_IDLE_OPACITY = 0.0

ZONE_OPACITY = 0.13

ZONE_OCCUPIED_OPACITY = 0.13

ZONE_UNKNOWN_OPACITY = 0.09

ZONE_WARNING_OPACITY = 0.20

ZONE_CRITICAL_OPACITY = 0.24


# ============================================================
# RENDERING THICKNESS
# ============================================================

ZONE_IDLE_THICKNESS = 1

ZONE_ACTIVE_THICKNESS = 2

BOX_THICKNESS = 2

TRAIL_THICKNESS = 2


# ============================================================
# TIMELINE CONFIGURATION
# ============================================================

MAX_TIMELINE_EVENTS = 4


# ============================================================
# OUTPUT SAVING
# ============================================================

SAVE_VIDEO = True

SAVE_OUTPUT_VIDEO = SAVE_VIDEO

SAVE_REPORTS = True

SAVE_SCREENSHOTS = True

SAVE_EVENT_SCREENSHOTS = SAVE_SCREENSHOTS

SAVE_TRACK_HISTORY = True

SAVE_TRACKS = SAVE_TRACK_HISTORY

SAVE_EVENT_LOGS = True

SAVE_EVENTS = SAVE_EVENT_LOGS

SCREENSHOT_COOLDOWN_SECONDS = (

    EVENT_COOLDOWN_SECONDS

)


# ============================================================
# FFMPEG ENCODING SETTINGS
# ============================================================

FFMPEG_CRF = 18

FFMPEG_PRESET = "fast"


# ============================================================
# COLOR PALETTE
# ============================================================

# OpenCV uses BGR, not RGB.
#
# Current visualizer defines its dashboard palette.
# These colors remain available to other modules
# and baseline visualization scripts.

COLORS = {

    # Object classes

    "person": (100, 225, 110),

    "train": (245, 185, 50),

    "dog": (210, 150, 235),

    "vehicle": (220, 165, 110),

    # Risk levels

    "normal": (115, 195, 100),

    "occupied": (219, 163, 54),

    "unknown": (182, 168, 154),

    "warning": (54, 191, 255),

    "critical": (77, 77, 237),

    # Neutral zone colors

    "crossing_zone": (205, 160, 75),

    "rail_zone": (165, 155, 145),

    "approach_zone": (185, 165, 125),

    "exit_zone_left": (140, 170, 115),

    "exit_zone_right": (140, 170, 115),

    "confirmed_exit": (160, 195, 50),

    # Interface colors

    "background": (24, 21, 18),

    "panel": (37, 32, 28),

    "border": (65, 59, 53),

    "primary": (220, 185, 75),

    "white": (245, 245, 245),

    "black": (0, 0, 0),

    "muted": (180, 170, 160),

}


# ============================================================
# CREATE REQUIRED DIRECTORIES
# ============================================================

def ensure_directories():

    directories = [

        CONFIGS_DIR,

        ZONES_DIR,

        DATA_DIR,

        VIDEOS_DIR,

        TESTING_DIR,

        DEMO_DIR,

        MODELS_DIR,

        OUTPUTS_DIR,

        OUTPUT_VIDEOS_DIR,

        BASELINE_DIR,

        VISUALIZED_DIR,

        REPORTS_DIR,

        SCREENSHOTS_DIR,

        CACHE_DIR,

    ]

    for directory in directories:

        directory.mkdir(

            parents=True,

            exist_ok=True,

        )


# Compatibility alias.

create_directories = ensure_directories

ensure_directories()

# Report export configuration

SAVE_JSON_REPORT = True

SAVE_CSV_REPORT = True