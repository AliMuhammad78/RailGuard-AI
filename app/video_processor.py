"""
RailGuard AI - Video Processing Pipeline
Version: 1.1.0
Developer: Muhammad Ali

Responsibilities:
    - Load input video
    - Initialize computer vision modules
    - Process video frames
    - Detect and track objects
    - Analyze railway crossing occupancy
    - Evaluate potential risks
    - Render annotated video
    - Export video and event reports
    - Measure processing performance
"""

import os
import time
import shutil
import subprocess
import inspect

from pathlib import Path
from uuid import uuid4
from collections import Counter, defaultdict

import cv2
import numpy as np

from tqdm import tqdm

from app import config as cfg
from app import tracker as tracker_module

from app.detector import ObjectDetector
from app.zone_manager import ZoneManager
from app.train_monitor import TrainMonitor
from app.risk_engine import RiskEngine
from app.visualizer import VideoVisualizer
from app.event_logger import EventLogger


# ============================================================
# DEFAULT VIDEO
# ============================================================

DEFAULT_VIDEO = getattr(

    cfg,

    "DEFAULT_VIDEO",

    Path(cfg.TESTING_DIR) / "railway_01_clip.mp4",

)


# ============================================================
# VIDEO PROCESSOR
# ============================================================

class VideoProcessor:

    def __init__(
        self,
        video_path=DEFAULT_VIDEO,
        zone_config=None,
        max_frames=None,
        show_preview=False,
    ):

        self.video_path = self._resolve_video(
            video_path
        )

        self.zone_config = self._resolve_zone_config(
            zone_config
        )

        self.max_frames = (

            int(max_frames)

            if max_frames is not None

            else None

        )

        if (
            self.max_frames is not None
            and self.max_frames <= 0
        ):

            raise ValueError(
                "max_frames must be greater than zero."
            )

        self.show_preview = bool(show_preview)

        self.detector = None
        self.tracker = None
        self.zone_manager = None
        self.train_monitor = None
        self.risk_engine = None
        self.visualizer = None
        self.event_logger = None

        self.output_path = None

        self._reset_statistics()

    # ========================================================
    # RESET STATISTICS
    # ========================================================

    def _reset_statistics(self):

        self.processed_frames = 0

        self.total_detections = 0

        self.detections_by_class = Counter()

        self.frames_by_risk_level = Counter({

            "NORMAL": 0,

            "OCCUPIED": 0,

            "UNKNOWN": 0,

            "WARNING": 0,

            "CRITICAL": 0,

        })

        self.frames_by_train_state = Counter()

        self.stage_times = defaultdict(float)

        self.processing_time = 0.0
        self.encoding_time = 0.0
        self.initialization_time = 0.0

        self.stopped_early = False
        self.encoding_backend = None

    # ========================================================
    # RESOLVE INPUT VIDEO
    # ========================================================

    @staticmethod
    def _resolve_video(video_path):

        path = Path(video_path).expanduser()

        candidates = [

            path,

            Path(cfg.TESTING_DIR) / path.name,

            Path(cfg.DEMO_DIR) / path.name,

        ]

        for candidate in candidates:

            if candidate.is_file():

                return candidate.resolve()

        raise FileNotFoundError(

            f"Input video not found: {video_path}"

        )

    # ========================================================
    # RESOLVE ZONE CONFIGURATION
    # ========================================================

    def _resolve_zone_config(self, zone_config):

        if zone_config is not None:

            path = Path(zone_config).expanduser()

            candidates = [

                path,

                Path(cfg.ZONES_DIR) / path.name,

            ]

        else:

            candidates = [

                Path(cfg.ZONES_DIR)
                / f"{self.video_path.stem}.json"

            ]

        for candidate in candidates:

            if candidate.is_file():

                return candidate.resolve()

        raise FileNotFoundError(

            f"No zone configuration found for "
            f"{self.video_path.name}.\n"

            "Calibrate the video before processing."

        )

    # ========================================================
    # CREATE OUTPUT DIRECTORY
    # ========================================================

    def _prepare_output(self):

        output_directory = Path(
            cfg.VISUALIZED_DIR
        )

        output_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        version = str(
            cfg.PROJECT_VERSION
        ).split(".")

        version_tag = "v" + "_".join(
            version[:2]
        )

        suffix = f"_railguard_{version_tag}"

        if self.max_frames is not None:

            suffix += "_preview"

        self.output_path = (

            output_directory

            / f"{self.video_path.stem}{suffix}.mp4"

        )

        # Preserve existing processed videos.

        if self.output_path.exists():

            run_id = uuid4().hex[:8]

            self.output_path = (

                output_directory

                / (
                    f"{self.video_path.stem}"
                    f"{suffix}_{run_id}.mp4"
                )

            )

        temporary_path = (

            output_directory

            / f".railguard_raw_{uuid4().hex}.mp4"

        )

        return temporary_path

    # ========================================================
    # CREATE TRACKER
    # ========================================================

    def _create_tracker(self):

        # Find the tracking class using its public methods.
        # Supports the existing tracking module without
        # depending on a specific class name.

        candidates = []

        for _, cls in inspect.getmembers(
            tracker_module,
            inspect.isclass,
        ):

            if cls.__module__ != tracker_module.__name__:
                continue

            if all(

                callable(
                    getattr(cls, method, None)
                )

                for method in (
                    "update",
                    "get_statistics",
                    "get_track_history",
                )

            ):

                if cls not in candidates:

                    candidates.append(cls)

        if len(candidates) != 1:

            raise RuntimeError(

                "Could not uniquely identify the tracker "
                "class in app/tracker.py."

            )

        return candidates[0](self.detector)

    # ========================================================
    # INITIALIZE PROCESSING MODULES
    # ========================================================

    def _initialize_modules(self, first_frame):

        start_time = time.perf_counter()

        print("\nINITIALIZING MODULES")
        print("-" * 65)

        # Zone manager.

        self.zone_manager = ZoneManager(
            self.zone_config
        )

        validation = self.zone_manager.validate_frame(
            first_frame
        )

        if validation is False:

            raise ValueError(

                "Video dimensions do not match the "
                "calibrated zone configuration."

            )

        print("[OK] Zone Manager")

        # Pretrained YOLO detector.

        self.detector = ObjectDetector()

        print("[OK] Object Detector")

        # Object tracker.

        self.tracker = self._create_tracker()

        print("[OK] Object Tracker")

        # Train monitoring.

        self.train_monitor = TrainMonitor(
            self.zone_manager
        )

        print("[OK] Train Monitor")

        # Risk engine.

        self.risk_engine = RiskEngine()

        print("[OK] Risk Engine")

        # Visualizer.

        self.visualizer = VideoVisualizer(
            self.zone_manager
        )

        print("[OK] Video Visualizer")

        # Event logger.

        self.event_logger = EventLogger(
            self.video_path
        )

        print("[OK] Event Logger")

        self.initialization_time = (

            time.perf_counter() - start_time

        )

        print("-" * 65)

        print(

            f"Initialization time: "
            f"{self.initialization_time:.2f}s"

        )

    # ========================================================
    # CREATE STANDARD VIDEO WRITER
    # ========================================================

    def _create_writer(
        self,
        output_path,
        video_fps,
    ):

        codec = getattr(
            cfg,
            "VIDEO_CODEC",
            "mp4v",
        )

        fourcc = cv2.VideoWriter_fourcc(
            *codec
        )

        writer = cv2.VideoWriter(

            str(output_path),

            fourcc,

            video_fps,

            self.visualizer.output_size,

        )

        if not writer.isOpened():

            writer.release()

            raise RuntimeError(

                f"Could not initialize video writer: "
                f"{output_path}"

            )

        return writer

    # ========================================================
    # MEASURE MODULE PERFORMANCE
    # ========================================================

    def _timed_call(
        self,
        module_name,
        function,
        *args,
        **kwargs,
    ):

        start_time = time.perf_counter()

        result = function(
            *args,
            **kwargs,
        )

        self.stage_times[module_name] += (

            time.perf_counter() - start_time

        )

        return result

    # ========================================================
    # GET DETECTION CLASS NAME
    # ========================================================

    @staticmethod
    def _class_name(detection):

        if isinstance(detection, dict):

            return detection.get(
                "class_name",
                "unknown",
            )

        return getattr(

            detection,

            "class_name",

            "unknown",

        )

    # ========================================================
    # UPDATE STATISTICS
    # ========================================================

    def _update_statistics(
        self,
        detections,
        train_result,
        risk_result,
    ):

        self.total_detections += len(
            detections
        )

        for detection in detections:

            class_name = self._class_name(
                detection
            )

            self.detections_by_class[
                class_name
            ] += 1

        risk_level = risk_result.get(
            "level",
            "UNKNOWN",
        )

        self.frames_by_risk_level[
            risk_level
        ] += 1

        train_state = train_result.get(

            "state",

            "NO_TRAIN_DETECTED",

        )

        if hasattr(train_state, "value"):

            train_state = train_state.value

        self.frames_by_train_state[
            str(train_state)
        ] += 1

    # ========================================================
    # PROCESS SINGLE FRAME
    # ========================================================

    def _process_frame(
        self,
        frame,
        timestamp,
        writer,
        total_frames,
        start_time,
    ):

        frame_number = (
            self.processed_frames + 1
        )

        # ====================================================
        # STEP 1: OBJECT DETECTION AND TRACKING
        # ====================================================

        # Tracker performs YOLO inference internally.
        # Do not run detector.predict separately.

        detections = self._timed_call(

            "detection_and_tracking",

            self.tracker.update,

            frame,

            timestamp,

        )

        detections = list(detections)

        # ====================================================
        # STEP 2: ZONE MANAGEMENT
        # ====================================================

        zone_result = self._timed_call(

            "zone_management",

            self.zone_manager.update,

            detections,

            timestamp,

        )

        # ====================================================
        # STEP 3: TRAIN MONITORING
        # ====================================================

        train_result = self._timed_call(

            "train_monitoring",

            self.train_monitor.update,

            detections,

            timestamp,

        )

        # ====================================================
        # STEP 4: RISK EVALUATION
        # ====================================================

        risk_result = self._timed_call(

            "risk_engine",

            self.risk_engine.evaluate,

            zone_result,

            train_result,

            timestamp,

        )

        # ====================================================
        # STEP 5: PROCESSING FPS
        # ====================================================

        elapsed = (

            time.perf_counter() - start_time

        )

        processing_fps = (

            self.processed_frames / elapsed

            if elapsed > 0

            else 0.0

        )

        # ====================================================
        # STEP 6: VISUALIZATION
        # ====================================================

        visualized_frame = self._timed_call(

            "visualization",

            self.visualizer.render,

            frame,

            detections,

            self.tracker,

            zone_result,

            train_result,

            risk_result,

            processing_fps=processing_fps,

            frame_number=frame_number,

            total_frames=total_frames,

        )

        # Ensure output frames match the video writer.

        actual_size = (

            visualized_frame.shape[1],

            visualized_frame.shape[0],

        )

        if actual_size != self.visualizer.output_size:

            raise ValueError(

                f"Unexpected visualizer output size: "
                f"{actual_size}"

            )

        if visualized_frame.dtype != np.uint8:

            raise ValueError(

                "Visualizer must return a uint8 frame."

            )

        # ====================================================
        # STEP 7: EVENT LOGGING
        # ====================================================

        self._timed_call(

            "event_logging",

            self.event_logger.log_frame,

            frame_number,

            visualized_frame,

            zone_result,

            train_result,

            risk_result,

        )

        # ====================================================
        # STEP 8: WRITE VIDEO FRAME
        # ====================================================

        if writer is not None:

            self._timed_call(

                "video_writing",

                writer.write,

                visualized_frame,

            )

        # ====================================================
        # STEP 9: UPDATE STATISTICS
        # ====================================================

        self._update_statistics(

            detections,

            train_result,

            risk_result,

        )

        self.processed_frames += 1

        return visualized_frame, risk_result

    # ========================================================
    # DISPLAY PREVIEW
    # ========================================================

    def _display_preview(self, frame):

        if not self.show_preview:
            return True

        # Avoid opening an unavailable graphical window.

        if (
            os.name == "posix"
            and not os.environ.get("DISPLAY")
            and not os.environ.get("WAYLAND_DISPLAY")
        ):

            self.show_preview = False

            print(

                "\nPreview unavailable. "
                "Continuing offline processing."

            )

            return True

        try:

            cv2.imshow(
                "RailGuard AI - Processing Preview",
                frame,
            )

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):

                self.stopped_early = True

                return False

        except cv2.error:

            self.show_preview = False

            print(

                "\nOpenCV preview unavailable. "
                "Continuing offline processing."

            )

        return True

    # ========================================================
    # VERIFY EXPORTED VIDEO
    # ========================================================

    @staticmethod
    def _verify_video(video_path):

        if not Path(video_path).is_file():
            return False

        if Path(video_path).stat().st_size == 0:
            return False

        capture = cv2.VideoCapture(
            str(video_path)
        )

        try:

            if not capture.isOpened():
                return False

            success, frame = capture.read()

            return bool(

                success

                and frame is not None

                and frame.size > 0

            )

        finally:

            capture.release()

    # ========================================================
    # EXPORT H.264 VIDEO
    # ========================================================

    def _encode_video(
        self,
        temporary_path,
    ):

        start_time = time.perf_counter()

        print("\nEXPORTING OUTPUT VIDEO")
        print("-" * 65)

        if not self._verify_video(temporary_path):

            raise RuntimeError(

                "Temporary video could not be decoded."

            )

        ffmpeg = shutil.which("ffmpeg")

        encoded_path = (

            self.output_path.parent

            / f".railguard_encoded_{uuid4().hex}.mp4"

        )

        try:

            if ffmpeg is not None:

                command = [

                    ffmpeg,

                    "-hide_banner",

                    "-loglevel", "error",

                    "-y",

                    "-i", str(temporary_path),

                    "-c:v", "libx264",

                    "-preset",

                    str(
                        getattr(
                            cfg,
                            "FFMPEG_PRESET",
                            "fast",
                        )
                    ),

                    "-crf",

                    str(
                        getattr(
                            cfg,
                            "FFMPEG_CRF",
                            18,
                        )
                    ),

                    "-pix_fmt", "yuv420p",

                    "-movflags", "+faststart",

                    "-an",

                    str(encoded_path),

                ]

                print("Encoding video using FFmpeg H.264...")

                try:

                    result = subprocess.run(

                        command,

                        capture_output=True,

                        text=True,

                        check=False,

                    )

                    if (

                        result.returncode == 0

                        and self._verify_video(encoded_path)

                    ):

                        os.replace(

                            encoded_path,

                            self.output_path,

                        )

                        self.encoding_backend = "H.264"

                    else:

                        print(

                            "[WARNING] H.264 encoding "
                            "could not be completed."

                        )

                        if result.stderr:

                            print(
                                result.stderr.strip()[-500:]
                            )

                except OSError as error:

                    print(

                        f"[WARNING] FFmpeg error: "
                        f"{error}"

                    )

            # Fallback to the original OpenCV video.

            if self.encoding_backend is None:

                print(

                    "Using verified OpenCV MP4 output."

                )

                os.replace(

                    temporary_path,

                    self.output_path,

                )

                self.encoding_backend = getattr(

                    cfg,

                    "VIDEO_CODEC",

                    "mp4v",

                )

            if not self._verify_video(self.output_path):

                raise RuntimeError(

                    "Final output video failed "
                    "playback verification."

                )

            print(

                f"[OK] Video exported using "
                f"{self.encoding_backend}"

            )

        finally:

            encoded_path.unlink(
                missing_ok=True
            )

        self.encoding_time = (

            time.perf_counter() - start_time

        )

        return self.output_path

    # ========================================================
    # BUILD PROCESSING SUMMARY
    # ========================================================

    def _build_summary(
        self,
        video_fps,
        input_width,
        input_height,
        source_frames,
        target_frames,
    ):

        tracking_statistics = (

            self.tracker.get_statistics()

        )

        risk_statistics = (

            self.risk_engine.get_statistics()

        )

        if hasattr(
            self.tracker,
            "get_filter_statistics",
        ):

            filter_statistics = (

                self.tracker.get_filter_statistics()

            )

        else:

            filter_statistics = {}

        processing_fps = (

            self.processed_frames
            / self.processing_time

            if self.processing_time > 0

            else 0.0

        )

        module_performance = {}

        for module_name, duration in (
            self.stage_times.items()
        ):

            module_performance[module_name] = {

                "total_seconds": round(
                    duration,
                    3,
                ),

                "milliseconds_per_frame": round(

                    (
                        duration
                        / self.processed_frames
                    ) * 1000

                    if self.processed_frames > 0

                    else 0.0,

                    3,

                ),

            }

        output_width, output_height = (

            self.visualizer.output_size

        )

        summary = {

            "project": cfg.PROJECT_NAME,

            "version": cfg.PROJECT_VERSION,

            "video": self.video_path.name,

            "model": str(cfg.MODEL_NAME),

            "device": str(cfg.DEVICE),

            "image_size": cfg.IMAGE_SIZE,

            "input_resolution": (

                f"{input_width}x{input_height}"

            ),

            "output_resolution": (

                f"{output_width}x{output_height}"

            ),

            "video_fps": round(video_fps, 2),

            "source_frames": source_frames,

            "target_frames": target_frames,

            "processed_frames": self.processed_frames,

            "video_duration": round(

                self.processed_frames / video_fps,

                3,

            ),

            "initialization_time": round(

                self.initialization_time,

                3,

            ),

            "processing_time": round(

                self.processing_time,

                3,

            ),

            "processing_fps": round(

                processing_fps,

                3,

            ),

            "encoding_time": round(

                self.encoding_time,

                3,

            ),

            "encoding_backend": self.encoding_backend,

            "total_detections": self.total_detections,

            "detections_by_class": dict(

                self.detections_by_class

            ),

            "unique_tracks": tracking_statistics.get(

                "unique_objects",

                {},

            ),

            "total_tracks": tracking_statistics.get(

                "total_tracks",

                0,

            ),

            "frames_by_risk_level": dict(

                self.frames_by_risk_level

            ),

            "frames_by_train_state": dict(

                self.frames_by_train_state

            ),

            "warnings": risk_statistics.get(

                "warning_count",

                0,

            ),

            "critical_alerts": risk_statistics.get(

                "critical_count",

                0,

            ),

            "risk_state_changes": risk_statistics.get(

                "total_state_changes",

                0,

            ),

            "filter_statistics": filter_statistics,

            "tracking_statistics": tracking_statistics,

            "module_performance": module_performance,

            "zone_config": str(self.zone_config),

            "stopped_early": self.stopped_early,

            "preview_run": (

                self.max_frames is not None

            ),

            "output_video": (

                str(self.output_path)

                if self.output_path is not None

                else None

            ),

            "reports": {},

        }

        return summary

    # ========================================================
    # PRINT FINAL SUMMARY
    # ========================================================

    def _print_summary(self, summary):

        print("\n" + "=" * 65)

        print(
            "RAILGUARD AI - PROCESSING COMPLETED"
        )

        print("=" * 65)

        print(

            f"Video              : "
            f"{summary['video']}"

        )

        print(

            f"Processed Frames   : "
            f"{summary['processed_frames']}"

        )

        print(

            f"Processing Time    : "
            f"{summary['processing_time']:.2f}s"

        )

        print(

            f"Processing FPS     : "
            f"{summary['processing_fps']:.2f}"

        )

        print(

            f"Encoding Time      : "
            f"{summary['encoding_time']:.2f}s"

        )

        print(

            f"Total Detections   : "
            f"{summary['total_detections']}"

        )

        print(

            f"Warning Events     : "
            f"{summary['warnings']}"

        )

        print(

            f"Critical Events    : "
            f"{summary['critical_alerts']}"

        )

        # Detection statistics.

        print("\nDETECTION STATISTICS")
        print("-" * 65)

        for class_name, count in sorted(

            summary["detections_by_class"].items()

        ):

            print(
                f"{class_name:<24}: {count}"
            )

        # Unique tracked objects.

        print("\nUNIQUE TRACKS")
        print("-" * 65)

        print(summary["unique_tracks"])

        # Risk statistics.

        print("\nRISK DISTRIBUTION")
        print("-" * 65)

        for level, count in (

            summary["frames_by_risk_level"].items()

        ):

            percentage = (

                100.0 * count
                / self.processed_frames

                if self.processed_frames > 0

                else 0.0

            )

            print(

                f"{level:<15}: "

                f"{count:>5} frames "

                f"({percentage:.1f}%)"

            )

        # Train state statistics.

        print("\nTRAIN STATE DISTRIBUTION")
        print("-" * 65)

        for state, count in (

            summary["frames_by_train_state"].items()

        ):

            print(
                f"{state:<30}: {count}"
            )

        # Detection filtering.

        print("\nDETECTION FILTER STATISTICS")
        print("-" * 65)

        for key, value in (

            summary["filter_statistics"].items()

        ):

            print(
                f"{key}: {value}"
            )

        # Performance analysis.

        print("\nMODULE PERFORMANCE")
        print("-" * 65)

        for module_name, performance in (

            summary["module_performance"].items()

        ):

            milliseconds = performance[
                "milliseconds_per_frame"
            ]

            print(

                f"{module_name:<25}: "

                f"{milliseconds:>8.2f} ms/frame"

            )

        # Output files.

        print("\nOUTPUT FILES")
        print("-" * 65)

        print(

            f"Video: {summary['output_video']}"

        )

        reports = summary["reports"]

        if isinstance(reports, dict):

            for name, path in reports.items():

                print(f"{name}: {path}")

        elif reports:

            print(reports)

        print("=" * 65)

    # ========================================================
    # MAIN VIDEO PROCESSING
    # ========================================================

    def process(self):

        self._reset_statistics()

        capture = cv2.VideoCapture(

            str(self.video_path)

        )

        writer = None
        temporary_path = None

        save_video = bool(

            getattr(

                cfg,

                "SAVE_OUTPUT_VIDEO",

                getattr(cfg, "SAVE_VIDEO", True),

            )

        )

        try:

            if not capture.isOpened():

                raise RuntimeError(

                    f"Could not open video: "
                    f"{self.video_path}"

                )

            # =================================================
            # READ SOURCE VIDEO INFORMATION
            # =================================================

            video_fps = float(

                capture.get(
                    cv2.CAP_PROP_FPS
                )

            )

            if (

                not np.isfinite(video_fps)

                or video_fps <= 0

            ):

                raise ValueError(

                    "Could not determine a valid "
                    "source video FPS."

                )

            reported_frames = capture.get(

                cv2.CAP_PROP_FRAME_COUNT

            )

            source_frames = (

                max(0, int(reported_frames))

                if np.isfinite(reported_frames)

                else 0

            )

            if self.max_frames is not None:

                target_frames = (

                    min(
                        self.max_frames,
                        source_frames,
                    )

                    if source_frames > 0

                    else self.max_frames

                )

            else:

                target_frames = source_frames

            # Read first frame before loading the model.

            success, frame = capture.read()

            if not success or frame is None:

                raise RuntimeError(

                    "Input video contains no readable frames."

                )

            input_height, input_width = frame.shape[:2]

            print("\n" + "=" * 65)

            print("RAILGUARD AI - VIDEO PROCESSING")

            print("=" * 65)

            print(

                f"Version    : {cfg.PROJECT_VERSION}"

            )

            print(

                f"Video      : {self.video_path.name}"

            )

            print(

                f"Resolution : "
                f"{input_width} x {input_height}"

            )

            print(

                f"FPS        : {video_fps:.2f}"

            )

            print(

                f"Frames     : {source_frames}"

            )

            print(

                f"Target     : "
                f"{target_frames or 'Until end of video'}"

            )

            print(

                f"Model      : {cfg.MODEL_NAME}"

            )

            print(

                f"Device     : {cfg.DEVICE}"

            )

            # =================================================
            # INITIALIZE MODULES
            # =================================================

            self._initialize_modules(frame)

            if save_video:

                temporary_path = self._prepare_output()

                writer = self._create_writer(

                    temporary_path,

                    video_fps,

                )

            else:

                self.output_path = None

            # =================================================
            # PROCESS VIDEO FRAMES
            # =================================================

            print("\nStarting video processing...\n")

            start_time = time.perf_counter()

            try:

                with tqdm(

                    total=target_frames or None,

                    desc="Processing",

                    unit="frame",

                    dynamic_ncols=True,

                ) as progress:

                    while success and frame is not None:

                        if (

                            self.max_frames is not None

                            and self.processed_frames
                            >= self.max_frames

                        ):

                            break

                        # Use video time rather than
                        # processing wall-clock time.

                        timestamp = (

                            self.processed_frames
                            / video_fps

                        )

                        visualized_frame, risk_result = (

                            self._process_frame(

                                frame,

                                timestamp,

                                writer,

                                target_frames,

                                start_time,

                            )

                        )

                        progress.update(1)

                        progress.set_postfix_str(

                            risk_result.get(
                                "level",
                                "UNKNOWN",
                            ),

                            refresh=False,

                        )

                        if not self._display_preview(

                            visualized_frame

                        ):

                            break

                        if (

                            self.max_frames is not None

                            and self.processed_frames
                            >= self.max_frames

                        ):

                            break

                        decode_start = (
                            time.perf_counter()
                        )

                        success, frame = capture.read()

                        self.stage_times[
                            "video_decoding"
                        ] += (

                            time.perf_counter()
                            - decode_start

                        )

            except KeyboardInterrupt:

                self.stopped_early = True

                print(

                    "\nProcessing interrupted. "
                    "Finalizing completed frames..."

                )

            finally:

                self.processing_time = (

                    time.perf_counter() - start_time

                )

                if writer is not None:

                    writer.release()

                    writer = None

                capture.release()

                try:

                    cv2.destroyAllWindows()

                except cv2.error:

                    pass

            if self.processed_frames == 0:

                raise RuntimeError(

                    "No video frames were processed."

                )

            if (

                target_frames > 0

                and self.processed_frames < target_frames

            ):

                self.stopped_early = True

            # =================================================
            # FINAL VIDEO ENCODING
            # =================================================

            if save_video and temporary_path:

                self._encode_video(
                    temporary_path
                )

            # =================================================
            # CREATE FINAL SUMMARY
            # =================================================

            summary = self._build_summary(

                video_fps,

                input_width,

                input_height,

                source_frames,

                target_frames,

            )

            # =================================================
            # SAVE EVENT REPORTS
            # =================================================

            if getattr(
                cfg,
                "SAVE_REPORTS",
                True,
            ):

                print("\nSaving event reports...")

                tracks = self.tracker.export_tracks()

                reports = self.event_logger.save_reports(

                    summary,

                    tracks,

                )

                summary["reports"] = reports or {}

            # =================================================
            # PRINT FINAL RESULTS
            # =================================================

            self._print_summary(summary)

            return summary

        finally:

            capture.release()

            if writer is not None:

                writer.release()

            if temporary_path is not None:

                temporary_path.unlink(

                    missing_ok=True

                )