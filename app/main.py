import argparse
import sys
import traceback

from pathlib import Path

from app.video_processor import VideoProcessor

from app.config import (
    PROJECT_NAME,
    PROJECT_VERSION,
    DEVELOPER,
    DEFAULT_VIDEO,
    TESTING_DIR,
    DEMO_DIR,
    ZONES_DIR,
    DEVICE,
    MODEL_NAME,
)


# =====================================================
# APPLICATION BANNER
# =====================================================

def print_banner():

    print("\n" + "=" * 65)
    print("                    RAILGUARD AI")
    print("           Railway Crossing Intelligence System")
    print("=" * 65)

    print(f"Version   : {PROJECT_VERSION}")
    print(f"Developer : {DEVELOPER}")
    print(f"Model     : {MODEL_NAME}")
    print(f"Device    : {DEVICE}")

    print("=" * 65)


# =====================================================
# FIND VIDEO FILE
# =====================================================

def resolve_video(video_name: str) -> Path:

    video_path = Path(video_name).expanduser()

    # Direct or absolute path
    if video_path.is_file():

        return video_path.resolve()

    # Search testing and demo directories
    for directory in [TESTING_DIR, DEMO_DIR]:

        candidate = directory / video_path.name

        if candidate.is_file():

            return candidate.resolve()

    raise FileNotFoundError(
        f"Video not found: {video_name}"
    )


# =====================================================
# LIST AVAILABLE VIDEOS
# =====================================================

def list_videos():

    supported_extensions = {
        ".mp4",
        ".avi",
        ".mov",
        ".mkv",
        ".webm",
    }

    print("\nAVAILABLE VIDEOS")
    print("=" * 65)

    for directory in [TESTING_DIR, DEMO_DIR]:

        print(
            f"\nDirectory: {directory.name.upper()}"
        )

        videos = sorted([
            path
            for path in directory.iterdir()
            if path.is_file()
            and path.suffix.lower()
            in supported_extensions
        ])

        if not videos:

            print("  No videos found.")

            continue

        for index, video in enumerate(
            videos,
            start=1,
        ):

            size_mb = (
                video.stat().st_size / (1024 ** 2)
            )

            zone_path = (
                ZONES_DIR / f"{video.stem}.json"
            )

            status = (
                "READY"
                if zone_path.exists()
                else "CALIBRATION REQUIRED"
            )

            print(
                f"  {index}. {video.name}"
                f" | {size_mb:.2f} MB"
                f" | {status}"
            )

    print("\n" + "=" * 65)


# =====================================================
# VALIDATE POSITIVE INTEGER
# =====================================================

def positive_integer(value):

    try:

        number = int(value)

    except ValueError:

        raise argparse.ArgumentTypeError(
            "Value must be an integer."
        )

    if number <= 0:

        raise argparse.ArgumentTypeError(
            "Value must be greater than zero."
        )

    return number


# =====================================================
# COMMAND LINE ARGUMENTS
# =====================================================

def parse_arguments():

    parser = argparse.ArgumentParser(
        description=(
            "RailGuard AI - "
            "Intelligent Railway Crossing Monitoring"
        ),

        formatter_class=(
            argparse.ArgumentDefaultsHelpFormatter
        ),
    )

    parser.add_argument(
        "--video",

        type=str,

        default=str(DEFAULT_VIDEO),

        help="Video filename or full video path.",
    )

    parser.add_argument(
        "--zone-config",

        type=Path,

        default=None,

        help="Custom zone configuration JSON file.",
    )

    parser.add_argument(
        "--max-frames",

        type=positive_integer,

        default=None,

        help="Process only a limited number of frames.",
    )

    parser.add_argument(
        "--preview",

        action="store_true",

        help="Display annotated video during processing.",
    )

    parser.add_argument(
        "--list-videos",

        action="store_true",

        help="List all available input videos.",
    )

    return parser.parse_args()


# =====================================================
# MAIN APPLICATION
# =====================================================

def main():

    args = parse_arguments()

    print_banner()

    try:

        # List available videos
        if args.list_videos:

            list_videos()

            return 0

        # Locate input video
        video_path = resolve_video(
            args.video
        )

        # Resolve zone configuration
        zone_config = (
            args.zone_config

            if args.zone_config is not None

            else ZONES_DIR / f"{video_path.stem}.json"
        )

        if not zone_config.is_file():

            raise FileNotFoundError(
                f"Zone configuration not found: "
                f"{zone_config}\n"
                "Calibrate the selected video first."
            )

        print("\nPROCESSING CONFIGURATION")
        print("-" * 65)

        print(f"Input Video   : {video_path.name}")
        print(f"Zone Config   : {zone_config.name}")

        print(
            f"Maximum Frames: "
            f"{args.max_frames or 'ALL'}"
        )

        print(
            f"Live Preview  : "
            f"{'Enabled' if args.preview else 'Disabled'}"
        )

        print("-" * 65)

        # Initialize complete processing pipeline
        processor = VideoProcessor(
            video_path=video_path,

            zone_config=zone_config,

            max_frames=args.max_frames,

            show_preview=args.preview,
        )

        # Run RailGuard AI
        result = processor.process()

        print("\nOUTPUT LOCATIONS")
        print("-" * 65)

        if result.get("output_video"):

            print(
                f"Video       : "
                f"{result['output_video']}"
            )

        reports = result.get("reports", {})

        for name, path in reports.items():

            print(f"{name.upper():<12}: {path}")

        print("-" * 65)

        if result.get("stopped_early"):

            print(
                "\nProcessing stopped early. "
                "Partial results saved."
            )

        else:

            print(
                f"\n{PROJECT_NAME} finished successfully!"
            )

        return 0

    except KeyboardInterrupt:

        print("\nProcessing interrupted by user.")

        return 130

    except Exception as error:

        print("\n" + "=" * 65)
        print("RAILGUARD AI - ERROR")
        print("=" * 65)

        print(f"Error: {error}")

        traceback.print_exc()

        return 1


# =====================================================
# ENTRY POINT
# =====================================================

if __name__ == "__main__":

    sys.exit(main())