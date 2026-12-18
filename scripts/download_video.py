from pathlib import Path
import yt_dlp

ROOT = Path(__file__).resolve().parents[1]
VIDEO_DIR = ROOT / "data" / "videos" / "testing"

VIDEO_DIR.mkdir(parents=True, exist_ok=True)

URL = "https://youtu.be/1KT02mXSmgI"

options = {
    "format": (
        "bestvideo[height<=1080][ext=mp4]"
        "+bestaudio[ext=m4a]"
        "/best[height<=1080][ext=mp4]"
    ),
    "outtmpl": str(VIDEO_DIR / "railway_01.%(ext)s"),
    "merge_output_format": "mp4",
    "noplaylist": True,
    "overwrites": False,
}

print("=" * 55)
print("RAILGUARD AI - VIDEO DOWNLOADER")
print("=" * 55)

with yt_dlp.YoutubeDL(options) as ydl:
    ydl.download([URL])

print("\nDownload completed!")
print(f"Saved to: {VIDEO_DIR}")