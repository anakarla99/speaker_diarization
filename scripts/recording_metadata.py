"""Were some modules recorded on different equipment? Technical metadata only.

    python scripts/recording_metadata.py <recordings folder> <out.csv> [data_health.csv]

Reads every <module>/*.mp4 with ffprobe and writes one row per module: the
container, codec and stream settings of its files, how many distinct values
each takes, and the median audio level from data_health.csv if given.

Only technical fields are read. Titles, comments and other free-text tags
are never read, as they could hold a name. Nothing here touches the audio.
"""

from __future__ import annotations

import csv
import json
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

FIELDS = {  # column -> (section, key)
    "container": ("format", "major_brand"),
    "audio_codec": ("audio", "codec_name"),
    "audio_profile": ("audio", "profile"),
    "audio_sample_rate": ("audio", "sample_rate"),
    "audio_channels": ("audio", "channels"),
    "video_codec": ("video", "codec_name"),
    "video_profile": ("video", "profile"),
    "video_fps": ("video", "r_frame_rate"),
    "video_encoder_tag": ("video_tags", "encoder"),
}


def probe(path: Path) -> dict[str, object]:
    out = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format",
                          "-show_streams", str(path)], capture_output=True, text=True, check=True)
    doc = json.loads(out.stdout)
    streams = doc.get("streams", [])
    audio = next((s for s in streams if s.get("codec_type") == "audio"), {})
    video = next((s for s in streams if s.get("codec_type") == "video"), {})
    sections = {"format": doc.get("format", {}).get("tags", {}), "audio": audio, "video": video,
                "video_tags": video.get("tags", {})}
    row = {col: str(sections[sec].get(key, "")) for col, (sec, key) in FIELDS.items()}
    row["audio_kbps"] = int(audio.get("bit_rate", 0) or 0) / 1000
    row["video_size"] = f"{video.get('width', '')}x{video.get('height', '')}"
    return row


def main(root: Path, out_csv: Path, health_csv: Path | None) -> None:
    levels: dict[str, list[float]] = defaultdict(list)
    if health_csv:
        with health_csv.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                levels[r["file"].split("/")[0]].append(float(r["mean_db_best_of_3_slices"]))
    by_module: dict[str, list[dict[str, object]]] = defaultdict(list)
    for path in sorted(root.glob("*/*.mp4")):
        by_module[path.parent.name].append(probe(path))
    rows = []
    for module, files in sorted(by_module.items()):
        row: dict[str, object] = {"module": module, "n_files": len(files)}
        for col in FIELDS:
            row[col] = "|".join(sorted({str(f[col]) for f in files}))
        row["audio_kbps_median"] = round(statistics.median(f["audio_kbps"] for f in files), 1)
        row["n_video_sizes"] = len({f["video_size"] for f in files})  # screen shares vary
        row["mean_db_median"] = round(statistics.median(levels[module]), 1) if levels[module] else ""  # dead files included
        rows.append(row)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{sum(r['n_files'] for r in rows)} files in {len(rows)} modules -> {out_csv}")


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        sys.exit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]) if len(sys.argv) == 4 else None)
