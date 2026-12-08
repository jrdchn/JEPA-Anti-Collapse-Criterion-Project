"""Read per-term loss histories from the offline wandb files (read-only) and print them per run.

The .wandb file is a LevelDB-style log: 7-byte file header, then 32 KiB blocks of records with a
7-byte header (crc32 4 bytes, length 2 bytes, type 1 byte: 1 full, 2 first, 3 middle, 4 last).
"""
import json
import struct
import sys
from collections import defaultdict
from pathlib import Path

from wandb.proto import wandb_internal_pb2

BLOCK, HEADER = 32768, 7
root = Path(sys.argv[1])
only = sys.argv[2:]


def records(path):
    data = path.read_bytes()
    pos, parts = HEADER, []
    while pos + HEADER <= len(data):
        left = BLOCK - pos % BLOCK
        if left < HEADER:
            pos += left
            continue
        _, length, kind = struct.unpack("<IHB", data[pos:pos + HEADER])
        if kind == 0 and length == 0:
            pos += left
            continue
        payload = data[pos + HEADER:pos + HEADER + length]
        pos += HEADER + length
        if kind == 1:
            parts = [payload]
        elif kind == 2:
            parts = [payload]
            continue
        elif kind == 3:
            parts.append(payload)
            continue
        elif kind == 4:
            parts.append(payload)
        else:
            return
        record = wandb_internal_pb2.Record()
        try:
            record.ParseFromString(b"".join(parts))
        except Exception:
            continue
        yield record


def item_key(item):
    return item.key or "/".join(item.nested_key)


def run_name_from(update):
    for item in update:
        if item_key(item) == "train":
            return json.loads(item.value_json).get("run_name")
    return None


for run_dir in sorted(root.glob("offline-run-*")):
    files = list(run_dir.glob("run-*.wandb"))
    if not files:
        continue
    name, history = None, defaultdict(list)
    for record in records(files[0]):
        kind = record.WhichOneof("record_type")
        if kind == "run":
            name = run_name_from(record.run.config.update) or name or record.run.display_name
        elif kind == "config":
            name = run_name_from(record.config.update) or name
        elif kind == "history":
            for item in record.history.item:
                key = item_key(item)
                if key.startswith("_"):
                    continue
                try:
                    history[key].append(float(json.loads(item.value_json)))
                except (TypeError, ValueError):
                    pass
    if only and not any(o in str(name) for o in only):
        continue
    print(f"=== {name}  [{run_dir.name}]")
    for key in sorted(history):
        values = history[key]
        if key.startswith("val/"):
            print(f"  {key:28s} " + " ".join(f"{v:.4g}" for v in values))
        elif key.startswith("train/") and "mins_per" not in key:
            n = len(values)
            picks = [values[0], values[n // 4], values[n // 2], values[3 * n // 4], values[-1]]
            print(f"  {key:28s} n={n:4d} first/25%/50%/75%/last: " + " ".join(f"{v:.4g}" for v in picks))
