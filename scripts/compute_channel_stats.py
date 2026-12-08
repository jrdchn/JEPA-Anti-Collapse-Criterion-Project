"""Compute per-channel mean and standard deviation of active_matter from the training split.

The output JSON is what `dataset.channel_stats` points to. Only the training split is read,
so the statistics carry no information from validation or test data. Values are computed at
the native 256x256 resolution over every trajectory, frame and pixel; channels follow the
order WellDatasetForJEPA uses (t0_fields, then t1_fields, then t2_fields, components flattened).

Usage:
    python scripts/compute_channel_stats.py --data-dir /path/to/active_matter \
        --output configs/dataset/active_matter_channel_stats.json
"""

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from physics_jepa.data import WellDatasetForJEPA  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", required=True, type=Path, help="Path to active_matter")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    # Reuse the loader's field schema so the channel order matches training exactly.
    schema = WellDatasetForJEPA(data_dir=args.data_dir, num_frames=1, split="train")
    names, sums, squares, count = [], [], [], 0
    for field, size, shape in zip(schema._field_paths, schema._d_sizes, schema._comp_shapes):
        suffixes = [""] if not shape else ["_" + "".join(map(str, idx)) for idx in np.ndindex(*shape)]
        names += [field.split("/")[-1] + s for s in suffixes]
    sums = np.zeros(len(names))
    squares = np.zeros(len(names))

    files = sorted(schema.data_dir.glob("*.hdf5"))
    for number, path in enumerate(files, start=1):
        with h5py.File(path, "r") as handle:
            channel = 0
            file_count = None
            for field, size in zip(schema._field_paths, schema._d_sizes):
                data = handle[field]
                for obj in range(data.shape[0]):
                    values = data[obj].reshape(-1, int(size)).astype(np.float64)
                    sums[channel:channel + size] += values.sum(axis=0)
                    squares[channel:channel + size] += np.square(values).sum(axis=0)
                    if channel == 0:
                        file_count = (file_count or 0) + values.shape[0]
                channel += int(size)
            count += file_count
        print(f"{number}/{len(files)} {path.name}", flush=True)

    mean = sums / count
    std = np.sqrt(np.maximum(squares / count - mean**2, 0.0))
    result = {
        "split": "train",
        "resolution": "native",
        "values_per_channel": int(count),
        "channels": names,
        "mean": mean.tolist(),
        "std": std.tolist(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for name, m, s in zip(names, mean, std):
        print(f"{name:<16} mean {m: .5f}  std {s:.5f}")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
