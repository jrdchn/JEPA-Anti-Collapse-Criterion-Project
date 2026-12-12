"""Combine extract_embeddings.py outputs (<prefix>_train/val/test.npz) into the single .npz score.py reads.

Usage: python make_score_npz.py <prefix> <out.npz> [--num-frames 4]
"""

import argparse

import numpy as np


def ids_of(clip_ids):
    """extract_embeddings.py saves dataset.index (file, object, t0) as an N x 3 string array."""
    clip_ids = np.asarray(clip_ids).astype(str)
    if clip_ids.ndim == 2 and clip_ids.shape[1] == 3:
        return np.array([f"{f}:{int(o)}:{int(t)}" for f, o, t in clip_ids])
    if clip_ids.ndim == 1:  # already "file:object:t0"
        return clip_ids
    raise ValueError(f"unexpected clip_ids shape {clip_ids.shape}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("prefix")
    ap.add_argument("out")
    ap.add_argument("--num-frames", type=int, default=4)
    args = ap.parse_args()

    out = {"num_frames": np.int64(args.num_frames)}
    for split in ("train", "val", "test"):
        d = np.load(f"{args.prefix}_{split}.npz")
        X = d["embeddings"].astype(np.float32)
        y = d["labels"].astype(np.float64)
        ids = ids_of(d["clip_ids"])
        if not (len(X) == len(y) == len(ids)):
            raise ValueError(f"{split}: {len(X)} embeddings, {len(y)} labels, {len(ids)} ids")
        out[f"X_{split}"], out[f"y_{split}"], out[f"ids_{split}"] = X, y, ids
        print(f"{split}: {X.shape}")
    np.savez(args.out, **out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
