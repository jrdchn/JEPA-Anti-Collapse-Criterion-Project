"""Export spatially averaged active-matter encoder features for evaluate.py."""

import argparse
from tempfile import NamedTemporaryFile
from pathlib import Path

import h5py
import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from physics_jepa.data import WellDatasetForJEPA
from physics_jepa.utils.model_utils import ConvEncoder


@torch.inference_mode()
def export_split(encoder, cfg, data_dir, split, output, device, batch_size, checkpoint, num_workers=0):
    size = cfg.dataset.resolution
    resolution = (size, size) if isinstance(size, int) else tuple(size)
    dataset = WellDatasetForJEPA(
        data_dir=data_dir,
        num_frames=cfg.dataset.num_frames,
        split=split,
        resolution=resolution,
        stride=cfg.dataset.get("offset"),
        noise_std=0.0,
        # Use the same input standardization the encoder was trained with, if any.
        channel_stats=cfg.dataset.get("channel_stats"),
    )

    # Use explicit names so evaluate.py always gets alpha, then zeta.
    for filename in dataset.physical_params_idx:
        with h5py.File(dataset.data_dir / filename, "r") as handle:
            scalars = handle["scalars"]
            dataset.physical_params_idx[filename] = [
                np.asarray(scalars[name][()]).item() for name in ("alpha", "zeta")
            ]

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    embeddings = None
    labels = np.empty((len(dataset), 2), dtype=np.float32)
    offset = 0
    for index, batch in enumerate(loader, start=1):
        features = encoder(batch["context"].to(device=device, dtype=torch.float32))
        # Average over spatial positions before transferring features to CPU.
        pooled = features.flatten(2).mean(dim=2).cpu().numpy()
        if embeddings is None:
            embeddings = np.empty((len(dataset), pooled.shape[1]), dtype=pooled.dtype)
        end = offset + len(pooled)
        embeddings[offset:end] = pooled
        labels[offset:end] = batch["physical_params"].numpy()
        offset = end
        if index % 100 == 0 or index == len(loader):
            print(f"{split}: {index}/{len(loader)} batches", flush=True)

    if embeddings is None or offset != len(dataset):
        raise ValueError(f"Incomplete or empty {split} export: {offset} clips.")
    # The loader's index stores (file, simulation within file, starting frame).
    clip_ids = np.asarray(dataset.index, dtype=str)
    with NamedTemporaryFile(dir=output.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            np.savez(
                handle,
                embeddings=embeddings,
                readout="pooled",
                labels=labels,
                label_names=np.array(["alpha", "zeta"]),
                clip_ids=clip_ids,
                clip_id_fields=np.array(["file", "simulation", "start_frame"]),
                split=dataset.split,
                checkpoint=str(checkpoint.resolve()),
                config_yaml=OmegaConf.to_yaml(cfg),
            )
            handle.close()
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)
    print(f"Saved {len(dataset)} examples to {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--data-dir", required=True, type=Path, help="Path to active_matter")
    parser.add_argument("--output-prefix", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader worker processes")
    parser.add_argument("--splits", nargs="+", choices=("train", "val", "test"), default=["train", "val"],
                        help="Splits to export (default: train val). Export test only for final models.")
    args = parser.parse_args()

    cfg = OmegaConf.load(args.checkpoint.with_name("config.yaml"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Extracting on {device}", flush=True)
    encoder = ConvEncoder(
        in_chans=cfg.dataset.num_chans,
        dims=list(cfg.model.dims),
        num_res_blocks=list(cfg.model.num_res_blocks),
        num_frames=cfg.dataset.num_frames,
    )
    weights = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    encoder.load_state_dict({name.removeprefix("module."): value for name, value in weights.items()})
    encoder.requires_grad_(False).eval().to(device)

    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    for split in args.splits:
        output = args.output_prefix.with_name(f"{args.output_prefix.name}_{split}.npz")
        export_split(encoder, cfg, args.data_dir, split, output, device, args.batch_size, args.checkpoint,
                     num_workers=args.num_workers)


if __name__ == "__main__":
    main()
