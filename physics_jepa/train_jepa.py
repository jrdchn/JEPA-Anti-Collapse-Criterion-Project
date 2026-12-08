import argparse
from pathlib import Path
from omegaconf import OmegaConf

from .train import Trainer
from .utils.hydra import compose

#added
import numpy as np
import random
import torch

class JepaTrainer(Trainer):
    def __init__(self, cfg):
        super().__init__(cfg)

    def pred_fn(self, batch, model_components, loss_fn):
        encoder, predictor = model_components
        ctx_embed = encoder(batch['context'])
        if getattr(self, "target_encoder", None) is not None:
            # EMA target encoder (train.ema_target): targets carry no gradient.
            with torch.no_grad():
                tgt_embed = self.target_encoder(batch['target'])
        else:
            tgt_embed = encoder(batch['target'])
        pred = predictor(ctx_embed)
        
        extra = {}
        if getattr(self, "loss_uses_context", False):
            # train.clip_terms_on_context: clip-level terms act on the online encoder's own output.
            extra["context"] = ctx_embed if len(ctx_embed.shape) == 5 else ctx_embed.unsqueeze(2)

        # Compute loss on projected embeddings
        if len(pred.shape) < 5:
            loss_dict = loss_fn(pred.unsqueeze(2), tgt_embed.unsqueeze(2), **extra)
        else:
            loss_dict = loss_fn(pred, tgt_embed, **extra)

        return pred, loss_dict

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=str, default=f"{Path(__file__).parent.parent}/configs/train_grayscott.yml")
    parser.add_argument("overrides", nargs="*")
    parser.add_argument("--encoder_path", type=str, default=None)
    parser.add_argument("--predictor_path", type=str, default=None)
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    cfg = compose(args.config, args.overrides)
    OmegaConf.set_struct(cfg, False)
    cfg.dry_run = args.dry_run
    # cfg.train.encoder_path = args.encoder_path
    # cfg.train.predictor_path = args.predictor_path
    
    cfg.model.objective = "jepa"

    #random seeding for reproducibility (override with ++seed=N; defaults to 42)
    cfg.seed = int(cfg.get("seed", 42))
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)

    print(OmegaConf.to_yaml(cfg, resolve=True))

    trainer = JepaTrainer(cfg)
    trainer.train()