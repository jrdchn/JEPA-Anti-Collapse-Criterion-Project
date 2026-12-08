"""Time the repo's training DataLoader on this machine. Usage: python loader_speed.py <repo> <workers...>"""
import sys, time, os
sys.path.insert(0, sys.argv[1])
os.environ.setdefault("THE_WELL_DATA_DIR", "C:/jepa_local/data")
from physics_jepa.data import get_train_dataloader

if __name__ == "__main__":
    for workers in map(int, sys.argv[2:]):
        loader = get_train_dataloader("active_matter", 4, None, 8, resolution=224, offset=1, noise_std=1.0,
                                      num_workers=workers)
        it = iter(loader)
        for _ in range(10):
            next(it)
        start = time.perf_counter()
        for _ in range(100):
            next(it)
        print(f"{workers} workers: {(time.perf_counter() - start) / 100:.3f} s/batch", flush=True)
        del it, loader
