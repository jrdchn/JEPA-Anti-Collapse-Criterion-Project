"""Print the full logged series of chosen keys for runs whose name contains the filter (read-only)."""
import runpy, sys, io, contextlib
from collections import defaultdict
from pathlib import Path
root, only, keys = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
sys.argv = [sys.argv[0], str(root), "__none__"]
with contextlib.redirect_stdout(io.StringIO()):
    mod = runpy.run_path(str(Path(__file__).with_name("wandb_terms.py")))
for run_dir in sorted(root.glob("offline-run-*")):
    files = list(run_dir.glob("run-*.wandb"))
    if not files:
        continue
    name, history = None, defaultdict(list)
    for record in mod["records"](files[0]):
        kind = record.WhichOneof("record_type")
        if kind == "run":
            name = mod["run_name_from"](record.run.config.update) or name or record.run.display_name
        elif kind == "config":
            name = mod["run_name_from"](record.config.update) or name
        elif kind == "history":
            for item in record.history.item:
                key = mod["item_key"](item)
                try:
                    history[key].append(float(__import__("json").loads(item.value_json)))
                except (TypeError, ValueError):
                    pass
    if only != str(name):
        continue
    print("===", name)
    for key in keys:
        print(f"  {key}: " + " ".join(f"{v:.4g}" for v in history[key]))
