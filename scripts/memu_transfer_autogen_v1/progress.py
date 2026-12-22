"""Show paired results from sealed batches only. Read-only, no model loading."""
from pathlib import Path

from transfer import OUTPUT, bank, digest, paired, read


def summary(manifest):
    from memu_native_v1 import run as matrix

    run = read(manifest)
    n = len(run["spec"]["split"]["test"])
    gated, _, _ = bank.prefix(manifest.parent, run)
    name = run["spec"]["dataset"]
    if not gated:
        print(f"{name}   0/{n} sealed. Waiting for the first batch.")
        return
    path = Path(run["baseline"])
    old = read(path / "manifest.json")
    if digest(old) != run["baseline_identity"] or old["start_sha256"] != run["start_sha256"]:
        raise ValueError("baseline manifest or initial bank changed")
    control = matrix.evaluate(path, old, None, None, False)
    if digest(control) != run["baseline_digest"]:
        raise ValueError("baseline rows changed")
    result = paired(name, control[:len(gated)], gated)
    label = "complete" if len(gated) == n else "partial, for monitoring only"
    print(f"{name}   {len(gated)}/{n} ({label})   filtered {result['drops']}/{result['retrieved']} trajectories")
    for metric, row in result["scores"].items():
        print(f"  {metric}   MetaGPT-M {row['native_pct']:.2f}%   frozen MemU {row['transfer_pct']:.2f}%"
              f"   change {row['delta_pp']:+.2f} pp")


if __name__ == "__main__":
    paths = sorted((OUTPUT / "formal").glob("**/memu/manifest.json"))
    if not paths:
        print("No transfer batches started.")
    for file in paths:
        summary(file)
