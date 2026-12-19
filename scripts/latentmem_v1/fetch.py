"""Fetch the two pinned public releases, keeping partial downloads resumable."""
import argparse
from pathlib import Path
import hashlib
import json
import subprocess
import sys

RELEASES = {
    "qwen": ("Qwen/Qwen3-4B-Instruct-2507", "cdbee75f17c01a7cc42f958dc650907174af0554"),
    "composer": ("KANABOON1/LatentMem-Qwen3-4B", "50b4b562e0f8c0f609eb4b02334b2a2c3888d896"),
}


def verify(file, entry):
    size = entry["size"]
    if file.stat().st_size != size:
        raise ValueError(f"wrong file size for {file}")
    if "lfs" in entry:
        h, expected = hashlib.sha256(), entry["lfs"]["sha256"]
    else:
        h, expected = hashlib.sha1(f"blob {size}\0".encode()), entry["blobId"]
    with file.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            h.update(block)
    if h.hexdigest() != expected:
        raise ValueError(f"unexpected content for {file}")
    print("Verified", file, expected, flush=True)


def fetch(root, domain, release):
    repo, rev = RELEASES[release]
    url = f"https://{domain}"
    meta = json.loads(subprocess.check_output(["curl", "-fsSL", "--retry", "3", "--max-time", "60",
        f"{url}/api/models/{repo}/revision/{rev}?blobs=true"]))
    if meta["sha"] != rev:
        raise ValueError("wrong upstream revision")
    folder = root / release
    folder.mkdir(parents=True, exist_ok=True)
    for item in meta["siblings"]:
        name = item["rfilename"]
        if release == "composer" and name != "model/model.safetensors":
            continue
        if release == "qwen" and not name.endswith((".safetensors", ".json", ".txt")):
            continue
        file = folder / Path(name).name
        if file.is_file():
            verify(file, item)
            continue
        tmp = file.with_name(file.name + ".part")
        print("Fetching", file, item["size"], flush=True)
        subprocess.run(["aria2c", "-c", "--file-allocation=none", "--auto-file-renaming=false",
            "--summary-interval=60", "--console-log-level=warn", "-x", "4", "-s", "4", "--max-tries=6",
            "--retry-wait=10", "-d", str(folder), "-o", tmp.name,
            f"{url}/{repo}/resolve/{rev}/{name}"], check=True)
        verify(tmp, item)
        tmp.rename(file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("causal_memory_control/results/latentmem_v1/resources"))
    parser.add_argument("--domain", choices=["huggingface.co", "hf-mirror.com"], default="huggingface.co")
    parser.add_argument("--only", choices=RELEASES)
    args = parser.parse_args()
    if not sys.platform.startswith("linux"):
        parser.error("Run on the experiment server")
    for release in [args.only] if args.only else RELEASES:
        fetch(args.root.resolve(), args.domain, release)
    print("Models complete" if not args.only else args.only + " complete")
