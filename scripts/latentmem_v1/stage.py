"""Stage only the upstream inference dependencies for private server use."""
import argparse
from pathlib import Path
import subprocess

REV = "7173f64b0910c120dab8ea81a772ecc171841c8a"
MODULES = (
    "common/registry.py", "common/utils/tensor_utils.py",
    "latentmem/utils/message.py", "latentmem/utils/tools.py", "latentmem/utils/agent.py",
    "latentmem/mas_core/base_centralized_memory.py",
    *("latentmem/mas_core/memory/" + name + ".py" for name in (
        "__init__", "composer", "latentmem", "prompt", "backbone/__init__", "backbone/base_rag",
        "backbone/experience", "backbone/prompt", "backbone/utils")),
)


def stage(repo, dest):
    for item in MODULES:
        src = subprocess.check_output(["git", "-C", str(repo), "show", REV + ":" + item]).decode()
        if item.endswith("/utils/tools.py"):
            # This training-only import is unused by the published helpers.
            src = src.replace("from trl import SFTTrainer\n", "")
        if item.endswith("/composer.py"):
            # The server's PyTorch provides SDPA without an extra FlashAttention build.
            src = src.replace('attn_implementation="flash_attention_2"', 'attn_implementation="sdpa"')
        target = dest / item
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and target.read_text() != src:
            raise FileExistsError(target)
        target.write_text(src)
    (dest / "REVISION").write_text(REV + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--repo", type=Path, default=Path.home() / "LatentMem")
    args = parser.parse_args()
    stage(args.repo, args.dest)
