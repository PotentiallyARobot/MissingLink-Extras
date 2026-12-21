"""Keep ComfyUI's native extensions in sync with its source, even on restored runtimes."""
import importlib.metadata as metadata
from pathlib import Path
import re
import subprocess
import sys


def ensure_comfy_extensions(comfy_dir, cache_dir="/content/.missinglink_h3_extensions"):
    """Run before ComfyUI or Aimdo imports. Leave the snapshot and Colab Torch intact."""
    requirements = Path(comfy_dir) / "requirements.txt"
    if not requirements.is_file():
        return

    def installed(name, paths):
        dist = next(metadata.distributions(name=name, path=paths), None)
        return dist.version if dist else None

    # The snapshot installs Pydantic without dependencies. Its native core
    # must match that distribution even when Colab has a newer pair.
    try:
        pydantic_deps = metadata.requires("pydantic") or []
    except metadata.PackageNotFoundError:
        pydantic_deps = []

    pins = {}
    for line in requirements.read_text(encoding="utf-8").splitlines() + pydantic_deps:
        match = re.fullmatch(r"(comfy-kitchen|comfy-aimdo|pydantic-core)\s*==\s*([0-9][\w.+-]*)",
                             line.partition("#")[0].strip())
        if match and installed(match[1], sys.path) != match[2]:
            pins[match[1]] = match[2]
    if not pins:
        return

    # A restored snapshot shadows the wheels installed by Cell 1. Only put
    # the exact ComfyUI pins ahead of it, never Colab's entire site-packages.
    specs = sorted(f"{name}=={version}" for name, version in pins.items())
    target = str(Path(cache_dir) / sys.implementation.cache_tag / "_".join(specs))
    print("H3: matching ComfyUI extensions " + ", ".join(specs), flush=True)

    def cached():
        return all(installed(name, [target]) == version for name, version in pins.items())

    if not cached():
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps",
                        "--only-binary=:all:", "--upgrade", "--target", target, *specs],
                       check=True)
        if not cached():
            raise RuntimeError(f"ComfyUI extension versions do not match {requirements}: {specs}")
    sys.path.insert(0, target)
