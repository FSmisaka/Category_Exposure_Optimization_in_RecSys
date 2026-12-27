"""Resolve the fixed MDP² source without adding third-party code to this repository."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from .adapter import HASHES, verify_source

REVISION = "13ee9ff593ed0879ca27848b4b52614321daacbf"
CACHE = Path(__file__).resolve().parents[3] / "data" / "mdpp"


def source_dir():
    """Use an explicit local clone or fetch the five required, hash-pinned files once."""
    supplied = os.environ.get("MDP2_SOURCE_DIR")
    target = Path(supplied).expanduser().resolve() if supplied else CACHE
    if not supplied and not (target / "CTL").exists():
        target.mkdir(exist_ok=True, parents=True)
        print(f"Preparing MDP² Forest ({REVISION[:10]}) in {target}", flush=True)
        with TemporaryDirectory(dir=target) as tmp:
            folder = Path(tmp) / "CTL"
            folder.mkdir()
            for name in HASHES:
                url = f"https://raw.githubusercontent.com/wheels97/MDPP_Forest/{REVISION}/CTL/{name}"
                try:
                    with urlopen(url, timeout=30) as response:
                        (folder / name).write_bytes(response.read())
                except OSError as exc:
                    raise RuntimeError(
                        f"Unable to fetch {name}. See README for the offline MDP2_SOURCE_DIR option."
                    ) from exc
            verify_source(tmp)
            folder.rename(target / "CTL")
    verify_source(target)
    return target
