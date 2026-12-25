"""
Cache in disk of the break-even measured by TSP.core.parallel_break_even, so each machine only measures it from time to
time. The cache is optional: any problem reading or writing it is ignored, and the break-even is measured again.

The environment variable TSP_CACHE_DIR changes its folder, and disables it if it is empty.
"""
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Optional

import hashlib
import json
import os
import platform
import tempfile
import time

import platformdirs

# A value measured while the machine was busy must not be kept forever
MAX_AGE_SECONDS = 30 * 24 * 3600


def cache_file() -> Optional[Path]:
    """
    Returns the path of the file for this machine and these library versions, None if the cache is disabled or
    TSP is used without being installed, as its version is unknown. The name of the machine is part
    of the key because several of them can share the same home folder.
    """
    folder = os.environ.get("TSP_CACHE_DIR", platformdirs.user_cache_dir("tsp-mi", appauthor=False))
    if not folder:
        return None
    try:
        versions = [version(name) for name in ("tsp", "numpy", "numba")]
    except PackageNotFoundError:
        return None
    key = [platform.node(), platform.machine(), os.process_cpu_count(), platform.python_version(), *versions]
    digest = hashlib.sha256(json.dumps(key).encode()).hexdigest()[:16]
    return Path(folder) / f"parallel-break-even-{digest}.json"


def load(valid_values: tuple) -> Optional[float]:
    """
    Returns the stored break-even, None if there is no recent one or it is not one of the valid values.
    """
    try:
        path = cache_file()
        if path is None or not 0 <= time.time() - path.stat().st_mtime < MAX_AGE_SECONDS:
            return None
        value = json.loads(path.read_text())["break_even"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    value = float("inf") if value is None else value
    return value if value in valid_values else None


def store(break_even: float) -> None:
    """
    Stores the break-even; infinity is stored as null, since JSON does not have it.
    """
    path = cache_file()
    if path is None:
        return
    temporary = None
    try:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        # Written aside and renamed, so other processes never read an incomplete file
        with tempfile.NamedTemporaryFile("w", dir=path.parent, suffix=".tmp", delete=False) as file:
            temporary = file.name
            json.dump({"break_even": None if break_even == float("inf") else break_even}, file)
        os.replace(temporary, path)
    except OSError:
        if temporary is not None:
            Path(temporary).unlink(missing_ok=True)
