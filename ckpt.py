"""Checkpoint loading with a multi-part fallback.

Some hosts cap a single uploaded file (GitHub's web uploader refuses anything
over 25 MiB), so the 35 MB classifier is committed as
`neuroscan_cls.keras.part1` ... `.part4`. If the whole file is present it is
used as-is; otherwise the parts are joined once into a temporary file and that
is loaded. The bytes are identical either way, so the model is identical.
"""

import glob
import os
import re
import shutil
import tempfile


def checkpoint_path(path):
    """Return a path to the whole checkpoint, rejoining split parts if needed."""
    if os.path.exists(path):
        return path

    parts = glob.glob(glob.escape(path) + ".part*")
    if parts:
        def order(p):
            m = re.search(r"\.part(\d+)$", p)
            return int(m.group(1)) if m else 0

        parts.sort(key=order)
        expected = [f"{path}.part{i}" for i in range(1, len(parts) + 1)]
        if parts != expected:
            raise FileNotFoundError(
                f"Found {parts} but expected parts numbered 1..{len(parts)} of {path}."
            )
        target = os.path.join(tempfile.gettempdir(), os.path.basename(path))
        total = sum(os.path.getsize(p) for p in parts)
        if not os.path.exists(target) or os.path.getsize(target) != total:
            with open(target, "wb") as out:
                for part in parts:
                    with open(part, "rb") as src:
                        shutil.copyfileobj(src, out)
        return target

    raise FileNotFoundError(
        f"{path} is missing, and so are its parts. Copy the checkpoint into "
        "checkpoints/ (or every part of it) before starting the app."
    )
