"""Checkpoint loading with a two-part fallback.

Some hosts cap a single uploaded file (GitHub's web uploader refuses anything
over 25 MiB, and the classifier is 35 MB), so the classifier can be committed
as `neuroscan_cls.keras.part1` and `.part2`. If the whole file is present it is
used as-is; otherwise the parts are joined once into a temporary file and that
is loaded. The bytes are identical either way, so the model is identical.
"""

import os
import shutil
import tempfile


def checkpoint_path(path):
    """Return a path to the whole checkpoint, rejoining split parts if needed."""
    if os.path.exists(path):
        return path

    parts = [f"{path}.part1", f"{path}.part2"]
    if all(os.path.exists(p) for p in parts):
        target = os.path.join(tempfile.gettempdir(), os.path.basename(path))
        if not os.path.exists(target) or os.path.getsize(target) != sum(
            os.path.getsize(p) for p in parts
        ):
            with open(target, "wb") as out:
                for part in parts:
                    with open(part, "rb") as src:
                        shutil.copyfileobj(src, out)
        return target

    raise FileNotFoundError(
        f"{path} is missing, and so are its parts {parts}. Copy the checkpoint "
        "into checkpoints/ (or both parts) before starting the app."
    )
