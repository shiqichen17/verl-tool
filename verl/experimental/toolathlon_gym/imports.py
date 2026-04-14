import os
import sys
import importlib
from pathlib import Path


def _module_origin(module: object) -> str | None:
    file = getattr(module, "__file__", None)
    if file:
        return str(Path(file).resolve())
    spec = getattr(module, "__spec__", None)
    origin = getattr(spec, "origin", None)
    if origin:
        return str(Path(origin).resolve())
    return None


def _clear_conflicting_utils_modules(root: Path) -> None:
    root_str = str(root.resolve())
    for name in list(sys.modules):
        if name != "utils" and not name.startswith("utils."):
            continue
        origin = _module_origin(sys.modules[name])
        if origin and origin.startswith(root_str):
            continue
        sys.modules.pop(name, None)


def ensure_toolathlon_gym_importable() -> Path:
    root = Path(os.environ.get("TOOLATHLON_GYM_ROOT", "/volume/qshi/toolathlon_gym")).resolve()
    if not root.exists():
        raise FileNotFoundError(
            f"Toolathlon-GYM root not found: {root}. Set TOOLATHLON_GYM_ROOT to the repo path."
        )
    root_str = str(root)
    if root_str in sys.path:
        sys.path.remove(root_str)
    sys.path.insert(0, root_str)
    _clear_conflicting_utils_modules(root)
    importlib.invalidate_caches()
    return root
