import importlib.util
from pathlib import Path
import sys

if __package__ in (None, ""):
    _pkg_dir = Path(__file__).resolve().parent
    _pkg_name = _pkg_dir.name if _pkg_dir.name.isidentifier() else "adcnet"
    if _pkg_dir.name.isidentifier():
        sys.path.insert(0, str(_pkg_dir.parent))
    else:
        _spec = importlib.util.spec_from_file_location(
            _pkg_name,
            _pkg_dir / "__init__.py",
            submodule_search_locations=[str(_pkg_dir)],
        )
        _mod = importlib.util.module_from_spec(_spec)
        sys.modules[_pkg_name] = _mod
        _spec.loader.exec_module(_mod)
    __package__ = _pkg_name

from .evaluate import main as _eval_main
from .train import PACKAGE_ROOT


def main(argv=None):
    return _eval_main(argv, default_checkpoint=PACKAGE_ROOT / "artifacts" / "cracktree260" / "best_dice.pt")


if __name__ == "__main__":
    main()
