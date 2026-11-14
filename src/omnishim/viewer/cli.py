"""Console script 'omnishim-viewer' (see omnishim-viewer --help)."""

from __future__ import annotations

import sys
from typing import Optional, Sequence


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the viewer: parse argv/env, build the napari window, start the event loop."""
    from .app import main as app_main

    return app_main(argv)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
