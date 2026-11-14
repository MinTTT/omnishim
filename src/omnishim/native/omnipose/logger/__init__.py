# Modified by omnishim: vendored imports; see VENDORED.json and tools/vendor_native.py.
"""omnipose.logger — re-exported from omnishim.native._vendor.ocdkit."""

from omnishim.native.logging import (
    get_logger, set_color, set_colors, silence, TqdmToLogger,
)

# Backwards compat alias
set_logger_color = set_color
setup_logger = get_logger

# Silence noisy third-party loggers on import.
silence("xmlschema", "bfio", "OpenGL", "qdarktheme", "mip")

# Register omnipose module colors.
set_colors({
    "core": "#5c9edc",
    "models": "#5cd97c",
    "__main__": "#fff44f",
    "io": "#ff7f0e",
    "gpu": "#ff0055",
})
