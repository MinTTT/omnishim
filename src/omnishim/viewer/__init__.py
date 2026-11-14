"""omnishim.viewer - napari cell-mask viewer (optional extra: pip install omnishim[viewer]).

Importing this package has no GUI side effects; napari/magicgui are imported
only when build_viewer() or main() is called.

    from omnishim.viewer import ViewerConfig, build_viewer
    app = build_viewer(ViewerConfig(images_dir="cells_mask"))
    import napari; napari.run()
"""

from __future__ import annotations

from .app import LoadedModel, ViewerApp, build_viewer, load_segmentation_model, main
from .config import (OmnishimViewerConfig, ViewerConfig, load_model_params, resolve_models_dir,
                     validate_model_params)

__all__ = ["ViewerApp", "ViewerConfig", "OmnishimViewerConfig", "LoadedModel", "build_viewer",
           "load_segmentation_model", "load_model_params", "main", "resolve_models_dir",
           "validate_model_params"]
