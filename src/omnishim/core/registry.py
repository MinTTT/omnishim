"""omnishim.core.registry - name -> component registries for encoders/decoders.

Purpose
-------
The encode/decode split is the extension point of this package:

* an **encoder** turns an image into per-pixel prediction planes
  (flow_y, flow_x, cellprob, and optionally dist/bd), and
* a **decoder** turns those planes into an instance mask.

Both live in registries so a new backbone (SAM, DINOv3, a timm model, ...) or a
new mask algorithm (cellpose heat flow, Eikonal/omnipose, watershed, ...) can be
added without touching the pipeline. Third-party packages can also advertise
components through the "omnishim.encoders" / "omnishim.decoders" entry-point
groups; they are loaded lazily on first lookup.
"""

from __future__ import annotations

import logging
from importlib import metadata
from typing import Any, Callable, Dict, Generic, Iterable, List, Optional, TypeVar

from .errors import RegistryCollisionError, UnknownComponentError

logger = logging.getLogger("omnishim.registry")

T = TypeVar("T")


class Registry(Generic[T]):
    """Ordered, duplicate-safe name -> object registry."""

    def __init__(self, kind: str, entry_point_group: Optional[str] = None):
        self.kind = kind
        self.entry_point_group = entry_point_group
        self._items: Dict[str, Any] = {}
        self._meta: Dict[str, Dict[str, Any]] = {}
        self._plugins_loaded = False
        self._builtin_loader: Optional[Callable[[], Any]] = None
        self._builtins_loaded = False

    # -- built-in lazy bootstrap -----------------------------------------
    def set_builtin_loader(self, loader: Callable[[], Any]) -> None:
        """Register a callable that imports the modules holding built-ins.

        The encoder/decoder packages are only imported the first time someone
        asks the registry for a name, so importing omnishim stays cheap and
        does not pull torch/cellpose until it is actually needed.
        """
        self._builtin_loader = loader

    def _ensure_builtins(self) -> None:
        if self._builtins_loaded or self._builtin_loader is None:
            return
        self._builtins_loaded = True
        try:
            self._builtin_loader()
        except Exception as exc:  # pragma: no cover - broken optional dependency
            logger.warning("could not import built-in %s modules: %s", self.kind, exc)

    # -- registration ----------------------------------------------------
    def register(self, name: str, *, aliases: Iterable[str] = (),
                 overwrite: bool = False, **meta: Any) -> Callable[[T], T]:
        """Decorator registering an encoder/decoder class under name."""
        def _decorator(obj: T) -> T:
            self.add(name, obj, overwrite=overwrite, aliases=aliases, **meta)
            return obj
        return _decorator

    def add(self, name: str, obj: T, *, overwrite: bool = False,
            aliases: Iterable[str] = (), **meta: Any) -> T:
        names = (name, *aliases)
        for key in names:
            if key in self._items and not overwrite and self._items[key] is not obj:
                raise RegistryCollisionError(
                    f"{self.kind} {key!r} is already registered by "
                    f"{self._items[key]!r}")
            self._items[key] = obj
            self._meta[key] = {"canonical": name, **meta}
        logger.debug("registered %s %r", self.kind, name)
        return obj

    # -- lookup ----------------------------------------------------------
    def get(self, name: str) -> Any:
        self._ensure_builtins()
        if name in self._items:
            return self._items[name]
        self.load_plugins()
        if name in self._items:
            return self._items[name]
        raise UnknownComponentError(
            f"unknown {self.kind} {name!r}; available: {sorted(self.names())}")

    def create(self, name: str, *args: Any, **kwargs: Any) -> Any:
        """Look up name and instantiate it with *args, **kwargs."""
        return self.get(name)(*args, **kwargs)

    def __contains__(self, name: object) -> bool:
        if not isinstance(name, str):
            return False
        self._ensure_builtins()
        if name in self._items:
            return True
        return name in self._plugin_names()

    # -- introspection ---------------------------------------------------
    def names(self) -> List[str]:
        self._ensure_builtins()
        self.load_plugins()
        return sorted(self._items)

    def canonical_names(self) -> List[str]:
        self._ensure_builtins()
        self.load_plugins()
        return sorted({m["canonical"] for m in self._meta.values()})

    def meta(self, name: str) -> Dict[str, Any]:
        self.get(name)
        return dict(self._meta.get(name, {}))

    def items(self):
        self._ensure_builtins()
        self.load_plugins()
        return dict(self._items).items()

    def describe(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for name in self.canonical_names():
            meta = dict(self._meta.get(name, {}))
            meta.pop("canonical", None)
            out.append({"name": name, **meta})
        return out

    # -- third-party plugins ---------------------------------------------
    def _plugin_names(self) -> Dict[str, Any]:
        if not self.entry_point_group:
            return {}
        try:
            eps = metadata.entry_points(group=self.entry_point_group)
        except TypeError:  # py<3.10 selectable API
            eps = metadata.entry_points().get(self.entry_point_group, [])  # type: ignore[attr-defined]
        except Exception:  # pragma: no cover - broken metadata must not break imports
            return {}
        return {ep.name: ep for ep in eps}

    def load_plugins(self) -> None:
        """Import entry-point plugins once (best effort)."""
        if self._plugins_loaded:
            return
        self._plugins_loaded = True
        for name, ep in self._plugin_names().items():
            if name in self._items:
                continue
            try:
                obj = ep.load()
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning("could not load %s plugin %r: %s", self.kind, name, exc)
                continue
            self.add(name, obj, overwrite=True)


#: Registries populated by omnishim.encoders / omnishim.decoders.
encoders: "Registry[Any]" = Registry("encoder", "omnishim.encoders")
decoders: "Registry[Any]" = Registry("decoder", "omnishim.decoders")


def _load_builtin_encoders() -> None:
    from importlib import import_module
    import_module("omnishim.encoders")


def _load_builtin_decoders() -> None:
    from importlib import import_module
    import_module("omnishim.decoders")


encoders.set_builtin_loader(_load_builtin_encoders)
decoders.set_builtin_loader(_load_builtin_decoders)
