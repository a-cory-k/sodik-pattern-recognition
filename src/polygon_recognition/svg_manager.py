"""
SVG Manager - Singleton for storing loaded SVG files and metadata.

Provides global access to SVG data, similar to ModelManager.
Stores loaded SVG files in memory for reuse across different pipeline stages.
"""

from pathlib import Path
from typing import Optional, Dict, Any, List
import xml.etree.ElementTree as ET
from loguru import logger


class SvgManager:
    """Singleton for managing SVG files and associated metadata."""

    _instance: Optional["SvgManager"] = None
    _svgs: Dict[str, ET.ElementTree] = {}
    _ratios: Dict[str, float] = {}
    _metadata: Dict[str, Any] = {}

    def __new__(cls) -> "SvgManager":
        if cls._instance is None:
            cls._instance = super(SvgManager, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self) -> None:
        if self._initialized:
            return
        self._initialized = True
        self._svgs: Dict[str, ET.ElementTree] = {}
        self._ratios: Dict[str, float] = {}
        self._metadata: Dict[str, Any] = {}

    # ------------------------------------------------------------------
    # SVG files
    # ------------------------------------------------------------------

    def load_svg(self, path: str, key: Optional[str] = None) -> ET.ElementTree:
        """Load an SVG file into memory.

        If the file is already loaded under the same key, returns the cached
        version without re-reading from disk.

        Args:
            path: Path to the SVG file.
            key:  Key for accessing the file within the manager.
                  Defaults to the filename without extension.

        Returns:
            Parsed ``ElementTree`` object.
        """
        resolved = Path(path).resolve()

        if key is None:
            key = resolved.stem

        if key in self._svgs:
            return self._svgs[key]

        tree = ET.parse(str(resolved))
        self._svgs[key] = tree
        self._ratios[key] = self._extract_ratio(tree)
        logger.debug(
            f"Loaded SVG template '{key}' from {resolved} "
            f"(aspect_ratio={self._ratios[key]:.6f})"
        )
        return tree

    @staticmethod
    def _extract_ratio(tree: ET.ElementTree) -> float:
        """Compute a_ratio (width / height) from SVG attributes.

        Priority order:
        1. ``width`` and ``height`` attributes of the root element.
        2. ``viewBox`` attribute (``min-x min-y width height``).
        3. Fallback: 1.0

        Returns:
            Aspect ratio width / height.
        """
        root = tree.getroot()
        # Strip XML namespace if present: {http://...}svg -> svg
        ns = ""
        tag = root.tag
        if tag.startswith("{"):
            ns = tag[1:tag.index("}")]

        def _parse_unit(value: str) -> Optional[float]:
            """Parse SVG length value, stripping units (px, mm, pt, cm, %)."""
            import re
            m = re.match(r"^([0-9]*\.?[0-9]+)", value.strip())
            return float(m.group(1)) if m else None

        w = root.get("width")
        h = root.get("height")
        if w and h:
            pw, ph = _parse_unit(w), _parse_unit(h)
            if pw and ph and ph > 0:
                return pw / ph

        vb = root.get("viewBox")
        if vb:
            parts = vb.strip().replace(",", " ").split()
            if len(parts) == 4:
                try:
                    vw, vh = float(parts[2]), float(parts[3])
                    if vh > 0:
                        return vw / vh
                except ValueError:
                    pass

        return 1.0

    def get_ratio(self, key: str, default: float = 1.0) -> float:
        """Get a_ratio (width/height) of a loaded SVG.

        Args:
            key:     Key of the loaded SVG.
            default: Default value if the key is not found.

        Returns:
            Aspect ratio width / height.
        """
        return self._ratios.get(key, default)

    def get_svg(self, key: str) -> Optional[ET.ElementTree]:
        """Get a previously loaded SVG by key.

        Args:
            key: Key under which the file was loaded.

        Returns:
            ``ElementTree`` or ``None`` if the key is not found.
        """
        return self._svgs.get(key)

    def get_svg_root(self, key: str) -> Optional[ET.Element]:
        """Get the root element of an SVG.

        Args:
            key: Key of the loaded SVG.

        Returns:
            Root ``Element`` or ``None``.
        """
        tree = self._svgs.get(key)
        if tree is None:
            return None
        return tree.getroot()

    def remove_svg(self, key: str) -> None:
        """Unload an SVG file from memory.

        Args:
            key: Key of the loaded SVG.
        """
        if key in self._svgs:
            del self._svgs[key]
            self._ratios.pop(key, None)
            logger.debug(f"Removed SVG template '{key}'")

    def loaded_keys(self) -> List[str]:
        """Return a list of keys for all loaded SVG files."""
        return list(self._svgs.keys())

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------

    def set(self, key: str, value: Any) -> None:
        """Store an arbitrary value by key.

        Args:
            key:   Entry name.
            value: Any value (string, number, dict, list, etc.).
        """
        self._metadata[key] = value

    def get(self, key: str, default: Any = None) -> Any:
        """Get a previously stored value.

        Args:
            key:     Entry name.
            default: Default value if the key is not found.

        Returns:
            Stored value or ``default``.
        """
        return self._metadata.get(key, default)

    def has(self, key: str) -> bool:
        """Check whether a key exists in the metadata."""
        return key in self._metadata

    def remove(self, key: str) -> None:
        """Remove an entry from the metadata.

        Args:
            key: Entry name.
        """
        self._metadata.pop(key, None)

    def all_metadata(self) -> Dict[str, Any]:
        """Return a copy of the entire metadata dictionary."""
        return dict(self._metadata)

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def clear(self) -> None:
        """Clear all loaded SVG files and metadata."""
        self._svgs.clear()
        self._ratios.clear()
        self._metadata.clear()
        logger.debug("Cleared SVG templates and metadata")

    def __repr__(self) -> str:
        return (
            f"SvgManager("
            f"svgs={list(self._svgs.keys())}, "
            f"metadata_keys={list(self._metadata.keys())})"
        )


def get_svg_manager() -> SvgManager:
    """Get the single SvgManager instance (access point).

    Returns:
        Global instance of :class:`SvgManager`.
    """
    return SvgManager()
