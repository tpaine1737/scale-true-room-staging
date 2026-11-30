"""Product specifications (real-world dimensions + silhouette parts + prompt notes)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from scaletrue.core.io import REPO_ROOT, load_yaml

PRODUCTS_YAML = REPO_ROOT / "configs" / "products.yaml"


@dataclass(frozen=True)
class Part:
    shape: str  # "box" | "cylinder"
    width_m: float  # box: along product x; cylinder: diameter
    depth_m: float  # box: along product z; cylinder: diameter
    height_m: float
    z0_m: float = 0.0


@dataclass(frozen=True)
class Product:
    id: str
    name: str
    category: str
    width_m: float
    depth_m: float
    height_m: float
    placement: str  # "against_wall" | "free" | "flat"
    parts: tuple[Part, ...]
    description: str = ""
    material: str = ""
    extra: dict = field(default_factory=dict, hash=False, compare=False)

    @property
    def is_flat(self) -> bool:
        return self.placement == "flat"

    @property
    def is_round(self) -> bool:
        return all(p.shape == "cylinder" for p in self.parts)

    def dims_cm(self) -> dict[str, float]:
        return {"width": 100 * self.width_m, "depth": 100 * self.depth_m, "height": 100 * self.height_m}


def _part(d: dict) -> Part:
    if d["shape"] == "cylinder":
        w = dep = d["diameter"] / 100
    else:
        w, dep = d["width"] / 100, d["depth"] / 100
    return Part(d["shape"], w, dep, d["height"] / 100, d.get("z0", 0) / 100)


def load_products(path: str | Path = PRODUCTS_YAML) -> dict[str, Product]:
    cfg = load_yaml(path)["products"]
    out = {}
    for pid, d in cfg.items():
        dims = d["dims_cm"]
        out[pid] = Product(
            id=pid,
            name=d["name"],
            category=d["category"],
            width_m=dims["width"] / 100,
            depth_m=dims["depth"] / 100,
            height_m=dims["height"] / 100,
            placement=d["placement"],
            parts=tuple(_part(p) for p in d["parts"]),
            description=d.get("prompt", {}).get("description", ""),
            material=d.get("prompt", {}).get("material", ""),
        )
    return out
