"""Fixed prompt templates, filled only from measured / specified values so that runs are
repeatable and comparable across variants.

Variant A (baseline): plain request with the product size in words, no geometry.
Variant B/C: the planned box is shown in a guide image and described numerically, with
camera and light descriptors measured in the scene step.
"""

from __future__ import annotations

import numpy as np

from scaletrue.planning.product import Product

TEMPLATE_VERSION = "v1"

GUIDED = """Use case: precise-object-edit
Input images: Image 1 = edit target (photo of a {room_type}). Image 2 = placement guide: the same photo with a magenta wireframe box drawn in it.
Primary request: Edit Image 1 by adding {description}. {fill_rule} Real size {w:.0f} cm wide, {d:.0f} cm deep, {h:.0f} cm high.
Materials/textures: {material}.
Camera: keep the existing camera exactly (lens height about {cam_h:.1f} m above the floor, {pitch_words}); the object must follow the room's perspective exactly like the wireframe.
Lighting/mood: {light_words} Add a soft contact shadow where it touches the floor.{hard_clause}
Constraints: keep the camera, framing, perspective and every other part of Image 1 unchanged; output the full room photo with the same 3:2 framing. Photorealistic, matching the photo's grain, sharpness and colour.
Avoid: drawing the wireframe, any lines, labels or text; extra objects; changing walls, floor, windows or doors."""

PLAIN = """Use case: precise-object-edit
Input images: Image 1 = edit target (photo of a {room_type}).
Primary request: Add {description} {location} in this room photo. Real size {w:.0f} cm wide, {d:.0f} cm deep, {h:.0f} cm high.
Materials/textures: {material}.
Constraints: photorealistic; keep the rest of the room unchanged; output the full room photo with the same framing.
Avoid: labels or text; extra objects."""


def _fill_rule(product: Product) -> str:
    if product.is_flat:
        return (
            f"The {product.name} must lie flat on the floor and exactly cover the magenta rectangle drawn on "
            "the floor in Image 2."
        )
    back = " (its back against the wall)" if product.placement == "against_wall" else ""
    return (
        f"The {product.name} must exactly fill the magenta wireframe box of Image 2: its footprint is the "
        f"bottom face of the box{back}, its top reaches the top face of the box."
    )


def _dir_words(az_deg: float) -> str:
    """Camera-relative direction on the floor (0 = straight away from the camera)."""
    a = np.radians(az_deg)
    fwd, right = np.cos(a), np.sin(a)
    parts = []
    if fwd > 0.35:
        parts.append("away from the camera")
    elif fwd < -0.35:
        parts.append("toward the camera")
    if right > 0.35:
        parts.append("to the right")
    elif right < -0.35:
        parts.append("to the left")
    return " and ".join(parts) or "straight down"


def light_words(light: dict) -> tuple[str, str]:
    az = light.get("azimuth_deg")
    if az is None:
        return "soft, diffuse ambient light with no strong direction.", ""
    src = "daylight from a window" if light.get("source") == "window" else "the main light"
    where = (
        _dir_words(az)
        .replace("away from the camera", "in front of the camera")
        .replace("toward the camera", "behind the camera")
    )
    words = f"{src} coming from {where} (as seen from the camera)."
    hard = ""
    if light.get("hard_shadows") and light.get("shadow_azimuth_deg") is not None:
        hard = (
            " Direct sunlight in the room: cast shadows are crisp and fall "
            f"{_dir_words(light['shadow_azimuth_deg'])}."
        )
    return words, hard


def pitch_words(pitch_deg: float) -> str:
    if abs(pitch_deg) < 2:
        return "looking straight ahead"
    return f"tilted {abs(pitch_deg):.0f} degrees {'down' if pitch_deg < 0 else 'up'}"


def guided_prompt(product: Product, scene_json: dict, room_type: str) -> str:
    lw, hard = light_words(scene_json["light"])
    return GUIDED.format(
        room_type=room_type.replace("_", " "),
        description=product.description,
        fill_rule=_fill_rule(product),
        w=100 * product.width_m,
        d=100 * product.depth_m,
        h=100 * product.height_m,
        material=product.material,
        cam_h=scene_json["floor_plane"]["camera_height_m"],
        pitch_words=pitch_words(scene_json["camera"]["pitch_deg"]),
        light_words=lw[0].upper() + lw[1:],
        hard_clause=hard,
    )


def plain_prompt(product: Product, room_type: str, location: str) -> str:
    return PLAIN.format(
        room_type=room_type.replace("_", " "),
        description=product.description,
        location=location,
        w=100 * product.width_m,
        d=100 * product.depth_m,
        h=100 * product.height_m,
        material=product.material,
    )
