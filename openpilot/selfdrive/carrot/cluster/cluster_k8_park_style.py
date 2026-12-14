from __future__ import annotations

import pyray as rl


# Crop in the 1920 x 480 parking design space, with padding for the blur.
_SHADOW_X, _SHADOW_Y = 480, 300
_SHADOW_SIZE = (656, 148)
_OUTER_FOOTPRINT = (
    (511, 378), (572, 369), (701, 359), (894, 328), (1019, 332), (1095, 342),
    (1104, 353), (839, 417), (793, 420), (621, 395), (514, 388),
)
_INNER_FOOTPRINT = (
    (534, 377), (675, 369), (913, 337), (1027, 338), (1089, 345),
    (1075, 352), (823, 414), (797, 415), (659, 396), (549, 385),
)
# Position, ellipse radii and opacity at the three visible tire contacts.
_TIRE_CONTACTS = ((540, 380, 19, 4, 96), (800, 411, 26, 5, 141), (1080, 348, 19, 4, 128))


def load_k8_park_shadow_texture() -> rl.Texture | None:
    """Build the K8 ground shadow once with an active raylib context."""
    from PIL import Image, ImageChops, ImageDraw, ImageFilter

    def footprint(points: tuple[tuple[int, int], ...], opacity: int, blur_radius: int) -> Image.Image:
        mask = Image.new("L", _SHADOW_SIZE)
        ImageDraw.Draw(mask).polygon([(x - _SHADOW_X, y - _SHADOW_Y) for x, y in points], fill=opacity)
        return mask.filter(ImageFilter.GaussianBlur(blur_radius))

    ambient = ImageChops.screen(footprint(_OUTER_FOOTPRINT, 47, 8), footprint(_INNER_FOOTPRINT, 41, 5))
    contacts = Image.new("L", _SHADOW_SIZE)
    draw = ImageDraw.Draw(contacts)
    for design_x, design_y, radius_x, radius_y, opacity in _TIRE_CONTACTS:
        x, y = design_x - _SHADOW_X, design_y - _SHADOW_Y
        draw.ellipse((x - radius_x, y - radius_y, x + radius_x, y + radius_y), fill=opacity)

    alpha = ImageChops.screen(ambient, contacts.filter(ImageFilter.GaussianBlur(2.2)))
    rgba = Image.new("RGBA", _SHADOW_SIZE)
    rgba.putalpha(alpha)
    # Raylib synchronously uploads the Python-owned pixels. Only the texture is owned by raylib.
    pixels = rl.ffi.from_buffer(rgba.tobytes())
    image = rl.Image(pixels, *_SHADOW_SIZE, 1, rl.PixelFormat.PIXELFORMAT_UNCOMPRESSED_R8G8B8A8)
    texture = rl.load_texture_from_image(image)
    return texture if rl.is_texture_valid(texture) else None


def draw_k8_park_shadow(texture: rl.Texture) -> None:
    """Draw in the parking screen's scaled 1920 x 480 coordinate space."""
    rl.draw_texture(texture, _SHADOW_X, _SHADOW_Y, rl.WHITE)
