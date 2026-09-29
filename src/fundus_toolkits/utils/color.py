from typing import Generator, overload, Literal

import numpy as np
import numpy.typing as npt

type ColorSpec = str | tuple[int, int, int] | tuple[float, float, float] | npt.NDArray[np.uint8]


@overload
def colormap(name="catppuccin", format: Literal["hex"] = "hex") -> list[str]: ...
@overload
def colormap(name="catppuccin", format: Literal["rgb"] = "rgb") -> npt.NDArray[np.uint8]: ...
def colormap(name="catppuccin", format: Literal["hex", "rgb"] = "hex") -> list[str] | npt.NDArray[np.uint8]:
    assert isinstance(name, str), f"Invalid colormap name {name}. Must be str."
    if format == "rgb":
        return np.array([parse_color(c) for c in colormap(name, format="hex")], dtype=np.uint8)
    match name:
        case "catppuccin" | "catppuccin-frappe":
            return [
                "#8caaee",  # Blue
                "#99d1db",  # Sky
                "#a6d189",  # Green
                "#ef9f76",  # Peach
                "#e78284",  # Red
                "#f4b8e4",  # Pink
                "#f2d5cf",  # Rosewater
                "#babbf1",  # Lavender
                "#85c1dc",  # Sapphire
                "#81c8be",  # Teal
                "#e5c890",  # Yellow
                "#ea999c",  # Maroon
                "#ca9ee6",  # Mauve
                "#eebebe",  # Flamingo
            ]

        case "catppuccin-latte":
            return [
                "#1e66f5",  # Blue
                "#04a5e5",  # Sky
                "#40a02b",  # Green
                "#fe640b",  # Peach
                "#d20f39",  # Red
                "#ea76cb",  # Pink
                "#dc8a78",  # Rosewater
                "#7287fd",  # Lavender
                "#209fb5",  # Sapphire
                "#179299",  # Teal
                "#df8e1d",  # Yellow
                "#e64553",  # Maroon
                "#8839ef",  # Mauve
                "#dd7878",  # Flamingo
            ]
        case "catppuccin-machiato":
            return [
                "#8aadf4",  # Blue
                "#91d7e3",  # Sky
                "#a6da95",  # Green
                "#f5a97f",  # Peach
                "#ed8796",  # Red
                "#f5bde6",  # Pink
                "#f4dbd6",  # Rosewater
                "#b7bdf8",  # Lavender
                "#7dc4e4",  # Sapphire
                "#8bd5ca",  # Teal
                "#eed49f",  # Yellow
                "#ee99a0",  # Maroon
                "#c6a0f6",  # Mauve
                "#f0c6c6",  # Flamingo
            ]
        case "catppuccin-macha":
            return [
                "#89b4fa",  # Blue
                "#89dceb",  # Sky
                "#a6e3a1",  # Green
                "#fab387",  # Peach
                "#f38ba8",  # Red
                "#f5c2e7",  # Pink
                "#f5e0dc",  # Rosewater
                "#b4befe",  # Lavender
                "#74c7ec",  # Sapphire
                "#94e2d5",  # Teal
                "#f9e2af",  # Yellow
                "#eba0ac",  # Maroon
                "#cba6f7",  # Mauve
                "#f2cdcd",  # Flamingo
            ]
        case _:
            return [check_color(name)]


def parse_color(color: ColorSpec) -> npt.NDArray[np.uint8]:
    if isinstance(color, str):
        from coloraide import Color

        return np.array([(c * 255) for c in Color(color).convert("srgb").coords()], dtype=np.uint8)
    elif isinstance(color, tuple):
        if len(color) != 3:
            raise ValueError(f"Color tuple must have 3 elements, got {len(color)}")
        if all(isinstance(c, float) for c in color):
            return (np.clip(color, 0, 1) * 255).astype(np.uint8)
        elif all(isinstance(c, int) for c in color):
            return np.clip(color, 0, 255).astype(np.uint8)
    elif isinstance(color, np.ndarray):
        if color.shape != (3,) or color.dtype != np.uint8:
            raise ValueError(f"Color array must have shape (3,) and dtype uint8, got {color.shape} and {color.dtype}")
        return color
    raise ValueError(f"Invalid color specification: {color}")


def color_jitter(
    color: ColorSpec,
    hue: float = 0,
    saturation: float = 0,
    value: float = 0,
    rng: np.random.Generator | None = None,
) -> Generator[npt.NDArray[np.uint8], None, None]:
    """Apply random jitter to a color.

    Parameters
    ----------
    color : np.ndarray[np.uint8]
        The input color as an array of shape (3,).
    hue : float
        The amount of hue jitter to apply. Should be in [0, 1].
    saturation : float
        The amount of saturation jitter to apply. Should be in [0, 1].
    value : float
        The amount of value jitter to apply. Should be in [0, 1].
    rng : np.random.Generator, optional
        The random number generator to use. If None, a new generator will be created.

    Returns
    -------
    np.ndarray[np.uint8]
        The jittered color as an array of shape (3,).
    """
    from coloraide import Color

    if rng is None:
        rng = np.random.default_rng()

    color = parse_color(color)
    color = Color("srgb", color.astype(np.float32) / 255.0).convert("hsv")

    while True:
        h, s, v = color.coords()
        h_jitter = rng.uniform(-hue, hue) * 360 if hue > 0 else 0.0
        s_jitter = rng.uniform(-saturation, saturation) if saturation > 0 else 0.0
        v_jitter = rng.uniform(-value, value) if value > 0 else 0.0

        h_new = (h + h_jitter) % 360
        s_new = np.clip(s + s_jitter, 0, 1)
        v_new = np.clip(v + v_jitter, 0, 1)

        jittered_color = Color("hsv", (h_new, s_new, v_new)).convert("srgb")
        yield np.array([(c * 255) for c in jittered_color.coords()], dtype=np.uint8)


def darken_hex(color: str, amount: float) -> str:
    """Darken a hex color by a given amount.

    Parameters
    ----------
    color : str
        The input color as a hex string (e.g., "#RRGGBB").
    amount : float
        The amount to darken the color, in the range [0, 1].

    Returns
    -------
    str
        The darkened color as a hex string.
    """
    from coloraide import Color

    c = Color(color).convert("lab")
    c[0] = max(0, c[0] * (1 - amount))  # Darken by reducing the lightness
    return c.convert("srgb").to_string(hex=True)


def lighten_hex(color: str, amount: float) -> str:
    """Darken a hex color by a given amount.

    Parameters
    ----------
    color : str
        The input color as a hex string (e.g., "#RRGGBB").
    amount : float
        The amount to darken the color, in the range [0, 1].

    Returns
    -------
    str
        The darkened color as a hex string.
    """
    from coloraide import Color

    c = Color(color).convert("lab")
    c[0] = min(100, c[0] * (1 + amount))  # Lighten by increasing the lightness
    return c.convert("srgb").to_string(hex=True)
