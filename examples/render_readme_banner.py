"""Create the animated, transparent README wordmark from the gallery GIFs.

Render the gallery first, then run:

    uv run --no-sync python examples/render_readme_banner.py

The default font is Inter Black, as used by mjsim. Supply --font if it is
installed under another name or path.
"""

from __future__ import annotations

import argparse
import bisect
import math
from pathlib import Path

from PIL import (
    Image,
    ImageChops,
    ImageDraw,
    ImageEnhance,
    ImageFilter,
    ImageFont,
    ImageOps,
)

SIZE = (1240, 250)
FRAMES = 60
FRAME_MS = 100
ORANGE = (255, 135, 76)
SOURCE_NAMES = (
    "cable-dynamics-warm.gif",
    "pusht-success.gif",
    "diffusion-noising-warm.gif",
)
# Keep gallery captions out of the wordmark.
SOURCE_CROPS = ((130, 20, 470, 320), (65, 75, 295, 305), (110, 100, 445, 267))


def load_clip(path: Path) -> list[Image.Image]:
    """Resample a looping GIF to the banner's frame rate, including holds."""
    image = Image.open(path)
    frames = []
    cumulative_ms = []
    elapsed = 0
    for index in range(image.n_frames):
        image.seek(index)
        frames.append(image.convert("RGB"))
        elapsed += image.info.get("duration", 100)
        cumulative_ms.append(elapsed)
    if not elapsed:
        raise ValueError(f"{path} has no frame duration")
    return [
        frames[bisect.bisect_right(cumulative_ms, (index * FRAME_MS) % elapsed)]
        for index in range(FRAMES)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font", default="Inter-Black.otf")
    parser.add_argument("--media-dir", type=Path, default=Path("docs/media"))
    parser.add_argument(
        "--output", type=Path, default=Path("docs/media/readme-banner.webp")
    )
    args = parser.parse_args()

    face = ImageFont.truetype(args.font, 210)
    mask = Image.new("L", SIZE)
    draw = ImageDraw.Draw(mask)
    bounds = draw.textbbox((0, 0), "mjxsim", font=face)
    width = bounds[2] - bounds[0]
    x = (SIZE[0] - width) // 2
    y = (220 - (bounds[3] - bounds[1])) // 2 - bounds[1]
    draw.text((x, y), "mjxsim", font=face, fill=255)
    outline = ImageChops.subtract(mask.filter(ImageFilter.MaxFilter(7)), mask)
    clips = [load_clip(args.media_dir / name) for name in SOURCE_NAMES]
    panel_width = math.ceil(width / len(clips))

    frames = []
    for index in range(FRAMES):
        footage = Image.new("RGB", SIZE, (23, 24, 28))
        # Fade the end of the sequence toward its beginning for a smooth loop.
        fade = max(0.0, (index - (FRAMES - 8)) / 8)
        for column, clip in enumerate(clips):
            frame = clip[index]
            if fade:
                frame = Image.blend(frame, clip[index - (FRAMES - 8)], fade)
            frame = frame.crop(SOURCE_CROPS[column])
            frame = ImageEnhance.Brightness(frame).enhance(1.15)
            panel = ImageOps.fit(
                frame, (panel_width, SIZE[1]), method=Image.Resampling.LANCZOS
            )
            footage.paste(panel, (x + column * panel_width, 0))
        banner = Image.new("RGBA", SIZE, (*ORANGE, 0))
        border = Image.new("RGBA", SIZE, (*ORANGE, 0))
        border.putalpha(outline)
        banner.alpha_composite(border)
        letters = footage.convert("RGBA")
        letters.putalpha(mask)
        banner.alpha_composite(letters)
        frames.append(banner)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        args.output,
        save_all=True,
        append_images=frames[1:],
        duration=FRAME_MS,
        loop=0,
        quality=92,
        method=4,
    )
    print(f"{args.output}: {args.output.stat().st_size / 1024:.0f} KiB")


if __name__ == "__main__":
    main()
