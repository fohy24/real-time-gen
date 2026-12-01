"""Tile images into one labelled contact sheet for quick review.

  python tools/contact_sheet.py out.png img1.png img2.png ... [--cols 4] [--width 320]
"""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw

ap = argparse.ArgumentParser()
ap.add_argument("out", type=Path)
ap.add_argument("images", type=Path, nargs="+")
ap.add_argument("--cols", type=int, default=4)
ap.add_argument("--width", type=int, default=320, help="tile width in px (height keeps aspect)")
args = ap.parse_args()

tiles = []
for p in args.images:
    im = Image.open(p).convert("RGB")
    h = round(im.height * args.width / im.width)
    tiles.append((p.stem, im.resize((args.width, h), Image.LANCZOS)))
tile_h = max(t.height for _, t in tiles)
rows = (len(tiles) + args.cols - 1) // args.cols
sheet = Image.new("RGB", (args.cols * args.width, rows * (tile_h + 18)), "white")
draw = ImageDraw.Draw(sheet)
for i, (name, im) in enumerate(tiles):
    x, y = (i % args.cols) * args.width, (i // args.cols) * (tile_h + 18)
    sheet.paste(im, (x, y + 18))
    draw.text((x + 4, y + 3), name, fill="black")
args.out.parent.mkdir(parents=True, exist_ok=True)
sheet.save(args.out)
print(args.out)
