"""Draws the profile README in one-bit pixels: a red sun over water, and the name standing on it.

    python scripts/build_profile.py --fonts <folder with GeistPixel-Square.woff2 and GeistMono-Regular.ttf>

Needs numpy, Pillow, fontTools and brotli. Both fonts are under the SIL Open Font License; their text
is drawn into the pictures, so a reader's browser loads no font. Writes to assets/, each in a wide
version and a narrow one for phones:
    hero.gif     the scene, looping, and hero.png, one still frame for reduced motion
    about.svg    fields, results and tools
    portfolio.svg   the button
"""
import argparse
from pathlib import Path

import numpy as np
from fontTools.pens.recordingPen import DecomposingRecordingPen
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont
from PIL import Image

OUT = Path(__file__).resolve().parent.parent / "assets"
BLACK, PAPER, RED, MUTED = "#08080a", "#f3f1eb", "#ff4a4a", "#a6a29a"
PIXEL = 38  # font units in one pixel of Geist Pixel
BAYER = np.array([[0, 32, 8, 40, 2, 34, 10, 42], [48, 16, 56, 24, 50, 18, 58, 26],
                  [12, 44, 4, 36, 14, 46, 6, 38], [60, 28, 52, 20, 62, 30, 54, 22],
                  [3, 35, 11, 43, 1, 33, 9, 41], [51, 19, 59, 27, 49, 17, 57, 25],
                  [15, 47, 7, 39, 13, 45, 5, 37], [63, 31, 55, 23, 61, 29, 53, 21]])


def screen(h, w):
    """The dither threshold of each cell, 0 to 1."""
    return (np.tile(BAYER, (h // 8 + 1, w // 8 + 1))[:h, :w] + .5) / 64


class Face:
    def __init__(self, path):
        self.font = TTFont(path)
        self.glyphs, self.cmap = self.font.getGlyphSet(), self.font.getBestCmap()
        self.upm = self.font["head"].unitsPerEm

    def width(self, text, size):
        return sum(self.glyphs[self.cmap[ord(c)]].width for c in text) * size / self.upm

    def bitmap(self, text, rows_up, rows_down):
        """A pixel font's text as cells: True where a pixel is lit, sampled at each pixel's centre."""
        parts, x = [], 0
        for c in text:
            g = self.glyphs[self.cmap[ord(c)]]
            pen = DecomposingRecordingPen(self.glyphs)
            g.draw(pen)
            edges, start, last = [], None, None
            for op, a in pen.value:
                if op == "moveTo":
                    start = last = a[0]
                elif op == "lineTo":
                    edges.append((last, a[0]))
                    last = a[0]
                elif op == "closePath":
                    edges.append((last, start))
            cells = np.zeros((rows_up + rows_down, round(g.width / PIXEL)), bool)
            for j in range(cells.shape[0]):
                cy = (rows_up - j - .5) * PIXEL
                for i in range(cells.shape[1]):
                    cx = (i + .5) * PIXEL
                    turn = sum((1 if y1 > y0 else -1) for (x0, y0), (x1, y1) in edges
                               if x0 == x1 and x0 > cx and min(y0, y1) < cy < max(y0, y1))
                    cells[j, i] = turn != 0
            parts.append(cells)
        return np.hstack(parts)


# ---------- The scene ----------

def scene(pixel, narrow):
    w, h, horizon, scale = (120, 104, 62, 1) if narrow else (282, 146, 86, 2)
    sun_x, sun_y, radius = (76, 38, 31) if narrow else (206, 60, 50)
    left = 11 if narrow else 11
    name = pixel.bitmap("ArWang", 19, 4).repeat(scale, 0).repeat(scale, 1)
    base = 19 * scale
    top = horizon - base
    yy, xx = np.mgrid[0:h, 0:w].astype(float)
    dither, frames, count = screen(h, w), [], 36
    letters = np.zeros((h, w), bool)
    letters[top:top + name.shape[0], left:left + name.shape[1]] = name
    halo = letters.copy()
    for dy in range(-scale, scale + 1):
        for dx in range(-scale, scale + 1):
            halo |= np.roll(letters, (dy, dx), (0, 1))
    k = 50 / radius
    for f in range(count):
        t = 2 * np.pi * f / count
        dx, dy = (xx - sun_x) * k, (yy - sun_y) * k
        r = np.hypot(dx, dy)
        bands = np.maximum(0, np.sin(dy * .42 - t)) * .55 * (dy > -8)
        sky = np.where(r < 50, 1.02 - (dy + 50) / 150 - bands, np.maximum(0, .34 - (r - 50) / 150) + .02)
        p = np.clip((yy - horizon) / (h - horizon), 0, 1)
        wave = np.sin(dx * .05 / (p + .25) + np.sin(yy * 1.9 + t) * 2.2) + np.sin(yy * 2.7 - 2 * t)
        sea = np.maximum(0, .72 - np.abs(dx) / (46 + p * 70)) * (.62 + .38 * wave) + .05 * wave * (1 - p)
        red = np.where(yy < horizon, sky, sea) > dither
        # The name's reflection: the same letters upside down, each row pushed sideways by the water.
        mirror = np.zeros((h, w))
        for y in range(horizon, h):
            depth = y - horizon
            src = horizon - 1 - depth
            if src < top:
                break
            push = round((.4 + depth / base * 1.9) * scale * .8 * np.sin(depth * 1.15 / scale ** .5 + t)
                         + .5 * np.sin(depth * 2.3 - t))
            mirror[y] = np.roll(letters[src], push) * (.8 - .72 * depth / base)
        frame = np.zeros((h, w), np.uint8)
        frame[red] = 1
        frame[mirror > 0] = 0
        frame[mirror > dither] = 2
        frame[halo] = 0
        frame[letters] = 2
        frames.append(frame)
    colours = sum(([int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in (BLACK, RED, PAPER)), [])
    zoom = 9 if narrow else 6

    def picture(cells):
        im = Image.fromarray(cells.repeat(zoom, 0).repeat(zoom, 1), "P")
        im.putpalette(colours)
        return im

    images, tail = [picture(f) for f in frames], "-phone" if narrow else ""
    images[0].save(OUT / f"hero{tail}.gif", save_all=True, append_images=images[1:], duration=110, loop=0,
                   optimize=False, disposal=1)
    images[0].save(OUT / f"hero{tail}.png", optimize=True)


# ---------- The panels ----------

class Panel:
    def __init__(self, pixel, mono, narrow):
        self.pixel, self.mono, self.narrow = pixel, mono, narrow
        self.w, self.m = (400, 36) if narrow else (846, 33)
        self.body, self.defs, self.known, self.too_long = [], [], {}, []

    def text(self, face, s, x, y, size, fill):
        """Draws s from x on the baseline y. A pixel-face size is the px of one font pixel."""
        if face is self.pixel:
            size = size * face.upm / PIXEL
        width = face.width(s, size)
        if x + width > self.w - 14:
            self.too_long.append(f"{s!r} is {x + width - self.w + 14:.0f} px too long at {self.w} px")
        k, cx, uses = size / face.upm, 0, []
        for c in s:
            g = self.cmap_name(face, c)
            if g:
                uses.append(f'<use href="#{g}" x="{cx}"/>')
            cx += face.glyphs[face.cmap[ord(c)]].width
        self.body.append(f'<g fill="{fill}" transform="translate({x:g} {y:g}) scale({k:.5f})">{"".join(uses)}</g>')
        return x + width

    def cmap_name(self, face, c):
        key = (id(face), c)
        if key not in self.known:
            pen = SVGPathPen(face.glyphs, ntos=lambda v: f"{round(v)}")
            face.glyphs[face.cmap[ord(c)]].draw(TransformPen(pen, (1, 0, 0, -1, 0, 0)))
            d = pen.getCommands()
            self.known[key] = f"g{len(self.known)}" if d else None
            if d:
                self.defs.append(f'<path id="{self.known[key]}" d="{d}"/>')
        return self.known[key]

    def cells(self, value, x, y, size, fill):
        """Dithers an array of 0 to 1 and draws the lit cells, runs of them joined."""
        lit, d = value > screen(*value.shape), []
        for j, row in enumerate(lit):
            i = 0
            while i < len(row):
                if row[i]:
                    n = i
                    while n < len(row) and row[n]:
                        n += 1
                    d.append(f"M{x + i * size:g} {y + j * size:g}h{(n - i) * size:g}v{size:g}h-{(n - i) * size:g}z")
                    i = n
                i += 1
        self.body.append(f'<path fill="{fill}" shape-rendering="crispEdges" d="{"".join(d)}"/>')

    def save(self, name, h, label):
        if self.too_long:
            raise SystemExit("\n".join(self.too_long))
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {h:g}" width="{self.w}" height="{h:g}" '
               f'role="img" aria-label="{label}"><title>{label}</title><defs>{"".join(self.defs)}</defs>'
               f'<rect width="{self.w}" height="{h:g}" fill="{BLACK}"/>{"".join(self.body)}</svg>\n')
        (OUT / f"{name}{'-phone' if self.narrow else ''}.svg").write_text(svg, encoding="utf-8", newline="\n")


FIELDS = [("Offensive security", ["Finding what others miss,", "before someone else does."],
           ["Web and API", "Network and Active Directory", "Binary exploitation"]),
          ("AI security", ["Attacking and defending systems", "built on LLMs and agents."],
           ["Prompt injection", "Tool abuse", "Agent permissions"])]
# Placements as the certificates state them; the site's Hall of Fame has the proof.
RESULTS = [("1st place", "Informatics MSU Hackathon 2026"), ("16th of 1,149", "ASEAN StarQuest CTF 2026"),
           ("2nd runner-up", "Super AI Engineer S6 Hackathon")]
TOOLS = [("Tools", "Burp Suite, Kali Linux, Nmap, Nuclei, sqlmap, Wireshark, Ghidra, Semgrep, Playwright"),
         ("Code", "Python, Go, TypeScript, Bash, PowerShell"),
         ("Stack", "Next.js, React, Node.js, PostgreSQL, Docker, AWS, Cloudflare, Linux")]


def wrap(face, text, size, room):
    lines, row = [], ""
    for word in text.split(" "):
        trial = f"{row} {word}".strip()
        if row and face.width(trial, size) > room:
            lines.append(row)
            trial = word
        row = trial
    return lines + [row]


def about(pixel, mono, narrow):
    p = Panel(pixel, mono, narrow)
    m, size, lead = p.m, 15 if narrow else 16, 22 if narrow else 24
    y = 44 if narrow else 56
    column = m if narrow else 438
    for i, (title, lines, topics) in enumerate(FIELDS):
        x, ty = (m, y) if narrow else (column if i else m, 56)
        p.text(pixel, title, x, ty, 1, PAPER)
        for j, s in enumerate(lines):
            p.text(mono, s, x, ty + 32 + j * lead, size, MUTED)
        for j, s in enumerate(topics):
            by = ty + 32 + 2 * lead + 14 + j * (lead + 3)
            p.body.append(f'<rect x="{x}" y="{by - 9}" width="8" height="8" fill="{RED}"/>')
            p.text(mono, s, x + 20, by, size, PAPER)
        y = ty + 32 + 2 * lead + 14 + 2 * (lead + 3) + (56 if narrow else 72)
    for place, event in RESULTS:
        p.text(pixel, place, m, y, 1, RED)
        if narrow:
            p.text(mono, event, m, y + 25, size, PAPER)
            y += 66
        else:
            p.text(mono, event, column, y - 2, size, PAPER)
            y += 44
    y += 8 if narrow else 28
    for title, items in TOOLS:
        x = m if narrow else 150
        p.text(pixel, title, m, y, .75, PAPER)
        if narrow:
            y += 26
        rows = wrap(mono, items, size, p.w - x - 30)
        for j, s in enumerate(rows):
            p.text(mono, s, x, y - (0 if narrow else 1) + j * lead, size, MUTED)
        y += (len(rows) - 1) * lead + (42 if narrow else 40)
    label = (" ".join(f"{t}: {', '.join(topics)}." for t, _, topics in FIELDS) + " Results: "
             + "; ".join(f"{a}, {b}" for a, b in RESULTS) + ". " + " ".join(f"{a}: {b}." for a, b in TOOLS))
    p.save("about", y - (14 if narrow else 10), label)


def portfolio(pixel, mono, narrow):
    p = Panel(pixel, mono, narrow)
    size, rows = (4, 28) if narrow else (3, 42)
    cols = p.w // size
    # Solid on the left, where the words are, and dissolving to the right.
    x = np.linspace(0, 1, cols)
    p.cells(np.tile(np.clip(1.05 - np.maximum(0, x - (.7 if narrow else .52)) * (3.4 if narrow else 2.3), 0, 1.05),
                    (rows, 1)), 0, 0, size, RED)
    h = rows * size
    p.text(pixel, "Portfolio", p.m, h / 2 + (6 if narrow else 14), 1.5 if narrow else 2, BLACK)
    p.text(mono, "arwang.pages.dev", p.m, h / 2 + (32 if narrow else 42), 15 if narrow else 17, BLACK)
    arrow = np.array([[c == "#" for c in r] for r in
                      ("..########", "..########", "......####", ".....#####", "....###.##", "...###..##",
                       "..###...##", ".###......", "###.......", "##........")], float)
    a = 3 if narrow else 5
    ax, ay = p.w - p.m - 10 * a, h / 2 - 5 * a
    p.body.append(f'<rect x="{ax - 2 * a:g}" y="{ay - 2 * a:g}" width="{14 * a}" height="{14 * a}" fill="{BLACK}"/>')
    p.cells(arrow * 2, ax, ay, a, PAPER)
    p.save("portfolio", h, "Open my portfolio, arwang.pages.dev")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fonts", required=True, type=Path)
    fonts = ap.parse_args().fonts
    pixel, mono = Face(fonts / "GeistPixel-Square.woff2"), Face(fonts / "GeistMono-Regular.ttf")
    for narrow in (False, True):
        scene(pixel, narrow)
        about(pixel, mono, narrow)
        portfolio(pixel, mono, narrow)


if __name__ == "__main__":
    main()
