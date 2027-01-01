"""Tiny nearest-neighbour pixel canvas used by the Sloth asset generator."""

from __future__ import annotations

from PIL import Image


PALETTE = {
    ".": None,
    "K": (27, 23, 20, 255),       # ink outline
    "D": (63, 52, 42, 255),       # deep fur
    "F": (140, 115, 86, 255),     # fur
    "L": (176, 137, 98, 255),     # light fur
    "C": (232, 212, 176, 255),    # cream face
    "M": (90, 70, 54, 255),       # eye mask
    "H": (201, 163, 106, 255),    # honey claw / tool
    "R": (196, 90, 40, 255),      # ember
    "S": (240, 196, 90, 255),     # star gold
    "W": (246, 240, 228, 255),    # highlight
    "T": (47, 106, 102, 255),     # listening teal
    "A": (163, 59, 50, 255),      # error
    "N": (92, 84, 74, 255),       # muted
    "P": (244, 239, 230, 255),    # paper
    "I": (20, 18, 16, 255),       # night
}


class Pix:
    def __init__(self, w: int, h: int):
        self.w = w
        self.h = h
        self.g = [["." for _ in range(w)] for _ in range(h)]

    def set(self, x: int, y: int, c: str) -> None:
        if 0 <= x < self.w and 0 <= y < self.h and c != ".":
            self.g[y][x] = c

    def get(self, x: int, y: int) -> str:
        if 0 <= x < self.w and 0 <= y < self.h:
            return self.g[y][x]
        return "."

    def stamp(self, rows: list[str], ox: int = 0, oy: int = 0, remap: dict | None = None) -> None:
        remap = remap or {}
        for y, row in enumerate(rows):
            for x, ch in enumerate(row):
                ch = remap.get(ch, ch)
                if ch != ".":
                    self.set(ox + x, oy + y, ch)

    def fill_circle(self, cx: float, cy: float, r: float, c: str) -> None:
        r2 = r * r
        for y in range(self.h):
            for x in range(self.w):
                if (x + 0.5 - cx) ** 2 + (y + 0.5 - cy) ** 2 <= r2:
                    self.set(x, y, c)

    def ring(self, cx: float, cy: float, r: float, c: str, thickness: float = 1.0) -> None:
        outer = (r + thickness * 0.5) ** 2
        inner = max(0.0, r - thickness * 0.5) ** 2
        for y in range(self.h):
            for x in range(self.w):
                d = (x + 0.5 - cx) ** 2 + (y + 0.5 - cy) ** 2
                if inner <= d <= outer:
                    self.set(x, y, c)

    def hline(self, x0: int, x1: int, y: int, c: str) -> None:
        if x0 > x1:
            x0, x1 = x1, x0
        for x in range(x0, x1 + 1):
            self.set(x, y, c)

    def vline(self, x: int, y0: int, y1: int, c: str) -> None:
        if y0 > y1:
            y0, y1 = y1, y0
        for y in range(y0, y1 + 1):
            self.set(x, y, c)

    def rect(self, x0: int, y0: int, x1: int, y1: int, c: str) -> None:
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                self.set(x, y, c)

    def outline_from(self, src: str, dst: str = "K") -> None:
        marks = []
        for y in range(self.h):
            for x in range(self.w):
                if self.g[y][x] != src and self.g[y][x] != ".":
                    continue
                if self.g[y][x] == ".":
                    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nx, ny = x + dx, y + dy
                        if 0 <= nx < self.w and 0 <= ny < self.h and self.g[ny][nx] not in (".", dst):
                            marks.append((x, y))
                            break
        for x, y in marks:
            self.g[y][x] = dst

    def to_image(self, scale: int = 1) -> Image.Image:
        img = Image.new("RGBA", (self.w, self.h), (0, 0, 0, 0))
        px = img.load()
        for y in range(self.h):
            for x in range(self.w):
                col = PALETTE.get(self.g[y][x])
                if col:
                    px[x, y] = col
        if scale != 1:
            img = img.resize((self.w * scale, self.h * scale), Image.NEAREST)
        return img

    def copy(self) -> "Pix":
        other = Pix(self.w, self.h)
        other.g = [row[:] for row in self.g]
        return other
