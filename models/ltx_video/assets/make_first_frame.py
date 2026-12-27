#!/usr/bin/env python3
# ===- make_first_frame.py - The first frame of the New Year clip ---------===//
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# ===----------------------------------------------------------------------===//
#
# Draws first_frame.png, an original scene made only of the shapes below: a
# golden chip on a dark blue circuit board at night, its traces running to the
# horizon, the first sparks of a firework in the sky. The upper part is left
# free for the title. No third-party image or logo is used.
#
#   python3 make_first_frame.py --font <bold sans .ttf> -o first_frame.png
#
# ===----------------------------------------------------------------------===//

import argparse
import math

import cairo
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

SS = 4  # supersampling
TEX = 4096  # board texture, TEX pixels for 2 * EXTENT board units
EXTENT = 16.0


class Camera:
    """A pinhole camera above the board (y = 0), looking along +z."""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.pos = np.array([0.0, 3.5, -12.0])
        self.pitch = math.radians(12.0)
        self.f = 0.98 * w

    def project(self, p):
        x, y, z = np.asarray(p, dtype=float) - self.pos
        c, s = math.cos(self.pitch), math.sin(self.pitch)
        depth = z * c - y * s
        up = y * c + z * s
        return (
            self.w / 2 + self.f * x / depth,
            self.h * 0.27 + self.f * (math.tan(self.pitch) - up / depth),
        )


def homography(src, dst):
    """The 3 x 3 map taking the 4 points src to dst."""
    rows = []
    for (x, y), (u, v) in zip(src, dst):
        rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y, -u])
        rows.append([0, 0, 0, x, y, 1, -v * x, -v * y, -v])
    return np.linalg.svd(np.array(rows, dtype=float))[2][-1].reshape(3, 3)


def warp(tex, corners, size):
    """tex (float RGBA) drawn on the image quad `corners` (tl tr br bl)."""
    h, w = tex.shape[:2]
    m = homography(corners, [(0, 0), (w, 0), (w, h), (0, h)])
    yy, xx = np.mgrid[0 : size[1], 0 : size[0]]
    q = np.stack([xx + 0.5, yy + 0.5, np.ones_like(xx)], -1) @ m.T
    front = np.sign(m[2] @ [*np.mean(corners, 0), 1])
    with np.errstate(divide="ignore", invalid="ignore"):
        u, v = q[..., 0] / q[..., 2] - 0.5, q[..., 1] / q[..., 2] - 0.5
    ok = (
        (q[..., 2] * front > 0)
        & (u >= 0)
        & (v >= 0)
        & (u < w - 1)
        & (v < h - 1)
    )
    u, v = np.where(ok, u, 0), np.where(ok, v, 0)
    x0, y0 = u.astype(int), v.astype(int)
    fx, fy = (u - x0)[..., None], (v - y0)[..., None]
    out = (
        tex[y0, x0] * (1 - fx) * (1 - fy)
        + tex[y0, x0 + 1] * fx * (1 - fy)
        + tex[y0 + 1, x0] * (1 - fx) * fy
        + tex[y0 + 1, x0 + 1] * fx * fy
    )
    return out * ok[..., None]


def surface(w, h, draw):
    s = cairo.ImageSurface(cairo.FORMAT_ARGB32, w, h)
    draw(cairo.Context(s))
    a = np.ndarray((h, w, 4), np.uint8, s.get_data()).astype(np.float32) / 255
    return a[..., [2, 1, 0, 3]].copy()  # premultiplied RGBA


def over(dst, src):
    return dst * (1 - src[..., 3:]) + src[..., :3]


def blur(img, radius):
    chans = [
        Image.fromarray(img[..., c].astype(np.float32), "F")
        for c in range(img.shape[2])
    ]
    small = [c.resize((c.width // 4, c.height // 4), Image.BOX) for c in chans]
    out = []
    for c, s in zip(chans, small):
        a = np.asarray(s)
        r = max(1, int(radius / 4))
        k = np.exp(-0.5 * (np.arange(-3 * r, 3 * r + 1) / r) ** 2)
        k /= k.sum()
        a = np.apply_along_axis(np.convolve, 0, a, k, "same")
        a = np.apply_along_axis(np.convolve, 1, a, k, "same")
        out.append(
            np.asarray(
                Image.fromarray(a.astype(np.float32), "F").resize(
                    c.size, Image.BICUBIC
                )
            )
        )
    return np.stack(out, -1)


CHIP = 1.75  # half side of the package


def traces(rng):
    """Polylines (board units) from the pins of the chip to the board edge."""
    lines = []
    pins = 11
    for side in range(4):
        for i in range(pins):
            t = (i - (pins - 1) / 2) / ((pins - 1) / 2)
            a = t * CHIP * 0.86
            fan = t * abs(t)
            r1 = CHIP + 0.5 + 1.1 * (1 - abs(t))
            r2 = r1 + 2.2 + 1.6 * abs(t) + rng.uniform(0, 0.5)
            off = a + math.copysign(r2 - r1, t) * (0.25 + 0.75 * abs(fan))
            pts = [(a, CHIP), (a, r1), (off, r2)]
            end = EXTENT * (
                1.0 if rng.random() < 0.72 else rng.uniform(0.4, 0.8)
            )
            if end > r2 + 0.5:
                mid = rng.uniform(r2, end)
                step = rng.choice([-0.6, 0.0, 0.6])
                pts += [
                    (off, mid),
                    (off + step, mid + abs(step)),
                    (off + step, end),
                ]
            c, s = [(1, 0), (0, 1), (-1, 0), (0, -1)][side]
            lines.append([(x * c - y * s, x * s + y * c) for x, y in pts])
    return lines


def board_textures(rng):
    lines = traces(rng)
    k = TEX / (2 * EXTENT)
    extra = []
    for _ in range(150):
        x, y = rng.uniform(-EXTENT, EXTENT, 2)
        if max(abs(x), abs(y)) < CHIP + 2.2:
            continue
        d = rng.integers(0, 4)
        dx, dy = [(1, 0), (0, 1), (-1, 0), (0, -1)][d]
        n1, n2 = rng.uniform(0.6, 2.6, 2)
        extra.append(
            [
                (x, y),
                (x + dx * n1, y + dy * n1),
                (
                    x + dx * (n1 + 0.5) + dy * 0.5,
                    y + dy * (n1 + 0.5) + dx * 0.5,
                ),
                (
                    x + dx * (n1 + 0.5 + n2) + dy * 0.5,
                    y + dy * (n1 + 0.5 + n2) + dx * 0.5,
                ),
            ]
        )

    def path(ctx, pts):
        ctx.move_to(*pts[0])
        for p in pts[1:]:
            ctx.line_to(*p)

    def setup(ctx):
        ctx.scale(k, k)
        ctx.translate(EXTENT, EXTENT)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)

    def draw_board(ctx):
        setup(ctx)
        ctx.set_source_rgb(0.012, 0.032, 0.085)
        ctx.paint()
        ctx.set_line_width(0.13)
        for pts in extra:
            ctx.set_source_rgb(0.03, 0.085, 0.19)
            path(ctx, pts)
            ctx.stroke()
            for p in (pts[0], pts[-1]):
                ctx.arc(*p, 0.14, 0, 7)
                ctx.fill()
        for pts in lines:
            ctx.set_source_rgb(0.62, 0.36, 0.10)
            ctx.set_line_width(0.115)
            path(ctx, pts)
            ctx.stroke()
        for pts in lines:
            if max(map(abs, pts[-1])) < EXTENT * 0.95:
                ctx.set_source_rgb(0.75, 0.47, 0.15)
                ctx.arc(*pts[-1], 0.19, 0, 7)
                ctx.fill()
                ctx.set_source_rgb(0.01, 0.02, 0.05)
                ctx.arc(*pts[-1], 0.08, 0, 7)
                ctx.fill()

    def draw_glow(ctx):
        setup(ctx)
        for pts in lines:
            ctx.set_source_rgba(1.0, 0.60, 0.18, 0.55)
            ctx.set_line_width(0.06)
            path(ctx, pts)
            ctx.stroke()
        for pts in lines:
            # pulses of light on their way to the chip
            seg = [np.array(p) for p in pts]
            for _ in range(2):
                i = rng.integers(1, len(seg))
                t = rng.random()
                a = seg[i - 1] * (1 - t) + seg[i] * t
                d = seg[i] - seg[i - 1]
                n = np.linalg.norm(d)
                if n < 1e-6:
                    continue
                b = a + d / n * min(0.7, n * (1 - t))
                g = cairo.LinearGradient(*a, *b)
                g.add_color_stop_rgba(0, 1, 0.95, 0.75, 1)
                g.add_color_stop_rgba(1, 1, 0.65, 0.2, 0)
                ctx.set_source(g)
                ctx.set_line_width(0.13)
                ctx.move_to(*a)
                ctx.line_to(*b)
                ctx.stroke()

    return surface(TEX, TEX, draw_board), surface(TEX, TEX, draw_glow)


def chip_top(font_path):
    n = 1024

    def draw(ctx):
        g = cairo.LinearGradient(0, 0, n, n)
        g.add_color_stop_rgb(0.0, 0.98, 0.80, 0.42)
        g.add_color_stop_rgb(0.45, 0.80, 0.55, 0.20)
        g.add_color_stop_rgb(0.55, 0.90, 0.66, 0.28)
        g.add_color_stop_rgb(1.0, 0.55, 0.33, 0.10)
        ctx.set_source(g)
        ctx.paint()
        for inset, w, c in (
            (26, 10, (1.0, 0.90, 0.62)),
            (92, 7, (0.38, 0.21, 0.05)),
        ):
            ctx.set_source_rgb(*c)
            ctx.set_line_width(w)
            ctx.rectangle(inset, inset, n - 2 * inset, n - 2 * inset)
            ctx.stroke()
        g = cairo.LinearGradient(0, 200, n, 824)
        g.add_color_stop_rgb(0, 0.05, 0.09, 0.20)
        g.add_color_stop_rgb(1, 0.02, 0.04, 0.11)
        ctx.set_source(g)
        ctx.rectangle(150, 150, n - 300, n - 300)
        ctx.fill_preserve()
        ctx.set_source_rgb(1.0, 0.82, 0.45)
        ctx.set_line_width(9)
        ctx.stroke()
        ctx.arc(205, n - 205, 20, 0, 7)
        ctx.fill()

    tex = surface(n, n, draw)
    label = Image.new("L", (n, n), 0)
    d = ImageDraw.Draw(label)
    font = ImageFont.truetype(font_path, 168)
    d.text((n / 2, n / 2), "RISC-V", font=font, fill=255, anchor="mm")
    # the far half of the top is foreshortened: stretch the letters along it
    box = label.crop((0, n // 2 - 110, n, n // 2 + 110)).resize((n, 400))
    label.paste(0, (0, 0, n, n))
    label.paste(box, (0, n // 2 - 200))
    a = np.asarray(label, np.float32)[..., None] / 255
    tex[..., :3] = tex[..., :3] * (1 - a) + np.array([1.0, 0.86, 0.52]) * a
    return tex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--font", required=True)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--height", type=int, default=288)
    ap.add_argument("-o", "--output", default="first_frame.png")
    args = ap.parse_args()

    w, h = args.width * SS, args.height * SS
    rng = np.random.default_rng(2027)
    cam = Camera(w, h)
    size = (w, h)

    # Sky: a night gradient, a glow at the horizon, stars.
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    horizon = cam.project((0, 0, EXTENT))[1]  # far edge of the board
    t = np.clip(yy / horizon, 0, 1)[..., None]
    img = (1 - t) * np.array([0.006, 0.012, 0.045]) + t * np.array(
        [0.022, 0.050, 0.150]
    )
    glow = np.exp(-(((yy - horizon) / (0.10 * h)) ** 2))[..., None]
    img = img + glow * np.array([0.10, 0.075, 0.12])
    for _ in range(150):
        x, y = rng.uniform(0, w), rng.uniform(0, horizon * 0.95)
        r = rng.uniform(0.8, 2.0)
        b = rng.uniform(0.15, 0.6)
        x0, y0 = int(max(x - 8, 0)), int(max(y - 8, 0))
        sy, sx = yy[y0 : y0 + 17, x0 : x0 + 17], xx[y0 : y0 + 17, x0 : x0 + 17]
        img[y0 : y0 + 17, x0 : x0 + 17] += (
            b * np.exp(-((sx - x) ** 2 + (sy - y) ** 2) / (2 * r * r))
        )[..., None]

    # Board.
    tex, light = board_textures(rng)
    near, far = -9.0, EXTENT
    crop = slice(0, int((far - near) / (2 * EXTENT) * TEX))
    quad = [
        cam.project(p)
        for p in (
            (-EXTENT, 0, far),
            (EXTENT, 0, far),
            (EXTENT, 0, near),
            (-EXTENT, 0, near),
        )
    ]
    # texture row 0 is the far edge
    board = warp(tex[crop], quad, size)
    lit = warp(light[crop], quad, size)
    edge = cam.project((0, 0, far))[1]
    haze = np.clip((yy - edge) / (0.16 * h), 0, 1)[..., None]
    board[..., :3] *= 0.35 + 0.65 * haze
    lit *= 0.45 + 0.55 * haze
    img = over(img, board)

    # Chip: contact shadow, pins, front face, top face.
    ht = 0.55
    c = CHIP

    def quad3(points):
        return [cam.project(p) for p in points]

    shadow = np.zeros((h, w, 1), np.float32)
    im = Image.new("L", size, 0)
    ImageDraw.Draw(im).polygon(
        quad3(
            [
                (-c - 0.25, 0, c + 0.2),
                (c + 0.25, 0, c + 0.2),
                (c + 0.3, 0, -c - 0.35),
                (-c - 0.3, 0, -c - 0.35),
            ]
        ),
        fill=255,
    )
    shadow = np.asarray(im, np.float32)[..., None] / 255
    img *= 1 - 0.8 * blur(shadow, 14)

    pins = Image.new("RGBA", size, 0)
    d = ImageDraw.Draw(pins)
    for i in range(11):
        x = (i - 5) / 5 * c * 0.86
        d.polygon(
            quad3(
                [
                    (x - 0.085, 0.20, -c),
                    (x + 0.085, 0.20, -c),
                    (x + 0.085, 0.0, -c - 0.32),
                    (x - 0.085, 0.0, -c - 0.32),
                ]
            ),
            fill=(236, 178, 84, 255),
        )
    p = np.asarray(pins, np.float32) / 255
    p[..., :3] *= p[..., 3:]
    img = over(img, p)

    def front(ctx):
        g = cairo.LinearGradient(0, 0, 0, 128)
        g.add_color_stop_rgb(0, 0.74, 0.47, 0.16)
        g.add_color_stop_rgb(1, 0.24, 0.12, 0.03)
        ctx.set_source(g)
        ctx.paint()

    img = over(
        img,
        warp(
            surface(1024, 128, front),
            quad3([(-c, ht, -c), (c, ht, -c), (c, 0.06, -c), (-c, 0.06, -c)]),
            size,
        ),
    )
    top = warp(
        chip_top(args.font),
        quad3([(-c, ht, c), (c, ht, c), (c, ht, -c), (-c, ht, -c)]),
        size,
    )
    img = over(img, top)
    lit *= 1 - np.clip(top[..., 3:] * 2, 0, 1)

    # A first small firework, and sparks rising from the chip.
    fire = np.zeros((h, w, 3), np.float32)

    def streak(p0, p1, color, width):
        n = max(2, int(math.dist(p0, p1) / 1.5))
        for j in range(n):
            s = j / (n - 1)
            x, y = p0[0] * (1 - s) + p1[0] * s, p0[1] * (1 - s) + p1[1] * s
            r = width * (0.5 + 0.8 * s)
            x0, y0 = int(x - 9), int(y - 9)
            if not (0 <= x0 < w - 19 and 0 <= y0 < h - 19):
                continue
            sy, sx = (
                yy[y0 : y0 + 19, x0 : x0 + 19],
                xx[y0 : y0 + 19, x0 : x0 + 19],
            )
            g = np.exp(-((sx - x) ** 2 + (sy - y) ** 2) / (2 * r * r))
            fire[y0 : y0 + 19, x0 : x0 + 19] = np.maximum(
                fire[y0 : y0 + 19, x0 : x0 + 19],
                g[..., None] * np.array(color) * (0.12 + 0.88 * s**1.5),
            )

    for cx, cy, rad, n, col in (
        (0.235, 0.215, 0.150, 34, (1.0, 0.26, 0.16)),
        (0.780, 0.180, 0.125, 30, (1.0, 0.74, 0.28)),
    ):
        x0, y0 = cx * w, cy * h
        for i in range(n):
            a = 2 * math.pi * (i + rng.uniform(-0.25, 0.25)) / n
            r = rad * h * rng.uniform(0.72, 1.0)
            dx, dy = math.cos(a) * r, math.sin(a) * r
            streak(
                (x0 + 0.18 * dx, y0 + 0.18 * dy),
                (x0 + dx, y0 + dy + 0.03 * h * rng.uniform(0, 1)),
                col,
                1.5 * SS / 4,
            )
    cx, cy = cam.project((0, ht, 0.4))
    for _ in range(46):
        a = rng.normal(0, 0.34)
        r = h * rng.uniform(0.06, 0.34)
        x, y = cx + math.sin(a) * r * 0.9, cy - math.cos(a) * r
        streak((x, y + rng.uniform(4, 16)), (x, y), (1.0, 0.72, 0.28), 1.7)

    light_all = lit[..., :3] * 0.9 + fire
    bloom = blur(light_all, 7) * 0.9 + blur(light_all, 26) * 0.9
    bright = np.clip(img - 0.55, 0, None)
    img = img + light_all + bloom + 0.5 * blur(bright, 16)
    rad2 = ((xx - w / 2) / w) ** 2 + ((yy - h * 0.55) / h) ** 2
    img *= (1 - 0.55 * rad2)[..., None]

    img = 1 - np.exp(-1.35 * np.clip(img, 0, None))  # filmic shoulder
    img = np.clip(img, 0, 1) ** (1 / 1.35)
    out = Image.fromarray((img * 255 + 0.5).astype(np.uint8))
    out = out.resize((args.width, args.height), Image.LANCZOS)
    out.filter(ImageFilter.UnsharpMask(0.6, 40, 0)).save(args.output)
    print(f"wrote {args.output} ({args.width}x{args.height})")


if __name__ == "__main__":
    main()
