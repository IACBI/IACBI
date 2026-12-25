"""Draws one line of the README: lettering that gives off smoke, as a seamless animated WebP."""
from pathlib import Path
from zlib import crc32

import cv2
import matplotlib
import numpy as np
from numba import njit, prange
from PIL import Image, ImageDraw, ImageFont

WIDTH, ROW, FOOT = 1280, 132, 176
FRAMES, FRAME_MS = 132, 40
STILL = 44
PAPER = np.array([238, 236, 232], np.float32)
RED = np.array([226, 14, 14], np.float32)
FONT = str(Path(matplotlib.get_data_path(), "fonts/ttf/STIXGeneralItalic.ttf"))
SIZE, MAX_TEXT = 72, 1130
SS = 3
LIFE, RELEASES = 74, 4
FLOWS = 5


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def star(cx, cy, r):
    angle = -np.pi / 2 + np.arange(10) * np.pi / 5
    radius = np.where(np.arange(10) % 2, r * .42, r)
    return [(cx + q * np.cos(a), cy + q * np.sin(a)) for q, a in zip(radius, angle)]


def fill_star(mask, x0, x1, part):
    """Fill the star between columns x0 and x1 by area; the rest is an outline over a dim fill."""
    if part >= 1:
        return
    area = np.cumsum(mask[:, x0:x1].sum(0, dtype=np.float64))
    cut = x0 + int(np.searchsorted(area, area[-1] * max(part, 0)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(1.5 * SS) + 1,) * 2)
    line = mask - cv2.erode(mask, kernel)
    mask[:, cut:x1] = np.maximum(mask[:, cut:x1] * .16, line[:, cut:x1] * .62).astype(np.uint8)


def lettering(height, label, rating):
    """Masks of the paper-coloured and the red lettering, 0 to 1."""
    paper = Image.new("L", (WIDTH * SS, height * SS))
    red = Image.new("L", paper.size)
    draw, middle = ImageDraw.Draw(paper), height * SS / 2
    font = ImageFont.truetype(FONT, SIZE * SS)
    if rating is None:
        width = draw.textlength(label, font)
        if width > MAX_TEXT * SS:
            font = ImageFont.truetype(FONT, int(SIZE * SS * MAX_TEXT * SS / width))
        draw.text((WIDTH * SS / 2, middle), label, 255, font, "mm")
    else:
        score, reviews = rating
        small = ImageFont.truetype(FONT, int(SIZE * .72) * SS)
        value = f"{score:.1f} ({reviews})"
        width = draw.textlength(label, font)
        x = (WIDTH * SS - width - draw.textlength(value, small) - 316 * SS) / 2
        draw.text((x, middle), label, 255, font, "lm")
        x += width + 71 * SS
        pen = ImageDraw.Draw(red)
        for i in range(5):
            pen.polygon(star(x + i * 50 * SS, middle + 2 * SS, 21 * SS), fill=255)
        stars = np.asarray(red).copy()
        for i in range(5):
            left = int(x + (i * 50 - 21) * SS)
            fill_star(stars, left - 2, left + 42 * SS + 3, score - i)
        red = Image.fromarray(stars)
        draw.text((x + 245 * SS, middle), value, 255, small, "lm")
    return [np.asarray(m.resize((WIDTH, height), Image.LANCZOS)).astype(np.float32) / 255 for m in (paper, red)]


@njit(cache=True)
def splat(buffer, frame, x, y, ink):
    _, h, w = buffer.shape
    for i in range(x.shape[0]):
        k = frame[i]
        for j in range(x.shape[1]):
            ix, iy = int(np.floor(x[i, j])), int(np.floor(y[i, j]))
            if ix < 0 or iy < 0 or ix >= w - 1 or iy >= h - 1:
                continue
            fx, fy, g = x[i, j] - ix, y[i, j] - iy, ink[i, j]
            buffer[k, iy, ix] += g * (1 - fx) * (1 - fy)
            buffer[k, iy, ix + 1] += g * fx * (1 - fy)
            buffer[k, iy + 1, ix] += g * (1 - fx) * fy
            buffer[k, iy + 1, ix + 1] += g * fx * fy


@njit(cache=True, parallel=True, fastmath=True)
def drift(x, y, waves, unit, age, time):
    """Move every particle one frame through a divergence-free flow that repeats with the loop."""
    rows, cols = x.shape
    for i in prange(rows):
        for j in range(cols):
            px, py = x[i, j], y[i, j]
            for half in (0, 1):
                u = v = 0.
                t = time[i] + half * np.pi / FRAMES
                for q in range(waves.shape[0]):
                    kx, ky, phase, speed, gain, ramp = waves[q]
                    c = np.cos(kx * px + ky * py + phase + speed * t) * gain * min(1., (age + .5 * half) / ramp)
                    u += c * ky
                    v -= c * kx
                u = u * unit + .55
                v = v * unit - .95 + .5 * min(1., age / 40)
                if half == 0:
                    px, py = x[i, j] + u / 2, y[i, j] + v / 2
            x[i, j] += u
            y[i, j] += v


def frames(label, rating=None, seed=None):
    height = ROW if rating is None else FOOT
    rng = np.random.default_rng(78 + crc32(label.encode()) % FLOWS if seed is None else seed)
    paper, red = lettering(height, label, rating)
    mask = np.maximum(paper, red)

    yy, xx = np.nonzero((mask > .5) & (np.roll(mask, 3, 0) < .5))
    pick = rng.permutation(len(xx))[:1500]
    xx, yy = xx[pick], yy[pick]
    burning = np.clip(np.sin(xx * .047 + 1.7 * np.sin(xx * .019)) * 1.6 + .1, 0, 1)
    start_x, start_y, is_red = xx + rng.random(len(xx)), yy * 1., (red[yy, xx] > .5) * 1.
    waves = np.array([(2 * np.pi / size * np.cos(a), 2 * np.pi / size * np.sin(a), phase, speed, gain, ramp)
                      for size, gain, ramp in ((170, .42, 6), (95, .36, 10), (52, .24, 18), (30., .13, 28.))
                      for a, phase, speed in zip(rng.uniform(0, 2 * np.pi, 3), rng.uniform(0, 2 * np.pi, 3), (1, -1, 2))])
    unit = .55 / np.hypot(waves[0, 0], waves[0, 1])

    release = np.arange(FRAMES * RELEASES)
    # Spread the releases inside each frame, otherwise the smoke shows ribs.
    offset = (((release % RELEASES)[:, None] + (np.arange(len(xx)) * .6180340) % 1) / RELEASES).astype(np.float32)
    x, y = (np.repeat(s[None], len(release), 0).astype(np.float32) for s in (start_x, start_y))
    puff = 1 + .35 * np.sin(2 * np.pi * release / RELEASES / FRAMES * 3 + 1)[:, None].astype(np.float32)
    weight, reds = burning[None].astype(np.float32), is_red[None].astype(np.float32)
    grey, ember = (np.zeros((FRAMES, height, WIDTH), np.float32) for _ in range(2))
    for age in range(LIFE):
        x0, y0 = x.copy(), y.copy()
        drift(x, y, waves, unit, float(age), (release / RELEASES + age) * 2 * np.pi / FRAMES)
        exact = age + 1 - offset
        px, py = x0 + (1 - offset) * (x - x0), y0 + (1 - offset) * (y - y0)
        ink = weight * puff * smooth(exact / 6) * np.maximum(1 - exact / (LIFE + 1), 0) ** 1.5 * .425 / RELEASES
        # A particle's frame wraps around the loop, so the last frame leads into the first.
        frame = ((release // RELEASES + age + 1) % FRAMES).astype(np.int64)
        splat(grey, frame, px, py, (ink * (1 - reds)).astype(np.float32))
        splat(ember, frame, px, py, (ink * reds).astype(np.float32))

    gy, gx = np.mgrid[0:height, 0:WIDTH].astype(np.float32)
    edge = smooth(np.minimum(gx, WIDTH - 1 - gx) / 120) * smooth((gy - 2) / 40) * smooth((height - 1 - gy) / 14)
    clear = 1 - .8 * np.clip(cv2.GaussianBlur(mask, (0, 0), 3.5) * 2.4, 0, 1)
    for i in range(FRAMES):
        g, e = cv2.GaussianBlur(grey[i], (0, 0), .8), cv2.GaussianBlur(ember[i], (0, 0), .8)
        redness = np.clip(e / (g + e + 1e-3) * 1.4, 0, 1)[..., None]
        ink = np.clip((1 - np.exp(-(g + e) * 1.3)) * .78 * edge * clear, 0, 1)[..., None]
        image = ink * (PAPER + (RED - PAPER) * redness) * (1 - mask)[..., None]
        yield (image + paper[..., None] * PAPER + red[..., None] * RED).clip(0, 255).astype(np.uint8)


def render(path, label, rating=None):
    """Write the animation and, next to it, a still for visitors who prefer reduced motion."""
    images = [Image.fromarray(f) for f in frames(label, rating)]
    path.parent.mkdir(parents=True, exist_ok=True)
    # Short keyframe spacing: with long gaps, slow changes are skipped and pile up as grey blocks.
    images[0].save(path, save_all=True, append_images=images[1:], duration=FRAME_MS, loop=0,
                   quality=86, method=4, kmin=5, kmax=6)
    images[STILL].save(path.with_name(path.stem + "-still.webp"), quality=90, method=6)
