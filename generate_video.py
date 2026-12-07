#!/usr/bin/env python3
"""Astral Age Sprint: One Minute of Star Magic.

Procedural 80s New Age space-magic pilot, 60 s vertical video (1080x1920).
Everything is generated from scratch with numpy + PIL and encoded with
ffmpeg: nebula fields, chrome geometry, glowing sigils, a hooded traveller
silhouette, and a synthesized synth-pad soundtrack. No downloaded assets.
"""

import math
import os
import subprocess
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

W, H = 540, 960          # render resolution, upscaled to 1080x1920 by ffmpeg
FPS = 24
DUR = 60
NFRAMES = FPS * DUR
NSHOTS = 8
SHOT_FRAMES = NFRAMES // NSHOTS
OUT_DIR = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------- utilities

def lerp(a, b, t):
    return a + (b - a) * t


def clamp(v, lo=0, hi=255):
    return max(lo, min(hi, v))


def smooth_noise(w, h, cell, seed):
    """Smooth value-noise field in [0, 1] via a coarse random grid upscaled."""
    rng = np.random.default_rng(seed)
    gw, gh = max(2, w // cell + 2), max(2, h // cell + 2)
    grid = (rng.random((gh, gw)) * 255).astype(np.uint8)
    img = Image.fromarray(grid, "L").resize((w, h), Image.BICUBIC)
    return np.asarray(img, dtype=np.float64) / 255.0


def fbm(w, h, seed):
    """Three-octave fractal noise, normalised to [0, 1]."""
    n = smooth_noise(w, h, 96, seed) * 0.55
    n += smooth_noise(w, h, 48, seed + 1) * 0.30
    n += smooth_noise(w, h, 22, seed + 2) * 0.15
    n /= n.max()
    return n


def apply_palette(field, stops):
    """Map a [0,1] field through a list of (t, (r, g, b)) colour stops."""
    ts = np.array([s[0] for s in stops])
    cols = np.array([s[1] for s in stops], dtype=np.float64)
    out = np.zeros(field.shape + (3,), dtype=np.float64)
    for c in range(3):
        out[..., c] = np.interp(field, ts, cols[:, c])
    return out


def soft_blob(size, color, sigma):
    """A blurred coloured ellipse on a transparent layer."""
    img = Image.new("RGBA", size, (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.ellipse([size[0] * 0.08, size[1] * 0.08,
               size[0] * 0.92, size[1] * 0.92], fill=color + (255,))
    return img.filter(ImageFilter.GaussianBlur(sigma))


def screen(base, layer):
    """Screen-blend an RGBA layer onto an RGB base image."""
    if layer.mode != "RGBA":
        layer = layer.convert("RGBA")
    b = np.asarray(base, dtype=np.float64)
    l = np.asarray(layer, dtype=np.float64)
    a = (l[..., 3:4] / 255.0)
    lc = l[..., :3]
    out = 255.0 - (255.0 - b) * (255.0 - lc) / 255.0
    out = b * (1 - a) + out * a
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGB")


def radial_glow(size, color, max_alpha=150):
    """Soft radial glow, brightest at centre."""
    y, x = np.mgrid[0:size[1], 0:size[0]]
    cx, cy = size[0] / 2, size[1] / 2
    r = np.sqrt(((x - cx) / (size[0] / 2)) ** 2 + ((y - cy) / (size[1] / 2)) ** 2)
    a = np.clip(1 - r, 0, 1) ** 2.2 * max_alpha
    arr = np.zeros((size[1], size[0], 4), dtype=np.uint8)
    arr[..., 0], arr[..., 1], arr[..., 2] = color
    arr[..., 3] = a.astype(np.uint8)
    return Image.fromarray(arr, "RGBA")


# ---------------------------------------------------------------- backgrounds

PALETTES = [
    [(0.0, (8, 4, 26)), (0.35, (48, 16, 90)), (0.6, (120, 30, 130)),
     (0.8, (210, 60, 140)), (1.0, (255, 170, 90))],          # shot 1 purple/magenta/gold
    [(0.0, (4, 10, 30)), (0.4, (16, 50, 96)), (0.65, (30, 130, 150)),
     (0.85, (190, 60, 170)), (1.0, (255, 200, 120))],         # shot 2 teal/magenta
    [(0.0, (10, 4, 28)), (0.4, (60, 18, 100)), (0.7, (150, 40, 140)),
     (0.9, (230, 150, 80)), (1.0, (255, 220, 160))],          # shot 3 purple/gold
    [(0.0, (12, 4, 30)), (0.35, (70, 14, 96)), (0.65, (170, 30, 130)),
     (0.85, (240, 90, 150)), (1.0, (255, 190, 110))],         # shot 4 magenta
    [(0.0, (6, 6, 32)), (0.4, (30, 30, 110)), (0.65, (40, 120, 160)),
     (0.85, (200, 70, 160)), (1.0, (255, 190, 100))],         # shot 5 indigo/teal
    [(0.0, (8, 4, 26)), (0.4, (52, 20, 96)), (0.7, (140, 50, 140)),
     (0.9, (240, 170, 90)), (1.0, (255, 230, 170))],          # shot 6 purple/gold
    [(0.0, (4, 8, 28)), (0.4, (24, 40, 110)), (0.65, (60, 110, 160)),
     (0.85, (220, 80, 170)), (1.0, (255, 210, 130))],         # shot 7 portal teal/magenta
    [(0.0, (8, 4, 26)), (0.35, (48, 16, 90)), (0.6, (120, 30, 130)),
     (0.8, (210, 60, 140)), (1.0, (255, 170, 90))],          # shot 8 same as shot 1
]

BLOB_COLORS = [
    [(200, 60, 160), (90, 40, 200), (255, 150, 80)],
    [(40, 180, 200), (200, 60, 170), (120, 60, 220)],
    [(230, 160, 70), (150, 50, 170), (80, 40, 180)],
    [(220, 50, 150), (140, 40, 200), (255, 170, 90)],
    [(50, 160, 210), (190, 60, 170), (90, 50, 200)],
    [(240, 180, 90), (160, 60, 170), (70, 50, 190)],
    [(60, 190, 210), (220, 70, 170), (255, 200, 110)],
    [(200, 60, 160), (90, 40, 200), (255, 150, 80)],
]


def make_stars(w, h, count, seed, bright=1.0):
    rng = np.random.default_rng(seed)
    xs = rng.random(count) * w
    ys = rng.random(count) * h
    ss = rng.random(count)
    return list(zip(xs, ys, ss))


def make_background(shot):
    """Pre-render one shot's nebula sky, slightly oversized for slow panning."""
    ow, oh = W + 40, H + 40
    field = fbm(ow, oh, seed=100 + shot * 17)
    # stretch contrast so dark space stays dark and clouds stay vivid
    field = np.clip((field - 0.28) / 0.62, 0, 1) ** 1.15
    arr = apply_palette(field, PALETTES[shot])
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")

    # large soft colour blobs for depth
    layer = Image.new("RGBA", (ow, oh), (0, 0, 0, 0))
    rng = np.random.default_rng(500 + shot)
    for color in BLOB_COLORS[shot]:
        bw, bh = int(rng.integers(260, 480)), int(rng.integers(260, 480))
        blob = soft_blob((bw, bh), color, 90)
        layer.alpha_composite(
            blob, (int(rng.integers(-60, ow - bw + 60)),
                   int(rng.integers(-60, oh - bh + 60))))
    img = screen(img, layer)

    # stars
    d = ImageDraw.Draw(img, "RGBA")
    for x, y, s in make_stars(ow, oh, 260, seed=900 + shot):
        b = int(120 + 135 * s)
        r = 1 if s < 0.75 else 2
        d.ellipse([x - r, y - r, x + r, y + r], fill=(b, b, min(255, b + 30), 255))
        if s > 0.93:  # cross sparkle on the brightest stars
            L = 7
            d.line([x - L, y, x + L, y], fill=(255, 255, 255, 200), width=1)
            d.line([x, y - L, x, y + L], fill=(255, 255, 255, 200), width=1)
    return img


# ---------------------------------------------------------------- traveller

def make_traveller():
    """Hooded traveller silhouette with cyan/magenta rim light. RGBA 480x960."""
    S = Image.new("RGBA", (480, 960), (0, 0, 0, 0))
    d = ImageDraw.Draw(S)
    cx = 240
    # cloak body: bell-shaped, slightly curved sides
    pts_left = []
    for k in range(25):
        t = k / 24
        x = 168 - 78 * t * t - 6 * math.sin(t * math.pi)
        y = 300 + 600 * t
        pts_left.append((x, y))
    pts_right = []
    for k in range(25):
        t = k / 24
        x = 312 + 78 * t * t + 6 * math.sin(t * math.pi)
        y = 300 + 600 * t
        pts_right.append((x, y))
    body = [(150, 320)] + pts_left + [(96, 905), (384, 905)] + pts_right[::-1] + [(330, 320)]
    d.polygon(body, fill=(12, 8, 26, 255))
    # shoulders / hood outer
    d.ellipse([cx - 98, 96, cx + 98, 300], fill=(12, 8, 26, 255))
    d.polygon([(cx - 96, 220), (cx - 118, 330), (cx + 118, 330), (cx + 96, 220)],
              fill=(12, 8, 26, 255))
    # face shadow inside the hood
    d.ellipse([cx - 56, 150, cx + 56, 268], fill=(4, 2, 10, 255))
    # two faint glowing eyes
    for ex in (cx - 22, cx + 22):
        d.ellipse([ex - 5, 196, ex + 5, 206], fill=(140, 240, 255, 255))
    # subtle vertical shading on the cloak so it is not flat black
    # (masked to the silhouette itself, so nothing bleeds outside it)
    sil_alpha = np.asarray(S.split()[3], dtype=np.float64)
    grad_arr = np.linspace(52, 14, 960)[:, None] * np.ones((1, 480))
    shade_arr = np.zeros((960, 480, 4), dtype=np.uint8)
    shade_arr[..., 0], shade_arr[..., 1], shade_arr[..., 2] = 150, 90, 220
    shade_arr[..., 3] = (sil_alpha * grad_arr / 255.0).astype(np.uint8)
    S = Image.alpha_composite(S, Image.fromarray(shade_arr, "RGBA"))
    # rim light: colour the silhouette edge, cyan left / magenta right
    alpha = S.split()[3]
    edges = alpha.filter(ImageFilter.FIND_EDGES)
    grad = Image.new("RGB", (480, 960))
    gd = ImageDraw.Draw(grad)
    for x in range(480):
        t = x / 479
        gd.line([(x, 0), (x, 960)],
                fill=(int(lerp(90, 255, t)), int(lerp(220, 80, t)),
                      int(lerp(255, 215, t))))
    rim = Image.new("RGBA", (480, 960), (0, 0, 0, 0))
    rim.paste(grad, (0, 0), edges)
    rim = rim.filter(ImageFilter.GaussianBlur(3))
    rim_wide = rim.filter(ImageFilter.GaussianBlur(9))  # soft outer halo on the edge
    glow = alpha.filter(ImageFilter.GaussianBlur(18))
    glow_img = Image.new("RGBA", (480, 960), (0, 0, 0, 0))
    glow_img.paste((150, 80, 255, 255), (0, 0), glow)
    out = Image.new("RGBA", (480, 960), (0, 0, 0, 0))
    out = Image.alpha_composite(out, glow_img)
    out = Image.alpha_composite(out, S)
    out = Image.alpha_composite(out, rim_wide)
    out = Image.alpha_composite(out, rim)
    return out


TRAVELLER = make_traveller()


def paste_traveller(frame, cx, bottom_y, scale, alpha=255, flip=False):
    tw = int(480 * scale)
    th = int(960 * scale)
    spr = TRAVELLER.resize((tw, th), Image.LANCZOS)
    if flip:
        spr = spr.transpose(Image.FLIP_LEFT_RIGHT)
    if alpha < 255:
        a = spr.split()[3].point(lambda v: v * alpha // 255)
        spr.putalpha(a)
    x = int(cx - tw / 2)
    y = int(bottom_y - th)
    tmp = Image.new("RGBA", frame.size, (0, 0, 0, 0))
    tmp.alpha_composite(spr, (x, y))
    return Image.alpha_composite(frame.convert("RGBA"), tmp).convert("RGB")


# ---------------------------------------------------------------- geometry

def draw_torus(frame, cx, cy, rx, ry, rot, hue, width=14, glow=16):
    """Chrome ring: ellipse arc segments whose brightness follows the angle."""
    layer = Image.new("RGBA", frame.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    steps = 140
    for i in range(steps):
        a0 = 2 * math.pi * i / steps + rot
        a1 = 2 * math.pi * (i + 1) / steps + rot
        # chrome shading: bright top-left, dark bottom, cyan tint on one side
        shade = 0.5 + 0.5 * math.sin(a0 - 0.8)
        bright = int(90 + 165 * shade)
        col = (bright, int(bright * 0.92 + hue * 0.08),
               min(255, int(bright * 1.05 + hue * 0.1)), 255)
        x0, y0 = cx + rx * math.cos(a0), cy + ry * math.sin(a0)
        x1, y1 = cx + rx * math.cos(a1), cy + ry * math.sin(a1)
        d.line([x0, y0, x1, y1], fill=col, width=width)
    # inner edge highlight for a metallic tube feel
    d.ellipse([cx - rx, cy - ry, cx + rx, cy + ry],
              outline=(255, 255, 255, 90), width=2)
    gl = layer.filter(ImageFilter.GaussianBlur(glow))
    frame = screen(frame, gl)
    frame = Image.alpha_composite(frame.convert("RGBA"), layer).convert("RGB")
    return frame


ICO_VERTS = []
for _v in [(0, 1, 1.618), (0, 1, -1.618), (0, -1, 1.618), (0, -1, -1.618),
           (1, 1.618, 0), (1, -1.618, 0), (-1, 1.618, 0), (-1, -1.618, 0),
           (1.618, 0, 1), (-1.618, 0, 1), (1.618, 0, -1), (-1.618, 0, -1)]:
    n = math.sqrt(sum(c * c for c in _v))
    ICO_VERTS.append(tuple(c / n for c in _v))
ICO_EDGES = []
for _i in range(len(ICO_VERTS)):
    for _j in range(_i + 1, len(ICO_VERTS)):
        _d = math.dist(ICO_VERTS[_i], ICO_VERTS[_j])
        if _d < 1.15:
            ICO_EDGES.append((_i, _j))


def draw_polyhedron(frame, cx, cy, size, ax, ay, color=(200, 230, 255)):
    layer = Image.new("RGBA", frame.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    ca, sa = math.cos(ax), math.sin(ax)
    cb, sb = math.cos(ay), math.sin(ay)
    pts = []
    for (x, y, z) in ICO_VERTS:
        # rotate around X then Y
        y1 = y * ca - z * sa
        z1 = y * sa + z * ca
        x2 = x * cb + z1 * sb
        z2 = -x * sb + z1 * cb
        persp = 1 / (1 + z2 * 0.35)
        pts.append((cx + x2 * size * persp, cy + y1 * size * persp, z2))
    for (i, j) in ICO_EDGES:
        x0, y0, z0 = pts[i]
        x1, y1, z1 = pts[j]
        depth = (z0 + z1) / 2
        b = int(lerp(110, 255, (depth + 1) / 2))
        d.line([x0, y0, x1, y1], fill=(b, int(b * 0.95), 255, 235), width=3)
    for (x, y, z) in pts:
        r = 5
        d.ellipse([x - r, y - r, x + r, y + r], fill=(255, 255, 255, 255))
    gl = layer.filter(ImageFilter.GaussianBlur(10))
    frame = screen(frame, gl)
    frame = Image.alpha_composite(frame.convert("RGBA"), layer).convert("RGB")
    return frame


def draw_sigil(frame, cx, cy, R, rot, alpha=255, color=(190, 120, 255)):
    layer = Image.new("RGBA", frame.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    cr, cg, cb = color
    for rr, wdt in ((R, 4), (R * 0.82, 2), (R * 0.58, 3), (R * 0.34, 2)):
        d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr],
                  outline=(cr, cg, cb, alpha), width=wdt)
    # radial ticks
    for k in range(24):
        a = rot + k * math.pi / 12
        r0 = R * 0.86
        r1 = R * 0.98 if k % 2 == 0 else R * 0.92
        d.line([cx + r0 * math.cos(a), cy + r0 * math.sin(a),
                cx + r1 * math.cos(a), cy + r1 * math.sin(a)],
               fill=(cr, cg, cb, alpha), width=2)
    # rune glyphs on the middle ring
    rng = np.random.default_rng(42)
    for k in range(12):
        a = rot * 0.6 + k * math.pi / 6
        gx, gy = cx + R * 0.70 * math.cos(a), cy + R * 0.70 * math.sin(a)
        s = R * 0.055
        kind = int(rng.integers(0, 3))
        if kind == 0:  # triangle
            d.polygon([(gx, gy - s), (gx - s, gy + s), (gx + s, gy + s)],
                      outline=(255, 210, 120, alpha), width=2)
        elif kind == 1:  # cross star
            d.line([gx - s, gy, gx + s, gy], fill=(255, 210, 120, alpha), width=2)
            d.line([gx, gy - s, gx, gy + s], fill=(255, 210, 120, alpha), width=2)
        else:  # chevron
            d.line([gx - s, gy + s, gx, gy - s, gx + s, gy + s],
                   fill=(255, 210, 120, alpha), width=2)
    # orbiting dots
    for k in range(8):
        a = -rot * 1.7 + k * math.pi / 4
        ox, oy = cx + R * 1.06 * math.cos(a), cy + R * 1.06 * math.sin(a)
        d.ellipse([ox - 4, oy - 4, ox + 4, oy + 4], fill=(255, 255, 255, alpha))
    gl = layer.filter(ImageFilter.GaussianBlur(8))
    frame = screen(frame, gl)
    frame = Image.alpha_composite(frame.convert("RGBA"), layer).convert("RGB")
    return frame


# ---------------------------------------------------------------- vignette + grain

def make_vignette():
    y, x = np.mgrid[0:H, 0:W]
    cx, cy = W / 2, H / 2
    r = np.sqrt(((x - cx) / (W * 0.62)) ** 2 + ((y - cy) / (H * 0.62)) ** 2)
    v = np.clip(1 - 0.42 * np.clip(r - 0.55, 0, 1) ** 1.6, 0, 1)
    return (v * 255).astype(np.uint8)


VIGNETTE = make_vignette()
GRAIN = [np.random.default_rng(700 + i).integers(0, 256, (H, W), dtype=np.uint8)
         for i in range(4)]


def finish_frame(frame, fidx):
    arr = np.asarray(frame, dtype=np.int16)
    g = GRAIN[fidx % 4].astype(np.int16) - 128
    arr = np.clip(arr + (g[..., None] * 0.045), 0, 255).astype(np.uint8)
    v = VIGNETTE[..., None].astype(np.float64) / 255.0
    arr = (arr.astype(np.float64) * (0.55 + 0.45 * v)).astype(np.uint8)
    return Image.fromarray(arr, "RGB")


# ---------------------------------------------------------------- audio

NOTE_FREQ = {
    "A2": 110.00, "B2": 123.47, "C3": 130.81, "D3": 146.83, "E3": 164.81,
    "F2": 87.31, "G2": 98.00, "G3": 196.00, "B3": 246.94, "C4": 261.63,
    "A3": 220.00, "D4": 293.66, "E4": 329.63, "G4": 392.00, "A4": 440.00,
    "B4": 493.88, "C5": 523.25, "D5": 587.33, "E5": 659.25, "G5": 783.99,
}

CHORDS = [
    ["A2", "E3", "G3", "B3", "C4"],      # Am9
    ["F2", "A2", "C3", "E3", "G3"],      # Fmaj7
    ["C3", "E3", "G3", "B3", "E4"],      # Cmaj7
    ["G2", "B2", "D3", "E3", "A3"],      # G6
]


def make_audio(path):
    sr = 44100
    n = sr * DUR
    t = np.arange(n) / sr
    mix = np.zeros(n)
    seg = n // 4
    for ci, chord in enumerate(CHORDS):
        s0, s1 = ci * seg, (ci + 1) * seg if ci < 3 else n
        tt = t[s0:s1]
        env = np.ones_like(tt)
        atk = int(3.0 * sr)
        rel = int(3.0 * sr)
        env[:atk] = np.linspace(0, 1, atk) ** 1.5
        env[-rel:] = np.linspace(1, 0, rel) ** 1.5
        # slow breathing swell
        env *= 0.85 + 0.15 * np.sin(2 * np.pi * tt / 9.0 + ci)
        pad = np.zeros_like(tt)
        for note in chord:
            f = NOTE_FREQ[note]
            for det in (-0.997, 1.0, 1.004):
                pad += np.sin(2 * np.pi * f * det * tt) * 0.30
            pad += np.sin(2 * np.pi * f * 2 * tt) * 0.06
        mix[s0:s1] += pad * env * 0.22
    # sparkle arpeggio, A-minor pentatonic, deterministic pattern
    rng = np.random.default_rng(11)
    scale = ["A4", "C5", "D5", "E5", "G5", "A4", "E5", "C5", "G4", "D5"]
    arp = np.zeros(n)
    step = 0.42
    pos = 0.0
    k = 0
    while pos < DUR - 1.5:
        note = scale[int(rng.integers(0, len(scale)))]
        f = NOTE_FREQ[note]
        start = int(pos * sr)
        length = int(1.6 * sr)
        end = min(n, start + length)
        tt = np.arange(end - start) / sr
        decay = np.exp(-tt * 2.6)
        arp[start:end] += np.sin(2 * np.pi * f * tt) * decay * 0.16
        arp[start:end] += np.sin(2 * np.pi * f * 2 * tt) * decay * 0.05
        pos += step * (1 if k % 4 else 2)
        k += 1
    # simple echo on the arpeggio
    for delay, gain in ((0.30, 0.35), (0.60, 0.14)):
        d = int(delay * sr)
        arp[d:] += arp[:-d] * gain
    mix += arp
    # gentle master swell + soft clip
    mix *= 0.9 + 0.1 * np.sin(2 * np.pi * t / DUR)
    mix = np.tanh(mix * 1.4)
    mix /= np.max(np.abs(mix)) * 1.12
    pcm = (np.clip(mix, -1, 1) * 32767).astype(np.int16)
    stereo = np.column_stack([pcm, pcm])
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(stereo.tobytes())
    return path


# ---------------------------------------------------------------- shots

def render_shot_frame(shot, local_t, fidx, bg):
    """One frame of one shot; local_t in [0, 1] within the shot."""
    # slow drift pan over the oversized background
    dx = int(20 * math.sin(local_t * math.pi * 2 * 0.5 + shot))
    dy = int(20 * math.cos(local_t * math.pi * 2 * 0.4 + shot * 1.3))
    frame = bg.crop((20 + dx, 20 + dy, 20 + dx + W, 20 + dy + H)).copy()
    pulse = 0.5 + 0.5 * math.sin(local_t * math.pi * 2 + shot)

    if shot == 0:
        # HOOK: traveller before a huge sigil and nebula
        frame = draw_sigil(frame, W // 2, 400, 250, local_t * 0.35,
                           alpha=210, color=(190, 120, 255))
        glow = radial_glow((560, 560), (150, 80, 255), 120)
        tmp = Image.new("RGBA", frame.size, (0, 0, 0, 0))
        tmp.alpha_composite(glow, (W // 2 - 280, 400 - 280))
        frame = screen(frame, tmp)
        frame = paste_traveller(frame, W // 2, 940, 0.78)
    elif shot == 1:
        # chrome torus drifting across a teal nebula
        cx = int(lerp(150, 390, local_t))
        frame = draw_torus(frame, cx, 430, 190, 120, local_t * 2.4, hue=120)
        frame = draw_torus(frame, cx + 40, 430, 120, 76, -local_t * 1.8, hue=60,
                           width=9, glow=10)
        frame = paste_traveller(frame, 120, 950, 0.34, alpha=235)
    elif shot == 2:
        # rotating chrome polyhedron, gold nebula
        frame = draw_sigil(frame, W // 2, 430, 300, -local_t * 0.2,
                           alpha=90, color=(255, 190, 110))
        frame = draw_polyhedron(frame, W // 2, 430, 165,
                                local_t * 1.9, local_t * 1.3)
    elif shot == 3:
        # sigil close-up, traveller small beneath it
        R = int(lerp(300, 335, local_t))
        frame = draw_sigil(frame, W // 2, 430, R, local_t * 0.5,
                           alpha=235, color=(220, 110, 255))
        glow = radial_glow((420, 420), (220, 90, 200), int(60 + 60 * pulse))
        tmp = Image.new("RGBA", frame.size, (0, 0, 0, 0))
        tmp.alpha_composite(glow, (W // 2 - 210, 430 - 210))
        frame = screen(frame, tmp)
        frame = paste_traveller(frame, W // 2, 960, 0.42)
    elif shot == 4:
        # two rings + traveller walking the sky
        frame = draw_torus(frame, 200, 380, 130, 84, local_t * 2.0, hue=90)
        frame = draw_torus(frame, 360, 560, 150, 96, -local_t * 1.6, hue=150)
        frame = paste_traveller(frame, int(lerp(150, 390, local_t)), 880, 0.5)
    elif shot == 5:
        # dense starfield, polyhedron + gold glow
        frame = draw_polyhedron(frame, W // 2, 400, 130,
                                -local_t * 1.6, local_t * 2.2)
        glow = radial_glow((500, 500), (255, 180, 90), int(50 + 50 * pulse))
        tmp = Image.new("RGBA", frame.size, (0, 0, 0, 0))
        tmp.alpha_composite(glow, (W // 2 - 250, 400 - 250))
        frame = screen(frame, tmp)
        frame = paste_traveller(frame, 430, 960, 0.36, alpha=230, flip=True)
    elif shot == 6:
        # portal ring of light, traveller approaching
        R = int(lerp(210, 235, local_t))
        frame = draw_torus(frame, W // 2, 420, R, R, local_t * 0.8, hue=180,
                           width=20, glow=26)
        glow = radial_glow((460, 460), (120, 220, 255), int(90 + 70 * pulse))
        tmp = Image.new("RGBA", frame.size, (0, 0, 0, 0))
        tmp.alpha_composite(glow, (W // 2 - 230, 420 - 230))
        frame = screen(frame, tmp)
        frame = paste_traveller(frame, W // 2, int(lerp(990, 930, local_t)), 0.55)
    else:
        # CLOSING: same traveller as shot 1, facing the camera / portal
        frame = draw_sigil(frame, W // 2, 400, 255, -local_t * 0.3,
                           alpha=215, color=(190, 120, 255))
        glow = radial_glow((600, 600), (150, 80, 255), int(100 + 60 * pulse))
        tmp = Image.new("RGBA", frame.size, (0, 0, 0, 0))
        tmp.alpha_composite(glow, (W // 2 - 300, 400 - 300))
        frame = screen(frame, tmp)
        frame = paste_traveller(frame, W // 2, 950, 0.82)

    return finish_frame(frame, fidx)


# ---------------------------------------------------------------- main

def main():
    print("building backgrounds ...", flush=True)
    backgrounds = [make_background(s) for s in range(NSHOTS)]

    wav_path = os.path.join(OUT_DIR, "audio.wav")
    print("synthesising audio ...", flush=True)
    make_audio(wav_path)

    video_path = os.path.join(OUT_DIR, "video.mp4")
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
        "-r", str(FPS), "-i", "-",
        "-i", wav_path,
        "-c:v", "libx264", "-preset", "medium", "-crf", "26",
        "-pix_fmt", "yuv420p",
        "-vf", "scale=1080:1920:flags=lanczos",
        "-c:a", "aac", "-b:a", "160k",
        "-movflags", "+faststart", "-shortest",
        video_path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for fidx in range(NFRAMES):
        shot = min(NSHOTS - 1, fidx // SHOT_FRAMES)
        local_t = (fidx % SHOT_FRAMES) / SHOT_FRAMES
        frame = render_shot_frame(shot, local_t, fidx, backgrounds[shot])
        try:
            proc.stdin.write(frame.tobytes())
        except BrokenPipeError:
            break
        if fidx % 120 == 0:
            print(f"frame {fidx}/{NFRAMES}", flush=True)
    proc.stdin.close()
    proc.wait()
    if proc.returncode != 0:
        raise SystemExit(f"ffmpeg failed with code {proc.returncode}")
    os.remove(wav_path)
    print(f"wrote {video_path}")


if __name__ == "__main__":
    main()
