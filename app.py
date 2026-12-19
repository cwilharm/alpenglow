"""
Alpenglow Studio · Ink & Paper
==============================
Berge freistellen, den Himmel durch einen Abendrot-Verlauf ersetzen
(Vorbild: rosa Polarhimmel über Norwegens Fjorden) und alles im Siebdruck
ausgeben, Himmel und Berge mit demselben Papier und demselben Korn:

  1. Irisdruck        – der Himmel wird als Verlaufsfarbe gedruckt (Split-Fountain:
                        mehrere Farben in einer Wanne, ein Rakelzug), die Berge in
                        Ultramarin darüber
  2. Mehrfarbdruck    – der Himmel wird aus zwei Farben (Rosa + Violett) in eigenen
                        Rasterwinkeln übereinander gedruckt

Start:
    pip install streamlit opencv-python-headless numpy pillow
    streamlit run alpenglow_app.py
"""

import base64
import io
import zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


# =========================================================================== #
#  Grundlagen
# =========================================================================== #
def hex_to_rgb(h: str) -> np.ndarray:
    h = h.lstrip("#")
    return np.array([int(h[i : i + 2], 16) for i in (0, 2, 4)], dtype=np.float32)


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0 + 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def resize_max(img, max_side):
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s < 1.0:
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return img


def fractal_noise(h, w, rng, octaves=5, base=4, persistence=0.55):
    out = np.zeros((h, w), np.float32)
    amp, total = 1.0, 0.0
    for o in range(octaves):
        s = base * (2**o)
        small = rng.random(
            (max(2, h * s // max(h, w)), max(2, w * s // max(h, w)))
        ).astype(np.float32)
        out += amp * cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
        total += amp
        amp *= persistence
    out /= total
    out -= out.min()
    return out / (out.max() + 1e-6)


# ---- OKLab: wahrnehmungsgleiche Farbmischung (schönere Verläufe) ---------- #
def srgb_to_linear(c):
    c = c / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c):
    c = np.clip(c, 0, 1)
    return (
        np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055)
        * 255.0
    )


_M1 = np.array(
    [
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ],
    np.float32,
)
_M2 = np.array(
    [
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ],
    np.float32,
)


def rgb_to_oklab(rgb):
    lin = srgb_to_linear(rgb.astype(np.float32))
    lms = np.cbrt(lin @ _M1.T)
    return lms @ _M2.T


def oklab_to_rgb(lab):
    lms = lab @ np.linalg.inv(_M2).T
    lin = (lms**3) @ np.linalg.inv(_M1).T
    return linear_to_srgb(lin)


def gradient_lut(stops, n=1024):
    """stops: [(pos, '#hex'), ...] -> (n,3) RGB, in OKLab interpoliert."""
    stops = sorted(stops, key=lambda s: s[0])
    pos = np.array([s[0] for s in stops], np.float32)
    lab = rgb_to_oklab(np.stack([hex_to_rgb(s[1]) for s in stops]))
    t = np.linspace(0, 1, n, dtype=np.float32)
    out = np.stack([np.interp(t, pos, lab[:, k]) for k in range(3)], axis=1)
    # Knicke an den Farbstopps weichzeichnen (sonst sichtbare Streifen / Mach-Bänder)
    pad = n // 8
    padded = np.pad(out, ((pad, pad), (0, 0)), mode="edge").astype(np.float32)
    out = cv2.GaussianBlur(padded, (1, 0), sigmaX=0.1, sigmaY=n * 0.035)[pad : pad + n]
    return oklab_to_rgb(out).astype(np.float32)


# =========================================================================== #
#  Himmel erkennen & Berge freistellen
# =========================================================================== #
def guided_filter(I, p, r, eps):
    """Kantenerhaltende Verfeinerung der Maske (He et al.)."""
    k = (2 * r + 1, 2 * r + 1)
    mI = cv2.boxFilter(I, -1, k)
    mp = cv2.boxFilter(p, -1, k)
    cIp = cv2.boxFilter(I * p, -1, k) - mI * mp
    vI = cv2.boxFilter(I * I, -1, k) - mI * mI
    a = cIp / (vI + eps)
    b = mp - a * mI
    return cv2.boxFilter(a, -1, k) * I + cv2.boxFilter(b, -1, k)


def detect_sky(rgb, sensitivity=0.5, smooth=0.5):
    """Liefert (sky_mask 0..1 in voller Auflösung, Skyline-Zeile je Spalte).

    Skyline-Suche per dynamischer Programmierung: Gesucht ist der durchgehende
    Pfad von links nach rechts, der (a) auf möglichst starken Kanten liegt und
    (b) oberhalb ruhige, unterhalb strukturreiche Flächen trennt. Das findet auch
    helle Schneegrate vor hellem Himmel, an denen eine Flächenfüllung scheitert."""
    H, W = rgb.shape[:2]
    s = min(1.0, 640 / max(H, W))
    small = cv2.resize(
        rgb, (max(8, int(W * s)), max(8, int(H * s))), interpolation=cv2.INTER_AREA
    )
    h, w = small.shape[:2]

    lab = cv2.cvtColor(cv2.GaussianBlur(small, (0, 0), 0.8), cv2.COLOR_RGB2LAB).astype(
        np.float32
    )
    g = np.zeros((h, w), np.float32)
    gy_sum = np.zeros((h, w), np.float32)
    for c, wt in ((0, 1.0), (1, 2.0), (2, 2.0)):
        gx = cv2.Scharr(lab[:, :, c], cv2.CV_32F, 1, 0)
        gy = cv2.Scharr(lab[:, :, c], cv2.CV_32F, 0, 1)
        g += wt * np.sqrt(gx * gx + gy * gy)
        gy_sum += wt * np.abs(gy)
    edge = 0.5 * g + 0.5 * gy_sum
    edge = edge / (np.percentile(edge, 99) + 1e-6)

    # Struktur oberhalb des Pfades kostet: Der Himmel muss ruhig sein.
    # Läuft der Pfad durch Fels, sammelt sich darüber Struktur an -> teuer.
    tex = cv2.GaussianBlur(g, (0, 0), 1.5)
    sky_noise = np.percentile(tex[: max(2, h // 20)], 75) + 1e-6
    tex = np.clip(
        tex / (np.percentile(tex, 95) + 1e-6)
        - 0.5 * sky_noise / (np.percentile(tex, 95) + 1e-6),
        0,
        None,
    )
    cs = np.cumsum(tex, axis=0)
    lam = (0.25 - 0.2 * sensitivity) * 40.0 / h
    margin = max(2, h // 120)
    cs_above = np.vstack([np.zeros((margin, w), np.float32), cs[:-margin]])
    score = edge - lam * cs_above * (h / 40.0) / 10.0
    score[: max(1, h // 50)] = -1.0  # nicht am obersten Rand kleben

    # DP über die Spalten
    J = max(3, int(h * 0.05))
    pen = (0.002 + 0.03 * smooth) * np.abs(np.arange(-J, J + 1, dtype=np.float32))
    acc = score[:, 0].copy()
    back = np.zeros((h, w), np.int32)
    idx = np.arange(h)
    for x in range(1, w):
        best = np.full(h, -1e9, np.float32)
        arg = np.zeros(h, np.int32)
        for k, d in enumerate(range(-J, J + 1)):
            src = idx + d
            ok = (src >= 0) & (src < h)
            cand = np.full(h, -1e9, np.float32)
            cand[ok] = acc[src[ok]] - pen[k]
            upd = cand > best
            best[upd] = cand[upd]
            arg[upd] = src[upd]
        acc = best + score[:, x]
        back[:, x] = arg
    path = np.zeros(w, np.int64)
    path[-1] = int(acc.argmax())
    for x in range(w - 1, 0, -1):
        path[x - 1] = back[path[x], x]

    # --- Verfeinerung über die Himmelsfarbe ---------------------------------
    # Pro Zeile die typische Himmelsfarbe lernen (nur aus Zeilen, die zu großen
    # Teilen Himmel sind; darunter wird die Horizontfarbe fortgeschrieben).
    rows_i = np.arange(h)[:, None]
    sky0 = rows_i < path[None, :]
    labc = cv2.cvtColor(cv2.GaussianBlur(small, (0, 0), 1.0), cv2.COLOR_RGB2LAB).astype(
        np.float32
    )
    ref = np.zeros((h, 3), np.float32)
    last = None
    for y in range(h):
        sel = sky0[max(0, y - 2) : y + 3]
        if sel.mean() > 0.3:
            ref[y] = np.median(labc[max(0, y - 2) : y + 3][sel], axis=0)
            last = ref[y]
        else:
            ref[y] = last if last is not None else labc[y].mean(0)
    d = np.sqrt(((labc - ref[:, None, :]) ** 2).sum(-1))
    tol = 10.0 + 22.0 * sensitivity
    core = cv2.erode(sky0.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    like = (d < tol).astype(np.uint8)
    n, lbl = cv2.connectedComponents(like, connectivity=4)
    keep = np.unique(lbl[core & (like > 0)])
    sky1 = np.isin(lbl, keep[keep > 0])
    sky1 &= ~(sky0 == False) | (
        rows_i < path[None, :] + max(2, h // 40)
    )  # nur nahe am Grat wachsen
    # Spalten-Regel: Himmel endet am ersten echten Nicht-Himmel-Abschnitt
    kk = max(3, h // 60)
    ground = cv2.morphologyEx(
        (~sky1).astype(np.uint8), cv2.MORPH_OPEN, np.ones((kk, 1), np.uint8)
    )
    first = np.where(ground.any(axis=0), ground.argmax(axis=0), h)
    pad = np.pad(first, 3, mode="edge")
    path = np.median(np.stack([pad[i : i + w] for i in range(7)]), axis=0)

    skyline = (
        np.interp(
            np.arange(W) / max(W - 1, 1) * (w - 1),
            np.arange(w),
            path.astype(np.float32),
        )
        / s
    )
    rr = np.arange(H, dtype=np.float32)[:, None]
    sky_full = (rr < skyline[None, :]).astype(np.float32)
    return sky_full, skyline


def refine_mask(rgb, sky, shift_px=0, softness=1.0):
    """Gratkante an Originalpixel anschmiegen; shift >0 = Berge größer."""
    H, W = sky.shape
    if shift_px != 0:
        k = np.ones((abs(shift_px) * 2 + 1,) * 2, np.uint8)
        b = (sky > 0.5).astype(np.uint8)
        b = cv2.erode(b, k) if shift_px > 0 else cv2.dilate(b, k)
        sky = b.astype(np.float32)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    r = max(2, int(round(max(H, W) / 500 * softness * 2)))
    a = guided_filter(gray, sky, r, 1e-3)
    a = np.clip(a, 0, 1)
    # Schärfe: guided filter -> leicht anziehen, damit nichts "milchig" wird
    a = smoothstep(0.15, 0.85, a)
    return a  # 1 = Himmel


# =========================================================================== #
#  Himmel-Presets (aus dem Norwegen-Foto abgeleitet + Varianten)
# =========================================================================== #
PRESETS = {
    "Norwegen · Rosa Polarhimmel": dict(
        stops=[
            (0.00, "#B4A6B8"),
            (0.30, "#FEC3CC"),
            (0.60, "#FFA4B6"),
            (0.86, "#F78FC8"),
            (1.00, "#D497DC"),
        ],
        glow="#FFDCD2",
        glow_x=0.85,
        glow_amt=0.45,
        ink1="#FF7BAC",
        ink2="#9E86D6",
        mountain_ink="#3A4DB9",
    ),
    "Gürtel der Venus": dict(
        stops=[
            (0.00, "#7186B6"),
            (0.35, "#B7B6D6"),
            (0.62, "#F3C6D0"),
            (0.82, "#F2ADC3"),
            (1.00, "#8E93C4"),
        ],
        glow="#FBD9DA",
        glow_x=0.5,
        glow_amt=0.25,
        ink1="#F98DB2",
        ink2="#6F86C8",
        mountain_ink="#2E3F9E",
    ),
    "Polarnacht": dict(
        stops=[
            (0.00, "#1D2252"),
            (0.40, "#47388A"),
            (0.70, "#A85CA8"),
            (0.90, "#EF86A8"),
            (1.00, "#FFB396"),
        ],
        glow="#FFC2A6",
        glow_x=0.2,
        glow_amt=0.4,
        ink1="#FF6F9F",
        ink2="#3B2F8F",
        mountain_ink="#1B2268",
    ),
    "Goldene Stunde": dict(
        stops=[
            (0.00, "#9DB5D8"),
            (0.40, "#F3DACB"),
            (0.70, "#FFC394"),
            (0.90, "#FFA472"),
            (1.00, "#F58A6A"),
        ],
        glow="#FFE3B8",
        glow_x=0.75,
        glow_amt=0.5,
        ink1="#FF9A55",
        ink2="#7FA2D8",
        mountain_ink="#2B3C8E",
    ),
    "Pastell-Morgen": dict(
        stops=[
            (0.00, "#C7D6EE"),
            (0.40, "#E9E0EE"),
            (0.70, "#FCDCE2"),
            (0.90, "#FFCFD6"),
            (1.00, "#F6C1D2"),
        ],
        glow="#FFF0E4",
        glow_x=0.6,
        glow_amt=0.35,
        ink1="#FF9FBF",
        ink2="#9DB6E6",
        mountain_ink="#3A4DB9",
    ),
    "Kobalt-Dämmerung (Ink & Paper)": dict(
        stops=[
            (0.00, "#2B3A8F"),
            (0.40, "#5862B6"),
            (0.72, "#B78ACB"),
            (0.90, "#F1A6C0"),
            (1.00, "#FBC9C9"),
        ],
        glow="#FFD8D0",
        glow_x=0.8,
        glow_amt=0.35,
        ink1="#FF86B0",
        ink2="#3A4DB9",
        mountain_ink="#22339A",
    ),
    "Lofoten · Lavendel": dict(
        stops=[
            (0.00, "#9A99C8"),
            (0.35, "#C8B6DA"),
            (0.62, "#EEC6D8"),
            (0.85, "#F5B3CA"),
            (1.00, "#C7A0D8"),
        ],
        glow="#FBE0E6",
        glow_x=0.3,
        glow_amt=0.3,
        ink1="#F79CC0",
        ink2="#8C86CF",
        mountain_ink="#2E3B96",
    ),
    "Dolomiten · Enrosadira": dict(
        stops=[
            (0.00, "#7C8FC2"),
            (0.35, "#D6B7CB"),
            (0.62, "#FFB2A5"),
            (0.85, "#FF8E86"),
            (1.00, "#E5708F"),
        ],
        glow="#FFD9BE",
        glow_x=0.7,
        glow_amt=0.45,
        ink1="#FF7F7A",
        ink2="#7C8FD0",
        mountain_ink="#2A3A8F",
    ),
    "Island · Mitternachtssonne": dict(
        stops=[
            (0.00, "#8CB2D5"),
            (0.35, "#E6D6D4"),
            (0.62, "#FFD3A6"),
            (0.85, "#FFB787"),
            (1.00, "#F59D8A"),
        ],
        glow="#FFF0C8",
        glow_x=0.15,
        glow_amt=0.5,
        ink1="#FFA25E",
        ink2="#7AA8D8",
        mountain_ink="#27407F",
    ),
    "Patagonien · Sturmlicht": dict(
        stops=[
            (0.00, "#5C6B8A"),
            (0.35, "#9DA6BB"),
            (0.62, "#E5C5B6"),
            (0.85, "#F4A68C"),
            (1.00, "#D5786D"),
        ],
        glow="#FFD8B5",
        glow_x=0.9,
        glow_amt=0.4,
        ink1="#F28A6E",
        ink2="#4F5F86",
        mountain_ink="#1F2A55",
    ),
    "Aurora · Polarlicht": dict(
        stops=[
            (0.00, "#0E2638"),
            (0.35, "#1C5960"),
            (0.62, "#3BA48A"),
            (0.85, "#9CDFAF"),
            (1.00, "#E4F2D6"),
        ],
        glow="#C9F5D4",
        glow_x=0.45,
        glow_amt=0.35,
        ink1="#3FBF8F",
        ink2="#14324A",
        mountain_ink="#14214F",
    ),
    "Gletscher-Eis": dict(
        stops=[
            (0.00, "#B9DCEF"),
            (0.35, "#D8ECF4"),
            (0.62, "#EFF5F2"),
            (0.85, "#FAE6DF"),
            (1.00, "#F4D3D8"),
        ],
        glow="#FFFFFF",
        glow_x=0.5,
        glow_amt=0.3,
        ink1="#F7B7C4",
        ink2="#8FC6E6",
        mountain_ink="#2F4FA8",
    ),
    "Wüstenrot (Ink & Paper Rot)": dict(
        stops=[
            (0.00, "#E7D3C7"),
            (0.35, "#F5C6B2"),
            (0.62, "#F29A82"),
            (0.85, "#DE695D"),
            (1.00, "#B6465A"),
        ],
        glow="#FFE2C4",
        glow_x=0.65,
        glow_amt=0.35,
        ink1="#E8604F",
        ink2="#B04466",
        mountain_ink="#3A2A6E",
    ),
    "Mono · Ultramarin": dict(
        stops=[
            (0.00, "#ECEEF6"),
            (0.35, "#C6CDEC"),
            (0.62, "#93A0DC"),
            (0.85, "#6072CB"),
            (1.00, "#3A4DB9"),
        ],
        glow="#FBF8EE",
        glow_x=0.5,
        glow_amt=0.0,
        ink1="#3A4DB9",
        ink2="#93A0DC",
        mountain_ink="#1C2A80",
    ),
    "Riso · Fluo Pink & Teal": dict(
        stops=[
            (0.00, "#7DCFD2"),
            (0.35, "#CBE6E0"),
            (0.62, "#FFD4E1"),
            (0.85, "#FF9BC2"),
            (1.00, "#FF6EA5"),
        ],
        glow="#FFF3F0",
        glow_x=0.5,
        glow_amt=0.25,
        ink1="#FF48B0",
        ink2="#00A5B5",
        mountain_ink="#0078BF",
    ),
}


def make_sky(H, W, stops, horizon_y, glow_hex, glow_x, glow_amt, rng, dither=True):
    lut = gradient_lut(stops)
    yy = np.arange(H, dtype=np.float32)
    v = np.clip(yy / max(horizon_y, 1.0), 0, 1)
    col = lut[(v * (len(lut) - 1)).astype(int)]  # (H,3)
    sky = np.broadcast_to(col[:, None, :], (H, W, 3)).astype(np.float32).copy()

    if glow_amt > 0:
        xx = np.arange(W, dtype=np.float32)[None, :] / W
        yv = v[:, None]
        g = np.exp(-((xx - glow_x) ** 2) / (2 * 0.28**2)) * np.exp(
            -((1 - yv) ** 2) / (2 * 0.45**2)
        )
        g = (g * glow_amt)[..., None]
        glow = hex_to_rgb(glow_hex)
        lin = srgb_to_linear(sky) * (1 - g) + srgb_to_linear(glow)[None, None, :] * g
        sky = linear_to_srgb(lin).astype(np.float32)
    if dither:  # gegen Streifen (Banding) im Verlauf
        sky += rng.uniform(-1.2, 1.2, (H, W, 1)).astype(np.float32)
    return sky


# =========================================================================== #
#  Siebdruck-Raster (aus dem Blue Print Stylizer)
# =========================================================================== #
def line_kernel(length, angle_deg):
    k = np.zeros((length, length), np.float32)
    c = (length - 1) / 2.0
    a = np.deg2rad(angle_deg)
    for t in np.linspace(-c, c, length * 3):
        k[int(round(c + t * np.sin(a))), int(round(c + t * np.cos(a)))] = 1.0
    return k / k.sum()


def rank_equalize(x):
    flat = x.ravel()
    order = np.argsort(flat, kind="stable")
    out = np.empty_like(flat)
    out[order] = np.linspace(0.0, 1.0, flat.size, dtype=np.float32)
    return out.reshape(x.shape)


def mezzo_screen(h, w, grain, angle, swirl, rng):
    """Fingerabdruck-Linien + bandbegrenztes Strichkorn, gleichverteilt 0..1."""
    period = 3.4 * grain
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    def warp(amount):
        return (fractal_noise(h, w, rng, octaves=4, base=4) - 0.5) * amount

    def grating(ang):
        a = np.deg2rad(ang)
        rot = warp(np.deg2rad(50) * swirl)
        u = xx * np.cos(a + rot) + yy * np.sin(a + rot)
        return np.cos(2 * np.pi * u / period + warp(6.0 * swirl) * 2 * np.pi)

    def strokes(ang):
        L = max(5, int(round(2.2 * period)) | 1)
        n = rng.normal(0, 1, (h, w)).astype(np.float32)
        n = cv2.GaussianBlur(n, (0, 0), 0.45 * grain) - cv2.GaussianBlur(
            n, (0, 0), 1.6 * grain
        )
        n = cv2.filter2D(n, -1, line_kernel(L, ang))
        return n / (n.std() + 1e-6)

    scr = (
        0.55 * grating(angle)
        + 0.35 * grating(angle + 75)
        + 0.55 * strokes(angle)
        + 0.35 * strokes(angle + 75)
    )
    scr = scr - cv2.GaussianBlur(scr, (0, 0), 2.5 * period)
    return rank_equalize(scr.astype(np.float32))


def screen_ink(tone, T, scale, spread=0.25):
    soft = 0.035
    T = soft + T * (1 - 2 * soft)
    ink = smoothstep(T - soft, T + soft, tone)
    if spread > 0:
        b = cv2.GaussianBlur(ink, (0, 0), (0.3 + 0.5 * spread) * scale)
        ink = smoothstep(0.32, 0.52, b)
    return ink


def mountain_tone(rgb, mask, contrast, highlight_clip, shadow_fill, detail, scale):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.bilateralFilter(gray, 5, 20, 3)
    g = (
        cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        .apply(gray)
        .astype(np.float32)
        / 255.0
    )
    if detail > 0:
        g = g + (g - cv2.GaussianBlur(g, (0, 0), 2.0 * scale)) * 1.2 * detail
        g = g + (g - cv2.GaussianBlur(g, (0, 0), 8.0 * scale)) * 0.35 * detail
    sel = g[mask > 0.5] if np.any(mask > 0.5) else g
    lo, hi = np.percentile(sel, [1, 99])
    g = np.clip((g - lo) / (hi - lo + 1e-6), 0, 1)
    g = np.clip((g - 0.5) * contrast + 0.5, 0, 1)
    tone = 1.0 - g
    return np.clip(
        (tone - highlight_clip) / (shadow_fill - highlight_clip + 1e-6), 0, 1
    )


def solve_two_inks(target, paper, ink1, ink2, steps=33):
    """Für jede Zielfarbe die Deckung (a,b) zweier übereinander gedruckter
    Farben finden (Multiplikationsmodell wie beim echten Überdruck)."""
    a = np.linspace(0, 1, steps, dtype=np.float32)
    A, B = np.meshgrid(a, a, indexing="ij")
    A, B = A.ravel(), B.ravel()
    f1 = ink1 / paper
    f2 = ink2 / paper
    cand = (
        paper[None]
        * (1 - A[:, None] * (1 - f1[None]))
        * (1 - B[:, None] * (1 - f2[None]))
    )
    cand_lab = rgb_to_oklab(cand)
    tl = rgb_to_oklab(target.reshape(-1, 3))
    best = np.empty(len(tl), np.int64)
    for i in range(0, len(tl), 4096):
        d = ((tl[i : i + 4096, None, :] - cand_lab[None]) ** 2).sum(-1)
        best[i : i + 4096] = d.argmin(1)
    return A[best].reshape(target.shape[:2]), B[best].reshape(target.shape[:2])


# =========================================================================== #
#  Haupt-Pipeline
# =========================================================================== #
MODES = ["Irisdruck", "Mehrfarbdruck"]


def render(
    rgb,
    sky_alpha,
    mode,
    preset,
    stops=None,
    glow=None,
    glow_x=None,
    glow_amt=None,
    horizon_offset=0.0,
    paper_hex="#FBF8EE",
    mountain_ink=None,
    ink1=None,
    ink2=None,
    p_contrast=1.15,
    p_highlight=0.10,
    p_shadow=0.86,
    p_detail=1.0,
    grain=1.0,
    sky_strength=0.4,
    sky_grain=0.8,
    snow_blush=0.3,
    fade_top=0.0,
    fade_curve=1.0,
    fade_mountains=False,
    registration=0.0,
    seed=3,
    return_layers=False,
):
    P = PRESETS[preset]
    stops = stops or P["stops"]
    glow = glow or P["glow"]
    glow_x = P["glow_x"] if glow_x is None else glow_x
    glow_amt = P["glow_amt"] if glow_amt is None else glow_amt
    mountain_ink = mountain_ink or P["mountain_ink"]
    ink1 = ink1 or P["ink1"]
    ink2 = ink2 or P["ink2"]

    rng = np.random.default_rng(seed)
    H, W = rgb.shape[:2]
    scale = max(1.0, max(H, W) / 1100.0)
    alpha_sky = sky_alpha
    alpha_mt = 1.0 - alpha_sky

    # Horizont = tiefste Himmelsstelle (Täler zwischen den Gipfeln)
    rows = np.where(alpha_sky > 0.5, np.arange(H)[:, None], 0)
    horizon = (
        float(np.percentile(rows.max(axis=0), 95)) if alpha_sky.max() > 0.5 else H * 0.5
    )
    horizon = max(10.0, horizon * (1.0 + horizon_offset))
    sky = make_sky(H, W, stops, horizon, glow, glow_x, glow_amt, rng, dither=False)

    paper = hex_to_rgb(paper_hex)
    mi = hex_to_rgb(mountain_ink)

    # Passerversatz: jede Druckfarbe verrutscht minimal gegen die Bergfarbe,
    # wie beim echten Siebdruck, wenn Sieb und Bogen nicht 100 % deckungsgleich liegen.
    reg_rng = np.random.default_rng(seed + 991)

    def misregister(k):
        if registration <= 0:
            return k
        ang = reg_rng.uniform(0, 2 * np.pi)
        mag = registration * 3.0 * scale * reg_rng.uniform(0.6, 1.0)
        M = np.float32([[1, 0, mag * np.cos(ang)], [0, 1, mag * np.sin(ang)]])
        return cv2.warpAffine(
            k, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT
        )

    # Ausblenden nach oben: Die Farbdeckung läuft zum oberen Rand hin auf 0,
    # die Rasterpunkte werden immer spärlicher, die oberste Zeile ist reines Papier.
    if fade_top > 0:
        t = np.clip(np.arange(H, dtype=np.float32) / max(1.0, fade_top * H), 0, 1)
        fade = (smoothstep(0.0, 1.0, t) ** fade_curve)[:, None]
    else:
        fade = np.ones((H, 1), np.float32)

    # ---- Berge: Ultramarin-Raster wie im Blue Print Stylizer ---------------- #
    tone = (
        mountain_tone(rgb, alpha_mt, p_contrast, p_highlight, p_shadow, p_detail, scale)
        * alpha_mt
    )
    T_mt = mezzo_screen(H, W, grain * scale, 35, 1.0, rng)
    if fade_mountains:
        tone = tone * fade
    ink_mt = screen_ink(tone, T_mt, scale)
    lit = np.clip(1 - tone / 0.35, 0, 1) * alpha_mt  # beleuchteter Schnee

    if mode == "Irisdruck":
        # Deckung des Himmels: hoch = ruhig (wenige Papierpunkte), niedrig = sichtbarer Druck.
        cov = 0.96 - 0.40 * sky_strength
        # Die Farbe in der Wanne wird so gemischt, dass Farbe + durchscheinendes Papier
        # im Mittel wieder genau den Zielverlauf ergeben.
        ink_col = np.clip(paper[None, None] + (sky - paper[None, None]) / cov, 0, 255)
        T_sky = mezzo_screen(H, W, sky_grain * scale, 15, 0.35, rng)
        cov_map = cov * alpha_sky * fade
        # Alpenglühen im Druck: die Verlaufsfarbe legt sich hauchdünn auf den Schnee
        if snow_blush > 0:
            cov_map = np.maximum(cov_map, lit * snow_blush * 0.45)
        k_sky = misregister(screen_ink(cov_map, T_sky, scale))
        out = paper[None, None] * (1 - k_sky[..., None]) + ink_col * k_sky[..., None]
        layers = [("Himmel (Irisdruck)", k_sky, ink_col)]
    else:
        i1, i2 = hex_to_rgb(ink1), hex_to_rgb(ink2)
        small = cv2.resize(
            sky, (max(8, W // 6), max(8, H // 6)), interpolation=cv2.INTER_AREA
        )
        ca, cb = solve_two_inks(small, paper, i1, i2)
        ca = (
            cv2.resize(
                cv2.GaussianBlur(ca, (0, 0), 1.0),
                (W, H),
                interpolation=cv2.INTER_LINEAR,
            )
            * alpha_sky
        )
        cb = (
            cv2.resize(
                cv2.GaussianBlur(cb, (0, 0), 1.0),
                (W, H),
                interpolation=cv2.INTER_LINEAR,
            )
            * alpha_sky
        )
        ca, cb = ca * fade, cb * fade
        if snow_blush > 0:
            ca = np.maximum(ca, lit * snow_blush * 0.55)
        # klassisch: jede Farbe eigener Rasterwinkel
        k1 = misregister(
            screen_ink(ca, mezzo_screen(H, W, sky_grain * scale, 15, 0.35, rng), scale)
        )
        k2 = misregister(
            screen_ink(cb, mezzo_screen(H, W, sky_grain * scale, 75, 0.35, rng), scale)
        )
        out = paper[None, None].repeat(H, 0).repeat(W, 1)
        for k, c in ((k1, i1), (k2, i2)):
            out = out * (1 - k[..., None] * (1 - (c / paper)[None, None]))
        layers = [("Himmelsfarbe 1", k1, i1), ("Himmelsfarbe 2", k2, i2)]

    # Berge als letzte Farbe darüber (Überdruck)
    out = out * (1 - ink_mt[..., None] * (1 - (mi / paper)[None, None]))
    # leichte Schwankung der Farbdichte + feines Papierkorn
    dens = 1.0 + 0.04 * (fractal_noise(H, W, rng, octaves=3, base=6) - 0.5)
    out = paper[None, None] - (paper[None, None] - out) * dens[..., None]
    out += rng.normal(0, 1.2, (H, W, 1)).astype(np.float32)
    img = np.clip(out, 0, 255).astype(np.uint8)
    if return_layers:
        layers.append(("Berge", ink_mt, mi))
        return img, dict(paper=paper, W=W, H=H, layers=layers)
    return img


# =========================================================================== #
#  Vektor-Export (SVG)
# =========================================================================== #
def _rgb_hex(c) -> str:
    c = np.clip(np.asarray(c, np.float32), 0, 255).astype(int)
    return "#%02X%02X%02X" % tuple(c)


def mask_to_paths(k: np.ndarray, upsample: int = 2, chunk_chars: int = 150_000) -> list:
    """Rastermaske einer Druckfarbe -> Liste von SVG-Pfaden mit weichen Kurven.

    Konturen werden auf doppelter Auflösung gesucht und als Bézierkurven durch die
    Kantenmitten geführt: Das Korn bleibt bei jeder Vergrößerung rund und scharf.
    Jede Form bleibt mit ihren Löchern in einem Pfad (evenodd); die Pfade werden
    in handliche Stücke geteilt, damit auch Illustrator & Co. sie problemlos lesen."""
    if upsample > 1:
        k = cv2.resize(
            k, None, fx=upsample, fy=upsample, interpolation=cv2.INTER_LINEAR
        )
    b = (k > 0.5).astype(np.uint8)
    contours, hier = cv2.findContours(b, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_TC89_KCOS)
    if not contours:
        return []
    hier = hier[0]
    f = 1.0 / upsample

    def sub(c):
        pts = c[:, 0, :].astype(np.float32) * f
        n = len(pts)
        if n < 3:
            return ""
        mids = (pts + np.roll(pts, -1, axis=0)) / 2
        seg = [f"M{mids[-1][0]:.1f} {mids[-1][1]:.1f}"]
        seg += [
            f"Q{pts[i][0]:.1f} {pts[i][1]:.1f} {mids[i][0]:.1f} {mids[i][1]:.1f}"
            for i in range(n)
        ]
        return "".join(seg) + "Z"

    paths, cur, size = [], [], 0
    for i, h in enumerate(hier):
        if h[3] != -1:  # Loch: wird mit seiner äußeren Form geschrieben
            continue
        group = sub(contours[i])
        child = h[2]
        while child != -1:
            group += sub(contours[child])
            child = hier[child][0]
        if not group:
            continue
        cur.append(group)
        size += len(group)
        if size > chunk_chars:
            paths.append("".join(cur))
            cur, size = [], 0
    if cur:
        paths.append("".join(cur))
    return paths


def _png_data_uri(rgb: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def layers_to_svg(info: dict, width_cm=None, only=None, black=False, upsample=2) -> str:
    """Gesamtmotiv (Papier + alle Farben übereinander) oder ein einzelner Farbauszug
    (only=Ebenenname, black=True: schwarz auf transparent, als Vorlage für Siebdruckfilme).
    """
    W, H = info["W"], info["H"]
    if width_cm:
        size = f'width="{width_cm * 10:.1f}mm" height="{width_cm * 10 * H / W:.1f}mm"'
    else:
        size = f'width="{W}" height="{H}"'
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
        f'xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" {size} viewBox="0 0 {W} {H}">'
    ]
    if not black:
        out.append(
            f'<g id="Papier" inkscape:groupmode="layer" inkscape:label="Papier">'
            f'<rect width="{W}" height="{H}" fill="{_rgb_hex(info["paper"])}"/></g>'
        )
    for i, (name, k, color) in enumerate(info["layers"]):
        if only and name != only:
            continue
        ds = mask_to_paths(k, upsample)
        blend = "" if black else ' style="mix-blend-mode:multiply"'
        out.append(
            f'<g id="farbe{i + 1}" inkscape:groupmode="layer" inkscape:label="{name}"{blend}>'
        )
        if black:
            out += [f'<path d="{d}" fill="#000000" fill-rule="evenodd"/>' for d in ds]
        elif isinstance(color, np.ndarray) and color.ndim == 3:
            # Irisdruck: Verlaufsfarbe als weiches Bild, ausgestanzt durch die Vektor-Kornform.
            # Ein weicher Verlauf verliert beim Vergrößern nichts; die Schärfe liegt im Vektor.
            small = cv2.resize(
                color, (max(8, W // 8), max(8, H // 8)), interpolation=cv2.INTER_AREA
            )
            uri = _png_data_uri(small)
            clip = "\n".join(f'<path d="{d}" clip-rule="evenodd"/>' for d in ds)
            out.append(f'<defs><clipPath id="clip{i}">{clip}</clipPath></defs>')
            out.append(
                f'<image x="0" y="0" width="{W}" height="{H}" preserveAspectRatio="none" '
                f'href="{uri}" xlink:href="{uri}" clip-path="url(#clip{i})"/>'
            )
        else:
            out += [
                f'<path d="{d}" fill="{_rgb_hex(color)}" fill-rule="evenodd"/>'
                for d in ds
            ]
        out.append("</g>")
    out.append("</svg>")
    return "\n".join(out)


def vector_package(info: dict, base: str, width_cm=None, settings_txt=None) -> bytes:
    """ZIP: Gesamtmotiv als SVG + je Druckfarbe ein schwarzer Farbauszug."""
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(f"{base}.svg", layers_to_svg(info, width_cm))
        for j, (name, _, _) in enumerate(info["layers"]):
            safe = "".join(ch if ch.isalnum() else "_" for ch in name).strip("_")
            z.writestr(
                f"Farbauszuege/{j + 1}_{safe}.svg",
                layers_to_svg(info, width_cm, only=name, black=True),
            )
        if settings_txt:
            z.writestr("einstellungen.txt", settings_txt)
    return zbuf.getvalue()


def compute_mask(rgb_in_rgba, sensitivity=0.45, shift=0, softness=1.0, smooth=0.5):
    """RGBA mit Transparenz -> Alpha verwenden, sonst Himmel automatisch erkennen."""
    if rgb_in_rgba.shape[2] == 4 and rgb_in_rgba[..., 3].min() < 250:
        a = rgb_in_rgba[..., 3].astype(np.float32) / 255.0
        return 1.0 - a
    rgb = rgb_in_rgba[..., :3]
    sky, _ = detect_sky(rgb, sensitivity, smooth)
    return refine_mask(rgb, sky, shift, softness)


# =========================================================================== #
#  DESIGN.md-Generator: UI-Design-System aus dem aktuellen Preset
# =========================================================================== #
def _lum(rgb) -> float:
    c = srgb_to_linear(np.asarray(rgb, np.float32))
    return float(0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2])


def contrast(a, b) -> float:
    la, lb = sorted([_lum(a), _lum(b)], reverse=True)
    return (la + 0.05) / (lb + 0.05)


def _shade(rgb, dl: float):
    """Helligkeit in OKLab verschieben (dl < 0 = dunkler), Farbton bleibt."""
    lab = rgb_to_oklab(np.asarray(rgb, np.float32)[None])[0]
    lab[0] = np.clip(lab[0] + dl, 0, 1)
    return np.clip(oklab_to_rgb(lab[None])[0], 0, 255)


def _mix(a, b, t):
    la = rgb_to_oklab(np.asarray(a, np.float32)[None])[0]
    lb = rgb_to_oklab(np.asarray(b, np.float32)[None])[0]
    return np.clip(oklab_to_rgb((la * (1 - t) + lb * t)[None])[0], 0, 255)


def _ensure_contrast(fg, bg, target=4.5):
    """Farbe so lange abdunkeln (auf hellem Grund) bzw. aufhellen, bis der Kontrast reicht."""
    fg = np.asarray(fg, np.float32)
    step = -0.02 if _lum(bg) > 0.3 else 0.02
    for _ in range(60):
        if contrast(fg, bg) >= target:
            break
        fg = _shade(fg, step)
    return fg


def design_md(preset, stops, glow, paper_hex, ink_hex, ink1_hex, ink2_hex) -> str:
    paper = hex_to_rgb(paper_hex)
    ink = hex_to_rgb(ink_hex)
    hx = _rgb_hex

    # --- abgeleitete Farben -------------------------------------------------- #
    ink_ui = _ensure_contrast(ink, paper, 4.5)  # Primär, textfähig
    ink_deep = _shade(ink_ui, -0.08)
    text = _ensure_contrast(_mix(ink_ui, np.zeros(3), 0.55), paper, 12)
    muted = _ensure_contrast(_mix(text, paper, 0.38), paper, 4.6)
    paper_deep = _shade(paper, -0.035)
    paper_sunk = _shade(paper, -0.07)
    line = _mix(ink_ui, paper, 0.84)
    sky = [(p, hex_to_rgb(c)) for p, c in sorted(stops)]
    chroma = [np.linalg.norm(rgb_to_oklab(c[None])[0][1:]) for _, c in sky]
    accent = sky[int(np.argmax(chroma))][1]  # sattester Ton des Himmels
    accent_ui = _ensure_contrast(accent, paper, 3.0)  # für Icons und große Schrift
    on_accent = text if contrast(text, accent) >= contrast(paper, accent) else paper
    on_ink = (
        paper
        if contrast(paper, ink_ui) >= 4.5
        else np.array([255, 255, 255], np.float32)
    )
    danger = _ensure_contrast(
        _mix(accent, np.array([200, 40, 40], np.float32), 0.6), paper, 4.5
    )
    sky_css = ", ".join(f"{hx(c)} {p * 100:.0f}%" for p, c in sky)
    pairs = [
        ("--ink auf --paper", ink_ui, paper),
        ("--text auf --paper", text, paper),
        ("--text-muted auf --paper", muted, paper),
        ("--on-ink auf --ink", on_ink, ink_ui),
        ("--accent-strong auf --paper (Icons, Schrift ab 24 px)", accent_ui, paper),
        ("--on-accent auf --accent (Badges)", on_accent, accent),
        ("--danger auf --paper", danger, paper),
    ]
    contrast_rows = "\n".join(
        f"| {n} | {contrast(a, b):.1f} : 1 | "
        f"{'AA' if contrast(a, b) >= 4.5 else ('AA groß' if contrast(a, b) >= 3 else '–')} |"
        for n, a, b in pairs
    )
    adjusted = []
    if hx(ink_ui) != hx(ink):
        adjusted.append(
            f"Die Bergfarbe {hx(ink)} war für Text zu hell und wurde für die UI auf {hx(ink_ui)} abgedunkelt."
        )
    if hx(accent_ui) != hx(accent):
        adjusted.append(
            f"Für Icons und große Schrift ist der Akzent {hx(accent)} zu hell; "
            f"dafür gibt es `--accent-strong` = {hx(accent_ui)}."
        )
    adjusted_txt = ("\n> " + "\n> ".join(adjusted) + "\n") if adjusted else ""

    T = {
        "%PRESET%": preset,
        "%PAPER%": hx(paper),
        "%PAPER_DEEP%": hx(paper_deep),
        "%PAPER_SUNK%": hx(paper_sunk),
        "%INK%": hx(ink_ui),
        "%INK_DEEP%": hx(ink_deep),
        "%TEXT%": hx(text),
        "%MUTED%": hx(muted),
        "%LINE%": hx(line),
        "%ACCENT%": hx(accent),
        "%ACCENT_STRONG%": hx(accent_ui),
        "%ON_ACCENT%": hx(on_accent),
        "%ON_INK%": hx(on_ink),
        "%DANGER%": hx(danger),
        "%GLOW%": glow,
        "%SKY%": sky_css,
        "%INK1%": ink1_hex,
        "%INK2%": ink2_hex,
        "%CONTRAST%": contrast_rows,
        "%ADJUSTED%": adjusted_txt,
    }
    md = DESIGN_TEMPLATE
    for k, v in T.items():
        md = md.replace(k, v)
    return md


DESIGN_TEMPLATE = r"""# DESIGN.md · Ink & Paper UI · Preset „%PRESET%“

Design-System für Interfaces rund um die Siebdruck-Bilder aus dem Alpenglow Studio.
Erzeugt aus dem Preset **%PRESET%**. Alle Farben, Kontraste und Verläufe in dieser
Datei passen zu den Bildern, die mit genau diesem Preset gedruckt wurden.

---

## 1. Grundsatz: Gedruckt ist, was man ansieht. Digital ist, was man anfasst.

Druckinspirierte Websites wirken dann stark, wenn das Korn eine **Materialaussage** ist
und keine Dekoration. Deshalb gilt eine klare Arbeitsteilung:

| Gedruckt (Korn, Raster, Passerversatz) | Digital (flach, scharf, ruhig) |
|---|---|
| Bilder, Hero, große Farbflächen | Buttons, Eingabefelder, Schalter |
| Sektionstrenner (Grat-Band) | Navigation, Tabs, Menüs |
| Hintergrund großer CTA-Blöcke | Fließtext, Labels, Tabellen |
| Lade- und Leerzustände | Fokus-, Fehler- und Auswahlzustände |
| Hover-Effekte als *Andeutung* | Alles, was man lesen oder präzise treffen muss |

**Warum Bedienelemente nicht gerastert werden:**
- **Lesbarkeit:** Text auf Korn verliert Kontrast; bei 14–16 px franst Schrift optisch aus.
- **Maßstab:** Korn braucht Fläche. Auf 40 px Buttonhöhe wirkt es wie Schmutz, nicht wie Druck.
- **Zustände:** Hover, Fokus, deaktiviert müssen eindeutig sein. Rauschen überdeckt feine Unterschiede.
- **Bildschirm-Raster:** Feines Korn auf kleinen Flächen erzeugt beim Skalieren Flimmern (Moiré).

Die Druckanmutung kommt in die UI nicht über Textur, sondern über **Druck-Logik**:
nur wenige Farben, Flächen statt Verläufen, harte Kanten, Überdruck, Passerversatz als
Schatten, Papier als Grundton.

---

## 2. Farben

%ADJUSTED%
| Token | Wert | Rolle |
|---|---|---|
| `--paper` | `%PAPER%` | Seitenhintergrund. Identisch mit dem Papier der Bilder |
| `--paper-deep` | `%PAPER_DEEP%` | Karten, abgesetzte Sektionen, Hover-Flächen |
| `--paper-sunk` | `%PAPER_SUNK%` | Eingabefelder, gedrückte Zustände |
| `--ink` | `%INK%` | Primärfarbe: Buttons, Links, Fokus, Icons (= Bergfarbe) |
| `--ink-deep` | `%INK_DEEP%` | Hover/Active der Primärfarbe |
| `--on-ink` | `%ON_INK%` | Text auf `--ink`-Flächen |
| `--text` | `%TEXT%` | Fließtext (nie reines Schwarz) |
| `--text-muted` | `%MUTED%` | Sekundärtext, Platzhalter-Labels |
| `--line` | `%LINE%` | Haarlinien, Rahmen |
| `--accent` | `%ACCENT%` | Sattester Ton des Himmels. Dekorativ: Versatz-Schatten, Badge-Flächen, Fortschritt |
| `--accent-strong` | `%ACCENT_STRONG%` | Akzent mit genug Kontrast für Icons und große Schrift |
| `--on-accent` | `%ON_ACCENT%` | Text auf `--accent`-Flächen |
| `--danger` | `%DANGER%` | Fehler. Aus dem Himmelston abgeleitet, damit er zur Palette passt |
| `--sky` | Verlauf, s. u. | Nur für Bildflächen und große Hintergründe |

Druckfarben für den Mehrfarbdruck: `%INK1%` und `%INK2%`.

### Kontraste (WCAG)

| Paar | Kontrast | Stufe |
|---|---|---|
%CONTRAST%

### Status ohne Ampel
Der Stil hat eine Druckfarbe, keine Ampel. Zustände werden über **Füllung und Form** unterschieden:
- Erfolg / aktiv: volle `--ink`-Fläche
- Neutral / inaktiv: Outline in `--ink`
- Warnung: Outline in `--accent-strong`, gestrichelt
- Fehler: `--danger` mit Icon und Text. Nie nur über die Farbe

---

## 3. Der Himmel als CSS

```css
--sky: linear-gradient(180deg, %SKY%);
--sky-glow: radial-gradient(60% 50% at 80% 100%, %GLOW%99, transparent 70%);
```
Einsatz: Hero-Hintergründe ohne Bild, Leerzustände, große CTA-Blöcke. **Immer** mit
Druckkorn (Abschnitt 6) kombinieren: ein glatter CSS-Verlauf neben gedruckten Bildern
wirkt aufgesetzt. Bevorzugt: den Himmel direkt als gedrucktes Bild aus dem Studio exportieren.

---

## 4. Typografie

| Rolle | Schrift | Alternativen |
|---|---|---|
| Headlines | Inter Tight 500 | Neue Montreal, General Sans |
| Text & UI | Inter 400/500 | Geist, Manrope |
| Bildunterschriften, Zitate | Newsreader 400 / Italic | Source Serif, IBM Plex Serif |
| Labels, Zahlen, Höhenangaben | JetBrains Mono 400 | IBM Plex Mono |

Skala: 72 · 56 · 40 · 22 · 19 · 16 · 13 · 11 px. Headlines `letter-spacing: -0.025em`, Mono-Labels
in Versalien mit `0.08em`. Zahlen mit `font-variant-numeric: tabular-nums`.

---

## 5. Raster & Form

- Container 1240 px, 12 Spalten, Gutter 24 px, Sektionsabstand 160 / 96 px (Mobil)
- Abstände: 4 · 8 · 12 · 16 · 24 · 32 · 48 · 64 · 96 · 128 · 160
- Radien: 6 px (Felder, Tags) · 14 px (Karten) · 28 px (große Panels) · Pill für Buttons
- **Keine weichen Schatten.** Tiefe entsteht durch Papiertöne und den Passerversatz-Schatten (Abschnitt 7.1)
- Linien: 1 px `--line`

---

## 6. Druckkorn in der UI

Korn kommt nur auf **große, ruhige Flächen** (mind. ca. 240 × 160 px) und nie unter Text kleiner als 18 px.

**Variante A (empfohlen):** Fläche als Bild aus dem Studio exportieren (gleiches Preset, gleicher Seed).

**Variante B (CSS/SVG):** Papierkorn als Rauschfilter über einer Fläche:
```html
<svg width="0" height="0" style="position:absolute">
  <filter id="grain"><feTurbulence type="fractalNoise" baseFrequency=".9" numOctaves="2" stitchTiles="stitch"/>
    <feColorMatrix values="0 0 0 0 0  0 0 0 0 0  0 0 0 0 0  0 0 0 -1.4 1"/></filter>
</svg>
```
```css
.printed { position: relative; background: var(--sky); isolation: isolate; }
.printed::after { content: ""; position: absolute; inset: 0; filter: url(#grain);
  background: var(--paper); opacity: .55; mix-blend-mode: screen; pointer-events: none; }
```
Das stanzt Papierpunkte aus der Farbfläche, ähnlich dem Irisdruck mit „Druckstruktur“ ca. 0,4.

---

## 7. Komponenten

### 7.1 Buttons
| Variante | Gestaltung |
|---|---|
| **Primär** | Pill, Fläche `--ink`, Text `--on-ink`, 15 px/500, Höhe 44 px, Padding 0 22 px |
| **Sekundär** | Pill, transparent, 1,5 px Rahmen `--ink`, Text `--ink` |
| **Ghost / Text** | Text `--ink`, Unterstreichung 1 px mit 3 px Abstand |
| **Druck-CTA** (max. 1 pro Seite) | Wie Primär, plus Passerversatz-Schatten: harter Versatz ohne Unschärfe in `--accent` |

**Passerversatz-Schatten** ist die Signatur des Stils: Die zweite Druckfarbe sitzt leicht versetzt
unter der ersten, wie bei einem verrutschten Sieb.
```css
.btn-print { box-shadow: 3px 3px 0 0 var(--accent); transition: box-shadow .15s, transform .15s; }
.btn-print:hover { box-shadow: 5px 5px 0 0 var(--accent); transform: translate(-1px, -1px); }
.btn-print:active { box-shadow: 0 0 0 0 var(--accent); transform: translate(2px, 2px); } /* Farben decken sich */
```
Zustände: Hover `--ink-deep` · Active 1 px nach unten · Fokus 2 px Ring `--ink`, 3 px Abstand ·
Deaktiviert: Outline `--line`, Text `--text-muted`, kein Versatz.

### 7.2 Textfelder & Textarea
- Hintergrund `--paper-sunk`, kein Rahmen, unten 1,5 px Linie `--text-muted`, Radius 6 px oben
- Fokus: Unterlinie wird 2 px `--ink`, Hintergrund `--paper`. Wie frisch gedruckte Linie
- Label immer sichtbar darüber (13 px, `--text`), Hinweistext darunter (13 px, `--text-muted`)
- Fehler: Unterlinie `--danger`, Meldung mit Icon darunter, Feld behält Inhalt
- Keine Platzhalter als Label-Ersatz

### 7.3 Select, Checkbox, Radio, Toggle
- **Select:** wie Textfeld, Pfeil als 1,5-px-Linienicon in `--ink`; Menü auf `--paper`, Rahmen `--line`, aktive Option `--paper-deep`
- **Checkbox:** 18 px, 1,5 px Rahmen `--ink`, Radius 4 px; aktiv: volle `--ink`-Fläche mit Haken in `--on-ink`
- **Radio:** Kreis, aktiv mit 8-px-Punkt in `--ink`
- **Toggle:** Schiene `--paper-sunk` mit Rahmen `--line`; aktiv: Schiene `--ink`, Knopf `--paper`

### 7.4 Navigation & Tabs
- Navigation: schwebende Pill, `--paper` @ 85 % mit `backdrop-filter: blur(12px)`, Rahmen `--line`
- Aktiver Link: Unterstreichung 2 px `--ink`. Keine Hintergrundpillen
- Tabs: Text 15 px; aktiver Tab mit 2-px-Linie `--ink`, die beim Wechsel gleitet

### 7.5 Karten
- `--paper-deep`, Radius 14 px, Padding 28 px, kein Schatten
- Optional ein gedrucktes Bild oben, **randlos** und unten hart angeschnitten. Das Bild mit Papier `%PAPER_DEEP%` exportieren
- Hover (klickbare Karten): Hintergrund `--paper-sunk`, Pfeil wandert 3 px

### 7.6 Badges & Tags: der Stempel
- Mono 11 px, Versalien, Padding 4 × 8 px, Radius 6 px
- Standard: Outline 1 px `--ink`. Hervorgehoben: Fläche `--accent`, Text `--on-accent`
- Optional leicht gedreht (−2°), wie ein Stempelabdruck. Höchstens einer pro Ansicht

### 7.7 Hinweise, Toasts, Dialoge
- Alerts: linke 3-px-Kante in Statusfarbe, Fläche `--paper-deep`, Icon + Text
- Toast: `--text`-Fläche, Text `--paper`, Mono-Label für den Typ, unten rechts, 4 s
- Dialog: `--paper`, Radius 28 px, Rahmen `--line`; Abdunklung `rgb(0 0 0 / .35)` mit Papierkorn (Abschnitt 6)

### 7.8 Tabellen & Daten
- Zeilenlinien `--line`, keine Zebra-Streifen; Kopf in Mono 11 px Versalien
- Zahlen rechtsbündig, `tabular-nums`; Diagramme einfarbig in `--ink`, zweite Serie `--accent-strong`

### 7.9 Laden & Leerzustände: hier darf gedruckt werden
- **Skeleton:** Flächen in `--paper-deep`, darüber wandert ein Kornschleier (Abschnitt 6), statt glatt zu schimmern
- **Fortschritt:** 4 px Balken; die Füllung ist der Himmelsverlauf `--sky`, mit Korn
- **Leerzustand:** kleines gedrucktes Gipfelmotiv + eine Zeile Text + ein Sekundär-Button

### 7.10 Trenner & Footer
- **Grat-Band:** eine gedruckte Bergsilhouette, 80–140 px hoch, vollbreit, als Sektionstrenner
- **Footer:** gedrucktes Panorama mit „Nach oben ins Papier auslaufen“, sodass es nahtlos aus `--paper` wächst; Links stehen im freien Himmel

---

## 8. Bewegung

- 150–320 ms, `cubic-bezier(.2, .7, .2, 1)`
- **Druck-Reveal** für Bilder: Erscheinen über eine Kornmaske, nicht über Fade
- **Passerversatz** als Hover-Metapher (Buttons, Karten mit Bild): Versatz wächst, beim Klick decken sich die Farben
- `prefers-reduced-motion`: alles sofort, keine Versatz-Animation

---

## 9. Barrierefreiheit

- Text nie direkt auf gedrucktem Korn unter 18 px; Fließtext immer auf `--paper` oder `--paper-deep`
- Fokus immer sichtbar: 2 px `--ink`, 3 px Abstand, auch bei Druck-CTA
- `--accent` ist Dekoration. Für Icons und große Schrift `--accent-strong`, für Text auf Akzentflächen `--on-accent`
- Fehler immer mit Text + Icon, nie nur farbig

---

## 10. Do & Don't

| Do | Don't |
|---|---|
| Papier der Seite = Papier der Bilder (`%PAPER%`) | Reinweiß `#FFFFFF` als Hintergrund |
| Korn auf großen Flächen | Korn auf Buttons, Feldern, kleinen Karten |
| Passerversatz als Schatten-Signatur, sparsam | Weiche Drop-Shadows |
| Status über Füllung/Outline | Grün-Gelb-Rot-Ampel |
| CSS-Verlauf nur mit Korn | Glatter Verlauf neben gedruckten Bildern |
| Eine Druck-CTA pro Seite | Jeder Button mit Versatz |

---

## 11. Tokens (CSS)

```css
:root {
  --paper: %PAPER%;
  --paper-deep: %PAPER_DEEP%;
  --paper-sunk: %PAPER_SUNK%;
  --ink: %INK%;
  --ink-deep: %INK_DEEP%;
  --on-ink: %ON_INK%;
  --text: %TEXT%;
  --text-muted: %MUTED%;
  --line: %LINE%;
  --accent: %ACCENT%;
  --accent-strong: %ACCENT_STRONG%;
  --on-accent: %ON_ACCENT%;
  --danger: %DANGER%;
  --sky: linear-gradient(180deg, %SKY%);

  --font-display: "Inter Tight", system-ui, sans-serif;
  --font-body: "Inter", system-ui, sans-serif;
  --font-serif: "Newsreader", Georgia, serif;
  --font-mono: "JetBrains Mono", ui-monospace, monospace;

  --r-sm: 6px; --r-md: 14px; --r-lg: 28px; --r-pill: 999px;
  --ease: cubic-bezier(.2, .7, .2, 1);
  --offset: 3px;  /* Passerversatz */
}

.btn { display: inline-flex; align-items: center; gap: 8px; height: 44px; padding: 0 22px;
  border-radius: var(--r-pill); font: 500 15px/1 var(--font-body); border: 1.5px solid var(--ink);
  background: var(--ink); color: var(--on-ink); cursor: pointer;
  transition: background .15s var(--ease), box-shadow .15s var(--ease), transform .15s var(--ease); }
.btn:hover { background: var(--ink-deep); border-color: var(--ink-deep); }
.btn:focus-visible { outline: 2px solid var(--ink); outline-offset: 3px; }
.btn--secondary { background: transparent; color: var(--ink); }
.btn--secondary:hover { background: color-mix(in srgb, var(--ink) 7%, transparent); }
.btn--print { box-shadow: var(--offset) var(--offset) 0 0 var(--accent); }
.btn--print:hover { box-shadow: 5px 5px 0 0 var(--accent); transform: translate(-1px, -1px); }
.btn--print:active { box-shadow: none; transform: translate(2px, 2px); }
.btn:disabled { background: transparent; border-color: var(--line); color: var(--text-muted);
  box-shadow: none; cursor: not-allowed; }

.field { display: grid; gap: 6px; }
.field label { font: 500 13px/1.3 var(--font-body); color: var(--text); }
.field input { height: 44px; padding: 0 12px; border: 0; border-bottom: 1.5px solid var(--text-muted);
  border-radius: var(--r-sm) var(--r-sm) 0 0; background: var(--paper-sunk); color: var(--text);
  font: 400 16px/1 var(--font-body); }
.field input:focus { outline: none; background: var(--paper); border-bottom: 2px solid var(--ink); }
.field[data-error] input { border-bottom-color: var(--danger); }
.field small { font-size: 13px; color: var(--text-muted); }

.tag { display: inline-block; font: 400 11px/1 var(--font-mono); letter-spacing: .08em; text-transform: uppercase;
  padding: 4px 8px; border-radius: var(--r-sm); border: 1px solid var(--ink); color: var(--ink); }
.tag--stamp { background: var(--accent); border-color: transparent; color: var(--on-accent); transform: rotate(-2deg); }
```
"""


# =========================================================================== #
#  Streamlit UI
# =========================================================================== #
DEMO_IMAGE = Path(__file__).resolve().parent / "demobild.jpg"


class DemoUpload:
    """Verhält sich wie eine hochgeladene Datei, liest aber das mitgelieferte Demobild."""

    def __init__(self, path: Path):
        self.name = path.name
        self.file_id = f"demo-{path.stat().st_mtime_ns}"
        self._path = path

    def getvalue(self) -> bytes:
        return self._path.read_bytes()


def load_image(data: bytes, max_side: int) -> np.ndarray:
    img = Image.open(io.BytesIO(data))
    arr = np.array(
        img.convert("RGBA") if img.mode in ("RGBA", "LA", "P") else img.convert("RGB")
    )
    return resize_max(arr, max_side)


def show(target, img, caption=None):
    """Bild in voller Breite: neue Streamlit-API (width="stretch"), Rückfall für ältere Versionen."""
    try:
        target.image(img, caption=caption, width="stretch")
    except Exception:
        target.image(img, caption=caption, use_container_width=True)


def to_png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


SETTINGS_MARKER = "--- MASCHINENLESBAR (nicht ändern) ---"


def settings_to_txt(state: dict, readable: dict) -> str:
    """Lesbare Zusammenfassung + JSON-Block mit allen Reglerwerten."""
    import datetime
    import json

    lines = [
        "ALPENGLOW STUDIO · EINSTELLUNGEN",
        f"Gespeichert: {datetime.datetime.now():%Y-%m-%d %H:%M}",
        "Laden: In der App unter 'Einstellungen laden' diese Datei hochladen.",
        "",
    ]
    for k, v in readable.items():
        lines.append(f"{k}: {v}")
    lines += ["", SETTINGS_MARKER, json.dumps(state, ensure_ascii=False, indent=2), ""]
    return "\n".join(lines)


def settings_from_txt(text: str) -> dict:
    import json

    if SETTINGS_MARKER not in text:
        raise ValueError("Keine Alpenglow-Einstellungsdatei")
    return json.loads(text.split(SETTINGS_MARKER, 1)[1])


def main():
    import streamlit as st

    st.set_page_config(page_title="Alpenglow Studio", layout="wide")
    try:  # geladene Einstellungen überschreiben Standardwerte bewusst
        st.set_option("global.disableWidgetStateDuplicationWarning", True)
    except Exception:
        pass
    st.title("Alpenglow Studio · Ink & Paper")
    st.caption(
        "Berge freistellen, Abendrot dahinter, alles im Siebdruck auf einem Papier. "
        "Mehrere Fotos auf einmal hochladen startet den Serienmodus."
    )

    with st.sidebar:
        # Einstellungen laden: muss vor allen Reglern passieren
        with st.expander("Einstellungen laden", expanded=False):
            loaded = st.file_uploader(
                "TXT mit gespeicherten Einstellungen", type=["txt"], key="settings_file"
            )
            if (
                loaded is not None
                and st.session_state.get("_settings_loaded") != loaded.file_id
            ):
                try:
                    values = settings_from_txt(loaded.getvalue().decode("utf-8"))
                    for k, v in values.items():
                        if k.startswith("w_"):
                            st.session_state[k] = v
                    st.session_state["_settings_loaded"] = loaded.file_id
                    st.rerun()
                except Exception as e:
                    st.error(f"Datei konnte nicht gelesen werden: {e}")
            elif loaded is not None:
                st.success("Einstellungen geladen.")

        mode = st.radio(
            "Drucktechnik",
            MODES,
            key="w_mode",
            help="Irisdruck: der Verlauf liegt als Farbe in der Wanne (ruhig, farbtreu). "
            "Mehrfarbdruck: Rosa und Violett übereinander gerastert (grafischer).",
        )
        preset = st.selectbox("Himmel-Preset", list(PRESETS.keys()), key="w_preset")
        P = PRESETS[preset]

        with st.expander("Himmelsverlauf", expanded=False):
            stops = []
            for i, (pos, col) in enumerate(P["stops"]):
                c1, c2 = st.columns([1, 2])
                c = c1.color_picker(f"Farbe {i + 1}", col, key=f"w_{preset}_c{i}")
                p = c2.slider(
                    f"Position {i + 1}",
                    0.0,
                    1.0,
                    float(pos),
                    0.01,
                    key=f"w_{preset}_p{i}",
                )
                stops.append((p, c))
            glow = st.color_picker(
                "Lichtquelle (Sonne hinter dem Horizont)",
                P["glow"],
                key=f"w_{preset}_g",
            )
            glow_x = st.slider(
                "Position der Lichtquelle",
                0.0,
                1.0,
                float(P["glow_x"]),
                0.01,
                key=f"w_{preset}_gx",
            )
            glow_amt = st.slider(
                "Stärke der Lichtquelle",
                0.0,
                1.0,
                float(P["glow_amt"]),
                0.01,
                key=f"w_{preset}_ga",
            )
            horizon_offset = st.slider(
                "Horizont verschieben",
                -0.5,
                0.5,
                0.0,
                0.01,
                key="w_horizon",
                help="Wo der Verlauf seine satteste Farbe erreicht",
            )

        st.header("Himmel im Druck")
        if mode == "Irisdruck":
            sky_strength = st.slider(
                "Druckstruktur im Himmel",
                0.0,
                1.0,
                0.4,
                0.01,
                key="w_sky_strength",
                help="0 = fast glatt, 1 = deutlich sichtbares Raster mit Papierpunkten",
            )
            ink1 = ink2 = None
        else:
            sky_strength = 0.4
            c1, c2 = st.columns(2)
            ink1 = c1.color_picker("Himmelsfarbe 1", P["ink1"], key=f"w_{preset}_i1")
            ink2 = c2.color_picker("Himmelsfarbe 2", P["ink2"], key=f"w_{preset}_i2")
        sky_grain = st.slider(
            "Korngröße Himmel", 0.4, 2.5, 0.8, 0.05, key="w_sky_grain"
        )
        snow_blush = st.slider(
            "Abendrot auf dem Schnee",
            0.0,
            1.0,
            0.3,
            0.01,
            key="w_snow_blush",
            help="Die Himmelsfarbe legt sich hauchdünn auf beleuchteten Schnee",
        )

        fade_on = st.toggle(
            "Nach oben ins Papier auslaufen",
            value=False,
            key="w_fade_on",
            help="Weniger Farbe zum oberen Rand hin; die oberste Kante ist reines Papier, "
            "damit das Bild nahtlos in den Seitenhintergrund übergeht.",
        )
        if fade_on:
            fade_top = st.slider(
                "Auslauf-Höhe (Anteil des Bildes)",
                0.05,
                1.0,
                0.45,
                0.01,
                key="w_fade_top",
            )
            fade_curve = st.slider(
                "Auslauf-Verlauf",
                0.4,
                3.0,
                1.0,
                0.05,
                key="w_fade_curve",
                help="< 1 = Farbe hält sich länger und fällt spät ab, > 1 = früh und sanft",
            )
            fade_mountains = st.checkbox(
                "Auch Gipfel im Auslauf aufhellen",
                value=False,
                key="w_fade_mt",
                help="Nur nötig, wenn Gipfel bis in den Auslauf ragen",
            )
        else:
            fade_top, fade_curve, fade_mountains = 0.0, 1.0, False

        st.header("Berge im Druck")
        paper_hex = st.color_picker("Papier", "#FBF8EE", key="w_paper")
        mountain_ink = st.color_picker(
            "Bergfarbe", P["mountain_ink"], key=f"w_{preset}_mi"
        )
        p_contrast = st.slider("Kontrast", 0.6, 2.5, 1.15, 0.05, key="w_contrast")
        p_highlight = st.slider(
            "Lichter freistellen (Schnee)", 0.0, 0.4, 0.10, 0.01, key="w_highlight"
        )
        p_shadow = st.slider("Schatten zulaufen", 0.5, 1.0, 0.86, 0.01, key="w_shadow")
        p_detail = st.slider(
            "Detailschärfe (Fels)", 0.0, 2.5, 1.0, 0.05, key="w_detail"
        )
        grain = st.slider("Korngröße Berge", 0.5, 3.0, 1.0, 0.05, key="w_grain")

        reg_on = st.toggle(
            "Passerversatz",
            value=False,
            key="w_reg_on",
            help="Die Druckfarben verrutschen minimal gegeneinander, wie beim echten Siebdruck.",
        )
        registration = (
            st.slider("Stärke des Versatzes", 0.0, 1.0, 0.35, 0.01, key="w_reg")
            if reg_on
            else 0.0
        )

        with st.expander("Freistellung", expanded=False):
            sensitivity = st.slider(
                "Empfindlichkeit",
                0.0,
                1.0,
                0.45,
                0.01,
                key="w_sens",
                help="Höher = Himmel wächst weiter (bei unruhigem Himmel). "
                "Niedriger = vorsichtiger (bei hellem Schnee am Grat).",
            )
            shift = st.slider(
                "Gratkante verschieben (px)",
                -6,
                6,
                0,
                key="w_shift",
                help="Positiv = Berge etwas größer, negativ = kleiner",
            )
            softness = st.slider("Kantenweichheit", 0.3, 3.0, 1.0, 0.1, key="w_soft")
            st.caption(
                "Ein PNG mit transparentem Himmel wird direkt als Maske verwendet."
            )

        st.header("Ausgabe")
        max_side = st.select_slider(
            "Designgröße (px)",
            [1000, 1200, 1400, 1600, 1800, 2000, 2400],
            1800,
            key="w_max_side",
            help="Bestimmt, wie fein das Korn im Verhältnis zum Motiv ist. 1800 px: rund 300 Kornstriche "
            "über die Bildbreite, scharf und trotzdem ruhig. Für größere Ausgaben nicht hochdrehen, "
            "sondern den Vektor-Export nutzen: Er vergrößert genau dieses Korn verlustfrei.",
        )
        vec_on = st.toggle(
            "Vektor-Export (SVG)",
            value=False,
            key="w_vec_on",
            help="Jede Druckfarbe als Vektorpfad: beliebig vergrößerbar, mit Farbauszügen "
            "je Druckfarbe für echten Siebdruck.",
        )
        width_cm = (
            st.number_input(
                "Breite im Druck (cm)",
                0,
                1000,
                50,
                key="w_width_cm",
                help="Wird in die SVG geschrieben. 0 = Pixelmaß der Designgröße.",
            )
            if vec_on
            else 0
        )
        seed = st.number_input(
            "Zufalls-Seed",
            0,
            9999,
            3,
            key="w_seed",
            help="Gleicher Seed = gleiches Korn. Im Serienmodus gilt er für alle Bilder, "
            "damit die Serie einheitlich aussieht.",
        )

        st.header("Design-System")
        st.download_button(
            "DESIGN.md für Web-UI",
            design_md(
                preset,
                stops,
                glow,
                paper_hex,
                mountain_ink,
                ink1 or P["ink1"],
                ink2 or P["ink2"],
            ).encode("utf-8"),
            file_name=f"DESIGN_{''.join(ch if ch.isalnum() else '_' for ch in preset).strip('_')}.md",
            mime="text/markdown",
            key="dl_design",
            help="Farben, Kontraste, Komponenten und CSS-Tokens für Websites, passend zum aktuellen Preset.",
        )

    uploads = st.file_uploader(
        "Bergfoto hochladen (mehrere Dateien = Serienmodus)",
        type=["jpg", "jpeg", "png", "webp", "tif", "tiff"],
        accept_multiple_files=True,
    )
    if not uploads:
        # Ohne eigenes Foto startet die App direkt mit dem Demobild.
        if DEMO_IMAGE.exists():
            uploads = [DemoUpload(DEMO_IMAGE)]
            st.caption(
                "Vorschau mit dem Demobild. Lade oben ein eigenes Bergfoto hoch, am besten mit "
                "klarem Grat und ruhigem Himmel. Mehrere Fotos auf einmal starten den Serienmodus."
            )
        else:
            st.info(
                "Lade ein Bergfoto hoch, am besten mit klarem Grat und ruhigem Himmel. "
                "Für eine Serie mehrere Fotos gleichzeitig auswählen: Alle werden mit denselben "
                "Einstellungen und demselben Korn gedruckt."
            )
            return

    settings = dict(
        mode=mode,
        preset=preset,
        stops=stops,
        glow=glow,
        glow_x=glow_x,
        glow_amt=glow_amt,
        horizon_offset=horizon_offset,
        paper_hex=paper_hex,
        mountain_ink=mountain_ink,
        ink1=ink1,
        ink2=ink2,
        p_contrast=p_contrast,
        p_highlight=p_highlight,
        p_shadow=p_shadow,
        p_detail=p_detail,
        grain=grain,
        sky_strength=sky_strength,
        sky_grain=sky_grain,
        snow_blush=snow_blush,
        fade_top=fade_top,
        fade_curve=fade_curve,
        fade_mountains=fade_mountains,
        registration=registration,
        seed=int(seed),
    )

    state = {
        k: v
        for k, v in st.session_state.items()
        if isinstance(k, str)
        and k.startswith("w_")
        and isinstance(v, (str, int, float, bool))
    }
    readable = {
        "Drucktechnik": mode,
        "Himmel-Preset": preset,
        "Verlauf": " → ".join(f"{c} @ {p:.2f}" for p, c in stops),
        "Lichtquelle": f"{glow}, Position {glow_x:.2f}, Stärke {glow_amt:.2f}",
        "Horizont verschieben": horizon_offset,
        "Himmel": f"Druckstruktur {sky_strength:.2f}, Korn {sky_grain:.2f}, Abendrot auf Schnee {snow_blush:.2f}"
        + (f", Farben {ink1} + {ink2}" if ink1 else ""),
        "Auslauf nach oben": (
            f"Höhe {fade_top:.2f}, Verlauf {fade_curve:.2f}, Gipfel {fade_mountains}"
            if fade_top
            else "aus"
        ),
        "Papier / Bergfarbe": f"{paper_hex} / {mountain_ink}",
        "Berge": f"Kontrast {p_contrast:.2f}, Lichter {p_highlight:.2f}, Schatten {p_shadow:.2f}, "
        f"Detail {p_detail:.2f}, Korn {grain:.2f}",
        "Passerversatz": f"{registration:.2f}" if registration else "aus",
        "Freistellung": f"Empfindlichkeit {sensitivity:.2f}, Kante {shift:+d} px, Weichheit {softness:.1f}",
        "Ausgabe": f"Designgröße {max_side} px, Seed {int(seed)}"
        + (f", Vektor {width_cm} cm breit" if vec_on else ""),
    }
    settings_txt = settings_to_txt(state, readable)

    @st.cache_data(show_spinner=False, max_entries=64)
    def cached_mask(data: bytes, max_side_, sens, sh, soft):
        return compute_mask(load_image(data, max_side_), sens, sh, soft)

    def process(up):
        data = up.getvalue()
        arr = load_image(data, max_side)
        sky_alpha = cached_mask(data, max_side, sensitivity, shift, softness)
        rgb = arr[..., :3].copy()
        if vec_on:
            result, info = render(rgb, sky_alpha, return_layers=True, **settings)
        else:
            result, info = render(rgb, sky_alpha, **settings), None
        return rgb, sky_alpha, result, info

    # ---- Einzelbild --------------------------------------------------------- #
    if len(uploads) == 1:
        up = uploads[0]
        with st.spinner("Drucke …"):
            rgb, sky_alpha, result, info = process(up)
        show(st, result, caption=f"{mode} · {preset}")
        name = up.name.rsplit(".", 1)[0] + "_alpenglow.png"
        c1, c2, _ = st.columns([1, 1, 3])
        c1.download_button(
            "PNG herunterladen",
            to_png(result),
            file_name=name,
            mime="image/png",
            type="primary",
        )
        c2.download_button(
            "Einstellungen als TXT",
            settings_txt.encode("utf-8"),
            file_name=name.replace(".png", "_einstellungen.txt"),
            mime="text/plain",
        )
        if info is not None:
            base = name.replace(".png", "")
            with st.spinner("Wandle in Vektoren um …"):
                svg = layers_to_svg(info, width_cm or None).encode("utf-8")
                pkg = vector_package(info, base, width_cm or None, settings_txt)
            c3, c4, _ = st.columns([1, 1, 3])
            c3.download_button(
                "SVG herunterladen", svg, file_name=f"{base}.svg", mime="image/svg+xml"
            )
            c4.download_button(
                "SVG + Farbauszüge (ZIP)",
                pkg,
                file_name=f"{base}_vektor.zip",
                mime="application/zip",
            )
            st.caption(
                f"Vektor: {len(info['layers'])} Druckfarben"
                + (f", {width_cm} cm breit" if width_cm else "")
                + ". Die Farbauszüge sind schwarz auf transparent, je Druckfarbe eine Datei."
            )
        with st.expander("Original und Maske", expanded=False):
            c1, c2, _ = st.columns([1, 1, 2])
            show(c1, rgb, caption="Original")
            show(
                c2, (sky_alpha * 255).astype(np.uint8), caption="Maske (weiß = Himmel)"
            )
        return

    # ---- Serienmodus --------------------------------------------------------- #
    st.subheader(f"Serie · {len(uploads)} Bilder")
    results = []
    bar = st.progress(0.0, text="Drucke Serie …")
    for i, up in enumerate(uploads):
        rgb, sky_alpha, result, info = process(up)
        results.append((up.name, rgb, sky_alpha, result, info))
        bar.progress(
            (i + 1) / len(uploads), text=f"Drucke Serie … {i + 1}/{len(uploads)}"
        )
    bar.empty()

    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, _, _, result, info in results:
            base = name.rsplit(".", 1)[0] + "_alpenglow"
            z.writestr(base + ".png", to_png(result))
            if info is not None:
                z.writestr(f"vektor/{base}.svg", layers_to_svg(info, width_cm or None))
                for j, (lname, _, _) in enumerate(info["layers"]):
                    safe = "".join(ch if ch.isalnum() else "_" for ch in lname).strip(
                        "_"
                    )
                    z.writestr(
                        f"vektor/{base}_farbauszuege/{j + 1}_{safe}.svg",
                        layers_to_svg(info, width_cm or None, only=lname, black=True),
                    )
        z.writestr("einstellungen.txt", settings_txt)
    c1, c2, _ = st.columns([1, 1, 3])
    c1.download_button(
        "Alle als ZIP herunterladen",
        zbuf.getvalue(),
        file_name="alpenglow_serie.zip",
        mime="application/zip",
        type="primary",
    )
    c2.download_button(
        "Einstellungen als TXT",
        settings_txt.encode("utf-8"),
        file_name="alpenglow_serie_einstellungen.txt",
        mime="text/plain",
    )

    for name, rgb, sky_alpha, result, _ in results:
        show(st, result, caption=name)
        c1, c2, c3, _ = st.columns([1, 1, 1, 3])
        c1.download_button(
            "PNG",
            to_png(result),
            file_name=name.rsplit(".", 1)[0] + "_alpenglow.png",
            mime="image/png",
            key=f"dl_{name}",
        )
        with c2.popover("Original"):
            show(st, rgb)
        with c3.popover("Maske"):
            show(st, (sky_alpha * 255).astype(np.uint8))
        st.divider()


if __name__ == "__main__":
    main()
