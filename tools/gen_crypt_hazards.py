import numpy as np, math, sys, json, os
from PIL import Image, ImageDraw, ImageFilter
OUT = sys.argv[1] if len(sys.argv) > 1 else "out"
os.makedirs(OUT, exist_ok=True)
SS = 4
R = np.random.default_rng

class Cv:
    def __init__(s, w, h):
        s.w, s.h = w, h; s.W, s.H = w * SS, h * SS
        s.rgb = np.zeros((s.H, s.W, 3), np.float32); s.a = np.zeros((s.H, s.W), np.float32)
        Y, X = np.mgrid[0:s.H, 0:s.W].astype(np.float32)
        s.X, s.Y = (X + .5) / SS, (Y + .5) / SS          # output-px coordinates
    def over(s, col, a):
        a = np.clip(a, 0, 1); col = np.asarray(col, np.float32)
        if col.ndim == 1: col = col[None, None]
        s.rgb = col * a[..., None] + s.rgb * (1 - a[..., None]); s.a = a + s.a * (1 - a)
    def add(s, col, a, k=.8):
        a = np.clip(a, 0, 1); col = np.asarray(col, np.float32)
        if col.ndim == 1: col = col[None, None]
        s.rgb = s.rgb + col * a[..., None]; s.a = np.clip(s.a + a * k, 0, 1)
        s.rgb = np.minimum(s.rgb, 255 * s.a[..., None] + 1e-3)
    def mask(s, fn, blur=0):
        im = Image.new('L', (s.W, s.H), 0); d = ImageDraw.Draw(im)
        fn(d, lambda *p: [v * SS for v in p])
        if blur: im = im.filter(ImageFilter.GaussianBlur(blur * SS))
        return np.asarray(im, np.float32) / 255
    def image(s):
        a = np.clip(s.a, 0, 1)
        pm = [np.clip(s.rgb[..., c], 0, 255).astype(np.float32) for c in range(3)] + [(a * 255).astype(np.float32)]
        ch = [np.asarray(Image.fromarray(x, 'F').resize((s.w, s.h), Image.LANCZOS)) for x in pm]
        al = np.clip(ch[3], 0, 255)
        arr = np.dstack([np.where(al > .5, c * 255 / np.maximum(al, 1e-3), 0) for c in ch[:3]] + [al])
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), 'RGBA')

def blurA(a, r):
    return np.asarray(Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(r * SS)), np.float32) / 255

_g = {}
def vn(u, v, f, seed):
    k = (f, seed)
    if k not in _g: _g[k] = R(seed).random((f + 2, f + 2)).astype(np.float32)
    G = _g[k]; x = np.mod(u * f, f); y = np.mod(v * f, f)
    x0 = np.floor(x).astype(int); y0 = np.floor(y).astype(int); fx = x - x0; fy = y - y0
    fx = fx * fx * (3 - 2 * fx); fy = fy * fy * (3 - 2 * fy); x1 = (x0 + 1) % f; y1 = (y0 + 1) % f
    return (G[y0, x0] * (1 - fx) + G[y0, x1] * fx) * (1 - fy) + (G[y1, x0] * (1 - fx) + G[y1, x1] * fx) * fy
def fbm(u, v, f, seed, o=4):
    s, a, t = 0, 1, 0
    for i in range(o): s = s + a * vn(u, v, f * 2 ** i, seed + i); t += a; a *= .5
    return s / t
def mix(a, b, t):
    t = np.clip(t, 0, 1)[..., None]; return np.asarray(a, np.float32) * (1 - t) + np.asarray(b, np.float32) * t
def ease(q, p=2.2): return 1 - (1 - q) ** p
def gs(x, w): return np.exp(-(x / w) ** 2)

def mat(c, m, dark, light, bev=3, spec=.6, nz=None, rough=.25, lit=(-.55, -.83)):
    h = blurA(m, bev); gy, gx = np.gradient(h * SS * bev)
    nl = np.clip(-(gx * lit[0] + gy * lit[1]), -1, 1)
    t = .45 + .55 * nl + (0 if nz is None else (nz - .5) * rough * 2)
    col = mix(dark, light, t)
    sp = np.clip(nl - .55, 0, 1) * 2.2 * spec
    col = col + sp[..., None] * 255 * .6
    c.over(np.clip(col, 0, 255), m)
def glow(c, m, col, r, k=1.):
    c.add(col, blurA(m, r) * k)

IC = 192
def poly(pts): return lambda d, S: d.polygon(S(*[v for p in pts for v in p]), fill=255)
def lineM(pts, w): return lambda d, S: d.line(S(*[v for p in pts for v in p]), fill=255, width=int(w * SS), joint='curve')
def ell(x0, y0, x1, y1): return lambda d, S: d.ellipse(S(x0, y0, x1, y1), fill=255)
def rot(pts, cx, cy, a):
    ca, sa = math.cos(a), math.sin(a)
def save_sheet(frames, name, q=70, rows=1):
    w, h = frames[0].size; n = len(frames) // rows
    sh = Image.new('RGBA', (w * n, h * rows))
    for i, f in enumerate(frames): sh.paste(f, ((i % n) * w, (i // n) * h))
    sh.save(f'{OUT}/{name}.png'); sh.save(f'{OUT}/{name}.webp', 'WEBP', quality=q, alpha_quality=70, method=6)
    return sh
def hx(s): return np.array([int(s[i:i + 2], 16) for i in (1, 3, 5)], np.float32)
TAU = math.pi * 2
WH = np.array([255, 255, 255], np.float32)
def rrect(x0, y0, x1, y1, r): return lambda d, S: d.rounded_rectangle(S(x0, y0, x1, y1), radius=int(r * SS), fill=255)
def floor_pad(c, cx, cy, rx, ry, seed, col):
    m = c.mask(ell(cx - rx, cy - ry, cx + rx, cy + ry), blur=2)
    nz = fbm(c.X / 70, c.Y / 70, 4, seed)
    e = np.clip(1 - ((c.X - cx) / rx) ** 2 - ((c.Y - cy) / ry) ** 2, 0, 1)
    c.over(mix(hx(col) * .55, hx(col) * 1.4, nz), m * np.clip(e * 2.5, 0, 1) * .85)

SPK = [(i, j) for j in range(3) for i in range(3)]
def hole_xy(i, j): return 64 + (i - 1) * 18.7 + (j == 1) * 4.5 - 1.5, 92 + (j - 1) * 13.5
def tr_spike(state, fi):
    c = Cv(128, 128); cx, cy = 64, 92
    floor_pad(c, cx, cy + 2, 44, 30, 101, '#1c1720')
    slab = c.mask(rrect(cx - 31, cy - 23, cx + 31, cy + 23, 5))
    nz = fbm(c.X / 46, c.Y / 46, 4, 102)
    mat(c, slab, hx('#151118'), hx('#6a5c68'), bev=2.2, spec=.5, nz=nz, rough=.6)
    rust = slab * np.clip(fbm(c.X / 60, c.Y / 22, 4, 103) * 2 - 1.0, 0, 1)
    c.over(hx('#6a2e18'), rust * .55)
    for x, y in [(cx - 27, cy - 19), (cx + 27, cy - 19), (cx - 27, cy + 19), (cx + 27, cy + 19)]:
        rv = c.mask(ell(x - 1.6, y - 1.6, x + 1.6, y + 1.6)); mat(c, rv, hx('#2a2228'), hx('#b8a8a0'), bev=.8, spec=1)
    holes = np.zeros_like(c.a)
    for i, j in SPK:
        x, y = hole_xy(i, j); holes = np.maximum(holes, c.mask(ell(x - 4.2, y - 3, x + 4.2, y + 3)))
    c.over(hx('#050307'), holes)
    if state == 'warn':
        k = .5 + .5 * math.cos(fi / 4 * TAU)
        c.add(hx('#ff3d55'), holes * (.6 + .4 * k), .8)
        glow(c, holes, hx('#ff2a40'), 3.5, .55 + .45 * k)
    if state == 'on':
        up = [.55, 1.08, 1., 1., 1., 1., .96, .7][fi]
        glow(c, holes, hx('#ff6a3a'), 3, .25 if fi < 2 else .1)
        for i, j in SPK:                                   # back row first
            x, y = hole_xy(i, j); h = (15 + j * 1.5 + ((i * 7 + j * 3) % 3)) * up
            w = 4.4
            sp = c.mask(poly([(x - w, y + 1), (x - w * .55, y - h * .55), (x, y - h), (x + w * .55, y - h * .55), (x + w, y + 1)]))
            sh = c.mask(poly([(x, y + 1), (x + w + 5, y + 2.5), (x + w, y + 1)]), blur=1.2)
            c.over(hx('#000000'), sh * .35)
            nzs = fbm(c.X / 24, c.Y / 24, 3, 110 + i + j * 3)
            mat(c, sp, hx('#1a171c'), hx('#c9c6cc'), bev=1.1, spec=1.2, nz=nzs, rough=.5)
            tip = sp * gs(c.Y - (y - h), 4.5)
            c.over(hx('#5a0e12'), tip * .55)
            rs = sp * np.clip(gs(c.Y - (y - 1), 6) * 1.2 * nzs, 0, 1)
            c.over(hx('#7a3a1a'), rs * .6)
            if fi in (1, 2):
                c.add(WH, gs(np.hypot(c.X - x + 1, c.Y - (y - h + 3)), 1.1) * (.55 if fi == 1 else .25), .6)
        if fi in (0, 1):                                   # dust kicked out of the holes
            rg = R(120 + fi)
            for _ in range(16):
                i, j = SPK[rg.integers(0, 9)]; x, y = hole_xy(i, j)
                a = rg.uniform(0, TAU); d0 = rg.uniform(3, 9) * (1 + fi)
                r = rg.uniform(.8, 1.8); px, py = x + math.cos(a) * d0, y + math.sin(a) * d0 * .6 - fi * 2
                c.over(hx('#8a7a70'), c.mask(ell(px - r, py - r, px + r, py + r)) * (.7 - fi * .25))
    return c.image()

def flame(c, gx, gy, H, W, q, seed, k=1.):
    u = (c.X - gx) / W; v = (gy - c.Y) / H                  # v 0 at base, 1 at top
    vv = np.clip(v, 0, 1.3)
    n1 = fbm(c.X / 70, c.Y / 60 + q * 2, 4, seed)            # integer offsets loop
    n2 = fbm(c.X / 34, c.Y / 26 + q * 3, 3, seed + 7)
    wob = (n1 - .5) * 1.1 * vv + np.sin(vv * 5 - q * TAU) * .18 * vv
    width = (1 - vv ** 1.3) * 1.05
    f = np.clip((width - np.abs(u - wob)) * 2.2, 0, 1) * (v > -.06)
    f = f * np.clip((n2 - .32 + (1 - vv) * .55) * 2.6, 0, 1)
    f = blurA(f, .8) * k
    core = np.clip((.55 - np.abs(u - wob * .6) / np.maximum(.05, 1 - vv * .9)) * 2.5, 0, 1) * np.clip(1 - vv * 1.4, 0, 1) * f
    glow(c, f, hx('#ff4a10'), 9, .45 * k)
    c.over(mix(hx('#5a0e04'), hx('#e0420c'), np.clip(f * 1.2 + (1 - vv) * .3, 0, 1)), np.clip(f * 1.3, 0, 1) * .92)
    c.over(mix(hx('#ff7a1a'), hx('#ffc04a'), core), np.clip(f * 1.6 - .5, 0, 1) * (.55 + .45 * (1 - vv)))
    c.add(hx('#fff0c0'), core * .8, .8)
    return f

def tr_fire(state, fi):
    c = Cv(128, 160); gx, gy = 64, 124
    floor_pad(c, gx, gy + 2, 48, 24, 201, '#1e171a')
    ring_m = c.mask(ell(gx - 28, gy - 15, gx + 28, gy + 15)); pit = c.mask(ell(gx - 21, gy - 10.5, gx + 21, gy + 10.5), blur=.5)
    nz = fbm(c.X / 40, c.Y / 40, 4, 202)
    mat(c, np.clip(ring_m - pit, 0, 1), hx('#120d10'), hx('#7a6a6a'), bev=2.2, spec=.5, nz=nz, rough=.7)
    soot = np.clip(ring_m - pit, 0, 1) * gs(np.hypot((c.X - gx) / 26, (c.Y - gy) / 13) - .8, .25)
    c.over(hx('#050304'), soot * .5)
    hot = {'off': .12, 'warn': .55 + .35 * math.cos(fi / 4 * TAU), 'on': 1.}[state]
    emb = fbm(c.X / 30 + fi * .07, c.Y / 22, 4, 203)
    c.over(mix(hx('#0a0405'), hx('#5a1206'), emb), pit)
    c.add(mix(hx('#ff3a0a'), hx('#ffc04a'), emb ** 2), pit * np.clip(emb * 1.8 - .6, 0, 1) * hot * 1.2, .8)
    if hot > .3: glow(c, pit, hx('#ff6a1a'), 6, hot * .5)
    bars = np.zeros_like(c.a)
    for k in range(-2, 3):
        x = gx + k * 7.5; hh = 10.5 * math.sqrt(max(0, 1 - (k * 7.5 / 21) ** 2))
        bars = np.maximum(bars, c.mask(lineM([(x, gy - hh), (x, gy + hh)], 2.4)))
    bars = np.maximum(bars, c.mask(lambda d, S: d.ellipse(S(gx - 21, gy - 10.5, gx + 21, gy + 10.5), outline=255, width=int(2.4 * SS))))
    mat(c, bars, hx('#100b0c'), hx('#8a7e7a'), bev=.8, spec=.8)
    if hot > .3: c.add(hx('#ff7a2a'), bars * np.clip(gs(c.Y - gy, 9), 0, 1) * hot * .35, .3)
    if state == 'warn':
        rg = R(220 + fi)
        for _ in range(7):
            x = gx + rg.uniform(-16, 16); y = gy - rg.uniform(2, 26); r = rg.uniform(.7, 1.4)
            c.add(hx('#ffb04a'), c.mask(ell(x - r, y - r, x + r, y + r)), .9)
    if state == 'on':
        q = fi / 8; burst = [1.12, 1.08, 1., 1., 1., 1., .95, .8][fi]
        f = flame(c, gx, gy - 2, 104 * burst, 20, q, 230)
        sm = fbm(c.X / 10, c.Y / 10 + q * 2, 4, 240) * gs((c.Y - (gy - 108 * burst)) / 18, 1) * gs((c.X - gx) / 26, 1)
        c.over(hx('#2a2226'), np.clip(sm * 1.4 - .3, 0, 1) * .55)
        rg = R(250 + fi)
        for _ in range(14):
            x = gx + rg.uniform(-26, 26); y = gy - rg.uniform(20, 120); r = rg.uniform(.6, 1.3)
            c.add(hx('#ffd08a'), c.mask(ell(x - r, y - r, x + r, y + r)), .9)
    return c.image()

def bone_shape(x0, y0, x1, y1, w):
    k = w * 1.05
    return lambda d, S: (d.line(S(x0, y0, x1, y1), fill=255, width=int(w * SS)),
                         d.ellipse(S(x0 - k, y0 - k * .9 - w * .35, x0 + k * .2, y0 + k * .2 - w * .35), fill=255),
                         d.ellipse(S(x0 - k, y0 - k * .2 + w * .35, x0 + k * .2, y0 + k * .9 + w * .35), fill=255),
                         d.ellipse(S(x1 - k * .2, y1 - k * .9 - w * .35, x1 + k, y1 + k * .2 - w * .35), fill=255),
                         d.ellipse(S(x1 - k * .2, y1 - k * .2 + w * .35, x1 + k, y1 + k * .9 + w * .35), fill=255))
def tr_bog(fi):
    c = Cv(144, 112); cx, cy, rx, ry = 72, 56, 62, 43
    ph = fi / 8 * TAU
    e = np.hypot((c.X - cx) / rx, (c.Y - cy) / ry)
    edge = fbm(c.X / 70, c.Y / 70, 3, 301) * .24
    m = np.clip((1 - e + edge - .08) * 6, 0, 1)
    w1 = fbm(c.X / 110 + .12 * math.cos(ph), c.Y / 80 + .12 * math.sin(ph), 4, 302)
    w2 = fbm(c.X / 60 - .1 * math.cos(ph + 1), c.Y / 42 + .1 * math.sin(ph + 1), 4, 303)
    c.over(mix(hx('#050a03'), hx('#1e3a0c'), w1 * 1.4 - .3), m * .94)
    scum = m * np.clip(w2 * 2.2 - 1.15, 0, 1)
    c.over(mix(hx('#4a6a14'), hx('#8aaa2a'), w1), scum * .55)
    lip = np.clip(m - np.clip((1 - e + edge - .2) * 9, 0, 1), 0, 1)
    c.over(hx('#2a2414'), lip * .7)
    glow(c, m, hx('#7ad42a'), 4, .1)
    bob = math.sin(ph) * .8
    sx, sy = cx - 18, cy + 4 + bob
    sk = c.mask(ell(sx - 7, sy - 7, sx + 7, sy + 5)); jaw = c.mask(rrect(sx - 4.5, sy + 2, sx + 4.5, sy + 7, 2))
    skm = np.maximum(sk, jaw) * np.clip((sy + 4.5 - c.Y) * .8 + 1, 0, 1)      # lower half sunk
    mat(c, skm, hx('#5a5038'), hx('#e8dfc4'), bev=1.6, spec=.5, nz=fbm(c.X / 20, c.Y / 20, 3, 304), rough=.4)
    for ex in (-2.8, 2.8):
        c.over(hx('#0a0806'), c.mask(ell(sx + ex - 2, sy - 2.5, sx + ex + 2, sy + 1)) * .95)
    c.add(hx('#9aff4a'), c.mask(ell(sx - 4.4, sy - 1.6, sx - 1.6, sy + .2)) * (.4 + .3 * math.cos(ph)), .7)
    c.add(hx('#9aff4a'), c.mask(ell(sx + 1.6, sy - 1.6, sx + 4.4, sy + .2)) * (.4 + .3 * math.cos(ph)), .7)
    for (x0, y0, x1, y1, s) in [(cx + 8, cy - 14, cx + 26, cy - 8, .4), (cx + 14, cy + 14, cx + 30, cy + 20, 1.3)]:
        b = c.mask(bone_shape(x0, y0 + math.sin(ph + s) * .7, x1, y1 + math.sin(ph + s) * .7, 2.4))
        mat(c, b * .95, hx('#5a5038'), hx('#e0d6b8'), bev=.9, spec=.4)
        c.over(hx('#3a5a14'), b * gs(c.Y - (y1 + 2), 2.2) * .6)
    for i, (bx, by) in enumerate([(-.42, -.3), (-.02, -.05), (.5, .02), (-.1, .42), (.25, -.45)]):
        q = ((fi / 8) * 2 + i * .37) % 1
        x, y = cx + bx * rx, cy + by * ry
        if q < .75:
            r = 1.5 + q * 4.5
            bm = c.mask(ell(x - r, y - r * .8, x + r, y + r * .5))
            mat(c, bm * .85, hx('#2a4a0e'), hx('#b8e85a'), bev=1, spec=1.1)
        else:
            rr = (q - .75) * 4
            ring_ = gs(np.hypot((c.X - x) / 8, (c.Y - y) / 5) - rr, .12) * (1 - rr)
            c.add(hx('#b8e85a'), ring_ * m * .8, .6)
    mist = fbm(c.X / 80 + math.cos(ph) * .1, c.Y / 50 + math.sin(ph) * .1, 4, 310) * gs(e - .55, .5)
    c.add(hx('#9ad44a'), np.clip(mist * 1.6 - .75, 0, 1) * .55, .35)
    return c.image()

def eb_fire(fi):
    c = Cv(64, 64); cx = cy = 32; ph = fi / 6 * TAU
    d = np.hypot(c.X - cx, c.Y - cy); an = np.arctan2(c.Y - cy, c.X - cx)
    n = fbm(np.cos(an) * .3 + 3, np.sin(an) * .3 + d / 40 - fi / 6, 4, 401)
    rad = 9 + (n - .5) * 9 + 3 * (np.sin(an * 5 + ph) * .5 + .5) * .5
    body = np.clip((rad - d) * .9, 0, 1)
    c.add(hx('#ff6a1a'), gs(d, 18) * .5, .5)
    c.over(mix(hx('#b02a08'), hx('#ff8a3a'), np.clip(1.3 - d / 12, 0, 1)), body)
    c.add(hx('#ffd27a'), np.clip((7.5 - d) * .4, 0, 1) * (.7 + .3 * n), .8)
    c.add(hx('#fffbe8'), np.clip((4.2 - d) * .6, 0, 1), .9)
    return c.image()
def eb_soul(colhex, fi, skull):
    c = Cv(64, 64); cx = cy = 32; col = hx(colhex); ph = fi / 6 * TAU
    d = np.hypot(c.X - cx, c.Y - cy); an = np.arctan2(c.Y - cy, c.X - cx)
    c.add(col, gs(d, 19) * .5, .55)
    wisp = np.clip(np.sin(an * 2 + d * .32 - ph) * .5 + .5 - .45, 0, 1) * gs(d - 12, 5) * 2.2
    c.add(col * 1.1, wisp, .6)
    core = np.clip((9.4 - d) * 1.4, 0, 1)
    inner = fbm(np.cos(an) * .4 + math.cos(ph) * .12, np.sin(an) * .4 + d / 16 + math.sin(ph) * .12, 4, 410)
    c.over(mix(col * .35, mix(col, WH, .55), np.clip(1.15 - d / 10 + (inner - .5) * .6, 0, 1)), core)
    c.add(mix(col, WH, .6), gs(d - 8.4, 1.2), .9)
    if skull:
        dk = col * .18
        for ex in (-3, 3):
            c.over(dk, c.mask(ell(cx + ex - 2.2, cy - 3.2, cx + ex + 2.2, cy + .8)) * .85)
        c.over(dk, c.mask(poly([(cx - 1, cy + 3), (cx + 1, cy + 3), (cx, cy + 1)])) * .8)
        for k in range(-2, 3):
            c.over(dk, c.mask(rrect(cx + k * 1.6 - .5, cy + 4.6, cx + k * 1.6 + .5, cy + 6.6, .3)) * .7)
    else:
        c.add(WH, gs(np.hypot(c.X - cx + 2.5, c.Y - cy + 2.5), 2.5) * .8, .9)
    return c.image()
def eb_bone():
    c = Cv(48, 24)
    b = c.mask(bone_shape(10, 12, 38, 12, 4.4))
    glow(c, b, hx('#e3dccb'), 2.5, .35)
    mat(c, b, hx('#6a5e48'), hx('#fbf4e2'), bev=1.2, spec=.7, nz=fbm(c.X / 16, c.Y / 16, 3, 420), rough=.35)
    c.over(hx('#4a3e2c'), c.mask(lineM([(18, 11.5), (24, 13), (29, 11.8)], .7)) * .5)
    return c.image()

if __name__ == '__main__':
    import time; t0 = time.time()
    fr = [tr_spike('off', 0)] + [tr_spike('warn', i) for i in range(4)] + [tr_spike('on', i) for i in range(8)]
    save_sheet(fr, 'tr_cr_spike', 72)
    fr = [tr_fire('off', 0)] + [tr_fire('warn', i) for i in range(4)] + [tr_fire('on', i) for i in range(8)]
    save_sheet(fr, 'tr_cr_fire', 72)
    save_sheet([tr_bog(i) for i in range(8)], 'tr_cr_bog', 72)
    save_sheet([eb_fire(i) for i in range(6)] + [eb_soul('#9b6bff', i, True) for i in range(6)] + [eb_soul('#5fd4c4', i, False) for i in range(6)], 'eb_cr_orb', 75, rows=3)
    eb_bone().save(f'{OUT}/eb_cr_bone.png'); eb_bone().save(f'{OUT}/eb_cr_bone.webp', 'WEBP', quality=80, alpha_quality=80, method=6)
    print('done', round(time.time() - t0, 1))
