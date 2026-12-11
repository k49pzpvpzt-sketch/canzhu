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

def tentacle(c, x0, y0, ang, L, w0, sway, seed, lit=1., curl=1.):
    """tapered tentacle from (x0,y0) going ang (rad, -pi/2 = up), length L, base width w0; tip curls."""
    rg = R(seed); n = 36; pts = []
    k1 = rg.uniform(-1, 1); x, y = x0, y0; a = ang
    for i in range(n + 1):
        s = i / n; pts.append((x, y, a))
        a = ang + sway * math.sin(s * 2.4 + k1) * s + curl * 2.6 * s ** 2.6
        x += math.cos(a) * L / n; y += math.sin(a) * L / n
    L_, Rr = [], []
    for i, (x, y, a) in enumerate(pts):
        s = i / n; w = w0 * (1 - s) ** .7 + .6
        nx, ny = -math.sin(a), math.cos(a)
        L_.append((x + nx * w, y + ny * w)); Rr.append((x - nx * w, y - ny * w))
    m = c.mask(poly(L_ + Rr[::-1]))
    nz = fbm(c.X / 7, c.Y / 7, 4, seed)
    sh = c.mask(ell(x0 - w0 * 1.6, y0 - w0 * .5, x0 + w0 * 1.6, y0 + w0 * .6), blur=2); c.over(hx('#000000'), sh * .6)
    mat(c, m, hx('#03080a'), hx('#4c8c80') * lit, bev=max(2.4, w0 * .55), spec=1.2, nz=nz, rough=.14)
    hl = c.mask(lineM([(x + math.cos(a + 1.57) * -(w0 * (1 - i / n) ** .7) * .35, y + math.sin(a + 1.57) * -(w0 * (1 - i / n) ** .7) * .35)
                       for i, (x, y, a) in enumerate(pts[:int(n * .85)])], max(1., w0 * .22)), blur=.8)
    c.add(hx('#c8fff0'), hl * m * .45, .3)
    su = np.zeros_like(m); hole = np.zeros_like(m)
    for i in range(2, int(n * .8), 2):
        x, y, a = pts[i]; s = i / n; w = w0 * (1 - s) ** .7 + .6
        nx, ny = -math.sin(a), math.cos(a); r = max(.6, w * .26)
        cx, cy = x - nx * w * (.62 if curl > 0 else -.62), y - ny * w * (.62 if curl > 0 else -.62)
        if curl < 0: cx, cy = x + nx * w * .62, y + ny * w * .62
        su = np.maximum(su, c.mask(ell(cx - r, cy - r, cx + r, cy + r)))
        hole = np.maximum(hole, c.mask(ell(cx - r * .45, cy - r * .45, cx + r * .45, cy + r * .45)))
    c.over(hx('#9c8494'), su * m * .75); c.over(hx('#2a1a24'), hole * m * .7)
    return pts

def rune_strokes(d, S, cx, cy, sz, seed, w):
    rg = R(seed)
    for _ in range(3):
        p = [(cx + rg.uniform(-1, 1) * sz, cy + rg.uniform(-1, 1) * sz) for _ in range(rg.integers(2, 4))]
        d.line(S(*[v for q in p for v in q]), fill=255, width=max(1, int(w * SS)), joint='curve')
    if rg.random() < .5:
        r = sz * .35; d.ellipse(S(cx - r, cy - r, cx + r, cy + r), outline=255, width=max(1, int(w * SS)))

def stone_pad(c, cx, cy, rx, ry, seed, col='#1a2422'):
    m = c.mask(ell(cx - rx, cy - ry, cx + rx, cy + ry), blur=1.5)
    nz = fbm(c.X / 14, c.Y / 14, 4, seed)
    e = np.clip(1 - ((c.X - cx) / rx) ** 2 - ((c.Y - cy) / ry) ** 2, 0, 1)
    c.over(mix(hx(col) * .6, hx(col) * 1.5, nz) , m * np.clip(e * 3, 0, 1) * .9)

def tr_tent(state, fi):
    c = Cv(128, 128); gx, gy = 64, 92
    stone_pad(c, gx, gy, 40, 21, 3)
    crack = [(gx - 30, gy + 2), (gx - 16, gy - 4), (gx - 6, gy + 1), (gx + 4, gy - 6), (gx + 15, gy - 1), (gx + 29, gy - 4),
             (gx + 17, gy + 4), (gx + 5, gy + 2), (gx - 5, gy + 7), (gx - 17, gy + 3)]
    cm = c.mask(poly(crack))
    rm = c.mask(lambda d, S: [rune_strokes(d, S, gx + math.cos(a) * 34, gy + math.sin(a) * 17, 3.4, 40 + i, .9)
                              for i, a in enumerate(np.linspace(0, TAU, 7)[:-1] + .3)])
    if state == 'off':
        c.over(hx('#020807'), cm); c.over(hx('#2f4a44'), rm * .55)
    elif state == 'warn':
        p = .5 + .5 * math.cos(fi / 4 * TAU)
        c.over(hx('#200008'), cm)
        glow(c, cm, hx('#ff3d6a'), 5, .55 + .45 * p)
        c.over(hx('#ff6a8a'), cm * gs(c.Y - gy, 3) * (.5 + .5 * p))
        c.over(hx('#ff4a6a'), rm * (.55 + .45 * p)); glow(c, rm, hx('#ff3d6a'), 2.5, .6 * p)
        for j, ox in enumerate((-14, 3, 16)):  # tips poking
            h = 4 + 3 * math.sin(fi / 4 * TAU + j * 2)
            tentacle(c, gx + ox, gy + 1, -math.pi / 2 + .2 * math.sin(j * 3), h, 3, .2, 90 + j)
    else:  # on: 8 frames, 0-2 erupt, then sway
        q = fi / 7; grow = ease(min(1, fi / 2.2), 2.5)
        c.over(hx('#050f0d'), cm); glow(c, cm, hx('#3ad8b0'), 6, .25)
        if fi < 3:
            rg = R(7 + fi)
            for _ in range(18):
                a = rg.uniform(math.pi * 1.05, math.pi * 1.95); d0 = (fi + 1) * rg.uniform(6, 12)
                x, y = gx + math.cos(a) * d0 * 1.4, gy + math.sin(a) * d0 * .9; r = rg.uniform(1, 2.4)
                c.over(hx('#1a3a34'), c.mask(ell(x - r, y - r, x + r, y + r)) * (1 - fi / 3))
        spec = [(-16, -2.05, 48, 7.5, -.9), (16, -1.1, 46, 7, .9), (-3, -1.72, 68, 9.5, .8)]
        for k, (ox, ang, L, w, cu) in enumerate(spec):
            sw = .45 * math.sin(q * TAU + k * 2.1)
            tentacle(c, gx + ox, gy + 1, ang + sw * .25, L * grow, w, sw, 200 + k, curl=cu * (.4 + .6 * grow))
        lip = c.mask(lineM(crack[5:] + crack[:1], 2.2)); c.over(hx('#0c1614'), lip * .9)
    return c.image()

def tr_vent(state, fi):
    c = Cv(128, 160); gx, gy = 64, 124
    stone_pad(c, gx, gy, 46, 22, 11, '#16201f')
    rim = c.mask(ell(gx - 27, gy - 14, gx + 27, gy + 14)); hole = c.mask(ell(gx - 19, gy - 9, gx + 19, gy + 9), blur=.6)
    nz = fbm(c.X / 6, c.Y / 6, 4, 12)
    mat(c, np.clip(rim - hole, 0, 1), hx('#0b1110'), hx('#8a9e96'), bev=2.5, spec=.8, nz=nz, rough=.5)
    ph = fi / (4 if state == 'warn' else 8) * TAU
    w = fbm(c.X / 10 + .3 * math.cos(ph), c.Y / 6 + .3 * math.sin(ph), 4, 13)
    hot = {'off': 0., 'warn': .55 + .3 * math.cos(ph), 'on': 1.}[state]
    water = mix(hx('#03161a'), hx('#0e5a66'), w * .6 + hot * .4)
    c.over(water, hole)
    if hot > 0:
        c.add(hx('#7ff0ff'), hole * gs(np.hypot((c.X - gx) / 19, (c.Y - gy) / 9), .7) * hot * .7)
        glow(c, hole, hx('#3ad8ff'), 7, hot * .6)
    rg = R(30 + (0 if state == 'off' else fi))
    nb = {'off': 2, 'warn': 6, 'on': 9}[state]
    for _ in range(nb):
        a = rg.uniform(0, TAU); d0 = rg.uniform(0, .75); x, y = gx + math.cos(a) * 17 * d0, gy + math.sin(a) * 8 * d0
        r = rg.uniform(1.2, 2.6) * (1 if state != 'off' else .8)
        bm = c.mask(ell(x - r, y - r, x + r, y + r)) - c.mask(ell(x - r + .7, y - r + .7, x + r - .4, y + r - .4))
        c.over(hx('#bff8ff') if hot else hx('#3a6a6a'), np.clip(bm, 0, 1) * .9)
    if state == 'on':
        q = fi / 8
        col = np.zeros_like(c.a)
        for i in range(26):
            s = ((i / 26) + q) % 1; h = s * 96
            x = gx + math.sin(i * 2.3 + s * 5) * (5 + s * 10); y = gy - 4 - h
            r = (7.5 - s * 3.5) * (1 + .3 * math.sin(i * 1.7))
            col = np.maximum(col, c.mask(ell(x - r, y - r * 1.1, x + r, y + r * 1.1)) * (1 - s) ** .6)
        stem = c.mask(poly([(gx - 11, gy - 2), (gx + 11, gy - 2), (gx + 6, gy - 60), (gx - 6, gy - 60)]), blur=3)
        col = np.maximum(col, stem * gs(c.Y - (gy - 2), 55) * .8)
        steam = blurA(col, 6) * fbm(c.X / 12, c.Y / 12 + q * 2, 4, 15) * 1.6
        c.over(hx('#cfe8ea'), np.clip(steam, 0, 1) * .45)
        glow(c, col, hx('#3ad8ff'), 6, .7)
        c.over(mix(hx('#4fd8f0'), hx('#ffffff'), col ** 2), col * .6)
        c.over(hx('#ffffff'), np.clip(col - .75, 0, 1) * 3)
        rg = R(50 + fi)
        for _ in range(10):
            a = rg.uniform(-math.pi * .9, -math.pi * .1); d0 = rg.uniform(30, 60)
            x, y = gx + math.cos(a) * d0 * .6, gy - 50 + math.sin(a) * d0 * .4 + (fi % 4) * 6; r = rg.uniform(1, 2)
            c.over(hx('#bff8ff'), c.mask(ell(x - r, y - r, x + r, y + r)) * .9)
    return c.image()

def tr_tide(fi):
    c = Cv(144, 112); cx, cy, rx, ry = 72, 56, 62, 43
    ph = fi / 8 * TAU
    e = np.hypot((c.X - cx) / rx, (c.Y - cy) / ry)
    edge = fbm(c.X / 18, c.Y / 18, 3, 21) * .22
    m = np.clip((1 - e + edge - .08) * 6, 0, 1)
    w1 = fbm(c.X / 26 + .25 * math.cos(ph), c.Y / 18 + .25 * math.sin(ph), 4, 22)
    w2 = fbm(c.X / 13 - .3 * math.cos(ph + 1), c.Y / 9 + .3 * math.sin(ph + 1), 4, 23)
    base = mix(hx('#010607'), hx('#08262a'), w1 * 1.2 - .2)
    c.over(base, m * .92)
    hi = gs(np.hypot((c.X - cx + rx * .25) / (rx * .55), (c.Y - cy + ry * .45) / (ry * .3)), .8) * m
    c.add(mix(hx('#2a6a70'), hx('#4a3a7a'), w2), hi * (.25 + .1 * w2))
    for i, (px, py) in enumerate([(-.35, -.2), (.3, .1), (-.05, .35)]):
        rr = ((fi / 8 + i / 3) % 1)
        d = np.hypot((c.X - cx - px * rx) / (rx * .5), (c.Y - cy - py * ry) / (ry * .5))
        c.add(hx('#3ad8b0'), gs(d - rr, .05) * (1 - rr) * m * .5)
    lip = np.clip(m - np.clip((1 - e + edge - .2) * 9, 0, 1), 0, 1)
    c.over(hx('#1f6a60'), lip * (.25 + .3 * fbm(c.X / 4 + .1 * math.cos(ph), c.Y / 4 + .1 * math.sin(ph), 3, 24)))
    glow(c, lip, hx('#3ad8b0'), 3, .12)
    op = max(0., math.sin(ph))
    if op > .05:
        ex, ey = cx + 14, cy - 6
        eye = c.mask(ell(ex - 9, ey - 4 * op, ex + 9, ey + 4 * op))
        c.over(hx('#c9b23a') * .8, eye * .55 * op)
        pu = c.mask(ell(ex - 1.3, ey - 3.2 * op, ex + 1.3, ey + 3.2 * op)); c.over(hx('#000000'), pu * .8 * op)
    return c.image()

def en_orb(colhex, fi):
    c = Cv(64, 64); cx = cy = 32; col = hx(colhex); ph = fi / 6 * TAU
    d = np.hypot(c.X - cx, c.Y - cy); an = np.arctan2(c.Y - cy, c.X - cx)
    halo = gs(d, 20) * .45
    c.add(col, halo, .6)
    sw = np.sin(an * 3 - d * .35 + ph) * .5 + .5
    ten = gs(d - 13, 6) * np.clip(sw - .55, 0, 1) * 2.4
    c.add(col * 1.1, ten * .9, .7)
    core = np.clip((9.2 - d) * 1.5, 0, 1)
    inner = fbm(np.cos(an) * .4 + math.cos(ph) * .15, np.sin(an) * .4 + d / 20 + math.sin(ph) * .15, 4, 61)
    c.over(mix(hx('#05020a'), col * .45, inner * (d / 9)), core)
    rim = gs(d - 8.2, 1.3)
    c.add(mix(col, np.array([255, 255, 255], np.float32), .45), rim * 1.1, .9)
    sp = c.mask(lambda dd, S: rune_strokes(dd, S, cx, cy, 4.2, 70 + fi // 2, 1.1))
    c.add(np.array([255, 255, 255], np.float32), sp * core * (.55 + .35 * math.cos(ph)), .9)
    return c.image()

def fx_jshock(fi):
    c = Cv(256, 256); cx = cy = 128; q = (fi + .5) / 8
    r0 = 112 * (.3 + .7 * ease(q, 2.4)); fade = 1 - max(0, (q - .55) / .45) ** 1.5
    rg = R(80 + fi)
    m = np.zeros_like(c.a)
    for k in range(3):
        pts = []; n = 64
        for i in range(n + 1):
            a = i / n * TAU; rr = r0 + rg.normal(0, 4.5) * (1 if i % n else 0)
            pts.append((cx + math.cos(a) * rr, cy + math.sin(a) * rr))
        pts[-1] = pts[0]
        m = np.maximum(m, c.mask(lineM(pts, 2.2 - k * .5)) * (1 - k * .25))
    br = np.zeros_like(c.a)
    for j in range(14):
        a = rg.uniform(0, TAU); x, y = cx + math.cos(a) * r0, cy + math.sin(a) * r0; p = [(x, y)]
        for s in range(4):
            a2 = a + rg.normal(0, .6) + (math.pi if s == 0 and rg.random() < .5 else 0); L = rg.uniform(6, 14) * (1 - s * .2)
            x += math.cos(a2) * L; y += math.sin(a2) * L; p.append((x, y))
        br = np.maximum(br, c.mask(lineM(p, 1.3)))
    disc = np.clip(1 - np.hypot(c.X - cx, c.Y - cy) / r0, 0, 1)
    c.add(hx('#3ad8ff'), disc ** .6 * .18 * fade, .4)
    glow(c, np.maximum(m, br), hx('#3ad8ff'), 6, .9 * fade)
    c.over(hx('#bff8ff'), np.maximum(m, br * .8) * fade)
    c.over(hx('#ffffff'), m * .7 * fade)
    return c.image()

def fx_rlymark(fi):
    c = Cv(256, 256); cx = cy = 128; ph = fi / 6
    d = np.hypot(c.X - cx, c.Y - cy)
    ring = gs(d - 112, 2.2) + gs(d - 96, 1.2) * .8
    nr = 18; rot_ = ph * TAU / nr
    rm = c.mask(lambda dd, S: [rune_strokes(dd, S, cx + math.cos(a + rot_) * 104, cy + math.sin(a + rot_) * 104, 5, 300 + i, 1.6)
                               for i, a in enumerate(np.arange(nr) / nr * TAU)])
    tick = c.mask(lambda dd, S: [dd.line(S(cx + math.cos(a - rot_) * 84, cy + math.sin(a - rot_) * 84,
                                            cx + math.cos(a - rot_) * 90, cy + math.sin(a - rot_) * 90), fill=255, width=int(2 * SS))
                                 for a in np.arange(36) / 36 * TAU])
    allm = np.clip(ring + rm + tick * .8, 0, 1)
    glow(c, allm, hx('#ff1f45'), 5, .8)
    c.over(hx('#ff3d55'), allm)
    c.over(hx('#ffd0d8'), np.clip(gs(d - 112, 1) + rm * .4, 0, 1) * .8)
    return c.image()

if __name__ == '__main__':
    import time; t0 = time.time()
    fr = [tr_tent('off', 0)] + [tr_tent('warn', i) for i in range(4)] + [tr_tent('on', i) for i in range(8)]
    save_sheet(fr, 'tr_rly_tent', 72)
    fr = [tr_vent('off', 0)] + [tr_vent('warn', i) for i in range(4)] + [tr_vent('on', i) for i in range(8)]
    save_sheet(fr, 'tr_rly_vent', 72)
    save_sheet([tr_tide(i) for i in range(8)], 'tr_rly_tide', 72)
    save_sheet([en_orb('#b06aff', i) for i in range(6)] + [en_orb('#3ad8b0', i) for i in range(6)], 'eb_rly_orb', 75, rows=2)
    save_sheet([fx_jshock(i) for i in range(8)], 'fx_jshock', 70)
    save_sheet([fx_rlymark(i) for i in range(6)], 'fx_rlymark', 70)
    print('done', round(time.time() - t0, 1))
