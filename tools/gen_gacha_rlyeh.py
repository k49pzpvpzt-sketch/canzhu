import numpy as np, math, sys, json, os
from PIL import Image, ImageDraw, ImageFilter
OUT = sys.argv[1] if len(sys.argv) > 1 else 'out'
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
    return [(cx + (x - cx) * ca - (y - cy) * sa, cy + (x - cx) * sa + (y - cy) * ca) for x, y in pts]

def trident(c, cx, cy, ang, L=1.0, glowk=1.):
    """trident centred at (cx,cy), pointing ang (rad). L scales length (~200px at 1)."""
    def P(pts): return rot([(cx + x * L, cy + y * L) for x, y in pts], cx, cy, ang)
    nz = fbm(c.X / 40, c.Y / 40, 4, 11)
    bronze_d, bronze_l = (34, 58, 50), (120, 190, 160)
    gold_d, gold_l = (90, 62, 18), (236, 200, 110)
    sh = c.mask(poly(P([(-100, -4.6), (40, -4.6), (40, 4.6), (-100, 4.6)])))
    mat(c, sh, bronze_d, bronze_l, 2.5, .5, nz, .5)
    for i in range(7):
        x = -70 + i * 11
        sw = c.mask(poly(P([(x, -5), (x + 6, -5), (x + 10, 5), (x + 4, 5)])))
        mat(c, sw * (sh > .3), (16, 40, 22), (60, 110, 50), 1.2, .2, nz, .4)
    for x in (-96, -30, 28):
        b = c.mask(poly(P([(x, -5.5), (x + 6, -5.5), (x + 6, 5.5), (x, 5.5)])))
        mat(c, b, gold_d, gold_l, 1.5, .9)
    g = c.mask(poly(P([(-112, 0), (-102, -6), (-96, 0), (-102, 6)])))
    mat(c, g, gold_d, gold_l, 1.5, .9)
    gm = c.mask(ell(*P([(-105, -3)])[0], *P([(-99, 3)])[0])) if False else c.mask(poly(P([(-106, 0), (-102, -3), (-99, 0), (-102, 3)])))
    c.over((90, 240, 200), gm); glow(c, gm, (40, 220, 180), 5, .9 * glowk)
    head = [
        [(36, -6), (44, -27), (54, -30), (50, -22), (46, -6)],
        [(36, 6), (44, 27), (54, 30), (50, 22), (46, 6)],
        [(40, -6), (52, -6), (52, 6), (40, 6)],
        [(50, -3.8), (96, -2.2), (112, 0), (96, 2.2), (50, 3.8)],
        [(84, -2.4), (80, -9), (90, -2)], [(84, 2.4), (80, 9), (90, 2)],
        [(50, -30), (60, -27), (86, -22), (100, -19), (86, -17), (62, -21), (50, -22)],
        [(50, 30), (60, 27), (86, 22), (100, 19), (86, 17), (62, 21), (50, 22)],
        [(78, -18), (72, -12), (82, -17)], [(78, 18), (72, 12), (82, 17)],
    ]
    hm = np.zeros_like(c.a)
    for pp in head: hm = np.maximum(hm, c.mask(poly(P(pp))))
    mat(c, hm, gold_d, gold_l, 2.2, 1., nz, .35)
    vg = np.clip((fbm(c.X / 22, c.Y / 22, 4, 31) - .55) * 4, 0, 1) * hm
    c.over((70, 150, 120), vg * .65)
    for x in (-60, -44, -8, 8):
        r = c.mask(poly(P([(x, -1.2), (x + 5, -1.2), (x + 5, 1.2), (x, 1.2)])))
        c.over((150, 255, 225), r * .9); glow(c, r, (40, 220, 180), 3, .7 * glowk)
    rng = R(5)
    for i in range(6):
        x, y = rng.uniform(10, 34), rng.choice([-1, 1]) * rng.uniform(2, 4.5)
        (px, py), = P([(x, y)]); rr = rng.uniform(1.6, 2.6) * L
        b = c.mask(ell(px - rr, py - rr, px + rr, py + rr))
        mat(c, b, (120, 110, 96), (230, 222, 200), 1, .4)
    return hm

def icon_trident():
    c = Cv(IC, IC)
    glow(c, c.mask(ell(40, 40, 152, 152), 20), (20, 120, 110), 6, .35)
    trident(c, 92, 100, -math.pi / 4, .98)
    return c.image()

def crystal(c, cx, cy, s=1., glowk=1.):
    nz = fbm(c.X / 30, c.Y / 30, 4, 21)
    top, bot = (cx, cy - 66 * s), (cx, cy + 62 * s)
    ring_up = [(cx + 44 * s * math.cos(a), cy - 8 * s + 14 * s * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 7)[:-1] + .3]
    ring_dn = [(cx + 42 * s * math.cos(a), cy + 12 * s + 13 * s * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 7)[:-1] + .3 + math.pi / 6]
    allm = c.mask(poly([top] + [p for p in ring_up[:3]] + [bot] + ring_dn[3:]))
    full = c.mask(lambda d, S: d.polygon(S(*[v for p in [top, ring_up[0], ring_dn[0], ring_dn[1], bot, ring_dn[3], ring_dn[4], ring_up[3], ring_up[4]] for v in p]), fill=255))
    glow(c, full, (200, 40, 150), 16 * s, .55 * glowk)
    glow(c, full, (120, 20, 90), 30 * s, .35 * glowk)
    faces = []
    for i in range(6):
        u0, u1 = ring_up[i], ring_up[(i + 1) % 6]; d0 = ring_dn[i]
        faces.append(([top, u0, d0, u1], u0[0] + u1[0]))
        d1 = ring_dn[(i + 1) % 6] if False else ring_dn[i]
        faces.append(([bot, ring_dn[i], u1, ring_dn[(i + 1) % 6]], ring_dn[i][0] + ring_dn[(i + 1) % 6][0]))
    for pts, sx in faces:
        m = c.mask(poly(pts))
        mx = np.mean([p[0] for p in pts]) - cx; my = np.mean([p[1] for p in pts]) - cy
        lt = np.clip(.35 - .006 * mx / s - .004 * my / s, .05, .9)
        base = mix((10, 4, 14), (70, 40, 80), np.full_like(c.a, lt) + (nz - .5) * .3)
        c.over(base, m)
        st = np.clip(1 - np.abs(np.sin((c.X * .9 + c.Y * .5) / 3.2 / s + nz * 9)) * 6, 0, 1) * m
        c.add((220, 30, 70), st * .45)
    ed = np.zeros_like(c.a)
    for pts, _ in faces: ed = np.maximum(ed, c.mask(lambda d, S, p=pts: d.line(S(*[v for q in p + [p[0]] for v in q]), fill=255, width=max(1, int(1.2 * s * SS)))))
    ed *= full
    c.add((255, 120, 220), ed * .7); glow(c, ed, (230, 80, 200), 2.5 * s, .5 * glowk)
    gl = c.mask(poly([(cx - 20 * s, cy - 40 * s), (cx - 16 * s, cy - 44 * s), (cx - 4 * s, cy - 8 * s), (cx - 9 * s, cy - 6 * s)]), 1)
    c.add((255, 230, 255), gl * .5)
    nzb = fbm(c.X / 20, c.Y / 20, 4, 41)
    band = c.mask(lambda d, S: d.ellipse(S(cx - 54 * s, cy - 6 * s, cx + 54 * s, cy + 22 * s), outline=255, width=int(4.5 * s * SS)))
    back = (c.Y < cy + 8 * s).astype(np.float32)
    front = band * (1 - back)
    sup = np.zeros_like(c.a)
    for sx in (-52, 0, 52):
        y0 = cy + 8 * s + (14 if sx == 0 else 4) * s
        pts = [(cx + sx * s * (1 - t * .85) + sx * .25 * s * math.sin(t * 3), y0 + t * 62 * s) for t in np.linspace(0, 1, 10)]
        sup = np.maximum(sup, c.mask(lineM(pts, 3.2 * s)))
    sup = np.maximum(sup, c.mask(ell(cx - 14 * s, cy + 66 * s, cx + 14 * s, cy + 76 * s)))
    mat(c, np.maximum(front, sup), (60, 38, 14), (214, 170, 90), 1.4, .8, nzb, .5)
    return full

def icon_trapez():
    c = Cv(IC, IC); crystal(c, 96, 92, .95); return c.image()

def anchor(c, cx, cy, s=1., a=0.):
    def P(pts): return rot([(cx + x * s, cy + y * s) for x, y in pts], cx, cy, a)
    nz = fbm(c.X / 26, c.Y / 26, 4, 51); rust = fbm(c.X / 12, c.Y / 12, 4, 61)
    m = np.zeros_like(c.a)
    m = np.maximum(m, c.mask(poly(P([(-6, -52), (6, -52), (5, 50), (-5, 50)]))))      # shank
    arc = [(math.sin(t) * 48, 26 + math.cos(t) * 30) for t in np.linspace(-1.5, 1.5, 24)]
    m = np.maximum(m, c.mask(lineM(P(arc), 9 * s)))
    for sg in (-1, 1):  # flukes
        m = np.maximum(m, c.mask(poly(P([(sg * 49, 30), (sg * 62, 4), (sg * 50, 12), (sg * 38, 22)]))))
        m = np.maximum(m, c.mask(poly(P([(sg * 46, 30), (sg * 58, 14), (sg * 30, 24)]))))
    m = np.maximum(m, c.mask(poly(P([(-6, 50), (0, 62), (6, 50)]))))
    (rx, ry), = P([(0, -62)])
    ringm = c.mask(lambda d, S: d.ellipse(S(rx - 11 * s, ry - 11 * s, rx + 11 * s, ry + 11 * s), outline=255, width=int(5 * s * SS)))
    m = np.maximum(m, ringm)
    col_d = mix((40, 30, 28), (110, 56, 26), rust); col_l = mix((150, 150, 150), (210, 120, 60), rust)
    mat(c, m, col_d, col_l, 3 * s, .45, nz, .4)
    st = c.mask(poly(P([(-34, -40), (34, -40), (34, -32), (-34, -32)])))
    for sg in (-1, 1):
        (bx, by), = P([(sg * 36, -36)])
        st = np.maximum(st, c.mask(ell(bx - 5.5 * s, by - 5.5 * s, bx + 5.5 * s, by + 5.5 * s)))
    mat(c, st, (40, 30, 26), (170, 150, 130), 2 * s, .6, nz, .4)
    c.over((150, 70, 30), m * np.clip((rust - .58) * 5, 0, 1) * .7)
    rng = R(8)
    for i in range(9):
        x, y = rng.uniform(-40, 40), 26 + 30 * math.cos(rng.uniform(-1.3, 1.3))
        if abs(x) < 10: y = rng.uniform(-10, 40)
        (px, py), = P([(x, y)]); rr = rng.uniform(1.8, 3.4) * s
        b = c.mask(ell(px - rr, py - rr, px + rr, py + rr)); mat(c, b, (110, 104, 92), (236, 228, 206), 1, .5)
        c.over((40, 34, 30), c.mask(ell(px - rr * .35, py - rr * .35, px + rr * .35, py + rr * .35)))
    for sg, x0 in ((-1, -20), (1, 22)):
        pts = [(x0 + math.sin(t * 2.3 + sg) * 4, 40 + t * 9) for t in np.linspace(0, 3.2, 12)]
        mat(c, c.mask(lineM(P(pts), 3.2 * s)), (14, 44, 26), (70, 130, 60), 1, .2)
    return m

def chain(c, pts, s=1.):
    for i, (x, y) in enumerate(pts):
        a = math.atan2(pts[min(i + 1, len(pts) - 1)][1] - pts[max(i - 1, 0)][1], pts[min(i + 1, len(pts) - 1)][0] - pts[max(i - 1, 0)][0])
        w, h = (9, 5.5) if i % 2 == 0 else (9, 2.4)
        q = rot([(x - w, y - h), (x + w, y - h), (x + w, y + h), (x - w, y + h)], x, y, a)
        m = c.mask(lambda d, S, q=q: d.polygon(S(*[v for p in q for v in p]), outline=255, width=int(2.6 * s * SS)))
        mat(c, m, (40, 30, 26), (180, 150, 120), 1, .6)

def icon_anchor():
    c = Cv(IC, IC)
    glow(c, c.mask(ell(46, 40, 146, 160), 18), (30, 110, 120), 6, .3)
    chain(c, [(118 + i * 11, 26 - i * 3 + (i % 2) * 2) for i in range(5)])
    anchor(c, 92, 100, 1.08, -.22)
    return c.image()

def flaregun(c):
    nz = fbm(c.X / 30, c.Y / 30, 4, 71)
    a = -.32; cx, cy = 88, 104
    def P(pts): return rot([(cx + x, cy + y) for x, y in pts], cx, cy, a)
    body = c.mask(poly(P([(-40, -16), (30, -16), (30, 8), (-14, 8), (-14, 12), (-40, 12)])))
    grip = c.mask(poly(P([(-38, 8), (-14, 8), (-20, 52), (-46, 52), (-44, 30)])))
    barrel = c.mask(poly(P([(20, -19), (62, -19), (62, 9), (20, 9)])))
    mat(c, grip, (120, 36, 8), (255, 140, 50), 3, .5, nz, .3)
    mat(c, body, (130, 40, 10), (255, 150, 60), 3, .7, nz, .3)
    mat(c, barrel, (150, 50, 12), (255, 170, 80), 3.5, .8, nz, .3)
    (mx, my), = P([(62, -5)])
    hole = c.mask(ell(mx - 5, my - 12, mx + 5, my + 12)); c.over((30, 10, 4), hole)
    trig = c.mask(lambda d, S: d.arc(S(*P([(-16, 2)])[0], *P([(2, 26)])[0]), 0, 180, fill=255, width=int(3 * SS)))
    mat(c, trig, (30, 26, 24), (120, 110, 100), 1, .4)
    ham = c.mask(poly(P([(-40, -16), (-50, -24), (-46, -12)]))); mat(c, ham, (30, 26, 24), (150, 140, 130), 1, .5)
    for x in (-30, -24): c.over((60, 20, 6), c.mask(lineM(P([(x, 18), (x - 4, 44)]), 1.6)) * .7)
    fl = c.mask(ell(mx - 4, my - 10, mx + 28, my + 10), 3)
    c.add((255, 120, 40), fl * .8); c.add((255, 240, 200), c.mask(ell(mx + 6, my - 6, mx + 20, my + 6), 2) * .9)
    glow(c, fl, (255, 80, 30), 12, .8)
    return body

def icon_flare():
    c = Cv(IC, IC)
    rng = R(9)
    for i in range(7):
        x, y, r = 120 + i * 9 + rng.uniform(-4, 4), 50 - i * 5 + rng.uniform(-4, 4), 7 + i * 2.4
        c.over((70, 64, 66), c.mask(ell(x - r, y - r, x + r, y + r), 3) * (.35 - i * .03))
    flaregun(c); return c.image()

def jar(c, cx, cy, s=1., tilt=0.):
    def P(pts): return rot([(cx + x * s, cy + y * s) for x, y in pts], cx, cy, tilt)
    nz = fbm(c.X / 24, c.Y / 24, 4, 81)
    body = c.mask(poly(P([(-30, -34), (30, -34), (34, -26), (34, 44), (28, 52), (-28, 52), (-34, 44), (-34, -26)])))
    liq = c.mask(poly(P([(-33, -16), (33, -20), (33, 44), (27, 51), (-27, 51), (-33, 44)])))
    c.over((40, 60, 50), body * .35)
    lcol = mix((90, 120, 30), (210, 230, 120), nz * .5 + (c.Y - (cy - 20 * s)) * 0 + .2)
    c.over(lcol, liq * .72)
    pts = []
    for t in np.linspace(0, 1, 40):
        r = 18 * (1 - t * .8); a = 1 + t * 9
        pts.append((math.cos(a) * r - 4, 14 + math.sin(a) * r * .9))
    tm = np.zeros_like(c.a)
    for i in range(len(pts) - 1):
        w = 9 * (1 - i / len(pts)) + 2
        tm = np.maximum(tm, c.mask(lineM(P(pts[i:i + 2]), w * s)))
    tm *= liq
    mat(c, tm, (150, 90, 90), (250, 200, 190), 2 * s, .4, nz, .3)
    (ex, ey), = P([(14, -4)])
    em = c.mask(ell(ex - 8 * s, ey - 8 * s, ex + 8 * s, ey + 8 * s)) * liq
    mat(c, em, (170, 170, 150), (250, 250, 236), 2 * s, .6)
    c.over((40, 140, 120), c.mask(ell(ex - 3.6 * s, ey - 3.6 * s, ex + 2.4 * s, ey + 2.4 * s)) * liq)
    c.over((8, 10, 8), c.mask(ell(ex - 1.8 * s, ey - 1.8 * s, ex + .8 * s, ey + .8 * s)) * liq)
    rng = R(3)
    for i in range(6):
        (bx, by), = P([(rng.uniform(-26, 26), rng.uniform(-14, 40))]); r = rng.uniform(1, 2.4) * s
        c.over((240, 255, 210), c.mask(lambda d, S, bx=bx, by=by, r=r: d.ellipse(S(bx - r, by - r, bx + r, by + r), outline=255, width=max(1, int(.8 * SS)))) * liq * .7)
    c.over((230, 250, 160), c.mask(lineM(P([(-32, -16), (32, -20)]), 1.6 * s)) * .8)
    lab = c.mask(poly(P([(-26, 8), (6, 8), (6, 34), (-26, 34)])))
    c.over(mix((170, 150, 110), (230, 216, 180), nz), lab * .92)
    for y in (16, 22, 28): c.over((90, 70, 50), c.mask(lineM(P([(-22, y), (2 - (y == 28) * 10, y)]), 1.1 * s)) * lab * .8)
    c.add((255, 255, 255), c.mask(poly(P([(-28, -24), (-23, -24), (-23, 42), (-28, 40)])), .8) * .45)
    c.add((255, 255, 255), c.mask(poly(P([(24, -22), (27, -22), (27, 20), (24, 20)])), .6) * .25)
    edge = c.mask(lambda d, S: d.polygon(S(*[v for p in P([(-30, -34), (30, -34), (34, -26), (34, 44), (28, 52), (-28, 52), (-34, 44), (-34, -26)]) for v in p]), outline=255, width=int(1.6 * s * SS)))
    c.over((200, 230, 210), edge * .55)
    lid = c.mask(poly(P([(-31, -46), (31, -46), (33, -34), (-33, -34)])))
    mat(c, lid, (60, 66, 72), (190, 200, 210), 1.6 * s, .8, nz, .4)
    for x in range(-28, 30, 6): c.over((50, 54, 60), c.mask(lineM(P([(x, -45), (x, -35)]), .9 * s)) * lid * .7)
    return body

def icon_formalin():
    c = Cv(IC, IC)
    glow(c, c.mask(ell(50, 40, 142, 160), 16), (120, 160, 40), 6, .3)
    jar(c, 96, 100, 1.2, .18); return c.image()

def save_sheet(frames, name, q=70):
    w, h = frames[0].size
    sh = Image.new('RGBA', (w * len(frames), h))
    for i, f in enumerate(frames): sh.paste(f, (i * w, 0))
    sh.save(f'{OUT}/{name}.png'); sh.save(f'{OUT}/{name}.webp', 'WEBP', quality=q, alpha_quality=70, method=6)
    return sh

def fx_tri(q, fi):
    c = Cv(256, 256); gx, gy = 128, 168
    dx = (c.X - gx) / 112; dy = (c.Y - gy) / (112 * .55); r = np.sqrt(dx * dx + dy * dy); th = np.arctan2(dy, dx)
    nz = fbm(th / (2 * np.pi) + .5, r * .6 + q * .3, 8, 101 + fi)
    pool = np.clip(1 - r / (.35 + .6 * ease(q)), 0, 1) ** .6 * (1 - ease(max(0, q - .45) / .55, 1.5))
    c.over(mix((4, 22, 26), (10, 60, 62), nz), pool * .75)
    rr = .18 + .86 * ease(q, 2.6); wd = .16 * (1 - q * .6)
    ring = gs(r - rr, wd) * (.6 + .6 * nz) * (1 - q) ** .7
    c.over(mix((60, 180, 170), (230, 255, 250), nz), np.clip(ring * 1.4, 0, 1) * .9)
    c.add((40, 220, 190), blurA(ring, 4) * .5 * (1 - q))
    r2 = gs(r - rr * .6, wd * .6) * (1 - q) * nz
    c.over((200, 250, 240), np.clip(r2, 0, 1) * .6)
    hgt = 150 * math.sin(min(1, q / .55) * math.pi * .5) * (1 - max(0, q - .55) / .45 * .4)
    top = gy - hgt; wdt = 20 + 26 * q
    ax = np.abs(c.X - gx) / (wdt * (0.45 + 0.55 * np.clip((c.Y - top) / max(hgt, 1), 0, 1)))
    vy = np.clip((c.Y - top) / max(hgt, 1), 0, 1)
    streak = fbm(c.X / 14 + fi * .7, c.Y / 90 - q * 1.5, 8, 131)
    colm = (ax < 1) * (c.Y > top) * (c.Y < gy + 6) * np.clip(1 - ax, 0, 1) ** .5 * (.5 + .8 * streak)
    fade = 1 if q < .55 else max(0, 1 - (q - .55) / .4)
    colm = np.clip(colm * fade * (1 - np.clip((streak - .2 - q * .5) * 0, 0, 1)), 0, 1)
    breakup = np.clip((streak - (q - .4) * 1.4) * 4, 0, 1) if q > .4 else 1
    colm = colm * breakup
    c.over(mix((30, 120, 120), (235, 255, 252), vy * .2 + streak * .8), colm * .92)
    c.add((60, 230, 200), blurA(colm, 6) * .45)
    if q < .8:
        cr = R(90)
        for k in range(14):
            ang = -math.pi * (k + .5) / 14; L = (26 + cr.uniform(0, 30)) * math.sin(min(1, q / .35) * math.pi * .5) * (1 - q)
            bx, by = gx + math.cos(ang) * 30 * (.5 + q), gy + math.sin(ang) * 10
            tx, ty = bx + math.cos(ang) * L * .8, by + math.sin(ang) * L * 1.3
            m = c.mask(poly([(bx - 4, by), (tx, ty), (bx + 4, by)]))
            c.over((200, 250, 245), m * .8)
    rng = R(77)
    for i in range(46):
        ang = rng.uniform(-math.pi * .95, -math.pi * .05); sp = rng.uniform(70, 230); t = q * rng.uniform(.8, 1.1)
        px = gx + math.cos(ang) * sp * t * 1.1; py = gy - 10 + math.sin(ang) * sp * t * 1.25 + 260 * t * t
        if py > gy + 50 or t <= .04: continue
        s = rng.uniform(1.6, 4.2) * (1 - q * .5)
        dm = c.mask(ell(px - s, py - s * 1.3, px + s, py + s * 1.3))
        c.over((220, 255, 250), dm * (1 - max(0, q - .7) / .3))
    if q < .3:
        fl = gs(r, .35) * (1 - q / .3)
        c.add((180, 255, 240), fl * .9)
    return c.image()

def fx_tri_mark(fi, n=6):
    c = Cv(256, 256); gx, gy = 128, 128
    dx = (c.X - gx) / 112; dy = (c.Y - gy) / (112 * .55); r = np.sqrt(dx * dx + dy * dy); th = np.arctan2(dy, dx)
    ph = fi / n
    sp = np.sin(th * 3 + np.log(r + .05) * 7 - ph * 2 * np.pi)
    nz = fbm(th / (2 * np.pi) + .5 + ph * .33, r, 8, 151)
    disk = np.clip((.95 - r) / .1, 0, 1)
    c.over(mix((2, 10, 14), (8, 40, 46), nz), disk * .62)
    arms = np.clip((sp + nz * .8 - .55) * 3, 0, 1) * disk * np.clip(r / .15, 0, 1)
    c.over(mix((30, 140, 130), (190, 255, 240), nz), arms * .65)
    rim = gs(r - .93, .035)
    c.over((90, 230, 200), rim * .9); c.add((40, 220, 180), blurA(rim, 3) * .6)
    for k in range(12):
        a = k / 12 * 2 * math.pi + ph * .5
        px, py = gx + math.cos(a) * 112 * 1.04, gy + math.sin(a) * 112 * .55 * 1.04
        m = c.mask(lineM([(px - 3, py), (px + 3, py - 2 if k % 2 else py + 2)], 1.6))
        c.over((160, 255, 230), m); c.add((40, 220, 180), blurA(m, 2) * .6)
    c.add((20, 160, 140), gs(r, .3) * .4)
    return c.image()

def trident_fall():
    c = Cv(96, 256)
    tr = c.mask(poly([(48, 0), (54, 0), (51, 170), (45, 170)]), 2)
    c.add((60, 200, 190), tr * .35)
    trident(c, 48, 150, math.pi / 2, .78)
    return c.image()

def fx_beam(q, fi):
    c = Cv(512, 64); oy = 32
    u = c.X / 512; v = (c.Y - oy) / 16
    widen = 1.25 if q < .15 else (1 - max(0, q - .5) / .5 * .8)
    tip = np.clip((1 - u) / .06, 0, 1) * np.clip(u / .02, 0, 1)
    nz = fbm(u * 2 - q * 3, v * .3 + .5, 8, 201 + fi)
    halo = gs(v / widen, 1.6) * tip
    c.add((170, 30, 140), halo * .9)
    edge = gs(np.abs(v / widen) - .55, .28) * tip * (.6 + .6 * nz)
    c.over((255, 120, 220), np.clip(edge, 0, 1) * .95)
    core = gs(v / widen, .45) * tip
    c.over(mix((6, 0, 10), (40, 6, 40), nz), np.clip(core * 1.3, 0, 1))
    for k in range(3):
        yy = oy + 16 * widen * .8 * np.sin(c.X / (30 + k * 9) + fi * 1.3 + k * 2) * (.5 + .5 * np.sin(c.X / 90 + k))
        f = gs(c.Y - yy, .9) * tip * (fbm(u * 3 + k, .5, 8, 211 + k) > .45)
        c.add((255, 90, 200), f * .8)
    rng = R(300 + fi)
    for i in range(18):
        x = rng.uniform(10, 500); y = oy + rng.normal(0, 10 * widen); s = rng.uniform(1, 2.4)
        m = c.mask(poly([(x - s * 3, y), (x, y - s), (x + s * 3, y), (x, y + s)]))
        c.add((255, 60, 120), m * .9 * (1 - q * .5))
    c.add((255, 150, 240), gs(np.sqrt((c.X / 22) ** 2 + ((c.Y - oy) / 18) ** 2), 1) * (1.2 - q))
    fade = 1 if q < .55 else max(0, 1 - (q - .55) / .45)
    c.a *= fade; c.rgb *= fade
    return c.image()

def fx_flare(fi):
    c = Cv(128, 64); hx, hy = 96, 32
    rng = R(400 + fi)
    for i in range(9):  # smoke
        x = hx - 14 - i * 9 + rng.uniform(-2, 2); y = hy + rng.uniform(-3, 3) - i * .4; r = 3 + i * 1.1
        c.over((90, 84, 86), c.mask(ell(x - r, y - r, x + r, y + r), 1.5) * (.42 - i * .04))
    d = np.sqrt(((c.X - hx) / 1.0) ** 2 + ((c.Y - hy) / 1.0) ** 2)
    tail = np.clip((hx - c.X) / 60, 0, 1); wv = gs(c.Y - hy - np.sin(c.X / 5 + fi * 1.7) * 2 * tail, 3.5 + 5 * (1 - tail)) * (c.X < hx + 2) * (1 - tail) ** 1.2
    c.add((255, 80, 30), np.clip(wv * 1.2, 0, 1))
    c.add((255, 190, 80), np.clip(wv * .8 - .3, 0, 1))
    fl = 1 + .15 * math.sin(fi * 2.1)
    c.add((255, 60, 30), gs(d, 13 * fl) * .8)
    c.add((255, 200, 120), gs(d, 7 * fl))
    c.over((255, 250, 235), np.clip(gs(d, 3.6) * 1.4, 0, 1))
    for i in range(7):
        x = hx - rng.uniform(4, 50); y = hy + rng.normal(0, 5); s = rng.uniform(.8, 1.6)
        c.add((255, 220, 140), c.mask(ell(x - s, y - s, x + s, y + s)))
    return c.image()

def fx_form(q, fi):
    c = Cv(256, 256); gx, gy = 128, 140
    dx = (c.X - gx) / 112; dy = (c.Y - gy) / (112 * .55); r = np.sqrt(dx * dx + dy * dy); th = np.arctan2(dy, dx)
    nz = fbm(th / (2 * np.pi) + .5, r * .8, 8, 501)
    pr = .15 + .42 * ease(q, 3)
    edge_n = .85 + .3 * fbm(th / (2 * np.pi) + .5, .3, 12, 511)
    pud = np.clip((pr * edge_n - r) / .06, 0, 1) * (1 - max(0, q - .6) / .4 * .7)
    c.over(mix((80, 110, 20), (190, 220, 90), nz), pud * .42)
    c.add((220, 255, 140), gs(r - pr * edge_n * .9, .05) * pud * .5)
    rng = R(520)
    for i in range(26):
        a = rng.uniform(0, 2 * math.pi); sp = rng.uniform(.5, 1.05); t = ease(q, 2)
        px = gx + math.cos(a) * 112 * sp * t; py = gy + math.sin(a) * 61 * sp * t - 40 * math.sin(min(1, q * 1.4) * math.pi) * rng.uniform(.3, 1)
        s = rng.uniform(2, 5.5) * (1 - q * .6)
        if q > .85: continue
        c.over((200, 230, 100), c.mask(ell(px - s * 1.4, py - s, px + s * 1.4, py + s)) * .9)
    for i in range(16):
        a = rng.uniform(0, 2 * math.pi); sp = rng.uniform(.55, 1.15); t = ease(q, 1.8)
        px = gx + math.cos(a) * 112 * sp * t; py = gy + math.sin(a) * 61 * sp * t - 70 * math.sin(min(1, q * 1.2) * math.pi) * rng.uniform(.4, 1)
        s = rng.uniform(3, 7); ro = rng.uniform(0, 6) + q * rng.uniform(-8, 8)
        pts = rot([(px - s, py - s * .4), (px + s, py - s * .2), (px + s * .2, py + s * .6)], px, py, ro)
        m = c.mask(poly(pts)); al = 1 - max(0, q - .7) / .3
        c.over((190, 225, 210), m * .55 * al); c.add((255, 255, 255), c.mask(lineM(pts[:2], 1)) * .8 * al)
    vap = fbm(c.X / 40, c.Y / 40 + q * .8, 4, 531) * gs(r, .9) * math.sin(min(1, q * 1.3) * math.pi) * np.clip((gy + 10 - c.Y) / 60 + .6, 0, 1)
    c.over((200, 230, 170), np.clip(vap - .2, 0, 1) * .55)
    if q < .25: c.add((240, 255, 200), gs(r, .32) * (1 - q / .25))
    t = q; ex = gx + 70 * t; ey = gy - 120 * t + 150 * t * t
    if q < .9:
        em = c.mask(ell(ex - 6, ey - 6, ex + 6, ey + 6)); mat(c, em, (180, 180, 160), (255, 255, 240), 1.5, .6)
        c.over((40, 140, 120), c.mask(ell(ex - 3 + 2 * math.cos(q * 9), ey - 3, ex + 3 + 2 * math.cos(q * 9), ey + 3)))
        c.over((5, 5, 5), c.mask(ell(ex - 1.4 + 2 * math.cos(q * 9), ey - 1.4, ex + 1.4 + 2 * math.cos(q * 9), ey + 1.4)))
    return c.image()

if __name__ == '__main__':
    icons = [icon_trident(), icon_trapez(), icon_anchor(), icon_flare(), icon_formalin()]
    save_sheet(icons, 'gw_rlyeh_icons', 80)
    for k, im in zip(['dagontri', 'trapez', 'anchor', 'flare', 'formalin'], icons): im.save(f'{OUT}/ic_{k}.png')
    trident_fall().save(f'{OUT}/gw_tri_fall.png'); trident_fall().save(f'{OUT}/gw_tri_fall.webp', 'WEBP', quality=80, alpha_quality=80, method=6)
    print('icons'); sys.stdout.flush()
    save_sheet([fx_tri(i / 9, i) for i in range(10)], 'fx_tri'); print('tri')
    save_sheet([fx_tri_mark(i) for i in range(6)], 'fx_tri_mark'); print('mark')
    save_sheet([fx_beam(i / 5, i) for i in range(6)], 'fx_trbeam'); print('beam')
    save_sheet([fx_flare(i) for i in range(4)], 'fx_flare'); print('flare')
    save_sheet([fx_form(i / 7, i) for i in range(8)], 'fx_form'); print('form')
