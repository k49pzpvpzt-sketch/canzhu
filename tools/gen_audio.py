import sys, os, json, hashlib, subprocess, numpy as np
J = {}
from scipy.signal import butter, sosfilt, fftconvolve
SR = 44100
R = np.random.default_rng(7)
mf = lambda m: 440 * 2 ** ((m - 69) / 12)
def T(d): return np.arange(int(d * SR)) / SR
def bp(x, lo, hi, o=2): return sosfilt(butter(o, [lo, hi], 'bandpass', fs=SR, output='sos'), x)
def lp(x, f, o=2): return sosfilt(butter(o, f, 'lowpass', fs=SR, output='sos'), x)
def hp(x, f, o=2): return sosfilt(butter(o, f, 'highpass', fs=SR, output='sos'), x)
def adsr(n, a, r):
 e = np.ones(n); na = max(1, int(a * SR)); nr = max(1, min(n - na, int(r * SR)))
 e[:na] = np.linspace(0, 1, na) ** 1.5; e[n - nr:] *= np.linspace(1, 0, nr) ** 2; return e
def dec(n, tau): return np.exp(-np.arange(n) / SR / tau)
def saw(f, t, ph=0): return 2 * ((f * t + ph) % 1) - 1
def svf_bp(x, fc, q):
 y = np.zeros_like(x); l = b = 0.0
 for i in range(len(x)):
  f = 2 * np.sin(np.pi * min(fc[i], SR / 6) / SR)
  h = x[i] - l - b / q; b += f * h; l += f * b; y[i] = b
 return y
def ir(dur, tau, damp, seed):
 r = np.random.default_rng(seed); n = int(dur * SR)
 ch = [lp(r.standard_normal(n) * dec(n, tau), damp) for _ in range(2)]
 pre = int(.03 * SR)
 out = np.zeros((n + pre, 2)); out[pre:, 0] = ch[0]; out[pre:, 1] = ch[1]
 return out / np.sqrt((out ** 2).sum() / 2)
def verb(x, h, wet):
 if x.ndim == 1: x = np.stack([x, x], 1)
 w = np.stack([fftconvolve(x[:, c], h[:, c]) for c in range(2)], 1)
 y = np.zeros_like(w); y[:len(x)] = x * (1 - wet * .5); return y + w * wet
def put(buf, x, t0, pan=0.0):
 i = int(t0 * SR); n = min(len(x), len(buf) - i)
 if n <= 0: return
 gl, gr = np.cos((pan + 1) * np.pi / 4), np.sin((pan + 1) * np.pi / 4)
 if x.ndim == 1: buf[i:i + n, 0] += x[:n] * gl * 1.414; buf[i:i + n, 1] += x[:n] * gr * 1.414
 else: buf[i:i + n] += x[:n]
def save(x, path, br='128k', trim=False, loop=False):
 x = x / (np.abs(x).max() + 1e-9) * .89
 if loop: J[os.path.basename(path)[:-4]] = [.5, round(.5 + len(x) / SR, 6)]; x = np.concatenate([x, x[:2 * SR]])
 if x.ndim == 1: x = np.stack([x, x], 1)
 if trim:
  k = np.nonzero(np.abs(x).max(1) > 10 ** (-42 / 20))[0][-1] + 1; f = int(.03 * SR)
  x = x[:k].copy(); x[-f:] *= np.linspace(1, 0, f)[:, None]
 if x.ndim == 1: x = np.stack([x, x], 1)
 raw = (np.clip(x, -1, 1) * 32767).astype('<i2').tobytes(); print(os.path.basename(path), hashlib.md5(raw).hexdigest())
 subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-f', 's16le', '-ar', str(SR), '-ac', '2', '-i', '-',
     '-c:a', 'libmp3lame', '-b:a', br, '-map_metadata', '-1', '-fflags', '+bitexact', path], input=raw, check=True)
def loopbed(nL, cut, f_list, amps, vb):
 X = np.fft.rfft(R.standard_normal(nL)); fr = np.fft.rfftfreq(nL, 1 / SR)
 X *= 1 / (1 + (fr / cut) ** 4) / np.maximum(fr, 15) ** .5 * (fr > 18)
 bn = np.fft.irfft(X, nL); bn /= np.abs(bn).max()
 t = np.arange(nL) / SR; L = nL / SR
 y = bn * (.6 + .4 * np.sin(2 * np.pi * t / L * 3)) * vb
 for f, a in zip(f_list, amps):
  f = round(f * L) / L
  y += a * (np.sin(2 * np.pi * f * t) + .5 * np.sin(4 * np.pi * f * t) + .25 * np.sin(6 * np.pi * f * t)) * (.6 + .4 * np.sin(2 * np.pi * t / L * 2))
 return np.stack([y, y], 1)
def finish(out, nL, bed):
 y = out[:nL].copy(); y[:len(out) - nL] += out[nL:]; return y + bed
def pad(midis, d, v):
 t = T(d + 2); s = np.zeros(len(t))
 for m in midis:
  for c in (-7, 0, 7):
   s += saw(mf(m) * 2 ** (c / 1200), t, R.random())
 dark, bri = lp(s, 420, 2), lp(s, 1500, 2)
 mix = .5 + .5 * np.sin(2 * np.pi * t / d * .5 - np.pi / 2)
 return (dark * (1 - mix) + bri * mix) * adsr(len(t), 1.4, 2.2) * v / len(midis)
def bassn(m, d, v):
 t = T(d + .8); f = mf(m)
 s = .7 * np.sin(2 * np.pi * f * t) + .6 * np.sin(4 * np.pi * f * t) + .3 * np.sin(6 * np.pi * f * t) + .25 * lp(saw(f, t), 700)
 return s * adsr(len(t), .25, 1.0) * v
def bell(m, d, v):
 t = T(d); f = mf(m); s = np.zeros(len(t))
 for r, a, tau in ((1, 1, d * .45), (2.0, .35, d * .25), (2.76, .3, d * .18), (5.4, .12, d * .08), (8.93, .05, d * .04)):
  s += a * np.sin(2 * np.pi * f * r * t + 3 * np.sin(2 * np.pi * f * .5 * t) * np.exp(-t / .05) * (r == 1)) * dec(len(t), tau)
 return s * np.minimum(1, t / .004) * v
def glass(m, d, v):
 t = T(d + 1.2); f = mf(m) * (1 + .004 * np.sin(2 * np.pi * 4.7 * t) * np.minimum(1, t / .6))
 ph = 2 * np.pi * np.cumsum(f) / SR
 s = np.sin(ph) + .22 * np.sin(2 * ph) + .08 * np.sin(3 * ph)
 s += .05 * bp(R.standard_normal(len(t)), mf(m) * 1.5, mf(m) * 4)
 return s * adsr(len(t), .18, 1.2) * v
def whale(f0, d, v):
 t = T(d); x = t / d
 f = f0 * (1 + .45 * np.sin(np.pi * x) - .25 * x ** 2) * (1 + .01 * np.sin(2 * np.pi * 6 * t))
 ph = 2 * np.pi * np.cumsum(f) / SR
 s = np.sin(ph) + .5 * np.sin(2 * ph) + .25 * np.sin(3 * ph)
 s = bp(s, f0 * .8, f0 * 3.5)
 return s * np.sin(np.pi * x) ** 1.5 * v
def bubble(v, f0=None):
 f0 = f0 or R.uniform(500, 1400); d = R.uniform(.025, .07); t = T(d)
 f = f0 * (1 + 2.2 * t / d); ph = 2 * np.pi * np.cumsum(f) / SR
 return np.sin(ph) * dec(len(t), d / 3) * np.minimum(1, t / .002) * v
def thump(f0, d, v, f1=38):
 t = T(d); f = f1 + (f0 - f1) * np.exp(-t / (d * .18)); ph = 2 * np.pi * np.cumsum(f) / SR
 return np.sin(ph) * dec(len(t), d * .35) * np.minimum(1, t / .002) * v
def rlyeh_bgm():
 bpm = 63; s16 = 60 / bpm / 4; bar = 16 * s16; NB = 16; L = NB * bar; tail = 6
 buf = np.zeros((int((L + tail) * SR), 2)); wetb = np.zeros_like(buf)
 prog = [[50, 53, 57, 60, 64], [51, 55, 58, 62], [50, 53, 57, 60, 64], [46, 50, 53, 57],
   [43, 50, 53, 58], [51, 55, 58, 62], [45, 50, 52, 57], [50, 53, 57, 62]]
 roots = [38, 39, 38, 34, 31, 39, 33, 38]
 sc = [0, 1, 3, 5, 7, 8, 10]; deg = lambda i: 62 + 12 * (i // 7) + sc[i % 7]
 F = ['0-------1-------3-----1-0-------', '4-------3---1---0-------.-------',
  '3-----4-5-------4---3---1-------', '1---0-------.---6-------0-------']
 for b in range(NB):
  t0 = b * bar; c = b % 8
  put(wetb, pad(prog[c], bar, .16), t0, 0)
  put(buf, bassn(roots[c], bar * .95, .13), t0)
  if b >= 1:
   st = (b % 2) * 16; pat = F[(b // 2) % 4]
   for k in range(16):
    ch = pat[st + k]
    if ch in '.-': continue
    ln = 1; j = st + k + 1
    while j < 32 and pat[j] == '-': ln += 1; j += 1
    m = deg(int(ch, 36))
    put(wetb, glass(m, ln * s16, .13), t0 + k * s16, -.15)
    if b >= 8: put(wetb, bell(m + 12, 2.5, .06), t0 + k * s16 + .02, .35)
  if b % 4 == 0: put(wetb, bell(prog[c][0] + 24, 4.5, .1), t0, -.4)
  if b % 2 == 1: put(wetb, bell(prog[c][-1] + 12, 3.0, .06), t0 + 8 * s16, .45)
  if b in (5, 13): put(wetb, whale(mf(57), 4.2, .07), t0 + 6 * s16, R.uniform(-.6, .6))
  if b in (10,): put(wetb, whale(mf(50), 5.0, .06), t0 + 2 * s16, .5)
  if b >= 4:
   put(buf, thump(95, .9, .16, 55), t0); put(buf, thump(80, .7, .09, 55), t0 + 3 * s16)
  for _ in range(R.integers(3, 9)):
   put(wetb, bubble(.05), t0 + R.uniform(0, bar), R.uniform(-.9, .9))
 h = ir(4.5, 1.3, 2600, 3)
 out = verb(wetb, h, .55)[:len(buf)] + verb(buf, h, .18)[:len(buf)]
 out = lp(out.T, 9000).T
 nL = int(L * SR)
 return finish(out, nL, loopbed(nL, 300, [mf(38), mf(45)], [.035, .015], .05))
def choir(midis, d, v):  # vowel 'ah'/'oo' formant pad
 t = T(d + 2.5); s = np.zeros(len(t))
 for m in midis:
  for c in (-9, -3, 4, 10):
   f = mf(m) * 2 ** (c / 1200) * (1 + .003 * np.sin(2 * np.pi * (4.5 + c * .05) * t + R.random() * 6))
   s += (2 * ((np.cumsum(f) / SR + R.random()) % 1) - 1)
 s = bp(s, 260, 900, 2) * 1.0 + bp(s, 1000, 1400, 2) * .35
 return s * adsr(len(t), 2.2, 2.6) * v / len(midis)
def title_rlyeh():
 bpm = 56; s16 = 60 / bpm / 4; bar = 16 * s16; NB = 12; L = NB * bar; tail = 7
 buf = np.zeros((int((L + tail) * SR), 2)); wetb = np.zeros_like(buf)
 prog = [[50, 53, 57, 62], [51, 55, 58, 63], [50, 53, 57, 62], [51, 55, 58, 62],
   [46, 50, 53, 58], [43, 50, 55, 58], [45, 50, 52, 57], [45, 49, 52, 57],
   [50, 53, 57, 62], [51, 55, 58, 62], [46, 50, 53, 57], [45, 49, 52, 57]]
 roots = [26, 27, 26, 27, 34, 31, 33, 33, 26, 27, 34, 33]
 mel = {1: [(0, 74, 6), (6, 75, 2), (8, 74, 8)], 3: [(0, 70, 4), (4, 69, 4), (8, 67, 8)],
  5: [(0, 74, 6), (6, 75, 2), (8, 77, 4), (12, 75, 4)], 7: [(0, 74, 8), (8, 73, 8)],
  9: [(0, 81, 6), (6, 82, 2), (8, 81, 8)], 11: [(0, 77, 4), (4, 75, 4), (8, 73, 8)]}
 for b in range(NB):
  t0 = b * bar; ch = prog[b]
  put(wetb, choir(ch, bar, .2 if b < 8 else .26), t0)
  put(wetb, pad([m - 12 for m in ch[:2]], bar, .07), t0)
  put(buf, bassn(roots[b] + 12, bar * .95, .12), t0)
  put(buf, thump(75, 2.2, .22 if b % 2 == 0 else .14, 45), t0)
  if b % 2 == 0: put(wetb, bell(ch[0] + 12, 6, .12), t0, -.3); put(wetb, bell(ch[0], 6, .06), t0 + .01, .3)
  for k, m, ln in mel.get(b, []):
   put(wetb, glass(m - 12, ln * s16, .14), t0 + k * s16, -.1)
   put(wetb, bell(m, 2.8, .05), t0 + k * s16 + .015, .3)
  if b in (2, 8): put(wetb, whale(mf(55), 5, .06), t0 + 4 * s16, -.6 if b == 2 else .6)
  for _ in range(R.integers(2, 7)): put(wetb, bubble(.045), t0 + R.uniform(0, bar), R.uniform(-.9, .9))
 h = ir(6, 1.9, 2200, 4)
 out = verb(wetb, h, .6)[:len(buf)] + verb(buf, h, .2)[:len(buf)]
 out = lp(out.T, 8500).T
 nL = int(L * SR)
 return finish(out, nL, loopbed(nL, 250, [mf(38)], [.03], .06))
def tent_new():
 d = .55; t = T(d); n = len(t); x = R.standard_normal(n)
 sweep = np.interp(t, [0, .12, .2, d], [350, 2600, 900, 400])
 wh = svf_bp(x, sweep, 3) * np.interp(t, [0, .1, .13, .2, d], [0, .5, .8, .2, 0])
 crack = np.zeros(n); i0 = int(.125 * SR); cl = int(.012 * SR)
 crack[i0:i0 + cl] = hp(R.standard_normal(cl), 1800) * np.linspace(1, 0, cl) ** 2 * 1.4
 body = np.zeros(n); th = thump(150, .22, .9, 55); body[i0:i0 + len(th)] += th[:n - i0]
 sq = svf_bp(R.standard_normal(n), 500 + 350 * np.sin(2 * np.pi * 13 * t), 6) * np.interp(t, [0, .14, .2, .45, d], [0, 0, .5, .15, 0])
 y = wh * .7 + crack + body + sq * .6
 for k in range(4): put_m(y, bubble(.12, R.uniform(700, 1300)), .2 + k * .05)
 return verb(y, ir(1.2, .25, 4000, 5), .22)
def put_m(y, x, t0):
 i = int(t0 * SR); n = min(len(x), len(y) - i); y[i:i + n] += x[:n]
def tent_old():
 f = mf(50); a = .063; d = .252; t = T(a + d + .05)
 s = np.sin(2 * np.pi * f * t) + .32 * np.sin(4 * np.pi * f * t) + .1 * np.sin(6 * np.pi * f * t) * np.minimum(1, (a + d) * .8 / (a + d))
 e = np.where(t < a, t / a, np.exp(np.log(1e-4) * (t - a) / d)); e[t > a + d] = 0
 s = lp(s * e, 700, 2) * .06
 return np.concatenate([s, np.zeros(int(.25 * SR))])
def nova():
 d = 1.6; n = int(d * SR); y = np.zeros(n)
 put_m(y, thump(120, .35, .6, 50), 0)
 put_m(y, hp(R.standard_normal(int(.08 * SR)), 1200) * dec(int(.08 * SR), .02) * .5, 0)
 t2 = .32
 put_m(y, thump(110, 1.3, 1.0, 32), t2)
 rn = lp(R.standard_normal(n), 420, 4) * np.interp(T(d), [0, t2, t2 + .02, d], [0, 0, 1, 0]) ** 1.5 * 2.2
 y += rn
 put_m(y, hp(R.standard_normal(int(.1 * SR)), 900) * dec(int(.1 * SR), .03) * .7, t2)
 cr = bp(R.standard_normal(int(.5 * SR)), 180, 700) * dec(int(.5 * SR), .12) * 1.4; put_m(y, cr, t2)
 for k in range(26): put_m(y, bubble(.12, R.uniform(500, 1600)), t2 + .05 + R.exponential(.25))
 return verb(y, ir(2.5, .7, 3000, 9), .35)
if __name__ == '__main__':
 out = sys.argv[1] if len(sys.argv) > 1 else 'art/au'
 os.makedirs(out, exist_ok=True)
 tent_old()
 save(tent_new(), f'{out}/sfx_tent.mp3', '96k', True)
 save(nova(), f'{out}/sfx_nova.mp3', '96k', True)
 save(title_rlyeh(), f'{out}/title.mp3', '128k', loop=True)
 save(rlyeh_bgm(), f'{out}/bgm_rlyeh.mp3', '128k', loop=True)
 json.dump({'loop': J}, open(f'{out}/au.json', 'w'))
