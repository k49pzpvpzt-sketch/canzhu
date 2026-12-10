import numpy as np, sys
F=np.float32
from PIL import Image, ImageFilter
SS = 3
CW, CH = 320, 192
AX, AY = 18, 96
FULL = 268.0
R0 = 18.5
NF = 8
PAL = {
 'n': dict(back=(48,104,88), mid=(96,158,132), belly=(222,176,186), rim=(170,226,200),
      outline=(10,20,18), cup=(150,96,128), cupin=(70,36,62), cuprim=(246,212,220), spot=(30,70,60), glow=None),
 'ev': dict(back=(30,120,104), mid=(58,196,162), belly=(214,190,214), rim=(150,255,226),
      outline=(8,26,24), cup=(110,64,120), cupin=(60,230,190), cuprim=(226,200,224), spot=(16,70,60), glow=(58,216,176)),
}
KEYS = [
 (0.40, -0.25, 30.0, 0.8, 0.0),
 (0.70, -0.30, 18.0, 1.0, 0.8),
 (0.94, -0.32, 6.0, 1.0, 1.6),
 (1.00, -0.20, -2.0, 0.4, 2.4),
 (1.00,  0.00, 9.0, -0.3, 3.2),
 (0.90,  0.05, 17.0, -0.5, 4.0),
 (0.70,  0.00, 24.0, -0.3, 4.8),
 (0.46, -0.05, 30.0, 0.0, 5.6),
]
def spine(lf, a0, tipc, midb, ph, n=360):
 L = FULL*lf
 s = np.linspace(0, 1, n)
 k = midb*1.2*np.sin(np.pi*s) + tipc*s**3.2 + 0.9*np.sin(6.0*s - ph)*s
 th = a0 + np.cumsum(k)/n
 ds = L/n
 x = np.cumsum(np.cos(th))*ds; y = np.cumsum(np.sin(th))*ds
 x -= x[0]; y -= y[0]
 r = R0*(1-0.9*s)**0.95 + 1.0
 r *= 0.75 + 0.25*min(1, lf/0.9)
 return x, y, th, r, s
def noise(w, h, seed, blur):
 rng = np.random.default_rng(seed)
 im = Image.fromarray((rng.random((h, w))*255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(blur))
 a = np.asarray(im).astype(F)/255
 return (a-a.mean())/(a.std()+1e-6)
def render(fi, pal):
 lf, a0, tipc, midb, ph = KEYS[fi]
 x, y, th, r, s = spine(lf, a0, tipc, midb, ph)
 W, H = CW*SS, CH*SS
 cx = (AX + x)*SS; cy = (AY + y)*SS; rr = r*SS
 tx, ty = np.cos(th), np.sin(th)
 yy, xx = np.mgrid[0:H, 0:W].astype(F)
 best = np.full((H, W), 9.0, F)
 dpx = np.full((H, W), 1e9, F)
 bi = np.zeros((H, W), np.int32)
 for i in range(len(x)):
  R = rr[i] + 8*SS
  x0, x1 = int(max(0, cx[i]-R)), int(min(W, cx[i]+R+1))
  y0, y1 = int(max(0, cy[i]-R)), int(min(H, cy[i]+R+1))
  if x0 >= x1 or y0 >= y1: continue
  dx = xx[y0:y1, x0:x1]-cx[i]; dy = yy[y0:y1, x0:x1]-cy[i]
  d = np.sqrt(dx*dx+dy*dy)
  dn = d/rr[i]
  sub = best[y0:y1, x0:x1]
  m = dn <= sub + 0.25*(dn < 1)
  m &= (dn < sub) | (dn < 1)
  sub[m] = dn[m]; bi[y0:y1, x0:x1][m] = i
  dp = dpx[y0:y1, x0:x1]; e = d-rr[i]; mm = e < dp; dp[mm] = e[mm]
 inside = best < 1
 i = bi
 dxv = xx-cx[i]; dyv = yy-cy[i]
 v = (-ty[i]*dxv + tx[i]*dyv)/rr[i]
 v = np.clip(v, -1, 1)
 sp = s[i]
 back = np.array(pal['back'], F); mid = np.array(pal['mid'], F); bel = np.array(pal['belly'], F)
 t = np.clip((v+1)/2, 0, 1)[..., None]
 col = np.where(t < 0.45, back + (mid-back)*(t/0.45), mid + (bel-mid)*np.clip((t-0.45)/0.25, 0, 1)**0.8)
 nz = noise(W, H, 7, 5*SS)
 nz2 = noise(W, H, 11, 1.6*SS)
 spot = np.clip((nz - 0.6)*1.8, 0, 1)*np.clip(-v+0.3, 0, 1)
 col = col*(1-spot[..., None]*0.55) + np.array(pal['spot'], F)*spot[..., None]*0.55
 col *= (1 + 0.06*nz2)[..., None]
 band = 0.5+0.5*np.sin(sp*FULL*lf/7.0*2*np.pi/2.2)
 col *= (1 - 0.05*band)[..., None]
 nzc = np.sqrt(np.clip(1-best**2, 0, 1))
 nxl = -ty[i]*v; nyl = tx[i]*v
 L = np.array([-0.35, -0.45, 0.82]); L /= np.linalg.norm(L)
 lam = np.clip(nxl*L[0] + nyl*L[1] + nzc*L[2], 0, 1)
 shade = 0.55 + 0.6*lam
 shade = shade + 0.28*np.clip((v-0.1)/0.5,0,1)
 col *= shade[..., None]
 hv = np.array([L[0], L[1], L[2]+1]); hv /= np.linalg.norm(hv)
 spec = np.clip(nxl*hv[0]+nyl*hv[1]+nzc*hv[2], 0, 1)**28
 col += (spec*150)[..., None]
 rim = np.clip((best-0.72)/0.28, 0, 1)**2*np.clip(-v, 0, 1)
 col = col*(1-rim[..., None]*0.45) + np.array(pal['rim'], F)*rim[..., None]*0.45
 Lp = FULL*lf
 cups = []
 pos = 0.07
 k = 0
 while pos < 0.95:
  j = int(pos*(len(s)-1))
  rad = r[j]*0.38
  off = 0.50 if k % 2 == 0 else 0.80
  nx_, ny_ = -ty[j], tx[j]
  ccx = (AX + x[j] + nx_*off*r[j])*SS; ccy = (AY + y[j] + ny_*off*r[j])*SS
  cups.append((ccx, ccy, rad*SS*(1.0 if off < 0.6 else 0.8), off, j))
  step = (rad*1.55)/Lp
  pos += max(step, 0.018)
  k += 1
 cuprim = np.array(pal['cuprim'], F); cup = np.array(pal['cup'], F); cupin = np.array(pal['cupin'], F)
 emis = np.zeros((H, W), F)
 for (ccx, ccy, cr, off, j) in cups:
  if cr < 1.2*SS*0.5: continue
  x0, x1 = int(max(0, ccx-cr-3)), int(min(W, ccx+cr+4)); y0, y1 = int(max(0, ccy-cr-3)), int(min(H, ccy+cr+4))
  if x0 >= x1 or y0 >= y1: continue
  dx = xx[y0:y1, x0:x1]-ccx; dy = yy[y0:y1, x0:x1]-ccy
  ax_, ay_ = tx[j], ty[j]
  u1 = dx*ax_+dy*ay_; u2 = -dx*ay_+dy*ax_
  sq = 0.75 if off < 0.6 else 0.55
  d = np.sqrt(u1**2 + (u2/sq)**2)/cr
  own = (np.abs(bi[y0:y1, x0:x1]-j) < 40) & inside[y0:y1, x0:x1]
  c = col[y0:y1, x0:x1]
  m1 = (d < 1) & own
  lit = np.clip(0.75 - 0.35*(u2/(cr+1e-6)), 0.3, 1.1)
  rimc = cuprim*lit[..., None]*shade[y0:y1, x0:x1, None]*1.05
  edge = (d > 0.88) & m1
  c[edge] = (c[edge]*0.35 + np.array(pal['outline'], F)*0.65)
  mr = (d <= 0.88) & (d > 0.52) & m1
  c[mr] = rimc[mr]
  mc = (d <= 0.52) & m1
  depth = np.clip(d/0.52, 0, 1)
  inner = cupin*(1-depth[..., None]) + cup*depth[..., None]
  c[mc] = inner[mc]
  if pal['glow'] is not None:
   e = emis[y0:y1, x0:x1]; e[mc] = np.maximum(e[mc], (1-depth[mc])*0.9)
  hl = (np.sqrt((u1+0.25*cr)**2+((u2+0.35*cr)/sq)**2)/cr < 0.16) & m1
  c[hl] = c[hl]*0.4 + 255*0.6
 col = np.clip(col, 0, 255)
 ow = 2.0*SS
 outl = (~inside) & (dpx < ow)
 idark = np.clip((best-0.86)/0.14, 0, 1)*inside
 col = col*(1-idark[..., None]*0.5) + np.array(pal['outline'], F)*idark[..., None]*0.5
 rgb = np.where(outl[..., None], np.array(pal['outline'], F), col)
 a = np.where(inside, 1.0, 0.0)
 a = np.where(outl, np.clip(1-(dpx-ow+SS)/SS, 0, 1), a)
 bf = np.clip((sp*FULL*lf - 4)/16.0, 0, 1)
 a = a*np.where(inside | outl, 0.15+0.85*bf, 1)
 out = np.dstack([rgb, a*255]).astype(F)
 if pal['glow'] is not None:
  g = Image.fromarray(np.clip(emis*255, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(2.2*SS))
  gl = np.asarray(g).astype(F)/255*1.6
  gc = np.array(pal['glow'], F)
  out[..., :3] = out[..., :3] + gc*np.clip(gl, 0, 1)[..., None]*(out[..., 3:]/255)
  sil = Image.fromarray((a*255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(4*SS))
  au = np.asarray(sil).astype(F)/255*0.45
  aa = out[..., 3]/255
  na = aa + au*(1-aa)
  out[..., :3] = (out[..., :3]*aa[..., None] + gc*(au*(1-aa))[..., None])/np.maximum(na, 1e-6)[..., None]
  out[..., 3] = na*255
 out[..., :3] = np.clip(out[..., :3], 0, 255)
 pm = out.copy(); pm[..., :3] *= pm[..., 3:]/255
 im = Image.fromarray(pm.astype(np.uint8), 'RGBA').resize((CW, CH), Image.LANCZOS)
 arr = np.asarray(im).astype(F)
 al = arr[..., 3:]
 arr[..., :3] = np.where(al > 0, arr[..., :3]*255/np.maximum(al, 1), 0)
 return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), 'RGBA'), 0
if __name__ == '__main__':
 outdir = sys.argv[1]
 for name, pal in PAL.items():
  sheet = Image.new('RGBA', (CW*NF, CH), (0, 0, 0, 0))
  for f in range(NF):
   im, bb = render(f, pal)
   sheet.paste(im, (f*CW, 0))
  fn = 'tent' if name == 'n' else 'tent_ev'
  sheet.save(f'{outdir}/{fn}.png')
