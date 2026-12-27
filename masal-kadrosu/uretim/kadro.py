"""Kadro: beş özgün karakterin tasarımı. Kullanım: python kadro.py [ad ...] [--hizli] [--cikti klasör]"""
import sys, time
from karakter import *

GOLD = dict(color=lin('#f3c268'), rough=.20, metal=1., extras=dict(env=1.5))
SILVER = dict(color=lin('#eae6f2'), rough=.16, metal=1., extras=dict(env=1.5))


def spark(im, d, w, h, r, seed, y0=.05, y1=1, big=0, col='#ffffff', bias=.5):
    """kumaşa serpilen parıltı noktaları"""
    for _ in range(d):
        y = y0 + (y1 - y0) * r.random() ** bias; im.dot(r.random(), y, r.uniform(.8, 2.6), col, int(r.uniform(150, 255)))
    for _ in range(big):
        x, y = r.random(), y0 + (y1 - y0) * r.random() ** bias; R = r.uniform(7, 15) / 1024; q = im.h / im.w
        im.poly([(x + np.cos(a) * R * (1 if i % 2 == 0 else .20) * q, y + np.sin(a) * R * (1 if i % 2 == 0 else .20) * (1.35 if i % 4 == 2 or i % 4 == 0 and i % 8 in (2, 6) else 1)) for i, a in enumerate(np.arange(8) * np.pi / 4)], col, 255)


def sureyya():
    """Yıldız haritacısı: gece göğü eteği, uzun eldivenler, yıldızlı pelerin, yörünge halkalı taç"""
    s = Doll('Süreyya', eyes=('#c3b0f2', '#4a3a98'),
             face=dict(cheek=.038, lips=dict(fu=1.05, fl=1.05)),
             makeup=dict(skin='#f2cdb9', blush='#ea8f8c', shade='#cc9680', dark='#6f4038', shadow='#9a78bb', shadow2='#54357f', shine='#ffe4f4', lash='#1a1018', brow='#54425c', lip='#d0506c', lip2='#f59cb2', lipd='#9c3050', oje='#6a4fb0'))
    s.head(); B = s.body
    # etek
    r = np.random.default_rng(8); c = Cloth(2048, 1024).grad([(0, '#171a48'), (.30, '#232668'), (.62, '#4b3c9c'), (.86, '#9a6cc8'), (1, '#e3a8dc')], .05, 3)
    for k in range(9):                                                 # uydurma takımyıldızlar
        x0 = (k + .2) / 9; P = [(x0 + .013 * i + r.uniform(-.004, .004), .52 + .16 * r.random()) for i in range(6)]
        c.line(P[:5], '#cfc6ff', 2, 150); c.line([P[2], P[5]], '#cfc6ff', 2, 150)
        for i, (x, y) in enumerate(P): R = (.012 if i % 2 else .019); c.poly([(x + np.cos(a) * R * .5 * (1 if j % 2 == 0 else .22), y + np.sin(a) * R * (1 if j % 2 == 0 else .22)) for j, a in enumerate(np.arange(8) * np.pi / 4)], '#ffffff', 255)
    spark(c, 2600, 0, 0, r, 1, .03, 1, 46, '#f3ecff', .62); im = c.out()
    glit = im.getchannel('A'); 
    s.mat('gece', rough=.42, tex=(im.convert('RGB'), 'JPEG', 90), double=True, ext=dict(KHR_materials_sheen=dict(sheenColorFactor=[.25, .2, .5], sheenRoughnessFactor=.4)), extras=dict(sim=.55, simSik=2.2, simAlt=1.0, simUst=.25, simY=[.05, .95], simRenk='#e9dcff'))
    prof = [(0, .088), (.10, .150), (.30, .262), (.60, .415), (.85, .545), (1, .625)]
    et, P = skirt(B, prof, n=9, amp=.105, seed=3, back=.16); a = (et[3][:, 0] - .5) * TAU; t = et[3][:, 1]
    w = s.rig('etek', P, et[3].reshape(*P.shape[:2], 2)); s.add('etek', et, 'gece', w(et[0], a, t))
    # simli tül kat
    s.mat('tul', color=lin('#c9b2f5'), rough=.5, alpha='BLEND', opacity=.20, double=True, extras=dict(sim=1.3, simSik=1.5, simAlt=1.0, simUst=.3, simY=[.05, .95], golge=0))
    tl, P2 = skirt(B, [(q, x * 1.045 + .010 * (q > 0)) for q, x in prof], n=13, amp=.085, seed=9, back=.2, rows=34, cols=132); a = (tl[3][:, 0] - .5) * TAU; s.add('tul', tl, 'tul', w(tl[0], a, tl[3][:, 1]))
    s.mat('gumus', **SILVER); rim = edge(P, r=.0045); ang = np.arctan2(rim[0][:, 0], rim[0][:, 2]); s.add('biye', rim, 'gumus', w(rim[0], ang, np.ones(len(ang))))
    # korse: kalp yaka, önde V bel
    def top(p): x = np.abs(p[:, 0]); fr = sstep(-.02, .03, p[:, 2]); return mix(1.232 + .02 * sstep(.03, .10, x), 1.236 + .034 * gauss(x - .058, .036) + .022 * sstep(.085, .118, x), fr)
    low = lambda p: 1.046 - .050 * sstep(.0, .06, p[:, 2]) * np.clip(1 - np.abs(p[:, 0]) / .075, 0, 1)
    ko, L = shell(s.torso, .0052, lambda p: np.minimum(top(p) - p[:, 1], p[:, 1] - low(p)), (-.2, .96, -.16), (.2, 1.33, .17), uvs=(1, 1))
    ck = Cloth(1024, 512).grad([(0, '#3a3590'), (.5, '#232668'), (1, '#171a48')]); r2 = np.random.default_rng(4); spark(ck, 420, 0, 0, r2, 2, 0, 1, 8, '#f3ecff', 1.4)
    s.mat('korse', rough=.36, tex=(ck.out().convert('RGB'), 'JPEG', 90), extras=dict(sim=.8, simSik=2.6, simRenk='#e9dcff', simAlt=1, simUst=.4, simY=[1.05, 1.25])); s.add('korse', ko, 'korse', 'gövde'); s.add('korse_biye', piping(L, .0024), 'gumus', 'gövde')
    # düşük omuz bandı
    band = lambda p: np.minimum(1.318 - .030 * sstep(.10, .0, np.abs(p[:, 0])) - .012 * sstep(0, -.08, p[:, 2]) - p[:, 1], p[:, 1] - (1.262 - .018 * sstep(.09, .0, np.abs(p[:, 0])) * (p[:, 2] > 0) - .03 * sstep(.12, .2, np.abs(p[:, 0]))))
    dr = lambda p: smin(s.torso(p), s.body.arm(p, False), .05) - .0022 * np.cos(p[..., 1] * 380 + 6 * np.abs(p[..., 0]))
    bd, L = shell(dr, .0125, band, (-.26, 1.16, -.16), (.26, 1.36, .17), .006, 5200); s.mat('omuz', color=lin('#6b56b8'), rough=.38, double=True, ext=dict(KHR_materials_sheen=dict(sheenColorFactor=[.5, .4, .8], sheenRoughnessFactor=.35)), extras=dict(sim=.55, simSik=2.8)); s.add('omuz', bd, 'omuz'); s.add('omuz_biye', piping(L, .0020), 'gumus')
    # eldiven
    ar = lambda p: s.body.arm(p); g0 = lambda p: np.where(p[:, 0] > 0, 1, -1)
    ed = lambda p: ((p - EL) @ norm(EL - SH)) + .055
    lo, hi = np.minimum(EL, _w := WR + hd * .19) - .07, np.maximum(EL + [0, .09, 0], _w) + .07
    gl, L = cached(('eldiven', s.bk, s.fast, LOD['k']), ['geo', 'vucut', 'elbise'], lambda: shell(ar, .0016, ed, lo, hi, .0032, 4200, .0009)); s.mat('eldiven', color=lin('#3a3488'), rough=.33, ext=dict(KHR_materials_sheen=dict(sheenColorFactor=[.45, .38, .8], sheenRoughnessFactor=.3)), extras=dict(sim=.30, simSik=2.8, simRenk='#e9dcff'))
    s.add('eldiven_L', gl, 'eldiven'); s.add('eldiven_R', mirror(gl), 'eldiven'); pg = piping(L, .0022); s.add('eb', pg, 'gumus'); s.add('eb2', mirror(pg), 'gumus')
    s.hide += [lambda p: np.where(np.abs(p[:, 0]) > .2, -((np.stack([np.abs(p[:, 0]), p[:, 1], p[:, 2]], 1) - EL) @ norm(EL - SH)) - .045, 1), lambda p: np.where(np.abs(p[:, 0]) < .2, np.maximum(p[:, 1] - top(p) + .012, .42 - p[:, 1]), 1)]
    # pelerin
    arc = (np.radians(98), np.radians(262)); rows, cols = 40, 72; aa = np.linspace(*arc, cols + 1); tt = np.linspace(0, 1, rows + 1) ** 1.1; Tt, A = np.meshgrid(tt, aa, indexing='ij'); q = (A - arc[0]) / (arc[1] - arc[0]) * 2 - 1
    X0, Y0, Z0 = np.sin(A) * .165, 1.322 - .022 * (1 - q ** 2), -.035 - .068 * np.sqrt(np.clip(1 - q ** 2, 0, 1)); y = Y0 + (.014 - Y0) * Tt; R = curve([(0, .10), (.25, .22), (.6, .50), (1, .80)])(Tt) * (1 + .05 * sstep(.1, .9, Tt) * folds(A, 15, 5)); g = sstep(0, .30, Tt)
    Pc = np.stack([mix(X0, np.sin(A) * R * .98, g), y, mix(Z0, np.cos(A) * R - .03, g)], -1); uvc = np.stack([(q + 1) / 2, Tt], -1); pc = grid(Pc, False, uvc)
    cc = Cloth(1024, 1024).grad([(0, '#5b49ad'), (.5, '#6f55b8'), (1, '#d79fe0')]); spark(cc, 1500, 0, 0, np.random.default_rng(12), 2, .05, 1, 60, '#ffffff', .7)
    s.mat('pelerin', rough=.45, tex=(cc.out().convert('RGB'), 'JPEG', 90), alpha='BLEND', opacity=.62, double=True, extras=dict(sim=1.1, simSik=1.6, simAlt=1.1, simUst=.25, simY=[.05, 1.2], golge=0))
    wc = s.rig('pelerin', Pc, uvc, K=5, joints=(.08, .38, .70, 1.0), arc=arc, parent='gogus', blend=(.02, .30), base=weights); s.add('pelerin', pc, 'pelerin', wc(pc[0], A.ravel(), Tt.ravel())); re = edge(Pc, r=.004, closed=False); s.add('pb', re, 'gumus', wc(re[0], np.interp(np.arange(len(re[0])) // 6, np.arange(cols + 1), aa), np.ones(len(re[0]))))
    # kemer, broş, kolye, küpe
    s.mat('tas', color=lin('#cdbcff'), rough=.04, metal=.25, emissive=lin('#6b54c9') * .25, extras=dict(env=2.2))
    bl, _ = loop_on(s.torso, (0, 1.047, 0), (0, 1, 0), .0075); s.add('kemer', tube(bl, .0046, closed=True), 'gumus', 'gövde')
    fz = lambda y, x=0.: radial(s.torso, y, np.arctan2(x, .1))
    s.add('bros', star((0, 1.292, fz(1.292) + .020), .021, .0085, (0, .15, 1.), k=8, sp=.55), 'gumus', 'gogus'); s.add('brostas', gem((0, 1.292, fz(1.292) + .025), .0075, (0, .15, 1.)), 'tas', 'gogus')
    s.add('beltas', gem((0, 1.030, fz(1.03) + .011), .0105, (0, 0, 1.), sy=1.3), 'tas', 'bel')
    nk, _ = loop_on(s.trunk, (0, 1.392, -.015), (0, 1, .62), .0022); s.add('kolye', tube(nk, .0013, sides=5, closed=True), 'gumus'); q = nk[np.argmax(nk[:, 2])]; s.add('kolyeyildiz', star(q + [0, -.013, .003], .011, .0045, (0, .3, 1.)), 'gumus', 'gogus')
    for sx in (1, -1):
        o = s.h(sx * .70, -.36, -.06); s.add('kupe', merge([torus(o + [0, -.004, 0], .0045, .0009, (0, 0, 1.)), star(o + [0, -.022, 0], .0125, .005, (sx * .5, 0, 1.)), tube(np.array([o + [0, -.030, 0], o + [0, -.052, 0]]), .0008), star(o + [0, -.058, 0], .0085, .0035, (sx * .5, 0, 1.))]), 'gumus', 'kafa')
    # topuklu
    s.mat('ayakkabi', color=lin('#b9a8f0'), rough=.22, metal=.35, extras=dict(sim=1.2, simSik=3))
    for sx in (1, -1): s.add('ayakkabi', cached(('topuk', s.bk, sx, LOD['k']), ['geo', 'vucut', 'elbise'], lambda: heels(B, sx)), 'ayakkabi')
    # saç: ortadan ayrık uzun dalgalar, uçları gümüş
    col = ramp([(0, '#2b1a4c'), (.32, '#45306f'), (.66, '#8a76b6'), (1, '#dcd6ee')], .13, '#bfaee6', .12); fl = s.field()
    hr = Hair(fl, 5); parted(hr, LONG(.05), col, w=.0150, wave=(.0190, 2.9, .3, .30))
    hc = cap(s.face, lambda x, y, z: np.where(z > .0, y - hairline(x), y + .45 + z * -.1), .020)
    s.hair(hr, [(hc, lin('#2b1a4c') * .5)], tip='#cbb6ff', shine=1.0)
    # yörünge halkalı taç
    for R, tilt, roll, cc_, k in ((1.02, -27, 8, .0032, 3), (1.13, -19, -11, .0022, 5)):
        N = rot('z', roll) @ rot('x', tilt) @ np.array([0, 1., 0]); C = s.h(0, .80, -.14); u = norm(np.cross(N, [1., 0, 0])); vv = np.cross(N, u); aa_ = np.linspace(0, TAU, 96, endpoint=False)
        ring = C + H * R * (np.cos(aa_)[:, None] * vv * .80 + np.sin(aa_)[:, None] * u * .98); s.add('halka', tube(ring, cc_, closed=True, up=N, sides=8), 'gumus', 'kafa')
        for i in range(k): j = int((i + .22 * k) / k * 96) % 96; s.add('gezegen', gem(ring[j], .0095 - .001 * i, norm(ring[j] - C), k=8), 'tas', 'kafa')
    fr = s.h(0, .765, .745); s.add('tacyildiz', star(fr, .030, .0105, (0, .35, 1.), k=8, sp=.5), 'gumus', 'kafa'); s.add('tactas', gem(fr + [0, .003, .008], .0105, (0, .35, 1.)), 'tas', 'kafa')
    s.skinmesh(); s.anims = s.moves(w=.375, y=.965, z=.09); return s


# ---------- ortak saç kalıpları ----------
def hairline(x, y0=.515, drop=.62, w=.66):
    return y0 - drop * np.clip(np.abs(x) / w, 0, 1.3) ** 2.6


def LONG(part=.1, ln=1.0):
    """omuzdan dökülen uzun saçın anahtar kılavuzları (sol yarı, +x)"""
    p = part
    return dict(
        front=[(p, .588, .700), (p + .12, .600, .706), (.36, .535, .632), (.530, .385, .475), (.645, .155, .310), (.705, -.17, .235), (.740, -.62, .245), (.755, -1.10, .330), (.760, -1.60, .520), (.700, -2.3, .82), (.600, -3.2, .90), (.520, -3.9 * ln, .84)],
        side=[(p, .930, .33), (p + .24, 1.00, .34), (.61, .83, .27), (.805, .44, .17), (.87, .0, .08), (.88, -.5, .02), (.87, -1.0, .06), (.90, -1.45, .22), (1.02, -1.95, .46), (1.08, -2.8, .66), (1.04, -3.5, .72), (.96, -4.1 * ln, .66)],
        ear=[(p, .985, .18), (.36, 1.05, .14), (.68, .87, .05), (.86, .47, -.08), (.93, .0, -.20), (.90, -.55, -.38), (.86, -1.1, -.58), (.86, -1.7, -.86), (.88, -2.5, -1.06), (.86, -3.4, -1.10), (.80, -4.5 * ln, -1.02)],
        back=[(p * .5, 1.04, -.28), (.28, 1.05, -.46), (.51, .84, -.75), (.64, .40, -1.00), (.67, -.15, -1.09), (.64, -.75, -1.04), (.61, -1.4, -1.06), (.60, -2.2, -1.18), (.58, -3.2, -1.22), (.52, -4.8 * ln, -1.14)],
        mid=[(-.02, 1.00, -.44), (-.02, .88, -.81), (-.03, .46, -1.11), (-.04, -.1, -1.20), (-.04, -.7, -1.14), (-.04, -1.4, -1.12), (-.04, -2.2, -1.22), (-.04, -3.2, -1.26), (-.04, -5.0 * ln, -1.18)])


DIPLIK = [[(.05, .528, .722), (.12, .640, .685), (.28, .755, .54), (.48, .72, .36), (.66, .52, .20), (.77, .20, .10), (.80, -.20, .05)],
          [(.24, .508, .676), (.33, .600, .600), (.47, .630, .43), (.63, .48, .26), (.75, .20, .13), (.80, -.12, .06), (.81, -.40, .02)],
          [(.42, .428, .560), (.50, .480, .465), (.61, .455, .31), (.72, .27, .18), (.785, -.02, .09), (.805, -.35, .03), (.81, -.62, .0)],
          [(.565, .300, .375), (.625, .315, .290), (.70, .22, .19), (.765, .02, .10), (.795, -.26, .04), (.805, -.55, .0), (.81, -.8, -.03)],
          [(.640, .020, .205), (.685, .035, .140), (.735, -.05, .07), (.775, -.25, .02), (.79, -.5, -.02), (.80, -.75, -.06), (.80, -1.0, -.1)]]


def parted(hr, K, col, sd=(6, 6, 5), w=.0135, n=((11, 12, 14), (16, 16, 18)), clump=((4, 5, 6), (6, 7, 8)), th=(.42, .46, .55), names='LR', taper=(.55, .55, .08), length=(.86, 1.0), **kw):
    """ayrık çizgisinin iki yanına; önden ve arkadan dökülen iki ayrı yüzeyde üçer kat tutam"""
    out = {}; sides = sd
    for sd in names:
        G = {}
        for k in ('front', 'side', 'ear', 'back', 'mid'):
            g = [list(p) for p in K[k]]
            if sd == 'R':
                x0 = g[0][0]; g = [[-p[0], p[1], p[2]] for p in g]; g[0][0] = x0
                if abs(x0) > .08 and k in ('front', 'side', 'ear'): g[1][0] = -abs(g[1][0]) * .45
            G[k] = g
        dp = Sheet([[(-x, y, z) for x, y, z in g] if sd == 'R' else g for g in DIPLIK]); hr.locks(dp, 22, w * .62, .34, lift=(.0005, .0025), color=col, seg=12, sides=5, taper=(.30, .5, .2), margin=.002)
        for q, (nm, ks, us, cu) in enumerate((('on', ('front', 'side'), None, [.12, .88]), ('arka', ('ear', 'back', 'mid'), [0, .55, 1], [.08, .72]))):
            sh = Sheet([G[k] for k in ks], us=us); key = nm + sd; out[key] = sh; hr.chainset(key, sh, cu)
            for j, (wd, lf) in enumerate(((w, (.001, .004)), (w * .70, (.005, .010)), (w * .32, (.009, .015)))):
                hr.locks(sh, n[q][j], wd, th[j], key, lift=lf, color=col, clump=clump[q][j], sides=sides[j], length=(length[0] - .05 * j, length[1]), taper=taper, **kw)
    return out


# ---------- ortak giysi yardımcıları ----------
def skirtw(s, name, P, uv, **kw):
    """etek zincirlerini kurar; parçayı yüksekliğe ve açıya göre bağlayan ekleyici döner"""
    w = s.rig(name, P, uv[3].reshape(*P.shape[:2], 2), **kw); y0, y1 = P[0, :, 1].mean(), P[-1, :, 1].mean()
    return lambda nm, part, mat, **k: s.add(nm, part, mat, w(part[0], np.arctan2(part[0][:, 0], part[0][:, 2]), np.clip((y0 - part[0][:, 1]) / (y0 - y1), 0, 1)), **k)


def sweet(p, c=1.232, peak=.034, side=.022, back=1.236):
    """kalp yaka üst çizgisi"""
    x = np.abs(p[:, 0]); return mix(back + .02 * sstep(.03, .10, x), c + .004 + peak * gauss(x - .058, .036) + side * sstep(.085, .118, x), sstep(-.02, .03, p[:, 2]))


def bodice(s, top, low, mat, trim, off=.0052, r=.0022, target=5200):
    ko, L = shell(s.torso, off, lambda p: np.minimum(top(p) - p[:, 1], p[:, 1] - low(p)), (-.2, .94, -.16), (.2, 1.42, .17), target=target)
    s.add('korse', ko, mat, 'gövde')
    if trim: s.add('korse_biye', piping(L, r), trim, 'gövde')
    return ko, L


def cover(s, top, knee=.42):
    """giysi altında kalan teni kaldırır"""
    s.hide.append(lambda p: np.where(np.abs(p[:, 0]) < .2, np.maximum(p[:, 1] - top(p) + .012, knee - p[:, 1]), 1))


def cuff(s, sx, t, off, w, mat, r=None):
    """kolda t (0 dirsek, 1 bilek; eksi: üst kol) yerinde bilezik"""
    c, d = (mix(EL, WR, t), WR - EL) if t >= 0 else (mix(EL, SH, -t), EL - SH); L, D = loop_on(lambda p: s.body.arm(p), c, d, off, 36, .08); d = norm(d); n = len(L)
    P = np.stack([L + d * a + D * b for a, b in ((-w, 0), (-w, .0022), (w, .0022), (w, 0))], 0); P = np.concatenate([P, P[:, :1]], 1); m = grid(P, True); v, f, nr, uv = m
    q = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); c0 = v[f[:, 0]] - c
    if (q * c0).sum() < 0: m = (v, f[:, ::-1], nr, uv)
    if (nr * (v - c)).sum() < 0: m = (m[0], m[1], -nr, uv)
    s.add('bilezik', m if sx > 0 else mirror(m), mat)
    for e in (-w, w): k = tube(L + d * e + D * .0016, .0016, sides=6, closed=True, up=D); s.add('bilezik', k if sx > 0 else mirror(k), mat)
    return L, D


def necklace(s, mat, y=1.392, tilt=.62, r=.0014, off=.0022):
    nk, D = loop_on(s.trunk, (0, y, -.015), (0, 1, tilt), off); s.add('kolye', tube(nk, r, sides=5, closed=True), mat, 'gövde'); i = np.argsort(-nk[:, 2]); return nk[i[0]], nk, D


def ears(s, fn):
    for sx in (1, -1): s.add('kupe', fn(s.h(sx * .70, -.36, -.06), sx), 'altin' if 'altin' in s.mats else 'gumus', 'kafa')


def scalp(s, col, y0=.515, back=.45):
    return [(cap(s.face, lambda x, y, z: np.where(z > .0, y - hairline(x, y0), y + back + z * -.1), .020), lin(col) * .5)]


def shoes(s, color, **kw):
    s.mat('ayakkabi', color=lin(color), rough=.22, metal=kw.pop('metal', .25), extras=dict(sim=1.0, simSik=3) | kw)
    for sx in (1, -1): s.add('ayakkabi', cached(('topuk', s.bk, sx, LOD['k']), ['geo', 'vucut', 'elbise'], lambda: heels(s.body, sx)), 'ayakkabi')


# ---------- NAR ----------
def nar():
    """Nar bahçesinin bekçisi: tane tane payetli balık etek, nar çiçeği katları, çanak yapraklı altın taç, bulut gibi bukleler"""
    s = Doll('Nar', eyes=('#e8a14a', '#5a2310'),
             face=dict(cheek=.042, W=[(-.985, .10), (-.93, .185), (-.86, .262), (-.76, .345), (-.62, .446), (-.46, .540), (-.3, .606), (-.14, .645), (.02, .656), (.2, .658)], nose=dict(y=-.338, tip=.142, width=1.16, bridge=.90), lips=dict(y=-.608, w=.208, up=.066, lo=.092, fu=1.22, fl=1.18, smile=.050, bow=.010),
                       brow=[(-.165, .228, .026), (-.10, .266, .033), (.0, .300, .033), (.095, .322, .026), (.185, .304, .015), (.262, .250, .002)]),
             makeup=dict(skin='#a86a4c', blush='#c4513f', shade='#7a4530', dark='#38170f', shadow='#b8632f', shadow2='#5a1a28', shine='#ffd489', glow='#ffd9ae', lash='#130a0c', brow='#22110f', lip='#a8223f', lip2='#e0526a', lipd='#6b1029', oje='#e0b050', blush_a=.42))
    s.head(); B = s.body; s.mat('altin', **GOLD); fl = s.field()
    # taneli balık etek
    sc, sn = seeds_tex(); s.mat('tane', rough=.20, tex=(sc, 'JPEG', 90), normal=(sn, 'JPEG', 90), nscale=.8, double=True, ext=dict(KHR_materials_clearcoat=dict(clearcoatFactor=.7, clearcoatRoughnessFactor=.12)), extras=dict(sim=.35, simSik=1.6, simRenk='#ffd0b0', simAlt=.6, simUst=1))
    et, P = skirt(B, [(0, .085), (.10, .128), (.30, .132), (.50, .112), (.60, .118), (.75, .200), (1, .400)], n=8, amp=.05, seed=2, start=.55, rows=40, cols=120, ease=.007); put = skirtw(s, 'etek', P, et, K=10, joints=(.06, .50, .75, 1.0), blend=(.05, .48)); put('etek', et, 'tane')
    # nar çiçeği katları: sivri uçlu yapraklar
    def petals(top, bot, r0, r1, n, amp, d, seed, rot_=0, bulge=.0): 
        hem = lambda A: d * (np.abs(np.sin((A + rot_) * n / 2)) ** 1.5 - .45); return skirt(B, [(0, r0), (.18, r0 + (r1 - r0) * .24), (.45, r0 + (r1 - r0) * .55 + bulge), (.75, r0 + (r1 - r0) * .82 + bulge * .6), (1, r1)], top=top, bottom=bot, n=n, amp=amp, seed=seed, hem=hem, rows=26, cols=n * 14, start=.05)
    def cloth(a, b, rim): c = Cloth(1024, 512).grad([(0, a), (.45, a), (.955, b), (.956, rim), (1, rim)]); c.dg.rectangle((0, int(.956 * c.h), c.w, c.h), fill=255); return c
    for i, (top, bot, r0, r1, n, d, a, b) in enumerate(((.560, .040, .120, .520, 11, .17, '#d8433a', '#ff8a5c'), (.640, .245, .117, .420, 10, .16, '#b81f3a', '#f2604a'), (.735, .420, .122, .310, 9, .14, '#94142f', '#d8383f'))):
        pt, Pp = petals(top, bot, r0, r1, n, .035, d, 5 + i, i * .4, .02); c = cloth(a, b, '#f3c268'); s.mat(f'yaprak{i}', rough=1, metal=1, tex=(c.out().convert('RGB'), 'JPEG', 90), mr=(c.metal(.36), 'JPEG', 88), double=True, ext=dict(KHR_materials_sheen=dict(sheenColorFactor=[.9, .35, .25], sheenRoughnessFactor=.35)), extras=dict(sim=.45, simSik=2.2, simRenk='#ffe2c4')); put(f'kat{i}', pt, f'yaprak{i}'); e = edge(Pp, r=.0026); put('altinkenar', e, 'altin')
    # korse ve göğüste taç yaprakları
    top = lambda p: sweet(p, 1.236, .030, .020, 1.225); low = lambda p: 1.040 + 0 * p[:, 1]; ko, L = bodice(s, top, low, 'tane', 'altin')
    s.mat('petal', color=lin('#e24a3f'), rough=.36, double=True, ext=dict(KHR_materials_sheen=dict(sheenColorFactor=[1., .5, .4], sheenRoughnessFactor=.3)), extras=dict(sim=.4, simSik=2.6, simRenk='#ffe2c4'))
    up_ = lambda p: smin(s.torso(p), B.arm(p, False), .05); out = []
    for row, (y0, m, Lp, Wp, tilt, off) in enumerate(((1.262, 24, .074, .031, .22, .010), (1.286, 22, .066, .030, .42, .016))):
        a = np.linspace(-np.pi, np.pi, 90, endpoint=False); R = radial(up_, y0 - .012 * np.cos(a), a, .32, 130); pts = np.stack([np.sin(a) * R, y0 - .012 * np.cos(a) - .010 * sstep(.13, .2, np.abs(np.sin(a) * R)), np.cos(a) * R], 1); q = resample(pts, m, True, False); q = np.roll(q, row, 0)
        for i, c in enumerate(q):
            if abs(c[0]) > .118: continue
            o = norm(np.array([c[0] * .55, 0, c[2]])); d = norm(np.array([0, -1., 0]) * (1 - .55 * tilt) + o * tilt); out.append(leaf(c + o * (off - .004) + [0, .012, 0], d, o + np.array([0, .8 * tilt, 0]), Lp, Wp, .14, .22, 9, 7))
    s.add('gogus_yaprak', merge(out), 'petal', 'gövde'); cover(s, top); out = []; Ta = norm(EL - SH); F1 = norm(np.array([0, 0, 1.]) - Ta * Ta[2]); S1 = np.cross(Ta, F1)
    for row, (t_, R_, m, L_, W_, fl_) in enumerate(((.40, .0410, 9, .084, .0250, .14), (.27, .0430, 8, .074, .0250, .24))):
        for i in range(m): a = (i + .5 * row) / m * TAU; o = F1 * np.cos(a) + S1 * np.sin(a); out.append(leaf(mix(SH, EL, t_ - .06) + o * (R_ - .004), norm(Ta + o * fl_), o, L_, W_, .10, .24, 9, 7))
    kl = merge(out); s.add('kol_yaprak', kl, 'petal'); s.add('kol_yaprak', mirror(kl), 'petal'); [cuff(s, sx, -.79, .0030, .006, 'altin') for sx in (1, -1)]
    # kemer, taç, takılar
    s.mat('tas', color=lin('#d3122f'), rough=.03, metal=.15, emissive=lin('#7a0418') * .5, extras=dict(env=2.4)); bl, D = loop_on(s.torso, (0, 1.045, 0), (0, 1, 0), .0085); s.add('kemer', tube(bl, .0050, closed=True), 'altin', 'gövde')
    s.add('kemertas', merge([gem(bl[i] + D[i] * .004, .0062, D[i]) for i in range(0, 72, 6)]), 'tas', 'gövde')
    q, nk, D = necklace(s, 'altin', 1.388, .70, .0016); s.add('kolyetas', merge([gem(q + [0, -.016, .003], .0105, (0, .3, 1.), sy=1.35)] + [gem(nk[(np.argmax(nk[:, 2]) + k) % 72] + [0, -.006, .001], .0048, D[(np.argmax(nk[:, 2]) + k) % 72]) for k in (-9, -6, -3, 3, 6, 9)]), 'tas', 'gövde')
    ears(s, lambda o, sx: merge([torus(o + [0, -.004, 0], .0042, .0010, (0, 0, 1.)), ball(o + [0, -.024, 0], (.0110, .0120, .0110)), *[leaf(o + [0, -.013, 0], norm([np.sin(a) * .5, .9, np.cos(a) * .5]), (np.sin(a), 0, np.cos(a)), .011, .0036, .3) for a in np.arange(5) * TAU / 5]]))
    for sx in (1, -1): cuff(s, sx, .86, .0022, .010, 'altin'); cuff(s, sx, .74, .0022, .003, 'altin')
    shoes(s, '#d8a23f', metal=.6)
    # bukleli büyük saç
    col = ramp([(0, '#1f0f0d'), (.45, '#34140f'), (.78, '#6e1a26'), (1, '#b02a3c')], .16, '#7a2a22', .14); hr = Hair(fl, 9); K = CURLY(.14); parted(hr, K, col, w=.0125, n=((12, 13, 9), (18, 20, 12)), clump=((0, 0, 0), (0, 0, 0)), th=(.62, .66, .7), taper=(.5, .8, .25), length=(.80, 1.0), curl=(.0175, 5.6, .16), seg=36, sd=(5, 5, 4))
    s.hair(hr, scalp(s, '#1f0f0d'), tip='#ffb59a', shine=.85, rough=.5)
    cr = s.h(.0, .985, .16); R = rot('x', 14); out = [torus(cr, .050, .0050, R @ [0, 1., 0], 48), torus(cr + R @ [0, .010, 0], .049, .0022, R @ [0, 1., 0], 48)]
    for i in range(7):
        a = i / 7 * TAU; o = R @ np.array([np.sin(a), 0, np.cos(a)]); out.append(leaf(cr + o * .047, norm(R @ [0, 1., 0] + o * .28), o, .072 if i % 7 in (0,) else .060, .0225, .30, .18, 9, 5)); out.append(ball(cr + o * .047 + norm(R @ [0, 1., 0] + o * .5) * (.076 if i == 0 else .064) + o * .012, .0036, 10, 7))
    s.mat('altin2', **{**GOLD, 'double': True}); s.add('tac', merge(out), 'altin2', 'kafa'); s.add('tactas', merge([gem(cr + (o := R @ np.array([np.sin(a), 0, np.cos(a)])) * .054, .0068, o, sy=1.3) for a in (np.arange(7) + .5) / 7 * TAU]), 'tas', 'kafa')
    s.skinmesh(); s.anims = s.moves(w=.330, y=.955, z=.09, style=1, leg=.30); return s


def CURLY(part=.14):
    """geniş, hacimli bukleler"""
    p = part
    return dict(
        front=[(p, .592, .690), (p + .13, .690, .710), (.40, .690, .620), (.62, .520, .500), (.79, .220, .400), (.90, -.14, .340), (.95, -.60, .330), (.94, -1.05, .400), (.88, -1.5, .560), (.78, -2.0, .78), (.70, -2.6, .82)],
        side=[(p, .93, .33), (p + .25, 1.06, .36), (.66, .95, .32), (.93, .56, .24), (1.08, .08, .16), (1.14, -.45, .10), (1.14, -.95, .14), (1.10, -1.45, .32), (1.10, -1.95, .52), (1.02, -2.7, .62)],
        ear=[(p, .985, .18), (.36, 1.13, .16), (.72, 1.00, .06), (.99, .60, -.08), (1.14, .06, -.22), (1.19, -.52, -.34), (1.17, -1.05, -.50), (1.12, -1.6, -.80), (1.06, -2.2, -1.0), (.98, -2.9, -1.0)],
        back=[(p * .5, 1.04, -.28), (.30, 1.13, -.50), (.57, .95, -.84), (.76, .48, -1.14), (.83, -.12, -1.26), (.82, -.72, -1.26), (.78, -1.4, -1.24), (.74, -2.1, -1.26), (.68, -3.0, -1.22)],
        mid=[(-.02, 1.00, -.44), (-.02, .96, -.88), (-.03, .50, -1.24), (-.04, -.1, -1.36), (-.04, -.7, -1.34), (-.04, -1.4, -1.30), (-.04, -2.2, -1.30), (-.04, -3.1, -1.26)])


# ---------- ÇİNİ ----------
def cini():
    """Çini ustası: laleli kabarık etek, dilimli kobalt üst etek, çan kollar, çini dilimli taç, kâküllü dümdüz saç"""
    s = Doll('Çini', eyes=('#9fcbff', '#1d4aa6'),
             face=dict(cheek=.034, W=[(-.985, .10), (-.93, .190), (-.86, .276), (-.76, .364), (-.62, .464), (-.46, .552), (-.3, .613), (-.14, .646), (.02, .654), (.2, .656)], nose=dict(y=-.326, tip=.134, width=.92), lips=dict(y=-.598, w=.180, up=.062, lo=.084, fu=1.16, fl=1.10, smile=.044, bow=.016),
                       up=[(-.196, -.062), (-.170, -.016), (-.122, .040), (-.055, .082), (.025, .100), (.105, .093), (.170, .064), (.224, .036)], lo=[(-.196, -.062), (-.150, -.086), (-.08, -.109), (.01, -.118), (.095, -.100), (.164, -.046), (.224, .036)],
                       brow=[(-.160, .250, .022), (-.10, .274, .027), (.0, .294, .027), (.095, .300, .021), (.180, .284, .012), (.252, .246, .002)]),
             makeup=dict(skin='#f7dccd', blush='#f0919a', shade='#d2a08c', dark='#74443e', shadow='#6fa3cf', shadow2='#254a86', shine='#eef7ff', lash='#0f0f18', brow='#1d1c2a', lip='#d63a4e', lip2='#ff97a0', lipd='#9d1f36', oje='#1f56b5'))
    s.head(); B = s.body; s.mat('altin', **GOLD); fl = s.field(); K1, T1, M1, W1 = '#1746a6', '#1fa3a8', '#e6452f', '#fdfaf3'
    prof = [(0, .088), (.06, .170), (.18, .330), (.42, .520), (.72, .635), (1, .670)]; ring = lambda y: TAU * float(curve(prof)(y))
    c = Cloth(3072, 1536).grad([(0, W1), (1, W1)]); asp = lambda y: 1.22 / ring(y)
    def tulip(x, y, k, a, b, sway=0):
        c.q = asp(y); q = c.q; c.line([(x, y), (x + sway * .4 * q, y - k * .5), (x + sway * q, y - k)], T1, 5 * k / .2)
        for sg in (-1, 1): c.leaf(x, y, k * .92, k * .105, sg * 34, K1); c.leaf(x, y, k * .70, k * .055, sg * 34, T1); c.leaf(x + sway * .3 * q, y - k * .38, k * .42, k * .060, sg * 58, T1)
        X, Y = x + sway * q, y - k * .92
        for an, col, W in ((-24, a, .085), (24, a, .085), (0, b, .080)): c.leaf(X, Y, k * .55, k * W * 1.25, an, K1, 90); c.leaf(X, Y - k * .012, k * .50, k * W * 1.02, an, col, 90)
        for i in (-1, 0, 1): c.dot(X + i * k * .035 * q, Y - k * (.20 + .05 * (i == 0)), 4.2 * k / .2, W1)
    def karanfil(x, y, k, col, ang):                                    # karanfil
        c.q = asp(y); q = c.q
        for i in range(7): an = ang + (i - 3) * 21; c.leaf(x, y, k * .30, k * .052, an, K1, 70); c.leaf(x, y, k * .275, k * .040, an, col, 70)
        c.leaf(x + np.sin(np.radians(ang + 180)) * k * .10 * q, y - np.cos(np.radians(ang + 180)) * k * .10, k * .20, k * .05, ang, T1)
    N = 12
    for i in range(N):
        x = (i + .5) / N; q = asp(.8); 
        for sg in (-1, 1): c.line([(x, .845), (x + sg * .10 * q, .74), (x + sg * .165 * q, .645)], T1, 6); karanfil(x + sg * .172 * q, .63, .30, M1 if i % 2 else T1, sg * 16)
        tulip(x, .850, .215, M1 if i % 2 == 0 else K1, '#ff7a5c' if i % 2 == 0 else '#3f7fe0')
        tulip((i + 0) / N, .835, .105, T1, '#6fd0cd'); tulip((i + 0) / N, .50, .10, M1, '#ff7a5c'); 
    for i in range(16):
        for y, r in ((.36, 6), (.22, 5)): x = (i + (.5 if y > .3 else 0)) / 16; c.q = asp(y); [c.dot(x + dx * c.q, y + dy, r, K1 if (i + (y > .3)) % 2 else M1) for dx, dy in ((0, 0), (.011, .012), (-.011, .012))]
    c.poly([(0, .885)] + [(x, .885 - .030 * abs(np.sin(x * np.pi * N * 2)) ** .7) for x in np.linspace(0, 1, 600)] + [(1, .885), (1, 1), (0, 1)], K1)
    c.line([(x, .885 - .030 * abs(np.sin(x * np.pi * N * 2)) ** .7) for x in np.linspace(0, 1, 600)], '#f3c268', 5, 255)
    for i in range(N * 2):
        x = (i + .5) / (N * 2); c.q = asp(.95)
        for an in range(0, 360, 60): c.leaf(x, .934, .030, .0085, an, W1)
        c.dot(x, .934, 6, M1); c.leaf(i / (N * 2), .968, .070, .013, 0, T1); c.leaf(i / (N * 2), .966, .045, .007, 0, W1)
    c.line([(0, .985), (1, .985)], '#f3c268', 12, 255)
    im = c.out(2048, 1024); s.mat('cinili', rough=1, metal=1, tex=(im.convert('RGB'), 'JPEG', 90), mr=(c.metal(.34), 'JPEG', 88), double=True, ext=dict(KHR_materials_sheen=dict(sheenColorFactor=[.25, .28, .32], sheenRoughnessFactor=.35)), extras=dict(sim=.30, simSik=1.8, simAlt=1, simUst=.6))
    et, P = skirt(B, prof, n=12, amp=.045, seed=6, rows=40, cols=156); put = skirtw(s, 'etek', P, et); put('etek', et, 'cinili'); put('biye', edge(P, r=.0045), 'altin')
    # dilimli kobalt üst etek, önü açık
    ck = Cloth(2048, 1024).grad([(0, '#123a92'), (.6, '#1a4fb8'), (1, '#1f5ecb')]); r = np.random.default_rng(5)
    for i in range(15):
        for y, k in ((.86, .15), (.55, .12), (.28, .09)): x = (i + (.5 if y == .55 else 0)) / 15; ck.q = .66 / (TAU * float(curve([(0, .10), (.3, .345), (.65, .50), (1, .60)])(y))); [ck.leaf(x, y, k * .95, k * .15, an, '#f3c268', 255) for an in (-56, -28, 0, 28, 56)]; ck.dot(x, y + .012, 7, '#f3c268', 255)
    ck.line([(0, .985), (1, .985)], '#f3c268', 16, 255); o = ck.out(1536, 768); s.mat('kobalt', rough=1, metal=1, tex=(o.convert('RGB'), 'JPEG', 90), mr=(ck.metal(.30), 'JPEG', 88), double=True, ext=dict(KHR_materials_sheen=dict(sheenColorFactor=[.2, .35, .8], sheenRoughnessFactor=.3)), extras=dict(sim=.45, simSik=2.0, simRenk='#dcecff'))
    arc = (np.radians(34), np.radians(326)); op, Po = skirt(B, [(q, x + .006 + .012 * min(1, q * 8)) for q, x in prof], top=1.052, bottom=.500, n=12, amp=.045, seed=6, by_y=(1.050, .012), arc=arc, rows=28, cols=170, hem=lambda A: .050 * np.abs(np.cos((A - np.pi) * 5.5)) ** .8 - .26 * sstep(-.2, -1, np.cos(A))); put('ustetek', op, 'kobalt'); put('ub', edge(Po, r=.0034, closed=False), 'altin'); put('ub', edge(Po.transpose(1, 0, 2), 0, .0028, closed=False), 'altin'); put('ub', edge(Po.transpose(1, 0, 2), -1, .0028, closed=False), 'altin')
    # boyundan bağlı korse
    def top(p): x, y, z = np.abs(p[:, 0]), p[:, 1], p[:, 2]; fr = sstep(-.03, .02, z); lim = np.interp(x, [0, .036, .060, .105, .124, .2], [1.436, 1.432, 1.345, 1.275, 1.255, 1.250]); return mix(1.232 + .0 * x, lim, fr)
    low = lambda p: 1.044 - .040 * sstep(.0, .06, p[:, 2]) * np.clip(1 - np.abs(p[:, 0]) / .075, 0, 1)
    c2 = Cloth(1024, 1024).grad([(0, K1), (1, '#123a92')]); c2.q = .47 / .58
    def sprig(x, y, k, main):
        c2.line([(x, y), (x, y - k)], '#f3c268', 5, 255); [c2.leaf(x, y - k * f, k * .55, k * .075, sg * 38, W1) for f in (.02, .34) for sg in (-1, 1)]; [c2.leaf(x, y - k * .86, k * .46, k * w_, an, cl, g) for an, w_, cl, g in ((-22, .085, W1, 0), (22, .085, W1, 0), (0, .075, main, 0))]; c2.dot(x, y - k * .88, 7, '#f3c268', 255)
    sprig(.5, .90, .30, M1); [sprig(.5 + sg * .105, .86, .20, T1) for sg in (-1, 1)]; [sprig(.5 + sg * .20, .84, .15, M1) for sg in (-1, 1)]; [c2.dot(.5 + sg * .052, y_, 6, '#f3c268', 255) for sg in (-1, 1) for y_ in (.88, .80, .72, .64)]
    s.mat('korse', rough=1, metal=1, tex=(c2.out().convert('RGB'), 'JPEG', 90), mr=(c2.metal(.32), 'JPEG', 88), extras=dict(sim=.45, simSik=2.6)); ko, L = shell(lambda p: smin(s.torso(p), B.neck(p), .045), .0050, lambda p: np.minimum(top(p) - p[:, 1], p[:, 1] - low(p)), (-.2, .95, -.16), (.2, 1.44, .17), target=5600); s.add('korse', ko, 'korse', 'gövde'); s.add('korse_biye', piping(L, .0024), 'altin', 'gövde')
    nb, D = loop_on(B.neck, (0, 1.424, -.020), (0, 1, .22), .0055); s.add('yaka', tube(nb, .0055, .0105, closed=True, up=D), 'altin', 'gövde'); s.mat('tas', color=lin('#e23a2a'), rough=.04, metal=.1, emissive=lin('#7a1408') * .4, extras=dict(env=2.2)); s.mat('tas2', color=lin('#25b9bd'), rough=.04, metal=.1, emissive=lin('#0a4a50') * .5, extras=dict(env=2.2))
    s.add('yakatas', merge([gem(nb[i] + D[i] * .005, .0060, D[i]) for i in range(0, 72, 8)]), 'tas2', 'gövde'); cover(s, lambda p: np.minimum(top(p), 1.40)); fz = radial(s.torso, 1.30, 0.); s.add('gogustas', gem((0, 1.318, float(radial(s.trunk, 1.318, 0.)) + .010), .0105, (0, .35, 1.), sy=1.4), 'tas', 'gogus')
    # çan kollar
    s.mat('kol', color=lin('#f4f8ff'), rough=.45, alpha='BLEND', opacity=.62, double=True, extras=dict(sim=.8, simSik=2.0, golge=0)); sl, Ps, cen = sleeve([(0, .0405), (.25, .040), (.5, .046), (.78, .078), (1, .112)], -.52, .96, n=7, amp=.13, hem=lambda a: .035 * np.cos(a + np.pi)); W = top4(weights(cen))
    m = np.tile(np.arange(49), 2); s.add('kol', sl, 'kol', W); s.add('kol', mirror(sl), 'kol', top4(weights(cen * [-1, 1, 1])))
    for row, rr, mt in ((0, .0036, 'altin'), (-1, .0030, 'altin')):
        e = edge(Ps, row, rr); cc_ = np.repeat(cen.reshape(Ps.shape)[row][None, 0], len(e[0]), 0); s.add('kolb', e, mt, top4(weights(cc_))); s.add('kolb', mirror(e), mt, top4(weights(cc_ * [-1, 1, 1])))
    shoes(s, '#1f56b5')
    # kâküllü düz saç
    col = ramp([(0, '#0d0e18'), (.55, '#151a30'), (.80, '#1b4a70'), (1, '#25a7ad')], .12, '#22305c', .10); hr = Hair(fl, 11); K = LONG(.0, 1.10); parted(hr, K, col, w=.0150, n=((11, 12, 10), (17, 17, 14)), clump=((0, 0, 0), (0, 0, 0)), taper=(.6, .85, .35), length=(.97, 1.0), sd=(6, 5, 4), seg=22)
    bang = Sheet([[(x * .50, .945, .28), (x * .74, .930, .50), (x * .93, .770, .690 - .10 * abs(x)), (x, .500, .785 - .26 * abs(x) ** 1.7), (x * 1.03, .235 - .10 * abs(x) ** 2, .775 - .36 * abs(x) ** 1.8)] for x in (-.60, -.42, -.21, 0, .21, .42, .60)])
    for n_, w_, lf in ((24, .0078, (.001, .003)), (24, .0054, (.004, .007)), (18, .0026, (.007, .010))): hr.locks(bang, n_, w_, .40, lift=lf, color=ramp([(0, '#0d0e18'), (1, '#1a2140')], .12), seg=14, sides=5, taper=(.5, .75, .12), length=(.90, 1.0), margin=.003)
    for sx in (1, -1):
        sd = Sheet([[(sx * a, b, c_) for a, b, c_ in g] for g in ([(.42, .800, .44), (.585, .600, .46), (.665, .300, .42), (.690, -.10, .365), (.690, -.45, .345), (.680, -.74, .340)], [(.44, .840, .30), (.640, .620, .30), (.745, .280, .24), (.775, -.12, .20), (.770, -.48, .18), (.755, -.80, .18)])]); hr.locks(sd, 9, .0100, .42, lift=(.002, .008), color=ramp([(0, '#0d0e18'), (.7, '#18203c'), (1, '#1f6f8c')], .12), seg=18, sides=5, taper=(.5, .92, .55), length=(.95, 1.0), margin=.003)
    s.hair(hr, scalp(s, '#0d0e18'), tip='#a8c4ff', shine=1.05, rough=.42)
    # çini dilimli yelpaze taç
    s.mat('sirW', color=lin('#fbf7ee'), rough=.10, ext=dict(KHR_materials_clearcoat=dict(clearcoatFactor=1., clearcoatRoughnessFactor=.04))); s.mat('sirK', color=lin('#1c50b4'), rough=.10, ext=dict(KHR_materials_clearcoat=dict(clearcoatFactor=1., clearcoatRoughnessFactor=.04))); s.mat('sirT', color=lin('#1fa9ad'), rough=.10); s.mat('sirM', color=lin('#e6452f'), rough=.10)
    band = np.array([s.h(.815 * np.sin(a), .245 + .850 * np.cos(a), .235) for a in np.radians(np.linspace(-78, 78, 48))]); s.add('tac', tube(band, .0050, .0075, up=np.array([0, 0, 1.])), 'altin', 'kafa')
    arch = lambda w, h: [(-w, 0), (-w * 1.06, h * .30), (-w * .98, h * .55), (-w * .70, h * .78), (-w * .30, h * .92), (0, h * 1.06), (w * .30, h * .92), (w * .70, h * .78), (w * .98, h * .55), (w * 1.06, h * .30), (w, 0)]
    for i in range(9):
        a = np.radians((i - 4) * 14.2); hh = .066 - .0062 * abs(i - 4); w_ = .0140; c0 = s.h(.835 * np.sin(a), .245 + .870 * np.cos(a), .235); u = norm([np.sin(a), np.cos(a), .10]); d = norm([np.sin(a) * .25, .12, 1.])
        s.add('tac', plate(arch(w_, hh), c0, d, u, .0050), 'altin', 'kafa'); s.add('cini', plate(arch(w_ * .80, hh * .86), c0 + d * .0040 + u * .003, d, u, .0034), 'sirW' if i % 2 == 0 else 'sirK', 'kafa')
        q = c0 + d * .0078 + u * hh * .14
        for an, mt in ((-26, 'sirK' if i % 2 == 0 else 'sirW'), (26, 'sirK' if i % 2 == 0 else 'sirW'), (0, 'sirM')): R = np.radians(an); sd_ = np.cross(u, d); s.add('cini', leaf(q, u * np.cos(R) + sd_ * np.sin(R), d, hh * .52, .0036, .02, -.3, 7, 5), mt, 'kafa')
        s.add('tac', ball(c0 + u * hh * 1.10 + d * .002, .0040, 10, 7), 'altin', 'kafa')
    s.mats['altin']['double'] = False; s.mat('puskul', color=lin('#e6452f'), rough=.5)
    for sx in (1, -1):
        o = s.h(sx * .885, .10, .335); s.add('tac', ball(o, .0085, 12, 8), 'altin', 'kafa'); s.add('cini', gem(o + [sx * .004, 0, .007], .0062, (sx * .4, 0, 1.)), 'tas2', 'kafa'); r = np.random.default_rng(3)
        s.add('puskul', merge([tube(np.array([o + [0, -.008, 0], o + [r.normal(0, .002), -.040, r.normal(0, .002)], o + [r.normal(0, .0045), -.088 - r.uniform(0, .010), r.normal(0, .0045)]]), [.0013, .0013, .0009], sides=4) for _ in range(16)]), 'puskul', 'kafa'); s.add('tac', tube(np.array([o + [0, -.006, 0], o + [0, -.020, 0]]), [.0050, .0042]), 'altin', 'kafa')
    s.skinmesh(); s.anims = s.moves(w=.400, y=.985, z=.085, style=0); return s


# ---------- DEFNE ----------
def defne():
    """Orman izcisi: tek omuzlu ince pilili zümrüt elbise, altın defne işlemesi, uzun kuyruk, defne taç, ballı dalgalar"""
    s = Doll('Defne', eyes=('#c3d67c', '#3c6a2b'),
             face=dict(cheek=.044, W=[(-.985, .09), (-.93, .168), (-.86, .240), (-.76, .322), (-.62, .420), (-.46, .516), (-.3, .592), (-.14, .640), (.02, .656), (.2, .660)], nose=dict(y=-.342, tip=.156, width=.98), lips=dict(y=-.610, w=.212, up=.056, lo=.080, fu=1.0, fl=1.05, smile=.055, bow=.012),
                       up=[(-.200, -.070), (-.172, -.026), (-.124, .028), (-.055, .070), (.025, .090), (.105, .090), (.172, .074), (.236, .062)], lo=[(-.200, -.070), (-.150, -.090), (-.08, -.108), (.01, -.112), (.095, -.088), (.168, -.026), (.236, .062)],
                       brow=[(-.165, .222, .023), (-.10, .264, .030), (.0, .306, .029), (.095, .334, .023), (.185, .322, .013), (.265, .274, .002)]),
             makeup=dict(skin='#dfb394', blush='#dc7a66', shade='#a87452', dark='#5a3322', shadow='#b98f55', shadow2='#5f5a2a', shine='#ffe9b8', glow='#ffe6c2', lash='#170f0c', brow='#4d3222', lip='#c2565a', lip2='#eb9490', lipd='#8a3038', oje='#2f7a4d', freckles=64, seed=8))
    s.head(); B = s.body; s.mat('altin', **{**GOLD, 'double': True}); fl = s.field(); G1, G2 = '#0f5b3e', '#1c8a5c'
    prof = [(0, .086), (.10, .138), (.30, .176), (.60, .250), (.85, .345), (1, .430)]
    c = Cloth(2048, 1536).grad([(0, G2), (.45, '#16774f'), (.8, G1), (1, '#0b4631')]); r = np.random.default_rng(4)
    for i in range(11):                                                 # etekten tırmanan defne dalları
        x0 = (i + .5) / 11; H_ = .34 + .24 * ((i * 7) % 5) / 4; pts = []
        nk_ = int(H_ / .027)
        for k in range(nk_ + 1):
            t = k / nk_; y = .950 - H_ * t; pts.append((x0 + .022 * np.sin(t * 3.4 + i) * t, y))
        c.line(pts, '#f0c468', 5, 255)
        for k in range(1, nk_): c.q = 1.1 / (TAU * float(curve(prof)(pts[k][1]))); L_ = .046 * (1 - .40 * k / nk_); [c.leaf(*pts[k], L_, L_ * .21, sg * 46, '#f0c468', 255) for sg in ((-1, 1))]
        c.leaf(*pts[-1], .034, .008, 0, '#f0c468', 255)
    c.line([(0, .972), (1, .972)], '#f0c468', 10, 255); c.line([(0, .990), (1, .990)], '#f0c468', 18, 255)
    s.mat('zumrut', rough=1, metal=1, tex=(c.out(2048, 1536).convert('RGB'), 'JPEG', 88), mr=(c.metal(.36, 1024, 768), 'JPEG', 88), double=True, ext=dict(KHR_materials_sheen=dict(sheenColorFactor=[.2, .75, .45], sheenRoughnessFactor=.3)), extras=dict(sim=.35, simSik=2.0, simRenk='#fff0c4', simAlt=1, simUst=.5))
    et, P = skirt(B, prof, n=17, amp=.085, seed=12, start=.0, back=.62, rows=44, cols=204); put = skirtw(s, 'etek', P, et); put('etek', et, 'zumrut'); put('biye', edge(P, r=.0040), 'altin')
    # altın tül üst kat, sol önde açık
    s.mat('tul', color=lin('#e8d796'), rough=.45, alpha='BLEND', opacity=.30, double=True, extras=dict(sim=1.1, simSik=1.6, simRenk='#fff3cf', golge=0)); arc = (np.radians(38), np.radians(388)); tl, Pt = skirt(B, [(q, x * 1.09 + .012) for q, x in prof], n=15, amp=.10, seed=21, start=.0, back=.72, arc=arc, rows=34, cols=150); put('tul', tl, 'tul'); put('tb', edge(Pt.transpose(1, 0, 2), 0, .0024, closed=False), 'altin'); put('tb', edge(Pt.transpose(1, 0, 2), -1, .0024, closed=False), 'altin')
    # tek omuzlu pilili üst
    def reg(p): x, y, z = p.T; line = np.where(z > -.02, 1.256 + .012 * gauss(np.abs(x) - .058, .035) + .55 * np.maximum(x - .010, 0), 1.240 + .60 * np.maximum(x, 0)); st = np.minimum(.031 - np.abs(x - .092), y - 1.27); hol = np.interp(y, [1.19, 1.235, 1.27, 1.32, 1.37, 1.40], [.30, .135, .119, .116, .124, .130]) - np.abs(x); return np.minimum(np.minimum(np.maximum(line - y, st), hol), y - 1.044)
    dr = lambda p: s.torso(p) - .0020 * np.cos((p[..., 1] * .80 - p[..., 0] * .62 + .06 * np.abs(p[..., 2])) * 250); ko, L = shell(dr, .0072, reg, (-.2, .95, -.16), (.2, 1.44, .17), .0058, 12000)
    s.mat('korse', color=lin('#178255'), rough=.34, ext=dict(KHR_materials_sheen=dict(sheenColorFactor=[.2, .75, .45], sheenRoughnessFactor=.3)), extras=dict(sim=.40, simSik=2.6, simRenk='#fff0c4')); s.add('korse', ko, 'korse', 'gövde'); s.add('korse_biye', piping(L, .0026), 'altin', 'gövde'); s.hide.append(lambda p: np.where(np.abs(p[:, 0]) < .17, np.maximum(np.where(p[:, 1] < 1.055, -1, .012 - reg(p)), .42 - p[:, 1]), 1))
    # omuzdan yere inen tül şal
    arc2 = np.linspace(0, 1, 27); tt = np.linspace(0, 1, 39) ** 1.1; Tt, U = np.meshgrid(tt, arc2, indexing='ij'); X = mix(.060 + .070 * U, -.14 + (.44 + .16 * Tt) * U, sstep(0, .75, Tt)); Y_ = 1.372 - .012 * np.abs(U - .5) + (.012 - 1.36) * Tt; Z = mix(-.045 - 0 * U, -.66 + .16 * U, Tt ** .9) - .060 * np.sin(np.pi * np.clip(Tt * 2.2, 0, 1)) + .028 * sstep(.05, .6, Tt) * np.cos(U * 19 + 2 * Tt); Ps = np.stack([X, Y_, Z], -1); uvs = np.stack([U, Tt], -1); sh = grid(Ps, False, uvs)
    ws = s.rig('pelerin', Ps, uvs, K=3, joints=(.08, .38, .70, 1.0), arc=(0, 1), parent='gogus', blend=(.02, .28), base=lambda v: weights(v, False)); s.mat('sal', color=lin('#9fd6a8'), rough=.42, alpha='BLEND', opacity=.62, double=True, extras=dict(sim=1.0, simSik=1.8, simRenk='#fff3cf', golge=0)); s.add('sal', sh, 'sal', ws(sh[0], U.ravel(), Tt.ravel()))
    for k in (0, -1): e = edge(Ps.transpose(1, 0, 2), k, .0022, closed=False); s.add('sal_b', e, 'altin', ws(e[0], np.full(len(e[0]), 0. if k == 0 else 1.), np.clip((1.372 - e[0][:, 1]) / 1.36, 0, 1)))
    # defne yapraklı kemer, omuz ve kol
    bl, D = loop_on(s.torso, (0, 1.046, 0), (0, 1, 0), .0085, 96); s.add('kemer', tube(bl, .0034, closed=True), 'altin', 'gövde'); out = []; Tn = norm(np.roll(bl, -1, 0) - np.roll(bl, 1, 0))
    for i in range(0, 96, 3):
        sg = 1 if bl[i][0] > 0 else -1; d = Tn[i] * (1 if (Tn[i][2] > 0) else -1); [out.append(leaf(bl[i], d + np.array([0, k * .75, 0]), D[i] + d * .1, .026, .0062, .10, .25, 6, 5)) for k in (-1, 1)]
    s.add('kemeryaprak', merge(out), 'altin', 'gövde'); s.mat('tas', color=lin('#1fae6a'), rough=.03, metal=.1, emissive=lin('#04552c') * .5, extras=dict(env=2.4)); fz = float(radial(s.torso, 1.046, 0.)); s.add('kemertas', gem((0, 1.046, fz + .016), .0125, (0, 0, 1.), sy=1.25), 'tas', 'bel')
    o = np.array([.094, float(1.383), .012]); out = [leaf(o + 0 * k, [np.cos(a) * .9, .25, np.sin(a) * .9], [np.cos(a) * .3, 1, np.sin(a) * .3], .040 + .010 * (k % 2), .0095, .12, .25, 7, 5) for k, a in enumerate(np.linspace(0, TAU, 9, endpoint=False))]; s.add('omuzyaprak', merge(out), 'altin', 'gövde'); s.add('omuztas', gem(o + [0, .012, .004], .0100, (0, 1., .5)), 'tas', 'gövde')
    ar = []; 
    for k in range(40): t = -.30 - .34 * k / 39; c_ = mix(EL, SH, -t); L_, Dd = loop_on(lambda p: B.arm(p), c_, EL - SH, .0022, 24, .08); ar.append((L_[int(k * 1.15) % 24], Dd[int(k * 1.15) % 24]))
    pth = np.array([a for a, _ in ar]) * [-1, 1, 1]; nr = np.array([b for _, b in ar]) * [-1, 1, 1]; s.add('kolluk', tube(pth, .0021, up=nr), 'altin'); tg = norm(np.gradient(pth, axis=0)); s.add('kolluk', merge([leaf(pth[k], tg[k] + np.array([0, sg * .8, 0]), nr[k], .020, .0050, .1, .25, 6, 5) for k in range(2, 39, 4) for sg in (-1, 1)]), 'altin')
    q, nk, D = necklace(s, 'altin', 1.392, .62); s.add('kolye2', merge([leaf(q + [0, -.002, .001], [k * .55, -1, 0], (0, .2, 1.), .020, .0050, .05, .25, 6, 5) for k in (-1, 0, 1)]), 'altin', 'gövde')
    ears(s, lambda o, sx: merge([torus(o + [0, -.004, 0], .0042, .0009, (0, 0, 1.)), *[leaf(o + [0, -.010 - .013 * k, 0], [sg * .55, -1, .1], (sx * .4, 0, 1.), .019, .0046, .05, .25, 6, 5) for k in range(3) for sg in (-1, 1)]]))
    shoes(s, '#d9b45a', metal=.6)
    col = ramp([(0, '#3b2416'), (.30, '#5a3620'), (.62, '#9c6a38'), (1, '#e6bd78')], .14, '#d9a860', .18); hr = Hair(fl, 21); parted(hr, LONG(-.10, .92), col, w=.0155, n=((12, 13, 13), (17, 18, 17)), wave=(.0250, 2.35, .9, .24), taper=(.55, .7, .10)); s.hair(hr, scalp(s, '#3b2416'), tip='#ffe2a8', shine=1.0)
    # altın defne tacı
    out, ber = [], []
    for sx in (1, -1):
        A = np.linspace(12, 118, 11); P_ = np.array([s.h(sx * .80 * np.sin(np.radians(a)), .705 - .0022 * a + .00001 * a * a, .800 * np.cos(np.radians(a)) - .02 - (.12 if a > 90 else .0) * (a - 90) / 30) for a in A]); T_ = norm(np.gradient(P_, axis=0)); s.add('tac', tube(P_, .0022), 'altin', 'kafa')
        for k in range(11):
            n_ = norm(np.array([P_[k][0], .35 * H, P_[k][2] - HC[2]])); [out.append(leaf(P_[k], -T_[k] + np.array([0, 1., 0]) * sg * (.85 if sg > 0 else .55), n_, .050 if sg > 0 else .032, .0118 if sg > 0 else .0080, .10, .26, 8, 5)) for sg in (1, -1)]
            if k % 3 == 1: ber.append(ball(P_[k] + n_ * .006 + [0, .010, 0], .0052, 10, 7))
    out += [leaf(s.h(0, .72, .80), [k * .5, 1, .1], (0, .2, 1.), .052 - .010 * abs(k), .0105, .10, .28, 8, 5) for k in (-1, 0, 1)]; s.add('tac', merge(out), 'altin', 'kafa'); s.mat('inci', color=lin('#fff4e4'), rough=.18, ext=dict(KHR_materials_clearcoat=dict(clearcoatFactor=1., clearcoatRoughnessFactor=.1))); s.add('tacinci', merge(ber), 'inci', 'kafa'); s.add('tactas', gem(s.h(0, .735, .835), .0085, (0, .2, 1.), sy=1.3), 'tas', 'kafa')
    s.skinmesh(); s.anims = s.moves(w=.340, y=.955, z=.09, style=2, leg=.62); return s


# ---------- LODOS ----------
def lodos():
    """Rüzgâr kaptanı: önü kısa arkası uzun, rüzgârda savrulan günbatımı etekler, apoletli kaptan korsesi, uçuşan şal, yüksek at kuyruğu, kanatlı taç"""
    s = Doll('Lodos', eyes=('#8ff0dc', '#0f6b78'),
             face=dict(cheek=.042, W=[(-.985, .095), (-.93, .176), (-.86, .250), (-.76, .334), (-.62, .436), (-.46, .530), (-.3, .602), (-.14, .644), (.02, .656), (.2, .658)], nose=dict(y=-.320, tip=.148, width=.96), lips=dict(y=-.604, w=.214, up=.054, lo=.084, fu=.98, fl=1.10, smile=.062, bow=.010),
                       brow=[(-.165, .236, .022), (-.10, .280, .029), (.0, .320, .028), (.095, .338, .021), (.185, .314, .012), (.262, .260, .002)]),
             makeup=dict(skin='#f6d2bc', blush='#f08d78', shade='#cf9478', dark='#71402f', shadow='#e79a62', shadow2='#a8472f', shine='#fff0cf', lash='#141a20', brow='#1f6468', lip='#e2604f', lip2='#ffa58e', lipd='#a93a34', oje='#f2a33a', freckles=80, seed=3))
    s.head(); B = s.body; s.mat('altin', **{**GOLD, 'double': True}); fl = s.field(); wind = lambda P, a=.13: P.__setitem__((..., 0), P[..., 0] + a * sstep(.0, 1.0, (1.05 - P[..., 1]) / 1.04) ** 1.6)
    hem = lambda k: (lambda A: k * sstep(-.75, 1.0, np.cos(A)) ** 1.1)
    def layer(prof, bot, k, n, amp, seed, cols=176, rows=34): 
        part, P = skirt(B, prof, bottom=bot, n=12, amp=.105, seed=4, hem=hem(k), rows=rows, cols=cols, start=.04, gather=.005, back=.10, by_y=(1.050, .012)); v = part[0].copy(); wind(v); Q = P.copy(); wind(Q); return (v, *part[1:]), Q
    def swirl(stops, m, y0, k):                                         # rüzgâr kıvrımları
        c = Cloth(2048, 1024).grad(stops, .03, 5)
        for i in range(m):
            x0, q = (i + .5) / m, .36; t = np.linspace(0, 1, 60); a = t * TAU * 1.55; R = k * (1 - .82 * t)
            for sg, sc in ((1, 1.), (-1, .62)):
                X = x0 + sg * (R * np.cos(a) * sc + k * .1) * q + (0 if sg > 0 else -.018); Y = y0 + (.0 if sg > 0 else .03) - R * np.sin(a) * sc; c.line(list(zip(X, Y)), '#ffdf95', 7, 255); c.line([(X[0], Y[0]), (X[0] + sg * k * .9 * q, Y[0] + k * .55), (X[0] + sg * k * 1.9 * q, Y[0] + k * .5)], '#ffdf95', 6, 255)
        c.line([(0, .985), (1, .985)], '#ffdf95', 14, 255); return c
    base = None; LP = lambda o: [(q, x + o * min(1, .15 + q * 6)) for q, x in [(0, .086), (.08, .155), (.30, .310), (.62, .470), (1, .640)]]
    for i, (nm, prof, bot, k, n, amp, stops) in enumerate((
        ('alt', LP(0), .014, .500, 12, .115, [(0, '#c02a62'), (.5, '#d23a6a'), (1, '#8f1f63')]),
        ('orta', LP(.017), .210, .400, 11, .110, [(0, '#f0633f'), (.5, '#f4714a'), (1, '#e0446a')]),
        ('ust', LP(.034), .420, .285, 10, .105, [(0, '#ffb63f'), (.45, '#ffa23c'), (1, '#f4673f')]))):
        part, P = layer(prof, bot, k, n, amp, 4 + i * 5); c = swirl(stops, 11 - i, .84, .060 + .012 * i); s.mat('etek_' + nm, rough=1, metal=1, tex=(c.out(1536, 768).convert('RGB'), 'JPEG', 90), mr=(c.metal(.40), 'JPEG', 88), double=True, ext=dict(KHR_materials_sheen=dict(sheenColorFactor=[.9, .5, .3], sheenRoughnessFactor=.35)), extras=dict(sim=.45, simSik=1.8, simRenk='#fff0d0', simAlt=1, simUst=.5))
        if base is None: base = skirtw(s, 'etek', P, part, K=10)
        a0 = part[3][:, 0] * TAU - np.pi; base('etek_' + nm, part, 'etek_' + nm); base('kenar', edge(P, r=.0030), 'altin')
    # kaptan korsesi: kalp yaka, altın kordonlar, yanlarda koyu panel
    top = lambda p: sweet(p, 1.234, .034, .020, 1.232); low = lambda p: 1.044 - .050 * sstep(.0, .06, p[:, 2]) * np.clip(1 - np.abs(p[:, 0]) / .075, 0, 1)
    ck = Cloth(1024, 512).grad([(0, '#fff6e6'), (1, '#ffeed6')]); 
    for sg in (-1, 1): ck.poly([(.5 + sg * .175, 0), (.5 + sg * .150, 1), (.5 + sg * .62, 1), (.5 + sg * .62, 0)], '#8a1f5c'); ck.line([(.5 + sg * .175, 0), (.5 + sg * .150, 1)], '#f3c268', 8, 255)
    s.mat('korse', rough=1, metal=1, tex=(ck.out().convert('RGB'), 'JPEG', 90), mr=(ck.metal(.36), 'JPEG', 88), ext=dict(KHR_materials_sheen=dict(sheenColorFactor=[.5, .42, .32], sheenRoughnessFactor=.35)), extras=dict(sim=.40, simSik=2.8, simRenk='#ffe3a8')); bodice(s, top, low, 'korse', 'altin'); cover(s, top, .62)
    fz = lambda x, y: s_z(s.torso, x, y) + .0052; out = []
    for k, (y, w_) in enumerate(((1.226, .062), (1.188, .058), (1.150, .050), (1.112, .043), (1.076, .037))):
        xs = np.linspace(-w_, w_, 25); yy = y + .010 * (np.abs(xs) / w_) ** 2; out += [tube(np.stack([xs, yy + o, fz(xs, yy + o) + .0016], 1), .0017, sides=5) for o in (0, -.0062)]
        out += [ball((sg * w_, y + .0075, float(fz(np.array([sg * w_]), np.array([y + .0075]))[0]) + .003), (.0066, .0066, .0045), 14, 8) for sg in (-1, 1)] + [ball((0, y - .003, float(fz(np.array([0.]), np.array([y - .003]))[0]) + .003), (.0052, .0052, .0040), 12, 8)]
    s.add('kordon', merge(out), 'altin', 'gövde')
    # apolet yaka: omuzdan düşen bordo bant, altın saçaklı
    band = lambda p: np.minimum(1.316 - .026 * sstep(.10, .0, np.abs(p[:, 0])) - .012 * sstep(0, -.08, p[:, 2]) - p[:, 1], p[:, 1] - (1.270 - .016 * sstep(.09, .0, np.abs(p[:, 0])) * (p[:, 2] > 0) - .012 * sstep(.12, .2, np.abs(p[:, 0]))))
    bd, L = shell(lambda p: smin(s.torso(p), B.arm(p, False), .05), .0125, band, (-.26, 1.16, -.16), (.26, 1.36, .17), .006, 5200); s.mat('omuz', color=lin('#8a1f5c'), rough=.40, double=True, ext=dict(KHR_materials_sheen=dict(sheenColorFactor=[.9, .35, .6], sheenRoughnessFactor=.35)), extras=dict(sim=.45, simSik=2.6, simRenk='#ffe3a8')); s.add('omuz', bd, 'omuz'); s.add('omuz_biye', piping(L, .0030), 'altin'); fr = []
    for p_, n_, closed in L:
        q = resample(p_, max(30, int(np.linalg.norm(np.diff(p_, axis=0), axis=1).sum() / .0062)), closed, False); nn = np.stack([np.interp(np.linspace(0, 1, len(q)), np.linspace(0, 1, len(n_)), n_[:, i]) for i in range(3)], 1)
        for c0, d in zip(q, norm(nn)):
            if c0[1] > 1.262 + .0 * abs(c0[0]) or abs(c0[0]) < .118: continue
            fr.append(tube(np.array([c0 + d * .001, c0 + d * .004 + [0, -.014, 0], c0 + d * .003 + [0, -.034, 0]]), [.0024, .0024, .0019], sides=5))
    if fr: s.add('sacak', merge(fr), 'altin')
    # boyundan uçuşan şal
    s.mat('sal', color=lin('#ef5a4a'), rough=.42, double=True, ext=dict(KHR_materials_sheen=dict(sheenColorFactor=[1., .5, .4], sheenRoughnessFactor=.3)), extras=dict(sim=.5, simSik=2.2, simRenk='#ffe9c8')); kn = np.array([.034, 1.436, -.066])
    kn2, D2 = loop_on(B.neck, (0, 1.434, -.022), (0, 1, .22), .0075); s.add('sal', tube(kn2, .0050, .0095, closed=True, up=D2), 'sal', 'gövde')
    for j, (pt, w_, ph) in enumerate((([(0, 0, 0), (.09, .012, -.075), (.21, -.055, -.125), (.34, -.010, -.150), (.47, -.095, -.185), (.60, -.060, -.200), (.73, -.150, -.215)], .036, 0), ([(0, -.006, 0), (.07, -.045, -.085), (.16, -.130, -.140), (.27, -.130, -.170), (.37, -.235, -.200), (.49, -.240, -.215), (.58, -.340, -.225)], .031, 2))):
        P_ = resample(kn + np.array(pt), 40); q = np.linspace(0, 1, 40); rb = ribbon(P_, w_ * (.35 + .65 * sstep(0, .25, q)) * (1 + .15 * q), np.array([0, .35, 1.]), .006, cols=9, ph=ph); nb_ = 4; base_ = 'gogus'; js = np.linspace(0, 39, nb_ + 1).astype(int); ids = []
        for k in range(nb_): nm = f'atki_{j}_{k}'; s.bi[nm] = len(s.bones); s.bones.append((nm, base_, P_[js[k]])); base_ = nm; ids.append(s.bi[nm])
        s.springs.append(dict(tur='atki', kemik=[f'atki_{j}_{k}' for k in range(nb_)], uc=(P_[-1] - P_[js[-2]]).tolist())); tt = np.repeat(q, 9) * nb_ - .5; k0 = np.clip(np.floor(tt).astype(int), 0, nb_ - 1); k1 = np.minimum(k0 + 1, nb_ - 1); g = np.clip(tt - k0, 0, 1); J = np.zeros((360, 4), int); J[:, 0] = np.array(ids)[k0]; J[:, 1] = np.array(ids)[k1]; W = np.zeros((360, 4)); W[:, 0] = 1 - g; W[:, 1] = g; s.add('sal', rb, 'sal', (J, W))
    bl, D = loop_on(s.torso, (0, 1.048, 0), (0, 1, 0), .0095); s.mat('deri', color=lin('#7a2b45'), rough=.38); s.add('kemer', tube(bl, .0060, .0150, closed=True, up=D), 'deri', 'gövde'); z0 = float(radial(s.torso, 1.048, 0.)) + .016; s.add('toka', merge([torus((0, 1.048, z0), .0165, .0030, (0, 0, 1.), 32), star((0, 1.048, z0), .0135, .0045, (0, 0, 1.), k=8, sp=.35)]), 'altin', 'bel')
    # çizme
    s.mat('cizme', color=lin('#fff1df'), rough=.30, ext=dict(KHR_materials_clearcoat=dict(clearcoatFactor=.5, clearcoatRoughnessFactor=.2)))
    bt, L = shell(lambda p: B.legs(p), .0046, lambda p: np.minimum(.440 + .030 * sstep(0, .05, p[:, 2]) - p[:, 1], p[:, 0]), (.0, -.02, -.10), (.16, .52, .19), .0056, 4200); hl = merge([tube(np.array([(.0595, .080, -.058), (.0597, .045, -.052), (.060, .012, -.047), (.060, .001, -.046)]), [.0165, .0085, .0060, .0066], sides=10), ball((.0615, .0045, .095), (.0325, .0045, .056), 16, 6)]); cu = merge([piping(L, .0040)] + [torus((.0640, .420 - .013 * k, -.006), .0462 - .0004 * k, .0018, (0, 1, -.1), 32) for k in (1, 2)])
    for sx in (1, -1): f_ = (lambda m: m) if sx > 0 else mirror; s.add('cizme', f_(bt), 'cizme'); s.add('topuk', f_(hl), 'altin'); s.add('cizme_b', f_(cu), 'altin')
    ears(s, lambda o, sx: merge([torus(o + [0, -.010, 0], .0100, .0012, (sx * .8, 0, 1.)), leaf(o + [0, -.020, 0], [.25, -1, 0], (sx * .4, 0, 1.), .026, .0052, .1, .25, 7, 5), leaf(o + [0, -.020, 0], [-.25, -1, 0], (sx * .4, 0, 1.), .020, .0045, .1, .25, 7, 5)]))
    for sx in (1, -1): cuff(s, sx, .84, .0024, .016, 'altin')
    # rüzgârda uçan yüksek at kuyruğu
    col = ramp([(0, '#0f5a62'), (.40, '#17868a'), (.75, '#3cbcb0'), (1, '#a8efdc')], .13, '#7fe3d0', .14); hr = Hair(fl, 31); bx = np.array([.03, .800, -.900]); R0 = []
    for a in np.linspace(-172, 172, 15):                                 # saç çizgisinden topuza toplanan tutamlar
        A_ = np.radians(a); x = .74 * np.sin(A_); fr = np.cos(A_); y = .550 if abs(a) < 1 else (float(hairline(np.array([min(abs(x), .66)]))[0]) if fr > .15 else mix(-.02, -.36, sstep(.15, -.75, fr))); z = mix(-.17, .690, np.clip(fr, 0, 1) ** .8) if fr > 0 else mix(-.17, -.93, np.clip(-fr, 0, 1) ** .8); x = x * (1 if fr > -.2 else .80)
        p0 = np.array([x, y, z]); m1 = p0 + (bx - p0) * .30; m2 = p0 + (bx - p0) * .66; c_ = np.array([0, .27, -.13]); up_ = lambda q, k: c_ + norm(q - c_) * np.array([.755, .790, .900]) * k; R0.append([p0 * 1.0, up_(m1 + np.array([0, .10, 0]) * (fr > 0), 1.0), up_(m2 + np.array([0, .10, 0]) * (fr > 0), 1.04), bx * .97 + (m2 - bx) * .10])
    sc = Sheet(R0); [hr.locks(sc, n_, w_, .30, lift=lf, color=ramp([(0, '#0f5a62'), (1, '#17757a')], .14, '#2ba39c', .12), seg=14, sides=5, taper=(.12, .85, .55), length=(.98, 1.0), margin=.002) for n_, w_, lf in ((44, .0135, (.0, .002)), (40, .0060, (.003, .006)), (30, .0028, (.005, .008)))]
    T0 = []
    for a in np.linspace(0, 330, 12):
        A_ = np.radians(a); o = np.array([np.cos(A_), np.sin(A_) * .9, np.sin(A_) * .35]); w1 = .10; T0.append([bx + o * .07 + [0, 0, -.02], bx + o * .15 + [.04, .16, -.17], bx + o * .30 + [.20, .16, -.40], bx + o * .40 + [.55, -.12, -.58], bx + o * .44 + [1.00, -.55, -.62], bx + o * .46 + [1.52, -.86, -.56], bx + o * .42 + [2.10, -1.30, -.52], bx + o * .30 + [2.62, -1.42, -.46], bx + o * .12 + [3.20, -1.86, -.44]])
    tl = Sheet(T0); hr.chainset('kuyruk', tl, [.15, .60, .95], start=.10, end=.94, nb=5); [hr.locks(tl, n_, w_, .46, 'kuyruk', lift=lf, wave=(.0150, 1.9, .4, .22), color=col, clump=cl, cs=.45, seg=26, sides=sd_, taper=(.5, .62, .08), length=(.72, 1.0), margin=.004) for n_, w_, lf, cl, sd_ in ((30, .0135, (-.004, .004), 8, 5), (30, .0095, (.004, .012), 10, 5), (26, .0038, (.010, .020), 12, 4))]
    core = Sheet([[bx + np.array([sg * .05, 0, 0]), bx + [.05 + sg * .06, .16, -.18], bx + [.22 + sg * .06, .12, -.42], bx + [.58, -.16 + sg * .1, -.58], bx + [1.05, -.58 + sg * .12, -.62], bx + [1.6, -.92 + sg * .1, -.56]] for sg in (-1, 1)]); hr.groups['kuyruk2'] = hr.groups['kuyruk']; hr.locks(core, 7, .026, .7, 'kuyruk', lift=(-.004, .004), color=ramp([(0, '#0f5a62'), (1, '#1b8f90')], .1), seg=18, sides=6, taper=(.8, .6, .2), length=(.8, 1.0), margin=.004)
    for sx, g in ((1, [(.40, .555, .600), (.560, .420, .560), (.690, .130, .450), (.730, -.22, .380), (.780, -.58, .370), (.860, -.92, .330)]), (-1, [(-.36, .565, .620), (-.545, .440, .590), (-.690, .140, .470), (-.715, -.22, .390), (-.665, -.60, .390), (-.600, -.98, .360)])):
        fr = Sheet([g, [(a + sx * .03, b + .02, c_ - .06) for a, b, c_ in g]]); hr.locks(fr, 6, .0052, .5, lift=(.001, .006), wave=(.0060, 1.4, 1.0, .3), color=col, seg=18, sides=5, taper=(.35, .7, .08), length=(.8, 1.0), margin=.003)
    s.hair(hr, [(cap(s.face, lambda x, y, z: np.where(z > .0, y - hairline(x), y + .38 + z * .06), .016), lin('#0f5a62') * .55)], tip='#c8fff0', shine=1.0)
    pb = s.h(*(bx + [.02, .05, -.06])); s.add('tac', merge([torus(pb, .0215, .0060, (.12, .62, -.78), 36, 8), torus(pb + norm([.12, .62, -.78]) * .008, .0205, .0038, (.12, .62, -.78), 36, 8)]), 'altin', 'kafa')
    # kanatlı taç
    s.mat('tas', color=lin('#ff9a3c'), rough=.03, metal=.1, emissive=lin('#8a3a04') * .5, extras=dict(env=2.4)); out = []; bd = np.array([s.h(.775 * np.sin(a), .705 - .05 * np.sin(a) ** 2, .735 * np.cos(a) - .055) for a in np.radians(np.linspace(-82, 82, 40))]); out.append(tube(bd, .0030, .0046, up=np.array([0, .3, 1.])))
    for sx in (1, -1):
        c0 = s.h(sx * .60, .700, .400)
        for k in range(6): an = np.radians(16 + 15 * k); d = norm([sx * (.50 - .05 * k), np.sin(an) * 1.0, -np.cos(an) * .95]); out.append(leaf(c0 + np.array([sx * .004 * k * .4, .004 * k, -.004 * k]), d, [sx * 1., .15, .45], .100 - .0105 * k, .0125, -.12 * 1, .22, 10, 5))
        out.append(ball(c0 + [0, .004, .004], (.0095, .0095, .0075), 14, 9))
    s.add('tac', merge(out), 'altin', 'kafa'); s.add('tactas', merge([gem(s.h(0, .715, .720), .0115, (0, .35, 1.), sy=1.3)] + [gem(s.h(sx * .18, .708, .700), .0062, (sx * .2, .35, 1.)) for sx in (1, -1)]), 'tas', 'kafa')
    s.skinmesh(); s.anims = s.moves(w=.360, y=.985, z=.09, style=1); return s


def s_z(sdf, x, y, hi=.2, lo=-.05):
    """verilen (x, y) için gövdenin ön yüz derinliği"""
    x, y = np.asarray(x, float), np.asarray(y, float); z = np.full(x.shape, lo); done = np.zeros(x.shape, bool); prev = None
    for q in np.linspace(hi, lo, 160):
        f = sdf(np.stack([x, y, np.full(x.shape, q)], -1)); h = (f < 0) & ~done
        if prev is not None: z = np.where(h, q + (hi - lo) / 159 * (-f / np.maximum(prev - f, 1e-9)), z)
        done |= h; prev = f
    return z


KADRO = dict(sureyya=sureyya, nar=nar, lodos=lodos, cini=cini, defne=defne)

def kur(n, out, lod):
    LOD['k'] = lod; t0 = time.time(); d = KADRO[n](); p = f'{out}/{n}{"" if lod == 1 else "-hafif"}.glb'; tri, size = d.save(p)
    return f'{p.split("/")[-1]}: {tri} üçgen, {size / 1e6:.2f} MB, {len(d.bones)} kemik, {time.time() - t0:.1f} sn'


if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor, as_completed
    A = sys.argv[1:]; Doll.fast = '--hizli' in A; out = A[A.index('--cikti') + 1] if '--cikti' in A else HERE + '/../modeller'; os.makedirs(out, exist_ok=True)
    names = [a for a in A if a in KADRO] or list(KADRO); jobs = [(n, l) for l in ((1,) if '--tam' in A else (.5,) if '--hafif' in A else (1, .5)) for n in names]
    with ProcessPoolExecutor(min(4, len(jobs))) as ex:
        for r in as_completed([ex.submit(kur, n, out, l) for n, l in jobs]): print(r.result(), flush=True)
