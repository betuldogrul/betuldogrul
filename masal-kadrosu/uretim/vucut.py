"""İnce uzun bebek vücudu: tek parça SDF, eller, iskelet ve konuma bağlı deri ağırlıkları. Birim: metre."""
import numpy as np
from geo import *

H = .128                                   # kafa biriminin metre karşılığı
HC = np.array([0, 1.606, .016])            # kafa merkezi

# iskelet: ad -> (ebeveyn, eklem yeri)
_S = [('kalca', None, (0, .935, -.005)), ('bel', 'kalca', (0, 1.045, -.004)), ('gogus', 'bel', (0, 1.165, -.012)), ('boyun', 'gogus', (0, 1.400, -.022)), ('kafa', 'boyun', (0, 1.498, -.010))]
SH, EL, WR = np.array([.152, 1.358, -.016]), np.array([.286, 1.128, -.026]), np.array([.378, .918, .010])
_L = [('omuz', 'gogus', (.022, 1.378, -.012)), ('kol', 'omuz', SH), ('dirsek', 'kol', EL), ('el', 'dirsek', WR), ('parmak', 'el', None), ('uc', 'parmak', None),
      ('uyluk', 'kalca', (.080, .885, -.006)), ('diz', 'uyluk', (.068, .500, .012)), ('ayak', 'diz', (.060, .142, -.024))]

# el eksenleri: d parmak yönü, s baş parmak tarafı (öne), n avuç içi (gövdeye bakar)
hd = norm(WR - EL + np.array([0, 0, -.012])); hs = norm(np.array([.10, 0, 1.]) - (np.array([.10, 0, 1.]) @ hd) * hd); hn = np.cross(hd, hs)
if hn[0] > 0: hn = -hn
_h = lambda a, b, c: WR + hd * a + hs * b + hn * c
KN = _h(.080, .000, .004); MID = _h(.112, .000, .008)


def skeleton():
    B = [(n, p, np.array(j, float)) for n, p, j in _S]
    for sd, sx in (('L', 1), ('R', -1)):
        for n, p, j in _L:
            j = KN if n == 'parmak' else MID if n == 'uc' else np.asarray(j, float)
            par = p if p in ('kalca', 'bel', 'gogus') else p + '_' + sd
            B.append((n + '_' + sd, par, j * [sx, 1, 1]))
    return B


BONES = skeleton(); BI = {b[0]: i for i, b in enumerate(BONES)}


class Body:
    def __init__(s, bust=1.0, hip=1.0, waist=1.0, arm=1.0):
        s.b, s.h, s.w, s.a = bust, hip, waist, arm

    # ---------- gövde ----------
    def torso(s, p, k=.045):
        x, y, z = p[..., 0], p[..., 1], p[..., 2]; ax = np.abs(x); q = np.stack([ax, y, z], -1)
        rib = ellipsoid(q, (0, 1.250, -.014), (.116, .165, .083))
        wa = ellipsoid(q, (0, 1.075, -.006), (.083 * s.w, .150, .066 * s.w))
        pe = ellipsoid(q, (0, .935, -.012), (.134 * s.h, .120, .094 * s.h))
        d = smin(rib, wa, .075); d = smin(d, pe, .090)
        r = .0605 * s.b                                                              # göğüs: ölçülü, bebek formu
        bu = ellipsoid(q, (.0545, 1.222, .040), (r * 1.02, r * 1.06, r * .98))
        d = smin(d, bu, k)
        d = smin(d, ellipsoid(q, (.052, .905, -.052), (.076 * s.h, .085, .070 * s.h)), .05)  # kalça arkası
        # omuz kuşağı, köprücük, yamuk kas
        d = smin(d, cone(q, (.0, 1.362, -.016), SH + [-.012, .001, .0], .040, .036), .060)
        d = smin(d, cone(q, (.020, 1.438, -.032), (.116, 1.368, -.024), .021, .022), .055)
        d = smin(d, cone(q, (.018, 1.3905, .026), (.128, 1.392, .006), .0062, .0052), .020)
        d = smin(d, ellipsoid(q, (.060, 1.30, -.052), (.062, .080, .036)), .05)            # kürek kemiği
        return d

    def neck(s, p):
        q = np.stack([np.abs(p[..., 0]), p[..., 1], p[..., 2]], -1)
        d = cone(q, (0, 1.375, -.024), (0, 1.560, -.014), .0455, .0420)
        d = smin(d, cone(q, (.010, 1.398, .012), (.036, 1.500, -.030), .0080, .011), .022)   # boyun kası
        return d

    def legs(s, p):
        q = np.stack([np.abs(p[..., 0]), p[..., 1], p[..., 2]], -1)
        d = chain(q, [(.074, .880, -.010), (.072, .700, .004), (.067, .505, .010)], [.078 * s.h, .063, .0455], .02)
        d = smin(d, chain(q, [(.067, .505, .008), (.063, .330, -.016), (.060, .150, -.026)], [.043, .0375, .0245], .02), .02)
        d = smin(d, ellipsoid(q, (.066, .385, -.030), (.036, .085, .032)), .03)
        d = smin(d, ellipsoid(q, (.067, .508, .036), (.027, .032, .018)), .025)
        d = smin(d, chain(q, [(.060, .150, -.026), (.0595, .098, -.040)], [.0245, .026]), .02)
        d = smin(d, chain(q, [(.060, .118, -.020), (.0615, .066, .040), (.062, .034, .092)], [.026, .0255, .0265], .02), .025)
        return smin(d, ellipsoid(q, (.061, .0235, .128), (.034, .0165, .036)), .02)

    def arm(s, p, hand=True):
        q = np.stack([np.abs(p[..., 0]), p[..., 1], p[..., 2]], -1); a = s.a
        d = chain(q, [SH, mix(SH, EL, .35), EL], [.0405 * a, .0350 * a, .0268 * a], .02)
        f1 = mix(EL, WR, .28)
        d = smin(d, chain(q, [EL, f1, WR], [.0268 * a, .0282 * a, .0168 * a], .015), .012)
        return smin(d, s.hand(q), .014) if hand else d

    def hand(s, q):
        d = cone(q, _h(-.012, 0, 0), _h(.022, 0, 0), .0168, .0165)
        d = smin(d, ellipsoid(q, _h(.044, .0, .001), (.040, .0305, .0132), np.stack([hd, hs, hn], 1)), .016)
        d = smin(d, cone(q, _h(.076, .0215, .003), _h(.079, -.0235, .003), .0095, .0085), .012)
        d = smin(d, cone(q, _h(.016, .016, .006), _h(.050, .032, .010), .0125, .0100), .014)
        fg = None
        #          taban            eğim  uzunluklar            yarıçap
        for b, sp, cur, ln, r in ((.0232, .10, .20, (.0345, .0245, .0195), .0077), (.0078, .02, .30, (.0380, .0272, .0205), .0079), (-.0075, -.06, .42, (.0355, .0252, .0200), .0075), (-.0218, -.16, .52, (.0280, .0190, .0170), .0066)):
            P = [_h(.074, b, .003)]; an = .10
            for i, l in enumerate(ln):
                P.append(P[-1] + l * (hd * np.cos(an) + hn * np.sin(an) + hs * sp * .8)); an += cur * (1.05 - .15 * i)
            e = chain(q, P, [r, r * .93, r * .86, r * .74], .004); fg = e if fg is None else smin(fg, e, .0025)
        d = smin(d, fg, .009)
        T = [_h(.018, .022, .006), _h(.044, .0400, .013), _h(.066, .0470, .019), _h(.084, .0485, .023)]
        return smin(d, chain(q, T, [.0118, .0098, .0090, .0072], .006), .010)

    def nails(s, sx=1):
        """tırnaklar: (merkez, yön, normal, boy, en)"""
        out = []
        for b, sp, cur, ln, r in ((.0232, .10, .20, (.0345, .0245, .0195), .0077), (.0078, .02, .30, (.0380, .0272, .0205), .0079), (-.0075, -.06, .42, (.0355, .0252, .0200), .0075), (-.0218, -.16, .52, (.0280, .0190, .0170), .0066)):
            P = _h(.074, b, .003); an = .10
            for i, l in enumerate(ln):
                u = norm(hd * np.cos(an) + hn * np.sin(an) + hs * sp * .8); Q = P + l * u
                if i == 2: out.append((mix(P, Q, .92) - norm(np.cross(np.cross(u, hn), u)) * r * .60, u, -norm(hn - (hn @ u) * u), r * 1.05, r * .74))
                P = Q; an += cur * (1.05 - .15 * i)
        u = norm(_h(.084, .0485, .023) - _h(.066, .0470, .019)); nn = norm(hs * .75 - hn * .62); nn = norm(nn - (nn @ u) * u)
        out.append((_h(.082, .0485, .0225) + nn * .0048, u, nn, .0088, .0062))
        parts = []
        for c, u, n, L, W in out:
            R = np.stack([u, np.cross(n, u), n], 1); parts.append(ball(c, (L, W, .0026), 12, 8, R))
        m = merge(parts)
        return m if sx > 0 else mirror(m)

    def __call__(s, p, hand=True):
        d = smin(s.torso(p), s.neck(p), .045)
        d = smin(d, s.legs(p), .030)
        return smin(d, s.arm(p, hand), .034)

    # ---------- ağlar ----------
    def meshes(s, body=15000, hand=5200):
        v, f, n = polygonize(lambda p: s(p, False), (-.47, .0, -.16), (.47, 1.60, .17), .0066, body, eps=.002)
        cut = lambda p: np.where(np.abs(p[:, 0]) > .24, -((np.stack([np.abs(p[:, 0]), p[:, 1], p[:, 2]], 1) - WR) @ hd) - .036, 1)
        v, f, (n,), _ = clip(v, f, cut, (n,)); out = [(v, f, n)]
        lo, hi = np.minimum(WR, _h(.19, 0, 0)) - .075, np.maximum(WR, _h(.19, 0, 0)) + .075
        v, f, n = polygonize(lambda p: s.arm(p), lo, hi, .0025, hand, eps=.0008)
        v, f, (n,), _ = clip(v, f, lambda p: ((p - WR) @ hd) + .0365, (n,))
        out += [(v, f, n), (v * [-1, 1, 1], f[:, ::-1], n * [-1, 1, 1])]
        o = 0; V, Fc, N = [], [], []
        for a, b, c in out: V.append(a); Fc.append(b + o); N.append(c); o += len(a)
        return np.concatenate(V), np.concatenate(Fc).astype(np.int32), np.concatenate(N)


# ---------- deri ağırlıkları ----------
def weights(v, arms=True):
    """konuma göre (n, kemik) ağırlık matrisi: beden, kollar ve bacaklar"""
    W = np.zeros((len(v), len(BONES))); x, y, z = v.T; ax = np.abs(x)

    def blend(name, a, mask=None):
        a = np.clip(a if mask is None else np.where(mask, a, 0), 0, 1); W[:] *= (1 - a)[:, None]; W[:, BI[name]] += a
    W[:, 0] = 1
    blend('bel', sstep(.985, 1.075, y)); blend('gogus', sstep(1.09, 1.20, y)); blend('boyun', sstep(1.380, 1.440, y) * (1 - sstep(.075, .11, ax)))
    blend('kafa', sstep(1.468, 1.532, y))
    if not arms: return W
    ua, fa = norm(EL - SH), norm(WR - EL); B_ = Body(); q0 = np.stack([ax, y, z], 1)
    rib = np.minimum(ellipsoid(q0, (0, 1.250, -.014), (.116, .165, .083)), ellipsoid(q0, (0, .985, -.008), (.130, .180, .090)))
    near = sstep(-.014, .024, rib - chain(q0, [SH, EL, WR], [.0405, .0268, .0168]))            # koltuk altı gövdede kalsın
    for sd, sx in (('L', 1), ('R', -1)):
        q = v * [sx, 1, 1]; on = q[:, 0] > 0
        t = (q - SH) @ ua; arm = sstep(-.034, .040, t + .10 * (q[:, 0] - SH[0])) * sstep(.092, .135, q[:, 0]) * sstep(.60, .70, y) * near
        blend('omuz_' + sd, .55 * sstep(.05, .13, q[:, 0]) * sstep(1.30, 1.36, y), on); blend('kol_' + sd, arm, on)
        e = (q - EL) @ norm(ua + fa); blend('dirsek_' + sd, sstep(-.030, .030, e) * sstep(.19, .235, q[:, 0]), on)
        w = (q - WR) @ hd; ina = (q[:, 0] > .25) & on; blend('el_' + sd, sstep(-.018, .016, w), ina)
        k = (q - KN) @ hd; th = (q - WR) @ hs; fin = 1 - sstep(.026, .034, th) * (1 - sstep(.10, .13, w))
        blend('parmak_' + sd, sstep(-.012, .010, k) * fin, ina); blend('uc_' + sd, sstep(-.008, .010, (q - MID) @ hd) * fin, ina)
        side = sstep(-.022, .022, q[:, 0]); lg = (ax < .24)
        blend('uyluk_' + sd, (1 - sstep(.835, .935, y)) * side, lg & (y < .95)); blend('diz_' + sd, (1 - sstep(.465, .535, y)) * (q[:, 0] > 0), lg); blend('ayak_' + sd, (1 - sstep(.118, .165, y)) * (q[:, 0] > 0), lg)
    return W


def top4(W):
    i = np.argsort(-W, 1)[:, :4]; w = np.take_along_axis(W, i, 1); w = np.where(w < .004, 0, w); w /= np.maximum(w.sum(1, keepdims=True), 1e-9)
    return np.where(w > 0, i, 0), w
