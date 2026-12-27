"""Saç: anahtar kılavuzlardan örülen saç yüzeyleri, üstlerinde dalgalı tutamlar, omuza oturtma ve yay kemikleri.
Kılavuz noktaları kafa birimindedir (1 = kafa yüksekliğinin yarısı)."""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import map_coordinates, gaussian_filter1d
from geo import *
from vucut import H, HC


class Field:
    """kafa ve gövde uzaklık alanı (tablo): saç tutamları içine giremez"""

    def __init__(s, fn, lo=(-.34, .92, -.30), hi=(.34, 1.86, .26), h=.010):
        s.lo, s.h = np.array(lo), h; n = np.ceil((np.array(hi) - lo) / h).astype(int) + 1
        A = [(lo[i] + np.arange(n[i]) * h).astype(F) for i in range(3)]
        P = np.stack(np.meshgrid(*A, indexing='ij'), -1).reshape(-1, 3)
        s.t = np.concatenate([fn(c) for c in np.array_split(P, 8)]).reshape(n).astype(F)

    def d(s, p):
        return map_coordinates(s.t, ((p - s.lo) / s.h).T, order=1, mode='nearest')

    def g(s, p, e=.008):
        return norm(np.stack([s.d(p + np.eye(3)[i] * e) - s.d(p - np.eye(3)[i] * e) for i in range(3)], 1))

    def push(s, p, m, it=4, sm=1.6):
        """noktaları yüzeyden en az m uzağa taşır"""
        q = p.copy(); m = np.broadcast_to(m, len(p))
        for i in range(it):
            d = s.d(q) - m; mv = np.where(d < 0, -d, 0)[:, None] * s.g(q)
            if i < it - 1 and sm: mv = gaussian_filter1d(mv, sm, axis=0, mode='nearest') * 1.25
            q = q + mv
        return q


class Sheet:
    def __init__(s, keys, M=56, us=None, mir=False):
        K = [resample(np.array(k, float) * ([-1, 1, 1] if mir else 1), M) for k in keys]
        u = np.linspace(0, 1, len(K)) if us is None else np.array(us, float)
        s.c = CubicSpline(u, np.stack(K), bc_type='natural') if len(K) > 2 else (lambda x, nu=0, K=K: (K[0] * (1 - x) + K[1] * x) if nu == 0 else K[1] - K[0])
        s.M = M

    def at(s, u):
        """yol ve dışa bakan yüzey yönü (dünya birimi)"""
        P = s.c(u); D = s.c(u, 1); T_ = np.gradient(P, axis=0); N = norm(np.cross(T_, D))
        out = P - np.array([0, 0, -.10]) * 1; out[:, 1] = np.clip(P[:, 1], .05, None) * .8
        sg = np.sign((N * out).sum(1).mean()); N = N * (sg if sg else 1)
        N = norm(gaussian_filter1d(N, 2, axis=0, mode='nearest'))
        return HC + P * H, N


class Hair:
    def __init__(s, field, seed=1, chains=4, kemik=4):
        s.f, s.r = field, np.random.default_rng(seed)
        s.V, s.Fc, s.N, s.U, s.C, s.Y, s.J = [], [], [], [], [], [], []
        s.o = 0; s.bones = []; s.nb = kemik; s.groups = {}

    # ---------- yay kemikleri ----------
    def chainset(s, name, sheet, us, start=.42, end=.94, nb=None, lift=.01):
        """saç yüzeyi boyunca sallanan kemik zincirleri"""
        nb = nb or s.nb; ids = []
        for u in us:
            P, N = sheet.at(u); P = s.f.push(P + N * lift, .02); t = np.linspace(start, end, nb + 1) * (sheet.M - 1)
            J = np.stack([np.interp(t, np.arange(sheet.M), P[:, i]) for i in range(3)], 1); base = len(s.bones); ids.append(base)
            for k in range(nb): s.bones.append((f'sac_{name}_{len(ids) - 1}_{k}', 'kafa' if k == 0 else s.bones[-1][0], J[k], J[k + 1]))
        s.groups[name] = (np.array(us, float), ids, start, end, nb)

    def skinw(s, name, u, t):
        """(n, 4) kemik sırası ve ağırlık; -1 = kafa"""
        n = len(t); J = np.full((n, 4), -1); W = np.zeros((n, 4)); W[:, 0] = 1
        if name not in s.groups: return J, W
        us, ids, a, b, nb = s.groups[name]; q = (t - a) / (b - a) * nb
        i = int(np.clip(np.searchsorted(us, u) - 1, 0, max(0, len(us) - 2))); w = 0 if len(us) == 1 else float(np.clip((u - us[i]) / (us[i + 1] - us[i]), 0, 1))
        ch = [(ids[i], 1 - w), (ids[min(i + 1, len(ids) - 1)], w)]
        c = q - .5; k = np.floor(c).astype(int); fr = c - k
        lo = np.where(c < -.5, -1, np.clip(k, -1, nb - 1)); hi = np.where(c < -.5, -1, np.clip(k + 1, 0, nb - 1)); fr = np.where(c < -.5, 0, np.where(k < 0, np.clip((q) * 2, 0, 1), fr))
        for m, (bs, cw) in enumerate(ch):
            J[:, m * 2] = np.where(lo < 0, -1, bs + lo); W[:, m * 2] = (1 - fr) * cw; J[:, m * 2 + 1] = np.where(hi < 0, -1, bs + hi); W[:, m * 2 + 1] = fr * cw
        return J, W

    # ---------- tutam ----------
    def add(s, P, N, w, th, col, name=None, u=0, t=None, sides=6, twist=None, power=2.0):
        v, f, n, uv = tube(P, w, th, sides=sides, up=N, cap=False, twist=twist, power=power); m = len(P)
        t = np.linspace(0, 1, m) if t is None else t; T_ = norm(np.gradient(P, axis=0))
        c = np.repeat(col, sides + 1, 0); J, W = s.skinw(name, u, t)
        uo = s.r.uniform(0, 1); L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum()
        uv = np.stack([uv[:, 0] * .5 + uo, uv[:, 1] * L * 3.0], 1)
        # tutamın altı koyulaşsın
        ang = np.tile(np.linspace(0, TAU, sides + 1), m); c = c * (1 - .30 * np.clip(-np.sin(ang), 0, 1))[:, None]
        s.V.append(v); s.Fc.append(f + s.o); s.N.append(n); s.U.append(uv); s.C.append(c); s.Y.append(np.repeat(T_, sides + 1, 0)); s.J.append((np.repeat(J, sides + 1, 0), np.repeat(W, sides + 1, 0))); s.o += len(v)

    def locks(s, sheet, n, w, th=.38, name=None, u=(0, 1), seg=26, sides=6, lift=(.004, .012), length=(.90, 1.0), wave=None, curl=None, color=None, taper=(.55, .30, .06), jit=.35, clump=0, cs=.55, margin=.006, spread=0, start=0.0, blunt=False, even=True):
        """wave = (genlik, dalga sayısı, faz, başlangıç); curl = (yarıçap, tur, başlangıç)"""
        r = s.r; k = LOD['k']
        if k < 1: n, w, seg, sides = max(4, round(n * .50)), w * 1.55, max(9, round(seg * .66)), max(4, sides - 1)
        for i in range(n):
            uu = u[0] + (u[1] - u[0]) * ((i + .5 + (r.uniform(-jit, jit))) / n if even else r.uniform()); uu = float(np.clip(uu, 0, 1))
            P, N = sheet.at(uu); M = sheet.M; e = r.uniform(*length); t = np.linspace(start, e, max(seg, 8) * 2)
            I = lambda A: np.stack([np.interp(t * (M - 1), np.arange(M), A[:, k]) for k in range(3)], 1)
            P, N = I(P), norm(I(N)); lf = r.uniform(*lift); wd = w * r.uniform(.78, 1.22)
            rise = sstep(0, .10, t - start); P = P + N * (lf * (.35 + .65 * rise))[:, None]
            T_ = norm(np.gradient(P, axis=0)); S = np.cross(T_, N); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
            if clump:                                                          # komşu tutamlar uca doğru toplanır
                cu = (np.floor(uu * clump) + .5) / clump; Pc, _ = sheet.at(float(np.clip(cu, 0, 1))); Pc = I(Pc) + N * lf
                P = P + (Pc - P) * (cs * sstep(.35, 1.0, t))[:, None]
            if wave:
                A, k, ph, t0 = wave; g = sstep(t0, min(1, t0 + .35), t); a = TAU * k * (t - t0) + ph + uu * 2.2 + r.normal(0, .16)
                P = P + S * (A * g * np.sin(a) * r.uniform(.85, 1.15))[:, None] + N * (A * .55 * g * (1 + np.cos(a)))[:, None]
            tw = None
            if curl:
                R, k, t0 = curl; g = sstep(t0, t0 + .22, t); a = TAU * k * (t - t0) * r.uniform(.92, 1.08) + r.uniform(0, TAU); R = R * r.uniform(.8, 1.2) * g * (1 - .35 * sstep(.8, 1, t))
                P = P + S * (R * np.cos(a))[:, None] + N * (R * (1 + np.sin(a)))[:, None]
            if spread: P = P + S * (spread * r.normal() * sstep(.2, 1, t))[:, None]
            hw = wd * np.interp(t, [start, start + .10, .5 * e, .82 * e, e], [taper[0], .95, 1, taper[1] * .5 + .5, taper[2]] if not blunt else [taper[0], .95, 1, 1, .92])
            P = s.f.push(P, margin + hw * th * .8 + lf * .3)
            tg = norm(np.gradient(P, axis=0)); an = np.r_[0, np.arccos(np.clip((tg[1:] * tg[:-1]).sum(1), -1, 1))]; dl = np.r_[0, np.linalg.norm(np.diff(P, axis=0), axis=1)]
            cw = np.cumsum(dl / dl.sum() + 1.1 * an / max(an.sum(), 1e-6)); q = np.interp(np.linspace(0, cw[-1], seg + 1), cw, np.arange(len(P))); J = lambda A: np.stack([np.interp(q, np.arange(len(P)), A[:, k]) for k in range(A.shape[1])], 1)
            P, N, hw, tt = J(P), norm(J(N)), np.interp(q, np.arange(len(hw)), hw), np.interp(q, np.arange(len(t)), t)
            if curl: N = None if False else N
            c = color(tt, uu, r) if callable(color) else np.broadcast_to(color, (len(tt), 3))
            s.add(P, N, hw, hw * th, c, name, uu, tt, sides)

    def data(s, bi):
        """bi: kemik adı -> sıra. Döner: v, f, n, uv, renk, yön, joints, weights"""
        names = [b[0] for b in s.bones]; lut = np.array([bi[n] for n in names] + [bi['kafa']], int)
        J = np.concatenate([a for a, _ in s.J]); W = np.concatenate([b for _, b in s.J])
        return np.concatenate(s.V), np.concatenate(s.Fc).astype(np.int32), np.concatenate(s.N), np.concatenate(s.U), np.concatenate(s.C), np.concatenate(s.Y), lut[J], W


def ramp(stops, var=.10, streak=None, streak_p=0):
    """kökten uca renk geçişi (doğrusal RGB), tutamdan tutama küçük fark; streak: aralara serpilen ışık tutamı"""
    from glb import lin
    k = np.array([a for a, _ in stops]); C = np.array([lin(c) for _, c in stops]); st = None if streak is None else lin(streak)

    def f(t, u, r):
        c = np.stack([np.interp(t, k, C[:, i]) for i in range(3)], 1)
        if st is not None and r.uniform() < streak_p: c = mix(c, st, (.75 * sstep(.05, .45, t))[:, None])
        return np.clip(c * r.uniform(1 - var, 1 + var), 0, 1)
    return f


def cap(face, line, lift=.030, color=None, target=5000):
    """saç çizgisinin arkasında kalan kafa derisini örten ince kabuk. line(x, y, z) > 0 saçlı bölge"""
    v, f, n = polygonize(lambda p: face.skin(p) - lift, (-.85, -.75, -1.1), (.85, 1.15, 1.0), .03, target, eps=.006)
    v, f, (n,), _ = clip(v, f, lambda p: line(p[:, 0], p[:, 1], p[:, 2]), (n,))
    y = norm(np.stack([v[:, 0] * .9, -.35 - .2 * np.abs(v[:, 0]), -.25 + 0 * v[:, 0]], 1)); y = norm(y - (y * n).sum(1, keepdims=True) * n)
    return v * H + HC, f, n, np.stack([v[:, 0] * 2, v[:, 1]], 1), y


def strand_tex(n=512, seed=4):
    """ince tel dokusu: renk çarpanı ve kabartma haritası"""
    from PIL import Image
    r = np.random.default_rng(seed); g = np.zeros(n)
    for w, a in ((1.2, .55), (3, .5), (9, .5), (28, .35)): q = gaussian_filter1d(r.normal(size=n), w, mode='wrap'); g += a * q / q.std()
    g = (g - g.mean()) / g.std(); V = np.linspace(0, TAU, 64, endpoint=False)[:, None]
    I = g[None] + .25 * np.sin(V + g[None] * 3); c = np.clip(.84 + .11 * I, .45, 1.12); c = np.clip(c / 1.12, 0, 1)
    col = np.repeat((c ** (1 / 1.0) * 255).astype('u1')[..., None], 3, 2)
    dx = np.gradient(gaussian_filter1d(I, 1.0, axis=1, mode='wrap'), axis=1); nx = -dx * 1.1; nz = np.ones_like(nx); L = np.sqrt(nx * nx + 1)
    nm = np.stack([nx / L, 0 * nx, nz / L], -1); return Image.fromarray(col), Image.fromarray(((nm * .5 + .5) * 255).astype('u1'))
