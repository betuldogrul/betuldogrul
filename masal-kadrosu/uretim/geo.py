"""Geometri yardımcıları: SDF işlemleri, yüzey çıkarma, kırpma, tüp ve yüzey örme."""
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from skimage import measure
import fast_simplification as fs

F = np.float32
LOD = dict(k=1.0)                       # 1 tam ayrıntı, .5 hafif sürüm
TAU = 2 * np.pi


# ---------- sayısal yardımcılar ----------
def sstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def mix(a, b, t):
    return a + (b - a) * t


def gauss(x, s):
    return np.exp(-(x / s) ** 2)


def smin(a, b, k):
    h = np.maximum(k - np.abs(a - b), 0) / k
    return np.minimum(a, b) - h * h * k * .25


def smax(a, b, k):
    return -smin(-a, -b, k)


class curve:
    """[(t, değer), ...] -> uçlarda sabit kalan yumuşak fonksiyon"""

    def __init__(s, keys, kind='pchip'):
        k = np.array(sorted(keys), float)
        s.f = (PchipInterpolator if kind == 'pchip' else CubicSpline)(k[:, 0], k[:, 1]); s.lo, s.hi = k[0, 0], k[-1, 0]

    def __call__(s, t):
        return s.f(np.clip(t, s.lo, s.hi))


def norm(v, axis=-1):
    return v / np.maximum(np.linalg.norm(v, axis=axis, keepdims=True), 1e-9)


def rot(axis, deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    if axis == 'x': return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == 'y': return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


# ---------- SDF temel şekilleri (p: (..., 3)) ----------
def ellipsoid(p, c, r, R=None):
    q = p - np.asarray(c, p.dtype)
    if R is not None: q = q @ np.asarray(R, p.dtype)
    r = np.asarray(r, p.dtype)
    k0 = np.sqrt((q / r * (q / r)).sum(-1))
    k1 = np.sqrt((q / (r * r) * (q / (r * r))).sum(-1))
    return k0 * (k0 - 1) / np.maximum(k1, 1e-6)


def sphere(p, c, r):
    return np.sqrt(((p - np.asarray(c, p.dtype)) ** 2).sum(-1)) - r


def cone(p, a, b, ra, rb):
    """yuvarlak uçlu, iki ucu farklı yarıçaplı kapsül"""
    a, b = np.asarray(a, p.dtype), np.asarray(b, p.dtype)
    ab = b - a
    t = np.clip(((p - a) @ ab) / (ab @ ab), 0, 1)
    d = np.sqrt((((p - a) - t[..., None] * ab) ** 2).sum(-1))
    return d - (ra + (rb - ra) * t)


def chain(p, pts, rs, k=None):
    """art arda kapsüller; k verilirse yumuşak birleşir"""
    d = None
    for i in range(len(pts) - 1):
        e = cone(p, pts[i], pts[i + 1], rs[i], rs[i + 1])
        d = e if d is None else (np.minimum(d, e) if k is None else smin(d, e, k))
    return d


# ---------- yüzey çıkarma ----------
def grad(fn, p, e=1e-3):
    g = np.empty_like(p)
    for i in range(3):
        d = np.zeros(3, p.dtype); d[i] = e
        g[:, i] = fn(p + d) - fn(p - d)
    return g / (2 * e)


def polygonize(fn, lo, hi, h, target=None, refine=2, eps=None, agg=5):
    """fn = 0 yüzeyi: marching cubes, sadeleştirme, yüzeye geri oturtma, eğimden normal"""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    n = np.ceil((hi - lo) / h).astype(int) + 1
    ax = [(lo[i] + np.arange(n[i]) * h).astype(F) for i in range(3)]
    vol = np.empty(n, F)
    Y, Z = np.meshgrid(ax[1], ax[2], indexing='ij')
    step = max(1, int(1.5e6 / (n[1] * n[2])))
    for i in range(0, n[0], step):
        X = ax[0][i:i + step]
        P = np.empty((len(X), n[1], n[2], 3), F)
        P[..., 0] = X[:, None, None]; P[..., 1] = Y; P[..., 2] = Z
        vol[i:i + step] = fn(P.reshape(-1, 3)).reshape(len(X), n[1], n[2])
    v, f, _, _ = measure.marching_cubes(vol, 0)
    v = v * h + lo
    f = f[:, ::-1].astype(np.int32)
    if target and len(f) > target:
        v, f = fs.simplify(v.astype(F), f, target_count=int(target), agg=agg)
    v = v.astype(np.float64)
    e = eps or h * .35
    for _ in range(refine):
        g = grad(fn, v, e); d = fn(v)
        step_ = -d[:, None] * g / np.maximum((g * g).sum(1, keepdims=True), 1e-6)
        ln = np.linalg.norm(step_, axis=1, keepdims=True)
        v = v + step_ * np.minimum(1, h * .8 / np.maximum(ln, 1e-9))
    nrm = norm(grad(fn, v, e))
    # yön denetimi
    fnm = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    if (fnm * nrm[f[:, 0]]).sum() < 0: f = f[:, ::-1]
    return v, f, nrm


def vnormals(v, f):
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n = np.zeros_like(v)
    for i in range(3): np.add.at(n, f[:, i], fn)
    return norm(n)


def clip(v, f, g, attrs=()):
    """g(v) > 0 bölümünü tutar; sınırı üçgenlerin içinden pürüzsüz keser.
    attrs: köşe verileri listesi. Döner: v, f, attrs, sınır döngüleri"""
    s = np.asarray(g(v) if callable(g) else g, float)
    s = np.where(np.abs(s) < 1e-7, 1e-7, s)
    V, A = [v], [[a] for a in attrs]
    cache, new = {}, []
    base = len(v)

    def cut(i, j):
        k = (i, j) if i < j else (j, i)
        if k not in cache:
            cache[k] = base + len(new); new.append(k)
        return cache[k]
    ins = s > 0
    c = ins[f].sum(1)
    out = [f[c == 3]]
    extra, edges = [], []
    for t in f[(c == 1) | (c == 2)]:
        k = ins[t]
        if k.sum() == 1:
            i = int(np.argmax(k)); a, b, d = t[i], t[(i + 1) % 3], t[(i + 2) % 3]
            p, q = cut(a, b), cut(a, d)
            extra.append((a, p, q)); edges.append((p, q))
        else:
            i = int(np.argmin(k)); a, b, d = t[i], t[(i + 1) % 3], t[(i + 2) % 3]
            p, q = cut(b, a), cut(d, a)
            extra += [(b, d, q), (b, q, p)]; edges.append((q, p))
    if new:
        e = np.array(new); w = (s[e[:, 0]] / (s[e[:, 0]] - s[e[:, 1]]))[:, None]
        V.append(v[e[:, 0]] * (1 - w) + v[e[:, 1]] * w)
        for a in A: a.append(a[0][e[:, 0]] * (1 - w) + a[0][e[:, 1]] * w)
    if extra: out.append(np.array(extra, np.int32))
    V = np.concatenate(V); F2 = np.concatenate(out).astype(np.int32)
    A = [np.concatenate(a) for a in A]
    used, inv = np.unique(F2, return_inverse=True)
    remap = -np.ones(len(V), int); remap[used] = np.arange(len(used))
    nxt = {remap[a]: remap[b] for a, b in edges}
    loops, seen = [], set()
    heads = set(nxt) - set(nxt.values())
    for st in [*sorted(heads), *nxt]:                # açık kenarlar baştan başlasın
        if st in seen: continue
        L, cur = [], st
        while cur in nxt and cur not in seen: seen.add(cur); L.append(cur); cur = nxt[cur]
        loops.append((np.array(L), cur == st))
    return V[used], inv.reshape(F2.shape).astype(np.int32), [a[used] for a in A], loops


# ---------- örme yüzeyler ----------
def grid(P, closed_u=False, uv=None, flip=False):
    """(satır, sütun, 3) nokta ızgarasından yüzey. closed_u: sütunlar halka (uv dikişi için çift sütunla verilir)"""
    m, n = P.shape[:2]
    v = P.reshape(-1, 3).astype(float)
    i = np.arange((m - 1) * n).reshape(m - 1, n)[:, :-1].ravel()
    f = np.concatenate([np.stack([i, i + n, i + 1], 1), np.stack([i + 1, i + n, i + n + 1], 1)])
    if flip: f = f[:, ::-1]
    du = np.gradient(P, axis=1); dv = np.gradient(P, axis=0)
    if closed_u:
        d = (P[:, 1] - P[:, -2]) * .5
        du[:, 0] = d; du[:, -1] = d
    nr = norm(np.cross(dv, du))
    if flip: nr = -nr
    if uv is None:
        U, Vv = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, m))
        uv = np.stack([U, Vv], -1)
    return v, f.astype(np.int32), nr.reshape(-1, 3), np.asarray(uv, float).reshape(-1, 2)


def resample(pts, n, closed=False, smooth=True):
    """noktalardan geçen eğriyi eşit aralıklı n noktayla örnekler"""
    p = np.asarray(pts, float)
    if closed: p = np.vstack([p, p[:1]])
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    keep = np.r_[True, np.diff(d) > 1e-9]; p, d = p[keep], d[keep]
    if smooth and len(p) > 2:
        c = CubicSpline(d, p, bc_type='periodic' if closed else 'natural')
        fine = c(np.linspace(0, d[-1], max(200, n * 6)))
    else:
        fine = p
    e = np.r_[0, np.cumsum(np.linalg.norm(np.diff(fine, axis=0), axis=1))]
    t = np.linspace(0, e[-1], n + 1 if closed else n)
    q = np.stack([np.interp(t, e, fine[:, i]) for i in range(fine.shape[1])], 1)
    return q[:-1] if closed else q


def frames(path, up=None):
    """yol boyunca teğet, yan ve üst yönleri. up: (n,3) istenen üst yön ya da None (paralel taşıma)"""
    t = norm(np.gradient(path, axis=0))
    if up is None:
        a = np.array([0, 0, 1.]) if abs(t[0][2]) < .9 else np.array([1., 0, 0])
        u = norm(a - (a @ t[0]) * t[0]); U = [u]
        for i in range(1, len(path)):
            u = u - (u @ t[i]) * t[i]; u = u / max(np.linalg.norm(u), 1e-9); U.append(u)
        U = np.array(U)
    else:
        U = np.broadcast_to(up, path.shape)
        U = norm(U - (U * t).sum(1, keepdims=True) * t)
    return t, np.cross(t, U), U


def tube(path, rw, rh=None, sides=10, up=None, power=2.0, cap=True, closed=False, twist=None):
    """yol boyunca (süper)elips kesitli tüp. rw/rh sayı ya da dizi"""
    path = np.asarray(path, float); n = len(path)
    rw = np.broadcast_to(np.asarray(rw, float), n); rh = rw if rh is None else np.broadcast_to(np.asarray(rh, float), n)
    if closed:
        path = np.vstack([path, path[:1]]); rw = np.r_[rw, rw[:1]]; rh = np.r_[rh, rh[:1]]
        t = norm(np.roll(path[:-1], -1, 0) - np.roll(path[:-1], 1, 0)); t = np.vstack([t, t[:1]])
        if up is None: up = np.array([0, 1., 0])
        U = np.broadcast_to(up, path.shape) if np.ndim(up) == 1 else np.vstack([up, up[:1]])
        U = norm(U - (U * t).sum(1, keepdims=True) * t); S = np.cross(t, U)
    else:
        t, S, U = frames(path, up)
    a = np.linspace(0, TAU, sides + 1)
    c, s = np.cos(a), np.sin(a)
    if power != 2: c, s = np.sign(c) * np.abs(c) ** (2 / power), np.sign(s) * np.abs(s) ** (2 / power)
    if twist is not None:
        ct, st = np.cos(twist)[:, None], np.sin(twist)[:, None]; S, U = S * ct + U * st, U * ct - S * st
    P = path[:, None] + S[:, None] * (c[None, :, None] * rw[:, None, None]) + U[:, None] * (s[None, :, None] * rh[:, None, None])
    v, f, nr, uv = grid(P, True)
    # dışa bakış denetimi
    mid = len(path) // 2 * (sides + 1)
    if ((v[mid] - path[len(path) // 2]) * nr[mid]).sum() < 0: f, nr = f[:, ::-1], -nr
    if cap and not closed:
        for end, sg in ((0, -1), (len(path) - 1, 1)):
            if max(rw[end], rh[end]) < 1e-5: continue
            b = len(v); ring = v[end * (sides + 1):end * (sides + 1) + sides]
            v = np.vstack([v, ring, path[end][None]]); nr = np.vstack([nr, np.repeat(sg * t[end][None], sides + 1, 0)])
            uv = np.vstack([uv, np.full((sides + 1, 2), [.5, end / max(1, len(path) - 1)])])
            i = np.arange(sides); j = (i + 1) % sides
            tri = np.stack([b + i, b + j, np.full(sides, b + sides)], 1)
            q = np.cross(v[tri[0, 1]] - v[tri[0, 0]], v[tri[0, 2]] - v[tri[0, 0]])
            if q @ (sg * t[end]) < 0: tri = tri[:, ::-1]
            f = np.vstack([f, tri])
    return v, f.astype(np.int32), nr, uv


def ball(c, r, seg=16, rings=10, R=None):
    a = np.linspace(0, TAU, seg + 1); b = np.linspace(0, np.pi, rings + 1)
    P = np.stack([np.sin(b)[:, None] * np.cos(a), np.cos(b)[:, None] * np.ones_like(a), -np.sin(b)[:, None] * np.sin(a)], -1)
    r = np.broadcast_to(np.asarray(r, float), 3)
    v, f, n, uv = grid(P, True)
    n = norm(v / r); v = v * r
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    if (fn * n[f[:, 0]]).sum() < 0: f = f[:, ::-1]
    if R is not None: v, n = v @ np.asarray(R).T, n @ np.asarray(R).T
    return v + np.asarray(c, float), f, n, uv


def merge(parts):
    """(v, f, n, uv) parçalarını birleştirir"""
    parts = [p for p in parts if len(p[1])]
    o, V, Fc, N, U = 0, [], [], [], []
    for v, f, n, uv in parts:
        V.append(v); Fc.append(f + o); N.append(n); U.append(uv if uv is not None else np.zeros((len(v), 2))); o += len(v)
    return np.concatenate(V), np.concatenate(Fc).astype(np.int32), np.concatenate(N), np.concatenate(U)


def xform(part, R=None, t=None, s=None):
    v, f, n, uv = part
    if s is not None: v = v * np.asarray(s, float)
    if R is not None: v, n = v @ np.asarray(R).T, n @ np.asarray(R).T
    if t is not None: v = v + np.asarray(t, float)
    return v, f, n, uv


def mirror(part):
    v, f, n, uv = part
    m = np.array([-1, 1, 1.])
    return v * m, f[:, ::-1], n * m, uv


class Poly2D:
    """Kapalı spline çokgen; sd(x, y) içeride negatif uzaklık verir (önceden hesaplanmış tablo)"""

    def __init__(s, pts, pad=.25, res=420, closed=True, smooth=True):
        s.pts = resample(pts, 260, True, smooth)
        lo, hi = s.pts.min(0) - pad, s.pts.max(0) + pad
        s.lo, s.h = lo, (hi - lo).max() / res
        n = np.ceil((hi - lo) / s.h).astype(int) + 1
        X, Y = np.meshgrid(lo[0] + np.arange(n[0]) * s.h, lo[1] + np.arange(n[1]) * s.h, indexing='ij')
        P = np.stack([X.ravel(), Y.ravel()], 1).astype(F)
        a, b = s.pts.astype(F), np.roll(s.pts, -1, 0).astype(F)
        best = np.full(len(P), 1e9, F); wind = np.zeros(len(P), bool)
        for p, q in zip(a, b):
            e = q - p; w = P - p
            t = np.clip((w @ e) / max(e @ e, 1e-12), 0, 1)
            d = w - t[:, None] * e
            best = np.minimum(best, (d * d).sum(1))
            c = ((p[1] > P[:, 1]) != (q[1] > P[:, 1]))
            if c.any(): wind[c] ^= P[c, 0] < (q[0] - p[0]) * (P[c, 1] - p[1]) / (q[1] - p[1]) + p[0]
        s.tab = (np.sqrt(best) * np.where(wind, -1, 1)).reshape(n).astype(F)

    def __call__(s, x, y):
        from scipy.ndimage import map_coordinates
        i = (x - s.lo[0]) / s.h; j = (y - s.lo[1]) / s.h
        d = map_coordinates(s.tab, [np.ravel(i), np.ravel(j)], order=1, mode='nearest').reshape(np.shape(x))
        # tablo dışında uzaklığı büyüt
        ox = np.maximum(np.maximum(-i, i - s.tab.shape[0] + 1), 0) * s.h; oy = np.maximum(np.maximum(-j, j - s.tab.shape[1] + 1), 0) * s.h
        return d + np.hypot(ox, oy)
