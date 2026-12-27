"""Elbise ve takı parçaları: bedene oturan korse, kıvrımlı etekler, pelerin, taş, zincir, topuklu ayakkabı, kumaş dokuları."""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.ndimage import gaussian_filter1d, gaussian_filter
from geo import *
from vucut import *


# ---------- bedene göre ölçü ----------
def radial(sdf, y, a, r0=.62, n=130):
    """(y, açı) için eksenden dışa bakınca bedenin en dış yarıçapı. a = 0 önde, artış +x yönünde"""
    y, a = np.broadcast_arrays(np.asarray(y, float), np.asarray(a, float)); sh = y.shape; y, a = y.ravel(), a.ravel()
    r = np.full(len(y), .0); done = np.zeros(len(y), bool); prev = None
    for q in np.linspace(r0, 0, n):
        f = sdf(np.stack([np.sin(a) * q, y, np.cos(a) * q], 1)); h = (f < 0) & ~done
        if prev is not None and h.any(): r = np.where(h, q + (r0 / (n - 1)) * (-f / np.maximum(prev - f, 1e-9)), r)
        done |= h; prev = f
        if done.all(): break
    return r.reshape(sh)


def loop_on(sdf, c, nrm, off=.003, n=72, r0=.3, x0=(0, 0, 1.)):
    """verilen düzlemde bedeni saran halka: noktalar ve dışa yönler"""
    c, w = np.asarray(c, float), norm(np.asarray(nrm, float)); u = np.asarray(x0, float); u = norm(u - (u @ w) * w); v = np.cross(w, u)
    a = np.linspace(0, TAU, n, endpoint=False); D = np.cos(a)[:, None] * u + np.sin(a)[:, None] * v
    lo, hi = np.zeros(n), np.full(n, r0); 
    # içeriden dışa: ilk çıkış
    rs = np.linspace(0, r0, 160); ins = np.stack([sdf(c + D * r) for r in rs]) < off
    k = np.argmin(ins, 0); lo, hi = rs[np.maximum(k - 1, 0)], rs[k]
    for _ in range(18):
        m = (lo + hi) / 2; i = sdf(c + D * m[:, None]) < off; lo, hi = np.where(i, m, lo), np.where(i, hi, m)
    return c + D * lo[:, None], D


def shell(sdf, off, region, lo, hi, h=.0065, target=9000, eps=.0016, uvs=(1, 1)):
    target = int(target * (.5 if LOD['k'] < 1 else 1))
    """bedenin dışına oturan kumaş: offset yüzeyi + bölgeye göre temiz kesim. Döner: parça, sınır eğrileri"""
    v, f, n = polygonize(lambda p: sdf(p) - off, lo, hi, h, target, eps=eps)
    v, f, (n,), L = clip(v, f, region, (n,))
    a = np.arctan2(v[:, 0], v[:, 2]); uv = np.stack([a / TAU + .5, (hi[1] - v[:, 1]) / (hi[1] - lo[1])], 1) * uvs
    # arkadaki dikişte u atlamasın
    A = a[f]; bad = (A.max(1) - A.min(1)) > np.pi
    if bad.any():
        fix = np.unique(f[bad]); fix = fix[a[fix] < 0]; m = {o: len(v) + i for i, o in enumerate(fix)}
        v, n = np.vstack([v, v[fix]]), np.vstack([n, n[fix]]); uv = np.vstack([uv, uv[fix] + [uvs[0], 0]])
        g = f[bad]; f[bad] = np.vectorize(lambda i: m.get(i, i))(g)
    return (v, f, n, uv), [(v[i], n[i], c) for i, c in L if len(i) > 6]


def piping(loops, r=.0026, sides=6, off=.0008, step=.006):
    """kesim kenarlarına biye"""
    out = []
    for p, n, closed in loops:
        L = np.linalg.norm(np.diff(p, axis=0), axis=1).sum(); m = max(8, int(L / step))
        q = resample(p, m, closed, False); N = np.stack([np.interp(np.linspace(0, 1, m), np.linspace(0, 1, len(n)), n[:, i]) for i in range(3)], 1)
        if closed: q = gaussian_filter1d(q, 1.2, axis=0, mode='wrap')
        out.append(tube(q + norm(N) * off, r, sides=sides, closed=closed, up=norm(N)))
    return merge(out)


# ---------- etek ----------
def folds(a, n, seed=0, sharp=.35):
    """düzensiz kumaş kıvrımı: -1..1"""
    r = np.random.default_rng(seed); p = r.uniform(0, TAU, 5)
    b = a + .20 * np.sin(2 * a + p[0]) / 2 + .16 * np.sin(3 * a + p[1]) / 2
    c = np.cos(n * b + p[2]); c = np.sign(c) * np.abs(c) ** (1 - sharp)
    return .74 * c + .18 * np.cos((2 * n + 1) * b + p[3]) + .16 * np.cos((n // 2 + 1) * a + p[4])


def skirt(body, prof, top=1.050, bottom=.012, n=9, amp=.10, ease=.006, rows=44, cols=168, seed=0, zs=.94, hem=None, start=.10, back=0, gather=0, arc=None, by_y=None, kz=None, tpow=1.15):
    """prof: t (0 bel, 1 etek ucu) -> yarıçap. hem(a) uç yüksekliği farkı; back: arkada kuyruk uzaması"""
    if LOD['k'] < 1: rows, cols = round(rows * .62), round(cols * .62)
    a = np.linspace(-np.pi, np.pi, cols + 1) if arc is None else np.linspace(arc[0], arc[1], cols + 1)
    t = np.linspace(0, 1, rows + 1) ** tpow; Tt, A = np.meshgrid(t, a, indexing='ij')
    ytop = top + 0 * A if not callable(top) else top(A)
    y = ytop + (bottom - ytop) * Tt
    if hem is not None: y = y + hem(A) * sstep(.15, 1, Tt) ** 1.3
    Tq = Tt if by_y is None else np.clip((by_y[0] - y) / (by_y[0] - by_y[1]), 0, 1)      # by_y: katlar aynı kalıbı paylaşır, birbirini delmez
    R = curve(prof)(Tq); g = sstep(start, 1, Tq) ** .9
    fo = folds(A, n, seed); sm = folds(A, n * 2 + 3, seed + 7, .1)
    R = R * (1 + amp * g * fo + .22 * amp * sstep(.5, 1, Tq) * sm)
    if gather: R = R + gather * np.cos(A * (n * 5 + 1)) * sstep(0, .03, Tt) * (1 - sstep(.10, .42, Tt))
    kz = zs if kz is None else kz
    bk = sstep(.45, 1, -np.cos(A)); R = R * (1 + back * bk * sstep(.35, 1, Tq) ** 1.4)
    # bedenin üstünden geçsin
    yy = np.linspace(min(top if not callable(top) else 1.1, 1.1), max(.05, bottom), 34); aa = np.linspace(-np.pi, np.pi, 49)
    rb = radial(lambda p: smin(body.torso(p, .08), body.legs(p), .05), yy[:, None], aa[None], .3, 90)
    rb = gaussian_filter(rb, (0, 1.2), mode=('nearest', 'wrap'))
    from scipy.interpolate import RegularGridInterpolator
    f = RegularGridInterpolator((yy[::-1], aa), rb[::-1], bounds_error=False, fill_value=None)
    B = f(np.stack([np.clip(y, yy[-1], yy[0]), (A + np.pi) % TAU - np.pi], -1)) + ease
    zz = np.where(np.cos(A) != 0, np.sqrt(np.sin(A) ** 2 + (np.cos(A) * kz) ** 2), 1); R = smax(B, R * zz, .02)
    y = np.maximum(y, .006 + .004 * (1 + fo))
    P = np.stack([np.sin(A) * R, y, np.cos(A) * R], -1)
    uv = np.stack([(A / TAU + .5), Tt], -1)
    v, fc, nr, uv = grid(P, arc is None, uv)
    q = np.cross(v[fc[:, 1]] - v[fc[:, 0]], v[fc[:, 2]] - v[fc[:, 0]]); c = v[fc[:, 0]] * [1, 0, 1]
    if (q * c).sum() < 0: fc = fc[:, ::-1]
    if (nr * (v * [1, 0, 1])).sum() < 0: nr = -nr
    return (v, fc, nr, uv), P


def edge(P, row=-1, r=.004, off=0, sides=5, closed=True):
    """etek ucuna biye ya da simli şerit"""
    p = P[row]; return tube(p[:-1] if closed else p, r, sides=sides, closed=closed)


# ---------- taş, metal ----------
def flat(v, f, uv=None):
    p = v[f].reshape(-1, 3); n = np.cross(p[1::3] - p[0::3], p[2::3] - p[0::3]); n = np.repeat(norm(n), 3, 0)
    return p, np.arange(len(p), dtype=np.int32).reshape(-1, 3), n, np.zeros((len(p), 2))


def gem(c, r, dirn=(0, 0, 1.), k=8, sy=1.0, up=(0, 1., 0), deep=.55):
    """yüzleri düz kesimli taş; dirn yönüne bakar"""
    w = norm(np.asarray(dirn, float)); u = np.asarray(up, float); u = u - (u @ w) * w
    u = norm(u) if np.linalg.norm(u) > 1e-4 else norm(np.cross(w, [1., 0, 0])); s = np.cross(u, w)
    a = np.arange(k) / k * TAU + np.pi / k; ring = lambda R, z: (np.cos(a) * R)[:, None] * s + (np.sin(a) * R * sy)[:, None] * u + z * w
    V = np.vstack([ring(r * .58, r * .34), ring(r, r * .06), ring(r * .55, -r * deep * .6), [w * r * .34], [w * -r * deep]]); F_ = []
    for i in range(k):
        j = (i + 1) % k; F_ += [(3 * k, i, j), (i, k + i, k + j), (i, k + j, j), (k + i, 2 * k + i, 2 * k + j), (k + i, 2 * k + j, k + j), (2 * k + i, 3 * k + 1, 2 * k + j)]
    p = flat(V, np.array(F_)); 
    if (p[2] * p[0]).sum() < 0: p = flat(V, np.array(F_)[:, ::-1])
    return p[0] + np.asarray(c, float), p[1], p[2], p[3]


def torus(c, R, r, nrm=(0, 1., 0), n=40, sides=8, sx=1.0):
    w = norm(np.asarray(nrm, float)); u = norm(np.cross(w, [1., 0, 0]) if abs(w[0]) < .9 else np.cross(w, [0, 1., 0])); s = np.cross(u, w)
    a = np.linspace(0, TAU, n, endpoint=False); p = np.asarray(c, float) + (np.cos(a) * R * sx)[:, None] * s + (np.sin(a) * R)[:, None] * u
    return tube(p, r, sides=sides, closed=True, up=w)


def star(c, R, r, dirn, up=(0, 1., 0), k=5, d=.3, sp=0):
    """kabartma yıldız"""
    w = norm(np.asarray(dirn, float)); u = np.asarray(up, float); u = norm(u - (u @ w) * w); s = np.cross(u, w)
    a = np.arange(2 * k) / (2 * k) * TAU + np.pi / 2; q = np.where(np.arange(2 * k) % 2 == 0, R, r)
    if sp: q = np.where(np.arange(2 * k) % (2 * k // (k // 2 if k > 5 else 1) if k > 5 else 99) == 0, R * (1 + sp), q)
    V = np.vstack([(np.cos(a) * q)[:, None] * s + (np.sin(a) * q)[:, None] * u, [w * R * d], [-w * R * d]]); m = 2 * k
    F_ = [(m, i, (i + 1) % m) for i in range(m)] + [(m + 1, (i + 1) % m, i) for i in range(m)]
    p = flat(V, np.array(F_)); p = p if (p[2] * p[0]).sum() > 0 else flat(V, np.array(F_)[:, ::-1])
    return p[0] + np.asarray(c, float), p[1], p[2], p[3]


def leaf(c, d, nrm, L, W, bend=.25, fold=.25, rows=8, cols=5):
    """ortadan katlı yaprak ya da taç yaprağı; d boyunca uzanır, nrm yönüne bakar"""
    d, w = norm(np.asarray(d, float)), np.asarray(nrm, float); w = norm(w - (w @ d) * d); s = np.cross(d, w)
    t = np.linspace(0, 1, rows)[:, None]; x = np.linspace(-1, 1, cols)[None]
    h = W * np.sin(np.pi * t ** .8) ** .85 * (1 - .15 * t)
    P = np.asarray(c, float) + (t * L)[..., None] * d + (x * h)[..., None] * s + ((-np.abs(x) * h * fold + bend * L * t * t))[..., None] * w
    v, f, n, uv = grid(P)
    q = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    if (q @ w).sum() < 0: f = f[:, ::-1]
    if (n @ w).sum() < 0: n = -n
    return v, f, n, uv


def plate(pts, c, dirn, up, depth=.003, bev=.0012):
    """iki boyutlu yıldızsı çokgenden ince levha (taç dilimi, çini parçası)"""
    w = norm(np.asarray(dirn, float)); u = np.asarray(up, float); u = norm(u - (u @ w) * w); s = np.cross(u, w); p = np.asarray(pts, float); m = p.mean(0); q = m + (p - m) * (1 - bev / np.maximum(np.linalg.norm(p - m, axis=1), 1e-6))[:, None]; n = len(p)
    X = lambda a, z: np.asarray(c, float) + a[:, :1] * s + a[:, 1:] * u + z * w
    V = np.vstack([X(q, depth), X(p, depth - bev), X(p, 0 * depth), X(m[None], depth), X(m[None], 0)]); F_ = []
    for i in range(n):
        j = (i + 1) % n; F_ += [(3 * n, i, j), (i, n + i, n + j), (i, n + j, j), (n + i, 2 * n + i, 2 * n + j), (n + i, 2 * n + j, n + j), (3 * n + 1, 2 * n + j, 2 * n + i)]
    F_ = np.array(F_); k = np.cross(V[F_[0][1]] - V[F_[0][0]], V[F_[0][2]] - V[F_[0][0]])
    return flat(V, F_ if k @ w > 0 else F_[:, ::-1])


def seeds_tex(cols=(('#8f1230', .0), ('#c41f3f', .5), ('#f0634f', 1.)), nx=64, ny=26, w=1536, h=1024, seed=3):
    """nar taneleri: kaydırmalı dizilmiş parlak damla payetler. Döner: renk, kabartma"""
    r = np.random.default_rng(seed); Y, X = np.meshgrid((np.arange(h) + .5) / h * ny, (np.arange(w) + .5) / w * nx, indexing='ij'); best = np.full((h, w), 9.); hv = np.zeros((h, w)); idv = np.zeros((h, w)); rnd = r.random((ny + 3, nx))
    for dy in (-1, 0, 1):
        ry = np.floor(Y) + dy; off = (ry % 2) * .5; cx = np.floor(X - off)
        for dx in (0, 1):
            c = cx + dx; u = X - off - c; v = Y - ry - .5; u = u - 0; e = np.sqrt((u / (.50 - .16 * np.clip(v, -.8, .8))) ** 2 + (v / .74) ** 2); m = e < best
            best = np.where(m, e, best); idv = np.where(m, rnd[(ry.astype(int) + 1) % (ny + 3), c.astype(int) % nx], idv)
    hgt = np.sqrt(np.clip(1 - best ** 2, 0, 1)); k = np.array([b for _, b in cols]); C = np.array([[int(a[i:i + 2], 16) for i in (1, 3, 5)] for a, _ in cols]) / 255
    t = np.clip(.62 * idv + .38 * hgt, 0, 1); col = np.stack([np.interp(t, k, C[:, i]) for i in range(3)], -1) * (.45 + .55 * sstep(0, .5, hgt))[..., None]
    gy, gx = np.gradient(gaussian_filter(hgt, 1.0, mode='wrap')); nx_, ny_ = -gx * 9, gy * 9; L = np.sqrt(nx_ ** 2 + ny_ ** 2 + 1)
    return Image.fromarray((np.clip(col, 0, 1) * 255).astype('u1')), Image.fromarray(((np.stack([nx_ / L, ny_ / L, 1 / L], -1) * .5 + .5) * 255).astype('u1'))


def heels(body, sx=1):
    """topuklu ayakkabı: ayağın üstüne oturan kabuk ve ince topuk"""
    foot = lambda p: body.legs(p)
    def region(p): 
        z, y = p[:, 2], p[:, 1]; return np.where(z > .085, .034 - (y - .012) * 1.0, np.where(z > .02, .030 + (.085 - z) * .18 - (y - (.052 - .55 * z)), .118 - y + .15 * z)) * 1.0
    (v, f, n, uv), L = shell(foot, .0035, lambda p: np.minimum(region(p), p[:, 0]), (.0, -.02, -.10), (.12, .16, .19), .0042, 2600)
    pts = [(.0595, .076, -.058), (.0597, .045, -.052), (.060, .012, -.047), (.060, .001, -.046)]
    h = tube(np.array(pts), [.0135, .0066, .0046, .0052], sides=10); sole = ball((.0615, .0045, .095), (.031, .0045, .055), 16, 6)
    m = merge([(v, f, n, uv), h, sole]); return m if sx > 0 else mirror(m)


# ---------- kumaş dokuları ----------
class Cloth:
    """yüksek çözünürlükte çizip küçülten kumaş dokusu; alfa kanalı sim haritasıdır"""

    def __init__(s, w=2048, h=1024, ss=1):
        s.w, s.h, s.k = w * ss, h * ss, ss; s.im = Image.new('RGB', (s.w, s.h)); s.g = Image.new('L', (s.w, s.h), 0)
        s.d, s.dg = ImageDraw.Draw(s.im), ImageDraw.Draw(s.g)

    def grad(s, stops, wob=0, seed=1):
        y = np.linspace(0, 1, s.h)[:, None] + 0 * np.zeros((1, s.w)); r = np.random.default_rng(seed); x = np.linspace(0, TAU, s.w)[None]
        if wob: y = y + wob * (np.sin(3 * x + r.uniform(0, 6)) * .5 + np.sin(5 * x + r.uniform(0, 6)) * .3 + np.sin(8 * x + r.uniform(0, 6)) * .2) * sstep(0, .4, y)
        k = np.array([a for a, _ in stops]); C = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for _, c in stops])
        s.im.paste(Image.fromarray(np.stack([np.interp(y, k, C[:, i]) for i in range(3)], -1).astype('u1'))); return s

    def pt(s, x, y): return (x * s.w, y * s.h)

    def poly(s, pts, col, glit=0):
        for o in (-1, 0, 1):
            q = [((x + o) * s.w, y * s.h) for x, y in pts]
            if max(a for a, _ in q) < 0 or min(a for a, _ in q) > s.w: continue
            if col: s.d.polygon(q, fill=col)
            if glit: s.dg.polygon(q, fill=glit)

    def line(s, pts, col, w, glit=0):
        for o in (-1, 0, 1):
            q = [((x + o) * s.w, y * s.h) for x, y in pts]
            if max(a for a, _ in q) < -9 or min(a for a, _ in q) > s.w + 9: continue
            if col: s.d.line(q, fill=col, width=max(1, round(w * s.k)), joint='curve')
            if glit: s.dg.line(q, fill=glit, width=max(1, round(w * s.k)), joint='curve')

    def dot(s, x, y, r, col, glit=0, ry=None):
        ry = ry or r; X, Y = x * s.w, y * s.h; r *= s.k; ry *= s.k
        if col: s.d.ellipse((X - r, Y - ry, X + r, Y + ry), fill=col)
        if glit: s.dg.ellipse((X - r, Y - ry, X + r, Y + ry), fill=glit)

    def metal(s, rough=.42, w=1024, h=512, mrough=.28):
        """sim kanalını metal işleme maskesine çevirir (yeşil: pürüz, mavi: metal)"""
        g = np.asarray(s.g.resize((w, h), Image.LANCZOS), float) / 255; o = np.zeros((h, w, 3), 'u1'); o[..., 1] = (rough + (mrough - rough) * g) * 255; o[..., 2] = g * 255; return Image.fromarray(o)

    def leaf(s, x, y, L, W, ang, col, glit=0, vein=None):
        """dokuda yaprak / taç yaprağı; ang: derece, 0 yukarı. L, W yükseklik oranı"""
        q = getattr(s, 'q', s.h / s.w); t = np.linspace(0, 1, 12); hw = W * np.sin(np.pi * t ** .8) ** .9; a = np.radians(ang); P = [(u, v) for u, v in zip(-hw, t * L)] + [(u, v) for u, v in zip(hw[::-1], t[::-1] * L)]
        s.poly([(x + (u * np.cos(a) + v * np.sin(a)) * q, y - (-u * np.sin(a) + v * np.cos(a))) for u, v in P], col, glit)
        if vein: s.line([(x, y), (x + L * .85 * np.sin(a) * q, y - L * .85 * np.cos(a))], vein, 2)

    def out(s, w=None, h=None):
        z = (w or s.w // s.k, h or s.h // s.k); im = s.im.resize(z, Image.LANCZOS); im.putalpha(s.g.resize(z, Image.LANCZOS)); return im


def weave_normal(n=256, amp=.25, seed=2):
    """ince saten dokusu için kabartma"""
    r = np.random.default_rng(seed); z = gaussian_filter(r.normal(size=(n, n)), (.7, 2.2), mode='wrap') + gaussian_filter(r.normal(size=(n, n)), (2.2, .7), mode='wrap')
    z /= z.std(); gy, gx = np.gradient(z); L = np.sqrt((amp * gx) ** 2 + (amp * gy) ** 2 + 1)
    return Image.fromarray(((np.stack([-amp * gx / L, amp * gy / L, 1 / L], -1) * .5 + .5) * 255).astype('u1'))


def sleeve(prof, t0=-.35, t1=1.0, n=8, amp=.08, rows=18, cols=48, seed=0, hem=None):
    """kolun çevresinde açılan kol ağzı. t: 0 dirsek, 1 bilek, eksi üst kol. Döner: parça, ızgara, eksen noktaları"""
    a = np.linspace(-np.pi, np.pi, cols + 1); t = np.linspace(t0, t1, rows + 1); C = np.stack([mix(EL, WR, x) if x >= 0 else mix(EL, SH, -x) for x in t]); C = gaussian_filter1d(C, 1.2, axis=0, mode='nearest'); T_ = norm(np.gradient(C, axis=0)); q = np.linspace(0, 1, rows + 1)
    F1 = norm(np.array([0, 0, 1.]) - T_ * T_[:, 2:3]); S = np.cross(T_, F1); R = curve(prof)(q)[:, None] * (1 + amp * (sstep(.1, 1, q)[:, None]) * folds(a, n, seed)[None]); ln = 0 if hem is None else hem(a)[None] * sstep(.3, 1, q)[:, None]
    P = C[:, None] + F1[:, None] * (np.cos(a)[None] * R)[..., None] + S[:, None] * (np.sin(a)[None] * R)[..., None] + T_[:, None] * np.broadcast_to(ln, R.shape)[..., None]
    v, f, nr, uv = grid(P, True); c = np.repeat(C, cols + 1, 0)
    if (nr * (v - c)).sum() < 0: nr = -nr
    k = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    if (k * (v[f[:, 0]] - c[f[:, 0]])).sum() < 0: f = f[:, ::-1]
    return (v, f, nr, uv), P, c


def ribbon(path, w, up, folds_=0, seed=0, cols=9, ph=0):
    """rüzgârda dalgalanan kurdele"""
    p = np.asarray(path, float); t, S, U = frames(p, np.asarray(up, float)); x = np.linspace(-1, 1, cols); w = np.broadcast_to(w, len(p)); q = np.linspace(0, 1, len(p))
    P = p[:, None] + S[:, None] * (x[None] * w[:, None])[..., None] + U[:, None] * (folds_ * np.sin(x[None] * 3.2 + q[:, None] * 9 + ph))[..., None]
    return grid(P)
