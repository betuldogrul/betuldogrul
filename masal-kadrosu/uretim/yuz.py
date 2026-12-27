"""Özgün bebek yüzü: SDF ile yontulmuş kafa, göz küreleri, kapaklar, kirpikler ve makyaj dokusu.
Birim: 1 = kafa yüksekliğinin yarısı. +z öne, +y yukarı bakar."""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from geo import *

BASE = dict(
    # önden siluet: yarı genişlik
    W=[(-.985, .10), (-.93, .182), (-.86, .258), (-.76, .340), (-.62, .438), (-.46, .530), (-.3, .598), (-.14, .640), (.02, .655), (.2, .658)],
    # yandan profil: orta çizginin derinliği (burun ve dudak hariç)
    P=[(-.985, .50), (-.94, .625), (-.87, .695), (-.79, .688), (-.70, .650), (-.60, .660), (-.48, .680), (-.36, .682), (-.2, .668), (-.04, .660), (.08, .672), (.24, .70)],
    eye=(.308, -.080, .342), R=.250, lid=.271,
    # göz açıklığı (içten dışa), göz merkezine göre
    up=[(-.198, -.066), (-.172, -.024), (-.124, .030), (-.055, .073), (.025, .092), (.105, .088), (.172, .066), (.230, .046)],
    lo=[(-.196, -.066), (-.150, -.088), (-.08, -.108), (.01, -.115), (.095, -.094), (.166, -.038), (.230, .046)],
    nose=dict(y=-.335, tip=.150, bridge=1.0, width=1.0),
    lips=dict(y=-.606, w=.200, up=.058, lo=.082, fu=1.0, fl=1.0, smile=.050, bow=.012),
    cheek=.036, socket=.050, chin=.016, brow=[(-.165, .232, .024), (-.10, .272, .031), (.0, .308, .030), (.095, .328, .023), (.185, .306, .013), (.262, .252, .002)],
)


class Face:
    def __init__(s, **kw):
        s.k = {**BASE, **{a: b for a, b in kw.items() if not isinstance(b, dict)}}
        for a in ('nose', 'lips'): s.k[a] = {**BASE[a], **kw.get(a, {})}
        k = s.k
        s.W, s.P = curve(k['W']), curve(k['P'])
        s.e = np.array(k['eye']); s.R, s.Rl = k['R'], k['lid']
        s.Up, s.Lo = resample(k['up'], 160), resample(k['lo'], 160)
        s.open = Poly2D(np.vstack([s.Up, s.Lo[-2:0:-1]]), smooth=False)
        # taban elipsoidi ve ölçülü bükme tabloları
        s.Ec, s.Er, s.Et = (0, -.13, .12), (.64, .89, .60), rot('x', 20)
        ys = np.linspace(-.985, .9, 400); (ea, eb, ec), (_, yc, zc) = s.Er, s.Ec; dy = ys - yc
        S_, C_ = np.sin(np.radians(20)), np.cos(np.radians(20)); hb = np.sqrt((eb * C_) ** 2 + (ec * S_) ** 2)
        w0 = ea * np.sqrt(np.clip(1 - (dy / hb) ** 2, .0025, 1))
        A = S_ ** 2 / eb ** 2 + C_ ** 2 / ec ** 2; B = 2 * dy * S_ * C_ * (1 / eb ** 2 - 1 / ec ** 2); C = dy ** 2 * (C_ ** 2 / eb ** 2 + S_ ** 2 / ec ** 2) - 1
        z0 = zc + (-B + np.sqrt(np.maximum(B * B - 4 * A * C, 0))) / (2 * A)
        bl = 1 - sstep(.10, .62, ys)
        s.w0 = curve(list(zip(ys, w0))); s.sq = curve(list(zip(ys, .30 * bl * sstep(-.98, -.60, ys))))
        s.Dz = curve(list(zip(ys, (s.P(ys) - z0) * bl))); s.Tx = curve(list(zip(ys, 1 + (np.clip(s.W(ys) / w0, .3, 1.8) - 1) * bl)))
        s.lipcurves()

    # ---------- dudak eğrileri ----------
    def lipcurves(s):
        L = s.k['lips']; w, y = L['w'], L['y']
        c = y + L['smile']
        s.ym = curve([(0, y - .004), (.22 * w, y + .005), (.5 * w, y + .001), (.8 * w, y + .4 * L['smile']), (w, c)], 'cubic')
        s.yu = curve([(0, y + L['up'] - L['bow']), (.23 * w, y + L['up']), (.5 * w, y + L['up'] * .80 + .002), (.78 * w, y + L['up'] * .42 + .45 * L['smile']), (w, c + .002)], 'cubic')
        s.yl = curve([(0, y - L['lo']), (.3 * w, y - L['lo'] * .97), (.6 * w, y - L['lo'] * .68), (.84 * w, y - L['lo'] * .24 + .3 * L['smile']), (w, c - .002)], 'cubic')

    # ---------- öne doğru kabartma alanı ----------
    def relief(s, x, y):
        k = s.k; ax = np.abs(x); N, L = k['nose'], k['lips']; ex, ey, _ = s.e
        d = np.zeros_like(x)
        # göz çukuru: burun kökü ile göz arasında ve üst kapağın üstünde daha derin
        d -= k['socket'] * gauss(ax - ex * .92, .185) * gauss(y - (ey + .075), .115)
        d -= k['socket'] * .80 * gauss(ax - .118, .050) * gauss(y - (ey + .06), .10)
        d -= .005 * gauss(ax - ex, .17) * gauss(y - (ey - .190), .050)
        d += .004 * gauss(ax - ex, .13) * gauss(y - (ey - .142), .030)              # göz altı dolgunluğu
        d += .012 * gauss(ax - .30, .18) * gauss(y - .245, .07)                     # kaş kemeri
        d += k['cheek'] * gauss(ax - .355, .165) * gauss(y + .285, .145)               # elmacık
        d -= .012 * gauss(ax - .37, .12) * gauss(y + .58, .11)                      # yanak altı
        d += k['chin'] * gauss(ax, .10) * gauss(y + .865, .075)                     # çene ucu
        d -= .014 * gauss(ax, .12) * gauss(y - (L['y'] - L['lo'] - .045), .032)                          # dudak altı
        # burun
        h, yn = N['tip'], y - N['y']; br = N['bridge']
        ridge = curve([(-.20, 0), (-.128, 0), (-.106, .030), (-.080, .46 * h), (-.045, .86 * h), (-.006, h), (.045, .87 * h), (.125, .60 * h * br),
                       (.215, .39 * h * br), (.305, .25 * h * br), (.395, .13 * h), (.49, .035 * h), (.58, 0)])
        wid = curve([(-.15, .060), (-.08, .062), (-.02, .063), (.06, .055), (.18, .047), (.31, .050), (.42, .070), (.55, .10)])
        u = ax / (wid(yn) * N['width'])
        d += ridge(yn) * np.exp(-np.abs(u) ** 1.9 * .78)
        d += .020 * gauss(ax, .046) * gauss(yn + .002, .036)                        # uç
        d += .046 * gauss(ax - .064 * N['width'], .030) * np.exp(-(np.abs(yn + .052) / .038) ** 2.5)   # kanatlar
        d -= .010 * gauss(ax - .104 * N['width'], .017) * gauss(yn + .034, .035)    # kanat oluğu
        mu = L['y'] + L['up']                                                       # philtrum
        d -= .009 * gauss(ax, .018) * gauss(y - mu - .035, .030)
        d += .005 * gauss(ax - .031, .013) * gauss(y - mu - .035, .030)
        # dudaklar
        w = L['w']; r = np.clip(ax / w, 0, 1); ym, yu, yl = s.ym(np.minimum(ax, w)), s.yu(np.minimum(ax, w)), s.yl(np.minimum(ax, w))
        env = np.clip(1 - r ** 2.4, 0, 1) ** .75
        su = np.clip((y - ym) / np.maximum(yu - ym, .004), 0, 3); sl = np.clip((ym - y) / np.maximum(ym - yl, .004), 0, 3)
        bu = np.where(su < 1.6, (.62 + .38 * sstep(0, .34, su)) * (1 - sstep(.30, 1.55, su)), 0)
        bl = np.where(sl < 1.5, (.50 + .50 * sstep(0, .45, sl)) * (1 - sstep(.50, 1.45, sl)), 0)
        up = y >= ym
        d += np.where(up, .050 * L['fu'] * bu, .066 * L['fl'] * bl) * env
        d -= .013 * gauss(y - ym, .0075) * np.clip(1 - r ** 5, 0, 1)
        d += .010 * L['fu'] * gauss(ax, .028) * gauss(y - (ym + .022), .018)         # üst dudak ortası
        d -= .020 * gauss(ax - w * 1.07, .028) * gauss(y - (L['y'] + L['smile']), .030)  # ağız köşesi
        d += .012 * gauss(ax, .22) * gauss(y - L['y'], .10)
        return d

    def front(s, x, y, z):
        return sstep(.05, .34, z)

    def skin(s, p):
        """kapaksız ten yüzeyi"""
        x, y, z = p[..., 0], p[..., 1], p[..., 2]
        z = z - s.relief(x, y) * s.front(x, y, z)
        xa = np.abs(x) / s.Tx(y).astype(p.dtype); r = np.clip(xa / s.w0(y).astype(p.dtype), 1e-4, 1.6)
        q = np.stack([xa * r ** s.sq(y).astype(p.dtype), y, z - s.Dz(y).astype(p.dtype)], -1)
        # önü hafif düzleştir (süper elips)
        f = ellipsoid(q, s.Ec, s.Er, s.Et)
        n = np.array([0, -.8415, -.54]); pl = (q - np.array([0, -.955, .44], p.dtype)) @ n.astype(p.dtype)
        f = smax(f, pl, .12)
        c = ellipsoid(np.stack([x, y, z], -1), (0, .27, -.13), (.705, .735, .845))
        return smin(f, c, .20)

    def ears(s, p):
        q = p.copy(); q[..., 0] = np.abs(q[..., 0])
        R = rot('y', -24) @ rot('x', -10)
        c = np.array([.655, -.12, -.10])
        o = ellipsoid(q, c, (.036, .215, .125), R)
        o = smax(o, -ellipsoid(q, c + np.array([.034, .035, .022]), (.034, .135, .075), R), .03)
        o = smin(o, ellipsoid(q, c + np.array([.006, -.15, .035]), (.030, .065, .055), R), .04)
        return o

    def __call__(s, p):
        p = np.asarray(p)
        f = s.skin(p)
        ax = np.abs(p[..., 0]); dx, dy, dz = ax - s.e[0], p[..., 1] - s.e[1], p[..., 2] - s.e[2]
        r = np.sqrt(dx * dx + dy * dy + dz * dz)
        cut = s.open(dx, dy)
        f = smin(f, np.where(dz > -.02, r - s.Rl + .10 * sstep(.045, .17, cut) + .05 * sstep(.02, .10, cut) * sstep(.10, .22, dx), 1), .045)
        f = np.where(dz > 0, smax(f, -cut, .010), f)
        return smin(f, s.ears(p), .035)

    def surf_z(s, x, y, fn=None, lo=0, hi=1.15):
        """verilen (x, y) için ön yüzey derinliği"""
        fn = fn or s; x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        zs = np.linspace(hi, lo, 220); z = np.full(x.shape, lo); done = np.zeros(x.shape, bool); prev = None
        for zz in zs:
            f = fn(np.stack([x, y, np.full(x.shape, zz)], -1)); h = (f < 0) & ~done
            if prev is not None and h.any(): z = np.where(h, zz + (hi - lo) / 219 * (-f / np.maximum(prev - f, 1e-9)), z)
            done |= h; prev = f
        return z

    # ---------- ağ ----------
    def mesh(s, target=26000, h=.0085):
        v, f, n = polygonize(s, (-.80, -1.06, -1.02), (.80, 1.06, 1.02), h, target * 1, refine=3, eps=.0035)
        return v, f, n

    def uv(s, v, f, n):
        """ön yüz (x, y) izdüşümü; arka yüz düz ten noktasına bağlanır"""
        c = v[f].mean(1); nz = n[f].mean(1)[:, 2]
        fr = (c[:, 2] > .02) & (nz > -.25) & (np.abs(c[:, 0]) < .70)
        vv, ff, nn, uu, o = [], [], [], [], 0
        for m, plain in ((fr, False), (~fr, True)):
            ids, inv = np.unique(f[m], return_inverse=True)
            u = np.full((len(ids), 2), .004) if plain else np.stack([(v[ids, 0] + 1) / 2, 1 - (v[ids, 1] + 1.1) / 2], 1)
            vv.append(v[ids]); nn.append(n[ids]); uu.append(u); ff.append(inv.reshape(-1, 3) + o); o += len(ids)
        return np.concatenate(vv), np.concatenate(ff).astype(np.int32), np.concatenate(nn), np.concatenate(uu)

    # ---------- göz ----------
    def eyeball(s, side):
        a = np.linspace(0, TAU, 37); b = np.radians(np.r_[np.linspace(0, 32, 8), np.linspace(40, 100, 7)])
        S, C = np.sin(b)[:, None], np.cos(b)[:, None]
        # kornea: iris üstünde hafif bombe
        r = s.R * (1 + .012 * (1 - sstep(np.radians(20), np.radians(34), b)))[:, None]
        P = np.stack([S * np.cos(a) * r, S * np.sin(a) * r, C * np.ones_like(a) * r], -1)
        rr = (b / np.radians(100))[:, None]
        uv = np.stack([.5 + .5 * rr * np.cos(a), .5 - .5 * rr * np.sin(a)], -1)
        v, f, n, uv = grid(P, True, uv); n = norm(v)
        q = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        keep = np.linalg.norm(q, axis=1) > 1e-10; f = f[keep]; q = q[keep]
        if (q * n[f[:, 0]]).sum() < 0: f = f[:, ::-1]
        return v, f, n, uv

    def on_lid(s, xy, r=None, side=1):
        r = r or s.Rl; x, y = xy[..., 0], xy[..., 1]
        return np.stack([x, y, np.sqrt(np.maximum(r * r - x * x - y * y, 1e-4))], -1)

    def lashes(s, n=33, length=1.0, curl=1.0, seed=3, lower=True):
        """sağ göz (+x) için kirpikler ve kapak; ikinci dizi göz kapalıyken köşe konumları"""
        rg = np.random.default_rng(seed); A, B = [], []

        def lash(root, out, upv, L, w, sag, bend):
            t = np.linspace(0, 1, 7)[:, None]
            c = root + L * (out * (t * (1 - .22 * t)) + upv * (bend * t ** 2.1 - sag * t * (1 - t)))
            return c, w * (1 - t[:, 0] ** 1.5 * .95)
        ts = np.linspace(.04, 1, n)
        for i, t in enumerate(ts):
            j = t * 159; a = s.Up[min(159, int(j))]
            jt = rg.normal(0, 1, 2); c3 = (i % 3 - 1) * -.055 * sstep(.3, .7, t)     # üçlü kümeler
            fan = mix(-.40, 1.0, sstep(0, 1, t)) + c3 + .02 * jt[0]
            L = (.050 + .078 * sstep(0, .82, t) - .014 * sstep(.90, 1, t)) * length * (1 + .035 * jt[1]) * (1.0 if i % 3 == 1 else .88)
            res = []
            for shut in (0, 1):
                e = a if not shut else s.Lo[min(159, int(j))] + np.array([0, .004])
                root = s.on_lid(e, s.Rl + .001); nr = norm(root)
                upv = norm(np.array([0, 1, 0.]) - nr[1] * nr)
                sd = norm(np.cross(upv, nr))
                if not shut: o = norm(nr * .90 + upv * .05 + sd * fan * .66); c, w = lash(root, o, norm(upv + sd * fan * .30), L, .0060, .16, .80 * curl)
                else: o = norm(nr * .80 - upv * .75 + sd * fan * .66); c, w = lash(root, o, norm(upv * .8 + sd * fan * .2), L, .0060, .05, .30 * curl)
                res.append(tube(c, w, w * .8, sides=4, up=upv))
            A.append(res[0]); B.append(res[1][0])
        if lower:
            for t in np.linspace(.34, .96, 13):
                e = s.Lo[int(t * 159)]; root = s.on_lid(e, s.Rl + .001); nr = norm(root); upv = norm(np.array([0, 1, 0.]) - nr[1] * nr); sd = np.cross(upv, nr)
                o = norm(nr * .75 - upv * .62 + sd * mix(-.3, .75, t)); L = (.020 + .020 * t) * length
                tt = np.linspace(0, 1, 5)[:, None]; c = root + L * (o * tt - upv * .10 * tt ** 2)
                m = tube(c, .0034 * (1 - tt[:, 0] * .9), sides=3, up=upv); A.append(m); B.append(m[0])
        # kapak kenarı: ince koyu şerit (göz kalemi)
        pts, th = s.Up[::4], None
        w = .0052 + .0085 * np.linspace(0, 1, len(pts)) ** 1.3
        a = tube(s.on_lid(pts, s.Rl - .004), w, w * .9, sides=6, up=norm(s.on_lid(pts))); lo = s.Lo[::4] + np.array([0, .004])
        b = tube(s.on_lid(lo, s.Rl - .004), w, w * .9, sides=6, up=norm(s.on_lid(lo)))
        A.append(a); B.append(b[0])
        return merge(A), np.concatenate(B)

    def lidcap(s, rows=14, cols=33):
        """göz kırparken inen kapak; açıkken üst kapağın içinde gizli"""
        r = s.R + .011; t = np.linspace(0, 1, cols); U = resample(s.Up, cols); L = resample(s.Lo, cols)
        top = U + np.array([0, .035]); k = np.linspace(0, 1, rows)[:, None, None]
        op = s.on_lid(top + (U + np.array([0, .006]) - top) * k, r); cl = s.on_lid(top + (L - np.array([0, .012]) - top) * k, r)
        uv = np.stack(np.broadcast_arrays(t[None], k[..., 0]), -1)
        v, f, n, uv = grid(op, False, uv); n = norm(v)
        q = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        if (q * n[f[:, 0]]).sum() < 0: f = f[:, ::-1]
        return (v, f, n, uv), cl.reshape(-1, 3)

    # ---------- gülümseme morfu ----------
    def smile_delta(s, v, amt=1.0):
        L = s.k['lips']; x, y, z = v.T; ax = np.abs(x); sg = np.sign(x); fr = sstep(.2, .45, z)
        d = np.zeros_like(v)
        c = gauss(ax - L['w'] * 1.0, .10) * gauss(y - L['y'], .11) * fr
        d[:, 0] += sg * .030 * c; d[:, 1] += .040 * c; d[:, 2] -= .012 * c
        d[:, 1] -= .010 * gauss(ax, .10) * gauss(y - L['y'] + .04, .07) * fr
        ch = gauss(ax - .36, .15) * gauss(y + .32, .13) * fr
        d[:, 1] += .026 * ch; d[:, 2] += .014 * ch
        return d * amt


# ---------- boya ----------
class Paint:
    def __init__(s, base, n=2048, rough=.5):
        s.n = n; g = (np.arange(n) + .5) / n
        s.x = (g * 2 - 1)[None, :].astype(F); s.y = ((1 - g) * 2 - 1.1)[:, None].astype(F)
        s.X, s.Y = np.broadcast_arrays(s.x, s.y)
        s.c = np.broadcast_to(np.asarray(base, F), (n, n, 3)).copy(); s.r = np.full((n, n), rough, F)

    def over(s, col, a, rough=None):
        a = np.clip(a, 0, 1).astype(F)
        col = np.asarray(col, F)
        s.c += (col - s.c) * a[..., None]
        if rough is not None: s.r += (rough - s.r) * a

    def mul(s, col, a):
        a = np.clip(a, 0, 1).astype(F)[..., None]; s.c *= 1 + (np.asarray(col, F) - 1) * a

    def screen(s, col, a):
        a = np.clip(a, 0, 1).astype(F)[..., None]; s.c = 1 - (1 - s.c) * (1 - np.asarray(col, F) * a)

    def image(s, q=93):
        return Image.fromarray((np.clip(s.c, 0, 1) * 255 + .5).astype('u1'))

    def rough_image(s, n=1024):
        m = np.zeros((s.n, s.n, 3), 'u1'); m[..., 1] = np.clip(s.r, 0, 1) * 255
        return Image.fromarray(m).resize((n, n), Image.LANCZOS)


def srgb_(h): return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], F) / 255


def paint_face(face, m, n=2048):
    """m: makyaj renkleri sözlüğü"""
    C = {k: srgb_(v) for k, v in m.items() if isinstance(v, str) and v.startswith('#')}
    p = Paint(C['skin'], n, m.get('rough', .50)); X, Y = p.X, p.Y; ax = np.abs(X); ex, ey, _ = face.e
    aa = 2.2 / n; ny = face.k['nose']['y']; nw = face.k['nose']['width']
    x, y = ax - ex, Y - ey
    # yanak allığı, burun ucu ve çene sıcaklığı
    u, v = (ax - .43) * .90 + (Y + .27) * .43, -(ax - .43) * .43 + (Y + .27) * .90
    p.over(C['blush'], m.get('blush_a', .36) * np.exp(-((u / .22) ** 2 + (v / .15) ** 2)))
    p.over(C['blush'], .15 * gauss(X, .085) * gauss(Y - ny, .06)); p.over(C['blush'], .10 * gauss(X, .16) * gauss(Y + .88, .09))
    # ışıltı: burun kemeri, elmacık üstü, üst dudak yayı
    hi = C.get('glow', np.array([1, .93, .86], F))
    p.screen(hi, .13 * gauss(X, .022) * sstep(ny - .01, ny + .10, Y) * (1 - sstep(-.05, .08, Y)))
    p.screen(hi, .18 * gauss(X, .024) * gauss(Y - ny - .006, .020))
    uu, vv = (ax - .455) * .86 + (Y + .155) * .5, -(ax - .455) * .5 + (Y + .155) * .86
    p.screen(hi, .17 * gauss(uu, .115) * gauss(vv, .030)); p.r -= .16 * gauss(uu, .13) * gauss(vv, .035)
    p.screen(hi, .15 * gauss(ax - .024, .016) * gauss(Y - (face.k['lips']['y'] + face.k['lips']['up'] + .010), .008))
    # burun gölgeleri
    p.over(C['shade'], .13 * gauss(ax - .072, .018) * sstep(ny, ny + .10, Y) * (1 - sstep(-.02, .12, Y)))
    p.over(C['shade'], .18 * gauss(ax - .100 * nw, .012) * gauss(Y - ny + .046, .024))
    p.over(C['dark'], .55 * np.exp(-(((ax - .040 * nw) / .019) ** 2 + ((Y - ny + .0905 - (ax - .043) * .3) / .0098) ** 2) ** 1.3))
    p.over(C['shade'], .18 * gauss(X, .055) * gauss(Y - ny + .108, .010))
    # göz makyajı
    d = face.open(x, y); upx = np.interp(x, face.Up[:, 0], face.Up[:, 1], left=face.Up[0, 1], right=face.Up[-1, 1]); above = sstep(-.02, .02, y - np.where(x > .15, .012, np.minimum(upx, .02) * .3))
    hgt = np.clip(d, 0, 1)
    out = sstep(-.20, .22, x)
    p.over(C['shadow'], m.get('shadow_a', .72) * above * np.exp(-(hgt / mix(.050, .095, out)) ** 1.8) * sstep(-.215, -.12, x) * (1 - sstep(.235, .33, x)), .38)
    p.over(C['shadow2'], .60 * above * np.exp(-(hgt / .055) ** 2) * sstep(.02, .20, x) * (1 - sstep(.23, .30, x)), .40)
    # kapak kıvrımı
    crease = mix(.040, .060, sstep(-.17, .06, x)) - .012 * sstep(.08, .2, x)
    p.over(C['dark'], .50 * above * gauss(d - crease, .0085) * sstep(-.165, -.08, x) * (1 - sstep(.13, .215, x)))
    p.over(C['shade'], .35 * above * gauss(d - crease - .012, .022) * sstep(-.18, -.08, x) * (1 - sstep(.15, .26, x)))
    # göz kapağı parıltısı, iç köşe ışığı, kaş altı aydınlığı
    p.screen(C['shine'], .42 * above * gauss(d - .020, .012) * gauss(x - .005, .075)); p.r -= .12 * above * gauss(d - .02, .02)
    p.screen(hi, .30 * gauss(x + .188, .026) * gauss(y + .050, .024)); p.screen(hi, .16 * gauss(x - .10, .09) * gauss(y - .225, .022))
    # alt kapak gölgesi ve ince çizgi
    p.over(C['shadow'], .30 * (1 - above) * np.exp(-(hgt / .026) ** 2) * sstep(-.05, .15, x))
    p.over(C['lash'], .62 * (1 - above) * (1 - sstep(.004, .012, d)) * sstep(-.10, .10, x))
    p.over(C['blush'], .5 * (1 - sstep(.0, .02, d)) * gauss(x + .180, .022))
    # göz kalemi ve kuyruk
    th = mix(.006, .021, sstep(-.16, .15, x))
    p.over(C['lash'], above * (1 - sstep(th - aa * 2, th + aa * 2, d)) * sstep(-.185, -.15, x))
    c = face.Up[-1]; w = m.get('wing', 1.0)
    if w:
        wing = Poly2D([(c[0] - .055, c[1] + .036), (c[0] - .005, c[1] + .030), (c[0] + .050 * w, c[1] + .058 * w), (c[0] + .078 * w, c[1] + .082 * w), (c[0] + .036 * w, c[1] + .034 * w), (c[0] + .001, c[1] - .008), (c[0] - .03, c[1] + .004)], pad=.12, res=500)
        p.over(C['lash'], 1 - sstep(-aa, aa * 1.6, wing(x, y)))
    # kaş: yumuşak zemin + tek tek kıllar
    B = np.array(face.k['brow'])
    mid = curve([(a, b) for a, b, _ in B], 'cubic'); hw = curve([(a, c_) for a, _, c_ in B])
    t = (y - mid(x)) / np.maximum(hw(x), .002); inside = (x > B[0, 0] - .01) & (x < B[-1, 0])
    p.over(C['brow'], np.where(inside, .50 * (1 - sstep(.35, 1.0, np.abs(t))) * sstep(B[0, 0] - .01, B[0, 0] + .07, x), 0))
    S = 2; im = Image.new('L', (n * S, n * S)); dr = ImageDraw.Draw(im); rg = np.random.default_rng(11)
    q = lambda a, b: ((a + 1) / 2 * n * S, (1 - (b + 1.1) / 2) * n * S)
    for i in range(230):
        a = i / 229; bx = mix(B[0, 0], B[-1, 0] - .012, a) + rg.normal(0, .003); s0 = rg.uniform(-1, .5); h = float(hw(bx))
        ang = mix(1.42, -.42, sstep(0, .75, a)) + rg.normal(0, .07) - .35 * (s0 + 1) * .4; ln = mix(.050, .040, a) * rg.uniform(.75, 1.15)
        x0, y0 = bx, float(mid(bx)) + s0 * h * .8; pts = []
        for k in np.linspace(0, 1, 7): pts.append((x0 + ln * k * np.cos(ang - .5 * k), y0 + ln * k * np.sin(ang - .5 * k)))
        for sd in (1, -1): dr.line([q(sd * (ex + a_), ey + b_) for a_, b_ in pts], fill=int(rg.uniform(140, 235)), width=max(2, int(n * S * .0011)))
    p.over(C['brow'], np.asarray(im.resize((n, n), Image.LANCZOS), F) / 255 * np.where(ax > .06, 1, 0))
    # dudaklar
    L = face.k['lips']; w = L['w']; xx = np.minimum(ax, w); ym, yu, yl = face.ym(xx), face.yu(xx), face.yl(xx)
    a = sstep(-.005, .004, np.minimum(yu - Y, Y - yl)) * (ax < w + .003); up = Y > ym
    s_ = np.where(up, (Y - ym) / np.maximum(yu - ym, .004), (ym - Y) / np.maximum(ym - yl, .004))
    col = C['lip'] + (C['lip2'] - C['lip']) * (np.where(up, .15, .62) * np.exp(-((s_ - .48) / .30) ** 2) * gauss(ax, w * .55))[..., None]
    col = col + (C['lipd'] - col) * (np.clip(.62 * sstep(.62, 1.05, s_) + .55 * (1 - sstep(0, .22, s_)) + .30 * up, 0, 1) * .75)[..., None]
    p.c += (col.astype(F) - p.c) * a[..., None].astype(F); p.r += (.20 - p.r) * a
    p.over(C['lipd'] * .45, .85 * gauss(Y - ym, .0052) * (ax < w * 1.05) * (1 - sstep(w * .9, w * 1.06, ax)))
    p.over(C['shade'], .30 * gauss(ax - w * 1.05, .020) * gauss(Y - (L['y'] + L['smile'] + .002), .014))
    p.over(C['shade'], .16 * gauss(X, .10) * gauss(Y - (L['y'] - L['lo'] - .028), .016))
    # çiller ve ben
    rg = np.random.default_rng(m.get('seed', 5))
    for _ in range(m.get('freckles', 0)):
        fx, fy, r = rg.choice([-1, 1]) * abs(rg.normal(.26, .13)), rg.normal(-.235, .055), rg.uniform(.0035, .0075)
        if abs(fx) > .55: continue
        p.over(C['shade'], rg.uniform(.35, .7) * np.exp(-(((X - fx) ** 2 + (Y - fy) ** 2) / r ** 2) ** 1.5))
    if 'mole' in m:
        fx, fy = m['mole']; p.over(C['dark'], .9 * np.exp(-(((X - fx) ** 2 + (Y - fy) ** 2) / .0085 ** 2) ** 2))
    # kenarlarda düz tene dön
    e = np.maximum(sstep(.60, .69, ax), 1 - sstep(-1.03, -.97, Y)); e = np.maximum(e, sstep(.62, .72, Y))
    p.over(C['skin'], e, m.get('rough', .50))
    return p


def paint_eye(inner, outer, ring='#1b1020', n=1024, iris=.318, pupil=.37, seed=2, star=False):
    """göz küresi dokusu; iris yarıçapı doku yarıçapının oranı"""
    g = (np.arange(n) + .5) / n * 2 - 1; X, Y = np.meshgrid(g, -g); r = np.hypot(X, Y); a = np.arctan2(Y, X)
    ci, co, cr = srgb_(inner), srgb_(outer), srgb_(ring)
    c = np.ones((n, n, 3), F) * np.array([.985, .975, .975], F)
    c -= (sstep(iris, .95, r) * .10)[..., None] * np.array([.3, 1, 1])
    q = r / iris; rg = np.random.default_rng(seed)
    fib = np.zeros_like(r)
    for k, am in ((37, .30), (61, .28), (97, .22), (149, .20)): fib += am * np.cos(a * k + rg.uniform(0, 6) + 2.2 * np.sin(q * 5 + rg.uniform(0, 6)))
    t = sstep(.30, .98, q)
    ir = ci + (co - ci) * t[..., None]
    ir = ir * (1 + .20 * fib * sstep(.35, .6, q) * (1 - sstep(.85, 1, q)))[..., None]
    # üstten gölge, altta hilal ışık
    vy = Y / iris
    ir = ir * (1 - .50 * sstep(-.1, .95, vy))[..., None]
    ir = ir + (1 - ir) * (.50 * gauss(q - .70, .17) * sstep(.05, .75, -vy))[..., None]
    ir = ir + (cr - ir) * sstep(.84, 1.0, q)[..., None]
    pu = 1 - sstep(pupil - .035, pupil + .035, q); ir = ir * (1 - pu)[..., None] + np.array([.03, .015, .035]) * pu[..., None]
    m = 1 - sstep(.975, 1.02, q); c = c * (1 - m)[..., None] + ir * m[..., None]
    # üst kapağın gözde bıraktığı gölge
    sh = sstep(.10, .44, Y) * .50; c = c * (1 - sh[..., None] * np.array([.75, .85, .80]))
    return Image.fromarray((np.clip(c, 0, 1) * 255 + .5).astype('u1'))
