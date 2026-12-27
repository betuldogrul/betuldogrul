"""Karakter kurucusu: parçaları toplar, iskelete bağlar, GLB yazar."""
import hashlib, os, pickle, tempfile
import numpy as np
from geo import *
from glb import *
from yuz import *
from vucut import *
from sac import *
from elbise import *
from hareket import Moves

CACHE = os.environ.get('MASAL_ONBELLEK', os.path.join(tempfile.gettempdir(), 'masal-onbellek'))
HERE = os.path.dirname(os.path.abspath(__file__))


def cached(key, files, fn):
    """ağır adımları (kafa ağı, makyaj, uzaklık alanı) girdi değişmedikçe yeniden hesaplamaz"""
    os.makedirs(CACHE, exist_ok=True)
    src = ''.join(open(f'{HERE}/{f}.py').read() for f in files)
    p = f'{CACHE}/{hashlib.md5((repr(key) + src).encode()).hexdigest()}.pkl'
    if os.path.exists(p):
        with open(p, 'rb') as o: return pickle.load(o)
    r = fn(); tmp = f'{p}.{os.getpid()}'
    with open(tmp, 'wb') as o: pickle.dump(r, o)
    os.replace(tmp, p); return r


class Doll:
    fast = False

    def __init__(s, name, face=None, makeup=None, body=None, eyes=None):
        s.name = name; s.fk, s.mk, s.bk = face or {}, makeup, body or {}
        s.face = cached(('yuz', s.fk), ['geo', 'yuz'], lambda: Face(**s.fk)); s.body = Body(**s.bk)
        s.eyes = eyes; s.parts = []; s.mats = {}; s.bones = list(BONES); s.bi = dict(BI); s.springs = []
        s.hide = []                                                  # giysinin altında kalan ten kesilir
        s.torso = lambda p: s.body.torso(p, .085)                     # kumaşın göreceği yumuşak gövde
        s.trunk = lambda p: smin(s.torso(p), s.body.neck(p), .045)
        s.upper = lambda p: smin(s.trunk(p), s.body.arm(p, False), .034)

    # ---------- kayıt ----------
    def mat(s, key, **kw): s.mats[key] = kw; return key

    def add(s, name, part, mat, skin='beden', col=None, yon=None, morph=None):
        """skin: 'beden' (konumdan), kemik adı (katı) ya da (joints, weights)"""
        v, f, n, uv = part
        if isinstance(skin, str):
            if skin in ('beden', 'gövde'): J, W = top4(weights(v, skin == 'beden'))
            else: J = np.zeros((len(v), 4), int); J[:, 0] = s.bi[skin]; W = np.zeros((len(v), 4)); W[:, 0] = 1
        else: J, W = skin
        s.parts.append(dict(name=name, v=v, f=f, n=n, uv=uv, mat=mat, J=J, W=W, col=col, yon=yon, morph=morph))

    def h(s, *q):
        """kafa birimi -> dünya"""
        return np.asarray(q, float) * H + HC if len(q) == 3 else np.asarray(q[0], float) * H + HC

    # ---------- kafa ----------
    def head(s, field_extra=None):
        fc, fast = s.face, s.fast; e = fc.e
        v, f, n, uv = cached(('kafa', s.fk, fast, LOD['k']), ['geo', 'yuz'], lambda: fc.uv(*fc.mesh(8000 if LOD['k'] < 1 else 16000 if fast else 24000, .0125 if fast or LOD['k'] < 1 else .0085)))
        N = 1200 if fast or LOD['k'] < 1 else 2048
        img, rim = cached(('boya', s.fk, s.mk, N), ['geo', 'yuz'], lambda: (lambda p: (p.image(), p.rough_image(N // 2)))(paint_face(fc, s.mk, N)))
        s.mat('ten', rough=1, tex=(img, 'JPEG', 92), mr=(rim, 'JPEG', 86))
        s.add('yuz', (v * H + HC, f, n, uv), 'ten', 'kafa', morph=fc.smile_delta(v) * H)
        s.mat('goz', rough=.08, tex=(paint_eye(*s.eyes, n=640), 'JPEG', 92), ext=dict(KHR_materials_clearcoat=dict(clearcoatFactor=1., clearcoatRoughnessFactor=.02)))
        s.mat('kirpik', color=lin(s.mk['lash']) * .7, rough=.6)
        s.mat('kapak', color=lin(s.mk['shadow']) * .55 + lin(s.mk['skin']) * .45, rough=.4)
        s.mat('pinar', color=lin(s.mk['blush']) * .45 + lin(s.mk['skin']) * .55, rough=.3)
        s.mat('isik', color=(1, 1, 1), rough=.2, emissive=(1, 1, 1))
        lash, shut = cached(('kirpik', s.fk, s.mk.get('kirpik', 1), LOD['k']), ['geo', 'yuz'], lambda: fc.lashes(n=33 if LOD['k'] == 1 else 21, length=s.mk.get('kirpik', 1.0), lower=LOD['k'] == 1)); (cp, cl) = fc.lidcap()
        for sd, sx in (('L', 1), ('R', -1)):
            c = np.array([sx * e[0], e[1], e[2]]); w = lambda p: p * H + HC + c * H; i = len(s.bones)
            s.bones.append((f'goz_{sd}', 'kafa', HC + c * H)); s.bi[f'goz_{sd}'] = i
            b = fc.eyeball(sx); R_ = rot('x', -3.2); b = (b[0] @ R_.T, b[1], b[2] @ R_.T, b[3]); s.add('goz_' + sd, (w(b[0]), *b[1:]), 'goz', f'goz_{sd}')
            a0 = fc.Up[0]; q = np.array([sx * (a0[0] + .022), a0[1] + .004]); z = np.sqrt(fc.Rl ** 2 - q @ q) - .030; s.add('pinar', ball(w(np.array([[q[0], q[1], z]]))[0], np.array([.034, .026, .026]) * H, 12, 8), 'pinar', 'kafa')   # göz pınarı
            for nm, m, sh, mt in (('kirpik_', lash, shut, 'kirpik'), ('kapak_', cp, cl, 'kapak')):
                m2 = m if sx > 0 else mirror(m); sh2 = sh * [sx, 1, 1]
                s.add(nm + sd, (w(m2[0]), *m2[1:]), mt, 'kafa', morph=(sh2 - m2[0]) * H)
            # gözdeki ışık noktaları (yalnızca bir köşede büyük, karşısında küçük)
            for (x, y, r) in ((-.040, .046, .024), (.046, -.040, .0095)):
                R = fc.R * 1.018; z = np.sqrt(R * R - x * x - y * y); q = np.array([x, y, z]); nn = norm(q); a = np.linspace(0, TAU, 17); u = norm(np.cross([0, 1., 0], nn)); t = np.cross(nn, u)
                P = np.stack([np.repeat(q[None], 17, 0), q + r * (np.cos(a)[:, None] * u * .86 + np.sin(a)[:, None] * t)]); vv, ff, nr, uv_ = grid(P)
                k = np.cross(vv[ff[:, 1]] - vv[ff[:, 0]], vv[ff[:, 2]] - vv[ff[:, 0]])
                if (k @ nn).sum() < 0: ff = ff[:, ::-1]
                s.add('isik_' + sd, (w(vv), ff, np.repeat(nn[None], len(vv), 0), uv_), 'isik', 'kafa')

    def skinmesh(s):
        v, f, n = cached(('govde', s.bk, s.fast, LOD['k']), ['geo', 'vucut'], lambda: s.body.meshes(*((6000, 1700) if LOD['k'] < 1 else (9000, 3000) if s.fast else (12000, 4200))))
        for g in s.hide: v, f, (n,), _ = clip(v, f, g, (n,))
        s.add('govde', (v, f, n, np.full((len(v), 2), .004)), 'ten', 'beden')
        s.mat('oje', color=lin(s.mk.get('oje', s.mk['lip'])), rough=.12)
        for sx, sd in ((1, 'L'), (-1, 'R')): m = s.body.nails(sx); s.add('oje_' + sd, m, 'oje', 'beden')

    def field(s, extra=None, key=None):
        fc, b = s.face, s.body
        def job(): 
            base = lambda p: np.minimum(fc.skin((p - HC.astype(p.dtype)) / H) * H, s.upper(p) - .004)
            return Field((lambda p: np.minimum(base(p), extra(p))) if extra else base)
        return cached(('alan', s.fk, s.bk, key), ['geo', 'yuz', 'vucut', 'sac'], job)

    # ---------- saç ----------
    def hair(s, hr, cap_parts=(), tip='#ffffff', shine=1.0, rough=.48):
        for nm, par, a, b in hr.bones: s.bi[nm] = len(s.bones); s.bones.append((nm, par, a))
        for g, (us, ids, _, _, nb) in hr.groups.items():
            for i in ids: s.springs.append(dict(tur='sac', kemik=[hr.bones[i + k][0] for k in range(nb)], uc=(hr.bones[i + nb - 1][3] - hr.bones[i + nb - 1][2]).tolist()))
        v, f, n, uv, c, y, J, W = hr.data(s.bi)
        for (cv, cf, cn, cu, cy), cc in cap_parts:
            o = len(v); v, f, n, uv, y = np.vstack([v, cv]), np.vstack([f, cf + o]), np.vstack([n, cn]), np.vstack([uv, cu]), np.vstack([y, cy]); c = np.vstack([c, np.repeat(np.asarray(cc)[None], len(cv), 0)])
            j = np.zeros((len(cv), 4), int); j[:, 0] = s.bi['kafa']; w = np.zeros((len(cv), 4)); w[:, 0] = 1; J, W = np.vstack([J, j]), np.vstack([W, w])
        C, NM = strand_tex(); s.mat('sac', rough=rough, tex=(C, 'JPEG', 92), normal=(NM, 'JPEG', 90), nscale=.8, extras=dict(isik=tip, parlak=shine))
        s.add('sac', (v, f, n, uv), 'sac', (J, W), col=c, yon=y)

    # ---------- etek ve pelerin zincirleri ----------
    def rig(s, name, P, uvA, K=10, joints=(.06, .36, .68, 1.0), arc=None, parent='kalca', blend=(.03, .34), base=None):
        """P: etek ızgarası (satır, sütun, 3). Zincirleri kurar, verilen (açı, t) için ağırlık üreten fonksiyon döner"""
        m, n = P.shape[:2]; ac = np.linspace(-np.pi, np.pi, K, endpoint=False) if arc is None else np.linspace(arc[0], arc[1], K)
        a0, a1 = (-np.pi, np.pi) if arc is None else arc; tt = uvA[:, 0, 1]; ids = []
        for i, a in enumerate(ac):
            col = (a - a0) / (a1 - a0) * (n - 1); c0 = int(np.floor(col)) % n; c1 = min(c0 + 1, n - 1); fr = col - np.floor(col); line = gaussian_filter1d(P, 2.5, axis=1, mode='wrap' if arc is None else 'nearest')[:, c0] * (1 - fr) + gaussian_filter1d(P, 2.5, axis=1, mode='wrap' if arc is None else 'nearest')[:, c1] * fr
            J = np.stack([np.interp(joints, tt, line[:, k]) for k in range(3)], 1); par = parent; row = []
            for k in range(len(joints) - 1): nm = f'{name}_{i}_{k}'; s.bi[nm] = len(s.bones); s.bones.append((nm, par, J[k])); row.append(s.bi[nm]); par = nm
            ids.append(row); s.springs.append(dict(tur=name, aci=float(a), kemik=[f'{name}_{i}_{k}' for k in range(len(joints) - 1)], uc=(J[-1] - J[-2]).tolist()))
        ids = np.array(ids); js = np.array(joints)

        def w(v, a, t):
            q = (a - a0) / (a1 - a0) * (K if arc is None else K - 1); i0 = np.floor(q).astype(int); fr = q - i0; i1 = i0 + 1
            if arc is None: i0, i1 = i0 % K, i1 % K
            else: i0, i1 = np.clip(i0, 0, K - 1), np.clip(i1, 0, K - 1)
            mids = (js[:-1] + js[1:]) / 2; nb = len(mids); x = np.interp(t, mids, np.arange(nb)); k0 = np.minimum(np.floor(x).astype(int), nb - 1); k1 = np.minimum(k0 + 1, nb - 1); g = x - k0
            W = np.zeros((len(v), len(s.bones))); r = np.arange(len(v))
            for ii, wi in ((i0, 1 - fr), (i1, fr)):
                for kk, wk in ((k0, 1 - g), (k1, g)): W[r, ids[ii, kk]] += wi * wk
            B = np.zeros_like(W); bw = weights(v, False) if base is None else base(v); B[:, :bw.shape[1]] = bw; b = sstep(*blend, t)[:, None]
            return top4(B * (1 - b) + W * b)
        return w

    # ---------- çıktı ----------
    def moves(s, **kw):
        return Moves(skirts=[(p['tur'], p['aci'], p['kemik']) for p in s.springs if 'aci' in p], **kw).clips()

    def save(s, path, anims=None, info=None):
        anims = anims or getattr(s, 'anims', None); g = GLB(); M = {}
        for k, m in s.mats.items():
            m = dict(m); 
            for t in ('tex', 'normal', 'mr', 'emtex'):
                if t in m and m[t] is not None:
                    im, fmt, q = m[t]; im = im.resize((im.width // 2, im.height // 2)) if LOD['k'] < 1 and im.width > 600 else im; m[t] = g.image(im, fmt, key=(k, t), **(dict(quality=q) if fmt != 'PNG' else {}))
            M[k] = g.material(k, **m)
        # iskelet
        idx = {}; wpos = {b[0]: b[2] for b in s.bones}; root = g.node(s.name)
        g.j['nodes'][root]['extras'] = dict(yay=s.springs, **(info or {}))
        for nm, par, p in s.bones: idx[nm] = g.node(nm, root if par is None else idx[par], t=p - (0 if par is None else wpos[par]))
        ib = np.repeat(np.diag([2., 2., 2., 1.])[None], len(s.bones), 0); ib[:, :3, 3] = -np.array([b[2] for b in s.bones]); sk = g.skin([idx[b[0]] for b in s.bones], ib)
        # aynı malzemeli ve morfsuz parçaları birleştir
        groups = {}
        for p in s.parts: groups.setdefault((p['mat'], p['name'] if p['morph'] is not None else '', p['col'] is not None), []).append(p)
        tri = 0
        for (mt, nm, hc), ps in groups.items():
            o = np.cumsum([0] + [len(p['v']) for p in ps]); cat = lambda k: np.concatenate([p[k] for p in ps]); f = np.concatenate([p['f'] + o[i] for i, p in enumerate(ps)]); tri += len(f)
            mo = [cat('morph')] if ps[0]['morph'] is not None else None
            pr = g.prim(cat('v'), f, cat('n'), cat('uv'), M[mt], cat('col') if hc else None, cat('J'), cat('W'), mo, small=mt in ('sac', 'kirpik', 'puskul'))
            if ps[0]['yon'] is not None: pr['attributes']['_YON'] = g.acc(np.round(norm(cat('yon')) * 127).astype('i1'), 34962, True)
            nmf = nm or mt; g.node(nmf, root, mesh=g.mesh(nmf, [pr], None if mo is None else ['gulumse' if nmf == 'yuz' else 'kirp']), skin=sk)
        for a, tr in (anims or {}).items(): g.animation(a, [(idx[b], pth, t, q) for b, pth, t, q in tr if b in idx])
        g.save(path); return tri, os.path.getsize(path)
