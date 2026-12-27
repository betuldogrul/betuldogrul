"""Hareketler: bekleme, selam, reverans, dönüş, yürüyüş. Bağlama duruşunda bütün kemiklerin ekseni dünya ile aynıdır."""
import numpy as np
from geo import *
from glb import quat, qmul
from vucut import *

FPS = 20
L1, L2 = np.linalg.norm(EL - SH), np.linalg.norm(WR - EL); UA, FA = norm(EL - SH), norm(WR - EL)


def m2q(M):
    """(..., 3, 3) -> (..., 4)"""
    M = np.asarray(M); t = M[..., 0, 0] + M[..., 1, 1] + M[..., 2, 2]; o = np.empty(M.shape[:-2] + (4,))
    for i in np.ndindex(M.shape[:-2]):
        m, tr = M[i], t[i]
        if tr > 0: s = np.sqrt(tr + 1) * 2; q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, .25 * s]
        else:
            k = int(np.argmax(np.diag(m))); a, b = (k + 1) % 3, (k + 2) % 3; s = np.sqrt(max(1 + m[k, k] - m[a, a] - m[b, b], 1e-9)) * 2; q = [0] * 4
            q[k] = .25 * s; q[3] = (m[b, a] - m[a, b]) / s; q[a] = (m[a, k] + m[k, a]) / s; q[b] = (m[b, k] + m[k, b]) / s
        o[i] = q
    return o / np.linalg.norm(o, axis=-1, keepdims=True)


def basis(a, b):
    a = norm(np.asarray(a, float)); b = norm(np.asarray(b, float) - (np.asarray(b, float) @ a) * a); return np.stack([a, b, np.cross(a, b)], 1)


def arm(side, wrist, pole, hand, palm, clav=(0, 0), chest=np.eye(3), curl=.12):
    """göğüs uzayında bilek hedefi ve dirsek yönü -> yerel dönüşler. side: +1 sol, -1 sağ (hedefler +x tarafı için verilir)"""
    S = SH.copy(); Rc = rot('z', clav[0]) @ rot('y', -clav[1]); J = np.array([.022, 1.378, -.012]); S = J + Rc @ (SH - J)
    d = np.asarray(wrist, float) - S; D = min(np.linalg.norm(d), (L1 + L2) * .999); d = norm(d); ca = (L1 ** 2 + D ** 2 - L2 ** 2) / (2 * L1 * D); p = np.asarray(pole, float); p = norm(p - (p @ d) * d)
    U = d * ca + p * np.sqrt(max(0, 1 - ca * ca)); Fd = norm(S + d * D - (S + U * L1)); h = np.cross(U, Fd)
    h0 = np.cross(UA, [0, 0, 1.]); h = norm(h) if np.linalg.norm(h) > 1e-3 else norm(np.cross(U, [0, 0, 1.]))
    Ru = basis(U, h) @ basis(UA, h0).T; Rf = basis(Fd, h) @ basis(FA, h0).T; Rh = basis(hand, palm) @ basis(hd, hn).T
    # elin dönüşünün yarısını ön kola ver
    q = Rf.T @ Rh; ax = FA; tw = np.arctan2((q - q.T)[[2, 0, 1], [1, 2, 0]] @ ax, np.trace(q) - 1); c, s_ = np.cos(tw * .5), np.sin(tw * .5); K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    Rf = Rf @ (np.eye(3) + s_ * K + (1 - c) * K @ K)
    out = dict(omuz=Rc, kol=Rc.T @ Ru, dirsek=Ru.T @ Rf, el=Rf.T @ Rh, parmak=basis(hd, hs) @ rot('z', 0) @ basis(hd, hs).T)
    ax2 = hs; cc = lambda a: (lambda K: np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K)(np.array([[0, -ax2[2], ax2[1]], [ax2[2], 0, -ax2[0]], [-ax2[1], ax2[0], 0]]))
    sg = np.sign(np.cross(hs, hd) @ hn); out['parmak'] = cc(sg * curl); out['uc'] = cc(sg * curl * 1.3)
    if side < 0: m = np.diag([-1., 1, 1]); out = {k: m @ v @ m for k, v in out.items()}
    return {k + ('_L' if side > 0 else '_R'): v for k, v in out.items()}


def ease(x): return sstep(0, 1, x)


def key(t, ks):
    """[(zaman, değer|dizi)] yumuşak geçişli"""
    for (a, x), (b, y) in zip(ks, ks[1:]):
        if t <= b: return np.asarray(x, float) + (np.asarray(y, float) - np.asarray(x, float)) * ease(np.clip((t - a) / (b - a), 0, 1))
    return np.asarray(ks[-1][1], float)


class Moves:
    """w: ellerin durduğu açıklık (etek genişliğine göre), y: el yüksekliği"""

    def __init__(s, w=.375, y=.965, z=.085, skirts=(), style=0, leg=1.0):
        s.w, s.y, s.z, s.sk, s.style, s.leg = w, y, z, skirts, style, leg

    def rest(s, side, b=0):
        st = s.style if side < 0 else 0
        if st == 1: return dict(wrist=(.150, 1.030 + .003 * b, .118), pole=(.9, -.1, -.45), hand=(-.78, -.38, .10), palm=(-.10, .1, -1), curl=.18)      # elini beline koyar
        if st == 2: return dict(wrist=(.090, 1.195 + .003 * b, .158), pole=(.8, -.6, -.1), hand=(-.80, .42, .10), palm=(0, .1, -1), curl=.20)         # eli göğsünde
        return dict(wrist=(s.w, s.y + .004 * b, s.z), pole=(.55, -.1, -1), hand=(.62, -.62, .42), palm=(-.45, -.85, -.10), curl=.10)

    def frame(s, name, t, T):
        P = {}; r = np.zeros(3); w = TAU * t / T; b = np.sin(w * (2 if name == 'bekle' else 1)); X = lambda a: rot('x', a); Y = lambda a: rot('y', a); Z = lambda a: rot('z', a); sk = {}
        A = [dict(s.rest(-1, b)), dict(s.rest(1, b))]; cl = [(1.2 * b, 0), (1.2 * b, 0)]
        P['kalca'] = Z(1.0 * np.sin(w)); P['bel'] = Z(-1.6 * np.sin(w)) @ X(.4 * b); P['gogus'] = Z(.7 * np.sin(w)) @ X(-.9 * b); P['boyun'] = X(.6 * b); P['kafa'] = Y(5 * np.sin(w)) @ Z(2.4 * np.sin(w + .8)) @ X(1.2 * np.sin(2 * w + 1)); r = np.array([.006 * np.sin(w), -.0015 * (1 - np.cos(w)), 0])
        if name == 'selam':
            k = float(key(t, [(0, 0), (.55, 1), (T - .6, 1), (T, 0)])); a = np.sin(TAU * 1.55 * (t - .45)) * k
            G = dict(wrist=(.345 + .012 * a, 1.500, .120), pole=(.55, -1, -.25), hand=(.10 + .16 * a, 1, .06), palm=(.42 * a, .02, 1), curl=.07)
            A[0] = {q: np.asarray(A[0][q], float) + (np.asarray(G[q], float) - np.asarray(A[0][q], float)) * k for q in G}; mid = np.sin(np.pi * k) * (1 if t < 1 else 1); A[0]['wrist'] = A[0]['wrist'] + np.array([.06, 0, .07]) * mid
            cl[0] = (1.2 * b + 13 * k, 0); P['kafa'] = Z(-6 * k) @ Y(-6 * k) @ X(1.5 * np.sin(TAU * .7 * t)); P['gogus'] = P['gogus'] @ Z(2.5 * k); P['kalca'] = P['kalca'] @ Z(-2 * k)
        if name == 'reverans':
            k = float(key(t, [(0, 0), (.45, .15), (1.35, 1), (2.05, 1), (T - .15, 0), (T, 0)])); g = float(key(t, [(0, 0), (.55, 1), (T - .5, 1), (T, 0)]))
            for i in (0, 1): G = dict(wrist=(s.w + .055, s.y + .035 + .05 * k, .045), pole=(.75, .05, -1), hand=(.42, -.86, .28), palm=(-.9, -.25, .1), curl=.62); A[i] = {q: np.asarray(A[i][q], float) + (np.asarray(G[q], float) - np.asarray(A[i][q], float)) * g for q in G}
            lg = s.leg; r = r + np.array([0, -.105 * k * lg, -.030 * k]); P['kalca'] = X(9 * k); P['bel'] = X(5 * k); P['gogus'] = X(4 * k); P['boyun'] = X(7 * k); P['kafa'] = X(13 * k) @ Z(3 * k)
            for sd, sx in (('L', 1), ('R', -1)): f = 1 if sx > 0 else -1; P['uyluk_' + sd] = X((-44 if f > 0 else -22) * k * lg) @ Z(sx * 3 * k); P['diz_' + sd] = X((60 if f > 0 else 66) * k * lg); P['ayak_' + sd] = X((-24 if f > 0 else -30) * k * lg)
            sk['flare'] = 5.5 * k; sk['pinch'] = 4 * g
        if name == 'don':
            u = np.clip((t - .25) / (T - .75), 0, 1); ang = 720 * (u * u * u * (u * (6 * u - 15) + 10)); k = float(key(t, [(0, 0), (.5, 1), (T - .7, 1), (T, 0)])); sp = np.sin(np.pi * u) ** 1.2
            for i in (0, 1): G = dict(wrist=(.475, 1.230 + (.03 if i else -.02), .100), pole=(.1, -.8, -.7), hand=(.93, .12, .28), palm=(.05, -1, .1), curl=.08); A[i] = {q: np.asarray(A[i][q], float) + (np.asarray(G[q], float) - np.asarray(A[i][q], float)) * k for q in G}
            cl = [(6 * k, 0)] * 2; P['kalca'] = Y(ang) @ Z(1.0 * np.sin(w)); P['kafa'] = Z(4 * k) @ X(-5 * k) @ Y(10 * sp); r = r + np.array([0, .018 * k, 0]); sk['flare'] = 10 * sp; sk['twist'] = -13 * sp
        if name == 'yuru':
            c = np.sin(w); r = np.array([.010 * np.sin(w), .010 * np.cos(2 * w) - .006, 0]); P['kalca'] = Y(6 * c) @ Z(2.6 * np.sin(w)); P['bel'] = Y(-5 * c) @ Z(-3.0 * np.sin(w)); P['gogus'] = Y(-5 * c) @ Z(.8 * np.sin(w)) @ X(1); P['boyun'] = Y(2 * c); P['kafa'] = Y(3 * c) @ Z(-.8 * np.sin(w))
            for i, sx in ((0, -1), (1, 1)): A[i] = dict(s.rest(1)); A[i]['wrist'] = np.array(A[i]['wrist']) + np.array([0, .012, -sx * .055 * c]); cl[i] = (0, sx * 2 * c)
            for sd, sx in (('L', 1), ('R', -1)): ph = w + (0 if sx > 0 else np.pi); P['uyluk_' + sd] = X((-19 * np.sin(ph) - 3) * s.leg); P['diz_' + sd] = X((8 + 24 * np.clip(np.cos(ph), 0, 1) ** 1.3) * s.leg); P['ayak_' + sd] = X(-8 * np.sin(ph + .6))
            sk['walk'] = c
        if name == 'bekle': 
            for sd, sx in (('L', 1), ('R', -1)): P['uyluk_' + sd] = Z(-1.0 * np.sin(w))
        for i, sx in ((0, -1), (1, 1)): P.update(arm(sx, A[i]['wrist'], A[i]['pole'], A[i]['hand'], A[i]['palm'], cl[i], curl=float(A[i]['curl'])))
        # etek zincirleri: dışa açılma, dönüşte burulma, yürürken bacakla itilme
        for nm, ang, bones in s.sk:
            ax = np.array([np.cos(ang), 0, -np.sin(ang)]); K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]]); fl = sk.get('flare', 0) + sk.get('pinch', 0) * abs(np.sin(ang))
            if 'walk' in sk: fl += 7.5 * np.cos(ang) * np.clip(sk['walk'] * np.sin(ang) * 1.4 + .25, -1, 1.2)
            for j, bn in enumerate(bones): a = np.radians(-fl * (.75 if j == 0 else .35)); R = np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K; P[bn] = R @ rot('y', sk.get('twist', 0) * .5)
        return P, r

    def clips(s):
        out = {}
        for name, T in (('bekle', 6.0), ('selam', 3.4), ('reverans', 3.4), ('don', 3.0), ('yuru', 1.2)):
            n = int(round(T * FPS)); ts = np.arange(n + 1) / FPS; F_ = [s.frame(name, min(t, T), T) for t in ts]; names = sorted({k for P, _ in F_ for k in P}); tr = []
            for b in names:
                q = m2q(np.stack([P.get(b, np.eye(3)) for P, _ in F_]))
                for i in range(1, len(q)):
                    if q[i] @ q[i - 1] < 0: q[i] = -q[i]
                if np.abs(q - [0, 0, 0, 1]).max() > 1e-4: tr.append((b, 'rotation', ts, q))
            r = np.stack([x for _, x in F_]) + np.array(BONES[0][2]); tr.append(('kalca', 'translation', ts, r)); out[name] = tr
        return out
