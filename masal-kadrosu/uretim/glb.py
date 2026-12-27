"""Küçük glTF 2.0 (GLB) yazıcısı: düğümler, deri (skin), animasyon, dokular, malzeme uzantıları."""
import io, json, struct
import numpy as np

CT = {np.dtype('float32'): 5126, np.dtype('uint32'): 5125, np.dtype('uint16'): 5123, np.dtype('uint8'): 5121, np.dtype('int16'): 5122, np.dtype('int8'): 5120}
TY = {1: 'SCALAR', 2: 'VEC2', 3: 'VEC3', 4: 'VEC4', 16: 'MAT4'}


class GLB:
    def __init__(s):
        s.j = dict(asset=dict(version='2.0', generator='Masal kadrosu'), scene=0, scenes=[dict(nodes=[])], nodes=[], meshes=[], materials=[], accessors=[], bufferViews=[], buffers=[{}])
        s.b = bytearray(); s.ext = set(); s.img = {}

    def view(s, data, target=None):
        while len(s.b) % 4: s.b.append(0)
        v = dict(buffer=0, byteOffset=len(s.b), byteLength=len(data))
        if target: v['target'] = target
        s.b += data; s.j['bufferViews'].append(v); return len(s.j['bufferViews']) - 1

    def acc(s, a, target=None, normalized=False, minmax=False):
        a = np.ascontiguousarray(a); n = 1 if a.ndim == 1 else a.shape[1]
        data = a.tobytes(); stride = a.dtype.itemsize * n
        extra = {}
        if target == 34962 and stride % 4:  # dört bayta hizala
            pad = 4 - stride % 4
            data = np.pad(a.view(np.uint8).reshape(len(a), -1), ((0, 0), (0, pad))).tobytes(); extra['byteStride'] = stride + pad
        v = s.view(data, target)
        s.j['bufferViews'][v].update(extra)
        o = dict(bufferView=v, componentType=CT[a.dtype], count=len(a), type=TY[n])
        if normalized: o['normalized'] = True
        if minmax: o['min'], o['max'] = np.atleast_1d(a.min(0)).tolist(), np.atleast_1d(a.max(0)).tolist()
        s.j['accessors'].append(o); return len(s.j['accessors']) - 1

    def image(s, img, fmt='PNG', key=None, **kw):
        if key is not None and key in s.img: return s.img[key]
        if not isinstance(img, bytes):
            f = io.BytesIO(); img.save(f, fmt, **kw); img = f.getvalue()
        mt = 'image/' + fmt.lower()
        s.j.setdefault('images', []).append(dict(bufferView=s.view(img), mimeType=mt))
        s.j.setdefault('samplers', [dict(magFilter=9729, minFilter=9987, wrapS=10497, wrapT=10497)])
        t = dict(sampler=0)
        if fmt == 'WEBP': s.ext.add('EXT_texture_webp'); t['extensions'] = dict(EXT_texture_webp=dict(source=len(s.j['images']) - 1))
        else: t['source'] = len(s.j['images']) - 1
        s.j.setdefault('textures', []).append(t); i = len(s.j['textures']) - 1
        if key is not None: s.img[key] = i
        return i

    def material(s, name, color=(1, 1, 1), rough=.6, metal=0, tex=None, normal=None, nscale=1, mr=None, emissive=None, emtex=None, alpha=None, opacity=1, double=False, ext=None, extras=None):
        """color: doğrusal RGB"""
        p = dict(baseColorFactor=[*map(float, color), float(opacity)], roughnessFactor=float(rough), metallicFactor=float(metal))
        tt = lambda i, **k: dict(index=i, extensions=dict(KHR_texture_transform=dict(scale=[4, 4])), **k)
        if any(q is not None for q in (tex, mr, normal)): s.ext.add('KHR_texture_transform')
        if tex is not None: p['baseColorTexture'] = tt(tex)
        if mr is not None: p['metallicRoughnessTexture'] = tt(mr)
        m = dict(name=name, pbrMetallicRoughness=p)
        if normal is not None: m['normalTexture'] = tt(normal, scale=nscale)
        if emissive is not None: m['emissiveFactor'] = list(map(float, emissive))
        if emtex is not None: m['emissiveTexture'] = dict(index=emtex)
        if alpha: m['alphaMode'] = alpha
        if double: m['doubleSided'] = True
        if ext:
            m['extensions'] = {k: v for k, v in ext.items()}
            s.ext |= set(ext)
        if extras: m['extras'] = extras
        s.j['materials'].append(m); return len(s.j['materials']) - 1

    def prim(s, v, f, n=None, uv=None, mat=0, col=None, joints=None, weights=None, morphs=None, small=False):
        q16 = lambda a: np.clip(np.round(a / 2 * 32767), -32767, 32767).astype('i2')
        A = dict(POSITION=s.acc(q16(v), 34962, True, True)); s.ext.add('KHR_mesh_quantization')
        if n is not None:                                      # birim uzunluk; tanımsız yönler üçgenlerden hesaplanır
            ln = np.linalg.norm(n, axis=1); bad = ln < .2
            if bad.any():
                fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); m = np.zeros_like(v)
                for i in range(3): np.add.at(m, f[:, i], fn)
                l2 = np.linalg.norm(m, axis=1); m[l2 < 1e-12] = [0, 1, 0]; n = np.where(bad[:, None], m, n)
            n = n / np.linalg.norm(n, axis=1, keepdims=True)
        if n is not None: A['NORMAL'] = s.acc(np.clip(np.round(n * 127), -127, 127).astype('i1') if small else np.clip(np.round(n * 32767), -32767, 32767).astype('i2'), 34962, True)
        if uv is not None: uv = uv - np.minimum(np.floor(uv.min(0)), 0); A['TEXCOORD_0'] = s.acc(np.clip(np.round(uv / 4 * 65535), 0, 65535).astype('u2'), 34962, True)
        if col is not None: A['COLOR_0'] = s.acc(np.clip(np.round(col * 255), 0, 255).astype('u1'), 34962, True)
        if joints is not None:
            joints, W = joints.copy(), np.maximum(weights, 0).astype(float)
            for i in range(3):                                 # aynı kemik iki kez yazılmasın
                for k in range(i + 1, 4):
                    m = joints[:, i] == joints[:, k]; W[m, i] += W[m, k]; W[m, k] = 0
            W /= np.maximum(W.sum(1, keepdims=True), 1e-9); w = np.round(W * 255).astype(int); w[np.arange(len(w)), w.argmax(1)] += 255 - w.sum(1)
            A['JOINTS_0'] = s.acc(np.where(w > 0, joints, 0).astype('u1'), 34962)
            A['WEIGHTS_0'] = s.acc(w.astype('u1'), 34962, True)
        f = f.ravel(); f = f.astype('u2') if len(v) < 65535 else f.astype('u4')
        o = dict(attributes=A, indices=s.acc(f, 34963), material=mat)
        if morphs: o['targets'] = [dict(POSITION=s.acc(q16(m), 34962, True, True)) for m in morphs]
        return o

    def mesh(s, name, prims, morph_names=None):
        m = dict(name=name, primitives=prims)
        if morph_names: m['extras'] = dict(targetNames=morph_names); m['weights'] = [0] * len(morph_names)
        s.j['meshes'].append(m); return len(s.j['meshes']) - 1

    def node(s, name, parent=None, t=None, r=None, sc=None, mesh=None, skin=None, extras=None):
        n = dict(name=name)
        if t is not None: n['translation'] = list(map(float, t))
        if r is not None: n['rotation'] = list(map(float, r))
        if sc is not None: n['scale'] = list(map(float, np.broadcast_to(sc, 3)))
        if mesh is not None: n['mesh'] = mesh
        if skin is not None: n['skin'] = skin
        if extras: n['extras'] = extras
        s.j['nodes'].append(n); i = len(s.j['nodes']) - 1
        if parent is None: s.j['scenes'][0]['nodes'].append(i)
        else: s.j['nodes'][parent].setdefault('children', []).append(i)
        return i

    def skin(s, joints, ibm):
        s.j.setdefault('skins', []).append(dict(joints=list(map(int, joints)), inverseBindMatrices=s.acc(ibm.transpose(0, 2, 1).reshape(-1, 16).astype('f4')), skeleton=int(joints[0])))
        return len(s.j['skins']) - 1

    def animation(s, name, tracks):
        """tracks: [(düğüm, 'rotation'|'translation'|'scale'|'weights', zaman, değer)]"""
        S, C, tc = [], [], {}
        for node, path, t, val in tracks:
            k = t.tobytes()
            if k not in tc: tc[k] = s.acc(t.astype('f4'), minmax=True)
            S.append(dict(input=tc[k], output=s.acc(val.astype('f4')), interpolation='LINEAR')); C.append(dict(sampler=len(S) - 1, target=dict(node=node, path=path)))
        s.j.setdefault('animations', []).append(dict(name=name, samplers=S, channels=C))

    def save(s, path):
        while len(s.b) % 4: s.b.append(0)
        s.j['buffers'][0] = dict(byteLength=len(s.b))
        if s.ext:
            s.j['extensionsUsed'] = sorted(s.ext)
            if 'KHR_mesh_quantization' in s.ext: s.j['extensionsRequired'] = ['KHR_mesh_quantization']
        if not s.j['materials']: del s.j['materials']
        js = json.dumps(s.j, separators=(',', ':'), ensure_ascii=False).encode(); js += b' ' * (-len(js) % 4)
        with open(path, 'wb') as o:
            o.write(struct.pack('<III', 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(s.b)))
            o.write(struct.pack('<II', len(js), 0x4E4F534A)); o.write(js)
            o.write(struct.pack('<II', len(s.b), 0x004E4942)); o.write(s.b)


def lin(h):
    """'#rrggbb' -> doğrusal RGB"""
    c = np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)]) / 255
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


def srgb(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)]) / 255


def quat(axis, deg):
    a = np.radians(deg) / 2; v = np.zeros(4); v['xyz'.index(axis)] = np.sin(a); v[3] = np.cos(a); return v


def qmul(a, b):
    ax, ay, az, aw = np.moveaxis(np.asarray(a), -1, 0); bx, by, bz, bw = np.moveaxis(np.asarray(b), -1, 0)
    return np.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], -1)
