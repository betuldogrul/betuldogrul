// Masal kadrosu: özgün 3D karakterler. Tüm geometri ve dokular kodla üretilir.
// Kullanım: const k = MasalKadro.build('sureyya', 0); scene.add(k.root); k.update(dt, zaman);
(() => {
  const T = THREE, V = (x, y, z) => new T.Vector3(x, y, z), PI = Math.PI;
  const HY = 2.62; // kafa merkezi yüksekliği
  const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
  const smooth = (a, b, x) => { const t = clamp((x - a) / (b - a)); return t * t * (3 - 2 * t); };
  const lerp = (a, b, t) => a + (b - a) * t;
  // Aralıklı anahtar noktaları arasında yumuşak geçiş: keys = [[t, değer], ...]
  const curve = (keys, t) => {
    if (t <= keys[0][0]) return keys[0][1];
    for (let i = 1; i < keys.length; i++) if (t <= keys[i][0]) {
      const p = keys[Math.max(0, i - 2)][1], a = keys[i - 1][1], b = keys[i][1], n = keys[Math.min(keys.length - 1, i + 1)][1];
      const u = (t - keys[i - 1][0]) / (keys[i][0] - keys[i - 1][0]);
      return .5 * (2 * a + (b - p) * u + (2 * p - 5 * a + 4 * b - n) * u * u + (3 * a - p - 3 * b + n) * u * u * u);
    }
    return keys[keys.length - 1][1];
  };
  const rng = s => () => (s = (s * 16807) % 2147483647) / 2147483647;

  /* ---------- malzeme ve doku ---------- */
  const mat = (color, o = {}) => new T.MeshStandardMaterial({ color, roughness: .62, metalness: 0, side: T.DoubleSide, ...o });
  const gold = (c = '#f0bb55') => mat(c, { roughness: .24, metalness: .85 });
  const hairMat = c => new T.MeshPhysicalMaterial({ color: c, roughness: .46, sheen: .5, sheenRoughness: .4, sheenColor: new T.Color(c).lerp(new T.Color('#fff'), .5), side: T.DoubleSide });
  const skinMat = o => new T.MeshPhysicalMaterial({ roughness: .55, envMapIntensity: .6, sheen: .35, sheenRoughness: .5, sheenColor: new T.Color('#ffb59a'), ...o });
  const canvasTex = (w, h, draw) => {
    const c = document.createElement('canvas'); c.width = w; c.height = h; draw(c.getContext('2d'), w, h);
    const t = new T.CanvasTexture(c); t.colorSpace = T.SRGBColorSpace; t.anisotropy = 8; t.wrapS = T.RepeatWrapping; return t;
  };

  /* ---------- geometri yardımcıları ---------- */
  // Kapalı halkalardan yüzey: f(t, a) -> [x, y, z]; a = 0 arkada başlar
  const loft = (rows, cols, f) => {
    const pos = [], uv = [], idx = [];
    for (let i = 0; i <= rows; i++) for (let j = 0; j <= cols; j++) {
      const a = (j % cols) / cols * 2 * PI + PI; pos.push(...f(i / rows, a)); uv.push(j / cols, 1 - i / rows);
    }
    for (let i = 0; i < rows; i++) for (let j = 0; j < cols; j++) {
      const p = i * (cols + 1) + j, q = p + cols + 1; idx.push(p, q, p + 1, q, q + 1, p + 1);
    }
    const g = new T.BufferGeometry();
    g.setAttribute('position', new T.Float32BufferAttribute(pos, 3)); g.setAttribute('uv', new T.Float32BufferAttribute(uv, 2));
    g.setIndex(idx); g.computeVertexNormals();
    const n = g.attributes.normal;
    for (let i = 0; i <= rows; i++) { // dikiş yerini yumuşat
      const p = i * (cols + 1), q = p + cols, v = V(n.getX(p) + n.getX(q), n.getY(p) + n.getY(q), n.getZ(p) + n.getZ(q)).normalize();
      n.setXYZ(p, v.x, v.y, v.z); n.setXYZ(q, v.x, v.y, v.z);
    }
    return g;
  };
  // Eğri boyunca yassı ya da yuvarlak tutam. center: dışa bakış yönünün hesaplandığı yükseklik
  const sweep = (pts, w, th = w, { seg = 26, sides = 10, hy = 0, groove = 0 } = {}) => {
    const c = new T.CatmullRomCurve3(pts, false, 'centripetal');
    const W = typeof w === 'function' ? w : () => w, H = typeof th === 'function' ? th : () => th, frames = [];
    for (let i = 0; i <= seg; i++) {
      const t = i / seg, p = c.getPoint(t), tan = c.getTangent(t), ref = V(p.x, p.y - Math.min(p.y, hy), p.z + 1e-4).normalize();
      const s = V().crossVectors(tan, ref); if (s.lengthSq() < 1e-3) s.copy(frames.length ? frames[frames.length - 1].s : V(1, 0, 0)); s.normalize();
      if (frames.length && s.dot(frames[frames.length - 1].s) < 0) s.negate();
      frames.push({ p, s, u: V().crossVectors(s, tan).normalize(), w: W(t), h: H(t) });
    }
    return loft(seg, sides, (t, a) => {
      const f = frames[Math.round(t * seg)], g = 1 + groove * Math.cos(a * 5), x = Math.cos(a) * f.w * g, y = Math.sin(a) * f.h * g;
      return [f.p.x + f.s.x * x + f.u.x * y, f.p.y + f.s.y * x + f.u.y * y, f.p.z + f.s.z * x + f.u.z * y];
    });
  };
  const taper = (r, end = .04, start = .55) => t => r * (t < .25 ? lerp(start, 1, smooth(0, .25, t)) : lerp(1, end, Math.pow((t - .25) / .75, 1.9)));
  const add = (parent, geo, m, p, s, r) => {
    const o = new T.Mesh(geo, m); if (p) o.position.set(...p); if (s) typeof s === 'number' ? o.scale.setScalar(s) : o.scale.set(...s); if (r) o.rotation.set(...r);
    o.castShadow = true; o.receiveShadow = true; parent.add(o); return o;
  };
  const ball = (r = 1, a = 24, b = 18) => new T.SphereGeometry(r, a, b);
  const group = (parent, x = 0, y = 0, z = 0) => { const g = new T.Group(); g.position.set(x, y, z); parent.add(g); return g; };
  const petal = (w, h, bend = .2) => { // yaprak / taç yaprağı
    const g = new T.PlaneGeometry(1, 1, 8, 12), p = g.attributes.position;
    for (let i = 0; i < p.count; i++) {
      const t = p.getY(i) + .5, x = p.getX(i) * w * Math.pow(Math.sin(PI * clamp(t * .94 + .05)), .8);
      p.setXYZ(i, x, t * h, bend * h * t * t - Math.abs(x) * .35);
    }
    g.computeVertexNormals(); return g;
  };
  const starShape = (R, r, d = .02) => {
    const s = new T.Shape(); for (let i = 0; i < 10; i++) { const a = i * PI / 5 + PI / 2, q = i % 2 ? r : R; s[i ? 'lineTo' : 'moveTo'](Math.cos(a) * q, Math.sin(a) * q); }
    return new T.ExtrudeGeometry(s, { depth: d, bevelEnabled: true, bevelSize: d * .5, bevelThickness: d * .5, bevelSegments: 2 });
  };

  /* ---------- kafa ---------- */
  const headPt = (n, detail = true) => {
    let x = n.x * .49, y = n.y * .53, z = n.z * (n.z > 0 ? .455 : .5);
    if (n.y < 0) { const t = -n.y; x *= 1 - .36 * Math.pow(t, 2.1); z *= 1 - .16 * t * t; }
    if (detail && n.z > 0) {
      z += .06 * Math.exp(-(x * x / .0013 + (y + .115) ** 2 / .0016)) + .018 * Math.exp(-(x * x / .001 + (y + .05) ** 2 / .006));
      z -= .016 * Math.exp(-((Math.abs(x) - .19) ** 2 / .009 + (y + .01) ** 2 / .012));
      z += .016 * Math.exp(-(x * x / .006 + (y + .255) ** 2 / .0016));
    }
    return V(x, y, z);
  };
  const dir = (az, el) => V(Math.sin(az) * Math.cos(el), Math.sin(el), Math.cos(az) * Math.cos(el));
  const surf = (az, el, lift = 1.1) => headPt(dir(az, el), false).multiplyScalar(lift);

  const paintFace = (c, shut) => canvasTex(1024, 1024, (g, W) => {
    g.fillStyle = c.skin; g.fillRect(0, 0, W, W);
    g.translate(W / 2, W / 2); g.scale(W / 1.2, -W / 1.2); g.lineCap = g.lineJoin = 'round';
    const glow = (x, y, r, col, al) => { const q = g.createRadialGradient(x, y, 0, x, y, r); q.addColorStop(0, col); q.addColorStop(1, col + '00'); g.globalAlpha = al; g.fillStyle = q; g.fillRect(x - r, y - r, r * 2, r * 2); g.globalAlpha = 1; };
    for (const s of [-1, 1]) {
      glow(s * .275, -.165, .125, c.blush, .5);
      g.save(); g.translate(s * .19, -.012); g.scale(s, 1); // +x dışa bakar
      glow(.01, .075, .13, c.shadow, .55);
      const eye = () => { g.beginPath(); g.moveTo(-.098, -.03); g.bezierCurveTo(-.075, .1, .065, .125, .108, .02); g.bezierCurveTo(.095, -.085, -.055, -.115, -.098, -.03); };
      if (!shut) {
        eye(); g.fillStyle = '#fffaf5'; g.fill(); g.save(); eye(); g.clip();
        const ix = s * .003 - .002, iy = -.006, q = g.createLinearGradient(0, .085, 0, -.09);
        q.addColorStop(0, c.eye[0]); q.addColorStop(1, c.eye[1]);
        g.fillStyle = c.eye[0]; g.beginPath(); g.ellipse(ix, iy, .078, .091, 0, 0, 7); g.fill();
        g.fillStyle = q; g.beginPath(); g.ellipse(ix, iy, .07, .083, 0, 0, 7); g.fill();
        g.fillStyle = '#160d18'; g.beginPath(); g.ellipse(ix, iy + .006, .036, .045, 0, 0, 7); g.fill();
        g.globalAlpha = .45; g.fillStyle = '#fff'; g.beginPath(); g.ellipse(ix, iy - .056, .036, .015, 0, 0, 7); g.fill(); g.globalAlpha = 1;
        g.fillStyle = '#fff'; g.beginPath(); g.ellipse(ix - s * .026, iy + .037, .02, .024, 0, 0, 7); g.fill();
        g.beginPath(); g.arc(ix + s * .029, iy - .026, .009, 0, 7); g.fill();
        const sh = g.createLinearGradient(0, .1, 0, .03); sh.addColorStop(0, 'rgba(50,20,50,.45)'); sh.addColorStop(1, 'rgba(50,20,50,0)'); g.fillStyle = sh; g.fillRect(-.13, .02, .26, .1);
        g.restore();
        g.fillStyle = c.lash; g.beginPath(); g.moveTo(-.103, -.035); g.bezierCurveTo(-.08, .098, .06, .13, .108, .022); g.lineTo(.146, .056);
        g.bezierCurveTo(.11, .125, -.06, .15, -.103, -.035); g.fill();
        g.strokeStyle = c.lash; g.lineWidth = .009;
        for (const [a, b, d, e] of [[.09, .06, .135, .096], [.066, .085, .1, .127]]) { g.beginPath(); g.moveTo(a, b); g.quadraticCurveTo(d - .01, b + .012, d, e); g.stroke(); }
        g.globalAlpha = .4; g.lineWidth = .006; g.beginPath(); g.moveTo(-.04, -.093); g.quadraticCurveTo(.05, -.1, .096, -.022); g.stroke(); g.globalAlpha = 1;
      } else {
        g.strokeStyle = c.lash; g.lineWidth = .017; g.beginPath(); g.moveTo(-.1, -.02); g.quadraticCurveTo(.005, -.085, .118, -.005); g.stroke();
        g.lineWidth = .009; for (const [a, b, d, e] of [[.09, -.03, .13, -.055], [.055, -.048, .08, -.084]]) { g.beginPath(); g.moveTo(a, b); g.lineTo(d, e); g.stroke(); }
      }
      g.fillStyle = c.brow; g.beginPath(); g.moveTo(-.088, .16); g.bezierCurveTo(-.03, .205, .055, .215, .125, .148); g.bezierCurveTo(.055, .188, -.03, .176, -.083, .138); g.closePath(); g.fill();
      g.restore();
      glow(s * .02, -.142, .016, c.shadow, .8);
    }
    // ağız
    g.fillStyle = c.lip; g.beginPath(); g.moveTo(-.078, -.236); g.bezierCurveTo(-.045, -.228, -.025, -.214, -.013, -.215); g.quadraticCurveTo(0, -.222, .013, -.215);
    g.bezierCurveTo(.025, -.214, .045, -.228, .078, -.236); g.bezierCurveTo(.045, -.295, -.045, -.295, -.078, -.236); g.fill();
    g.strokeStyle = c.lipLine; g.lineWidth = .0065; g.beginPath(); g.moveTo(-.09, -.228); g.bezierCurveTo(-.05, -.256, .05, -.256, .09, -.228); g.stroke();
    g.globalAlpha = .4; g.fillStyle = '#fff'; g.beginPath(); g.ellipse(0, -.265, .02, .005, 0, 0, 7); g.fill(); g.globalAlpha = 1;
    if (c.freckles) { const r = rng(9); g.fillStyle = c.shadow; for (let i = 0; i < 26; i++) { g.globalAlpha = .55; g.beginPath(); g.arc((i % 2 ? 1 : -1) * (.13 + r() * .2), -.13 - r() * .075, .004 + r() * .0035, 0, 7); g.fill(); } g.globalAlpha = 1; }
  });

  const headGeo = () => {
    const g = new T.SphereGeometry(1, 128, 96), p = g.attributes.position, u = g.attributes.uv, n = V();
    for (let i = 0; i < p.count; i++) {
      n.fromBufferAttribute(p, i).normalize(); const q = headPt(n); p.setXYZ(i, q.x, q.y, q.z);
      n.z > -.02 ? u.setXY(i, q.x / 1.2 + .5, q.y / 1.2 + .5) : u.setXY(i, .01, .99);
    }
    g.computeVertexNormals(); return g;
  };
  // Saç başlığı: yüz bölgesinde kafanın içine gömülür, böylece saç çizgisi yumuşak bir kenar olur
  const hairCap = ({ front = .62, side = -.15, back = -.55, vol = 1.1, part = 0, strands = 26 }) => {
    const g = new T.SphereGeometry(1, 160, 110), p = g.attributes.position, n = V();
    for (let i = 0; i < p.count; i++) {
      n.fromBufferAttribute(p, i).normalize(); const az = Math.atan2(n.x, n.z), A = Math.abs(az);
      const line = A < 1.25 ? lerp(front, side, Math.pow(A / 1.25, 2.6)) : lerp(side, back, smooth(1.25, 2, A));
      const m = smooth(line - .05, line + .07, n.y), q = headPt(n, false);
      const strand = Math.sin(Math.atan2(n.z + .15, n.x - part) * strands) * .007 * (1 - smooth(.86, 1, n.y));
      const groove = n.z > -.3 ? .03 * Math.exp(-((n.x - part) ** 2) / .0012) * smooth(.3, .6, n.y) : 0;
      q.multiplyScalar(lerp(.9, vol + strand - groove, m)); p.setXYZ(i, q.x, q.y, q.z);
    }
    g.computeVertexNormals(); return g;
  };

  /* ---------- gövde ---------- */
  const BODY = [[0, .105, .1, 0], [.07, .125, .11, 0], [.17, .29, .15, .0], [.3, .285, .185, .012], [.45, .262, .2, .022], [.72, .195, .155, .008], [.86, .185, .15, 0], [1, .235, .19, 0]];
  const bodyR = t => [curve(BODY.map(k => [k[0], k[1]]), t), curve(BODY.map(k => [k[0], k[2]]), t), curve(BODY.map(k => [k[0], k[3]]), t)];
  const Y0 = 2.06, Y1 = 1.24; // boyun -> kalça
  const torso = (from = 0, to = 1, grow = 1, dip = null) => loft(40, 56, (t, a) => {
    const front = Math.max(0, Math.cos(a)), tt = lerp(from + (dip ? dip * front ** 3 : 0), to, t), [rx, rz, oz] = bodyR(tt);
    return [Math.sin(a) * rx * grow, lerp(Y0, Y1, tt), Math.cos(a) * rz * grow + oz];
  });
  const skirt = ({ top = 1.46, bottom = .06, prof, folds = 14, amp = .06, zs = .94, hem = null, rows = 48, cols = 224 }) => loft(rows, cols, (t, a) => {
    const f = Math.pow(t, 1.3) * amp, r = curve(prof, t) * (1 + f * Math.cos(a * folds) + f * .35 * Math.cos(a * (folds / 2 | 0) + 1));
    const y = lerp(top, bottom, t) + (hem ? hem(a) * t ** 3 : 0); return [Math.sin(a) * r, y, Math.cos(a) * r * zs];
  });
  const hand = (parent, m, s) => {
    const h = group(parent, 0, -.4, 0);
    add(h, ball(), m, [0, -.045, 0], [.034, .06, .05]);
    for (let i = 0; i < 4; i++) add(h, new T.CapsuleGeometry(.0145, .05 - Math.abs(i - 1.4) * .008, 4, 10), m, [s * -.006, -.12 + Math.abs(i - 1.4) * .006, (i - 1.5) * .024], 1, [(i - 1.5) * -.09, 0, s * -.14]);
    add(h, new T.CapsuleGeometry(.0155, .042, 4, 10), m, [s * -.012, -.05, .055], 1, [-.7, 0, s * -.1]); return h;
  };
  const tube = (r0, r1, len, bulge = 0) => loft(20, 24, (t, a) => {
    const cap = Math.min(1, Math.sqrt(1 - Math.max(0, 1 - t * 14) ** 2) + .02), r = (lerp(r0, r1, t) + bulge * Math.sin(PI * t)) * cap; return [Math.sin(a) * r, -t * len, Math.cos(a) * r];
  });

  function base(c) {
    const root = new T.Group(), body = group(root), J = { root, body };
    const skin = skinMat({ color: c.skin }), open = paintFace(c, false), shut = paintFace(c, true);
    const faceM = skinMat({ map: open });
    J.skin = skin; J.chest = group(body, 0, Y1, 0); const chest = group(J.chest, 0, -Y1, 0); J.torso = chest;
    add(chest, torso(0, .5), skin);
    add(chest, loft(12, 28, (t, a) => { const r = lerp(.088, .104, t ** 2); return [Math.sin(a) * r, lerp(2.27, 2.02, t), Math.cos(a) * r - .01]; }), skin);
    J.head = group(chest, 0, 2.16, 0); J.h = group(J.head, 0, HY - 2.16 - .035, .02); J.h.scale.setScalar(.92);
    add(J.h, headGeo(), faceM);
    for (const s of [-1, 1]) { add(J.h, ball(), skin, [s * .485, -.06, -.02], [.035, .08, .055], [0, s * -.3, s * -.12]); }
    J.arms = [-1, 1].map(s => {
      const sh = group(chest, s * .262, 1.895, 0); add(sh, tube(.074, .058, .36), skin); add(sh, ball(.074), skin);
      const el = group(sh, 0, -.35, 0); add(el, ball(.058), skin); add(el, tube(.058, .037, .41, .004), skin);
      return { s, sh, el, hand: hand(el, skin, s) };
    });
    J.legs = [-1, 1].map(s => { const hip = group(body, s * .11, 1.24, 0), knee = group(hip, 0, -.56, 0); return { s, hip, knee }; });
    J.blink = v => { const m = v ? shut : open; if (faceM.map !== m) { faceM.map = m; } };
    J.earring = (geo, m, y = -.17) => [-1, 1].forEach(s => add(J.h, geo, m, [s * .5, y, 0]));
    return J;
  }
  const legs = (J, m, boot, { r = .092, high = .3 } = {}) => J.legs.forEach(l => {
    add(l.hip, tube(r * 1.2, r * .9, .57), m); add(l.knee, ball(r * .88), m); add(l.knee, tube(r * .9, r * .64, .6), m);
    if (high) { add(l.knee, loft(14, 28, (t, a) => { const q = lerp(.108, .082, t) + .012 * Math.cos(t * 9) * (1 - t); return [Math.sin(a) * q, lerp(-.6 + high, -.6, t), Math.cos(a) * q]; }), boot); }
    shoe(l, boot);
  });
  const shoe = (l, m) => {
    add(l.knee, ball(1, 28, 20), m, [l.s * .01, -.625, .065], [.082, .058, .165]); add(l.knee, ball(), m, [0, -.6, -.01], [.08, .075, .085]);
  };
  const sleeve = (J, m, rFn, len = .36, extra = {}) => J.arms.forEach(a => add(a.sh, loft(24, 40, (t, q) => { const r = curve(rFn, t) * (1 + (extra.fold || 0) * Math.cos(q * 10)); return [Math.sin(q) * r + a.s * (extra.out || 0) * Math.sin(PI * t), .05 - t * len, Math.cos(q) * r]; }), m));
  const cuff = (J, m, rFn, from, to, fold = 0) => J.arms.forEach(a => add(a.el, loft(20, 40, (t, q) => { const r = curve(rFn, t) * (1 + fold * t * Math.cos(q * 9)); return [Math.sin(q) * r, -lerp(from, to, t), Math.cos(q) * r]; }), m));
  const ring = (J, y, m, k = 1.05, th = .022) => { // bele kuşak
    const t = (Y0 - y) / (Y0 - Y1), [rx, rz, oz] = bodyR(t);
    return add(J.torso, loft(20, 64, (u, a) => { const b = u * 2 * PI, q = 1 + Math.cos(b) * .05; return [Math.sin(a) * rx * k * q, y + Math.sin(b) * th, Math.cos(a) * rz * k * q + oz]; }), m);
  };
  const locks = (J, m, list) => list.forEach(([pts, w, th, o]) => add(J.h, sweep(pts, taper(w, o?.end), taper(th, o?.end), { groove: .05, ...o }), m));
  const braid = (parent, pts, r, m, n) => {
    const c = new T.CatmullRomCurve3(pts), g = ball(1, 20, 14);
    for (let i = 0; i < n; i++) {
      const t = i / n, p = c.getPoint(t), tan = c.getTangent(t), side = V().crossVectors(tan, V(0, 0, 1)).normalize(), k = r * (1 - t * .35), s = i % 2 ? 1 : -1;
      const o = add(parent, g, m, [p.x + side.x * k * .42 * s, p.y + side.y * k * .42 * s, p.z], [k * .72, k * 1.12, k * .8]);
      o.rotation.z = Math.atan2(-tan.x, -tan.y) * -1 + s * .62;
    }
    return c.getPoint(1);
  };

  /* ---------- dokular ---------- */
  const starCloth = (a, b, trim) => canvasTex(2048, 1024, (g, W, H) => {
    const q = g.createLinearGradient(0, 0, 0, H); q.addColorStop(0, a); q.addColorStop(.45, a); q.addColorStop(1, b); g.fillStyle = q; g.fillRect(0, 0, W, H);
    const r = rng(41), P = []; g.fillStyle = trim; g.strokeStyle = trim;
    for (let i = 0; i < 520; i++) { const y = H * (.12 + .84 * Math.sqrt(r())); g.globalAlpha = .35 + r() * .6; g.beginPath(); g.arc(r() * W, y, 1 + r() * 2.6, 0, 7); g.fill(); }
    g.globalAlpha = 1; g.lineWidth = 2.5;
    for (let k = 0; k < 8; k++) { // uydurma takımyıldızlar
      const x0 = k * W / 8 + 30, pts = [...Array(6)].map((_, i) => [x0 + i * 34 + r() * 16, H * (.62 + r() * .24)]);
      g.globalAlpha = .75; g.beginPath(); pts.forEach((p, i) => g[i ? 'lineTo' : 'moveTo'](...p)); g.stroke(); g.globalAlpha = 1;
      pts.forEach(([x, y], i) => { const R = i % 2 ? 7 : 13; g.beginPath(); for (let j = 0; j < 8; j++) { const an = j * PI / 4, d = j % 2 ? R * .32 : R; g.lineTo(x + Math.cos(an) * d, y + Math.sin(an) * d * .8); } g.fill(); });
    }
    g.fillRect(0, H * .955, W, 9); g.fillRect(0, H * .985, W, 16);
  });
  const tileCloth = (bg, c1, c2, c3) => canvasTex(2048, 1024, (g, W, H) => {
    g.fillStyle = bg; g.fillRect(0, 0, W, H);
    const leaf = (x, y, l, w, a, col) => { g.save(); g.translate(x, y); g.rotate(a); g.fillStyle = col; g.beginPath(); g.moveTo(0, 0); g.bezierCurveTo(w, -l * .3, w * .8, -l * .75, 0, -l); g.bezierCurveTo(-w * .8, -l * .75, -w, -l * .3, 0, 0); g.fill(); g.restore(); };
    const motif = (x, y, s) => { // lale ve yapraklar
      g.save(); g.translate(x, y); g.scale(s * .8, s); g.strokeStyle = c1; g.lineWidth = 5; g.beginPath(); g.moveTo(0, 95); g.lineTo(0, 0); g.stroke();
      leaf(0, 92, 105, 20, -.62, c2); leaf(0, 92, 105, 20, .62, c2); leaf(0, 90, 66, 12, -1.15, c1); leaf(0, 90, 66, 12, 1.15, c1);
      leaf(-6, 14, 88, 24, -.34, c1); leaf(6, 14, 88, 24, .34, c1); leaf(0, 14, 92, 24, 0, c3);
      g.fillStyle = bg; g.beginPath(); g.arc(0, -28, 5, 0, 7); g.fill(); g.restore();
    };
    for (let i = 0; i < 16; i++) { motif((i + .5) * W / 16, H * .73, .95); motif(i * W / 16, H * .5, .55); motif((i + .5) * W / 16, H * .31, .4); }
    g.fillStyle = c1; g.fillRect(0, H * .85, W, H * .15); g.fillStyle = c2; g.fillRect(0, H * .85, W, 9);
    for (let i = 0; i < 32; i++) { const x = (i + .5) * W / 32, y = H * .925; for (let j = 0; j < 6; j++) leaf(x, y, 30, 9, j * PI / 3, bg); g.fillStyle = c3; g.beginPath(); g.arc(x, y, 7, 0, 7); g.fill(); leaf(x + W / 64, y + 24, 48, 9, 0, c2); }
    g.fillStyle = c2; g.fillRect(0, H * .98, W, 20);
  });
  const fadeCloth = (a, b, trim, lines = 0) => canvasTex(1024, 512, (g, W, H) => {
    const q = g.createLinearGradient(0, 0, 0, H); q.addColorStop(0, a); q.addColorStop(1, b); g.fillStyle = q; g.fillRect(0, 0, W, H);
    g.fillStyle = trim; for (let i = 0; i < lines; i++) g.fillRect(0, i * H / lines, W, H / lines / 2); if (!lines) g.fillRect(0, H * .965, W, H * .035);
  });

  /* ---------- kadro ---------- */
  const CAST = [
    { id: 'nar', name: 'Nar', role: 'Nar bahçesinin bekçisi', about: 'Etekleri açmış bir nar çiçeği gibidir. Bahçedeki her ağacın adını bilir, bir şey ters gidince ilk o duyar.',
      skin: '#8d5237', shadow: '#5d2d1f', blush: '#d4553f', eye: ['#3a1a12', '#b5662f'], lash: '#1c0f12', brow: '#1f1214', lip: '#b23a45', lipLine: '#6d1d2a', hair: '#241519',
      outfits: [['#b3203c', '#f0654a', '#ffc861'], ['#d9562b', '#ffb14a', '#fff0c9'], ['#7a1f5c', '#e0568a', '#ffd27a']] },
    { id: 'lodos', name: 'Lodos', role: 'Rüzgâr kaptanı', about: 'Uçan gemisini atkısının yönüne bakarak sürer. Haritaya pek güvenmez, buluta sorar.',
      skin: '#f0c3a2', shadow: '#c07f5e', blush: '#f08066', eye: ['#17444d', '#45b3a4'], lash: '#23303a', brow: '#1d6a70', lip: '#d9705f', lipLine: '#9c3f38', hair: '#1f8c8c', freckles: true,
      outfits: [['#f2a62b', '#fff3dc', '#e14b3b'], ['#2f4f9d', '#fff3dc', '#f7b733'], ['#d8574a', '#fdeedd', '#2a9d95']] },
    { id: 'sureyya', name: 'Süreyya', role: 'Yıldız haritacısı', about: 'Eteğindeki takımyıldızları kendi keşfetti. Başındaki halkalar, o gece gökte ne varsa ona göre döner.',
      skin: '#c98d63', shadow: '#8f5536', blush: '#e0705a', eye: ['#5a2d0c', '#eda23a'], lash: '#2a1a2c', brow: '#8b8093', lip: '#b8505a', lipLine: '#7a2b38', hair: '#dcd6e6',
      outfits: [['#17275e', '#1f7f9e', '#ffd978'], ['#3a1d55', '#c1506f', '#ffe3a1'], ['#0d4246', '#3fa37d', '#fbe7a6']] },
    { id: 'cini', name: 'Çini', role: 'Çini ustası', about: 'Fırçasıyla çizdiği laleler gece olunca kokar. Eteğinin desenini her baharda yeniden boyar.',
      skin: '#f3cfb0', shadow: '#c58d6d', blush: '#f0857a', eye: ['#13235f', '#4a86dd'], lash: '#1a1626', brow: '#2a2230', lip: '#cf4a4f', lipLine: '#8e2a33', hair: '#231d33',
      outfits: [['#fbf7ec', '#1c4aa8', '#e0452f', '#22a7a5'], ['#fff1e4', '#a4283c', '#f2a02b', '#2c8a80'], ['#eaf6f2', '#0f6d6c', '#e8735a', '#7cbf5e']] },
    { id: 'defne', name: 'Defne', role: 'Orman izcisi', about: 'Pelerini her mevsim renk değiştirir. Kaybolanları yola çıkarır, karşılığında bir hikâye ister.',
      skin: '#dba37c', shadow: '#a4694a', blush: '#e57a5e', eye: ['#1d3b1e', '#7fae3d'], lash: '#2a1a14', brow: '#5a3220', lip: '#c25a50', lipLine: '#843430', hair: '#7a4326', freckles: true,
      outfits: [['#2f6b3f', '#9cc04f', '#f4dfa6'], ['#a94a22', '#efa638', '#ffe9b8'], ['#34607a', '#a9d3d8', '#fff3d8']] },
  ];

  const DRESS = {
    nar(J, c, [a, b, tr]) {
      const A = mat(a, { roughness: .5 }), G = gold(tr), H = hairMat(c.hair), r = rng(77);
      const S = group(J.body);
      J.skirt = S;
      // nar çiçeği: sivri uçlu iki kat etek
      const hem = (n, d, ph = 0) => q => -d * Math.pow(Math.abs(Math.cos((q + ph) * n / 2)), 1.6) + d * .5;
      add(S, skirt({ bottom: .16, prof: [[0, .2], [.16, .34], [.45, .55], [.8, .6], [1, .72]], folds: 12, amp: .05, hem: hem(12, .16) }), mat('#fff', { map: fadeCloth(a, b, tr), roughness: .5 }));
      add(S, skirt({ bottom: .62, prof: [[0, .205], [.18, .37], [.5, .56], [.8, .62], [1, .74]], folds: 8, amp: .05, hem: hem(8, .34) }), mat('#fff', { map: fadeCloth(a, a, tr), roughness: .45 }));
      add(J.torso, torso(.2, 1, 1.05, .1), A); ring(J, 1.42, G, 1.12, .035);
      add(J.torso, ball(.045), mat('#ff5a4d', { roughness: .15 }), [0, 1.42, .185]);
      for (let i = 0; i < 9; i++) { const q = (i - 4) * .3; add(J.torso, petal(.13, .16, .35), i % 2 ? mat(b) : A, [Math.sin(q) * .27, 1.83 - .05 * Math.cos(q), Math.cos(q) * .16 + .02], 1, [.75, q, 0, 'YXZ']); }
      sleeve(J, A, [[0, .06], [.25, .12], [.6, .125], [.9, .078], [1, .085]], .24, { fold: .05 });
      J.arms.forEach(m => { add(m.el, new T.TorusGeometry(.045, .012, 10, 30), G, [0, -.35, 0], 1, [PI / 2, 0, 0]); add(m.el, new T.TorusGeometry(.047, .008, 10, 30), G, [0, -.32, 0], 1, [PI / 2, 0, 0]); });
      J.legs.forEach(l => { add(l.hip, tube(.09, .075, .57), J.skin); add(l.knee, tube(.075, .05, .6), J.skin); shoe(l, A); });
      // bulut gibi kıvırcık saç
      add(J.h, hairCap({ front: .6, side: 0, back: -.5, vol: 1.12, strands: 40 }), H);
      const curl = (n, R, w) => { const p = []; for (let i = 0; i <= 26; i++) { const t = i / 26, q = t * PI * 2 * n; p.push(V(Math.cos(q) * R * (1 - t * .35), Math.sin(q) * R * (1 - t * .35), t * R * .9)); } return new T.TubeGeometry(new T.CatmullRomCurve3(p), 44, w, 7); };
      const cg = [curl(1.7, .085, .032), curl(1.4, .1, .036), curl(2, .075, .028)], bg = ball(.1, 14, 10);
      for (let i = 0; i < 230; i++) {
        const y = 1 - 1.72 * (i + .5) / 230, q = i * 2.39996, n = V(Math.sin(q) * Math.sqrt(1 - y * y), y, Math.cos(q) * Math.sqrt(1 - y * y)), az = Math.abs(Math.atan2(n.x, n.z));
        if (az < 1.45 && y < lerp(.72, .18, (az / 1.45) ** 2.2)) continue;
        const k = 1.2 + .16 * (1 - Math.abs(y)) + r() * .07, p = V(n.x * .5 * k, n.y * .54 * k + (y < 0 ? y * .06 : 0), n.z * .5 * k - .03);
        const o = add(J.h, cg[i % 3], H, p.toArray(), .9 + r() * .35); o.lookAt(o.position.clone().add(n)); o.rotateZ(r() * 6); if (i % 2) add(J.h, bg, H, p.clone().multiplyScalar(.8).toArray());
      }
      // nar tacı: çanak yapraklı küçük taç
      const cr = group(J.h, .2, .6, .24); cr.rotation.set(.42, 0, -.3);
      add(cr, ball(.1), mat('#d92f3e', { roughness: .28 }), [0, .02, 0]);
      for (let i = 0; i < 6; i++) { const q = i * PI / 3; add(cr, petal(.06, .13, .4), G, [Math.sin(q) * .035, .09, Math.cos(q) * .035], 1, [.25, q, 0]).rotation.order = 'YXZ'; }
      for (const s of [-1, 1]) for (let i = 0; i < 2; i++) add(cr, petal(.09, .22, .25), mat('#3f7a3c'), [s * .06, -.03, 0], 1, [.3 - i * .7, 0, s * -(1.15 + i * .35)]);
      J.earring(ball(.032), mat('#e2313f', { roughness: .15 }));
    },
    lodos(J, c, [a, w, tr]) {
      const A = mat(a), W = mat(w), R = mat(tr), D = mat('#27364d'), L = mat('#6d3b28', { roughness: .45 }), G = gold(), H = hairMat(c.hair);
      legs(J, D, L, { high: .34 }); J.legs.forEach(l => add(l.knee, new T.TorusGeometry(.105, .02, 10, 32), mat('#a9643d'), [0, -.27, 0], 1, [PI / 2, 0, 0]));
      add(J.torso, torso(.17, 1, 1.04), mat('#fff', { map: fadeCloth(w, w, '#2c5d86', 13) }));
      add(J.body, skirt({ top: 1.36, bottom: 1.1, prof: [[0, .19], [.5, .205], [1, .2]], folds: 4, amp: 0 }), D);
      // önü açık uzun kaptan ceketi
      const coat = (top, bot, prof, open, fl = 0) => { const n = 90, m = 30, pos = [], idx = []; for (let i = 0; i <= m; i++) for (let j = 0; j <= n; j++) { const t = i / m, o = curve(open, t), q = lerp(o, 2 * PI - o, j / n), f = fl * t * Math.cos(q * 9), r = curve(prof[0], t) * (1 + f), z = curve(prof[1], t) * (1 + f); pos.push(Math.sin(q) * r, lerp(top, bot, t), Math.cos(q) * z + .008); } for (let i = 0; i < m; i++) for (let j = 0; j < n; j++) { const p = i * (n + 1) + j, k = p + n + 1; idx.push(p, k, p + 1, k, k + 1, p + 1); } const g = new T.BufferGeometry(); g.setAttribute('position', new T.Float32BufferAttribute(pos, 3)); g.setIndex(idx); g.computeVertexNormals(); return g; };
      add(J.torso, coat(2.02, 1.36, [[[0, .15], [.16, .318], [.35, .318], [.55, .3], [.8, .235], [1, .228]], [[0, .12], [.16, .18], [.35, .228], [.55, .24], [.8, .2], [1, .188]]], [[0, .7], [.5, .42], [1, .34]]), A);
      const S = J.skirt = group(J.body); add(S, coat(1.37, .5, [[[0, .232], [.3, .34], [1, .52]], [[0, .2], [.3, .31], [1, .5]]], [[0, .34], [1, .75]], .06), A);
      for (const s of [-1, 1]) { add(J.torso, sweep([V(s * .13, 1.96, .13), V(s * .165, 1.8, .228), V(s * .115, 1.62, .252), V(s * .08, 1.42, .212)], t => .05 * (1 - t * .6), .014, { hy: 3 }), W); for (let i = 0; i < 3; i++) add(J.torso, ball(.018), G, [s * (.155 - i * .018), 1.66 - i * .1, .212 - i * .012]); add(J.torso, new T.BoxGeometry(.13, .02, .16, 2, 2, 4), G, [s * .27, 1.965, 0], 1, [0, 0, s * -.35]); }
      ring(J, 1.39, L, 1.25, .035); add(J.torso, new T.TorusGeometry(.04, .012, 8, 28), G, [0, 1.39, .245]);
      sleeve(J, A, [[0, .08], [.2, .1], [1, .082]], .42); cuff(J, A, [[0, .08], [.8, .072], [1, .076]], 0, .33); cuff(J, W, [[0, .083], [1, .093]], .24, .345);
      // rüzgârda uçan atkı
      add(J.torso, loft(20, 60, (t, q) => { const b = t * 2 * PI, k = 1 + .1 * Math.sin(q * 3 + b); return [Math.sin(q) * (.165 + Math.cos(b) * .06 * k), 2.05 + Math.sin(b) * .06 * k - .025 * Math.cos(q), Math.cos(q) * (.15 + Math.cos(b) * .055 * k)]; }), R);
      J.sway = group(J.torso, .08, 2.03, -.14); for (const [k, y] of [[0, 0], [1, -.13]]) add(J.sway, sweep([V(0, 0, 0), V(.22, .03 + y * .5, -.12), V(.48, -.06 + y, -.1), V(.72, .05 + y, -.2), V(.98 - k * .2, -.05 + y, -.17)], t => .055 + t * .035, .012, { hy: 9 }), R);
      // rüzgârla yana savrulan kısa saç
      add(J.h, hairCap({ front: .58, side: -.2, back: -.72, vol: 1.12, part: -.35, strands: 20 }), H);
      const L2 = []; const P = (z, e, l) => surf(z, e, l);
      for (let i = 0; i < 6; i++) L2.push([[P(-.5 + i * .04, 1.02 - i * .03, 1.1), P(-.1 + i * .14, .82 - i * .05, 1.19), P(.42 + i * .15, .58 - i * .1, 1.2), P(.88 + i * .13, .18 - i * .1, 1.2), V(.6 + i * .025, -.09 - i * .06, .24 - i * .07)], .125, .055]);
      for (let i = 0; i < 3; i++) L2.push([[P(-.5, 1.02, 1.1), P(-.7 - i * .1, .68, 1.17), P(-.98 - i * .16, .2, 1.16), P(-1.1 - i * .2, -.2, 1.15), V(-.43 - i * .02, -.36 - i * .03, .2 - i * .13)], .105, .05]);
      for (let i = 0; i < 11; i++) { const z = 1.5 + i * .335; L2.push([[P(z, .75, 1.08), P(z, .25, 1.17), P(z, -.3, 1.22), V(Math.sin(z) * .5 + .08, -.46, Math.cos(z) * .48), V(Math.sin(z) * .52 + .22, -.53 + (i % 2) * .07, Math.cos(z) * .52)], .15, .07]); }
      L2.push([[P(-.4, 1.1, 1.08), V(.02, .69, .02), V(.24, .78, -.04), V(.42, .71, -.08)], .09, .05], [[P(-.4, 1.2, 1.08), V(.05, .64, -.12), V(.3, .68, -.2), V(.52, .56, -.22)], .1, .05]);
      locks(J, H, L2);
      // pilot gözlüğü
      for (const s of [-1, 1]) { const g = group(J.h, s * .15 - .06, .51, .33); g.rotation.set(-.72, s * .24, 0); add(g, new T.TorusGeometry(.095, .02, 12, 36), G); add(g, ball(.09, 24, 12), mat('#8fd8dd', { roughness: .08, metalness: .3 }), [0, 0, 0], [1, 1, .25]); }
      J.earring(new T.TorusGeometry(.035, .008, 8, 24), G);
    },
    sureyya(J, c, [a, b, tr]) {
      const A = mat(a, { roughness: .45 }), G = gold(tr), H = hairMat(c.hair), S = J.skirt = group(J.body);
      add(S, skirt({ bottom: .03, prof: [[0, .2], [.12, .28], [.4, .47], [.75, .68], [1, .86]], folds: 13, amp: .055 }), mat('#fff', { map: starCloth(a, b, tr), roughness: .42 }));
      add(J.torso, torso(.13, 1, 1.05), mat('#fff', { map: starCloth(a, a, tr), roughness: .45 })); ring(J, 1.43, G, 1.1, .018);
      // hilal biçimli yaka ve pelerin
      add(J.torso, loft(16, 80, (t, q) => { const r = curve([[0, .125], [.3, .27], [1, .36]], t), k = 1 + .03 * t * Math.cos(q * 12); return [Math.sin(q) * r * k, 2.03 - t * .29 - .05 * t * Math.cos(q), Math.cos(q) * r * .72 * k + .012]; }), mat('#fff', { map: fadeCloth(b, a, tr), roughness: .45 }));
      add(J.torso, starShape(.06, .027), G, [0, 1.93, .218], 1, [-.45, 0, 0]);
      J.cape = group(J.torso, 0, 1.95, -.12); { const g = new T.PlaneGeometry(1, 1, 40, 26), p = g.attributes.position; for (let i = 0; i < p.count; i++) { const x = p.getX(i), t = .5 - p.getY(i); p.setXYZ(i, x * lerp(.5, 1.75, t ** .8), -t * 1.72, -.05 - t * .85 + .3 * x * x * 2 + .035 * t * Math.cos(x * 28)); } g.computeVertexNormals(); add(J.cape, g, mat(b, { roughness: .4, transparent: true, opacity: .82 })); }
      J.arms.forEach(m => add(m.sh, ball(.088), A)); sleeve(J, A, [[0, .082], [.2, .1], [1, .072]], .42); cuff(J, A, [[0, .068], [.4, .07], [.7, .1], [1, .165]], 0, .36, .05); cuff(J, G, [[0, .163], [1, .169]], .35, .365, .05);
      J.legs.forEach(l => { add(l.knee, tube(.075, .05, .6), J.skin); shoe(l, G); });
      add(J.h, hairCap({ front: .56, side: -.18, back: -.86, vol: 1.1, part: .0, strands: 30 }), H);
      const L = []; for (const s of [-1, 1]) {
        for (let i = 0; i < 4; i++) L.push([[surf(s * .03, 1.08 - i * .1, 1.09), surf(s * (.4 + i * .08), .8 - i * .03, 1.16), surf(s * (.92 + i * .1), .34 + i * .08, 1.155), surf(s * (1.5 + i * .22), .2 + i * .12, 1.12), surf(s * (2.2 + i * .2), .42 + i * .1, 1.09)], .1, .045]);
        L.push([[surf(s * .95, .32, 1.12), surf(s * 1.15, -.08, 1.15), V(s * .5, -.3, .2), V(s * .44, -.5, .23), V(s * .5, -.66, .19)], .055, .035]);
      }
      locks(J, H, L);
      const bun = group(J.h, 0, .66, -.2); add(bun, ball(.2, 32, 24), H, [0, .02, 0], [1, .86, 1]);
      for (let i = 0; i < 7; i++) { const q = i * PI / 3.5; add(bun, sweep([0, .3, .6, .9, 1.2].map(t => V(Math.sin(q + t * 1.6) * .215 * Math.sin(.5 + t * 1.5), .19 * Math.cos(.35 + t * 1.6) + .03, Math.cos(q + t * 1.6) * .215 * Math.sin(.5 + t * 1.5))), taper(.06, .3), taper(.035, .3)), H); }
      // yörünge halkaları
      J.orbit = group(J.h, 0, .66, -.2); J.orbit.rotation.set(.32, 0, .2);
      [[.33, 0, 0, '#ff8f6b'], [.43, .42, .1, '#7fe0d4']].forEach(([R, x, z, col], i) => { const o = group(J.orbit); o.rotation.set(PI / 2 + x, z, 0); add(o, new T.TorusGeometry(R, .0085, 8, 110), G); const pl = group(o); pl.userData.speed = i ? -.5 : .8; add(pl, ball(.048 - i * .01), mat(col, { roughness: .3 }), [R, 0, 0]); });
      add(J.h, starShape(.052, .023), G, [0, .43, .395], 1, [-.55, 0, 0]);
      J.earring(starShape(.035, .015, .01), G);
    },
    cini(J, c, [a, b, d, e]) {
      const A = mat(a, { roughness: .35 }), B = mat(b, { roughness: .35 }), D = mat(d, { roughness: .4 }), G = gold(), H = hairMat(c.hair), S = J.skirt = group(J.body);
      add(S, skirt({ bottom: .14, prof: [[0, .2], [.1, .36], [.35, .62], [.7, .79], [1, .84]], folds: 16, amp: .028 }), mat('#fff', { map: tileCloth(a, b, e, d), roughness: .32 }));
      add(S, skirt({ bottom: .05, prof: [[0, .19], [.4, .55], [1, .8]], folds: 26, amp: .05 }), mat(e, { roughness: .5 }));
      add(J.torso, torso(.16, 1, 1.05, .1), B);
      add(J.torso, loft(20, 2, (t, q) => [0, 0, 0]), B).visible = false;
      // kaftan önü
      add(J.torso, sweep([V(0, 1.86, .19), V(0, 1.7, .235), V(0, 1.55, .215), V(0, 1.4, .19)], t => .075 - t * .02, .012, { hy: 3 }), A); for (let i = 0; i < 4; i++) add(J.torso, ball(.0165), D, [0, 1.8 - i * .1, .232 - i * .007]);
      ring(J, 1.42, D, 1.13, .04); add(J.torso, new T.CylinderGeometry(.06, .06, .02, 8), G, [0, 1.42, .2], 1, [PI / 2, PI / 8, 0]); add(J.torso, ball(.032), mat(e, { roughness: .12 }), [0, 1.42, .208], [1, 1, .5]);
      sleeve(J, A, [[0, .06], [.3, .145], [.65, .15], [.92, .085], [1, .09]], .36, { fold: .07 }); cuff(J, B, [[0, .073], [1, .052]], .02, .35);
      J.legs.forEach(l => { add(l.knee, tube(.075, .05, .6), J.skin); shoe(l, D); });
      // kâkül ve halka örgüler
      add(J.h, hairCap({ front: .5, side: -.25, back: -.6, vol: 1.09, strands: 34 }), H);
      const L = []; for (let i = 0; i < 9; i++) { const q = (i - 4) * .2; L.push([[surf(q * .35, 1.12, 1.08), surf(q * .8, .82, 1.15), surf(q, .52, 1.17), surf(q * 1.04, .27, 1.13)], .085, .036, { end: .55 }]); }
      for (const s of [-1, 1]) L.push([[surf(s * .75, .75, 1.09), surf(s * 1.02, .3, 1.15), surf(s * 1.12, -.1, 1.14), V(s * .455, -.3, .235), V(s * .42, -.44, .25)], .075, .04, { end: .3 }]);
      locks(J, H, L);
      for (const s of [-1, 1]) {
        const p = []; for (let i = 0; i <= 14; i++) { const q = i / 14 * 2 * PI + .9; p.push(V(s * (.63 + Math.cos(q) * .17), -.14 + Math.sin(q) * .23, -.1)); }
        braid(J.h, p, .095, H, 24); add(J.h, ball(.055), D, [s * .53, .07, -.06]); for (let i = 0; i < 5; i++) add(J.h, petal(.07, .12, .3), i % 2 ? A : mat(e), [s * .53, .07, -.03], 1, [.5, 0, i * PI * .4]);
      }
      // çini parçalarından yelpaze taç
      const cr = group(J.h, 0, .47, .2); cr.rotation.x = -.28;
      for (let i = 0; i < 7; i++) { const q = (i - 3) * .3, h = .2 - Math.abs(i - 3) * .028, t = group(cr, Math.sin(q) * .43, .0 - Math.abs(i - 3) ** 2 * .012, Math.cos(q) * .28 - .18); t.rotation.set(.02, q, q * -.35); const sh = new T.Shape(); sh.moveTo(-.052, 0); sh.lineTo(-.052, h * .55); sh.quadraticCurveTo(-.045, h * .85, 0, h); sh.quadraticCurveTo(.045, h * .85, .052, h * .55); sh.lineTo(.052, 0); add(t, new T.ExtrudeGeometry(sh, { depth: .016, bevelSize: .007, bevelThickness: .007, bevelSegments: 2 }), G, [0, 0, 0]); add(t, new T.ExtrudeGeometry(sh, { depth: .012, bevelEnabled: false }), i % 2 ? A : B, [0, h * .1, .017], .78); add(t, petal(.045, h * .5, .03), i % 2 ? B : D, [0, h * .2, .037]); }
      J.earring(new T.OctahedronGeometry(.036), mat(e, { roughness: .12 }));
      // fırça
      const f = group(J.arms[1].hand, 0, -.09, .03); f.rotation.set(1.2, 0, 0); add(f, new T.CylinderGeometry(.011, .008, .42, 10), mat('#b9793d')); add(f, new T.CylinderGeometry(.013, .013, .05, 10), G, [0, .22, 0]); add(f, new T.ConeGeometry(.02, .09, 12), B, [0, .285, 0]);
    },
    defne(J, c, [a, b, tr]) {
      const A = mat(a), B = mat(b), CR = mat(tr), L = mat('#5b3524', { roughness: .5 }), G = gold('#d9a24a'), H = hairMat(c.hair), S = J.skirt = group(J.body), dk = mat(new T.Color(a).multiplyScalar(.55));
      legs(J, dk, L, { high: .42 }); J.legs.forEach(l => [-.24, -.36, -.48].forEach(y => add(l.knee, new T.TorusGeometry(.1 + (y + .4) * .06, .009, 8, 28), CR, [0, y, 0], 1, [PI / 2 + .25, 0, 0])));
      // yaprak katlı kısa etek
      add(S, skirt({ bottom: .86, prof: [[0, .2], [.4, .34], [1, .47]], folds: 10, amp: .05 }), dk);
      const shades = [a, b, new T.Color(a).lerp(new T.Color(b), .5)].map(x => mat(x)); [[14, 1.02, .37, .37, .24], [13, 1.2, .3, .36, .22], [11, 1.36, .22, .34, .19]].forEach(([n, y, r, h, w], k) => { for (let i = 0; i < n; i++) { const q = (i + k * .5) / n * 2 * PI, g = group(S, Math.sin(q) * r, y, Math.cos(q) * r * .92); g.rotation.y = q; add(g, petal(w, h, -.12), shades[(i + k) % 3], [0, 0, 0], 1, [PI - .42, 0, 0]); } });
      add(J.torso, torso(.15, 1, 1.04), CR); add(J.torso, torso(.42, 1, 1.09, -.02), L); for (let i = 0; i < 3; i++) for (const s of [-1, 1]) add(J.torso, new T.CapsuleGeometry(.007, .085, 4, 8), CR, [0, 1.65 - i * .075, .222 - i * .008], 1, [0, 0, s * .95]);
      ring(J, 1.4, G, 1.12, .018);
      sleeve(J, CR, [[0, .07], [.3, .11], [1, .1]], .42, { fold: .03 }); cuff(J, CR, [[0, .1], [.4, .095], [1, .06]], 0, .24, .03); cuff(J, L, [[0, .068], [1, .054]], .18, .36);
      // yaprak uçlu pelerin
      J.cape = group(J.torso, 0, 1.97, -.1); { const g = new T.PlaneGeometry(1, 1, 60, 30), p = g.attributes.position; for (let i = 0; i < p.count; i++) { const x = p.getX(i), t = .5 - p.getY(i); p.setXYZ(i, x * lerp(.56, 1.35, t ** .8), -t * (1.45 + .12 * Math.abs(Math.sin(x * PI * 5))), -.07 - t * .48 + .34 * x * x * 2 + .03 * t * Math.cos(x * 30)); } g.computeVertexNormals(); add(J.cape, g, A); }
      add(J.torso, loft(18, 60, (t, q) => { const u = t * 2 * PI, r = .19 + Math.cos(u) * .085, bk = (1 - Math.cos(q)) / 2; return [Math.sin(q) * r * 1.22, 2.0 + Math.sin(u) * .07 + bk * .07, Math.cos(q) * r - bk * .06]; }), A);
      for (const s of [-1, 1]) add(J.torso, petal(.09, .17, .1), B, [s * .015, 1.93, .235], 1, [-.1, 0, s * -2.2]); add(J.torso, ball(.03), G, [0, 1.94, .25]);
      // yandan kalın örgü
      add(J.h, hairCap({ front: .58, side: -.2, back: -.62, vol: 1.1, part: -.25, strands: 24 }), H);
      const K = []; for (let i = 0; i < 5; i++) K.push([[surf(-.3, 1.02 - i * .04, 1.09), surf(.15 + i * .1, .84 - i * .02, 1.17), surf(.72 + i * .1, .5, 1.18), surf(1.12 + i * .1, .02, 1.17), V(.46 + i * .01, -.3, .16 - i * .06), V(.4, -.5, .1 - i * .03)], .11, .05, { end: .4 }]);
      for (let i = 0; i < 3; i++) K.push([[surf(-.32, 1.02, 1.09), surf(-.62 - i * .1, .66, 1.17), surf(-1.02 - i * .2, .1, 1.16), surf(-1.7 - i * .2, -.35, 1.14), V(-.2, -.46, -.42), V(.2, -.5, -.3)], .1, .05, { end: .4 }]);
      for (let i = 0; i < 6; i++) { const q = 1.9 + i * .45; K.push([[surf(q, .8, 1.08), surf(q, .3, 1.16), surf(q, -.25, 1.17), V(Math.sin(q) * .36 + .1, -.46, Math.cos(q) * .36), V(.34, -.54, -.02)], .15, .065, { end: .4 }]); }
      K.push([[surf(-.8, .5, 1.12), surf(-1.08, .1, 1.17), V(-.49, -.2, .23), V(-.45, -.38, .27), V(-.49, -.5, .24)], .04, .028]); locks(J, H, K);
      J.braid = group(J.h, .37, -.46, .06); const end = braid(J.braid, [V(0, .04, 0), V(.06, -.14, .1), V(.03, -.4, .22), V(-.02, -.68, .25), V(-.01, -.92, .22)], .135, H, 17); add(J.braid, new T.TorusGeometry(.055, .022, 10, 24), G, end.toArray(), 1, [PI / 2, 0, 0]);
      for (let i = 0; i < 5; i++) add(J.braid, sweep([end, V(end.x + (i - 2) * .03, end.y - .1, end.z + .02), V(end.x + (i - 2) * .018, end.y - .22, end.z)], taper(.035), taper(.03)), H);
      for (let i = 0; i < 4; i++) add(J.braid, petal(.06, .12, .2), B, [.06 - i * .02, -.16 - i * .2, .2 + i * .035], 1, [.5, 0, i % 2 ? 1 : -1]);
      // defne dalı taç
      for (const s of [-1, 1]) for (let i = 0; i < 8; i++) { const q = s * (.16 + i * .2), p = surf(q, .72 - i * .045, 1.19), l = group(J.h, ...p.toArray()); l.rotation.set(0, q, 0); for (const k of [-1, 1]) add(l, petal(.075, .17, .2), i % 3 ? A : B, [0, 0, 0], 1, [.25, 0, s * -1.25 + k * .5 - .15]); if (i % 3 == 1) add(l, ball(.024), mat('#3a2148', { roughness: .2 }), [0, .03, .03]); }
      J.earring(petal(.04, .08, .1), G, -.24);
    },
  };

  function build(id, outfit = 0) {
    const c = CAST.find(x => x.id === id), J = base(c); DRESS[id](J, c, c.outfits[outfit]);
    J.root.traverse(o => { if (o.isMesh) { o.userData.id = id; if (o.material.metalness > .5) o.material.envMapIntensity = 1.5; } });
    let act = 'dur', since = 0, spin = 0, nextBlink = 1 + CAST.indexOf(c) * .7; const ph = CAST.indexOf(c) * 1.3, cur = {};
    const rest = { nar: [.42, .25], lodos: [.3, .5], sureyya: [.55, .35], cini: [.62, .9], defne: [.34, .3] }[id];
    return {
      root: J.root, def: c, play(a) { act = a; since = 0; },
      get action() { return act; },
      update(dt, t, calm = false) {
        since += dt; const w = calm ? 0 : 1, b = Math.sin(t * 1.7 + ph) * w, k = 1 - Math.exp(-dt * 9), W = t * 6.5;
        if (act === 'selam' && since > 3.4 || act === 'don' && since > 2.4) act = 'dur';
        const walk = act === 'yuru', wave = act === 'selam', turn = act === 'don', g = { lz: rest[0], rz: rest[0], lx: 0, rx: 0, le: rest[1], re: rest[1], rt: 0, hx: .015 * b, hz: .035 * Math.sin(t * .8 + ph) * w, hy: .1 * Math.sin(t * .45 + ph) * w, y: 0, leg: 0, sk: .012 * b };
        if (walk) { const s = Math.sin(W); g.lx = -s * .5; g.rx = s * .5; g.lz = g.rz = rest[0] * .75; g.le = g.re = .5; g.y = Math.abs(Math.cos(W)) * .035; g.leg = s; g.sk = .05 * Math.sin(W); }
        if (wave) { g.rz = id === 'nar' || id === 'cini' ? 1.45 : 1.75; g.re = .8 + .35 * Math.sin(since * 9); g.rt = 1; g.hz = -.1; g.hy = 0; }
        if (turn) { g.lz = g.rz = 1.15; g.le = g.re = .5; g.y = .05 * Math.sin(PI * clamp(since / 2.4)); spin = smooth(0, 2.4, since) * PI * 4; } else spin = 0;
        for (const q in g) cur[q] = cur[q] === undefined ? g[q] : lerp(cur[q], g[q], k);
        J.body.rotation.y = spin; J.body.position.y = cur.y; J.chest.scale.setScalar(1 + .004 * b); J.chest.rotation.z = cur.sk * .3;
        J.head.rotation.set(cur.hx, cur.hy, cur.hz);
        J.arms.forEach(a => { const L = a.s < 0, z = L ? cur.lz : cur.rz, e = L ? cur.le : cur.re, up = L ? 0 : cur.rt; a.sh.rotation.set((L ? cur.lx : cur.rx) - .12, 0, a.s * z); a.el.rotation.set(-e * (1 - up), 0, a.s * (up * e - (1 - up) * e * .55)); });
        J.legs.forEach(l => { const s = l.s * cur.leg, f = J.skirt && (id === 'lodos' || id === 'defne') ? .55 : .22; l.hip.rotation.x = s * f; l.knee.rotation.x = Math.max(0, s) * f * .9; });
        if (J.skirt) { J.skirt.rotation.z = cur.sk; const o = turn ? 1 + .13 * Math.sin(PI * clamp(since / 2.4)) : 1; J.skirt.scale.set(o, 1, o); }
        if (J.cape) J.cape.rotation.x = .02 * b + (turn ? .3 * Math.sin(PI * clamp(since / 2.4)) : walk ? .12 : 0);
        if (J.sway) J.sway.rotation.set(0, .12 * Math.sin(t * 2.3) * w, .1 * Math.sin(t * 3.1) * w);
        if (J.braid) J.braid.rotation.z = .03 * b + cur.sk;
        if (J.orbit) J.orbit.children.forEach(r => r.children.forEach(p => { if (p.userData.speed) p.rotation.z = t * p.userData.speed; }));
        nextBlink -= dt; if (nextBlink < -.13) nextBlink = 2 + Math.random() * 3.5; J.blink(!calm && nextBlink < 0);
      },
      dispose() { J.root.removeFromParent(); J.root.traverse(o => { if (o.isMesh) { o.geometry.dispose(); o.material.map?.dispose(); o.material.dispose(); } }); },
    };
  }
  window.MasalKadro = { CAST, build };
})();
