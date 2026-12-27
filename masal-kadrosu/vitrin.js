// Masal kadrosu vitrini: sahne, karakter yükleme, saç ve etek fiziği, kamera ve arayüz.
import * as T from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { upgrade, hueMatrix, clock } from './malzeme.js';

const KADRO = [
  { id: 'nar', ad: 'Nar', rol: 'Nar bahçesinin bekçisi', oyku: 'Etekleri açmış bir nar çiçeği gibidir. Bahçedeki her ağacın adını bilir, bir şey ters gidince ilk o duyar.', renk: ['#c41f3f', '#ff8a5c'], ton: [0, -48, 34] },
  { id: 'cini', ad: 'Çini', rol: 'Çini ustası', oyku: 'Fırçasıyla çizdiği laleler gece olunca kokar. Eteğinin desenini her baharda yeniden boyar.', renk: ['#1a4fb8', '#fdfaf3'], ton: [0, -72, 118] },
  { id: 'sureyya', ad: 'Süreyya', rol: 'Yıldız haritacısı', oyku: 'Eteğindeki takımyıldızları kendi keşfetti. Başındaki halkalar gezegenlerin yolunu gösterir.', renk: ['#232668', '#c58be0'], ton: [0, -58, 62] },
  { id: 'defne', ad: 'Defne', rol: 'Orman izcisi', oyku: 'Şalı her mevsim renk değiştirir. Kaybolanları yola çıkarır, karşılığında bir hikâye ister.', renk: ['#16774f', '#9fd6a8'], ton: [0, 62, 152] },
  { id: 'lodos', ad: 'Lodos', rol: 'Rüzgâr kaptanı', oyku: 'Uçan gemisini atkısının yönüne bakarak sürer. Haritaya pek güvenmez, buluta sorar.', renk: ['#ffa23c', '#c02a62'], ton: [0, -96, 150] },
];
const $ = i => document.getElementById(i), calm = matchMedia('(prefers-reduced-motion: reduce)').matches, small = Math.min(innerWidth, innerHeight) < 560;
const V = (x = 0, y = 0, z = 0) => new T.Vector3(x, y, z), lerp = T.MathUtils.lerp, clamp = T.MathUtils.clamp, damp = (a, b, k, dt) => a + (b - a) * (1 - Math.exp(-k * dt));
let seed = 7; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;

/* ---------- görüntüleyici ve ışık ---------- */
const stage = $('sahne'), R = new T.WebGLRenderer({ canvas: $('tuval'), antialias: true, powerPreference: 'high-performance' });
R.setPixelRatio(Math.min(devicePixelRatio, 2)); R.toneMapping = T.NeutralToneMapping; R.shadowMap.enabled = true; R.shadowMap.type = T.PCFShadowMap;
const S = new T.Scene(), cam = new T.PerspectiveCamera(24, 1, .1, 120);
{ // yansımalar için yumuşak kutulu stüdyo
  const e = new T.Scene(); e.background = new T.Color('#c3b0bd').multiplyScalar(.62);
  for (const [c, k, p, s] of [['#fff6ee', 9, [-4, 4, 6], [3.2, 3.2]], ['#ffdde6', 4, [6, 2, 4], [2, 4]], ['#d3e0ff', 5, [4, 5, -6], [4, 2]], ['#ffe9d0', 3, [-6, 1, -3], [2, 4]], ['#ffffff', 2.2, [0, 8, 0], [6, 6]], ['#f3cdd2', .9, [0, -6, 0], [10, 10]]]) {
    const m = new T.Mesh(new T.PlaneGeometry(...s), new T.MeshBasicMaterial({ color: new T.Color(c).multiplyScalar(k), side: T.DoubleSide })); m.position.set(...p); m.lookAt(0, 0, 0); e.add(m);
  }
  S.environment = new T.PMREMGenerator(R).fromScene(e, .02).texture;
}
const key = new T.DirectionalLight('#fff8f2', 1.8); key.castShadow = true; key.shadow.mapSize.setScalar(small ? 1024 : 2048); key.shadow.bias = -.0004; key.shadow.normalBias = .012; key.shadow.radius = small ? 3.5 : 7; key.shadow.intensity = .5; S.add(key, key.target);
const rim = new T.DirectionalLight('#ffd3e2', 1.6); rim.position.set(3, 3.2, -4); const fill = new T.DirectionalLight('#ffe9f0', .5); fill.position.set(4, 1, 4); S.add(rim, fill);

/* ---------- gökyüzü ---------- */
{
  const m = new T.ShaderMaterial({ side: T.BackSide, depthWrite: false, vertexShader: 'varying vec3 p;void main(){p=normalize(position);gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}',
    fragmentShader: `varying vec3 p;float h(vec2 q){return fract(sin(dot(q,vec2(41.3,289.1)))*45758.5);}
    float n(vec2 q){vec2 i=floor(q),f=fract(q);f=f*f*(3.-2.*f);return mix(mix(h(i),h(i+vec2(1,0)),f.x),mix(h(i+vec2(0,1)),h(i+vec2(1,1)),f.x),f.y);}
    float fb(vec2 q){float a=.5,s=0.;for(int i=0;i<5;i++){s+=a*n(q);q=q*2.03+17.;a*=.5;}return s;}
    void main(){float y=p.y;vec3 c=mix(vec3(1.,.83,.66),vec3(.98,.60,.66),smoothstep(-.04,.16,y));c=mix(c,vec3(.80,.52,.76),smoothstep(.12,.34,y));c=mix(c,vec3(.42,.42,.74),smoothstep(.30,.72,y));
    float a=atan(p.x,-p.z);vec2 q=vec2(a*3.2,y*9.);float d=fb(q+fb(q*.7)*1.1);float band=smoothstep(-.12,.02,y)*(1.-smoothstep(.05,.42,y));float cl=smoothstep(.44,.74,d+band*.16)*band;
    c=mix(c,mix(vec3(1.,.78,.74),vec3(1.,.95,.88),smoothstep(.45,.8,d)),cl*.9);float g=max(0.,dot(p,normalize(vec3(-.45,.12,-1.))));c+=vec3(1.,.72,.45)*(pow(g,18.)*.35+pow(g,260.)*.9);
    float low=1.-smoothstep(-.16,.01,y);c=mix(c,mix(vec3(1.,.90,.84),vec3(.97,.74,.76),fb(vec2(a*6.,y*16.))),low);
    vec2 sq=vec2(a*46.,y*52.),si=floor(sq);float r=h(si);float st=step(.965,r)*smoothstep(.12,.0,length(fract(sq)-.5))*smoothstep(.30,.62,y);c+=st*.9;gl_FragColor=vec4(pow(c,vec3(2.2)),1.);}` });
  const rt = new T.WebGLCubeRenderTarget(small ? 512 : 1024, { type: T.HalfFloatType, generateMipmaps: true, minFilter: T.LinearMipmapLinearFilter }), tmp = new T.Scene(); tmp.add(new T.Mesh(new T.SphereGeometry(10, 48, 32), m));
  const cc = new T.CubeCamera(.1, 50, rt), tm = R.toneMapping; R.toneMapping = T.NoToneMapping; cc.update(R, tmp); R.toneMapping = tm; S.background = rt.texture; S.backgroundIntensity = .92;
}

/* ---------- balo terası ---------- */
const canvasTex = (w, h, f) => { const c = document.createElement('canvas'); c.width = w; c.height = h; f(c.getContext('2d'), w, h); const t = new T.CanvasTexture(c); t.colorSpace = T.SRGBColorSpace; t.anisotropy = 8; return t; };
const marble = new T.MeshStandardMaterial({ color: '#fff1e8', roughness: .42 }), gold = new T.MeshStandardMaterial({ color: '#f0bf6a', roughness: .24, metalness: 1 });
{
  const floor = canvasTex(small ? 1024 : 2048, small ? 1024 : 2048, (g, W) => {
    g.fillStyle = '#ffeae1'; g.fillRect(0, 0, W, W); g.translate(W / 2, W / 2); const u = W / 2;
    const ring = (r, w, c) => { g.strokeStyle = c; g.lineWidth = w * u; g.beginPath(); g.arc(0, 0, r * u, 0, 7); g.stroke(); };
    ring(.93, .075, '#f5c3c4'); ring(.885, .008, '#e2b063'); ring(.975, .008, '#e2b063'); ring(.60, .006, '#e2b063');
    for (let i = 0; i < 16; i++) { g.save(); g.rotate(i * Math.PI / 8); g.fillStyle = i % 2 ? '#fbd8d3' : '#f7cbc9'; g.beginPath(); g.moveTo(0, 0); g.lineTo(.075 * u, -.30 * u); g.lineTo(0, -(i % 2 ? .50 : .845) * u); g.closePath(); g.fill(); g.fillStyle = i % 2 ? '#fff6ef' : '#fde3dc'; g.beginPath(); g.moveTo(0, 0); g.lineTo(-.075 * u, -.30 * u); g.lineTo(0, -(i % 2 ? .50 : .845) * u); g.closePath(); g.fill(); g.restore(); }
    ring(.17, .010, '#e2b063'); g.fillStyle = '#fff6ef'; g.beginPath(); g.arc(0, 0, .165 * u, 0, 7); g.fill();
    for (let i = 0; i < 48; i++) { g.save(); g.rotate(i * Math.PI / 24); g.fillStyle = '#e2b063'; g.beginPath(); g.ellipse(0, -.93 * u, .006 * u, .020 * u, 0, 0, 7); g.fill(); g.restore(); }
  });
  const top = new T.Mesh(new T.CircleGeometry(3.55, 96), new T.MeshStandardMaterial({ map: floor, roughness: .26, envMapIntensity: .9 })); top.rotation.x = -Math.PI / 2; top.receiveShadow = true; S.add(top);
  for (const [r, y, h] of [[3.62, -.09, .16], [4.05, -.25, .16], [4.5, -.41, .16], [6.6, -.57, .16]]) { const m = new T.Mesh(new T.CylinderGeometry(r, r, h, 96), marble); m.position.y = y; m.receiveShadow = true; S.add(m); const g = new T.Mesh(new T.TorusGeometry(r, .012, 6, 120), gold); g.rotation.x = Math.PI / 2; g.position.y = y + h / 2; S.add(g); }
  // yivli sütunlar ve kemerler
  const N = 8, RR = 5.7, colH = 2.35, at = i => { const a = Math.PI + (i - (N - 1) / 2) * .43; return V(Math.sin(a) * RR, -.49, Math.cos(a) * RR); }, geos = [], vines = [];
  const prof = [[.30, 0], [.30, .10], [.25, .14], [.27, .20], [.205, .28], [.185, .40], [.160, colH - .34], [.175, colH - .28], [.23, colH - .18], [.25, colH - .10], [.29, colH - .06], [.29, colH]].map(p => new T.Vector2(...p));
  for (let i = 0; i < N; i++) {
    const p = at(i), g = new T.LatheGeometry(prof, 48), q = g.attributes.position; for (let k = 0; k < q.count; k++) { const y = q.getY(k); if (y > .39 && y < colH - .33) { const a = Math.atan2(q.getX(k), q.getZ(k)), s = 1 - .05 * Math.abs(Math.sin(a * 8)); q.setX(k, q.getX(k) * s); q.setZ(k, q.getZ(k) * s); } }
    g.translate(p.x, p.y, p.z); g.computeVertexNormals(); geos.push(g);
    for (let k = 0; k < 20; k++) { const t = k / 20, a = t * 7 + i; vines.push([V(p.x + Math.sin(a) * .23, p.y + .35 + t * (colH - .5), p.z + Math.cos(a) * .23), .5 + .5 * rnd(), V(Math.sin(a), .2, Math.cos(a))]); }
    if (i < N - 1) {
      const b = at(i + 1), c = p.clone().add(b).multiplyScalar(.5), d = p.distanceTo(b), ang = Math.atan2(b.x - p.x, b.z - p.z);
      for (const [r, t, y] of [[d / 2 - .06, .115, colH], [d / 2 + .13, .055, colH + .02]]) { const g2 = new T.TorusGeometry(r, t, 12, 48, Math.PI); g2.rotateY(ang - Math.PI / 2); g2.translate(c.x, c.y + y, c.z); geos.push(g2); }
      for (let k = 0; k <= 30; k++) { const t = k / 30 * Math.PI, r = d / 2 + (rnd() - .5) * .22; const e = b.clone().sub(p).normalize(); vines.push([c.clone().addScaledVector(e, -Math.cos(t) * r).add(V(0, colH + Math.sin(t) * r, 0)).add(c.clone().setY(0).normalize().multiplyScalar(-.10 - .08 * rnd())), .7 + .6 * rnd(), c.clone().setY(0).normalize().negate().add(V((rnd() - .5) * .8, .3 + rnd() * .5, (rnd() - .5) * .8))]); }
    }
  }
  const arch = new T.Mesh(mergeGeometries(geos.map(g => { const h = g.index ? g.toNonIndexed() : g; h.deleteAttribute('uv'); return h; })), marble); arch.receiveShadow = true; S.add(arch);
  // güller ve yapraklar
  const petal = (r, h, a, tilt) => { const g = new T.SphereGeometry(r, 7, 5, 0, 2.3, .5, 1.35), m = new T.Matrix4().makeRotationY(a).multiply(new T.Matrix4().makeRotationX(tilt)); g.applyMatrix4(m); g.translate(0, h, 0); return g; };
  const rose = mergeGeometries([[.030, .030, 3, .15], [.050, .018, 4, .35], [.072, .0, 5, .62]].flatMap(([r, h, n, t], j) => Array.from({ length: n }, (_, i) => petal(r, h, i / n * 6.283 + j * .7, t))));
  const roses = new T.InstancedMesh(rose, new T.MeshStandardMaterial({ roughness: .6, side: T.DoubleSide }), vines.length), lg = new T.PlaneGeometry(.075, .15, 2, 3); { const p = lg.attributes.position; for (let i = 0; i < p.count; i++) { const t = p.getY(i) / .15 + .5; p.setX(i, p.getX(i) * Math.sin(Math.PI * Math.min(.97, t + .04))); p.setZ(i, -Math.abs(p.getX(i)) * .6); } lg.translate(0, .09, 0); lg.computeVertexNormals(); }
  const leaves = new T.InstancedMesh(lg, new T.MeshStandardMaterial({ color: '#5f9a6c', roughness: .7, side: T.DoubleSide }), vines.length * 3), d = new T.Object3D(), up = V(0, 1, 0), cols = ['#f9a7b8', '#fff0ee', '#ee6f91', '#fbc7bd'].map(c => new T.Color(c));
  vines.forEach(([p, k, n], i) => { d.position.copy(p); d.quaternion.setFromUnitVectors(up, n.normalize()); d.scale.setScalar(k * (i % 3 ? 1 : 1.35)); d.updateMatrix(); roses.setMatrixAt(i, d.matrix); roses.setColorAt(i, cols[(i * 7 + (i >> 2)) % 4]); for (let j = 0; j < 3; j++) { d.position.copy(p).addScaledVector(n, -.02); d.quaternion.setFromUnitVectors(up, V(n.x + rnd() * 2 - 1, n.y + rnd() * 1.6 - 1, n.z + rnd() * 2 - 1).normalize()); d.scale.setScalar(.8 + rnd() * .7); d.updateMatrix(); leaves.setMatrixAt(i * 3 + j, d.matrix); } });
  S.add(roses, leaves);
}

/* ---------- havada süzülen yapraklar ve ışık zerreleri ---------- */
const starMat = new T.ShaderMaterial({ transparent: true, depthWrite: false, blending: T.AdditiveBlending, uniforms: { t: clock, k: { value: 1 } },
  vertexShader: 'attribute vec3 ek;varying float a;uniform float t,k;void main(){vec4 m=modelViewMatrix*vec4(position,1.);a=pow(max(0.,sin(t*ek.y+ek.x)),6.);gl_Position=projectionMatrix*m;gl_PointSize=ek.z*k*(.35+.65*a)/-m.z;}',
  fragmentShader: 'varying float a;void main(){vec2 q=abs(gl_PointCoord-.5)*2.;float s=max(0.,1.-q.x*q.y*46.-length(q)*.75);s=max(s*s,exp(-dot(q,q)*22.));if(s*a<.01)discard;gl_FragColor=vec4(vec3(1.,.97,.92)*s*a,1.);\n#include <colorspace_fragment>\n}' });
const points = n => { const g = new T.BufferGeometry(), e = new Float32Array(n * 3); for (let i = 0; i < n; i++) e.set([rnd() * 6.3, 1.1 + rnd() * 1.5, .055 + rnd() * .07], i * 3); g.setAttribute('position', new T.BufferAttribute(new Float32Array(n * 3), 3)); g.setAttribute('ek', new T.BufferAttribute(e, 3)); const p = new T.Points(g, starMat); p.frustumCulled = false; return p; };
const dust = points(70); { const p = dust.geometry.attributes.position; for (let i = 0; i < p.count; i++) p.setXYZ(i, (rnd() - .5) * 8, rnd() * 3.6, -1 - rnd() * 3.4); S.add(dust); }
const petals = new T.InstancedMesh(new T.SphereGeometry(.028, 6, 5, 0, 2.6, .5, 1.5), new T.MeshStandardMaterial({ color: '#f7a9bb', roughness: .7, side: T.DoubleSide }), 46), pst = Array.from({ length: 46 }, () => [rnd() * 9 - 4.5, rnd() * 4, rnd() * 3 - 4.2, rnd() * 6, .10 + rnd() * .12]); petals.frustumCulled = false; S.add(petals);

/* ---------- yay kemikleri: saç, etek, pelerin, atkı ---------- */
// sertlik, sönüm, yerçekimi, dinlenme yönünden en çok sapma (radyan)
const YAY = { sac: [2.6, .34, .0, .85], etek: [3.4, .28, .0, .17], pelerin: [1.5, .22, .02, .34], atki: [1.1, .16, .0, .9] };
class Springs {
  constructor(root, list) {
    this.c = list.map(({ tur, kemik, uc }, n) => { const b = kemik.map(k => root.getObjectByName(k)); return { tur, n, b, q: new T.Quaternion(), j: b.map((o, i) => { const ax = i < b.length - 1 ? b[i + 1].position.clone() : V(...uc); return { o, ax, len: ax.length(), cur: null, pre: V(), q: new T.Quaternion() }; }) }; });
    this.p = V(); this.w = V(); this.r = V(); this.d = V(); this.iq = new T.Quaternion(); this.s = V();
  }
  reset() { for (const c of this.c) for (const j of c.j) j.cur = null; }
  update(dt, time) {
    const { p, r, d, iq, s, w } = this, h = 1 / 60, n = Math.min(4, Math.max(1, Math.round(dt / h)));
    for (const c of this.c) {
      const [stiff, drag, grav, most] = YAY[c.tur], par = c.b[0].parent; par.matrixWorld.decompose(p, c.q, s); const pq = c.q.clone(), wind = c.tur === 'atki' ? .9 : c.tur === 'sac' ? .16 : .10; p.copy(c.b[0].position).applyMatrix4(par.matrixWorld);
      for (let i = 0; i < c.j.length; i++) {
        const j = c.j[i]; r.copy(j.ax).applyQuaternion(pq); if (!j.cur) { j.cur = p.clone().add(r); j.pre.copy(j.cur); }
        w.set(Math.sin(time * 1.7 + c.n + i * .9) * .6 + .35, Math.sin(time * 2.3 + c.n * 1.7 + i * 1.3) * .5, Math.cos(time * 1.3 + c.n * .6) * .5).multiplyScalar(wind * h * .55);
        for (let k = 0; k < n; k++) { d.copy(j.cur).sub(j.pre).multiplyScalar(1 - drag); j.pre.copy(j.cur); j.cur.add(d).addScaledVector(r, stiff * h / j.len * .16 * 6).add(w); j.cur.y -= grav * h; j.cur.sub(p).setLength(j.len).add(p); }
        d.copy(j.cur).sub(p).normalize(); s.copy(r).normalize(); const an = s.angleTo(d); if (an > most) { d.lerp(s, 1 - Math.sin(most) / Math.sin(Math.min(an, 1.57))).normalize(); j.cur.copy(p).addScaledVector(d, j.len); } j.q.setFromUnitVectors(s, d); j.q.multiply(pq); iq.copy(pq).invert(); j.o.quaternion.copy(iq.multiply(j.q)); pq.copy(j.q); p.add(d.multiplyScalar(j.len));
      }
    }
  }
}

/* ---------- karakterler ---------- */
const gltf = new GLTFLoader(); gltf.register(p => { p.textureLoader = new T.TextureLoader(p.options.manager); return { name: 'resim' }; });
const pull = async (url, on) => { const r = await fetch(url); if (!r.ok) throw Error('Dosya bulunamadı: ' + url); const rd = r.body.getReader(), a = []; let n = 0; for (;;) { const { done, value } = await rd.read(); if (done) break; a.push(value); n += value.length; on?.(n); } const o = new Uint8Array(n); let k = 0; for (const c of a) { o.set(c, k); k += c.length; } return o.buffer; };
const SPR = /^(sac|etek|pelerin|atki)_/;
class Doll {
  constructor(g, def) {
    this.def = def; this.root = g.scene; const top = g.scene.children[0]; this.recolor = upgrade(this.root); this.bone = n => this.root.getObjectByName(n);
    this.mx = new T.AnimationMixer(this.root); this.act = {}; for (const c of g.animations) { c.tracks = c.tracks.filter(t => !SPR.test(t.name)); const a = this.act[c.name] = this.mx.clipAction(c); if (!/bekle|yuru/.test(c.name)) { a.setLoop(T.LoopOnce); a.clampWhenFinished = true; } }
    this.mx.addEventListener('finished', () => this.play('bekle')); this.now = 'bekle'; this.act.bekle.play(); this.act.bekle.time = rnd() * 6; this.sp = new Springs(this.root, top.userData.yay || []);
    this.head = this.bone('kafa'); this.hq = this.head.quaternion.clone(); this.eyes = ['goz_L', 'goz_R'].map(this.bone).filter(o => o?.isBone); this.lid = []; this.face = null; this.look = [0, 0]; this.hl = [0, 0]; this.nb = 1 + rnd() * 3; this.bl = 0; this.sm = 0;
    this.root.traverse(o => { if (o.isMesh && o.morphTargetInfluences) (/^(kirpik|kapak)/.test(o.name) ? this.lid : (this.face = o, [])).push(o); });
    const cloth = []; this.root.traverse(o => { if (o.isSkinnedMesh && o.material.userData?.sim) cloth.push(o); }); this.tw = points(def.lite ? 7 : 20); this.pick = Array.from({ length: this.tw.geometry.attributes.position.count }, () => { const m = cloth[Math.floor(rnd() * cloth.length)]; return [m, Math.floor(rnd() * m.geometry.attributes.position.count)]; });
  }
  play(n) { const a = this.act[n], b = this.act[this.now]; if (!a) return; if (n === this.now) { if (n !== 'bekle' && n !== 'yuru') a.reset().play(); return; } a.reset().setEffectiveWeight(1).play(); if (n === 'bekle') a.time = .01; b.crossFadeTo(a, calm ? 0 : .35, false); this.now = n; }
  update(dt, time, eye) {
    this.head.quaternion.copy(this.hq); this.mx.update(dt); this.hq.copy(this.head.quaternion);
    // bakış: önce gözler, sonra baş
    const v = this.head.parent.worldToLocal(eye.clone()).sub(this.head.position), yaw = Math.atan2(v.x, v.z), pit = Math.atan2(v.y - .10, Math.hypot(v.x, v.z)), on = Math.abs(yaw) < 1.5 && this.now !== 'reverans' ? 1 : 0;
    this.hl[0] = damp(this.hl[0], clamp(yaw, -.42, .42) * on * .75, 4, dt); this.hl[1] = damp(this.hl[1], clamp(pit, -.2, .2) * on * .7, 4, dt); this.head.quaternion.multiply(new T.Quaternion().setFromEuler(new T.Euler(-this.hl[1], this.hl[0], 0, 'YXZ')));
    this.look[0] = damp(this.look[0], clamp(yaw - this.hl[0], -.24, .24) * on, 9, dt); this.look[1] = damp(this.look[1], clamp(pit - this.hl[1], -.13, .13) * on, 9, dt); for (const e of this.eyes) e.rotation.set(-this.look[1], this.look[0], 0, 'YXZ');
    this.nb -= dt; if (this.nb < 0) { this.bl += dt / .17; if (this.bl >= 1) { this.bl = 0; this.nb = 1.8 + rnd() * 3.6; } } const b = Math.sin(Math.PI * this.bl); for (const m of this.lid) m.morphTargetInfluences[0] = b;
    this.sm = damp(this.sm, this.now === 'bekle' ? .12 : .75, 5, dt); if (this.face) this.face.morphTargetInfluences[0] = this.sm;
    this.root.updateMatrixWorld(true); if (dt > 0) this.sp.update(Math.min(dt, .05), time); this.root.updateMatrixWorld(true);
    const p = this.tw.geometry.attributes.position, q = V(); this.pick.forEach(([m, i], k) => { m.getVertexPosition(i, q); m.localToWorld(q); p.setXYZ(k, q.x, q.y, q.z); }); p.needsUpdate = true;
  }
}

/* ---------- yerleşim ve seçim ---------- */
let saved = {}; try { saved = JSON.parse(localStorage.getItem('masal-kadrosu')) || {}; } catch {}
const fit = saved.fit || {}, spots = KADRO.map(d => { const g = new T.Group(); S.add(g); const pick = new T.Mesh(new T.CylinderGeometry(.24, .55, 1.8, 12), new T.MeshBasicMaterial({ visible: false })); pick.position.y = .9; pick.userData.id = d.id; g.add(pick); if (!(fit[d.id] in d.ton)) fit[d.id] = 0; const kaide = new T.Mesh(new T.CylinderGeometry(.66, .72, 1, 64), marble); kaide.receiveShadow = true; const tr = new T.Mesh(new T.TorusGeometry(.66, .012, 6, 80), gold); tr.rotation.x = Math.PI / 2; tr.position.y = .5; kaide.add(tr); S.add(kaide); return { d, g, pick, kaide, y: 0, lite: null, full: null, busy: null }; });
let sel = null, near = false, tall = null, yaw = 0, pitch = .03, zoom = 1, first = true, dist = 9; const look = V(0, 1, 0), eye = V(), at = V(), P = new Map();
const cur = () => spots.find(s => s.d.id === sel), doll = s => s.full && sel === s.d.id ? s.full : s.lite;
const show = () => spots.forEach(s => { const solo = sel === s.d.id; s.g.visible = !sel || solo; s.kaide.visible = !sel && s.y > 0; const y = sel ? 0 : s.y; if (s.g.position.y !== y) { s.g.position.y = y; s.lite?.sp.reset(); } for (const k of ['lite', 'full']) if (s[k]) { const v = s[k] === doll(s); s[k].root.visible = v; s[k].tw.visible = v && s.g.visible; } });
const mount = (s, k, g) => { const o = s[k] = new Doll(g, { ...s.d, lite: k === 'lite' }); o.recolor(s.d.ton[fit[s.d.id]]); s.g.add(o.root); S.add(o.tw); s.g.updateMatrixWorld(true); show(); };
const load = async (s, k, on) => { const buf = await pull(`modeller/${s.d.id}${k === 'lite' ? '-hafif' : ''}.glb`, on); mount(s, k, await gltf.parseAsync(buf, '')); };
const want = s => { if (s.full || s.busy) return s.busy; $('durum').textContent = `${s.d.ad} ayrıntılı hâliyle geliyor…`; $('durum').hidden = false; return s.busy = load(s, 'full').then(() => { if (sel === s.d.id) { s.full.act.bekle.time = s.lite?.act.bekle.time || 0; s.full.play(s.lite?.now === 'yuru' ? 'yuru' : 'bekle'); } }).catch(e => console.error(e)).finally(() => { s.busy = null; if (!spots.some(q => q.busy)) $('durum').hidden = true; }); };
const layout = t => { tall = t; spots.forEach((s, i) => { const [x, z, y] = (t ? [[-1.12, -.70, .74], [-.66, .75, 0], [0, -1.05, .98], [.68, .75, 0], [1.02, -.70, .74]] : [[-2.32, .25, 0], [-1.22, -.55, 0], [0, .30, 0], [1.14, -.60, 0], [2.20, .25, 0]])[i]; s.y = y; s.g.position.set(x, sel ? 0 : y, z); s.g.rotation.y = -x * .10; s.lite?.sp.reset(); s.kaide.position.set(x, y / 2, z); s.kaide.scale.set(1, y || 1, 1); s.kaide.visible = !sel && y > 0; }); };
const swatch = (d, i) => d.renk.map(c => { const v = new T.Color(c), m = hueMatrix(d.ton[i]); v.applyMatrix3(m); return new T.Color(clamp(v.r, 0, 1), clamp(v.g, 0, 1), clamp(v.b, 0, 1)).getStyle(); });
const ui = () => {
  for (const b of $('kadro').children) b.setAttribute('aria-pressed', String((sel || '') === b.dataset.id)); const s = cur(); document.body.classList.toggle('solo', !!s);
  $('ad').textContent = s ? s.d.ad : 'Beş özgün prenses'; $('rol').textContent = s ? s.d.rol : 'Yakından görmek için birine dokun'; $('oyku').textContent = s ? s.d.oyku : 'Yüzleri, saçları, elbiseleri ve hikâyeleri bu masal dünyası için sıfırdan tasarlandı.';
  $('yakin').hidden = $('elbise').hidden = !s; $('yakin').textContent = near ? 'Boydan bak' : 'Yüze yaklaş'; $('yakin').setAttribute('aria-pressed', String(near));
  if (s) $('elbise').innerHTML = s.d.ton.map((_, i) => { const [a, b] = swatch(s.d, i); return `<button id="renk-${i}" data-renk="${i}" aria-label="${i + 1}. elbise rengi" aria-pressed="${fit[sel] === i}"><i style="background:linear-gradient(135deg,${a} 50%,${b} 50%)"></i></button>`; }).join('');
};
const pick = (id, hash = true) => { const old = sel; sel = KADRO.some(d => d.id === id) ? id : null; if (old !== sel) { near = false; yaw = 0; pitch = .03; zoom = 1; } show(); const s = cur(); if (s) { doll(s)?.sp.reset(); if (!calm && old !== sel) doll(s)?.play('selam'); want(s); } ui(); $('k-' + (sel || 'hepsi')).scrollIntoView({ block: 'nearest', inline: 'nearest' }); if (hash) try { history.replaceState(null, '', sel ? '#' + sel : location.pathname + location.search); } catch {} };

$('kadro').innerHTML = [{ id: '', ad: 'Hepsi' }, ...KADRO].map(d => `<button id="k-${d.id || 'hepsi'}" data-id="${d.id}" aria-pressed="false">${d.ad}</button>`).join('');
$('kadro').onclick = e => { const b = e.target.closest('button'); if (b) pick(b.dataset.id); };
$('araclar').onclick = e => {
  const b = e.target.closest('button'); if (!b) return; const s = cur();
  if (b.dataset.is) (s ? [s] : spots).forEach((q, i) => { const o = doll(q); if (o) setTimeout(() => o.play(b.dataset.is === 'yuru' && o.now === 'yuru' ? 'bekle' : b.dataset.is), s ? 0 : i * 90); });
  if (b.id === 'yakin') { near = !near; yaw = near ? .28 : 0; pitch = near ? .02 : .03; zoom = 1; ui(); }
  if (b.dataset.renk && s) { const i = +b.dataset.renk; fit[sel] = i; for (const k of ['lite', 'full']) s[k]?.recolor(s.d.ton[i]); if (!calm) doll(s)?.play('don'); try { localStorage.setItem('masal-kadrosu', JSON.stringify({ fit })); } catch {} ui(); $('renk-' + i).focus(); }
};
const cv = R.domElement, ray = new T.Raycaster(); let moved = 0, gap = 0;
cv.onpointerdown = e => { cv.setPointerCapture(e.pointerId); P.set(e.pointerId, [e.clientX, e.clientY]); if (P.size === 1) moved = 0; gap = 0; };
cv.onpointermove = e => { const p = P.get(e.pointerId); if (!p) return; const dx = e.clientX - p[0], dy = e.clientY - p[1]; P.set(e.pointerId, [e.clientX, e.clientY]); moved += Math.abs(dx) + Math.abs(dy); if (P.size > 1) { const [a, b] = [...P.values()], g = Math.hypot(a[0] - b[0], a[1] - b[1]); if (gap) zoom = clamp(zoom * gap / g, .45, 1.45); gap = g; return; } yaw -= dx * .008; if (!sel) yaw = clamp(yaw, -.6, .6); pitch = clamp(pitch + dy * .004, -.05, .55); };
cv.onpointerup = cv.onpointercancel = e => { P.delete(e.pointerId); if (moved > 8 || e.type !== 'pointerup') return; const r = cv.getBoundingClientRect(); ray.setFromCamera(new T.Vector2((e.clientX - r.left) / r.width * 2 - 1, 1 - (e.clientY - r.top) / r.height * 2), cam); const h = ray.intersectObjects(spots.filter(s => s.g.visible).map(s => s.pick), false)[0]; if (h) sel === h.object.userData.id ? doll(cur())?.play('selam') : pick(h.object.userData.id); };
cv.addEventListener('wheel', e => { e.preventDefault(); zoom = clamp(zoom * Math.exp(e.deltaY * .001), .45, 1.45); }, { passive: false });
addEventListener('keydown', e => { const d = { ArrowRight: 1, ArrowLeft: -1 }[e.key]; if (d) { const n = ['', ...KADRO.map(c => c.id)]; pick(n[(n.indexOf(sel || '') + d + n.length) % n.length]); } }); addEventListener('hashchange', () => pick(location.hash.slice(1), false));

/* ---------- döngü ---------- */
const size = () => { const w = stage.clientWidth, h = stage.clientHeight; if (!w || !h) return; R.setSize(w, h, false); cam.aspect = w / h; cam.updateProjectionMatrix(); starMat.uniforms.k.value = h * R.getPixelRatio() * 2.35; const t = w / h < 1.12; if (t !== tall) layout(t); }; const ro = new ResizeObserver(size); ro.observe(stage); size();
const ck = new T.Clock(), d0 = new T.Object3D(); let time = 0, slow = 0, frames = 0;
const frame = () => {
  const raw = ck.getDelta(), dt = Math.min(.1, raw); time += dt; if (!calm) clock.value = time; const s = cur(), h = Math.tan(cam.fov * Math.PI / 360), a = cam.aspect; let D;
  if (s) { at.copy(s.g.position).setY(near ? 1.535 : .93); D = near ? Math.max(.30 / h, .235 / h / a) : Math.max(1.08 / h, .74 / h / a); } else { at.set(0, tall ? 1.36 : .96, 0); D = tall ? Math.max(1.55 / h, 1.60 / h / a) + .3 : Math.max(1.22 / h, 3.02 / h / a) + .4; }
  D *= zoom; if (s && !near && zoom < 1) at.y += (1 - zoom) * .85; const k = first || calm ? 1 : 1 - Math.exp(-dt * 4.5); look.lerp(at, k); dist += (D - dist) * k; const y0 = yaw + (s ? s.g.rotation.y : 0);
  eye.set(Math.sin(y0) * Math.cos(pitch), Math.sin(pitch), Math.cos(y0) * Math.cos(pitch)).multiplyScalar(dist).add(look); eye.y = Math.max(.12, eye.y); first ? cam.position.copy(eye) : cam.position.lerp(eye, calm ? 1 : Math.min(1, k * 2.4)); cam.lookAt(look); first = false;
  const sp = s ? 1.25 : 3.1, c = s ? s.g.position : V(); key.target.position.set(c.x, .9, c.z); key.position.set(c.x - 2.6, 5.2, c.z + 5.4); const q = key.shadow.camera; if (q.right !== sp) { q.left = -sp; q.right = sp; q.top = s ? 1.15 : 2.6; q.bottom = s ? -1.15 : -1.9; q.near = 1; q.far = 14; q.updateProjectionMatrix(); }
  spots.forEach(z => { if (z.g.visible) doll(z)?.update(calm && doll(z).now === 'bekle' ? 0 : dt, time, cam.position); });
  if (!calm) { pst.forEach((p, i) => { p[1] -= dt * p[4]; if (p[1] < 0) p[1] = 4; d0.position.set(p[0] + Math.sin(time * .5 + p[3]) * .3, p[1], p[2]); d0.rotation.set(time * p[4] * 7 + p[3], time * .6 + i, p[3]); d0.updateMatrix(); petals.setMatrixAt(i, d0.matrix); }); petals.instanceMatrix.needsUpdate = true; }
  R.render(S, cam); if (++frames > 30 && frames < 400) { slow = slow * .95 + raw * .05; if (slow > .045 && R.getPixelRatio() > 1) { R.setPixelRatio(Math.max(1, R.getPixelRatio() - .5)); slow = 0; frames = 0; size(); } }
};
petals.visible = !calm; ui(); R.setAnimationLoop(frame);
window.masal = { pick, spots, frame, set(o) { ({ yaw = yaw, pitch = pitch, zoom = zoom, near = near } = o); ui(); }, get ready() { return spots.every(s => s.lite); }, get dolls() { return spots.map(doll); }, jump() { first = true; } };

/* ---------- yükleme ---------- */
const got = {}, bar = () => { const mb = Object.values(got).reduce((a, b) => a + b, 0) / 1e6; $('durum').textContent = `Kadro sahneye çıkıyor: ${spots.filter(s => s.lite).length}/5, ${mb.toFixed(1).replace('.', ',')} MB`; };
const start = location.hash.slice(1); if (KADRO.some(d => d.id === start)) pick(start, false);
const order = [2, 1, 3, 0, 4].map(i => spots[i]), q = order.slice(); let bad = 0; bar();
await Promise.all([0, 1, 2].map(async () => { for (let s; s = q.shift();) { try { await load(s, 'lite', n => { got[s.d.id] = n; bar(); }); if (!calm && !sel) s.lite.play('selam'); } catch (e) { bad++; console.error(e); } bar(); await new Promise(r => setTimeout(r, 30)); } }));
if (bad) $('durum').textContent = `${bad} karakter yüklenemedi. Sayfayı yenileyip yeniden dene.`; else if (!spots.some(z => z.busy)) $('durum').hidden = true;
