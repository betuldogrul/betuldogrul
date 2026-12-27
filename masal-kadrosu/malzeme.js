// Karakter malzemeleri: GLB içindeki adlara bakıp ten, saç, kumaş ve simi tarayıcıda zenginleştirir.
import * as T from 'three';

// Ten: ışık yüzeyin içine biraz sızar, gölge geçişi sıcak ve yumuşak olur
function skin(m) {
  m.onBeforeCompile = s => {
    s.fragmentShader = s.fragmentShader.replace('#include <lights_physical_pars_fragment>', T.ShaderChunk.lights_physical_pars_fragment
      .replace('vec3 irradiance = dotNL * directLight.color;', 'vec3 irradiance = dotNL * directLight.color;\n\tvec3 wr = vec3( .30, .17, .13 ); vec3 soft = saturate( ( vec3( dot( geometryNormal, directLight.direction ) ) + wr ) / ( 1. + wr ) );')
      .replace('reflectedLight.directDiffuse += irradiance * BRDF_Lambert( material.diffuseColor );', 'reflectedLight.directDiffuse += soft * directLight.color * BRDF_Lambert( material.diffuseColor );'));
  };
  m.customProgramCacheKey = () => 'ten';
}

// Sim: her zerre kendi açısıyla parlar, karakter döndükçe göz kırpar
const glitterGLSL = `
float gh( vec3 p ) { p = fract( p * vec3( .1031, .1030, .0973 ) ); p += dot( p, p.yxz + 33.33 ); return fract( ( p.x + p.y ) * p.z ); }
vec3 glitter( vec3 q, vec3 V ) {
  vec3 c = floor( q ), f = fract( q ) - .5; float a = gh( c + 1.7 ), b = gh( c.yzx + 9.2 ), e = gh( c.zxy + 4.4 );
  vec3 o = ( vec3( a, b, e ) - .5 ) * .5; float r = .20 + .16 * b, px = length( fwidth( q ) );
  float disc = smoothstep( r + px * .35, r - px * .35, length( f - o ) );
  float ang = dot( normalize( vec3( a, b, e ) - .5 ), V ) * 30. + uTime * ( .5 + a ) + e * 40.;
  disc *= step( .52, gh( c.yxz + 21.3 ) );
  return vec3( disc * ( .10 + 3.4 * pow( .5 + .5 * sin( ang ), 14. ) ) * mix( 1., .35, smoothstep( .8, 2.2, px ) ) );
}`;
export const clock = { value: 0 };
const HUE = `diffuseColor.rgb = mix( max( vec3( 0. ), uHue * diffuseColor.rgb ), diffuseColor.rgb, smoothstep( .3, .7, metalnessFactor ) );`;
export function hueMatrix(deg) {                       // parlaklığı koruyan ton çevirme (doğrusal RGB)
  const a = deg * Math.PI / 180, c = Math.cos(a), s = Math.sin(a), r = .2126, g = .7152, b = .0722;
  return new T.Matrix3().set(r + c * (1 - r) - s * r, g - c * g - s * g, b - c * b + s * (1 - b), r - c * r + s * .143, g + c * (1 - g) + s * .14, b - c * b - s * .283, r - c * r - s * (1 - r), g - c * g + s * g, b + c * (1 - b) + s * b);
}
function sparkle(m, o, hue) {
  // sim: güç, simSik: santimetrede zerre, simY: [alt, üst] yükseklik (m), simAlt / simUst: o yüksekliklerdeki oran
  const [y0, y1] = o.simY || [0, 1.2], on = !!o.sim;
  m.onBeforeCompile = s => {
    s.uniforms.uHue = { value: hue };
    s.fragmentShader = s.fragmentShader.replace('#include <common>', '#include <common>\nuniform mat3 uHue;').replace('#include <metalnessmap_fragment>', '#include <metalnessmap_fragment>\n' + HUE);
    if (!on) return;
    Object.assign(s.uniforms, { uTime: clock, uG: { value: new T.Vector4(o.sim, (o.simSik ?? 2.4) * 100, o.simAlt ?? 1, o.simUst ?? 1) }, uGY: { value: new T.Vector2(y0, y1) }, uGC: { value: new T.Color(o.simRenk || '#ffffff') } });
    s.vertexShader = s.vertexShader.replace('#include <common>', '#include <common>\nvarying vec3 vBind;').replace('#include <begin_vertex>', '#include <begin_vertex>\nvBind = position * 2.;');
    s.fragmentShader = s.fragmentShader.replace('#include <common>', '#include <common>\nvarying vec3 vBind; uniform float uTime; uniform vec4 uG; uniform vec2 uGY; uniform vec3 uGC;' + glitterGLSL)
      .replace('#include <opaque_fragment>', `
      float gm = uG.x * mix( uG.z, uG.w, smoothstep( uGY.x, uGY.y, vBind.y ) ); vec3 gV = normalize( vViewPosition );
      outgoingLight += ( glitter( vBind * uG.y, gV ) + .6 * glitter( vBind.zxy * uG.y * 1.9 + 7.3, gV ) ) * gm * uGC;
      #include <opaque_fragment>`);
  };
  m.customProgramCacheKey = () => on ? 'sim' : 'kumas';
}

// Saç: tutam boyunca uzanan parlaklık bantları
function hair(m, o) {
  const tip = new T.Color(o.isik || '#ffffff'), k = o.parlak ?? 1;
  m.onBeforeCompile = s => {
    s.uniforms.uTip = { value: tip };
    s.vertexShader = s.vertexShader.replace('#include <common>', '#include <common>\nattribute vec3 _yon; varying vec3 vYon;')
      .replace('#include <skinnormal_vertex>', '#include <skinnormal_vertex>\nvec3 yo = _yon;\n#ifdef USE_SKINNING\nyo = vec4( skinMatrix * vec4( yo, 0. ) ).xyz;\n#endif\nvYon = normalize( normalMatrix * yo );');
    s.fragmentShader = s.fragmentShader.replace('#include <common>', '#include <common>\nvarying vec3 vYon; uniform vec3 uTip;')
      .replace('#include <lights_physical_pars_fragment>', T.ShaderChunk.lights_physical_pars_fragment.replace('reflectedLight.directDiffuse += irradiance * BRDF_Lambert( material.diffuseColor );', `
        vec3 hT = normalize( vYon ); vec3 hH = normalize( directLight.direction + geometryViewDir );
        float jit = ( fract( sin( floor( vMapUv.x * 40. ) * 91.7 ) * 437.5 ) - .5 ) * .10;
        vec3 t1 = normalize( hT + geometryNormal * ( .07 + jit ) ), t2 = normalize( hT + geometryNormal * ( -.16 + jit * 1.6 ) );
        float s1 = pow( sqrt( max( 0., 1. - pow2( dot( t1, hH ) ) ) ), 150. ), s2 = pow( sqrt( max( 0., 1. - pow2( dot( t2, hH ) ) ) ), 34. );
        float wrp = saturate( dot( geometryNormal, directLight.direction ) * .72 + .28 );
        reflectedLight.directSpecular += directLight.color * wrp * ( s1 * mix( vec3( 1. ), uTip, .55 ) * .20 + s2 * uTip * material.diffuseColor * 1.5 ) * ${k.toFixed(2)};
        reflectedLight.directDiffuse += wrp * directLight.color * BRDF_Lambert( material.diffuseColor );`));
  };
  m.customProgramCacheKey = () => 'sac' + JSON.stringify(o);
}

// ten, saç, göz ve metal dışındaki her şey kumaş sayılır ve rengi değişebilir
const FIXED = /^(ten|sac|goz|kirpik|kapak|pinar|isik|oje|altin|gumus|inci|cizme|deri)/;
export function upgrade(root) {
  const seen = new Set(), hue = new T.Matrix3(), sheens = [];
  root.traverse(o => {
    if (!o.isMesh) return; o.castShadow = o.receiveShadow = true; o.frustumCulled = false;
    if (o.geometry.attributes._yon === undefined && /^sac/.test(o.material.name)) return;
    const m = o.material; if (seen.has(m)) return; seen.add(m); const n = m.name, u = m.userData || {};
    if (m.map) m.map.anisotropy = 8;
    if (/^ten/.test(n)) skin(m); else if (/^sac/.test(n)) hair(m, u); else if (u.sim || !FIXED.test(n)) { sparkle(m, u, FIXED.test(n) ? new T.Matrix3() : hue); if (m.sheen && !FIXED.test(n)) sheens.push([m, m.sheenColor.clone()]); }
    if (u.golge === 0) o.castShadow = false;
    if (/^(goz|kirpik)/.test(n)) o.castShadow = false;
    if (u.env) m.envMapIntensity = u.env;
  });
  return deg => { hue.copy(hueMatrix(deg)); for (const [m, c] of sheens) { m.sheenColor.copy(c).applyMatrix3(hue); for (const k of 'rgb') m.sheenColor[k] = Math.max(0, m.sheenColor[k]); } };
}
