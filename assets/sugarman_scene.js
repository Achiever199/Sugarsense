/* Sugarman 3D scene - three.js r128, cel-shaded with ink outlines.
 * SugarmanScene.create(THREE, mood, aspect) -> { scene, camera, update(t, pointer, dt), poke(), setAspect(a) }
 * mood: 'idle' | 'safe' | 'alert'
 */
(function (root) {
  'use strict';

  var PAL = {
    suit: 0x2f5bff, suitDark: 0x2347d6, cape: 0xff4d5e, gold: 0xffc83d, sugar: 0xfffbf2,
    ink: 0x14213d, mask: 0x1b2a6b, boot: 0xff4d5e, glove: 0xffffff, blush: 0xff9db8
  };
  var MOODS = {
    idle:  { aura: 0x6fb8ff, auraOp: 0.10, shield: 0.12, bugR: 3.0, bugS: 0.75, sparks: 9,  sparkCols: [0x6fb8ff, 0xffffff, 0xffc83d] },
    safe:  { aura: 0x19c39a, auraOp: 0.11, shield: 0.14, bugR: 4.3, bugS: 0.30, sparks: 28, sparkCols: [0xffc83d, 0x19c39a, 0xffffff] },
    alert: { aura: 0xff9a3c, auraOp: 0.15, shield: 0.30, bugR: 2.35, bugS: 1.10, sparks: 10, sparkCols: [0xff9a3c, 0xffc83d] }
  };
  var BUG_COLORS = [0xff5fa2, 0xa66bff, 0xff9a3c, 0xff5fa2, 0xa66bff, 0xff9a3c, 0xff5fa2, 0xa66bff];

  function clamp(v, a, b) { return Math.max(a, Math.min(b, v)); }
  function lerp(a, b, t) { return a + (b - a) * t; }
  function damp(a, b, rate, dt) { return lerp(a, b, 1 - Math.exp(-rate * dt)); }
  function easeOutBack(x) { var c1 = 1.70158, c3 = c1 + 1; return 1 + c3 * Math.pow(x - 1, 3) + c1 * Math.pow(x - 1, 2); }

  function create(THREE, mood, aspect) {
    var M = MOODS[mood] || MOODS.idle;
    mood = MOODS[mood] ? mood : 'idle';

    var scene = new THREE.Scene();
    var camera = new THREE.PerspectiveCamera(38, aspect || 1.3, 0.1, 60);
    function setAspect(a) {
      camera.aspect = a;
      camera.position.set(0, 0.95, Math.max(6.4, 8.6 / a));
      camera.lookAt(0, 0.78, 0);
      camera.updateProjectionMatrix();
    }
    setAspect(aspect || 1.3);

    // ---- lights ----
    scene.add(new THREE.AmbientLight(0xffffff, 0.46));
    var key = new THREE.DirectionalLight(0xffffff, 0.62); key.position.set(3, 5, 6); scene.add(key);
    var rim = new THREE.DirectionalLight(M.aura, 0.35); rim.position.set(-4, 2, -4); scene.add(rim);

    // ---- materials ----
    var grad = new THREE.DataTexture(new Uint8Array([105, 180, 255]), 3, 1, THREE.LuminanceFormat);
    grad.minFilter = grad.magFilter = THREE.NearestFilter; grad.needsUpdate = true;
    function toon(color, side) { return new THREE.MeshToonMaterial({ color: color, gradientMap: grad, side: side || THREE.FrontSide }); }
    var inkMat = new THREE.MeshBasicMaterial({ color: PAL.ink, side: THREE.BackSide });
    function basic(color, opacity) { return new THREE.MeshBasicMaterial({ color: color, transparent: opacity < 1, opacity: opacity }); }

    // ---- helpers ----
    function roundedBox(w, h, d, r, seg) {
      var g = new THREE.BoxGeometry(w, h, d, seg, seg, seg);
      var pos = g.attributes.position, nor = g.attributes.normal;
      var hx = w / 2 - r, hy = h / 2 - r, hz = d / 2 - r;
      var v = new THREE.Vector3(), inner = new THREE.Vector3(), n = new THREE.Vector3();
      for (var i = 0; i < pos.count; i++) {
        v.fromBufferAttribute(pos, i);
        inner.set(clamp(v.x, -hx, hx), clamp(v.y, -hy, hy), clamp(v.z, -hz, hz));
        n.copy(v).sub(inner).normalize();
        pos.setXYZ(i, inner.x + n.x * r, inner.y + n.y * r, inner.z + n.z * r);
        nor.setXYZ(i, n.x, n.y, n.z);
      }
      return g;
    }
    function inked(mesh, hx, hy, hz, t) {
      var o = new THREE.Mesh(mesh.geometry, inkMat);
      o.scale.set(1 + t / hx, 1 + t / hy, 1 + t / hz);
      mesh.add(o);
      return mesh;
    }
    function mesh(geo, color) { return new THREE.Mesh(geo, toon(color)); }
    function put(m, x, y, z, parent) { m.position.set(x, y, z); (parent || null) && parent.add(m); return m; }

    // ---- hierarchy ----
    var rootG = new THREE.Group(); scene.add(rootG);
    var hero = new THREE.Group(); rootG.add(hero);

    // ground shadow
    var shadow = new THREE.Mesh(new THREE.CircleGeometry(0.85, 32), basic(PAL.ink, 0.18));
    shadow.rotation.x = -Math.PI / 2; shadow.position.set(0, -0.74, 0); rootG.add(shadow);

    // body
    var body = inked(mesh(roundedBox(0.92, 0.95, 0.62, 0.22, 12), PAL.suit), 0.46, 0.475, 0.31, 0.035);
    put(body, 0, 0.52, 0, hero);
    var disc = mesh(new THREE.CylinderGeometry(0.27, 0.27, 0.05, 32), PAL.gold);
    disc.rotation.x = Math.PI / 2; put(disc, 0, 0.62, 0.33, hero);
    var ring = new THREE.Mesh(new THREE.TorusGeometry(0.27, 0.02, 8, 40), new THREE.MeshBasicMaterial({ color: PAL.ink }));
    put(ring, 0, 0.62, 0.355, hero);
    var s = new THREE.Shape();
    s.moveTo(0.25, 0.25);
    s.bezierCurveTo(0.25, 0.25, 0.2, 0, 0, 0);
    s.bezierCurveTo(-0.3, 0, -0.3, 0.35, -0.3, 0.35);
    s.bezierCurveTo(-0.3, 0.55, -0.1, 0.77, 0.25, 0.95);
    s.bezierCurveTo(0.6, 0.77, 0.8, 0.55, 0.8, 0.35);
    s.bezierCurveTo(0.8, 0.35, 0.8, 0, 0.5, 0);
    s.bezierCurveTo(0.35, 0, 0.25, 0.25, 0.25, 0.25);
    var hg = new THREE.ExtrudeGeometry(s, { depth: 0.12, bevelEnabled: true, bevelThickness: 0.03, bevelSize: 0.03, bevelSegments: 2, curveSegments: 12 });
    hg.center(); hg.rotateZ(Math.PI); hg.scale(0.26, 0.26, 0.5);
    var heart = mesh(hg, PAL.cape); put(heart, 0, 0.62, 0.38, hero);
    var belt = mesh(roundedBox(0.97, 0.13, 0.66, 0.05, 4), PAL.gold); put(belt, 0, 0.1, 0, hero);
    var buckle = mesh(new THREE.BoxGeometry(0.18, 0.1, 0.04), PAL.ink); put(buckle, 0, 0.1, 0.34, hero);

    // legs + boots
    [-1, 1].forEach(function (sx) {
      put(mesh(new THREE.CylinderGeometry(0.15, 0.15, 0.4, 16), PAL.suitDark), sx * 0.22, -0.22, 0, hero);
      var boot = inked(mesh(roundedBox(0.4, 0.28, 0.56, 0.12, 8), PAL.boot), 0.2, 0.14, 0.28, 0.03);
      put(boot, sx * 0.22, -0.5, 0.08, hero);
    });

    // arms (pivot at shoulder; rotation.z poses them)
    var arms = {};
    [-1, 1].forEach(function (sx) {
      var g = new THREE.Group(); g.position.set(sx * 0.6, 0.84, 0); hero.add(g);
      g.add(mesh(new THREE.SphereGeometry(0.15, 16, 12), PAL.suit));
      put(inked(mesh(new THREE.CylinderGeometry(0.14, 0.14, 0.52, 16), PAL.suit), 0.14, 0.26, 0.14, 0.03), 0, -0.27, 0, g);
      put(mesh(new THREE.CylinderGeometry(0.155, 0.155, 0.1, 16), PAL.gold), 0, -0.5, 0, g);
      put(inked(mesh(new THREE.SphereGeometry(0.17, 16, 12), PAL.glove), 0.17, 0.17, 0.17, 0.03), 0, -0.64, 0, g);
      arms[sx] = g;
    });

    // cape
    var capePivot = new THREE.Group(); capePivot.position.set(0, 0.98, -0.33); hero.add(capePivot);
    var capeGeo = new THREE.PlaneGeometry(1.5, 1.8, 10, 16); capeGeo.translate(0, -0.9, 0);
    var capeOrig = capeGeo.attributes.position.array.slice();
    (function widen() {
      var p = capeGeo.attributes.position;
      for (var i = 0; i < p.count; i++) { var f = 0.55 + 0.55 * clamp(-p.getY(i) / 1.8, 0, 1); p.setX(i, p.getX(i) * f); }
      capeOrig = p.array.slice();
    })();
    var cape = new THREE.Mesh(capeGeo, toon(PAL.cape, THREE.DoubleSide)); capePivot.add(cape);
    [-1, 1].forEach(function (sx) { put(mesh(new THREE.SphereGeometry(0.075, 10, 8), PAL.gold), sx * 0.3, 0, 0.04, capePivot); });

    // head
    var head = new THREE.Group(); head.position.set(0, 1.5, 0); hero.add(head);
    head.add(inked(mesh(roundedBox(1.15, 1.15, 1.15, 0.3, 16), PAL.sugar), 0.575, 0.575, 0.575, 0.035));
    var maskM = mesh(roundedBox(1.0, 0.36, 0.16, 0.07, 8), PAL.mask); put(maskM, 0, 0.05, 0.53, head);
    var eyes = [], brows = [];
    [-1, 1].forEach(function (sx) {
      var eg = new THREE.Group(); eg.position.set(sx * 0.25, 0.05, 0.645); head.add(eg);
      var white = new THREE.Mesh(new THREE.SphereGeometry(0.14, 16, 12), new THREE.MeshBasicMaterial({ color: 0xffffff }));
      white.scale.set(1, 1.2, 0.45); eg.add(white);
      var pupil = new THREE.Mesh(new THREE.SphereGeometry(0.075, 12, 10), new THREE.MeshBasicMaterial({ color: PAL.ink }));
      pupil.scale.set(1, 1.1, 0.5); pupil.position.set(0, -0.01, 0.04); eg.add(pupil);
      var shine = new THREE.Mesh(new THREE.SphereGeometry(0.03, 8, 6), new THREE.MeshBasicMaterial({ color: 0xffffff }));
      shine.position.set(0.03, 0.04, 0.075); eg.add(shine);
      eyes.push({ g: eg, pupil: pupil });
      var brow = mesh(roundedBox(0.26, 0.06, 0.06, 0.025, 4), PAL.ink); put(brow, sx * 0.25, 0.34, 0.59, head);
      brow.userData.sx = sx; brows.push(brow);
      var blush = new THREE.Mesh(new THREE.CircleGeometry(0.09, 20), basic(PAL.blush, 0.65));
      blush.position.set(sx * 0.4, -0.16, 0.578); head.add(blush);
    });
    var mouthSmile = new THREE.Mesh(new THREE.TorusGeometry(0.14, 0.03, 8, 24, Math.PI), new THREE.MeshBasicMaterial({ color: PAL.ink }));
    mouthSmile.rotation.z = Math.PI; mouthSmile.position.set(0, -0.14, 0.585); head.add(mouthSmile);
    var mouthOpen = new THREE.Group(); mouthOpen.position.set(0, -0.1, 0.585); head.add(mouthOpen);
    mouthOpen.add(new THREE.Mesh(new THREE.CircleGeometry(0.17, 24, Math.PI, Math.PI), new THREE.MeshBasicMaterial({ color: 0x8a1c3b })));
    var tongue = new THREE.Mesh(new THREE.CircleGeometry(0.08, 16), new THREE.MeshBasicMaterial({ color: 0xff7a9c }));
    tongue.position.set(0, -0.12, 0.002); mouthOpen.add(tongue);
    var mouthFlat = mesh(roundedBox(0.24, 0.05, 0.04, 0.02, 3), PAL.ink); put(mouthFlat, 0, -0.2, 0.585, head); mouthFlat.rotation.z = 0.1;
    mouthSmile.visible = mood === 'idle'; mouthOpen.visible = mood === 'safe'; mouthFlat.visible = mood === 'alert';

    // aura + shield
    var aura = new THREE.Mesh(new THREE.SphereGeometry(1.9, 32, 24), new THREE.MeshBasicMaterial({ color: M.aura, transparent: true, opacity: M.auraOp, depthWrite: false }));
    aura.position.set(0, 0.75, 0); rootG.add(aura);
    var shieldMat = new THREE.MeshBasicMaterial({ color: M.aura, wireframe: true, transparent: true, opacity: M.shield, depthWrite: false });
    var shield = new THREE.Mesh(new THREE.IcosahedronGeometry(2.0, 1), shieldMat); shield.position.set(0, 0.75, 0); rootG.add(shield);

    // sparkles
    var sparks = [];
    var sparkGeo = new THREE.OctahedronGeometry(0.06, 0);
    for (var si = 0; si < 28; si++) {
      var sm = new THREE.Mesh(sparkGeo, new THREE.MeshBasicMaterial({ color: M.sparkCols[si % M.sparkCols.length] }));
      sm.visible = si < M.sparks;
      sm.userData = { phase: Math.random(), rad: 1.25 + Math.random() * 0.75, ang: Math.random() * 6.28, spd: 0.15 + Math.random() * 0.2 };
      rootG.add(sm); sparks.push(sm);
    }

    // sugar bugs (angry candy cubes)
    var bugs = [];
    for (var bi = 0; bi < 8; bi++) {
      var bg = new THREE.Group();
      var bb = inked(mesh(roundedBox(0.34, 0.34, 0.34, 0.1, 6), BUG_COLORS[bi]), 0.17, 0.17, 0.17, 0.03);
      bg.add(bb);
      [-1, 1].forEach(function (sx) {
        var w = new THREE.Mesh(new THREE.SphereGeometry(0.06, 10, 8), new THREE.MeshBasicMaterial({ color: 0xffffff })); w.position.set(sx * 0.08, 0.03, 0.165); bg.add(w);
        var p = new THREE.Mesh(new THREE.SphereGeometry(0.03, 8, 6), new THREE.MeshBasicMaterial({ color: PAL.ink })); p.position.set(sx * 0.08, 0.025, 0.215); bg.add(p);
        var br = new THREE.Mesh(new THREE.BoxGeometry(0.1, 0.025, 0.02), new THREE.MeshBasicMaterial({ color: PAL.ink }));
        br.position.set(sx * 0.08, 0.105, 0.17); br.rotation.z = sx * 0.45; bg.add(br);
      });
      var fang = new THREE.Mesh(new THREE.BoxGeometry(0.13, 0.03, 0.02), new THREE.MeshBasicMaterial({ color: PAL.ink })); fang.position.set(0, -0.08, 0.17); bg.add(fang);
      bg.userData = { a0: bi / 8 * Math.PI * 2, spd: (0.32 + (bi % 3) * 0.07) * (bi % 2 ? 1 : -1), r: M.bugR * 1.15, s: M.bugS * 0.2 };
      rootG.add(bg); bugs.push(bg);
    }

    // ---- state ----
    var pokeT = 99, pulse = 0, lastBeat = -1, blinkAt = 2.2, ptrX = 0, ptrY = 0;

    function poke() { pokeT = 0; }

    function update(t, ptr, dt) {
      dt = dt || 0.016; ptr = ptr || { x: 0, y: 0 };
      pokeT += dt;
      ptrX = damp(ptrX, ptr.x, 6, dt); ptrY = damp(ptrY, ptr.y, 6, dt);

      // one-time arrival
      rootG.scale.setScalar(Math.max(easeOutBack(clamp(t / 0.9, 0, 1)), 0.001));

      // base float + hop
      var hop = mood === 'safe' ? Math.abs(Math.sin(t * 4)) * 0.12 : 0;
      var pokeHop = pokeT < 0.6 ? Math.sin(pokeT / 0.6 * Math.PI) * 0.55 : 0;
      var floatY = Math.sin(t * 1.8) * 0.07 + hop + pokeHop;
      hero.position.y = floatY;
      shadow.scale.setScalar(1 - clamp(floatY, 0, 0.7) * 0.35);
      rootG.rotation.y = damp(rootG.rotation.y, ptrX * 0.5 + Math.sin(t * 0.5) * 0.12, 5, dt);
      head.rotation.y = ptrX * 0.25; head.rotation.x = -ptrY * 0.15 + Math.sin(t * 1.3) * 0.02;
      head.rotation.z = Math.sin(t * 1.1) * 0.03;
      hero.rotation.x = mood === 'alert' ? 0.08 : 0;

      // pupils follow pointer
      eyes.forEach(function (e) { e.pupil.position.x = ptrX * 0.04; e.pupil.position.y = -0.01 + ptrY * 0.03; });
      // blink
      if (t > blinkAt) { var k = (t - blinkAt) / 0.14; var sy = k < 1 ? 1 - Math.sin(k * Math.PI) * 0.9 : 1; eyes.forEach(function (e) { e.g.scale.y = sy; }); if (k >= 1) blinkAt = t + 2 + Math.random() * 2.5; }

      // brows per mood
      brows.forEach(function (b) {
        var sx = b.userData.sx;
        if (mood === 'alert') { b.rotation.z = sx * 0.32; b.position.y = 0.33; }
        else if (mood === 'safe') { b.rotation.z = -sx * 0.14; b.position.y = 0.4; }
        else { b.rotation.z = -sx * 0.05; b.position.y = 0.36; }
      });

      // arm poses
      var L = arms[-1], R = arms[1], sw = Math.sin(t * 6);
      if (mood === 'safe') {
        L.rotation.z = -(Math.PI - 0.55 + Math.sin(t * 8) * 0.15); R.rotation.z = Math.PI - 0.55 + Math.sin(t * 8 + 1) * 0.15;
      } else if (mood === 'alert') {
        R.rotation.z = Math.PI - 0.95 + Math.sin(t * 2.4) * 0.05; L.rotation.z = -0.38 + Math.sin(t * 2) * 0.03;
      } else {
        R.rotation.z = Math.PI - 0.7 + sw * 0.25; L.rotation.z = -0.28 + Math.sin(t * 1.6) * 0.03;
      }
      if (pokeT < 0.6) { L.rotation.z = -(Math.PI - 0.5); R.rotation.z = Math.PI - 0.5; }

      // cape
      capePivot.rotation.x = 0.2 + Math.sin(t * 1.8) * 0.05 + (mood === 'alert' ? 0.1 : 0);
      var flap = mood === 'alert' ? 4.5 : 3, amp = mood === 'alert' ? 0.2 : 0.13;
      var p = capeGeo.attributes.position;
      for (var i = 0; i < p.count; i++) {
        var ox = capeOrig[i * 3], oy = capeOrig[i * 3 + 1], a = clamp(-oy / 1.8, 0, 1);
        p.setXYZ(i, ox + a * Math.sin(t * 2 + oy * 2) * 0.06, oy, a * (0.18 + amp * Math.sin(oy * 3.2 + t * flap)));
      }
      p.needsUpdate = true; capeGeo.computeVertexNormals();

      // shield + aura
      var beat = Math.floor(t * 0.5);
      if (mood === 'alert' && beat !== lastBeat) { lastBeat = beat; pulse = 1; }
      pulse = Math.max(0, pulse - dt * 2.2);
      shield.rotation.y = t * 0.25; shield.rotation.x = Math.sin(t * 0.4) * 0.2;
      shieldMat.opacity = M.shield + pulse * 0.35;
      aura.material.opacity = M.auraOp + pulse * 0.08 + Math.sin(t * 2) * 0.012;
      aura.scale.setScalar(1 + pulse * 0.04);

      // sparkles
      sparks.forEach(function (sp, idx) {
        if (!sp.visible) return;
        var u = sp.userData, k2 = (t * u.spd + u.phase) % 1;
        var ang = u.ang + t * 0.6;
        sp.position.set(Math.cos(ang) * u.rad, -0.4 + k2 * 3.2, Math.sin(ang) * u.rad * 0.6);
        sp.rotation.y = t * 3 + idx; sp.rotation.x = t * 2;
        sp.scale.setScalar(Math.sin(k2 * Math.PI) * (mood === 'safe' ? 1.4 : 1));
      });

      // sugar bugs
      var lunge = Math.floor(t * 0.5) % bugs.length;
      bugs.forEach(function (g, i) {
        var u = g.userData, a = u.a0 + t * u.spd;
        var tr = M.bugR * (0.88 + 0.12 * Math.sin(t * 0.9 + i));
        if (mood === 'alert' && i === lunge) tr -= pulse * 0.45;
        u.r = damp(u.r, tr, 2.2, dt); u.s = damp(u.s, M.bugS, 2.2, dt);
        g.position.set(Math.cos(a) * u.r * 1.0, 0.75 + Math.sin(a * 1.3 + i * 2) * 0.9 + Math.sin(t * 2 + i) * 0.08, Math.sin(a) * u.r * 0.5);
        g.scale.setScalar(u.s);
        g.lookAt(camera.position);
        g.rotation.z += Math.sin(t * 3 + i) * 0.15;
      });
    }

    return { scene: scene, camera: camera, update: update, poke: poke, setAspect: setAspect };
  }

  root.SugarmanScene = { create: create };
})(typeof self !== 'undefined' ? self : globalThis);
