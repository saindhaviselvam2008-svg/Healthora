"""3D-anchored anatomical labels shared by every Healthora organ viewer.

The labels are NOT screen decorations. Each label is bound to a real point of the loaded anatomy:

  * the anchor is resolved ONCE from the geometry inside organs.glb (e.g. "the vertex of the
    pancreas mesh that lies 15 % along its long axis, on the front surface"), and stored as
    (mesh, local vertex position, local surface normal);
  * on EVERY frame the anchor is transformed with that mesh's current world matrix and projected
    with the current camera, so it follows dragging, rotation, zoom, and the heartbeat swell;
  * a label is faded when its anchor is on the far side of the organ (surface normal facing away,
    or another mesh between the camera and the anchor), so a line never points through an organ to
    a structure that is not visible. Anchors inside an organ (valves, duct) are always shown.

The overlay is pointer-events:none, so dragging, scrolling and pinching still reach the 3D canvas.

ANNOTATION_JS is inserted into the viewer's existing <script type="module">, where `THREE` is
already imported. Anchor definitions (ANCHORS_*) are plain data passed in through CONFIG.

Patient axes in the BodyParts3D frame (verified from the mesh positions):
    +x = patient's LEFT (appears on the viewer's right in the default front view)
    +y = superior (up)      +z = anterior (towards the default camera)
"""

from __future__ import annotations

ANNOTATION_CSS = """
#ann{position:absolute; inset:0; pointer-events:none; overflow:hidden;}
#ann svg{position:absolute; inset:0; width:100%; height:100%; overflow:visible;}
#ann .ln{fill:none; stroke:#7C6CF0; stroke-width:1; stroke-linecap:round; stroke-linejoin:round; opacity:.8;}
#ann .dot{fill:#8B5CF6; stroke:#FFFFFF; stroke-width:1.6;}
#ann .halo{fill:none; stroke:#8B5CF6; stroke-width:1; opacity:.28;}
#ann .g{transition:opacity .22s ease;}
#ann .al{position:absolute; left:0; top:0; white-space:nowrap; padding:3px 11px; border-radius:99px;
  font:600 12.5px/1.35 "Segoe UI",system-ui,sans-serif; letter-spacing:.005em; color:#344563;
  background:rgba(255,255,255,.9); border:1px solid #D4D9FA; box-shadow:0 1px 4px rgba(88,96,170,.14);
  transition:opacity .22s ease; will-change:transform;}
"""

# --------------------------------------------------------------------------------------
# Plain JavaScript (module scope, `THREE` available). Public entry: setupAnnotations(opts).
# --------------------------------------------------------------------------------------
ANNOTATION_JS = r"""
// ============================ 3D-anchored annotations ============================
const AN_SVG = "http://www.w3.org/2000/svg";

function anResolve(spec, root) {
  const rx = new RegExp(spec.mesh, "i");
  const meshes = [];
  // three.js turns spaces in glTF node names into underscores ("Wall of ventricle" -> "Wall_of_ventricle")
  root.traverse((n) => { if (n.isMesh && !n.userData.isHalo && rx.test(n.name.replace(/_/g, " "))) meshes.push(n); });
  if (!meshes.length) { console.warn("annotation: no mesh for", spec.label, spec.mesh); return null; }

  const pts = [];
  const tmp = new THREE.Vector3();
  meshes.forEach((m) => {
    m.updateWorldMatrix(true, false);
    const nm = new THREE.Matrix3().getNormalMatrix(m.matrixWorld);
    const p = m.geometry.attributes.position, nrm = m.geometry.attributes.normal;
    for (let i = 0; i < p.count; i++) {
      const w = tmp.fromBufferAttribute(p, i).applyMatrix4(m.matrixWorld).clone();
      const ln = nrm ? new THREE.Vector3().fromBufferAttribute(nrm, i) : null;          // normal in geometry space
      pts.push({m, i, w, ln, wn: ln ? ln.clone().applyNormalMatrix(nm).normalize() : null});
    }
  });
  const pick = spec.pick || {type: "centroid"};
  const dot = (a, d) => a.x * d[0] + a.y * d[1] + a.z * d[2];
  const centroid = new THREE.Vector3();
  pts.forEach((p) => centroid.add(p.w));
  centroid.multiplyScalar(1 / pts.length);

  let chosen = null, internal = !!spec.internal;
  if (pick.type === "extreme") {
    let best = -Infinity;
    pts.forEach((p) => { const d = dot(p.w, pick.dir); if (d > best) { best = d; chosen = p; } });
  } else if (pick.type === "axisfrac") {
    let lo = Infinity, hi = -Infinity;
    pts.forEach((p) => { const c = p.w.getComponent(pick.axis); lo = Math.min(lo, c); hi = Math.max(hi, c); });
    const target = lo + (hi - lo) * pick.t, tol = (hi - lo) * (pick.tol || 0.05);
    let best = -Infinity;
    pts.forEach((p) => {
      if (Math.abs(p.w.getComponent(pick.axis) - target) > tol) return;
      const d = dot(p.w, pick.prefer);
      if (d > best) { best = d; chosen = p; }
    });
  } else if (pick.type === "hilum") {
    // Renal hilum: the indentation on the medial side = the surface point closest to the centre.
    let best = Infinity;
    pts.forEach((p) => {
      const rel = p.w.clone().sub(centroid);
      if (dot(rel, pick.side) <= 0) return;
      if (pick.facing && p.wn && dot(p.wn, pick.facing) < 0.2) return;     // prefer a point that faces the viewer
      const d = rel.length();
      if (d < best) { best = d; chosen = p; }
    });
  }
  if (pick.type === "centroid" || !chosen) {
    const ref = meshes.reduce((a, b) => (b.geometry.attributes.position.count > a.geometry.attributes.position.count ? b : a));
    return {label: spec.label, ref, local: ref.worldToLocal(centroid.clone()), normal: null, internal: true,
            side: spec.side || "right", state: {}};
  }
  return {label: spec.label, ref: chosen.m,
          local: new THREE.Vector3().fromBufferAttribute(chosen.m.geometry.attributes.position, chosen.i),
          normal: chosen.ln,
          internal, side: spec.side || "right", state: {}};
}

function setupAnnotations(opts) {
  // opts: stage, camera, controls, root, specs, occluders(), radius(), pad, eps, minGap
  const layer = document.createElement("div");
  layer.id = "ann";
  const svg = document.createElementNS(AN_SVG, "svg");
  layer.appendChild(svg);
  opts.stage.appendChild(layer);

  const items = [];
  (opts.specs || []).forEach((spec) => {
    const a = anResolve(spec, opts.root);
    if (!a) return;
    a.g = document.createElementNS(AN_SVG, "g"); a.g.setAttribute("class", "g");
    a.line = document.createElementNS(AN_SVG, "polyline"); a.line.setAttribute("class", "ln");
    a.ring = document.createElementNS(AN_SVG, "circle"); a.ring.setAttribute("class", "halo"); a.ring.setAttribute("r", 7.5);
    a.dot = document.createElementNS(AN_SVG, "circle"); a.dot.setAttribute("class", "dot"); a.dot.setAttribute("r", 3.6);
    a.g.append(a.line, a.ring, a.dot);
    svg.appendChild(a.g);
    a.box = document.createElement("div"); a.box.className = "al"; a.box.textContent = spec.label;
    layer.appendChild(a.box);
    a.alpha = 0; a.w = 70; a.h = 24;
    items.push(a);
  });

  const camera = opts.camera, controls = opts.controls, stage = opts.stage;
  const raycaster = new THREE.Raycaster();
  const v = new THREE.Vector3(), view = new THREE.Vector3(), nW = new THREE.Vector3();
  const nMat = new THREE.Matrix3();
  let frameNo = 0;
  const smooth = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

  function measure() { items.forEach((a) => { a.w = a.box.offsetWidth || 70; a.h = a.box.offsetHeight || 24; }); }
  measure();
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(measure);
  new ResizeObserver(measure).observe(stage);

  function update() {
    const W = stage.clientWidth, H = stage.clientHeight;
    if (!W || !H || !items.length) return;
    frameNo++;
    const cs = v.copy(controls.target).project(camera);
    const Cx = (cs.x * 0.5 + 0.5) * W;
    const dist = camera.position.distanceTo(controls.target);
    const ppu = (H / 2) / (Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) * dist);   // pixels per world unit
    const inner = opts.radius() * ppu + (opts.pad || 30);

    const placed = [];
    items.forEach((a) => {
      const w = a.ref.localToWorld(a.local.clone());
      const p = w.clone().project(camera);
      a.sx = (p.x * 0.5 + 0.5) * W; a.sy = (-p.y * 0.5 + 0.5) * H;
      let target = (p.z > -1 && p.z < 1) ? 1 : 0;
      if (a.sx < -20 || a.sx > W + 20 || a.sy < -20 || a.sy > H + 20) target = 0;
      if (!a.internal && a.normal && target) {
        view.copy(camera.position).sub(w).normalize();
        nMat.getNormalMatrix(a.ref.matrixWorld);
        nW.copy(a.normal).applyNormalMatrix(nMat).normalize();
        target *= 0.55 + 0.45 * smooth(-0.12, 0.22, nW.dot(view));   // far side: dimmed, still readable
        if ((frameNo + items.indexOf(a)) % 3 === 0) {          // occlusion by other parts, every 3rd frame
          const dir = w.clone().sub(camera.position); const d = dir.length(); dir.normalize();
          raycaster.set(camera.position, dir); raycaster.far = d - (opts.eps || 0.003);
          a.state.hidden = raycaster.intersectObjects(opts.occluders(), false).length > 0;
        }
        if (a.state.hidden) target *= 0.8;
      }
      a.alpha += (target - a.alpha) * 0.35;
      // keep a label on its side; switch only after the anchor has clearly crossed the centre line
      const dx = a.sx - Cx, thr = W * 0.04;
      if (a.side === "left" && dx > thr) a.side = "right";
      else if (a.side === "right" && dx < -thr) a.side = "left";
    });

    // Columns left and right of the organ; labels keep the anchor's height, then are spaced apart.
    ["left", "right"].forEach((side) => {
      const col = items.filter((a) => a.side === side).sort((a, b) => a.sy - b.sy);
      const gap = (opts.minGap || 30);
      col.forEach((a, i) => {
        a.ly = Math.min(H - 14 - a.h / 2, Math.max(14 + a.h / 2, a.sy));
        if (i > 0 && a.ly < col[i - 1].ly + gap) a.ly = col[i - 1].ly + gap;
      });
      for (let i = col.length - 1; i >= 0; i--) {                 // pull back up if pushed past the bottom
        const maxY = H - 14 - col[i].h / 2 - (col.length - 1 - i) * gap;
        if (col[i].ly > maxY) col[i].ly = maxY;
      }
      col.forEach((a) => {
        const s = side === "left" ? -1 : 1;
        let ex = Cx + s * inner;                                  // inner edge of the label
        if (s * (a.sx - ex) > -16) ex = a.sx + s * 22;            // never place the label on top of its anchor
        ex = Math.min(W - 8 - (s > 0 ? a.w : 0), Math.max(8 + (s < 0 ? a.w : 0), ex));
        const bx = s < 0 ? ex - a.w : ex, by = a.ly - a.h / 2;
        a.box.style.transform = `translate(${bx.toFixed(1)}px,${by.toFixed(1)}px)`;
        a.box.style.opacity = a.alpha.toFixed(3);
        const elbow = ex - s * 16;
        a.line.setAttribute("points", `${a.sx.toFixed(1)},${a.sy.toFixed(1)} ${elbow.toFixed(1)},${a.ly.toFixed(1)} ${ex.toFixed(1)},${a.ly.toFixed(1)}`);
        a.dot.setAttribute("cx", a.sx.toFixed(1)); a.dot.setAttribute("cy", a.sy.toFixed(1));
        a.ring.setAttribute("cx", a.sx.toFixed(1)); a.ring.setAttribute("cy", a.sy.toFixed(1));
        a.g.style.opacity = a.alpha.toFixed(3);
      });
    });
  }
  return {update, items, measure};
}
// ================================================================================
"""
