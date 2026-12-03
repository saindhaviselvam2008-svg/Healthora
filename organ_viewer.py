"""3D heart and kidney viewers for the Heart Disease and CKD pages.

It loads the same real BodyParts3D "organs" mesh set (organs.glb, 299 labelled meshes) that
anatomy_viewer.py already uses, through the same helper (`organs_source`), so an offline copy in
assets/anatomy/organs.glb is picked up automatically. anatomy_viewer.py itself is not modified.

What is drawn comes from the metadata inside the GLB (`extras.mat`):
  * heart  -> the 19 meshes with mat == "heart": the ventricular wall, the wall of each atrium,
              the heart valves (aortic, pulmonary, mitral, tricuspid) and the papillary muscles.
  * kidney -> the 4 meshes with mat == "kidney": left kidney, right kidney and both ureters,
              plus the two adrenal glands (named "Left/Right adrenal gland").

Limits of the asset (stated honestly): this file has no great vessels (aorta, vena cava) and
no renal arteries/veins, so those are not shown. The beat animation is illustrative (about
72 beats per minute) - it is not a measurement of anyone's heart.

Labels: 4-5 short 3D-anchored labels per organ (see annotations.py). Every anchor is resolved from the
geometry of a structure that really is in this file, so no label points at something that is not drawn:
  heart  -> right atrium, left atrium, right ventricle, left ventricle, aortic valve
  kidney -> adrenal gland, renal cortex (outer surface), renal hilum, upper pole, ureter
(organs.glb has no aorta, coronary arteries, or internal kidney structures such as medulla or pelvis.)

Anatomy: BodyParts3D, (c) The Database Center for Life Science, CC BY 4.0.
GLB packaging: github.com/enriquekalven/human-body-atlas (pinned commit).
"""

from __future__ import annotations

import json

import streamlit as st

from annotations import ANNOTATION_CSS, ANNOTATION_JS
from anatomy_viewer import organs_source

# Patient axes in this file: +x = patient's left, +y = up, +z = front (see annotations.py).
ANCHORS = {
    "heart": [
        {"label": "Right Atrium", "mesh": "^Wall of right atrium$", "side": "left",
         "pick": {"type": "extreme", "dir": [-0.7, 0.3, 0.9]}},
        {"label": "Right Ventricle", "mesh": "^Wall of ventricle$", "side": "left",
         "pick": {"type": "extreme", "dir": [-0.7, -0.3, 1]}},
        {"label": "Aortic Valve", "mesh": "aortic valve", "side": "right", "pick": {"type": "centroid"}},
        {"label": "Left Atrium", "mesh": "^Wall of left atrium$", "side": "right",
         "pick": {"type": "extreme", "dir": [0.6, 0.8, 0.3]}},
        {"label": "Left Ventricle", "mesh": "^Wall of ventricle$", "side": "right",
         "pick": {"type": "extreme", "dir": [1, -0.5, 0.5]}},
    ],
    "kidney": [
        {"label": "Adrenal Gland", "mesh": "^Right adrenal gland$", "side": "left",
         "pick": {"type": "extreme", "dir": [-0.3, 1, 0.5]}},
        {"label": "Renal Cortex", "mesh": "^Right kidney$", "side": "left",
         "pick": {"type": "extreme", "dir": [-1, 0, 0.4]}},
        {"label": "Ureter", "mesh": "^Right ureter$", "side": "left",
         "pick": {"type": "axisfrac", "axis": 1, "t": 0.35, "prefer": [0, 0, 1]}},
        {"label": "Upper Pole", "mesh": "^Left kidney$", "side": "right",
         "pick": {"type": "extreme", "dir": [0.2, 1, 0.4]}},
        {"label": "Renal Hilum", "mesh": "^Left kidney$", "side": "right",
         "pick": {"type": "hilum", "side": [-1, 0, 0.3], "facing": [0, 0, 1]}},
    ],
}

VIEWER_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
*{box-sizing:border-box; margin:0; padding:0;}
html,body{width:100%; height:100%; overflow:hidden; background:transparent;
  font-family:"Segoe UI",system-ui,sans-serif; color:#344563;}
#wrap{display:flex; flex-direction:column; height:100%; border-radius:24px;
  border:1px solid #DDE1FA; overflow:hidden;
  box-shadow:inset 0 0 0 1px rgba(255,255,255,.6);
  background:radial-gradient(circle at 50% 46%,#FFFFFF 0%,#E9EAFE 76%,#DCE1FD 100%);}
#stage{position:relative; flex:1; min-height:0; cursor:grab; touch-action:none;}
#stage:active{cursor:grabbing;}
canvas{display:block;}
#status{position:absolute; left:50%; top:50%; transform:translate(-50%,-50%);
  width:min(84%,320px); padding:12px 16px; text-align:center; font-size:13px; line-height:1.5;
  background:rgba(255,255,255,.95); border:1px solid #A5B4FC; border-radius:14px;
  pointer-events:none;}
#status[hidden]{display:none;}
.legend{display:flex; flex-wrap:wrap; justify-content:center; gap:8px; padding:6px 12px 6px;}
.legend span{display:inline-flex; align-items:center; gap:7px; padding:5px 11px; border-radius:99px;
  font-size:12.5px; font-weight:650; background:rgba(255,255,255,.92); border:1px solid #D4D9FA;}
.legend i{width:11px; height:11px; border-radius:50%; display:inline-block;}
.hint{font-size:11.5px; text-align:center; color:#5F6F8F; padding:0 8px 12px;}
__ANN_CSS__
</style>
</head>
<body>
<div id="wrap">
  <div id="stage"><div id="status">Loading the 3D anatomy viewer…</div></div>
  <div class="legend" id="legend"></div>
  <div class="hint">Drag to rotate · Scroll or pinch to zoom · Right-drag to move__NOTE__</div>
</div>

<script>
// Plain script: still runs if the Three.js download below is blocked.
window.viewerTimer = setTimeout(function () {
  if (!window.viewerStarted) {
    document.getElementById("status").textContent =
      "The 3D library could not load. Check your internet connection (cdn.jsdelivr.net) and refresh.";
  }
}, 15000);
</script>

<script type="importmap">
{"imports": {
  "three": "https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.js",
  "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.170.0/examples/jsm/"
}}
</script>

<script type="module">
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";

window.viewerStarted = true;
clearTimeout(window.viewerTimer);

__ANN_JS__

const CONFIG = __CONFIG__;
const MODE = CONFIG.mode;                       // "heart" or "kidney"
const stage = document.getElementById("stage");
const statusBox = document.getElementById("status");
function showStatus(message) { statusBox.textContent = message; statusBox.hidden = !message; }

// ---- Which meshes are drawn and how they look (decided from the GLB's own metadata) ----
function isVisible(node) {
  const u = node.userData;
  if (u.sex === "female" || u.sex === "male") return false;
  if (MODE === "heart") return u.mat === "heart";
  return u.mat === "kidney" || /adrenal/i.test(node.name);       // kidneys, ureters, adrenals
}

// part -> {color, emissive, glow, opacity, layer}
function describe(node) {
  const n = node.name;
  if (MODE === "heart") {
    if (/^wall of ventricle/i.test(n))
      return {part: "ventricle", color: 0xb0222f, emissive: 0x4a0710, glow: 0xff2a3a, opacity: 0.80, wall: true};
    if (/wall of (left|right) atrium/i.test(n))
      return {part: "atrium", color: 0xd25a68, emissive: 0x5a1220, glow: 0xff5a6a, opacity: 0.86, wall: true};
    if (/valve|cusp|leaflet/i.test(n))
      return {part: "valve", color: 0xf3e0cc, emissive: 0x2a2018, opacity: 1, wall: false};
    return {part: "papillary", color: 0x7d1522, emissive: 0x2a0508, opacity: 1, wall: false};
  }
  if (/kidney/i.test(n) && !/ureter/i.test(n))
    return {part: "kidney", color: 0x923222, emissive: 0x3d0f07, glow: 0xd8683a, opacity: 1, wall: true};
  if (/ureter/i.test(n))
    return {part: "ureter", color: 0xcf9578, emissive: 0x2a140a, opacity: 1, wall: false};
  return {part: "adrenal", color: 0xe2ad3c, emissive: 0x3a2806, opacity: 1, wall: false};
}

// ---- Scene ---------------------------------------------------------------------
const renderer = new THREE.WebGLRenderer({antialias: true, alpha: true});
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setClearColor(0x000000, 0);
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.05;
stage.appendChild(renderer.domElement);

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(30, 1, 0.01, 50);
scene.add(new THREE.HemisphereLight(0xffffff, 0x8088b0, 1.35));
const keyLight = new THREE.DirectionalLight(0xffffff, 2.1);
keyLight.position.set(1.6, 2.2, 3);
const rimLight = new THREE.DirectionalLight(0xb9a8ff, 1.1);   // soft violet rim for depth
rimLight.position.set(-2.5, 1, -2);
camera.add(keyLight, rimLight);                                // lights follow the viewer
scene.add(camera);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.autoRotate = true;                // slow automatic rotation, mouse drag still works
controls.autoRotateSpeed = MODE === "heart" ? 1.0 : 0.9;
controls.minDistance = 0.04;
controls.maxDistance = 7;

const beat = new THREE.Group();            // scaled about the organ centre for the animation
const body = new THREE.Group();            // moved so the organ centre sits at the origin
beat.add(body);
scene.add(beat);
const pulsing = [];
const halos = [];

function haloMaterial(color, inflate) {
  const material = new THREE.MeshBasicMaterial({
    color, transparent: true, opacity: 0.12, side: THREE.BackSide,
    blending: THREE.AdditiveBlending, depthWrite: false});
  const uniform = {value: inflate};
  material.onBeforeCompile = (shader) => {
    shader.uniforms.uInflate = uniform;
    shader.vertexShader = shader.vertexShader
      .replace("#include <common>", "#include <common>\nuniform float uInflate;")
      .replace("#include <begin_vertex>",
               "vec3 transformed = position + normalize(normal) * uInflate;");
  };
  return material;
}

let frame = null;
let annot = null;
function build(gltf) {
  const root = gltf.scene;
  const remove = [];
  root.traverse((node) => { if (node.isMesh && !isVisible(node)) remove.push(node); });
  remove.forEach((node) => node.removeFromParent());

  const walls = [];
  root.traverse((node) => {
    if (!node.isMesh) return;
    if (!node.geometry.attributes.normal) node.geometry.computeVertexNormals();
    const spec = describe(node);
    const translucent = spec.opacity < 1;
    node.material = new THREE.MeshPhysicalMaterial({
      color: spec.color, emissive: spec.emissive, emissiveIntensity: 0.7,
      roughness: spec.wall ? 0.42 : 0.55, metalness: 0.02,
      clearcoat: spec.wall ? 0.6 : 0.15, clearcoatRoughness: 0.32,
      transparent: translucent, opacity: spec.opacity, depthWrite: !translucent,
      side: THREE.DoubleSide});
    node.renderOrder = spec.wall ? 2 : 1;
    node.userData.spec = spec;
    if (spec.wall) walls.push(node);
  });

  beat.scale.setScalar(1);               // measure the organ at rest, not mid-heartbeat (keeps it centred)
  beat.updateMatrixWorld(true);
  body.add(root);
  root.updateMatrixWorld(true);

  // Faint additive halo around the main organ surfaces (kidneys; ventricles and atria).
  walls.forEach((mesh) => {
    const box = new THREE.Box3().setFromObject(mesh);
    const size = box.getSize(new THREE.Vector3()).length();
    const worldScale = new THREE.Vector3().setFromMatrixScale(mesh.matrixWorld).x;
    const halo = new THREE.Mesh(mesh.geometry,
      haloMaterial(mesh.userData.spec.glow, (size * 0.02) / worldScale));
    halo.renderOrder = 3;
    halo.userData.isHalo = true;
    mesh.add(halo);
    halos.push(halo);
    pulsing.push(mesh.material);
  });

  // Frame everything that is drawn and put its centre at the origin.
  root.updateMatrixWorld(true);
  const target = new THREE.Box3().setFromObject(root);
  const size = target.getSize(new THREE.Vector3());
  const centre = target.getCenter(new THREE.Vector3());
  body.position.sub(centre);
  return size;
}

function resetView() {
  if (!frame) return;
  const halfAngle = THREE.MathUtils.degToRad(camera.fov / 2);
  const margin = MODE === "heart" ? 1.12 : 1.05;
  const fitHeight = (frame.y / 2) / Math.tan(halfAngle);
  const fitWidth = (frame.x / 2) / (Math.tan(halfAngle) * camera.aspect);
  const distance = Math.max(fitHeight, fitWidth) * margin + frame.z / 2;
  controls.target.set(0, 0, 0);
  camera.position.set(MODE === "heart" ? distance * 0.18 : 0, 0, distance);
  controls.update();
}

// ---- Legend ---------------------------------------------------------------------
const LEGEND = MODE === "heart"
  ? [["#b0222f", "Ventricles"], ["#d25a68", "Atria"], ["#f3e0cc", "Heart valves"], ["#7d1522", "Papillary muscles"]]
  : [["#923222", "Kidneys"], ["#cf9578", "Ureters"], ["#e2ad3c", "Adrenal glands"]];
document.getElementById("legend").innerHTML = LEGEND.map(([c, name]) =>
  `<span><i style="background:${c}; box-shadow:0 0 8px ${c}"></i>${name}</span>`).join("");

// ---- Load ----------------------------------------------------------------------------
new GLTFLoader().load(CONFIG.source, (gltf) => {
  try {
    frame = build(gltf);
    resetView();
    showStatus("");
    const occluders = [];
    gltf.scene.traverse((n) => { if (n.isMesh && !n.userData.isHalo) occluders.push(n); });
    if ((CONFIG.anchors || []).length) {
      annot = setupAnnotations({
        stage, camera, controls, root: body, specs: CONFIG.anchors, occluders: () => occluders,
        radius: () => Math.max(frame.x, frame.z) / 2, pad: 34, eps: 0.003, minGap: 30});
    }
  } catch (error) {
    console.error(error);
    showStatus("Could not build the 3D organs: " + error.message);
  }
}, (event) => {
  if (event.total) {
    showStatus(`Loading the anatomy model… ${Math.min(100, Math.round(100 * event.loaded / event.total))}%`);
  }
}, (error) => {
  console.error(error);
  showStatus("Could not load organs.glb. Check your internet connection, " +
             "or place the file in assets/anatomy/ next to app.py.");
});

new ResizeObserver(() => {
  const width = stage.clientWidth, height = stage.clientHeight;
  if (!width || !height) return;
  renderer.setSize(width, height);
  camera.aspect = width / height;
  camera.updateProjectionMatrix();
  resetView();
}).observe(stage);

// ---- Animation -----------------------------------------------------------------------
// Heart: a "lub-dub" contraction (two soft pulses per beat, about 72 beats per minute).
// Kidneys: a very slow, gentle "breathing" swell. Both are purely illustrative.
const BEAT_SECONDS = 60 / 72;
const bump = (x, c, w) => Math.exp(-Math.pow((x - c) / w, 2));
function swell(t) {
  if (MODE === "heart") {
    const phase = (t % BEAT_SECONDS) / BEAT_SECONDS;
    return 0.046 * bump(phase, 0.12, 0.06) + 0.026 * bump(phase, 0.38, 0.07);
  }
  return 0.006 * (0.5 + 0.5 * Math.sin(t * 1.1));
}
const clock = new THREE.Clock();
let t = 0;
renderer.setAnimationLoop(() => {
  const delta = clock.getDelta();
  t += delta;
  const s = swell(t);
  beat.scale.setScalar(1 + s);
  const k = MODE === "heart" ? s / 0.05 : 0.5 + 0.5 * Math.sin(t * 1.1);   // 0..1 intensity
  pulsing.forEach((m) => { m.emissiveIntensity = 0.55 + 0.7 * k; });
  halos.forEach((h) => { h.material.opacity = 0.07 + 0.10 * k; });
  controls.update(delta);
  renderer.render(scene, camera);
  if (annot) annot.update();            // labels follow their 3D anchors every frame
});
</script>
</body>
</html>
"""


def viewer_html(mode: str) -> str:
    """Return the standalone viewer page. mode: "heart" or "kidney"."""
    config = {"mode": mode, "source": organs_source(), "anchors": ANCHORS.get(mode, [])}
    note = " · Beat animation is illustrative (about 72 bpm), not a measurement" if mode == "heart" else ""
    return (VIEWER_HTML.replace("__ANN_CSS__", ANNOTATION_CSS).replace("__ANN_JS__", ANNOTATION_JS)
            .replace("__CONFIG__", json.dumps(config)).replace("__NOTE__", note))


def render_organ_viewer(mode: str, height: int, alt: str) -> None:
    if hasattr(st, "iframe"):
        st.iframe(viewer_html(mode), height=height, alt=alt)
    else:
        st.error("The 3D viewer needs Streamlit 1.56 or newer. In the terminal run: "
                 "python -m pip install --upgrade streamlit")
