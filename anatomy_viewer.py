"""Shared 3D organ viewer used by the Dashboard and the Diabetes Prediction page.

It loads the real BodyParts3D "organs" mesh set (organs.glb, 299 labelled meshes)
and renders it with Three.js inside an iframe. Nothing is invented: the meshes that
are highlighted are picked from the metadata stored inside the GLB itself
(`extras.mat` = heart / kidney / pancreas, plus the mesh names "Left kidney" and
"Right kidney").

The Dashboard ("body") mode additionally loads skin.glb from the same pinned repository (same
coordinate frame) and draws it as a faint silhouette around the organs. Small 3D-anchored labels
(see annotations.py) name the highlighted organs: Heart, Kidney and Pancreas on the Dashboard, and the
parts of the pancreas (head, body, tail, duct) on the Diabetes page.

Anatomy: BodyParts3D, (c) The Database Center for Life Science, CC BY 4.0.
GLB packaging: github.com/enriquekalven/human-body-atlas (pinned commit).
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import streamlit as st

from annotations import ANNOTATION_CSS, ANNOTATION_JS

MODEL_BASE_URL = (
    "https://raw.githubusercontent.com/enriquekalven/human-body-atlas/"
    "f26bcfc80ee9c81b6a2bfc81b8178b0a47847ccb/models/"
)
# Optional offline copy. If assets/anatomy/organs.glb exists it is used instead of the URL.
LOCAL_MODEL_DIR = Path(__file__).parent / "assets" / "anatomy"
MODEL_FILE = "organs.glb"
SKIN_FILE = "skin.glb"          # same repository and coordinate frame as organs.glb (optional offline copy too)


@st.cache_data(show_spinner=False)
def _read_as_data_url(path: str, modified: float) -> str:
    encoded = base64.b64encode(Path(path).read_bytes()).decode("ascii")
    return f"data:model/gltf-binary;base64,{encoded}"


def organs_source() -> str:
    local_file = LOCAL_MODEL_DIR / MODEL_FILE
    if local_file.is_file():
        return _read_as_data_url(str(local_file), local_file.stat().st_mtime)
    return f"{MODEL_BASE_URL}{MODEL_FILE}"


def skin_source() -> str:
    local_file = LOCAL_MODEL_DIR / SKIN_FILE
    if local_file.is_file():
        return _read_as_data_url(str(local_file), local_file.stat().st_mtime)
    return f"{MODEL_BASE_URL}{SKIN_FILE}"


# Label anchors, resolved from the mesh geometry inside organs.glb (see annotations.py).
# Patient axes: +x = patient's left, +y = up, +z = front.
ANCHORS = {
    "body": [   # external labels for the three highlighted organs (anchors are inside the body)
        {"label": "Heart", "mesh": "^(wall of ventricle|wall of left atrium|wall of right atrium)$",
         "pick": {"type": "centroid"}, "side": "right"},
        {"label": "Pancreas", "mesh": "^Pancreas$", "pick": {"type": "centroid"}, "side": "right"},
        {"label": "Kidney", "mesh": "^Right kidney$", "pick": {"type": "centroid"}, "side": "left"},
    ],
    "pancreas": [
        {"label": "Head", "mesh": "^Pancreas$", "side": "left",
         "pick": {"type": "axisfrac", "axis": 0, "t": 0.14, "prefer": [0, 0.5, 1]}},
        {"label": "Body", "mesh": "^Pancreas$", "side": "right",
         "pick": {"type": "axisfrac", "axis": 0, "t": 0.52, "prefer": [0, 0.5, 1]}},
        {"label": "Tail", "mesh": "^Pancreas$", "side": "right",
         "pick": {"type": "axisfrac", "axis": 0, "t": 0.93, "prefer": [0, 0.5, 1]}},
        {"label": "Pancreatic Duct", "mesh": "^Pancreatic duct$", "side": "left", "pick": {"type": "centroid"}},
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
.head{padding:18px 22px 0; text-align:__HEAD_ALIGN__;}
.head h3{font-size:1.45rem; font-weight:750; letter-spacing:-.01em; color:#344563;}
.head p{margin-top:2px; font-size:.86rem; color:#5F6F8F;}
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
.head.empty{display:none;}
.hint{font-size:11.5px; text-align:center; color:#5F6F8F; padding:0 8px 12px;}
__ANN_CSS__
</style>
</head>
<body>
<div id="wrap">
  <div class="head __HEAD_CLASS__"><h3>__TITLE__</h3><p>__SUBTITLE__</p></div>
  <div id="stage"><div id="status">Loading the 3D anatomy viewer…</div></div>
  <div class="legend" id="legend"></div>
  <div class="hint">Drag to rotate · Scroll or pinch to zoom · Right-drag to move</div>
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
const MODE = CONFIG.mode;                       // "body" or "pancreas"
const stage = document.getElementById("stage");
const statusBox = document.getElementById("status");
function showStatus(message) { statusBox.textContent = message; statusBox.hidden = !message; }

// ---- What is highlighted (decided from the metadata inside the GLB) --------------
const HIGHLIGHT = {
  heart:    {color: 0xff1a2b, glow: 0xff2a3a, emissive: 0x7a0008, label: "Heart"},
  kidney:   {color: 0x9a3b22, glow: 0xd8683a, emissive: 0x4a1608, label: "Kidneys"},
  pancreas: {color: 0xffb21a, glow: 0xffc233, emissive: 0x8a4a00, label: "Pancreas"},
};
// Natural, distinguishable colours for the other organs (keyed by the GLB's own `mat`).
const NATURAL = {
  liver: 0x7a3b2e, lung: 0xe8a7b0, stomach: 0xd98a7a, intestine: 0xe3b38f, colon: 0xc79a7d,
  gallbladder: 0x6fa05a, spleen: 0x6b2c5a, bladder: 0xe0c27a, gland: 0xd9a066,
  airway: 0xcfd6e6, kidney: 0xc9906f, mesentery: 0xe6c99a,
};

function highlightKey(node) {
  const mat = node.userData.mat;
  if (mat === "heart") return "heart";
  if (mat === "pancreas") return "pancreas";
  if (mat === "kidney" && /kidney/i.test(node.name) && !/ureter/i.test(node.name)) return "kidney";
  return null;
}

// Which meshes are drawn. Organs only: no skin, muscle or bone exist in this file,
// and head/eye/genital/breast meshes are skipped so the trunk organs are the focus.
const BODY_MATS = new Set(["heart","kidney","pancreas","liver","lung","stomach","intestine",
  "colon","gallbladder","spleen","bladder","gland","airway"]);
function isVisible(node) {
  const u = node.userData;
  if (u.sex === "female" || u.sex === "male") return false;
  if (u.group === "reproductive") return false;
  if (MODE === "pancreas") {
    return u.mat === "pancreas" ||
           /^(duodenum|spleen|gallbladder|left kidney|right kidney)$/i.test(node.name);
  }
  if (!BODY_MATS.has(u.mat)) return false;
  if (u.mat === "gland") return /adrenal|thymus/i.test(node.name);
  if (u.mat === "airway") return /bronch|trache|larynx/i.test(node.name);
  return true;
}

function contextOpacity(node) {
  const m = node.userData.mat;
  if (MODE === "pancreas") return 0.22;
  if (m === "intestine" || m === "colon") return 0.28;
  if (m === "liver") return 0.38;
  if (m === "airway") return 0.5;
  return 0.5;
}

// ---- Scene ---------------------------------------------------------------------
const renderer = new THREE.WebGLRenderer({antialias: true, alpha: true});
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setClearColor(0x000000, 0);
stage.appendChild(renderer.domElement);

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(30, 1, 0.02, 50);
scene.add(new THREE.HemisphereLight(0xffffff, 0x8088b0, 1.55));
const keyLight = new THREE.DirectionalLight(0xffffff, 1.8);
keyLight.position.set(1.5, 2, 3);
camera.add(keyLight);                  // the light follows the viewer
scene.add(camera);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.autoRotate = true;            // slow automatic rotation, mouse drag still works
controls.autoRotateSpeed = MODE === "pancreas" ? 1.6 : 1.2;
controls.minDistance = 0.05;
controls.maxDistance = 7;

const body = new THREE.Group();
scene.add(body);
const pulsing = [];                    // highlighted materials that get a gentle glow pulse
const halos = [];

function haloMaterial(color, inflate) {
  const material = new THREE.MeshBasicMaterial({
    color, transparent: true, opacity: 0.2, side: THREE.BackSide,
    blending: THREE.AdditiveBlending, depthWrite: false});
  const uniform = {value: inflate};
  material.userData.uInflate = uniform;
  material.onBeforeCompile = (shader) => {
    shader.uniforms.uInflate = uniform;
    shader.vertexShader = shader.vertexShader
      .replace("#include <common>", "#include <common>\nuniform float uInflate;")
      .replace("#include <begin_vertex>",
               "vec3 transformed = position + normalize(normal) * uInflate;");
  };
  return material;
}

function build(gltf) {
  const root = gltf.scene;
  const remove = [];
  root.traverse((node) => {
    if (!node.isMesh) return;
    // GLTFLoader keeps the `extras` of each glTF node on userData.
    if (!isVisible(node)) remove.push(node);
  });
  remove.forEach((node) => node.removeFromParent());

  const pops = [];
  root.traverse((node) => {
    if (!node.isMesh) return;
    if (!node.geometry.attributes.normal) node.geometry.computeVertexNormals();
    const key = highlightKey(node);
    if (key) {
      const spec = HIGHLIGHT[key];
      node.material = new THREE.MeshStandardMaterial({
        color: spec.color, emissive: spec.emissive, emissiveIntensity: 0.9,
        roughness: 0.38, metalness: 0.05, side: THREE.DoubleSide});
      node.renderOrder = 2;
      node.userData.hl = spec;
      pops.push(node);
    } else {
      const base = NATURAL[node.userData.mat] ?? 0xd8c0b0;
      node.material = new THREE.MeshStandardMaterial({
        color: MODE === "pancreas" ? 0xb9c3f2 : base, roughness: 0.6, metalness: 0,
        transparent: true, opacity: contextOpacity(node), depthWrite: false,
        side: THREE.DoubleSide});
      node.renderOrder = 1;
    }
  });

  body.add(root);
  root.updateMatrixWorld(true);

  // Make the three organs pop out: scale each one slightly about its own centre,
  // and wrap it in a faint additive halo (glow).
  const popScale = MODE === "pancreas" ? 1.05 : 1.08;
  pops.forEach((mesh) => {
    const box = new THREE.Box3().setFromObject(mesh);
    const centre = box.getCenter(new THREE.Vector3());
    const pivot = new THREE.Group();
    pivot.position.copy(centre);
    root.add(pivot);
    pivot.updateMatrixWorld(true);
    pivot.attach(mesh);                           // keeps the world transform
    pivot.scale.setScalar(popScale);
    pivot.updateMatrixWorld(true);

    const worldScale = new THREE.Vector3().setFromMatrixScale(mesh.matrixWorld).x;
    const size = box.getSize(new THREE.Vector3()).length();
    const halo = new THREE.Mesh(mesh.geometry,
      haloMaterial(mesh.userData.hl.glow, (size * 0.028) / worldScale));
    halo.renderOrder = 3;
    halo.userData.isHalo = true;
    mesh.add(halo);
    halos.push(halo);
    pulsing.push(mesh.material);
  });

  // Frame the organs.
  root.updateMatrixWorld(true);
  const target = new THREE.Box3();
  if (MODE === "pancreas") {
    root.traverse((n) => { if (n.isMesh && n.userData.hl) target.expandByObject(n); });
    target.expandByScalar(0.01);
  } else {
    target.setFromObject(root);
  }
  const size = target.getSize(new THREE.Vector3());
  const centre = target.getCenter(new THREE.Vector3());
  body.position.sub(centre);
  return size;
}

let frame = null;
function resetView() {
  if (!frame) return;
  const halfAngle = THREE.MathUtils.degToRad(camera.fov / 2);
  const margin = MODE === "pancreas" ? 1.3 : (frame.skin ? 1.06 : 1.0);
  const fitHeight = (frame.y / 2) / Math.tan(halfAngle);
  const fitWidth = (frame.x / 2) / (Math.tan(halfAngle) * camera.aspect);
  const distance = Math.max(fitHeight, fitWidth) * margin + frame.z / 2;
  controls.target.set(0, 0, 0);
  camera.position.set(0, 0, distance);
  controls.update();
}

// ---- Legend ---------------------------------------------------------------------
const legend = document.getElementById("legend");
const shown = MODE === "pancreas" ? ["pancreas"] : ["heart", "kidney", "pancreas"];
const cssColor = {heart: "#ff1a2b", kidney: "#9a3b22", pancreas: "#ffb21a"};
if (MODE === "body") {
  legend.remove();               // Dashboard: the organs are named by the labels beside them instead
} else {
  legend.innerHTML = shown.map((k) =>
    `<span><i style="background:${cssColor[k]}; box-shadow:0 0 8px ${cssColor[k]}"></i>${HIGHLIGHT[k].label}</span>`
  ).join("") + (MODE === "pancreas"
    ? '<span><i style="background:#b9c3f2"></i>Nearby organs (faded)</span>'
    : '<span><i style="background:#e3b38f"></i>Other organs</span>');
}

// ---- Skin silhouette (Dashboard only) --------------------------------------------------
// A faint Fresnel "hologram" shell: nearly clear in the middle, brighter towards the outline, so the
// organs stay the focus. Only the male "Skin" mesh is used (no hair, lips or ears).
function silhouetteMaterial() {
  return new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, side: THREE.FrontSide,
    vertexShader: `varying vec3 vN; varying vec3 vV;
      void main(){ vN = normalize(normalMatrix * normal); vec4 mv = modelViewMatrix * vec4(position, 1.0);
        vV = -mv.xyz; gl_Position = projectionMatrix * mv; }`,
    fragmentShader: `varying vec3 vN; varying vec3 vV;
      void main(){ float f = pow(1.0 - clamp(abs(dot(normalize(vN), normalize(vV))), 0.0, 1.0), 2.2);
        vec3 col = mix(vec3(0.70, 0.75, 0.99), vec3(0.50, 0.38, 0.96), f);
        gl_FragColor = vec4(col, 0.06 + 0.56 * f); }`});
}

function addSilhouette(gltf) {
  const skin = gltf.scene, drop = [];
  skin.traverse((node) => {
    if (!node.isMesh) return;
    const u = node.userData;
    if (!(u.mat === "skin" && u.sex === "male" && /^skin$/i.test(node.name))) drop.push(node);
  });
  drop.forEach((node) => node.removeFromParent());
  skin.traverse((node) => {
    if (!node.isMesh) return;
    if (!node.geometry.attributes.normal) node.geometry.computeVertexNormals();
    node.material = silhouetteMaterial();
    node.renderOrder = 6;                 // drawn after the organs, as a veil in front of them
  });
  body.add(skin);
  body.position.set(0, 0, 0);
  body.updateMatrixWorld(true);
  const box = new THREE.Box3().setFromObject(skin);
  const size = box.getSize(new THREE.Vector3());
  body.position.sub(box.getCenter(new THREE.Vector3()));   // centre the whole body, not just the organs
  size.skin = true;
  return size;
}

// ---- Load, size, animate -------------------------------------------------------------
let annot = null;
const occluders = [];
function finish(gltf, skinGltf) {
  frame = build(gltf);
  if (skinGltf) {
    const full = addSilhouette(skinGltf);
    frame = {x: full.x, y: full.y, z: full.z, skin: true};
  }
  gltf.scene.traverse((n) => { if (n.isMesh && !n.userData.isHalo) occluders.push(n); });
  resetView();
  showStatus("");
  if ((CONFIG.anchors || []).length) {
    annot = setupAnnotations({
      stage, camera, controls, root: body, specs: CONFIG.anchors, occluders: () => occluders,
      radius: () => (frame.skin ? 0.17 : Math.max(frame.x, frame.z) / 2), pad: frame.skin ? 40 : 30,
      eps: 0.003, minGap: 30});
  }
}

const loader = new GLTFLoader();
const organsLoad = loader.loadAsync(CONFIG.source, (event) => {
  if (event.total) {
    showStatus(`Loading internal organs… ${Math.min(100, Math.round(100 * event.loaded / event.total))}%`);
  }
});
const skinLoad = (MODE === "body" && CONFIG.skin)
  ? loader.loadAsync(CONFIG.skin).catch((error) => { console.warn("skin.glb not loaded:", error); return null; })
  : Promise.resolve(null);
Promise.all([organsLoad, skinLoad]).then(([gltf, skinGltf]) => {
  try {
    finish(gltf, skinGltf);
  } catch (error) {
    console.error(error);
    showStatus("Could not build the 3D organs: " + error.message);
  }
}).catch((error) => {
  console.error(error);
  showStatus("Could not load organs.glb. Check your internet connection, " +
             "or place the file in assets/anatomy/ next to app.py.");
});

let sized = false;
new ResizeObserver(() => {
  const width = stage.clientWidth, height = stage.clientHeight;
  if (!width || !height) return;
  renderer.setSize(width, height);
  camera.aspect = width / height;
  camera.updateProjectionMatrix();
  resetView();
  sized = true;
}).observe(stage);

const clock = new THREE.Clock();
let t = 0;
renderer.setAnimationLoop(() => {
  const delta = clock.getDelta();
  t += delta;
  const pulse = 0.85 + 0.25 * Math.sin(t * 1.8);          // subtle glow pulse
  pulsing.forEach((m) => { m.emissiveIntensity = pulse; });
  halos.forEach((h) => { h.material.opacity = 0.10 + 0.08 * (0.5 + 0.5 * Math.sin(t * 1.8)); });
  controls.update(delta);
  renderer.render(scene, camera);
  if (annot) annot.update();            // labels follow their 3D anchors every frame
});
window.__ready = () => !!frame;
</script>
</body>
</html>
"""


def viewer_html(mode: str, title: str, subtitle: str, align: str = "left") -> str:
    """Return the standalone viewer page. mode: "body" (dashboard) or "pancreas"."""
    config = {"mode": mode, "source": organs_source(), "anchors": ANCHORS.get(mode, [])}
    if mode == "body":
        config["skin"] = skin_source()
    return (
        VIEWER_HTML.replace("__ANN_CSS__", ANNOTATION_CSS)
        .replace("__ANN_JS__", ANNOTATION_JS)
        .replace("__CONFIG__", json.dumps(config))
        .replace("__TITLE__", title)
        .replace("__SUBTITLE__", subtitle)
        .replace("__HEAD_ALIGN__", align)
        .replace("__HEAD_CLASS__", "" if title else "empty")
    )


def render_viewer(mode: str, title: str, subtitle: str, height: int, alt: str,
                  align: str = "left") -> None:
    if hasattr(st, "iframe"):
        st.iframe(viewer_html(mode, title, subtitle, align), height=height, alt=alt)
    else:
        st.error("The 3D viewer needs Streamlit 1.56 or newer. In the terminal run: "
                 "python -m pip install --upgrade streamlit")
