// LexCrew: the agents as a 3D room, driven only by real execution events from /api/agents/runs/{id}/events (SSE).
// Nothing here simulates work: an agent is shown working only between its real "started" and "completed/failed" events.
// All text is added with textContent, never as HTML.
// Look: a bright marble hall; every agent in a suit at a white desk on a glowing plinth, and Nexus (the supervisor)
// at a dark judge's bench with a gold scales emblem in the middle.
import * as THREE from "../vendor/three.module.js";
import { computer, judgeBench, runScreen, FLOOR, SEAT, SIT_Z } from "./computers.js";

const $ = id => document.getElementById(id);
const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
// Room ids are the backend's agent ids (app/agents/registry.py), plus "user" (the asker) and "human_review" (the lawyer).
const COLORS = {                  // bright jewel tones, shown on dark graphite (at least 4.5:1)
  user: 0x4aa8ff, supervisor: 0xe5e7eb, legislation_research: 0x34d399, rules_research: 0xf472b6, case_law_research: 0x2fd3e0,
  legal_analysis: 0xfb923c, opposing_counsel: 0xf87171, citation_checker: 0xa3e635, compliance: 0xc084fc, scribe: 0x38bdf8, explainer: 0x818cf8,
  human_review: 0xfacc15,
};
// [name on the name tag, job]; the ids stay the server's. The server's roster (/api/agents/roster) supplies the model.
const NAMES = {
  user: ["You", "asks the question"], supervisor: ["Nexus", "Supervisor"], legislation_research: ["LexScan", "Legislation Researcher"],
  rules_research: ["RuleTrace", "Rules Researcher"], case_law_research: ["CaseTrace", "Case Law Researcher"],
  legal_analysis: ["Insight", "Legal Analysis"], opposing_counsel: ["Counterpoint", "Opposing Counsel"],
  citation_checker: ["CiteProof", "Citation Checker"], compliance: ["RiskShield", "Compliance"], scribe: ["Scribe", "Final Answer Writer"], explainer: ["Outline", "Explainer"],
  human_review: ["Lawyer Review", "Human Lawyer"],
};
function rename(info) {
  const [name, role] = NAMES[info.id] || [info.name, info.role || ""];
  return { ...info, name, engine: role };
}
// places around the supervisor, in the order the work flows (degrees; 90 is nearest the camera)
const ANGLES = {
  user: 90, legislation_research: 122.7, rules_research: 155.5, case_law_research: 188.2, legal_analysis: 220.9,
  opposing_counsel: 253.6, citation_checker: 286.4, compliance: 319.1, scribe: 351.8, explainer: 24.5, human_review: 57.3,
};
const css = id => "#" + COLORS[id].toString(16).padStart(6, "0");
const WHITE = new THREE.Color(0xffffff), STEEL = 0x9a9ea3;
const light = id => new THREE.Color(COLORS[id]).lerp(WHITE, 0.12);   // glows
const tint = (color, amount, base = STEEL) => new THREE.Color(base).lerp(new THREE.Color(color), amount);

// ------------------------------------------------------------------ the room

const canvas = $("scene");
let renderer;
try {
  renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
} catch (error) {
  $("state").textContent = "This browser cannot draw 3D. The conversation is still listed on the right.";
}
const scene = new THREE.Scene();
scene.fog = new THREE.Fog(0x8a8a88, 30, 62);
const camera = new THREE.PerspectiveCamera(42, 1, 0.1, 100);

// a soft grey studio for the metal to reflect: bright above, dark below
function studio() {
  const board = document.createElement("canvas");
  board.width = 16;
  board.height = 256;
  const pen = board.getContext("2d"), fade = pen.createLinearGradient(0, 0, 0, 256);
  fade.addColorStop(0, "#ffffff");
  fade.addColorStop(0.3, "#c8c8c6");
  fade.addColorStop(0.55, "#8a8a88");
  fade.addColorStop(1, "#2a2a29");
  pen.fillStyle = fade;
  pen.fillRect(0, 0, 16, 256);
  const map = new THREE.CanvasTexture(board);
  map.colorSpace = THREE.SRGBColorSpace;
  const room = new THREE.Scene();
  room.add(new THREE.Mesh(new THREE.SphereGeometry(10, 32, 16), new THREE.MeshBasicMaterial({ map, side: THREE.BackSide })));
  const pmrem = new THREE.PMREMGenerator(renderer);
  const env = pmrem.fromScene(room, 0.03).texture;
  pmrem.dispose();
  return env;
}
if (renderer) scene.environment = studio();

// poured concrete: soft clouds, fine grain and small pores; tiles without seams
function concrete(tone, repeatX, repeatY) {
  const size = 512, board = document.createElement("canvas");
  board.width = board.height = size;
  const pen = board.getContext("2d");
  pen.fillStyle = `rgb(${tone},${tone},${tone - 2})`;
  pen.fillRect(0, 0, size, size);
  for (let i = 0; i < 70; i++) {
    const x = Math.random() * size, y = Math.random() * size, r = 30 + Math.random() * 130;
    const shade = Math.random() < 0.5 ? "0,0,0" : "255,255,255", cloud = pen.createRadialGradient(0, 0, 0, 0, 0, r);
    cloud.addColorStop(0, `rgba(${shade},0.045)`);
    cloud.addColorStop(1, `rgba(${shade},0)`);
    pen.fillStyle = cloud;
    for (const dx of [-size, 0, size]) for (const dy of [-size, 0, size]) {
      pen.setTransform(1, 0, 0, 1, x + dx, y + dy);
      pen.fillRect(-r, -r, r * 2, r * 2);
    }
  }
  pen.setTransform(1, 0, 0, 1, 0, 0);
  const grain = pen.getImageData(0, 0, size, size), dots = grain.data;
  for (let i = 0; i < dots.length; i += 4) {
    const n = (Math.random() - 0.5) * 14;
    dots[i] += n; dots[i + 1] += n; dots[i + 2] += n;
  }
  pen.putImageData(grain, 0, 0);
  for (let i = 0; i < 700; i++) {
    pen.fillStyle = `rgba(60,60,60,${0.1 + Math.random() * 0.3})`;
    pen.beginPath();
    pen.arc(Math.random() * size, Math.random() * size, 0.4 + Math.random() * 1.5, 0, Math.PI * 2);
    pen.fill();
  }
  const texture = new THREE.CanvasTexture(board);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.wrapS = texture.wrapT = THREE.RepeatWrapping;
  texture.repeat.set(repeatX, repeatY);
  if (renderer) texture.anisotropy = renderer.capabilities.getMaxAnisotropy();
  return texture;
}

// polished light marble: soft clouds and a few faint veins, no pores
function marble(tone, repeat) {
  const size = 1024, board = document.createElement("canvas");
  board.width = board.height = size;
  const pen = board.getContext("2d");
  pen.fillStyle = `rgb(${tone},${tone},${tone + 1})`;
  pen.fillRect(0, 0, size, size);
  for (let i = 0; i < 90; i++) {
    const x = Math.random() * size, y = Math.random() * size, r = 60 + Math.random() * 220;
    const shade = Math.random() < 0.55 ? "120,122,126" : "255,255,255", cloud = pen.createRadialGradient(0, 0, 0, 0, 0, r);
    cloud.addColorStop(0, `rgba(${shade},0.06)`);
    cloud.addColorStop(1, `rgba(${shade},0)`);
    pen.fillStyle = cloud;
    for (const dx of [-size, 0, size]) for (const dy of [-size, 0, size]) {
      pen.setTransform(1, 0, 0, 1, x + dx, y + dy);
      pen.fillRect(-r, -r, r * 2, r * 2);
    }
  }
  pen.setTransform(1, 0, 0, 1, 0, 0);
  pen.lineCap = "round";
  for (let i = 0; i < 14; i++) {                    // veins
    let x = Math.random() * size, y = Math.random() * size;
    pen.strokeStyle = `rgba(110,112,118,${0.05 + Math.random() * 0.08})`;
    pen.lineWidth = 0.8 + Math.random() * 1.8;
    pen.beginPath();
    pen.moveTo(x, y);
    for (let k = 0; k < 6; k++) {
      const nx = x + (Math.random() - 0.3) * 260, ny = y + (Math.random() - 0.5) * 200;
      pen.quadraticCurveTo((x + nx) / 2 + (Math.random() - 0.5) * 80, (y + ny) / 2 + (Math.random() - 0.5) * 80, nx, ny);
      x = nx; y = ny;
    }
    pen.stroke();
  }
  const texture = new THREE.CanvasTexture(board);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.wrapS = texture.wrapT = THREE.RepeatWrapping;
  texture.repeat.set(repeat, repeat);
  if (renderer) texture.anisotropy = renderer.capabilities.getMaxAnisotropy();
  return texture;
}

// a soft glowing ring painted on a square, used under each neon ring so the light seems to bloom on the floor
const POOL = (() => {
  const board = document.createElement("canvas");
  board.width = board.height = 256;
  const pen = board.getContext("2d"), halo = pen.createRadialGradient(128, 128, 0, 128, 128, 128);
  halo.addColorStop(0, "rgba(255,255,255,0)");
  halo.addColorStop(0.6, "rgba(255,255,255,0)");
  halo.addColorStop(0.8, "rgba(255,255,255,0.95)");
  halo.addColorStop(0.87, "rgba(255,255,255,0.4)");
  halo.addColorStop(1, "rgba(255,255,255,0)");
  pen.fillStyle = halo;
  pen.fillRect(0, 0, 256, 256);
  const texture = new THREE.CanvasTexture(board);
  texture.colorSpace = THREE.SRGBColorSpace;
  return texture;
})();

// things the floor mirror should not reflect (the floor itself, flat glows, name tags) live on layer 1
const NO_MIRROR = 1;
camera.layers.enable(NO_MIRROR);
const hideFromMirror = object => object.traverse(part => part.layers.set(NO_MIRROR));

scene.add(new THREE.HemisphereLight(0xf6f6f4, 0x6a6a68, 1.3));
const fill = new THREE.DirectionalLight(0xffffff, 0.35);
fill.position.set(-10, 8, 6);
scene.add(fill);
const spot = new THREE.SpotLight(0xfffaf2, 2.6, 0, 0.62, 0.85, 0);         // the light from above
spot.position.set(0, 18, 5);
spot.castShadow = true;
spot.shadow.mapSize.set(2048, 2048);
spot.shadow.camera.near = 6;
spot.shadow.camera.far = 40;
spot.shadow.bias = -0.0004;
spot.shadow.normalBias = 0.02;
scene.add(spot, spot.target);
const wash = new THREE.SpotLight(0xffffff, 1.8, 0, 0.5, 1, 0);             // the bright patch on the back wall
wash.position.set(0, 13, 6);
wash.target.position.set(0, 7, -14);
scene.add(wash, wash.target);

// the floor: polished marble that mirrors the room. Each frame the scene is drawn once from a camera reflected
// under the floor (into mirror.target), and the floor blends that picture in softly.
const mirror = { target: new THREE.WebGLRenderTarget(2, 2), camera: new THREE.PerspectiveCamera(), matrix: new THREE.Matrix4() };
const BIAS = new THREE.Matrix4().set(0.5, 0, 0, 0.5, 0, 0.5, 0, 0.5, 0, 0, 0.5, 0.5, 0, 0, 0, 1);
const floorSurface = new THREE.MeshStandardMaterial({ color: 0xffffff, map: marble(190, 5), roughness: 0.3, metalness: 0.05, envMapIntensity: 0.8 });
floorSurface.onBeforeCompile = shader => {
  shader.uniforms.mirrorMap = { value: mirror.target.texture };
  shader.uniforms.mirrorMatrix = { value: mirror.matrix };
  shader.uniforms.mirrorStrength = { value: 0.38 };
  shader.vertexShader = "uniform mat4 mirrorMatrix;\nvarying vec4 vMirror;\n" + shader.vertexShader.replace(
    "#include <project_vertex>", "#include <project_vertex>\n\tvMirror = mirrorMatrix * modelMatrix * vec4( transformed, 1.0 );");
  shader.fragmentShader = "uniform sampler2D mirrorMap;\nuniform float mirrorStrength;\nvarying vec4 vMirror;\n" + shader.fragmentShader.replace(
    "#include <tonemapping_fragment>",
    "vec4 seen = texture2DProj( mirrorMap, vMirror );\n\tgl_FragColor.rgb = mix( gl_FragColor.rgb, seen.rgb, mirrorStrength * seen.a );\n#include <tonemapping_fragment>");
};
const floor = new THREE.Mesh(new THREE.CircleGeometry(30, 96), floorSurface);
floor.rotation.x = -Math.PI / 2;
floor.receiveShadow = true;
hideFromMirror(floor);
scene.add(floor);
const grid = new THREE.PolarGridHelper(11.4, 20, 5, 72, 0x9a9b9e, 0xa5a6a9);   // faint joints between the marble slabs
grid.material.transparent = true;
grid.material.opacity = 0.3;
grid.position.y = 0.01;
hideFromMirror(grid);
scene.add(grid);

function renderMirror(width, height) {
  const ratio = renderer.getPixelRatio() * 0.5;                              // half resolution: cheaper and slightly soft
  const w = Math.max(2, Math.floor(width * ratio)), h = Math.max(2, Math.floor(height * ratio));
  if (mirror.target.width !== w || mirror.target.height !== h) mirror.target.setSize(w, h);
  const eye = mirror.camera;
  eye.copy(camera);
  eye.layers.disable(NO_MIRROR);
  eye.position.y *= -1;
  eye.up.set(0, 1, 0);
  eye.lookAt(0, -1.1, 0);
  eye.updateMatrixWorld();
  mirror.matrix.copy(BIAS).multiply(eye.projectionMatrix).multiply(eye.matrixWorldInverse);
  renderer.shadowMap.autoUpdate = false;                                     // reuse the shadows from the main view
  renderer.setRenderTarget(mirror.target);
  renderer.clear();
  renderer.render(scene, eye);
  renderer.setRenderTarget(null);
  renderer.shadowMap.autoUpdate = true;
}
const wall = new THREE.Mesh(new THREE.CylinderGeometry(14, 14, 14, 120, 1, true, Math.PI / 2, Math.PI),   // light grey wall behind the room
  new THREE.MeshStandardMaterial({ color: 0xffffff, map: concrete(228, 6, 2), roughness: 0.95, envMapIntensity: 0.5,
                                   emissive: 0xd8d8d6, emissiveIntensity: 0.32, side: THREE.BackSide, fog: false }));
wall.position.y = 7;
wall.receiveShadow = true;
scene.add(wall);
const COLUMN = (() => {                                                      // a soft vertical band of light
  const board = document.createElement("canvas");
  board.width = 64;
  board.height = 256;
  const pen = board.getContext("2d"), across = pen.createLinearGradient(0, 0, 64, 0);
  across.addColorStop(0, "rgba(255,248,236,0)");
  across.addColorStop(0.5, "rgba(255,248,236,1)");
  across.addColorStop(1, "rgba(255,248,236,0)");
  pen.fillStyle = across;
  pen.fillRect(0, 0, 64, 256);
  pen.globalCompositeOperation = "destination-in";                          // fade out at the top and bottom
  const down = pen.createLinearGradient(0, 0, 0, 256);
  down.addColorStop(0, "rgba(0,0,0,0)");
  down.addColorStop(0.2, "rgba(0,0,0,1)");
  down.addColorStop(0.85, "rgba(0,0,0,1)");
  down.addColorStop(1, "rgba(0,0,0,0)");
  pen.fillStyle = down;
  pen.fillRect(0, 0, 64, 256);
  const texture = new THREE.CanvasTexture(board);
  texture.colorSpace = THREE.SRGBColorSpace;
  return texture;
})();
for (let i = 1; i < 10; i++) {                                              // light columns along the wall
  const a = Math.PI / 2 + (i / 10) * Math.PI;
  const band = new THREE.Mesh(new THREE.PlaneGeometry(1.3, 12),
    new THREE.MeshBasicMaterial({ map: COLUMN, transparent: true, opacity: 0.6, depthWrite: false, fog: false }));
  band.position.set(Math.sin(a) * 13.85, 6.5, Math.cos(a) * 13.85);
  band.lookAt(0, 6.5, 0);
  scene.add(band);
}

const solid = (color, extra) => new THREE.MeshStandardMaterial({ color, roughness: 0.45, metalness: 0.05, ...extra });
const glow = (color, opacity = 1) => new THREE.MeshBasicMaterial({ color, transparent: opacity < 1, opacity });
const STONE = solid(0xebe9e4, { roughness: 0.4 });

function piece(geometry, material, x = 0, y = 0, z = 0, parent) {
  const mesh = new THREE.Mesh(geometry, material);
  mesh.position.set(x, y, z);
  parent.add(mesh);
  return mesh;
}

// a dark name tag with a pointer: the name in bold capitals in the agent's colour, the job underneath in white
const NAME_FONT = "Oswald, Bahnschrift, 'Arial Narrow', Impact, sans-serif";
function label(name, engine, color) {
  const board = document.createElement("canvas");
  board.width = 512;
  board.height = 150;
  const pen = board.getContext("2d");
  const ENGINE_FONT = `500 27px ${NAME_FONT}`;
  const title = name.toUpperCase();
  pen.font = ENGINE_FONT;
  const under = pen.measureText(engine).width;
  pen.font = `600 46px ${NAME_FONT}`;
  const wide = Math.min(508, Math.max(pen.measureText(title).width, under, 180) + 44), left = (512 - wide) / 2;
  pen.beginPath();
  if (pen.roundRect) pen.roundRect(left, 4, wide, 116, 16); else pen.rect(left, 4, wide, 116);
  pen.moveTo(242, 119); pen.lineTo(256, 140); pen.lineTo(270, 119);            // pointer
  pen.fillStyle = "rgba(24,26,30,0.95)";
  pen.fill();
  pen.lineWidth = 4;
  pen.strokeStyle = color;
  pen.globalAlpha = 0.8;
  pen.stroke();
  pen.globalAlpha = 1;
  pen.textAlign = "center";
  pen.shadowColor = color;
  pen.shadowBlur = 8;
  pen.fillStyle = color;
  pen.fillText(title, 256, 58, wide - 30);
  pen.shadowBlur = 0;
  pen.font = ENGINE_FONT;
  pen.fillStyle = "#f2f3f5";
  pen.fillText(engine, 256, 100, wide - 30);
  const texture = new THREE.CanvasTexture(board);
  texture.colorSpace = THREE.SRGBColorSpace;
  const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: texture, transparent: true, depthWrite: false, fog: false }));
  sprite.scale.set(3.5, 3.5 * 150 / 512, 1);
  hideFromMirror(sprite);
  return sprite;
}

// a person seated at a desk: white round head with small black eyes, a suit (the coat in the agent's colour,
// or black for Nexus), white shirt, dark tie, charcoal trousers and black shoes
function figure(id) {
  const color = COLORS[id], z = SIT_Z, black = id === "supervisor";
  const body = new THREE.Group();
  const cloth = solid(black ? 0x17191c : tint(color, 0.78, 0x1b1d22), { roughness: 0.72 });   // coat
  const lapel = solid(black ? 0x0e0f11 : tint(color, 0.45, 0x1b1d22), { roughness: 0.6 });
  const shirt = solid(0xf4f3ef, { roughness: 0.6 }), tie = solid(0x202328, { roughness: 0.45 });
  const pants = solid(0x2a2d33, { roughness: 0.8 });
  const shoe = solid(0x16171a, { roughness: 0.35, metalness: 0.2 });
  piece(new THREE.CapsuleGeometry(0.29, 0.38, 8, 20), cloth, 0, SEAT + 0.44, z, body);                     // coat
  piece(new THREE.CylinderGeometry(0.13, 0.15, 0.1, 18), shirt, 0, SEAT + 0.9, z, body);                   // collar
  piece(new THREE.BoxGeometry(0.17, 0.3, 0.03), shirt, 0, SEAT + 0.64, z + 0.262, body).rotation.x = -0.3; // shirt front
  piece(new THREE.BoxGeometry(0.075, 0.06, 0.04), tie, 0, SEAT + 0.78, z + 0.24, body).rotation.x = -0.4;  // knot
  piece(new THREE.BoxGeometry(0.055, 0.32, 0.025), tie, 0, SEAT + 0.58, z + 0.287, body).rotation.x = -0.2; // tie
  for (const side of [-1, 1]) {
    const flap = piece(new THREE.BoxGeometry(0.06, 0.34, 0.03), lapel, side * 0.095, SEAT + 0.62, z + 0.272, body);  // lapels
    flap.rotation.set(-0.25, 0, side * 0.32);
  }
  for (const y of [0.36, 0.24]) piece(new THREE.SphereGeometry(0.02, 10, 8), lapel, 0, SEAT + y, z + 0.293, body); // buttons
  for (const side of [-0.13, 0.13]) {
    piece(new THREE.CapsuleGeometry(0.1, 0.36, 4, 12), pants, side, SEAT + 0.1, z + 0.2, body).rotation.x = Math.PI / 2;  // thighs
    piece(new THREE.CapsuleGeometry(0.09, 0.4, 4, 12), pants, side, (SEAT + FLOOR) / 2 + 0.06, z + 0.4, body);           // shins
    piece(new THREE.BoxGeometry(0.15, 0.08, 0.26), shoe, side, FLOOR + 0.04, z + 0.46, body);                            // shoes
  }
  const head = piece(new THREE.SphereGeometry(0.3, 28, 20), solid(0xf4f3f0, { roughness: 0.3 }), 0, SEAT + 1.2, z, body);
  for (const side of [-0.09, 0.09]) {                                       // small black eyes with a white outline
    const eye = piece(new THREE.SphereGeometry(0.02, 16, 12), glow(0x0b0b0c), side, 0.03, 0.29, head);
    piece(new THREE.TorusGeometry(0.024, 0.006, 8, 28), glow(0xffffff), 0, 0, 0.003, eye);
  }
  const arms = [-0.37, 0.37].map(side => {                       // pivot at the shoulder so the hands reach the keyboard
    const shoulder = new THREE.Group();
    shoulder.position.set(side, SEAT + 0.7, z);
    body.add(shoulder);
    piece(new THREE.CapsuleGeometry(0.085, 0.42, 4, 12), cloth, 0, -0.3, 0, shoulder);                         // sleeve
    piece(new THREE.CylinderGeometry(0.088, 0.088, 0.05, 14), shirt, 0, -0.49, 0, shoulder);                    // cuff
    piece(new THREE.SphereGeometry(0.075, 12, 10), solid(0xf4f3f0, { roughness: 0.3 }), 0, -0.57, 0, shoulder);   // hand
    return shoulder;
  });
  return { body, head, arms };
}

// a white plinth with a neon ring (and soft glow) in the given colour; returns the ring that pulses
function plinth(radius, color, parent) {
  piece(new THREE.CylinderGeometry(radius - 0.1, radius, FLOOR, 72), STONE, 0, FLOOR / 2, 0, parent);
  const ring = piece(new THREE.TorusGeometry(radius - 0.08, 0.035, 10, 120), glow(color, 0.85), 0, FLOOR, 0, parent);
  ring.rotation.x = Math.PI / 2;
  for (const [grow, tube, opacity, y] of [[-0.05, 0.11, 0.2, FLOOR], [0.07, 0.04, 0.9, 0.02]]) {
    piece(new THREE.TorusGeometry(radius + grow, tube, 10, 120), glow(color, opacity), 0, y, 0, parent).rotation.x = Math.PI / 2;
  }
  const half = (radius + 0.07) / 0.8;                                        // the pool's brightest band sits under the floor ring
  const pool = piece(new THREE.PlaneGeometry(half * 2, half * 2), new THREE.MeshBasicMaterial({
    map: POOL, color, transparent: true, opacity: 0.6, depthWrite: false }), 0, 0.012, 0, parent);
  pool.rotation.x = -Math.PI / 2;
  hideFromMirror(pool);
  return ring;
}

const GOLD_GLOW = new THREE.Color(0xffc94a);
const people = {};
function build(info) {
  const { id, name, engine } = info;
  const group = new THREE.Group();
  const boss = id === "supervisor";
  const { body, head, arms } = figure(id);
  let ring, screens, turntable = null;
  if (boss) {                                    // Nexus at the judge's bench, on a large plinth with a gold ring
    const dais = new THREE.Group(), back = -0.55;  // the whole dais turns to face whoever Nexus is talking with
    dais.scale.setScalar(1.4);
    group.add(dais);
    ring = plinth(1.6, GOLD_GLOW, dais);
    const pointer = piece(new THREE.CircleGeometry(0.13, 3), glow(GOLD_GLOW), 0, FLOOR + 0.006, 1.3, dais);   // gold arrow
    pointer.rotation.set(-Math.PI / 2, 0, -Math.PI / 2);
    const bench = judgeBench(css(id), back);
    dais.add(bench.group);
    body.position.z = back;
    dais.add(body);
    screens = bench.screens;
    turntable = dais;
  } else {                                       // every other agent at a white desk with a computer
    const angle = THREE.MathUtils.degToRad(ANGLES[id]);
    group.position.set(Math.cos(angle) * 7.2, 0, Math.sin(angle) * 7.2);
    ring = plinth(1.55, light(id), group);
    body.rotation.y = Math.atan2(-group.position.x, -group.position.z);        // face the supervisor
    const pc = computer(css(id), id === "human_review" ? 2 : 1);
    pc.desk.rotation.y = body.rotation.y;
    group.add(pc.desk, body);
    screens = pc.screens;
  }
  const lift = body.position.y;
  const tag = label(name, engine, css(id));
  tag.position.y = boss ? 4.0 : 3.05;
  group.add(tag);
  const sparks = new THREE.Group();            // circle the agent while it works
  for (let i = 0; i < 6; i++) piece(new THREE.BoxGeometry(0.11, 0.11, 0.11), glow(light(id)), 0, 0, 0, sparks);
  sparks.visible = false;
  group.add(sparks);
  group.traverse(part => {
    if (part.isMesh && part.material.isMeshStandardMaterial) part.castShadow = part.receiveShadow = true;
  });
  scene.add(group);

  let link = null;
  if (!boss) {
    const line = new THREE.BufferGeometry().setFromPoints(arc(new THREE.Vector3(), group.position).getPoints(40));
    link = new THREE.Line(line, new THREE.LineBasicMaterial({ color: light(id), transparent: true, opacity: 0.35 }));
    scene.add(link);
  }
  people[id] = { ...info, group, body, head, arms, ring, sparks, screens, link, lift, turntable, facing: 0, working: false, talking: 0,
                 rest: boss ? -0.85 : -0.7, glowIdle: 0.85, bob: 0.4, phase: Math.random() * 7 };
}

function arc(from, to) {
  const a = from.clone().setY(2.1), b = to.clone().setY(2.1);
  const middle = a.clone().add(b).multiplyScalar(0.5).setY(4.6);
  return new THREE.QuadraticBezierCurve3(a, middle, b);
}


// ------------------------------------------------------------------ state of each person, from real events

const STATUS_TEXT = { idle: "Idle", queued: "Queued", working: "Working", completed: "Done", failed: "Failed",
                      waiting: "Waiting", awaiting_review: "Human approval needed", skipped: "Skipped" };
// what a working agent is really doing, taken from the last real event it emitted (never from a timer)
const PHASE_TEXT = { retrieving: "Retrieving sources", generating: "Thinking / generating", verifying: "Verifying" };
const flying = [], bubbles = [];
const FAIL = new THREE.Color(0xff5a4d), AMBER = new THREE.Color(0xffb020);

function fresh(person) {
  Object.assign(person, { status: "idle", since: null, duration: null, evidence: null, task: "", error: "", working: false,
                          phase: "", activity: "" });
}

// turn Nexus's dais towards someone (the dais faces +z when its angle is 0, which is towards "You")
function face(person) {
  const nexus = people.supervisor;
  if (!nexus || !nexus.turntable) return;
  const want = Math.atan2(person.group.position.x, person.group.position.z);
  let step = want - nexus.facing;
  step = Math.atan2(Math.sin(step), Math.cos(step));          // the short way round
  nexus.facing += step;
}

// a glowing ball travelling between two stations: only for real handoffs (and the question, the answer and a review hold)
function fly(from, to, animate) {
  if (!animate || !renderer || !from.group || !to.group) return;
  from.talking = performance.now() + 900;
  const orb = new THREE.Mesh(new THREE.SphereGeometry(0.17, 16, 12), glow(light(from.id)));
  const tail = [1, 2, 3, 4].map(i => new THREE.Mesh(new THREE.SphereGeometry(0.15 - i * 0.025, 10, 8), glow(light(from.id), 0.55 - i * 0.11)));
  scene.add(orb, ...tail);
  flying.push({ orb, tail, curve: arc(from.group.position, to.group.position), start: performance.now() });
}

function bubble(person, text, animate) {
  if (!animate || !renderer || !text) return;
  for (let i = bubbles.length - 1; i >= 0; i--) if (bubbles[i].person === person) bubbles.splice(i, 1)[0].node.remove();
  const node = document.createElement("div");
  node.className = "bubble";
  const who = document.createElement("b");
  who.textContent = person.name;
  who.style.color = css(person.id);
  node.append(who, document.createTextNode(text.length > 130 ? text.slice(0, 128) + "…" : text));
  $("bubbles").append(node);
  bubbles.push({ node, person, until: performance.now() + 3600 });
}

const seconds = ms => ms < 950 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(ms < 10000 ? 1 : 0)} s`;

function write(from, to, text, meta, kind) {
  const line = document.createElement("div");
  line.className = "line" + (kind ? " " + kind : "");
  line.style.borderLeft = `3px solid ${css(from.id)}`;
  const who = document.createElement("div");
  who.className = "who";
  who.textContent = from.name;
  who.style.color = css(from.id);
  if (to) {
    const target = document.createElement("span");
    target.className = "to";
    target.textContent = ` → ${to.name}`;
    who.append(target);
  }
  const body = document.createElement("div");
  body.textContent = text;
  line.append(who, body);
  if (meta) {
    const small = document.createElement("div");
    small.className = "meta";
    small.textContent = meta;
    line.append(small);
  }
  $("log").append(line);
  $("log").scrollTop = $("log").scrollHeight;
  return line;
}

function applyEvent(ev, animate) {
  const type = ev.event_type, d = ev.data || {}, person = people[ev.agent_id];
  const live = animate && state.synced;                               // history before the sync marker is shown without animation
  const text = [ev.task_summary, d.output_summary].filter(Boolean).join(" · ");
  const meta = [ev.model_name, ev.duration != null ? seconds(ev.duration) : "", ev.evidence_count != null ? `${ev.evidence_count} source(s)` : "",
                d.tool ? `tool: ${d.tool}` : ""].filter(Boolean).join(" · ");
  if (!person) return;                                                // an agent this room has no desk for
  if (type === "handoff") {
    const to = people[d.to];
    if (!to) return;
    fly(person, to, live);
    if (person.id === "supervisor" || to.id === "supervisor") face(person.id === "supervisor" ? to : person);
    write(person, to, ev.task_summary || "Handoff", d.evidence_count != null ? `${d.evidence_count} source(s)` : "");
    return;
  }
  if (type === "run_queued") {
    person.status = "queued";
    setState("Queued: waiting for a free execution slot.");
    write(person, null, ev.task_summary, "");
    paintRoster();
    return;
  }
  if (type === "run_started") {
    people.user.status = "completed";
    fly(people.user, person, live);
    write(people.user, person, d.question || ev.task_summary, "");
    bubble(people.user, d.question || "", live);
    face(people.user);
  }
  if (type === "answer_token") {                                      // the answer being written, token by token (real model output)
    person.phase = "generating";
    person.status = "working";
    person.working = true;
    person.activity = "writing the answer: " + ((d.offset || 0) + (d.text || "").length) + " characters";
    paintRoster();
    return;
  }
  if (type === "model_token") {                                       // real generation progress: roster only, no log line
    person.phase = "generating";
    person.activity = d.tokens_generated + " tokens generated";
    paintRoster();
    return;
  }
  if (type === "model_started") { person.phase = "generating"; person.activity = d.attempt > 1 ? "retry " + d.attempt + ": " + (d.error || "invalid output") : "model call started"; }
  if (type === "retrieval_completed") { person.phase = "retrieving"; person.activity = "retrieved " + ev.evidence_count + " source(s)"; }
  if (type === "verification_completed") { person.phase = "verifying"; person.activity = ev.task_summary; }
  if (type === "started" && /_research$/.test(ev.agent_id)) person.phase = "retrieving";
  if (type === "started" && ev.agent_id === "citation_checker") person.phase = "verifying";
  if (ev.status !== "working") person.phase = "";
  if (ev.status === "skipped") person.activity = ev.task_summary || "not needed for this question";
  if (ev.status === "failed") person.activity = d.error || ev.error_details || "failed";
  if (ev.status !== person.status) {
    person.status = ev.status;
    if (ev.status === "working") person.since = state.synced ? performance.now() : null;
  }
  if (type === "human_review_required") {                                   // the answer is held; the compliance agent itself is finished
    person.status = "completed";
    const lawyer = people.human_review;
    if (lawyer) {
      lawyer.status = "awaiting_review";
      lawyer.task = ev.task_summary;
      fly(person, lawyer, live);
      bubble(lawyer, "Human review required", live);
    }
  } else if (type === "review_decided" && people.human_review) {
    people.human_review.status = "completed";
    people.human_review.task = ev.task_summary;
  }
  if (ev.duration != null) person.duration = ev.duration;
  if (ev.evidence_count != null) person.evidence = ev.evidence_count;
  if (ev.model_name) person.model = ev.model_name;
  if (ev.status === "working") person.error = "";
  if (d.error) person.error = d.error;
  person.task = ev.task_summary || person.task;
  person.working = person.status === "working";
  write(person, null, d.error ? `${ev.task_summary}: ${d.error}` : text, meta, ev.status === "failed" ? "failed" : "");
  bubble(person, d.error || d.output_summary || ev.task_summary, live);
  if (type === "run_awaiting_review") { setState("Held for a human lawyer's decision."); showResult(); }
  if (type === "run_completed" || type === "run_failed" || type === "run_cancelled") {
    state.finished = true;
    settleUnreached();
    if (type === "run_completed" && d.run_status !== "declined") fly(person, people.user, live);
    setState(type === "run_cancelled" ? "Run cancelled." : type === "run_failed" ? "Run failed." : d.run_status === "declined"
      ? "Run finished: the question was declined (no supporting law found)." : `Run finished in ${seconds(ev.duration || 0)}.`);
    showResult();
  }
  paintRoster();
}

// ------------------------------------------------------------------ the roster (status, model, timing, evidence)

const rosterRows = {};
function buildRoster() {
  const box = $("roster");
  box.replaceChildren();
  for (const id of Object.keys(people)) {
    const person = people[id];
    const row = document.createElement("div");
    row.className = "agent";
    const dot = document.createElement("i");
    dot.style.background = css(id);
    const name = document.createElement("b");
    name.textContent = person.name;
    name.style.color = css(id);
    const status = document.createElement("span");
    status.className = "status";
    const info = document.createElement("small");
    row.append(dot, name, status, info);
    box.append(row);
    rosterRows[id] = { row, status, info };
  }
}

function paintRoster() {
  const now = performance.now();
  for (const [id, cell] of Object.entries(rosterRows)) {
    const person = people[id];
    cell.row.dataset.status = person.status;
    cell.status.textContent = person.status === "working" && PHASE_TEXT[person.phase] ? PHASE_TEXT[person.phase]
                                                                                       : STATUS_TEXT[person.status] || person.status;
    const parts = [];
    if (id !== "user") {
      if (person.model) parts.push(person.model);
      else parts.push(person.kind === "llm" || person.kind === "hybrid" ? "model not used yet" : "code only, no model");
    }
    if (person.status === "working" && person.since != null) parts.push(seconds(now - person.since));
    else if (person.duration != null && id !== "user") parts.push(seconds(person.duration));
    if (person.evidence != null) parts.push(`${person.evidence} source(s)`);
    if (person.activity && ["working", "skipped", "failed", "awaiting_review"].includes(person.status)) parts.push(person.activity);
    cell.info.textContent = parts.join(" · ");
    cell.info.title = person.error || person.task || "";
  }
}

function setState(text) { $("state").textContent = text; }

// ------------------------------------------------------------------ opening a run: live stream, reconnection, replay

const state = { paused: false, runId: null, es: null, lastSeq: 0, synced: false, finished: false, replay: [], nextAt: 0, retry: null, mode: "idle", runs: [] };

const held = [];                                  // events received while the display is paused (the backend keeps running)
function setMode(mode, label) {
  const badge = $("mode");
  badge.dataset.mode = mode;
  badge.textContent = label;
  $("pause").disabled = !(mode === "live" || mode === "replay" || mode === "paused");
}
function settleUnreached() {
  // a finished run leaves nobody "waiting": agents that never started are shown as skipped with the reason
  for (const person of Object.values(people)) {
    if (person.id === "user" || !["idle", "queued", "waiting"].includes(person.status)) continue;
    person.status = "skipped";
    person.activity = person.activity || "not reached before the run ended";
  }
  paintRoster();
}
function setPaused(on) {
  state.paused = on;
  $("pause").textContent = on ? "Resume display" + (held.length ? " (" + held.length + " new)" : "") : "Pause display";
  if (!on) while (held.length) held.shift()();
  if (state.mode === "live") setMode(on ? "paused" : "live", on ? "Paused (backend still running)" : "Live");
  if (state.mode === "replay") setMode(on ? "paused" : "replay", on ? "Replay paused" : "Replay · recorded");
}

function clearStage() {
  held.length = 0;
  state.paused = false;
  $("pause").textContent = "Pause display";
  setMode("idle", "No run");
  clearTimeout(state.retry);
  if (state.es) { state.es.close(); state.es = null; }
  Object.assign(state, { replay: [], lastSeq: 0, synced: false, finished: false, mode: "idle" });
  for (const person of Object.values(people)) fresh(person);
  if (renderer) for (const flight of flying.splice(0)) scene.remove(flight.orb, ...flight.tail);
  for (const item of bubbles.splice(0)) item.node.remove();
  $("log").replaceChildren();
  if (people.user) face(people.user);
  paintRoster();
}

function openLive(runId, after = 0) {
  state.mode = "live";
  setMode("live", "Live");
  state.runId = runId;
  state.lastSeq = after;
  state.synced = after > 0;                                           // a resumed stream continues live
  setState(after ? "Reconnected: continuing the live run." : "Connecting to the run…");
  const es = new EventSource(`/api/agents/runs/${encodeURIComponent(runId)}/events?after=${after}`);
  state.es = es;
  es.onopen = () => { if (state.synced && !state.finished) setState("Live: showing the real run."); };
  es.addEventListener("agent", msg => {
    const ev = JSON.parse(msg.data);
    if (ev.seq <= state.lastSeq) return;                              // already shown (reconnect overlap)
    state.lastSeq = ev.seq;
    if (state.paused) { held.push(() => applyEvent(ev, true)); $("pause").textContent = "Resume display (" + held.length + " new)"; }
    else applyEvent(ev, true);
  });
  es.addEventListener("sync", () => {
    state.synced = true;
    if (!state.finished) setState("Live: showing the real run.");
    paintRoster();
  });
  es.addEventListener("end", () => { es.close(); state.es = null; state.finished = true; settleUnreached(); refreshRuns(); });
  es.onerror = () => {
    if (state.finished || state.runId !== runId) return;
    setState("Connection lost. Reconnecting…");
    if (es.readyState === EventSource.CLOSED) {                      // the browser gave up: resume by hand from the last event seen
      state.es = null;
      clearTimeout(state.retry);
      state.retry = setTimeout(() => { if (state.runId === runId && !state.finished) openLive(runId, state.lastSeq); }, 2000);
    }
  };
}

async function openReplay(runId) {
  clearStage();
  state.runId = runId;
  setState("Loading the recorded run…");
  try {
    const response = await fetch(`/api/agents/runs/${encodeURIComponent(runId)}?after=0`);
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const run = await response.json();
    state.mode = "replay";
    setMode("replay", "Replay · recorded");
    state.synced = true;
    let before = null;
    state.replay = run.events.map(ev => {                            // the real order and pacing, shortened
      const gap = before == null ? 400 : Math.min(Math.max((ev.timestamp - before) * 1000 * 0.4, 250), 1400);
      before = ev.timestamp;
      return { ev, gap };
    });
    state.nextAt = performance.now();
    setState(`Replaying a recorded run (${run.events.length} events).`);
  } catch (error) { setState(`Could not load the run: ${error.message}`); }
}

function play(now) {
  if (state.mode !== "replay" || state.paused || !state.replay.length || now < state.nextAt) return;
  const { ev, gap } = state.replay.shift();
  applyEvent(ev, true);
  state.nextAt = now + gap;
  if (!state.replay.length) {
    const runId = state.runId;
    setTimeout(() => { if (state.mode === "replay" && state.runId === runId) { settleUnreached(); setState("Replay finished. This was a recorded run, not a live one."); } }, gap);
  }
}

async function showResult(tries = 0) {
  const runId = state.runId;
  if (!runId) return;
  try {
    const run = await (await fetch(`/api/agents/runs/${encodeURIComponent(runId)}`)).json();
    if (runId !== state.runId) return;
    if (!run.result) { if (tries < 6) setTimeout(() => showResult(tries + 1), 1000); return; }
    if ($("log").querySelector(`[data-answer="${runId}"]`)) return;
    const answer = run.result.answer || "";
    const line = write(people.supervisor, people.user, answer.length > 1400 ? answer.slice(0, 1400) + "…" : answer,
      [run.result.status, `${(run.result.evidence || []).length} evidence item(s)`, run.result.elapsed_s != null ? `${run.result.elapsed_s} s` : ""]
        .filter(Boolean).join(" · "), "answer");
    line.dataset.answer = runId;
  } catch { /* the events are already shown; the answer text is a bonus */ }
}

// This browser's own random id, shared by the chat and the 3D room (same origin). The server lists a remote browser only
// the runs started under its id, so the room can follow a question asked in the chat through a tunnel as well.
let clientIdValue = "";
function clientId() {
  if (clientIdValue) return clientIdValue;
  try { clientIdValue = localStorage.getItem("lexcrew-client") || ""; } catch { /* private window */ }
  if (!clientIdValue) {
    clientIdValue = Array.from(crypto.getRandomValues(new Uint8Array(16)), b => b.toString(16).padStart(2, "0")).join("");
    try { localStorage.setItem("lexcrew-client", clientIdValue); } catch { /* kept for this page only */ }
  }
  return clientIdValue;
}
const listRuns = async () => {
  const response = await fetch("/api/agents/runs?limit=30", { headers: { "X-Client-Id": clientId() } });
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  return response.json();
};

async function refreshRuns() {
  try {
    const runs = await listRuns();
    state.runs = runs;
    const select = $("runs");
    select.replaceChildren(new Option("Recorded runs…", ""));
    for (const run of runs) {
      const when = new Date(run.started * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
      select.append(new Option(`${when} · ${run.status} · ${(run.question || run.run_id).slice(0, 48)}`, run.run_id));
    }
    if (state.runId) select.value = state.runId;
  } catch { /* the list is optional */ }
}

const ACTIVE = new Set(["queued", "running", "awaiting_review"]);
function openAny(runId) {
  const run = state.runs.find(r => r.run_id === runId);
  clearStage();
  history.replaceState(null, "", `?run=${encodeURIComponent(runId)}`);
  if (run && ACTIVE.has(run.status)) openLive(runId); else openReplay(runId);
}

// ------------------------------------------------------------------ camera and drawing

const QUALITY = {                // how hard the room works the GPU, so Ollama keeps the memory and compute it needs
  low:      { fps: 20, ratio: 1,   mirror: false, shadows: false },
  balanced: { fps: 30, ratio: 1.5, mirror: true,  shadows: true },
  high:     { fps: 60, ratio: 2,   mirror: true,  shadows: true },
};
let quality = localStorage.getItem("lexcrew-quality");
if (!QUALITY[quality]) quality = "balanced";
let resizeNeeded = true;
function applyQuality() {
  const q = QUALITY[quality];
  if (renderer) {
    renderer.setPixelRatio(Math.min(devicePixelRatio, q.ratio));
    spot.castShadow = q.shadows;
    resizeNeeded = true;
  }
  $("quality").textContent = `Graphics: ${quality}`;
}

let turn = 0, tilt = 0.58, distance = 22, spinning = !calm, drag = null;
canvas.addEventListener("pointerdown", e => { drag = [e.clientX, e.clientY]; canvas.setPointerCapture(e.pointerId); });
canvas.addEventListener("pointerup", () => { drag = null; });
canvas.addEventListener("pointercancel", () => { drag = null; });
canvas.addEventListener("pointermove", e => {
  if (!drag) return;
  turn -= (e.clientX - drag[0]) * 0.006;
  tilt = THREE.MathUtils.clamp(tilt + (e.clientY - drag[1]) * 0.004, 0.15, 1.35);
  drag = [e.clientX, e.clientY];
});
canvas.addEventListener("wheel", e => {
  e.preventDefault();
  distance = THREE.MathUtils.clamp(distance + e.deltaY * 0.012, 11, 34);
}, { passive: false });

const point = new THREE.Vector3();
let before = 0, lastDraw = 0, looping = false;
function frame(now) {
  if (document.hidden) { looping = false; return; }                   // nothing is drawn while the tab is hidden
  requestAnimationFrame(frame);
  play(now);
  const q = QUALITY[quality];
  const active = drag || flying.length || Object.values(people).some(p => p.working || p.status === "awaiting_review");
  if (now - lastDraw < 1000 / (active ? q.fps : Math.min(q.fps, 15)) - 2) return;
  lastDraw = now;
  draw(now, q);
}
function draw(now, q) {
  const view = $("view"), width = view.clientWidth, height = view.clientHeight;
  if (resizeNeeded) {
    resizeNeeded = false;
    renderer.setSize(width, height, false);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
  }
  const t = now / 1000, dt = Math.min((now - before) / 1000, 0.1);
  before = now;
  if (spinning && !drag) turn = Math.sin(t * 0.09) * 0.55;                  // sway, so the person stays in front
  const far = distance * Math.max(1, 1.35 / camera.aspect);
  camera.position.set(Math.sin(turn) * Math.cos(tilt) * far, Math.sin(tilt) * far, Math.cos(turn) * Math.cos(tilt) * far);
  camera.lookAt(0, 1.1, 0);

  for (const person of Object.values(people)) {
    const busy = person.working, talking = now < (person.talking || 0), status = person.status;
    person.body.position.y = person.lift + (calm ? 0 : Math.sin(t * (busy ? 6 : 1.6) + person.phase) * (busy ? 0.09 : 0.035) * person.bob);
    person.head.rotation.y = busy && !calm ? Math.sin(t * 3 + person.phase) * 0.45 : 0;
    person.arms[0].rotation.x = busy && !calm ? -0.9 + Math.sin(t * 13) * 0.35 : person.rest;      // typing
    person.arms[1].rotation.x = busy && !calm ? -0.9 + Math.cos(t * 13) * 0.35 : talking ? -1.2 : person.rest;
    // the neon ring shows the real status: pulsing while working, amber while a lawyer is needed, red when failed
    const ringColor = status === "failed" ? FAIL : status === "awaiting_review" ? AMBER : person.ringBase;
    if (!person.ring.material.color.equals(ringColor)) person.ring.material.color.copy(ringColor);
    person.ring.material.opacity = busy ? 0.7 + Math.sin(t * 7) * 0.3
      : status === "awaiting_review" ? 0.65 + Math.sin(t * 3) * 0.35
      : status === "queued" || status === "waiting" ? 0.55 + Math.sin(t * 2) * 0.2
      : status === "skipped" ? 0.25 : status === "completed" || status === "failed" ? 1 : person.glowIdle;
    person.sparks.visible = busy;
    for (const screen of person.screens) runScreen(screen, busy, dt, calm);
    if (person.turntable) {                       // ease round towards whoever Nexus is talking with
      const table = person.turntable;
      table.rotation.y = calm ? person.facing : table.rotation.y + (person.facing - table.rotation.y) * (1 - Math.exp(-dt * 4));
    }
    if (busy) person.sparks.children.forEach((spark, i) => {
      const a = t * 2.2 + (i / 6) * Math.PI * 2;
      spark.position.set(Math.cos(a) * 1.15, 1.5 + Math.sin(a * 2) * 0.35, Math.sin(a) * 1.15);
      spark.rotation.set(a, a, 0);
    });
    if (person.link) person.link.material.opacity = busy ? 0.9 : 0.35;
  }

  for (let i = flying.length - 1; i >= 0; i--) {
    const flight = flying[i], part = Math.min((now - flight.start) / 900, 1);
    flight.orb.position.copy(flight.curve.getPoint(part));
    flight.tail.forEach((dot, n) => dot.position.copy(flight.curve.getPoint(Math.max(part - (n + 1) * 0.035, 0))));
    if (part === 1) { scene.remove(flight.orb, ...flight.tail); flying.splice(i, 1); }
  }

  camera.updateMatrixWorld();
  for (let i = bubbles.length - 1; i >= 0; i--) {
    const { node, person, until } = bubbles[i];
    if (now > until) { node.remove(); bubbles.splice(i, 1); continue; }
    point.copy(person.group.position).setY(person.id === "supervisor" ? 4.5 : 3.5).project(camera);
    const half = node.offsetWidth / 2 + 6;
    node.style.left = `${THREE.MathUtils.clamp((point.x + 1) / 2 * width, half, width - half)}px`;
    node.style.top = `${THREE.MathUtils.clamp((1 - point.y) / 2 * height, node.offsetHeight + 48, height - 30)}px`;
  }
  if (q.mirror) renderMirror(width, height);
  renderer.render(scene, camera);
}

function startLoop() { if (!looping && renderer && !document.hidden) { looping = true; requestAnimationFrame(frame); } }
document.addEventListener("visibilitychange", startLoop);
new ResizeObserver(() => { resizeNeeded = true; }).observe($("view"));
canvas.addEventListener("webglcontextlost", e => { e.preventDefault(); setState("The graphics context was lost. Reload the page to restore the 3D view."); });

// ------------------------------------------------------------------ buttons, asking, starting up

$("spin").onclick = () => { spinning = !spinning; $("spin").textContent = spinning ? "Pause turning" : "Turn the room"; };
$("quality").onclick = () => {
  const names = Object.keys(QUALITY);
  quality = names[(names.indexOf(quality) + 1) % names.length];
  localStorage.setItem("lexcrew-quality", quality);
  applyQuality();
};
$("pause").onclick = () => setPaused(!state.paused);
$("newrun").onclick = () => { clearStage(); history.replaceState(null, "", location.pathname); setState("Ready. Ask a question to start a new live run."); $("box").focus(); };
$("replay").onclick = () => {
  const last = state.runId || (state.runs[0] && state.runs[0].run_id);
  if (!last) { setState("No run to replay yet. Ask a question first."); return; }
  openReplay(last);
};
$("runs").onchange = e => { if (e.target.value) openAny(e.target.value); };

$("form").onsubmit = async event => {
  event.preventDefault();
  const message = $("box").value.trim();
  if (!message) return;
  $("send").disabled = true;
  try {
    const response = await fetch("/api/agents/runs", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ query: message, client_id: clientId() }),
    });
    if (!response.ok) throw new Error(`the server answered ${response.status}`);
    const { run_id } = await response.json();
    $("box").value = "";
    clearStage();
    history.replaceState(null, "", `?run=${encodeURIComponent(run_id)}`);
    openLive(run_id);
    refreshRuns();
  } catch (error) { setState(`Could not start the run: ${error.message}`); }
  $("send").disabled = false;
  $("box").focus();
};

try {                                            // name plates are drawn once, so wait briefly for the fonts
  await Promise.race([Promise.all([document.fonts.load("600 46px Oswald"), document.fonts.load("500 27px Oswald")]),
                      new Promise(done => setTimeout(done, 1500))]);
} catch { /* offline: the fallback serif is fine */ }

let roster = [];
try {                                            // the real agent registry: ids, kinds, and the model each agent uses
  const response = await fetch("/api/agents/roster");
  if (response.ok) roster = await response.json();
} catch { /* the static names keep the room visible */ }
const byId = Object.fromEntries(roster.map(r => [r.id, r]));
for (const id of Object.keys(NAMES)) {
  const known = byId[id] || {};
  const info = rename({ id, name: known.name, role: known.role, kind: id === "user" ? "you" : known.kind || "", model: known.model || "" });
  if (renderer) build(info); else people[id] = { ...info, group: new THREE.Group() };
  const person = people[id];
  fresh(person);
  person.model = (info.kind === "llm" || info.kind === "hybrid") ? info.model : "";
  person.ringBase = renderer ? person.ring.material.color.clone() : null;
}
buildRoster();
paintRoster();
setInterval(paintRoster, 500);

if (!renderer) {                                 // no WebGL: the same live statuses as cards, no 3D
  document.querySelector(".stage").classList.add("nogl");
  $("view").append($("roster"));
  setInterval(() => play(performance.now()), 100);
} else {
  applyQuality();
  startLoop();
}
if (calm) $("spin").textContent = "Turn the room";

// A question asked in the chat starts a run in the backend. Follow it live as soon as it exists: the chat tab
// announces it (BroadcastChannel) and a short poll catches runs started anywhere else. Never fall back to an old
// recording while a live run exists; a run the user is already watching live is not interrupted.
let announced = new Set(state.runs.map(r => r.run_id));
async function followNewRuns() {
  try {
    const runs = await listRuns();
    state.runs = runs;
    const current = state.runs.find(r => r.run_id === state.runId);
    const watchingLive = state.mode === "live" && !state.finished && current && ACTIVE.has(current.status);
    const fresh = runs.filter(r => !announced.has(r.run_id)).sort((a, b) => a.started - b.started);
    for (const r of runs) announced.add(r.run_id);
    const target = fresh.reverse().find(r => ACTIVE.has(r.status));
    if (target && !watchingLive) openAny(target.run_id);
    else if (fresh.length) refreshRuns();
  } catch { /* the next poll retries */ }
}
setInterval(followNewRuns, 1500);
try {
  new BroadcastChannel("lexcrew-runs").onmessage = async msg => {
    const id = msg.data && msg.data.run_id;
    if (!id || id === state.runId) return;
    await followNewRuns();
    if (state.runId !== id && !(state.mode === "live" && !state.finished)) { await refreshRuns(); openAny(id); }
  };
} catch { /* no BroadcastChannel: polling still works */ }

await refreshRuns();
announced = new Set(state.runs.map(r => r.run_id));
const wantedRun = new URLSearchParams(location.search).get("run");
const running = state.runs.find(r => ACTIVE.has(r.status));
if (wantedRun) openAny(wantedRun);
else if (running) openAny(running.run_id);
else setState("Waiting for a question. Ask one here and watch the real agents work.");
