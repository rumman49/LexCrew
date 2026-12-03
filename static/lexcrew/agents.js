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
  renderer.shadowMap.autoUpdate = false;                 // redrawn only when something that casts a shadow has moved (see draw)
  // Rolls the whites off instead of clipping them and leaves the colours as they are. (ACES greyed the whites and AgX
  // washed out the coats in screenshots.) Lights are balanced for this curve; flat glows, screens and tags opt out.
  renderer.toneMapping = THREE.NeutralToneMapping;
  renderer.toneMappingExposure = 1;
} catch (error) {
  $("state").textContent = "This browser cannot draw 3D. The conversation is still listed on the right.";
}
const scene = new THREE.Scene();
const FOG_NEAR = 30, FOG_FAR = 62, FOG_REACH = 26, VIEW_FAR = 100;   // fog and far plane move back once the camera is further than FOG_REACH
scene.fog = new THREE.Fog(0x8a8a88, FOG_NEAR, FOG_FAR);
// near 1: nothing comes closer than about 2 units at the nearest zoom, and the depth buffer keeps screens apart from their frames
const camera = new THREE.PerspectiveCamera(42, 1, 1, VIEW_FAR);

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
scene.environmentIntensity = 0.75;             // with the hemisphere light this is the fill; kept below the key so shadows read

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

scene.add(new THREE.HemisphereLight(0xf6f6f4, 0x6a6a68, 1.0));
const fill = new THREE.DirectionalLight(0xffffff, 0.35);
fill.position.set(-10, 8, 6);
scene.add(fill);
const spot = new THREE.SpotLight(0xfffaf2, 3.2, 0, 0.62, 0.7, 0);          // the light from above: the key, and the only shadow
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
// The picture is half resolution with 4 samples (smooth edges, not blocks) and is redrawn on every second frame.
const MIRROR_STRENGTH = 0.38, mirrorStrength = { value: MIRROR_STRENGTH };   // 0 in a preset without the mirror
const mirror = { target: new THREE.WebGLRenderTarget(2, 2, { samples: 4 }), camera: new THREE.PerspectiveCamera(), matrix: new THREE.Matrix4(), tick: 0 };
const BIAS = new THREE.Matrix4().set(0.5, 0, 0, 0.5, 0, 0.5, 0, 0.5, 0, 0, 0.5, 0.5, 0, 0, 0, 1);
const floorSurface = new THREE.MeshStandardMaterial({ color: 0xffffff, map: marble(190, 5), roughness: 0.3, metalness: 0.05, envMapIntensity: 0.8 });
floorSurface.onBeforeCompile = shader => {
  shader.uniforms.mirrorMap = { value: mirror.target.texture };
  shader.uniforms.mirrorMatrix = { value: mirror.matrix };
  shader.uniforms.mirrorStrength = mirrorStrength;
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
grid.material.toneMapped = false;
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
  renderer.setRenderTarget(mirror.target);                                   // the shadows are the main view's (draw asks for new ones afterwards)
  renderer.clear();
  renderer.render(scene, eye);
  renderer.setRenderTarget(null);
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
    new THREE.MeshBasicMaterial({ map: COLUMN, transparent: true, opacity: 0.6, depthWrite: false, fog: false, toneMapped: false }));
  band.position.set(Math.sin(a) * 13.85, 6.5, Math.cos(a) * 13.85);
  band.lookAt(0, 6.5, 0);
  scene.add(band);
}

const solid = (color, extra) => new THREE.MeshStandardMaterial({ color, roughness: 0.45, metalness: 0.05, ...extra });
const glow = (color, opacity = 1) => new THREE.MeshBasicMaterial({ color, transparent: opacity < 1, opacity, toneMapped: false });
const STONE = solid(0xebe9e4, { roughness: 0.4 });

function piece(geometry, material, x = 0, y = 0, z = 0, parent) {
  const mesh = new THREE.Mesh(geometry, material);
  mesh.position.set(x, y, z);
  parent.add(mesh);
  return mesh;
}

// a dark name tag with a pointer: the name in bold capitals in the agent's colour, the job underneath in white
const NAME_FONT = "Oswald, Bahnschrift, 'Arial Narrow', Impact, sans-serif";
const TAG_WIDTH = 2.9, TAG_Y = 2.74, TAG_Y_BOSS = 3.72;   // world size and height of a tag: its pointer ends just above the head
const tags = [];                                 // every tag drawn so far, so a late web font can redraw them
// the tag is laid out on 512x150 and drawn at twice that, so the text stays sharp when the camera is close
function paintLabel(board, name, engine, color) {
  const pen = board.getContext("2d");
  pen.setTransform(board.width / 512, 0, 0, board.height / 150, 0, 0);
  pen.clearRect(0, 0, 512, 150);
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
  pen.fillStyle = color;                                                       // no glow blur: it smeared the name
  pen.fillText(title, 256, 58, wide - 30);
  pen.font = ENGINE_FONT;
  pen.fillStyle = "#f2f3f5";
  pen.fillText(engine, 256, 100, wide - 30);
}
function label(name, engine, color) {
  const board = document.createElement("canvas");
  board.width = 1024;
  board.height = 300;
  paintLabel(board, name, engine, color);
  const texture = new THREE.CanvasTexture(board);
  texture.colorSpace = THREE.SRGBColorSpace;
  if (renderer) texture.anisotropy = renderer.capabilities.getMaxAnisotropy();
  const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: texture, transparent: true, depthWrite: false, fog: false, toneMapped: false }));
  sprite.scale.set(TAG_WIDTH, TAG_WIDTH * 150 / 512, 1);
  hideFromMirror(sprite);
  tags.push({ board, texture, name, engine, color });
  return sprite;
}
// The tags are drawn once at startup, after waiting at most 1.5 s for the web font. If Oswald arrives later, draw them again.
if (document.fonts && document.fonts.addEventListener) document.fonts.addEventListener("loadingdone", event => {
  if (!tags.length || !event.fontfaces.some(face => /oswald/i.test(face.family))) return;
  for (const tag of tags) { paintLabel(tag.board, tag.name, tag.engine, tag.color); tag.texture.needsUpdate = true; }
});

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
    piece(new THREE.TorusGeometry(0.026, 0.011, 8, 28), glow(0xffffff), 0, 0, 0.003, eye);   // thick enough not to shimmer at a distance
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
    map: POOL, color, transparent: true, opacity: 0.6, depthWrite: false, toneMapped: false }), 0, 0.012, 0, parent);
  pool.rotation.x = -Math.PI / 2;
  hideFromMirror(pool);
  return ring;
}

const GOLD_GLOW = new THREE.Color(0xffc94a);
const people = {};
const crew = [];                                 // the same people as a list, filled by build(): the drawing loop reads it every frame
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
  tag.position.y = boss ? TAG_Y_BOSS : TAG_Y;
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
    link = new THREE.Line(line, new THREE.LineBasicMaterial({ color: light(id), transparent: true, opacity: 0.35, toneMapped: false }));
    scene.add(link);
  }
  // Only the body, the head, the arms, the sparks and Nexus's dais ever move. Every other part keeps the matrix it has
  // now, so the renderer does not rebuild about 800 unchanged matrices on every frame.
  const moves = new Set([body, head, ...arms, sparks, ...sparks.children, turntable]);
  group.traverse(part => {
    if (moves.has(part)) return;
    part.updateMatrix();
    part.matrixAutoUpdate = false;
  });
  people[id] = { ...info, group, body, head, arms, ring, sparks, screens, link, lift, turntable, facing: 0, working: false, talking: 0,
                 rest: boss ? -0.85 : -0.7, glowIdle: 0.85, bob: 0.4,
                 bobPhase: Math.random() * 7 };   // animation offset, a number set once; `phase` is the status text and is never used in maths
  crew.push(people[id]);
}

function arc(from, to) {
  const a = from.clone().setY(2.1), b = to.clone().setY(2.1);
  const middle = a.clone().add(b).multiplyScalar(0.5).setY(4.6);
  return new THREE.QuadraticBezierCurve3(a, middle, b);
}


// ------------------------------------------------------------------ state of each person, from real events

const STATUS_TEXT = { idle: "Idle", queued: "Queued", working: "Working", completed: "Done", failed: "Failed",
                      waiting: "Waiting", awaiting_review: "Human approval needed", skipped: "Skipped" };
// two statuses are told apart further (row attribute data-detail): an agent the question does not need, as opposed to
// one the run never reached; and an agent cut off by a cancelled or dead run, as opposed to one that failed by itself
const DETAIL_TEXT = { not_needed: "Not needed", stopped: "Stopped" };
const detailOf = person => person.status === "skipped" && person.unneeded ? "not_needed"
                         : person.status === "failed" && person.stopped ? "stopped" : "";
const LOG_MAX = 400;                               // the log keeps its newest lines; a long run must not grow the page without end
// what a working agent is really doing, taken from the last real event it emitted (never from a timer)
const PHASE_TEXT = { retrieving: "Retrieving sources", generating: "Thinking / generating", verifying: "Verifying" };
const flying = [], bubbles = [];
const FAIL = new THREE.Color(0xff5a4d), AMBER = new THREE.Color(0xffb020);

function fresh(person) {
  Object.assign(person, { status: "idle", since: null, duration: null, evidence: null, task: "", error: "", working: false,
                          phase: "", activity: "", unneeded: false, stopped: false });
}
function notNeeded(person, why) {
  Object.assign(person, { status: "skipped", unneeded: true, stopped: false, working: false, phase: "", activity: why });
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
  const looks = orbLooks(from.id);
  const orb = new THREE.Mesh(ORB_BALL, looks[0]);
  const tail = [1, 2, 3, 4].map(i => {
    const dot = new THREE.Mesh(ORB_DOT, looks[i]);
    dot.scale.setScalar(0.15 - i * 0.025);
    return dot;
  });
  scene.add(orb, ...tail);
  flying.push({ orb, tail, curve: arc(from.group.position, to.group.position), start: performance.now() });
}
// Every flight shares two sphere shapes and its sender's five materials, so a handoff allocates nothing on the GPU
// and taking a flight off the scene leaves nothing behind to dispose.
const ORB_BALL = new THREE.SphereGeometry(0.17, 16, 12), ORB_DOT = new THREE.SphereGeometry(1, 10, 8), ORB_LOOKS = {};
function orbLooks(id) {
  return ORB_LOOKS[id] || (ORB_LOOKS[id] = [glow(light(id)), ...[1, 2, 3, 4].map(i => glow(light(id), 0.55 - i * 0.11))]);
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
  const log = $("log");
  const near = log.scrollHeight - log.scrollTop - log.clientHeight < 80;      // follow only a reader who is at the bottom
  log.append(line);
  while (log.childElementCount > LOG_MAX) log.firstElementChild.remove();
  if (near) log.scrollTop = log.scrollHeight;
  return line;
}

function applyEvent(ev, animate) {
  if (!state.built) { state.early.push(() => applyEvent(ev, animate)); return; }      // asked before the desks exist: shown once they are built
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
  person.unneeded = person.stopped = false;
  if (ev.status === "skipped") {                     // "Not reached: …" is a run that ended early; anything else is the plan leaving it out
    person.activity = ev.task_summary || "not needed for this question";
    person.unneeded = !/^not reached/i.test(ev.task_summary || "");
  }
  if (ev.status === "failed") {                      // `interrupted`: still working when the run was cancelled or failed
    person.stopped = type === "interrupted" || type === "run_cancelled";
    person.activity = d.error || ev.error_details || (person.stopped && ev.task_summary) || "failed";
  }
  if (ev.status !== person.status) {
    person.status = ev.status;
    if (ev.status === "working") person.since = state.synced ? performance.now() : null;
  }
  // the lawyer's desk has no events of its own: it is needed only when compliance asks for a human review
  if (type === "completed" && ev.agent_id === "compliance" && people.human_review && people.human_review.status === "idle"
      && (d.requires_human_review === false || (d.requires_human_review == null && /human review not required/i.test(d.output_summary || "")))) {
    notNeeded(people.human_review, "compliance did not ask for a human lawyer");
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
  if (type === "run_awaiting_review") { endRun("awaiting_review"); setState("Held for a human lawyer's decision."); showResult(); }
  if (type === "run_completed" || type === "run_failed" || type === "run_cancelled") {
    endRun(type === "run_cancelled" ? "cancelled" : type === "run_failed" ? "failed" : d.run_status === "declined" ? "declined" : "completed");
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
    const detail = detailOf(person);
    cell.row.dataset.status = person.status;
    cell.row.dataset.detail = detail;
    cell.status.textContent = person.status === "working" && PHASE_TEXT[person.phase] ? PHASE_TEXT[person.phase]
                            : DETAIL_TEXT[detail] || STATUS_TEXT[person.status] || person.status;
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

// mode: idle | live | held (answer waiting for a lawyer) | finished | replay. result: how the run shown ended ("" while it runs).
// ticket changes whenever the stage is cleared, so an answer that arrives for an earlier run is dropped.
const state = { paused: false, runId: null, es: null, lastSeq: 0, synced: false, finished: false, replay: [], nextAt: 0, retry: null, mode: "idle", runs: [],
                result: "", replayStatus: "", cached: false, ticket: 0, misses: 0, built: false, early: [], offline: false, before: "" };
const LIVE = new Set(["queued", "running"]);       // a run held for review is not live: it must not keep the room from following
const RESULT_TEXT = { completed: "Completed", declined: "Declined", awaiting_review: "Awaiting review", failed: "Failed", cancelled: "Cancelled" };
const IDLE_TEXT = "Waiting for a question. Ask one here and watch the real agents work.";
const announced = new Set();                       // runs this page has already seen in the list
const missed = new Set();                          // runs that started while another one was being watched live
const watchingLive = () => state.mode === "live" && !state.finished;
const replayLabel = () => state.cached ? "Cached answer · replay" : "Replay · recorded";

const held = [];                                  // events received while the display is paused (the backend keeps running)
function setMode(mode, label) {
  const badge = $("mode");
  badge.dataset.mode = mode;
  badge.textContent = label;
  $("pause").disabled = !(mode === "live" || mode === "replay" || mode === "paused");
}
function settleUnreached(result = state.result, why = "") {
  // A run that is over leaves nobody waiting and nobody working. Agents that never started: not needed when the run
  // reached its end, skipped ("not reached") when it was cancelled or failed. An agent still working: done when the run
  // reached its end, stopped when it did not (cancelled, failed, or its server process died without a closing event).
  const reached = result === "completed" || result === "declined" || result === "awaiting_review";
  for (const person of Object.values(people)) {
    if (person.id === "user") continue;
    if (person.status === "working") {
      person.working = false;
      person.phase = "";
      if (reached) person.status = "completed";
      else Object.assign(person, { status: "failed", stopped: true,
                                   activity: why || (result === "cancelled" ? "stopped: the run was cancelled" : "stopped: the run ended before this step finished") });
    } else if (person.status === "idle" || person.status === "queued" || (person.status === "waiting" && result !== "awaiting_review")) {
      if (reached) notNeeded(person, person.activity || "not needed for this question");
      else Object.assign(person, { status: "skipped", unneeded: false, activity: person.activity || "not reached before the run ended" });
    }
  }
  paintRoster();
}
// The run shown is over, or held for a lawyer: everybody is closed out and the badge leaves "Live" for the real outcome.
// A replay keeps its own badge. Runs that started meanwhile are looked for at once.
function endRun(result, why = "") {
  state.result = result;
  state.finished = result !== "awaiting_review";
  settleUnreached(result, why);
  $("mode").dataset.result = result;
  if (state.mode === "live" || state.mode === "held") {
    state.mode = state.finished ? "finished" : "held";
    setMode(state.mode, RESULT_TEXT[result] || result);
  }
  setTimeout(followNewRuns, 0);
}
function setPaused(on) {
  state.paused = on;
  $("pause").textContent = on ? "Resume display" + (held.length ? " (" + held.length + " new)" : "") : "Pause display";
  if (!on) while (held.length) held.shift()();
  if (state.mode === "live") setMode(on ? "paused" : "live", on ? "Paused (backend still running)" : "Live");
  if (state.mode === "replay") setMode(on ? "paused" : "replay", on ? "Replay paused" : replayLabel());
}

function clearStage() {
  held.length = 0;
  state.paused = false;
  $("pause").textContent = "Pause display";
  setMode("idle", "No run");
  delete $("mode").dataset.result;
  delete $("mode").dataset.cached;
  clearTimeout(state.retry);
  if (state.es) { state.es.close(); state.es = null; }
  Object.assign(state, { replay: [], lastSeq: 0, synced: false, finished: false, mode: "idle", result: "", replayStatus: "", cached: false,
                         ticket: state.ticket + 1, misses: 0, early: [] });
  for (const person of Object.values(people)) fresh(person);
  if (renderer) for (const flight of flying.splice(0)) scene.remove(flight.orb, ...flight.tail);
  for (const item of bubbles.splice(0)) item.node.remove();
  $("log").replaceChildren();
  if (people.user) face(people.user);
  paintRoster();
}

const runUrl = (runId, after = 0) => `/api/agents/runs/${encodeURIComponent(runId)}?after=${after}`;
const NO_EVENTS = 1e9;                             // ?after= beyond any run: the summary and the result without the events

// The server could not be reached (or does not answer): said in the status line until a request succeeds again.
function offline() {
  if (!state.offline) { state.offline = true; state.before = $("state").textContent; }
  setState("Cannot reach the server. Retrying…");
}
function online() {
  if (!state.offline) return;
  state.offline = false;
  if ($("state").textContent.startsWith("Cannot reach the server")) setState(state.before && !state.before.startsWith("Loading") ? state.before : IDLE_TEXT);
  fillRoster();
}
function runMissing(runId) {
  state.finished = true;
  state.mode = "idle";
  setMode("idle", "No run");
  setState(`Run not found: the server has no run ${runId}.`);
}

// `resume` continues a stream that dropped: the badge and the mode (live, paused or held) stay as they are.
function openLive(runId, after = 0, resume = false) {
  if (!resume) {
    state.mode = "live";
    setMode("live", "Live");
  }
  state.runId = runId;
  state.lastSeq = after;
  state.synced = after > 0;                                           // a resumed stream continues live
  setState(after ? "Reconnected: continuing the live run." : "Connecting to the run…");
  const es = new EventSource(`/api/agents/runs/${encodeURIComponent(runId)}/events?after=${after}`);
  const ticket = state.ticket;
  const showLive = () => { if (state.mode === "live" && !state.finished) setState("Live: showing the real run."); };
  state.es = es;
  es.onopen = () => { state.misses = 0; if (state.synced) showLive(); };
  es.addEventListener("agent", msg => {
    let ev = null;
    try { ev = JSON.parse(msg.data); } catch { /* a damaged frame is skipped */ }
    if (!ev || ev.seq <= state.lastSeq) return;                       // already shown (reconnect overlap)
    state.lastSeq = ev.seq;
    if (state.paused) { held.push(() => applyEvent(ev, true)); $("pause").textContent = "Resume display (" + held.length + " new)"; }
    else applyEvent(ev, true);
  });
  es.addEventListener("sync", () => {
    state.synced = true;
    showLive();
    paintRoster();
  });
  es.addEventListener("end", msg => {
    es.close();
    state.es = null;
    let summary = {};
    try { summary = JSON.parse(msg.data) || {}; } catch { /* treated as a run that did not finish */ }
    const finish = () => {
      // No closing event was seen: the run's server process died before it could write one. The run's status says how it
      // is recorded (failed); whoever was still working is shown as stopped.
      if (!state.finished) {
        const result = summary.status === "error" ? "failed" : RESULT_TEXT[summary.status] && summary.status !== "awaiting_review" ? summary.status : "failed";
        endRun(result, "stopped: the run ended without finishing");
        setState(result === "failed" ? "Run ended without finishing: the server process that ran it stopped."
                                     : `Run ended (${RESULT_TEXT[result].toLowerCase()}).`);
      }
      followNewRuns();
    };
    if (state.paused) held.push(finish);                              // a paused display ends when it is resumed
    else if (!state.built) state.early.push(finish);                  // after the events that are waiting for the desks
    else finish();
  });
  es.onerror = async () => {
    if (state.finished || ticket !== state.ticket) return;
    setState("Connection lost. Reconnecting…");
    if (es.readyState !== EventSource.CLOSED || state.es !== es) return;      // still open: the browser reconnects by itself
    state.es = null;                                                  // the browser gave up: resume by hand from the last event seen
    let known = true;                                                 // unless the server says it has no such run
    try { known = (await fetch(runUrl(runId, NO_EVENTS))).status !== 404; } catch { /* unreachable: keep trying */ }
    if (ticket !== state.ticket || state.finished) return;
    if (!known) { runMissing(runId); return; }
    clearTimeout(state.retry);
    const wait = Math.min(2000 * 2 ** state.misses, 30000);           // 2 s, 4 s, 8 s … at most every 30 s
    state.misses += 1;
    state.retry = setTimeout(() => { if (ticket === state.ticket && !state.finished) openLive(runId, state.lastSeq, true); }, wait);
  };
}

// A recorded run, paced like the real one but shortened. `cached`: the chat answered this question from the answer cache,
// so no agent ran; the run shown is the earlier one that produced that answer.
function startReplay(run, cached) {
  state.mode = "replay";
  state.cached = cached;
  state.replayStatus = run.status;
  setMode("replay", replayLabel());
  if (cached) $("mode").dataset.cached = "1";
  state.synced = true;
  let before = null;
  state.replay = run.events.map(ev => {
    // token events only update a counter in the roster and write no line: they take no time of their own
    if (ev.event_type === "answer_token" || ev.event_type === "model_token") return { ev, gap: 0 };
    const gap = before == null ? 400 : Math.min(Math.max((ev.timestamp - before) * 1000 * 0.4, 250), 1400);
    before = ev.timestamp;
    return { ev, gap };
  });
  state.nextAt = performance.now();
  setState(cached ? `Cached answer: no agents ran for this question. Replaying the recorded run that produced it (${run.events.length} events).`
                  : `Replaying a recorded run (${run.events.length} events).`);
}

function play(now) {
  if (state.mode !== "replay" || state.paused || !state.replay.length || now < state.nextAt) return;
  let gap = 0;
  do {                                              // steps without a gap are shown together with the step after them
    const next = state.replay.shift();
    state.lastSeq = next.ev.seq;
    applyEvent(next.ev, true);
    gap = next.gap;
  } while (!gap && state.replay.length);
  state.nextAt = now + gap;
  if (!state.replay.length) {
    const ticket = state.ticket;
    setTimeout(() => { if (state.mode === "replay" && ticket === state.ticket) finishReplay(); }, gap);
  }
}

function finishReplay() {
  // a recording without a closing event (its process died) ends the way the server records it
  if (!state.result && RESULT_TEXT[state.replayStatus]) endRun(state.replayStatus, "stopped: the run ended without finishing");
  else if (state.result) settleUnreached();
  const how = { completed: "the run completed", declined: "the question was declined", awaiting_review: "the answer is held for a human lawyer",
                failed: "the run failed", cancelled: "the run was cancelled" }[state.result];
  setState(`Replay finished${how ? ` (${how})` : ""}. ` + (state.cached ? "The chat answer came from the cache; this recorded run produced it."
                                                                           : "This was a recorded run, not a live one."));
}

async function showResult(tries = 0) {
  const runId = state.runId, ticket = state.ticket;
  if (!runId) return;
  try {
    const run = await (await fetch(runUrl(runId, NO_EVENTS))).json();   // the events are already shown: only the result is asked for
    if (ticket !== state.ticket) return;
    if (!run.result) {                              // written a moment after the last event; a failed run never has one
      if (run.status !== "failed" && tries < 6) setTimeout(() => { if (ticket === state.ticket) showResult(tries + 1); }, 1000);
      return;
    }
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
// Throws an error with `unreachable` set when the server did not answer (network error, no answer in 10 s, or a 5xx).
const listRuns = async () => {
  let response;
  try {
    response = await fetch("/api/agents/runs?limit=30", { headers: { "X-Client-Id": clientId() }, signal: AbortSignal.timeout(10000) });
  } catch (error) { throw Object.assign(new Error("the server did not answer"), { unreachable: true }); }
  if (!response.ok) throw Object.assign(new Error(`HTTP ${response.status}`), { unreachable: response.status >= 500 });
  return response.json();
};

let runsShown = null;
function paintRuns() {                             // the list is redrawn only when it changed, so an open dropdown is left alone
  const select = $("runs"), key = state.runs.map(r => `${r.run_id} ${r.status}`).join("|");
  if (key !== runsShown) {
    runsShown = key;
    select.replaceChildren(new Option("Recorded runs…", ""));
    for (const run of state.runs) {
      const when = new Date(run.started * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
      select.append(new Option(`${when} · ${run.status} · ${(run.question || run.run_id).slice(0, 48)}`, run.run_id));
    }
  }
  const want = state.runId && state.runs.some(r => r.run_id === state.runId) ? state.runId : "";
  if (select.value !== want) select.value = want;
}

async function refreshRuns() {
  try {
    state.runs = await listRuns();
    online();
    paintRuns();
  } catch (error) { if (error.unreachable) offline(); }
}

// Opens a run the way the server says it stands now (asked for this run, not read from the cached list): a queued or
// running run is followed live; a run held for a lawyer is shown from its stream, where the decision will arrive, but
// does not count as live; every other run is replayed. `replay` asks for a paced replay of a held run; `cached` marks
// the run as the source of an answer the chat served from the cache.
async function openAny(runId, { cached = false, replay = false } = {}) {
  clearStage();
  const ticket = state.ticket;
  state.runId = runId;
  history.replaceState(null, "", `?run=${encodeURIComponent(runId)}${cached ? "&cached=1" : ""}`);
  setState("Loading the run…");
  try {
    const response = await fetch(runUrl(runId));
    if (ticket !== state.ticket) return;                              // another run was opened meanwhile: this one is dropped
    if (response.status === 404) { runMissing(runId); return; }
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const run = await response.json();
    if (ticket !== state.ticket) return;
    if (LIVE.has(run.status) || (run.status === "awaiting_review" && !replay && !cached)) openLive(runId);
    else startReplay(run, cached);
    paintRuns();
  } catch (error) { if (ticket === state.ticket) setState(`Could not load the run: ${error.message}`); }
}
const openReplay = runId => openAny(runId, { replay: true });

// ------------------------------------------------------------------ camera and drawing

const QUALITY = {                // how hard the room works the GPU, so Ollama keeps the memory and compute it needs
  low:      { fps: 20, ratio: 1,   mirror: false, shadows: false },
  balanced: { fps: 30, ratio: 1.5, mirror: true,  shadows: true },
  high:     { fps: 60, ratio: 2,   mirror: true,  shadows: true },
};
let quality = localStorage.getItem("lexcrew-quality");
if (!QUALITY[quality]) quality = "balanced";
let resizeNeeded = true;                           // draw() then sets the pixel ratio, the buffer size and the camera again
let shadowAt = -Infinity;                          // when the shadow map was last redrawn
function applyQuality() {
  const q = QUALITY[quality];
  if (renderer) {
    spot.castShadow = q.shadows;
    if (!q.shadows && spot.shadow.map) {             // a preset without shadows gives the shadow map's memory back
      spot.shadow.map.dispose();
      spot.shadow.map = null;
    }
    mirrorStrength.value = q.mirror ? MIRROR_STRENGTH : 0;   // without the mirror the floor must not show its last, frozen picture
    if (!q.mirror) mirror.target.setSize(2, 2);
    mirror.tick = 0;
    shadowAt = -Infinity;
    resizeNeeded = true;
  }
  $("quality").textContent = `Graphics: ${quality}`;
}
// browser zoom, or the window moving to another monitor, changes devicePixelRatio without resizing the view
function watchPixelRatio() {
  matchMedia(`(resolution: ${devicePixelRatio}dppx)`).addEventListener("change", () => { resizeNeeded = true; watchPixelRatio(); }, { once: true });
}
watchPixelRatio();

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

// The room is drawn at the preset's frame rate while something moves (an agent working, a flight, Nexus turning, a
// drag) and for WATCHED_MS after the user last moved, zoomed or typed, so the sway is smooth for someone using the
// page. Left alone it falls back to IDLE_FPS, so an unattended room does not take the GPU from Ollama.
const IDLE_FPS = 15, WATCHED_MS = 20000;
let attention = -Infinity, stirring = false;
const noteUser = () => { attention = performance.now(); };
for (const type of ["pointermove", "pointerdown", "wheel", "keydown"]) addEventListener(type, noteUser, { passive: true, capture: true });

const point = new THREE.Vector3();
let before = 0, lastDraw = 0, looping = false, contextLost = false, toolbarBottom = null;
function frame(now) {
  if (document.hidden || contextLost) { looping = false; return; }    // nothing is drawn while the tab is hidden or the context is gone
  requestAnimationFrame(frame);
  play(now);
  const q = QUALITY[quality];
  const active = drag || flying.length || stirring || crew.some(p => p.working);
  const fps = active || now - attention < WATCHED_MS ? q.fps : Math.min(q.fps, IDLE_FPS);
  if (now - lastDraw < 1000 / fps - 2) return;
  lastDraw = now;
  draw(now, q);
}
function draw(now, q) {
  const view = $("view"), width = view.clientWidth, height = view.clientHeight;
  if (!width || !height) return;                                            // a view with no size has nothing to draw
  if (renderer.getPixelRatio() !== Math.min(devicePixelRatio, q.ratio)) resizeNeeded = true;   // zoom or monitor change, even unannounced
  if (resizeNeeded) {
    resizeNeeded = false;
    const ratio = Math.min(devicePixelRatio, q.ratio);                      // again here: zoom and monitor changes alter devicePixelRatio
    if (renderer.getPixelRatio() !== ratio) renderer.setPixelRatio(ratio);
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
  // A narrow view pulls the camera back. Past FOG_REACH (further than any 16:9 or 16:10 window at the default zoom) the
  // fog and the far plane move back by the same amount, so the agents are not greyed out.
  const pulled = Math.max(0, far - FOG_REACH);
  scene.fog.near = FOG_NEAR + pulled;
  scene.fog.far = FOG_FAR + pulled;
  if (camera.far !== VIEW_FAR + pulled) { camera.far = VIEW_FAR + pulled; camera.updateProjectionMatrix(); }

  let moving = false;                                                       // does anything that casts a shadow move?
  for (const person of crew) {
    const busy = person.working, talking = now < (person.talking || 0), status = person.status;
    if (busy || talking) moving = true;
    const offset = Number.isFinite(person.bobPhase) ? person.bobPhase : 0;
    const rise = person.lift + (calm ? 0 : Math.sin(t * (busy ? 6 : 1.6) + offset) * (busy ? 0.09 : 0.035) * person.bob);
    const look = busy && !calm ? Math.sin(t * 3 + offset) * 0.45 : 0;
    if (Number.isFinite(rise)) person.body.position.y = rise;                // a non-finite transform would hide the whole figure
    if (Number.isFinite(look)) person.head.rotation.y = look;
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
    flight.curve.getPoint(part, flight.orb.position);                       // written in place: no new vector per frame
    flight.tail.forEach((dot, n) => flight.curve.getPoint(Math.max(part - (n + 1) * 0.035, 0), dot.position));
    if (part === 1) { scene.remove(flight.orb, ...flight.tail); flying.splice(i, 1); }
  }
  // The key light never moves, so its shadow map is redrawn only when a figure that casts a shadow has moved, at most
  // about 12 times a second, and once after start, a preset change or a resize.
  if (spot.castShadow && (shadowAt === -Infinity || (moving || flying.length) && now - shadowAt > 80)) {
    renderer.shadowMap.needsUpdate = true;
    shadowAt = now;
  }

  camera.updateMatrixWorld();
  if (bubbles.length) {
    // bubbles stay below the toolbar, however many rows it has now (it gains a row when the run list fills); measured
    // only while a bubble is shown
    const bar = view.querySelector(".top");
    toolbarBottom = bar ? bar.getBoundingClientRect().bottom - view.getBoundingClientRect().top : 48;
  }
  for (let i = bubbles.length - 1; i >= 0; i--) {
    const { node, person, until } = bubbles[i];
    if (now > until) { node.remove(); bubbles.splice(i, 1); continue; }
    point.copy(person.group.position).setY(person.id === "supervisor" ? 4.5 : 3.5).project(camera);
    const half = node.offsetWidth / 2 + 6;                                   // measured where it stands: near an edge it is narrower and taller
    node.style.left = `${THREE.MathUtils.clamp((point.x + 1) / 2 * width, half, width - half)}px`;
    node.style.top = `${THREE.MathUtils.clamp((1 - point.y) / 2 * height, node.offsetHeight + toolbarBottom + 8, height - 30)}px`;
  }
  // The floor reflection follows the slow sway: every second frame is enough, except while the user drags the room.
  if (q.mirror && (drag || mirror.tick++ % 2 === 0)) renderMirror(width, height);
  renderer.render(scene, camera);
}

function startLoop() { if (!looping && renderer && !document.hidden) { looping = true; requestAnimationFrame(frame); } }
document.addEventListener("visibilitychange", startLoop);
new ResizeObserver(() => { resizeNeeded = true; }).observe($("view"));
// A lost graphics context (driver reset, GPU memory pressure from a local model) is restored by the browser and three.js
// re-uploads everything; the loop only pauses meanwhile.
canvas.addEventListener("webglcontextlost", e => {
  e.preventDefault();
  contextLost = true;
  setState("The graphics context was lost. Restoring the 3D view…");
});
canvas.addEventListener("webglcontextrestored", () => {
  contextLost = false;
  applyQuality();                                   // shadows, mirror and pixel ratio again
  setState("3D view restored.");
  startLoop();
});

// ------------------------------------------------------------------ buttons, asking, starting up

$("spin").onclick = () => { spinning = !spinning; $("spin").textContent = spinning ? "Pause turning" : "Turn the room"; };
$("quality").onclick = () => {
  const names = Object.keys(QUALITY);
  quality = names[(names.indexOf(quality) + 1) % names.length];
  localStorage.setItem("lexcrew-quality", quality);
  applyQuality();
};
$("pause").onclick = () => setPaused(!state.paused);
// A choice made here is the user's: runs that started in the background meanwhile (`missed`) no longer take the room over.
$("newrun").onclick = () => { missed.clear(); clearStage(); history.replaceState(null, "", location.pathname); setState("Ready. Ask a question to start a new live run."); $("box").focus(); };
$("replay").onclick = () => {
  const last = state.runId || (state.runs[0] && state.runs[0].run_id);
  if (!last) { setState("No run to replay yet. Ask a question first."); return; }
  missed.clear();
  openReplay(last);                              // a run that is still going is opened live again, not as a partial recording
};
$("runs").onchange = e => { if (e.target.value) { missed.clear(); openAny(e.target.value); } };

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
    missed.clear();
    announced.add(run_id);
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

let roster = [], rosterKnown = false;
try {                                            // the real agent registry: ids, kinds, and the model each agent uses
  const response = await fetch("/api/agents/roster");
  if (response.ok) { roster = await response.json(); rosterKnown = true; }
  else if (response.status >= 500) offline();
} catch { offline(); /* the static names keep the room visible */ }
async function fillRoster() {                    // the server came back after the room was built without it: fill in kinds and models
  if (!state.built || rosterKnown) return;
  try {
    const response = await fetch("/api/agents/roster");
    if (!response.ok) return;
    for (const known of await response.json()) {
      const person = people[known.id];
      if (!person) continue;
      person.kind = known.kind || person.kind;
      if (!person.model && (known.kind === "llm" || known.kind === "hybrid")) person.model = known.model || "";
    }
    rosterKnown = true;
    paintRoster();
  } catch { /* the next recovery tries again */ }
}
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
state.built = true;
for (const early of state.early.splice(0)) early();          // events of a question asked while the room was still loading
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
// recording while a live run exists; a run the user is watching live is not interrupted, but a run that started
// meanwhile is opened as soon as the watched one is finished or held for review.
async function followNewRuns() {
  if (state.polling) return;                     // one request at a time: a stalled server must not pile up polls
  state.polling = true;
  try {
    const runs = await listRuns();
    state.runs = runs;                           // newest first
    online();
    paintRuns();
    const fresh = new Set(runs.filter(r => !announced.has(r.run_id)).map(r => r.run_id));
    for (const r of runs) announced.add(r.run_id);
    for (const r of runs) if (!LIVE.has(r.status)) missed.delete(r.run_id);
    const current = runs.find(r => r.run_id === state.runId);
    const watching = watchingLive() && (!current || LIVE.has(current.status));
    const waiting = runs.filter(r => LIVE.has(r.status) && r.run_id !== state.runId && (fresh.has(r.run_id) || missed.has(r.run_id)));
    if (waiting.length && !watching) { missed.delete(waiting[0].run_id); openAny(waiting[0].run_id); }
    else for (const r of waiting) missed.add(r.run_id);
  } catch (error) { if (error.unreachable) offline(); }
  state.polling = false;
}
try {
  new BroadcastChannel("lexcrew-runs").onmessage = msg => {
    const id = msg.data && msg.data.run_id;
    if (!id) return;
    if (msg.data.cached) {                       // the chat answered from the cache: no run started, so show the run that produced the answer
      if (!watchingLive()) openAny(id, { cached: true });
      return;
    }
    if (id === state.runId) return;
    announced.add(id);
    if (watchingLive()) missed.add(id); else openAny(id);
  };
} catch { /* no BroadcastChannel: polling still works */ }

await refreshRuns();
for (const r of state.runs) announced.add(r.run_id);
const asked = new URLSearchParams(location.search), wantedRun = asked.get("run");
const running = state.runs.find(r => LIVE.has(r.status));           // a run held for review is not picked: it would pin the room
if (wantedRun) openAny(wantedRun, { cached: asked.get("cached") === "1" });
else if (running) openAny(running.run_id);
else if (!state.offline) setState(IDLE_TEXT);
// the list is polled only while the tab is visible, and once when it becomes visible again
setInterval(() => { if (!document.hidden) followNewRuns(); }, 1500);
document.addEventListener("visibilitychange", () => { if (!document.hidden) followNewRuns(); });

// read-only handles for automated browser tests; nothing in the app reads this
window.__lexcrew = { state, people, renderer, camera, scene, applyEvent, quality: () => quality };
