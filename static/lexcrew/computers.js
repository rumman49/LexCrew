// Furniture for the agents' room.
//  - computer(): an agent's workstation: a white desk with a drawer unit, one or two monitors,
//    keyboard, mouse and a black office chair.
//  - judgeBench(): the supervisor's curved bench: dark front with gold trim and a gold scales emblem,
//    a white top with two laptops, a keyboard and a stack of law books, and a black executive chair.
// Each is built in its own frame: +z points away from the person sitting, who sits near the origin.
// Screens show lines of "work" in the owner's colour; they brighten and scroll while the owner is busy.
import * as THREE from "../vendor/three.module.js";

const WHITE_DESK = new THREE.MeshStandardMaterial({ color: 0xf3f2ef, roughness: 0.4 });
const SEAM = new THREE.MeshStandardMaterial({ color: 0xc9cacd, roughness: 0.5 });
const FRAME = new THREE.MeshStandardMaterial({ color: 0x222428, roughness: 0.35, metalness: 0.6 });
const KEYS = new THREE.MeshStandardMaterial({ color: 0x2f3237, roughness: 0.55, metalness: 0.3 });
const CHAIR = new THREE.MeshStandardMaterial({ color: 0x1c1d20, roughness: 0.6, metalness: 0.15 });
const LEATHER = new THREE.MeshStandardMaterial({ color: 0x151618, roughness: 0.45, metalness: 0.1 });
const CHROME = new THREE.MeshStandardMaterial({ color: 0x9a9ea3, roughness: 0.25, metalness: 0.9 });
const BENCH = new THREE.MeshStandardMaterial({ color: 0x1b1d21, roughness: 0.22, metalness: 0.35 });
const GOLD = new THREE.MeshStandardMaterial({ color: 0xd9a93a, roughness: 0.25, metalness: 1 });

export const FLOOR = 0.22;          // top of a plinth
export const SEAT = 0.72;           // top of a chair seat
export const SIT_Z = -0.1;          // where the person sits
const TOP = 1.0;                    // agent desk top height
const BENCH_TOP = FLOOR + 0.84;    // supervisor bench top height

function part(geometry, material, x, y, z, parent) {
  const mesh = new THREE.Mesh(geometry, material);
  mesh.position.set(x, y, z);
  mesh.castShadow = mesh.receiveShadow = true;
  parent.add(mesh);
  return mesh;
}

// a dark screen with rows of coloured and grey bars, like code or text; tiles vertically so it can scroll
function screenTexture(css) {
  const board = document.createElement("canvas");
  board.width = 256;
  board.height = 256;
  const pen = board.getContext("2d");
  pen.fillStyle = "#0e1a2b";
  pen.fillRect(0, 0, 256, 256);
  for (let y = 10; y < 256; y += 14) {
    let x = 12 + (Math.random() < 0.4 ? 14 : 0) + (Math.random() < 0.2 ? 14 : 0);
    while (x < 230) {
      const wide = 12 + Math.random() * 50;
      if (x + wide > 244) break;
      pen.fillStyle = Math.random() < 0.45 ? css : Math.random() < 0.5 ? "#c9d4e2" : "#5d7090";
      pen.fillRect(x, y, wide, 6);
      x += wide + 8;
      if (Math.random() < 0.25) break;
    }
  }
  const texture = new THREE.CanvasTexture(board);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.wrapS = texture.wrapT = THREE.RepeatWrapping;
  texture.repeat.set(1, 0.62);                      // the screen is wider than tall
  return texture;
}

function glass(css, width, height) {
  const screen = new THREE.Mesh(new THREE.PlaneGeometry(width, height),
    new THREE.MeshBasicMaterial({ map: screenTexture(css), color: 0x8c8c8c, toneMapped: false }));
  screen.rotation.y = Math.PI;                      // faces the person (-z)
  return screen;
}

function monitor(css, x, turn, parent) {
  part(new THREE.BoxGeometry(0.2, 0.015, 0.13), FRAME, x, TOP + 0.033, 0.82, parent);          // foot
  part(new THREE.CylinderGeometry(0.02, 0.02, 0.17, 10), FRAME, x, TOP + 0.12, 0.84, parent);   // neck
  const panel = new THREE.Group();
  panel.position.set(x, TOP + 0.38, 0.84);
  panel.rotation.set(0.08, turn, 0);
  parent.add(panel);
  part(new THREE.BoxGeometry(0.62, 0.38, 0.035), FRAME, 0, 0, 0, panel);
  const screen = glass(css, 0.57, 0.33);
  screen.position.z = -0.019;
  panel.add(screen);
  return screen;
}

function chair(parent) {
  const z = SIT_Z - 0.04;
  part(new THREE.BoxGeometry(0.52, 0.08, 0.5), CHAIR, 0, SEAT - 0.04, z, parent);                       // seat
  const back = part(new THREE.BoxGeometry(0.5, 0.62, 0.07), CHAIR, 0, SEAT + 0.4, z - 0.3, parent);      // backrest
  back.rotation.x = -0.12;
  for (const side of [-0.28, 0.28]) {
    part(new THREE.BoxGeometry(0.05, 0.04, 0.3), CHAIR, side, SEAT + 0.2, z - 0.02, parent);            // armrests
    part(new THREE.BoxGeometry(0.04, 0.2, 0.04), CHAIR, side, SEAT + 0.08, z - 0.1, parent);
  }
  base(parent, z, 0.28);
}

// gas lift and a five-star base on castors
function base(parent, z, reach) {
  part(new THREE.CylinderGeometry(0.03, 0.03, SEAT - FLOOR - 0.14, 10), CHROME, 0, (SEAT + FLOOR) / 2 - 0.02, z, parent);
  for (let i = 0; i < 5; i++) {
    const a = (i / 5) * Math.PI * 2;
    const leg = part(new THREE.BoxGeometry(0.04, 0.03, reach), CHROME, Math.sin(a) * reach / 2, FLOOR + 0.07, z + Math.cos(a) * reach / 2, parent);
    leg.rotation.y = a;
    part(new THREE.SphereGeometry(0.03, 8, 6), CHAIR, Math.sin(a) * reach, FLOOR + 0.03, z + Math.cos(a) * reach, parent);
  }
}

// a high-backed black leather executive chair
function executiveChair(parent) {
  const z = SIT_Z - 0.05;
  part(new THREE.BoxGeometry(0.62, 0.11, 0.56), LEATHER, 0, SEAT - 0.05, z, parent);                    // seat
  const back = part(new THREE.BoxGeometry(0.64, 1.05, 0.13), LEATHER, 0, SEAT + 0.6, z - 0.34, parent);  // tall back
  back.rotation.x = -0.1;
  for (const side of [-0.34, 0.34]) {
    part(new THREE.BoxGeometry(0.08, 0.07, 0.42), LEATHER, side, SEAT + 0.24, z - 0.02, parent);        // padded arms
    part(new THREE.BoxGeometry(0.05, 0.22, 0.05), CHROME, side, SEAT + 0.1, z - 0.1, parent);
  }
  base(parent, z, 0.34);
}

function laptop(css, parent, angle, radius, cz) {
  const unit = new THREE.Group();
  unit.position.set(Math.sin(angle) * radius, BENCH_TOP, cz + Math.cos(angle) * radius);
  unit.rotation.y = angle;                          // opens towards the person at the centre
  parent.add(unit);
  part(new THREE.BoxGeometry(0.4, 0.02, 0.28), FRAME, 0, 0.01, 0, unit);
  part(new THREE.BoxGeometry(0.34, 0.004, 0.13), KEYS, 0, 0.022, -0.04, unit);
  const lid = new THREE.Group();
  lid.position.set(0, 0.02, 0.135);
  lid.rotation.x = 0.28;                            // opened, leaning back
  unit.add(lid);
  part(new THREE.BoxGeometry(0.4, 0.27, 0.014), FRAME, 0, 0.135, 0, lid);
  const screen = glass(css, 0.36, 0.23);
  screen.position.set(0, 0.135, -0.008);
  lid.add(screen);
  return screen;
}

function lawBooks(parent, angle, radius, cz) {
  const stack = new THREE.Group();
  stack.position.set(Math.sin(angle) * radius, BENCH_TOP, cz + Math.cos(angle) * radius);
  stack.rotation.y = angle + Math.PI / 2;
  parent.add(stack);
  [0x6e1f1c, 0x7b2d1b, 0x4e1a16, 0x8a3a20].forEach((tone, i) => {
    const y = 0.035 + i * 0.072, twist = (i % 2 ? 1 : -1) * 0.06;
    const cover = new THREE.MeshStandardMaterial({ color: tone, roughness: 0.55 });
    part(new THREE.BoxGeometry(0.34, 0.068, 0.24), cover, 0, y, 0, stack).rotation.y = twist;
    for (const x of [-0.11, 0.11]) part(new THREE.BoxGeometry(0.018, 0.07, 0.242), GOLD, x, y, 0, stack).rotation.y = twist;  // gold bands
  });
}

// a ring-shaped slice of the bench, curving around the person at (0, cz)
function arcPiece(inner, outer, bottom, height, span, material, parent, cz) {
  const a0 = -Math.PI / 2 - span / 2, a1 = -Math.PI / 2 + span / 2;
  const shape = new THREE.Shape();
  shape.absarc(0, 0, outer, a0, a1, false);
  shape.absarc(0, 0, inner, a1, a0, true);
  shape.closePath();
  const geometry = new THREE.ExtrudeGeometry(shape, { depth: height, bevelEnabled: false, curveSegments: 64 });
  geometry.rotateX(-Math.PI / 2);                   // the shape lies flat and the extrusion goes up; its -y becomes +z
  return part(geometry, material, 0, bottom, cz, parent);
}

// the gold scales of justice, drawn once for the front of the bench
function scalesEmblem() {
  const board = document.createElement("canvas");
  board.width = board.height = 256;
  const pen = board.getContext("2d");
  const gold = pen.createLinearGradient(0, 0, 0, 256);
  gold.addColorStop(0, "#ffe7a3");
  gold.addColorStop(0.5, "#d9a93a");
  gold.addColorStop(1, "#a8761c");
  pen.strokeStyle = pen.fillStyle = gold;
  pen.lineCap = "round";
  pen.lineWidth = 9;
  pen.beginPath(); pen.moveTo(128, 40); pen.lineTo(128, 210); pen.stroke();                  // column
  pen.beginPath(); pen.moveTo(36, 72); pen.quadraticCurveTo(128, 46, 220, 72); pen.stroke(); // beam
  pen.beginPath(); pen.arc(128, 36, 12, 0, Math.PI * 2); pen.fill();                         // top knob
  pen.fillRect(84, 206, 88, 14);                                                             // foot
  pen.fillRect(100, 194, 56, 14);
  pen.lineWidth = 3;
  for (const x of [44, 212]) {
    pen.beginPath(); pen.moveTo(x, 74); pen.lineTo(x - 30, 146); pen.moveTo(x, 74); pen.lineTo(x + 30, 146); pen.stroke();  // chains
    pen.beginPath(); pen.moveTo(x - 36, 146); pen.quadraticCurveTo(x, 186, x + 36, 146); pen.closePath(); pen.fill();      // pans
  }
  const texture = new THREE.CanvasTexture(board);
  texture.colorSpace = THREE.SRGBColorSpace;
  return new THREE.Mesh(new THREE.PlaneGeometry(0.56, 0.56),
    new THREE.MeshStandardMaterial({ map: texture, transparent: true, metalness: 0.7, roughness: 0.3, emissive: 0x4a3510, emissiveMap: texture }));
}

// the supervisor's bench; the person sits at (0, cz) facing +z
export function judgeBench(css, cz) {
  const group = new THREE.Group();
  const span = 2.2, front = 1.22;
  arcPiece(1.05, front, FLOOR, BENCH_TOP - FLOOR - 0.06, span, BENCH, group, cz);                 // dark front
  arcPiece(0.52, 1.34, BENCH_TOP - 0.06, 0.06, span + 0.08, WHITE_DESK, group, cz);               // white top
  arcPiece(1.34, 1.36, BENCH_TOP - 0.06, 0.06, span + 0.08, GOLD, group, cz);                     // gold edge
  for (const y of [FLOOR + 0.05, BENCH_TOP - 0.16]) arcPiece(front, front + 0.022, y, 0.03, span, GOLD, group, cz);  // gold bands
  const emblem = scalesEmblem();
  emblem.position.set(0, (FLOOR + BENCH_TOP) / 2 - 0.02, cz + front + 0.006);
  group.add(emblem);
  const screens = [laptop(css, group, -0.42, 0.86, cz), laptop(css, group, 0.12, 0.86, cz)];
  part(new THREE.BoxGeometry(0.42, 0.022, 0.14), KEYS, 0, BENCH_TOP + 0.011, cz + 0.62, group);   // keyboard
  lawBooks(group, 0.72, 1.0, cz);
  const seat = new THREE.Group();
  seat.position.z = cz;
  group.add(seat);
  executiveChair(seat);
  return { group, screens };
}

// build an agent's workstation; `css` is the agent's colour as "#rrggbb"; `screens` is 1 or 2 monitors
export function computer(css, screens = 1) {
  const desk = new THREE.Group();
  const depth = 0.62, middle = 0.62;
  part(new THREE.BoxGeometry(1.5, 0.05, depth), WHITE_DESK, 0, TOP, middle, desk);                       // desk top
  part(new THREE.BoxGeometry(0.42, TOP - FLOOR - 0.025, depth - 0.04), WHITE_DESK, 0.52, (TOP + FLOOR) / 2, middle, desk);   // drawers
  for (const y of [0.42, 0.62, 0.82]) part(new THREE.BoxGeometry(0.4, 0.014, 0.012), SEAM, 0.52, y, middle - depth / 2 + 0.015, desk);
  part(new THREE.BoxGeometry(0.04, TOP - FLOOR - 0.025, depth - 0.04), WHITE_DESK, -0.71, (TOP + FLOOR) / 2, middle, desk);  // side panel
  part(new THREE.BoxGeometry(1.4, 0.3, 0.02), WHITE_DESK, 0, TOP - 0.18, middle + depth / 2 - 0.03, desk);                  // modesty panel
  const shown = screens > 1 ? [monitor(css, -0.33, 0.28, desk), monitor(css, 0.33, -0.28, desk)] : [monitor(css, 0, 0, desk)];
  part(new THREE.BoxGeometry(0.5, 0.025, 0.16), KEYS, -0.05, TOP + 0.038, 0.46, desk);                  // keyboard
  part(new THREE.BoxGeometry(0.07, 0.025, 0.11), KEYS, 0.33, TOP + 0.038, 0.47, desk);                  // mouse
  chair(desk);
  return { desk, screens: shown };
}

// call every frame: brighter and scrolling while busy, dim and still while idle
export function runScreen(screen, busy, dt, calm) {
  screen.material.color.setScalar(busy ? 1 : 0.6);
  if (busy && !calm) screen.material.map.offset.y = (screen.material.map.offset.y + dt * 0.35) % 1;
}
