// ============================================================================
// Procedural 3D Geometry Builders (Shared by WebGPU & WebGL2 Renderers)
// Interleaved Vertex Layout: [px, py, pz, nx, ny, nz, u, v] (8 floats = 32 B)
// ============================================================================

export function buildUnitBox() {
  const v = [];
  const idx = [];
  const faces = [
    // +Z top
    { n: [0, 0, 1], p: [[-0.5, -0.5, 0.5], [0.5, -0.5, 0.5], [0.5, 0.5, 0.5], [-0.5, 0.5, 0.5]] },
    // -Z bottom
    { n: [0, 0, -1], p: [[-0.5, 0.5, -0.5], [0.5, 0.5, -0.5], [0.5, -0.5, -0.5], [-0.5, -0.5, -0.5]] },
    // +X
    { n: [1, 0, 0], p: [[0.5, -0.5, -0.5], [0.5, 0.5, -0.5], [0.5, 0.5, 0.5], [0.5, -0.5, 0.5]] },
    // -X
    { n: [-1, 0, 0], p: [[-0.5, 0.5, -0.5], [-0.5, -0.5, -0.5], [-0.5, -0.5, 0.5], [-0.5, 0.5, 0.5]] },
    // +Y
    { n: [0, 1, 0], p: [[0.5, 0.5, -0.5], [-0.5, 0.5, -0.5], [-0.5, 0.5, 0.5], [0.5, 0.5, 0.5]] },
    // -Y
    { n: [0, -1, 0], p: [[-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.5, -0.5, 0.5], [-0.5, -0.5, 0.5]] },
  ];
  const uvs = [[0, 0], [1, 0], [1, 1], [0, 1]];
  let base = 0;
  for (const f of faces) {
    for (let k = 0; k < 4; k++) {
      v.push(f.p[k][0], f.p[k][1], f.p[k][2], f.n[0], f.n[1], f.n[2], uvs[k][0], uvs[k][1]);
    }
    idx.push(base, base + 1, base + 2, base, base + 2, base + 3);
    base += 4;
  }
  return { vertices: new Float32Array(v), indices: new Uint16Array(idx) };
}

export function buildUnitSphere(latSegs = 18, lonSegs = 26) {
  const v = [];
  const idx = [];
  for (let lat = 0; lat <= latSegs; lat++) {
    const theta = (lat * Math.PI) / latSegs;
    const sinT = Math.sin(theta), cosT = Math.cos(theta);
    for (let lon = 0; lon <= lonSegs; lon++) {
      const phi = (lon * 2 * Math.PI) / lonSegs;
      const x = sinT * Math.cos(phi);
      const y = sinT * Math.sin(phi);
      const z = cosT;
      v.push(x, y, z, x, y, z, lon / lonSegs, lat / latSegs);
    }
  }
  const ring = lonSegs + 1;
  for (let lat = 0; lat < latSegs; lat++) {
    for (let lon = 0; lon < lonSegs; lon++) {
      const a = lat * ring + lon;
      const b = a + ring;
      idx.push(a, b, a + 1, b, b + 1, a + 1);
    }
  }
  return { vertices: new Float32Array(v), indices: new Uint16Array(idx) };
}

// Unit cylinder aligned along Z in [-0.5, +0.5], radius 1.0, capped on both ends
export function buildUnitCylinder(segs = 20) {
  const v = [];
  const idx = [];
  // Side ring
  for (let i = 0; i <= segs; i++) {
    const phi = (i * 2 * Math.PI) / segs;
    const cx = Math.cos(phi), cy = Math.sin(phi);
    v.push(cx, cy, -0.5, cx, cy, 0, i / segs, 0);
    v.push(cx, cy, +0.5, cx, cy, 0, i / segs, 1);
  }
  for (let i = 0; i < segs; i++) {
    const a = i * 2;
    idx.push(a, a + 2, a + 1, a + 1, a + 2, a + 3);
  }
  // Top cap (+0.5)
  const topCenter = v.length / 8;
  v.push(0, 0, 0.5, 0, 0, 1, 0.5, 0.5);
  for (let i = 0; i <= segs; i++) {
    const phi = (i * 2 * Math.PI) / segs;
    const cx = Math.cos(phi), cy = Math.sin(phi);
    v.push(cx, cy, 0.5, 0, 0, 1, 0.5 + 0.5 * cx, 0.5 + 0.5 * cy);
  }
  for (let i = 0; i < segs; i++) {
    idx.push(topCenter, topCenter + 1 + i, topCenter + 2 + i);
  }
  // Bottom cap (-0.5)
  const botCenter = v.length / 8;
  v.push(0, 0, -0.5, 0, 0, -1, 0.5, 0.5);
  for (let i = 0; i <= segs; i++) {
    const phi = (i * 2 * Math.PI) / segs;
    const cx = Math.cos(phi), cy = Math.sin(phi);
    v.push(cx, cy, -0.5, 0, 0, -1, 0.5 + 0.5 * cx, 0.5 + 0.5 * cy);
  }
  for (let i = 0; i < segs; i++) {
    idx.push(botCenter, botCenter + 2 + i, botCenter + 1 + i);
  }
  return { vertices: new Float32Array(v), indices: new Uint16Array(idx) };
}

// Unit cone pointing along +Z from z=-0.5 (base radius 1) to z=+0.5 (apex)
export function buildUnitCone(segs = 18) {
  const v = [];
  const idx = [];
  const slope = 1.0 / Math.hypot(1, 1);
  for (let i = 0; i <= segs; i++) {
    const phi = (i * 2 * Math.PI) / segs;
    const cx = Math.cos(phi), cy = Math.sin(phi);
    v.push(cx, cy, -0.5, cx * slope, cy * slope, slope, i / segs, 0);
    v.push(0, 0, 0.5, cx * slope, cy * slope, slope, i / segs, 1);
  }
  for (let i = 0; i < segs; i++) {
    const a = i * 2;
    idx.push(a, a + 2, a + 1);
  }
  const bc = v.length / 8;
  v.push(0, 0, -0.5, 0, 0, -1, 0.5, 0.5);
  for (let i = 0; i <= segs; i++) {
    const phi = (i * 2 * Math.PI) / segs;
    v.push(Math.cos(phi), Math.sin(phi), -0.5, 0, 0, -1, 0.5, 0.5);
  }
  for (let i = 0; i < segs; i++) idx.push(bc, bc + 2 + i, bc + 1 + i);
  return { vertices: new Float32Array(v), indices: new Uint16Array(idx) };
}

// Unit torus ring in XY plane (major radius 1.0, minor tube radius 0.08)
export function buildUnitRing(majorSegs = 32, minorSegs = 10, tube = 0.085) {
  const v = [];
  const idx = [];
  for (let i = 0; i <= majorSegs; i++) {
    const u = (i * 2 * Math.PI) / majorSegs;
    const cu = Math.cos(u), su = Math.sin(u);
    for (let j = 0; j <= minorSegs; j++) {
      const w = (j * 2 * Math.PI) / minorSegs;
      const cw = Math.cos(w), sw = Math.sin(w);
      const r = 1.0 + tube * cw;
      v.push(r * cu, r * su, tube * sw, cw * cu, cw * su, sw, i / majorSegs, j / minorSegs);
    }
  }
  const stride = minorSegs + 1;
  for (let i = 0; i < majorSegs; i++) {
    for (let j = 0; j < minorSegs; j++) {
      const a = i * stride + j;
      const b = a + stride;
      idx.push(a, b, a + 1, b, b + 1, a + 1);
    }
  }
  return { vertices: new Float32Array(v), indices: new Uint16Array(idx) };
}

// Water Surface Grid + 4 Underwater Side-Wall Skirts (all referencing wave grid indices (gx, gy))
// Vertex layout: [gx, gy, isTop (1=surface, 0=bottom floor), sideNormalId (0=top, 1=-Y, 2=+Y, 3=-X, 4=+X)]
export function buildWaterVolumeGrid(N) {
  const verts = [];
  const indices = [];

  // 1. Top surface (N x N)
  const topBase = 0;
  for (let y = 0; y < N; y++) {
    for (let x = 0; x < N; x++) {
      verts.push(x, y, 1.0, 0.0);
    }
  }
  for (let y = 0; y < N - 1; y++) {
    for (let x = 0; x < N - 1; x++) {
      const a = topBase + y * N + x;
      const b = a + 1;
      const c = a + N;
      const d = c + 1;
      indices.push(a, b, d, a, d, c);
    }
  }

  // Helper to build a side wall skirt from floor (isTop=0) up to wave edge (isTop=1)
  const addSkirt = (coordFn, sideId, flip) => {
    const base = verts.length / 4;
    for (let k = 0; k < N; k++) {
      const [gx, gy] = coordFn(k);
      verts.push(gx, gy, 0.0, sideId); // bottom
      verts.push(gx, gy, 1.0, sideId); // top (moves with wave!)
    }
    for (let k = 0; k < N - 1; k++) {
      const a = base + k * 2;
      if (!flip) indices.push(a, a + 2, a + 1, a + 1, a + 2, a + 3);
      else indices.push(a, a + 1, a + 2, a + 1, a + 3, a + 2);
    }
  };

  addSkirt((k) => [k, 0], 1.0, false);       // -Y front wall
  addSkirt((k) => [k, N - 1], 2.0, true);    // +Y back wall
  addSkirt((k) => [0, k], 3.0, true);        // -X left wall
  addSkirt((k) => [N - 1, k], 4.0, false);   // +X right wall

  return { vertices: new Float32Array(verts), indices: new Uint32Array(indices) };
}
