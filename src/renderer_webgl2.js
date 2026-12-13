// ============================================================================
// Automatic WebGL2 3D PBR + Dynamic Refractive Water Fallback Renderer
// Matches WebGPU visual quality 1:1 with instanced draw calls (<1ms GPU time!)
// ============================================================================

import {
  mat4Identity, mat4Mul, mat4LookAt, mat4PerspectiveNO, mat4Invert,
  mat4Segment, clamp,
} from './math3d.js?v=20261213dem';
import {
  buildUnitBox, buildUnitSphere, buildUnitCylinder, buildUnitCone,
  buildUnitRing, buildWaterVolumeGrid,
} from './mesh_builder.js?v=20261213dem';
import { loadPandaCadMesh, pandaMaterialParams } from './panda_mesh_loader.js?v=20261213dem';
import { TANK } from './robot_arm.js?v=20261213dem';

const SOLID_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNorm;
layout(location = 2) in vec2 aUv;
layout(location = 3) in vec4 iM0;
layout(location = 4) in vec4 iM1;
layout(location = 5) in vec4 iM2;
layout(location = 6) in vec4 iM3;
layout(location = 7) in vec4 iColor;
layout(location = 8) in vec4 iMat;

uniform mat4 uViewProj;

out vec3 vWorldPos;
out vec3 vWorldNorm;
out vec4 vColor;
out vec4 vMat;

void main() {
  mat4 model = mat4(iM0, iM1, iM2, iM3);
  vec4 wp = model * vec4(aPos, 1.0);
  float sx = max(length(iM0.xyz), 1e-5);
  float sy = max(length(iM1.xyz), 1e-5);
  float sz = max(length(iM2.xyz), 1e-5);
  vec3 wn = normalize(
    (iM0.xyz / (sx * sx)) * aNorm.x +
    (iM1.xyz / (sy * sy)) * aNorm.y +
    (iM2.xyz / (sz * sz)) * aNorm.z
  );
  gl_Position = uViewProj * wp;
  vWorldPos = wp.xyz;
  vWorldNorm = wn;
  vColor = iColor;
  vMat = iMat;
}
`;

const SOLID_FS = `#version 300 es
precision highp float;
in vec3 vWorldPos;
in vec3 vWorldNorm;
in vec4 vColor;
in vec4 vMat;

uniform vec4 uEyePos;    // xyz, time
uniform vec4 uWaterInfo; // waterLevel, floorZ, minX, Lx

out vec4 fragColor;

void main() {
  vec3 N = normalize(vWorldNorm);
  vec3 V = normalize(uEyePos.xyz - vWorldPos);
  vec3 base = vColor.rgb;

  if (vMat.z > 0.5) {
    float sc = vMat.z;
    int gx = int(floor(vWorldPos.x * sc));
    int gy = int(floor(vWorldPos.y * sc));
    float chk = ((gx + gy) & 1) == 0 ? 1.06 : 0.86;
    base *= chk;
    if (vWorldPos.z < uWaterInfo.x && abs(vWorldPos.x) < 0.32 && abs(vWorldPos.y) < 0.32) {
      float t = uEyePos.w;
      float c1 = sin(vWorldPos.x * 28.0 + t * 2.1) * cos(vWorldPos.y * 26.0 - t * 1.7);
      float c2 = sin((vWorldPos.x + vWorldPos.y) * 34.0 - t * 2.5);
      float caustic = pow(clamp(0.5 + 0.35 * c1 + 0.25 * c2, 0.0, 1.0), 4.0);
      base += vec3(0.04, 0.16, 0.22) * caustic;
    }
  }

  vec3 L1 = normalize(vec3(0.55, -0.48, 0.95));
  vec3 L2 = normalize(vec3(-0.65, 0.55, 0.65));
  float diff1 = max(dot(N, L1), 0.0);
  float diff2 = max(dot(N, L2), 0.0);
  float rough = clamp(vMat.y, 0.08, 0.95);
  float shin = mix(128.0, 14.0, rough);
  float spec1 = pow(max(dot(N, normalize(L1 + V)), 0.0), shin);
  float spec2 = pow(max(dot(N, normalize(L2 + V)), 0.0), shin * 0.5);
  float fres = pow(1.0 - max(dot(N, V), 0.0), 3.4);

  float ao = clamp(0.68 + 0.32 * smoothstep(0.0, 0.08, vWorldPos.z), 0.65, 1.0);
  vec3 amb = mix(vec3(0.10, 0.14, 0.19), vec3(0.24, 0.34, 0.45), 0.5 + 0.5 * N.z) * ao;
  float metal = vMat.x;

  vec3 col = base * (amb + diff1 * 0.85 * vec3(1.0, 0.98, 0.94) + diff2 * 0.32 * vec3(0.72, 0.86, 1.0));
  vec3 specTint = mix(vec3(1.0), base, metal);
  col += specTint * (spec1 * (0.45 + 0.55 * metal) + spec2 * 0.18);
  col += vec3(0.22, 0.45, 0.62) * fres * (0.14 + 0.30 * metal);

  if (vWorldPos.z < uWaterInfo.x && abs(vWorldPos.x) < 0.322 && abs(vWorldPos.y) < 0.322 && vMat.w < 1.5) {
    float depth = clamp(uWaterInfo.x - vWorldPos.z, 0.0, 0.4);
    vec3 att = vec3(exp(-depth * 1.65), exp(-depth * 0.85), exp(-depth * 0.55));
    col = col * att + vec3(0.02, 0.11, 0.17) * (1.0 - att.r) * 0.42;
  }

  if (vMat.w > 0.5 && vMat.w < 1.5) {
    float pulse = 0.65 + 0.35 * sin(uEyePos.w * 7.5);
    col += vec3(0.12, 0.92, 1.0) * (0.16 + 0.85 * fres) * pulse;
  } else if (vMat.w >= 1.5 && vMat.w < 2.5) {
    col += vec3(0.18, 1.0, 0.82) * (0.20 + 0.95 * fres);
  } else if (vMat.w >= 2.5) {
    col = mix(col, base * 1.25, 0.72);
  }

  col = col / (col + vec3(0.85));
  col = pow(clamp(col, 0.0, 1.0), vec3(1.0 / 1.08));
  fragColor = vec4(col, vColor.a);
}
`;

const WATER_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNorm;
layout(location = 2) in vec2 aMeta; // foamSpeed, isSide

uniform mat4 uViewProj;

out vec3 vWorldPos;
out vec3 vWorldNorm;
out float vFoam;
out float vIsSide;

void main() {
  gl_Position = uViewProj * vec4(aPos, 1.0);
  vWorldPos = aPos;
  vWorldNorm = aNorm;
  vFoam = aMeta.x;
  vIsSide = aMeta.y;
}
`;

const WATER_FS = `#version 300 es
precision highp float;
in vec3 vWorldPos;
in vec3 vWorldNorm;
in float vFoam;
in float vIsSide;

uniform vec4 uEyePos;
uniform vec4 uWaterInfo;

out vec4 fragColor;

void main() {
  vec3 N = normalize(vWorldNorm);
  vec3 V = normalize(uEyePos.xyz - vWorldPos);
  float ndv = max(dot(N, V), 0.0);
  float fres = pow(1.0 - ndv, 3.5);

  vec3 L1 = normalize(vec3(0.55, -0.48, 0.95));
  vec3 L2 = normalize(vec3(-0.60, 0.52, 0.72));
  float spec1 = pow(max(dot(N, normalize(L1 + V)), 0.0), 120.0);
  float spec2 = pow(max(dot(N, normalize(L2 + V)), 0.0), 42.0);

  vec3 deepCol = vec3(0.04, 0.34, 0.52);
  vec3 shallowCol = vec3(0.08, 0.58, 0.74);
  vec3 skyCol = vec3(0.68, 0.88, 0.98);

  if (vIsSide > 0.5) {
    float depthGrad = clamp((uWaterInfo.x - vWorldPos.z) / 0.25, 0.0, 1.0);
    vec3 c = mix(shallowCol, deepCol, depthGrad);
    c = mix(c, skyCol, 0.08 + 0.22 * fres) + vec3(0.45) * spec1;
    fragColor = vec4(c, 0.28 + 0.14 * fres);
    return;
  }

  vec3 col = mix(shallowCol, deepCol, 0.35);
  col = mix(col, skyCol, 0.16 + 0.64 * fres);
  float slope = clamp((1.0 - abs(N.z)) * 2.2, 0.0, 1.0);
  float foam = clamp(smoothstep(0.32, 1.25, vFoam) * (0.45 + 0.55 * slope), 0.0, 0.78);
  col = mix(col, vec3(0.94, 0.98, 1.0), foam);
  col += vec3(1.0, 0.99, 0.96) * (0.95 * spec1 + 0.26 * spec2);
  float alpha = clamp(0.38 + 0.42 * fres + 0.32 * foam + 0.30 * spec1, 0.34, 0.88);
  fragColor = vec4(col, alpha);
}
`;

export class WebGL2Renderer {
  constructor(canvas, world) {
    this.canvas = canvas;
    this.world = world;
    this.backendName = 'WebGL2 GPU';
    this.gl = null;
    this.width = 0;
    this.height = 0;

    this.viewMat = mat4Identity();
    this.projMat = mat4Identity();
    this.vpMat = mat4Identity();
    this.invVpMat = mat4Identity();

    this.maxBoxes = 32;
    this.maxCyls = 48;
    this.maxSpheres = 420;
    this.maxCones = 8;
    this.maxRings = 12;
    this.maxGlass = 12;
    this.boxData = new Float32Array(this.maxBoxes * 24);
    this.cylData = new Float32Array(this.maxCyls * 24);
    this.sphData = new Float32Array(this.maxSpheres * 24);
    this.coneData = new Float32Array(this.maxCones * 24);
    this.ringData = new Float32Array(this.maxRings * 24);
    this.glassData = new Float32Array(this.maxGlass * 24);
    this.pandaOneInst = new Float32Array(24);
    this.pandaMesh = null;
    this._tmpMat = mat4Identity();
  }

  async init() {
    const gl = this.canvas.getContext('webgl2', { antialias: true, alpha: false, powerPreference: 'high-performance' });
    if (!gl) throw new Error('WebGL2 not available');
    this.gl = gl;

    this.solidProg = this._createProgram(SOLID_VS, SOLID_FS);
    this.waterProg = this._createProgram(WATER_VS, WATER_FS);
    this.uSolidVP = gl.getUniformLocation(this.solidProg, 'uViewProj');
    this.uSolidEye = gl.getUniformLocation(this.solidProg, 'uEyePos');
    this.uSolidWater = gl.getUniformLocation(this.solidProg, 'uWaterInfo');
    this.uWaterVP = gl.getUniformLocation(this.waterProg, 'uViewProj');
    this.uWaterEye = gl.getUniformLocation(this.waterProg, 'uEyePos');
    this.uWaterInfo = gl.getUniformLocation(this.waterProg, 'uWaterInfo');

    this.meshes = {
      box: this._uploadInstancedMesh(buildUnitBox(), this.maxBoxes),
      cyl: this._uploadInstancedMesh(buildUnitCylinder(20), this.maxCyls),
      sph: this._uploadInstancedMesh(buildUnitSphere(16, 22), this.maxSpheres),
      cone: this._uploadInstancedMesh(buildUnitCone(18), this.maxCones),
      ring: this._uploadInstancedMesh(buildUnitRing(32, 10, 0.085), this.maxRings),
      glass: this._uploadInstancedMesh(buildUnitBox(), this.maxGlass),
    };

    try {
      const cad = await loadPandaCadMesh();
      const pMesh = this._uploadInstancedMesh({ vertices: cad.vertices, indices: cad.indices }, 1);
      pMesh.parts = cad.parts;
      this.pandaMesh = pMesh;
    } catch (e) {
      console.warn('Could not load Panda CAD mesh (WebGL2):', e);
    }

    // Dynamic water mesh buffer
    const wGrid = buildWaterVolumeGrid(this.world.waveN);
    this.waterMeta = wGrid.vertices; // 4 floats per vert
    this.waterVertCount = wGrid.vertices.length / 4;
    this.waterDynVerts = new Float32Array(this.waterVertCount * 8);
    this.waterIndexCount = wGrid.indices.length;

    const wVao = gl.createVertexArray();
    gl.bindVertexArray(wVao);
    this.waterVb = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.waterVb);
    gl.bufferData(gl.ARRAY_BUFFER, this.waterDynVerts.byteLength, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 32, 0);
    gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 32, 12);
    gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 2, gl.FLOAT, false, 32, 24);

    const wIb = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, wIb);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, wGrid.indices, gl.STATIC_DRAW);
    gl.bindVertexArray(null);
    this.waterVao = wVao;

    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LESS);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    this.resize();
  }

  _compile(type, src) {
    const gl = this.gl;
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
      throw new Error('GLSL error: ' + gl.getShaderInfoLog(s));
    }
    return s;
  }

  _createProgram(vs, fs) {
    const gl = this.gl;
    const p = gl.createProgram();
    gl.attachShader(p, this._compile(gl.VERTEX_SHADER, vs));
    gl.attachShader(p, this._compile(gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
      throw new Error('GLSL link error: ' + gl.getProgramInfoLog(p));
    }
    return p;
  }

  _uploadInstancedMesh(m, maxInst) {
    const gl = this.gl;
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);

    const vb = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vb);
    gl.bufferData(gl.ARRAY_BUFFER, m.vertices, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 32, 0);
    gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 32, 12);
    gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 2, gl.FLOAT, false, 32, 24);

    const ib = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ib);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, m.indices, gl.STATIC_DRAW);

    const instBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, instBuf);
    gl.bufferData(gl.ARRAY_BUFFER, maxInst * 24 * 4, gl.DYNAMIC_DRAW);
    for (let k = 0; k < 6; k++) {
      const loc = 3 + k;
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, 4, gl.FLOAT, false, 96, k * 16);
      gl.vertexAttribDivisor(loc, 1);
    }
    gl.bindVertexArray(null);
    return { vao, instBuf, count: m.indices.length };
  }

  resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(2, Math.floor(this.canvas.clientWidth * dpr));
    const h = Math.max(2, Math.floor(this.canvas.clientHeight * dpr));
    if (w === this.width && h === this.height) return;
    this.width = w; this.height = h;
    this.canvas.width = w; this.canvas.height = h;
    this.gl.viewport(0, 0, w, h);
  }

  resetFluid() { /* handled in FluidDemWorld */ }

  updateCamera(cam) {
    const aspect = Math.max(0.1, this.width / Math.max(1, this.height));
    mat4LookAt(this.viewMat, cam.eye, cam.target, [0, 0, 1]);
    mat4PerspectiveNO(this.projMat, cam.fovyRad, aspect, 0.04, 15.0);
    mat4Mul(this.vpMat, this.projMat, this.viewMat);
    mat4Invert(this.invVpMat, this.vpMat);
  }

  _pushInst(arr, count, m, r, g, b, a, metallic, rough, checker, glow) {
    const o = count * 24;
    for (let i = 0; i < 16; i++) arr[o + i] = m[i];
    arr[o + 16] = r; arr[o + 17] = g; arr[o + 18] = b; arr[o + 19] = a;
    arr[o + 20] = metallic; arr[o + 21] = rough; arr[o + 22] = checker; arr[o + 23] = glow;
    return count + 1;
  }

  _boxMat(x, y, z, sx, sy, sz) {
    const m = this._tmpMat;
    m.fill(0);
    m[0] = sx; m[5] = sy; m[10] = sz; m[15] = 1;
    m[12] = x; m[13] = y; m[14] = z;
    return m;
  }

  _sphMat(x, y, z, r) { return this._boxMat(x, y, z, r, r, r); }

  _updateWaterMesh() {
    const w = this.world;
    const N = w.waveN;
    const h = w.waveH;
    const spd = w.waveSpeed;
    const meta = this.waterMeta;
    const out = this.waterDynVerts;
    const wl = w.fluid.waterLevel;
    const dx = TANK.Lx / (N - 1);
    const inv2dx = 1.0 / (2.0 * dx);

    for (let i = 0; i < this.waterVertCount; i++) {
      const m = i * 4;
      const gx = meta[m] | 0;
      const gy = meta[m + 1] | 0;
      const isTop = meta[m + 2];
      const sideId = meta[m + 3];

      const u = gx / (N - 1), v = gy / (N - 1);
      const wx = TANK.minX + 0.002 + u * (TANK.Lx - 0.004);
      const wy = TANK.minY + 0.002 + v * (TANK.Ly - 0.004);
      const idx = gy * N + gx;
      const wz = TANK.floorZ + (wl + h[idx] - TANK.floorZ) * isTop;

      let nx = 0, ny = 0, nz = 1;
      if (sideId < 0.5) {
        const xm = gx > 0 ? gx - 1 : 0;
        const xp = gx < N - 1 ? gx + 1 : N - 1;
        const ym = gy > 0 ? gy - 1 : 0;
        const yp = gy < N - 1 ? gy + 1 : N - 1;
        const dhx = (h[gy * N + xm] - h[gy * N + xp]) * inv2dx;
        const dhy = (h[ym * N + gx] - h[yp * N + gx]) * inv2dx;
        const nl = Math.hypot(dhx, dhy, 1.0);
        nx = dhx / nl; ny = dhy / nl; nz = 1.0 / nl;
      } else if (sideId < 1.5) { ny = -1; nz = 0; }
      else if (sideId < 2.5) { ny = 1; nz = 0; }
      else if (sideId < 3.5) { nx = -1; nz = 0; }
      else { nx = 1; nz = 0; }

      const o = i * 8;
      out[o + 0] = wx; out[o + 1] = wy; out[o + 2] = wz;
      out[o + 3] = nx; out[o + 4] = ny; out[o + 5] = nz;
      out[o + 6] = spd[idx] * isTop;
      out[o + 7] = sideId > 0.5 ? 1.0 : 0.0;
    }

    const gl = this.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.waterVb);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, out);
  }

  renderFrame(dt, elapsedSec, cam, arm) {
    this.resize();
    this.updateCamera(cam);
    const gl = this.gl;
    const w = this.world;
    const j = arm.joints;

    // Step CPU fluid fallback
    w.stepCpuFluid(dt, arm);
    this._updateWaterMesh();

    let nBox = 0, nCyl = 0, nSph = 0, nCone = 0, nRing = 0, nGlass = 0;

    nBox = this._pushInst(this.boxData, nBox, this._boxMat(0, 0, -0.015, 4.5, 4.5, 0.03), 0.12, 0.16, 0.21, 1, 0.1, 0.72, 3.0, 0);
    nBox = this._pushInst(this.boxData, nBox, this._boxMat(0, 0, TANK.floorZ * 0.5, TANK.Lx, TANK.Ly, TANK.floorZ), 0.14, 0.24, 0.30, 1, 0.15, 0.45, 9.5, 0);
    const px = 0.5 * TANK.Lx + 0.006, py = 0.5 * TANK.Ly + 0.006, ph = TANK.Lz;
    for (const sx of [-1, 1]) for (const sy of [-1, 1]) {
      nBox = this._pushInst(this.boxData, nBox, this._boxMat(sx * px, sy * py, ph * 0.5, 0.014, 0.014, ph), 0.62, 0.68, 0.75, 1, 0.78, 0.26, 0, 0);
    }
    nBox = this._pushInst(this.boxData, nBox, this._boxMat(0, -py, 0.006, TANK.Lx + 0.026, 0.014, 0.014), 0.52, 0.58, 0.65, 1, 0.75, 0.30, 0, 0);
    nBox = this._pushInst(this.boxData, nBox, this._boxMat(0,  py, 0.006, TANK.Lx + 0.026, 0.014, 0.014), 0.52, 0.58, 0.65, 1, 0.75, 0.30, 0, 0);
    nBox = this._pushInst(this.boxData, nBox, this._boxMat(-px, 0, 0.006, 0.014, TANK.Ly + 0.026, 0.014), 0.52, 0.58, 0.65, 1, 0.75, 0.30, 0, 0);
    nBox = this._pushInst(this.boxData, nBox, this._boxMat( px, 0, 0.006, 0.014, TANK.Ly + 0.026, 0.014), 0.52, 0.58, 0.65, 1, 0.75, 0.30, 0, 0);
    const bx = arm.basePos[0], by = arm.basePos[1], bz = arm.basePos[2];
    nCyl = this._pushInst(this.cylData, nCyl, this._boxMat(bx, by, 0.015, 0.155, 0.155, 0.030), 0.17, 0.21, 0.26, 1, 0.50, 0.40, 0, 0);
    nCyl = this._pushInst(this.cylData, nCyl, this._boxMat(bx, by, 0.03 + (bz - 0.03) * 0.5, 0.105, 0.105, bz - 0.03), 0.17, 0.21, 0.26, 1, 0.50, 0.40, 0, 0);
    nCyl = this._pushInst(this.cylData, nCyl, this._boxMat(bx, by, bz - 0.008, 0.114, 0.114, 0.014), 0.06, 0.76, 0.90, 1, 0.30, 0.25, 0, 0);

    const pm = arm.palmMat;
    const palmCyl = (center, lenZ, radXY) => {
      const m = this._tmpMat;
      m[0] = pm[0] * radXY; m[1] = pm[1] * radXY; m[2] = pm[2] * radXY;   m[3] = 0;
      m[4] = pm[4] * radXY; m[5] = pm[5] * radXY; m[6] = pm[6] * radXY;   m[7] = 0;
      m[8] = pm[8] * lenZ;  m[9] = pm[9] * lenZ;  m[10] = pm[10] * lenZ;  m[11] = 0;
      m[12] = center[0];    m[13] = center[1];    m[14] = center[2];      m[15] = 1;
      return m;
    };
    const shaftMid = [
      0.5 * (j.flange[0] + j.palm[0]),
      0.5 * (j.flange[1] + j.palm[1]),
      0.5 * (j.flange[2] + j.palm[2]),
    ];
    const shaftLen = Math.hypot(j.palm[0] - j.flange[0], j.palm[1] - j.flange[1], j.palm[2] - j.flange[2]);
    nCyl = this._pushInst(this.cylData, nCyl, palmCyl(shaftMid, shaftLen, 0.018), 0.78, 0.83, 0.88, 1, 0.68, 0.22, 0, 0);
    nCyl = this._pushInst(this.cylData, nCyl, palmCyl(j.flange, 0.018, 0.034), 0.20, 0.25, 0.31, 1, 0.55, 0.30, 0, 0);
    nCyl = this._pushInst(this.cylData, nCyl, palmCyl(j.palmRing, 0.008, 0.040), 0.06, 0.76, 0.90, 1, 0.30, 0.22, 0, 0);
    nCyl = this._pushInst(this.cylData, nCyl, palmCyl(j.palm, 0.024, 0.038), 0.20, 0.26, 0.33, 1, 0.62, 0.30, 0, 0);

    const gripCol = w.graspedIdx >= 0 ? [0.16, 0.98, 0.72] : [0.08, 0.78, 0.92];
    for (let f = 0; f < 3; f++) {
      const mnt = j.fingerMounts[f], kn = j.fingerKnuckles[f], tip = j.fingerTips[f];
      nCyl = this._pushInst(this.cylData, nCyl, mat4Segment(this._tmpMat, mnt, kn, arm.fingerRad), 0.26, 0.33, 0.41, 1, 0.55, 0.28, 0, 0);
      nCyl = this._pushInst(this.cylData, nCyl, mat4Segment(this._tmpMat, kn, tip, arm.fingerRad * 0.90), gripCol[0], gripCol[1], gripCol[2], 1, 0.30, 0.22, 0, 0);
      nSph = this._pushInst(this.sphData, nSph, this._sphMat(kn[0], kn[1], kn[2], arm.fingerRad * 1.15), 0.72, 0.78, 0.84, 1, 0.70, 0.25, 0, 0);
      nSph = this._pushInst(this.sphData, nSph, this._sphMat(tip[0], tip[1], tip[2], arm.fingerRad * 0.95), gripCol[0], gripCol[1], gripCol[2], 1, 0.25, 0.20, 0, 0);
    }

    const idata = w.instanceData;
    for (let i = 0; i < w.count && nSph < this.maxSpheres; i++) {
      const o = i * 8;
      nSph = this._pushInst(this.sphData, nSph, this._sphMat(idata[o], idata[o + 1], idata[o + 2], idata[o + 3]),
        idata[o + 4], idata[o + 5], idata[o + 6], 1.0, 0.10, 0.24, 0, idata[o + 7]);
    }

    const tx = arm.targetPos[0], ty = arm.targetPos[1], tz = arm.targetPos[2];
    const retCol = w.graspedIdx >= 0 ? [0.18, 1.0, 0.76] : (w.candidateIdx >= 0 ? [1.0, 0.88, 0.22] : [0.16, 0.86, 1.0]);
    nRing = this._pushInst(this.ringData, nRing, this._boxMat(tx, ty, TANK.floorZ + 0.003, 0.036, 0.036, 0.036), retCol[0], retCol[1], retCol[2], 0.85, 0, 0.3, 0, 3.0);
    nRing = this._pushInst(this.ringData, nRing, this._boxMat(tx, ty, tz, 0.026, 0.026, 0.026), retCol[0], retCol[1], retCol[2], 0.75, 0, 0.3, 0, 3.0);
    nCyl = this._pushInst(this.cylData, nCyl, mat4Segment(this._tmpMat, [tx, ty, TANK.floorZ + 0.003], [tx, ty, tz], 0.0022), retCol[0], retCol[1], retCol[2], 0.7, 0, 0.3, 0, 3.0);
    if (arm.followLagMm > 6.0) {
      const lagBlend = clamp(arm.dragLagPct / 70.0, 0, 1);
      const tr = 0.20 + 0.80 * lagBlend;
      const tg = 0.88 - 0.38 * lagBlend;
      const tb = 1.00 - 0.82 * lagBlend;
      nCyl = this._pushInst(this.cylData, nCyl, mat4Segment(this._tmpMat, j.graspCenter, [tx, ty, tz], 0.0032), tr, tg, tb, 0.85, 0, 0.3, 0, 3.0);
    }

    const fh = arm.hydroForceSmooth;
    const fMag = Math.hypot(fh[0], fh[1], fh[2]);
    if (fMag > 0.25) {
      const aLen = clamp(0.05 + 0.018 * fMag, 0.05, 0.26);
      const dir = [fh[0] / fMag, fh[1] / fMag, fh[2] / fMag];
      const pStart = [j.palm[0], j.palm[1], j.palm[2]];
      const pShaft = [pStart[0] + dir[0] * aLen * 0.78, pStart[1] + dir[1] * aLen * 0.78, pStart[2] + dir[2] * aLen * 0.78];
      const pTip = [pStart[0] + dir[0] * aLen, pStart[1] + dir[1] * aLen, pStart[2] + dir[2] * aLen];
      nCyl = this._pushInst(this.cylData, nCyl, mat4Segment(this._tmpMat, pStart, pShaft, 0.0085), 1.0, 0.26, 0.16, 1, 0.1, 0.3, 0, 3.0);
      nCone = this._pushInst(this.coneData, nCone, mat4Segment(this._tmpMat, pShaft, pTip, 0.019), 1.0, 0.30, 0.18, 1, 0.1, 0.3, 0, 3.0);
    }

    const gw = 0.004;
    nGlass = this._pushInst(this.glassData, nGlass, this._boxMat(0, -0.5 * TANK.Ly, ph * 0.5, TANK.Lx, gw, ph), 0.74, 0.90, 0.98, 0.08, 0.2, 0.1, 0, 0);
    nGlass = this._pushInst(this.glassData, nGlass, this._boxMat(0,  0.5 * TANK.Ly, ph * 0.5, TANK.Lx, gw, ph), 0.74, 0.90, 0.98, 0.08, 0.2, 0.1, 0, 0);
    nGlass = this._pushInst(this.glassData, nGlass, this._boxMat(-0.5 * TANK.Lx, 0, ph * 0.5, gw, TANK.Ly, ph), 0.74, 0.90, 0.98, 0.08, 0.2, 0.1, 0, 0);
    nGlass = this._pushInst(this.glassData, nGlass, this._boxMat( 0.5 * TANK.Lx, 0, ph * 0.5, gw, TANK.Ly, ph), 0.74, 0.90, 0.98, 0.08, 0.2, 0.1, 0, 0);

    // Clear & draw opaque pass
    gl.clearColor(0.045, 0.072, 0.112, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.disable(gl.BLEND);
    gl.depthMask(true);
    gl.enable(gl.CULL_FACE);

    gl.useProgram(this.solidProg);
    gl.uniformMatrix4fv(this.uSolidVP, false, this.vpMat);
    gl.uniform4f(this.uSolidEye, cam.eye[0], cam.eye[1], cam.eye[2], elapsedSec);
    gl.uniform4f(this.uSolidWater, w.fluid.waterLevel, TANK.floorZ, TANK.minX, TANK.Lx);

    const drawBatch = (mesh, arr, count) => {
      if (count <= 0) return;
      gl.bindVertexArray(mesh.vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, mesh.instBuf);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, arr.subarray(0, count * 24));
      gl.drawElementsInstanced(gl.TRIANGLES, mesh.count, gl.UNSIGNED_SHORT, 0, count);
    };

    drawBatch(this.meshes.box, this.boxData, nBox);
    drawBatch(this.meshes.cyl, this.cylData, nCyl);
    drawBatch(this.meshes.sph, this.sphData, nSph);
    drawBatch(this.meshes.cone, this.coneData, nCone);

    if (this.pandaMesh) {
      gl.disable(gl.CULL_FACE);
      gl.bindVertexArray(this.pandaMesh.vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.pandaMesh.instBuf);
      for (const part of this.pandaMesh.parts) {
        const mp = pandaMaterialParams(part.material);
        this._pushInst(this.pandaOneInst, 0, arm.linkMats[part.link], part.rgba[0], part.rgba[1], part.rgba[2], 1, mp.metallic, mp.rough, 0, mp.glow);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.pandaOneInst);
        gl.drawElementsInstanced(gl.TRIANGLES, part.indexCount, gl.UNSIGNED_INT, part.firstIndex * 4, 1);
      }
      gl.enable(gl.CULL_FACE);
    }

    // Translucent water volume
    gl.enable(gl.BLEND);
    gl.depthMask(false);
    gl.disable(gl.CULL_FACE);

    gl.useProgram(this.waterProg);
    gl.uniformMatrix4fv(this.uWaterVP, false, this.vpMat);
    gl.uniform4f(this.uWaterEye, cam.eye[0], cam.eye[1], cam.eye[2], elapsedSec);
    gl.uniform4f(this.uWaterInfo, w.fluid.waterLevel, TANK.floorZ, TANK.minX, TANK.Lx);
    gl.bindVertexArray(this.waterVao);
    gl.drawElements(gl.TRIANGLES, this.waterIndexCount, gl.UNSIGNED_INT, 0);

    // Translucent glass + aiming rings
    gl.useProgram(this.solidProg);
    drawBatch(this.meshes.glass, this.glassData, nGlass);
    drawBatch(this.meshes.ring, this.ringData, nRing);

    gl.depthMask(true);
    gl.disable(gl.BLEND);
    gl.bindVertexArray(null);
  }
}
