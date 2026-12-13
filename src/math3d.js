// ============================================================================
// Fast Zero-GC 3D Math Utilities (Column-Major Mat4 for WebGPU & WebGL2)
// ============================================================================

export function clamp(v, lo, hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

export function lerp(a, b, t) {
  return a + (b - a) * t;
}

export function smoothstep(edge0, edge1, x) {
  const t = clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

export function vec3(x = 0, y = 0, z = 0) {
  return new Float32Array([x, y, z]);
}

export function v3Add(out, a, b) {
  out[0] = a[0] + b[0];
  out[1] = a[1] + b[1];
  out[2] = a[2] + b[2];
  return out;
}

export function v3Sub(out, a, b) {
  out[0] = a[0] - b[0];
  out[1] = a[1] - b[1];
  out[2] = a[2] - b[2];
  return out;
}

export function v3Scale(out, a, s) {
  out[0] = a[0] * s;
  out[1] = a[1] * s;
  out[2] = a[2] * s;
  return out;
}

export function v3Dot(a, b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

export function v3Cross(out, a, b) {
  const ax = a[0], ay = a[1], az = a[2];
  const bx = b[0], by = b[1], bz = b[2];
  out[0] = ay * bz - az * by;
  out[1] = az * bx - ax * bz;
  out[2] = ax * by - ay * bx;
  return out;
}

export function v3Len(a) {
  return Math.hypot(a[0], a[1], a[2]);
}

export function v3Normalize(out, a) {
  const l = Math.hypot(a[0], a[1], a[2]);
  if (l > 1e-10) {
    const inv = 1 / l;
    out[0] = a[0] * inv;
    out[1] = a[1] * inv;
    out[2] = a[2] * inv;
  } else {
    out[0] = 0; out[1] = 0; out[2] = 1;
  }
  return out;
}

export function mat4Identity(out = new Float32Array(16)) {
  out.fill(0);
  out[0] = out[5] = out[10] = out[15] = 1;
  return out;
}

export function mat4Mul(out, a, b) {
  const a00 = a[0], a01 = a[1], a02 = a[2], a03 = a[3];
  const a10 = a[4], a11 = a[5], a12 = a[6], a13 = a[7];
  const a20 = a[8], a21 = a[9], a22 = a[10], a23 = a[11];
  const a30 = a[12], a31 = a[13], a32 = a[14], a33 = a[15];

  for (let i = 0; i < 4; i++) {
    const o = i * 4;
    const b0 = b[o], b1 = b[o + 1], b2 = b[o + 2], b3 = b[o + 3];
    out[o + 0] = b0 * a00 + b1 * a10 + b2 * a20 + b3 * a30;
    out[o + 1] = b0 * a01 + b1 * a11 + b2 * a21 + b3 * a31;
    out[o + 2] = b0 * a02 + b1 * a12 + b2 * a22 + b3 * a32;
    out[o + 3] = b0 * a03 + b1 * a13 + b2 * a23 + b3 * a33;
  }
  return out;
}

export function mat4Translate(out, x, y, z) {
  mat4Identity(out);
  out[12] = x; out[13] = y; out[14] = z;
  return out;
}

export function mat4Scale(out, x, y, z) {
  mat4Identity(out);
  out[0] = x; out[5] = y; out[10] = z;
  return out;
}

export function mat4FromAxisAngle(out, ax, ay, az, rad) {
  const len = Math.hypot(ax, ay, az);
  if (len < 1e-10) return mat4Identity(out);
  const x = ax / len, y = ay / len, z = az / len;
  const s = Math.sin(rad), c = Math.cos(rad), t = 1 - c;
  out[0] = x * x * t + c;     out[1] = y * x * t + z * s; out[2] = z * x * t - y * s; out[3] = 0;
  out[4] = x * y * t - z * s; out[5] = y * y * t + c;     out[6] = z * y * t + x * s; out[7] = 0;
  out[8] = x * z * t + y * s; out[9] = y * z * t - x * s; out[10] = z * z * t + c;    out[11] = 0;
  out[12] = 0;                out[13] = 0;                out[14] = 0;                out[15] = 1;
  return out;
}

export function mat4FromRotPos(out, r00, r01, r02, r10, r11, r12, r20, r21, r22, px, py, pz) {
  out[0] = r00; out[1] = r10; out[2] = r20; out[3] = 0;
  out[4] = r01; out[5] = r11; out[6] = r21; out[7] = 0;
  out[8] = r02; out[9] = r12; out[10] = r22; out[11] = 0;
  out[12] = px; out[13] = py; out[14] = pz; out[15] = 1;
  return out;
}

// Build transform matrix that aligns local +Z axis along (p1 - p0), centered at midpoint,
// with radius scaled on X/Y and length scaled on Z (for capsules/cylinders/arrows).
export function mat4Segment(out, p0, p1, radXY, lenScale = 1.0) {
  const dx = p1[0] - p0[0], dy = p1[1] - p0[1], dz = p1[2] - p0[2];
  const len = Math.hypot(dx, dy, dz);
  const mx = 0.5 * (p0[0] + p1[0]);
  const my = 0.5 * (p0[1] + p1[1]);
  const mz = 0.5 * (p0[2] + p1[2]);
  let zx = 0, zy = 0, zz = 1;
  if (len > 1e-8) {
    zx = dx / len; zy = dy / len; zz = dz / len;
  }
  // Pick non-parallel up vector
  const ux = Math.abs(zz) < 0.9 ? 0 : 1;
  const uy = 0;
  const uz = Math.abs(zz) < 0.9 ? 1 : 0;
  // x = normalize(cross(u, z))
  let xx = uy * zz - uz * zy;
  let xy = uz * zx - ux * zz;
  let xz = ux * zy - uy * zx;
  const xl = Math.hypot(xx, xy, xz) || 1;
  xx /= xl; xy /= xl; xz /= xl;
  // y = cross(z, x)
  const yx = zy * xz - zz * xy;
  const yy = zz * xx - zx * xz;
  const yz = zx * xy - zy * xx;
  const lz = len * lenScale;

  out[0] = xx * radXY; out[1] = xy * radXY; out[2] = xz * radXY; out[3] = 0;
  out[4] = yx * radXY; out[5] = yy * radXY; out[6] = yz * radXY; out[7] = 0;
  out[8] = zx * lz;    out[9] = zy * lz;    out[10] = zz * lz;   out[11] = 0;
  out[12] = mx;        out[13] = my;        out[14] = mz;        out[15] = 1;
  return out;
}

export function mat4LookAt(out, eye, target, up) {
  let fx = target[0] - eye[0], fy = target[1] - eye[1], fz = target[2] - eye[2];
  const fl = Math.hypot(fx, fy, fz) || 1;
  fx /= fl; fy /= fl; fz /= fl;

  let sx = fy * up[2] - fz * up[1];
  let sy = fz * up[0] - fx * up[2];
  let sz = fx * up[1] - fy * up[0];
  const sl = Math.hypot(sx, sy, sz) || 1;
  sx /= sl; sy /= sl; sz /= sl;

  const ux = sy * fz - sz * fy;
  const uy = sz * fx - sx * fz;
  const uz = sx * fy - sy * fx;

  out[0] = sx;  out[1] = ux;  out[2] = -fx; out[3] = 0;
  out[4] = sy;  out[5] = uy;  out[6] = -fy; out[7] = 0;
  out[8] = sz;  out[9] = uz;  out[10] = -fz; out[11] = 0;
  out[12] = -(sx * eye[0] + sy * eye[1] + sz * eye[2]);
  out[13] = -(ux * eye[0] + uy * eye[1] + uz * eye[2]);
  out[14] = (fx * eye[0] + fy * eye[1] + fz * eye[2]);
  out[15] = 1;
  return out;
}

// WebGPU projection: clip-space Z in [0, 1]
export function mat4PerspectiveZO(out, fovyRad, aspect, near, far) {
  const f = 1.0 / Math.tan(0.5 * fovyRad);
  const nf = 1.0 / (near - far);
  out.fill(0);
  out[0] = f / aspect;
  out[5] = f;
  out[10] = far * nf;
  out[11] = -1;
  out[14] = far * near * nf;
  return out;
}

// WebGL2 projection: clip-space Z in [-1, 1]
export function mat4PerspectiveNO(out, fovyRad, aspect, near, far) {
  const f = 1.0 / Math.tan(0.5 * fovyRad);
  const nf = 1.0 / (near - far);
  out.fill(0);
  out[0] = f / aspect;
  out[5] = f;
  out[10] = (far + near) * nf;
  out[11] = -1;
  out[14] = 2 * far * near * nf;
  return out;
}

export function mat4Invert(out, m) {
  const a00 = m[0], a01 = m[1], a02 = m[2], a03 = m[3];
  const a10 = m[4], a11 = m[5], a12 = m[6], a13 = m[7];
  const a20 = m[8], a21 = m[9], a22 = m[10], a23 = m[11];
  const a30 = m[12], a31 = m[13], a32 = m[14], a33 = m[15];

  const b00 = a00 * a11 - a01 * a10;
  const b01 = a00 * a12 - a02 * a10;
  const b02 = a00 * a13 - a03 * a10;
  const b03 = a01 * a12 - a02 * a11;
  const b04 = a01 * a13 - a03 * a11;
  const b05 = a02 * a13 - a03 * a12;
  const b06 = a20 * a31 - a21 * a30;
  const b07 = a20 * a32 - a22 * a30;
  const b08 = a20 * a33 - a23 * a30;
  const b09 = a21 * a32 - a22 * a31;
  const b10 = a21 * a33 - a23 * a31;
  const b11 = a22 * a33 - a23 * a32;

  let det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
  if (Math.abs(det) < 1e-12) return mat4Identity(out);
  det = 1.0 / det;

  out[0] = (a11 * b11 - a12 * b10 + a13 * b09) * det;
  out[1] = (a02 * b10 - a01 * b11 - a03 * b09) * det;
  out[2] = (a31 * b05 - a32 * b04 + a33 * b03) * det;
  out[3] = (a22 * b04 - a21 * b05 - a23 * b03) * det;
  out[4] = (a12 * b08 - a10 * b11 - a13 * b07) * det;
  out[5] = (a00 * b11 - a02 * b08 + a03 * b07) * det;
  out[6] = (a32 * b02 - a30 * b05 - a33 * b01) * det;
  out[7] = (a20 * b05 - a22 * b02 + a23 * b01) * det;
  out[8] = (a10 * b10 - a11 * b08 + a13 * b06) * det;
  out[9] = (a01 * b08 - a00 * b10 - a03 * b06) * det;
  out[10] = (a30 * b04 - a31 * b02 + a33 * b00) * det;
  out[11] = (a21 * b02 - a20 * b04 - a23 * b00) * det;
  out[12] = (a11 * b07 - a10 * b09 - a12 * b06) * det;
  out[13] = (a00 * b09 - a01 * b07 + a02 * b06) * det;
  out[14] = (a31 * b01 - a30 * b03 - a32 * b00) * det;
  out[15] = (a20 * b03 - a21 * b01 + a22 * b00) * det;
  return out;
}

// Compute world-space camera ray from normalized screen coords ndcX, ndcY in [-1, 1]
export function screenToRay(ndcX, ndcY, invVP, eyeOut, dirOut) {
  const unproject = (z) => {
    const x = invVP[0] * ndcX + invVP[4] * ndcY + invVP[8] * z + invVP[12];
    const y = invVP[1] * ndcX + invVP[5] * ndcY + invVP[9] * z + invVP[13];
    const zz = invVP[2] * ndcX + invVP[6] * ndcY + invVP[10] * z + invVP[14];
    const w = invVP[3] * ndcX + invVP[7] * ndcY + invVP[11] * z + invVP[15];
    const invW = 1.0 / (Math.abs(w) > 1e-8 ? w : 1.0);
    return [x * invW, y * invW, zz * invW];
  };
  const pNear = unproject(0.0);
  const pFar = unproject(0.95);
  eyeOut[0] = pNear[0]; eyeOut[1] = pNear[1]; eyeOut[2] = pNear[2];
  dirOut[0] = pFar[0] - pNear[0];
  dirOut[1] = pFar[1] - pNear[1];
  dirOut[2] = pFar[2] - pNear[2];
  v3Normalize(dirOut, dirOut);
}
