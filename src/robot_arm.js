// ============================================================================
// Official 7-DOF Franka Emika Panda Kinematics + Real-Time DLS Jacobian IK
// + Mounted 3-Finger Articulated Gripper (exact match to panda.xml & run_case.py)
// Coordinate Convention: Right-Handed Z-Up (tank centered at XY=(0,0), floor Z=0)
// ============================================================================

import { clamp, mat4Identity, mat4Mul } from './math3d.js?v=20261213dem';

export const TANK = {
  Lx: 0.64,
  Ly: 0.64,
  Lz: 0.44,
  minX: -0.32,
  maxX: 0.32,
  minY: -0.32,
  maxY: 0.32,
  floorZ: 0.012,
};

// Official Franka Emika Panda link static transforms from panda.xml (link1..link7)
const INV_SQRT2 = Math.SQRT1_2;
const PANDA_LINKS = [
  // link1: pos="0 0 0.333", quat="1 0 0 0"
  { pos: [0, 0, 0.333], quat: [1, 0, 0, 0], qMin: -2.85, qMax: 2.85 },
  // link2: pos="0 0 0", quat="1 -1 0 0" (-90 deg X)
  { pos: [0, 0, 0], quat: [INV_SQRT2, -INV_SQRT2, 0, 0], qMin: -1.72, qMax: 1.72 },
  // link3: pos="0 -0.316 0", quat="1 1 0 0" (+90 deg X)
  { pos: [0, -0.316, 0], quat: [INV_SQRT2, INV_SQRT2, 0, 0], qMin: -2.85, qMax: 2.85 },
  // link4: pos="0.0825 0 0", quat="1 1 0 0" (+90 deg X)
  { pos: [0.0825, 0, 0], quat: [INV_SQRT2, INV_SQRT2, 0, 0], qMin: -3.03, qMax: -0.10 },
  // link5: pos="-0.0825 0.384 0", quat="1 -1 0 0" (-90 deg X)
  { pos: [-0.0825, 0.384, 0], quat: [INV_SQRT2, -INV_SQRT2, 0, 0], qMin: -2.85, qMax: 2.85 },
  // link6: pos="0 0 0", quat="1 1 0 0" (+90 deg X)
  { pos: [0, 0, 0], quat: [INV_SQRT2, INV_SQRT2, 0, 0], qMin: 0.02, qMax: 3.70 },
  // link7: pos="0.088 0 0", quat="1 1 0 0" (+90 deg X)
  { pos: [0.088, 0, 0], quat: [INV_SQRT2, INV_SQRT2, 0, 0], qMin: -2.85, qMax: 2.85 },
];

// Comfortable elbow-up Franka Panda posture (q[6] = +pi/4 aligns link7 flange straight & flush under link6!)
const Q6_FLANGE_HOME = Math.PI * 0.25;
const PANDA_Q_POSTURE = [0.0, 0.10, 0.0, -1.78, 0.0, 1.88, Q6_FLANGE_HOME];
const PANDA_W_NULL = [0.04, 0.05, 0.75, 0.05, 0.40, 0.05, 0.0];

// 3-Finger Gripper offsets in link7 local frame (exact match to run_case.py!)
const PALM_Z_IN_LINK7 = 0.107;
const PALM_HUB_Z_LOCAL = 0.106;
const GRASP_SITE_Z_LOCAL = 0.180;
const GRASP_Z_IN_LINK7 = PALM_Z_IN_LINK7 + GRASP_SITE_Z_LOCAL; // 0.287 m

function mat4FromPosQuat(pos, q) {
  const [w, x, y, z] = q;
  const xx = x * x, yy = y * y, zz = z * z;
  const xy = x * y, xz = x * z, yz = y * z;
  const wx = w * x, wy = w * y, wz = w * z;
  const m = new Float32Array(16);
  m[0] = 1 - 2 * (yy + zz); m[1] = 2 * (xy + wz);     m[2] = 2 * (xz - wy);     m[3] = 0;
  m[4] = 2 * (xy - wz);     m[5] = 1 - 2 * (xx + zz); m[6] = 2 * (yz + wx);     m[7] = 0;
  m[8] = 2 * (xz + wy);     m[9] = 2 * (yz - wx);     m[10] = 1 - 2 * (xx + yy); m[11] = 0;
  m[12] = pos[0];           m[13] = pos[1];           m[14] = pos[2];           m[15] = 1;
  return m;
}

function mat4RotZ(out, rad) {
  const c = Math.cos(rad), s = Math.sin(rad);
  out.fill(0);
  out[0] = c;  out[1] = s;
  out[4] = -s; out[5] = c;
  out[10] = 1; out[15] = 1;
  return out;
}

function transformPoint(out, m, lx, ly, lz) {
  out[0] = m[0] * lx + m[4] * ly + m[8] * lz + m[12];
  out[1] = m[1] * lx + m[5] * ly + m[9] * lz + m[13];
  out[2] = m[2] * lx + m[6] * ly + m[10] * lz + m[14];
  return out;
}

// Fast zero-GC 5x5 Gaussian elimination with partial pivoting for decoupled 5-DOF IK
function solve5x5(A, b, xOut, M) {
  for (let r = 0; r < 5; r++) {
    for (let c = 0; c < 5; c++) M[r * 6 + c] = A[r * 5 + c];
    M[r * 6 + 5] = b[r];
  }
  for (let col = 0; col < 5; col++) {
    let piv = col;
    let best = Math.abs(M[col * 6 + col]);
    for (let r = col + 1; r < 5; r++) {
      const v = Math.abs(M[r * 6 + col]);
      if (v > best) { best = v; piv = r; }
    }
    if (best < 1e-12) continue;
    if (piv !== col) {
      for (let c = col; c < 6; c++) {
        const tmp = M[col * 6 + c];
        M[col * 6 + c] = M[piv * 6 + c];
        M[piv * 6 + c] = tmp;
      }
    }
    const invD = 1.0 / M[col * 6 + col];
    for (let c = col; c < 6; c++) M[col * 6 + c] *= invD;
    for (let r = 0; r < 5; r++) {
      if (r === col) continue;
      const f = M[r * 6 + col];
      for (let c = col; c < 6; c++) M[r * 6 + c] -= f * M[col * 6 + c];
    }
  }
  for (let r = 0; r < 5; r++) xOut[r] = M[r * 6 + 5];
}

export class PandaArm3Finger {
  constructor() {
    // Official Franka Panda mount position outside -X tank edge (exact match to run_case.py!)
    this.basePos = new Float32Array([-0.49, 0.0, 0.25]);

    // Precompute static link0..link7 local matrices
    this._staticMats = PANDA_LINKS.map((l) => mat4FromPosQuat(l.pos, l.quat));
    this._tmpA = mat4Identity();
    this._tmpR = mat4Identity();
    this._hubBot = new Float32Array(3);
    this._hubTop = new Float32Array(3);

    // Preallocated zero-GC scratch buffers for 5-DOF IK
    this._J = new Float64Array(30);    // 5 x 6
    this._JJt = new Float64Array(25);  // 5 x 5
    this._err = new Float64Array(5);
    this._y = new Float64Array(5);
    this._dqNull = new Float64Array(6);
    this._jNull = new Float64Array(5);
    this._yNull = new Float64Array(5);
    this._M5 = new Float64Array(30);   // 5 x 6 augmented
    this._pEE = new Float32Array(3);

    // 7-DOF joint angles (rad) and world 4x4 matrices for official CAD links 0..7!
    this.q = new Float64Array(PANDA_Q_POSTURE);
    this.linkMats = Array.from({ length: 8 }, () => mat4Identity());
    this.palmMat = mat4Identity();

    // 3-Finger geometry parameters (exact match to run_case.py!)
    this.fingerMountRadius = 0.030;
    this.fingerProxLen = 0.056;
    this.fingerDistLen = 0.052;
    this.fingerRad = 0.0095;

    // Target state (driven immediately by mouse + keyboard)
    this.targetPos = new Float32Array([0.0, 0.0, 0.16]);
    this.targetYaw = 0.0;
    this.targetGrip = 0.0;

    // Smoothed physical state (responsive in air, dynamically slowed by DEM water drag!)
    this.eePos = new Float32Array([0.0, 0.0, 0.16]);
    this.eeVel = new Float32Array([0.0, 0.0, 0.0]);
    this.eeYaw = 0.0;
    this.lastYawDelta = 0.0;
    this.gripAmount = 0.0;

    this.joints = {
      base: new Float32Array(this.basePos),
      flange: new Float32Array(3),
      palm: new Float32Array(3),
      palmRing: new Float32Array(3),
      graspCenter: new Float32Array(3),
      fingerMounts: [new Float32Array(3), new Float32Array(3), new Float32Array(3)],
      fingerKnuckles: [new Float32Array(3), new Float32Array(3), new Float32Array(3)],
      fingerTips: [new Float32Array(3), new Float32Array(3), new Float32Array(3)],
    };

    // 8 Coupled collision/LBM capsules (palm shaft + hub + 3x2 finger links)
    this.capsules = Array.from({ length: 8 }, () => ({
      p0: new Float32Array(3),
      p1: new Float32Array(3),
      cx: 0, cy: 0, cz: 0,
      prevCx: 0, prevCy: 0, prevCz: 0,
      vx: 0, vy: 0, vz: 0,
      radius: 0.015,
    }));

    // DEM-coupled hydrodynamic water resistance & mouse-follow lag state
    this.hydroForce = new Float32Array(3);       // Total resistance from DEM (water drag + DEM contact)
    this.hydroForceSmooth = new Float32Array(3); // Low-pass filtered resistance acting on arm
    this.demWaterForce = new Float32Array(3);    // Pure hydrodynamic water drag from DEM
    this.demContactForce = new Float32Array(3);  // Pure sphere-arm contact force from DEM
    this.hydroTorqueZ = 0.0;                     // Rotational water drag torque around wrist Z (N*m)
    this.hydroTorqueSmooth = 0.0;
    this.submergedFrac = 0.0;                    // 0..1 gripper submersion fraction
    this.waterLagGain = 1.0;                     // User-adjustable water-drag slowdown intensity (0..2.5)
    this.followLagMm = 0.0;                      // Instantaneous ||targetPos - eePos|| in mm
    this.dragLagPct = 0.0;                       // Force-driven stiffness slowdown percentage (0..100%)
    this.effectiveFreq = 32.0;                   // Live effective tracking stiffness omega (rad/s)
    this.tipClearanceMm = 100.0;

    // Initial full convergence IK solve
    this._solveIK(this.eePos, this.eeYaw, 28);
    this._updateGripperAndCapsules(0.016, true);
  }

  setTargetXY(x, y) {
    const margin = 0.052;
    this.targetPos[0] = clamp(x, TANK.minX + margin, TANK.maxX - margin);
    this.targetPos[1] = clamp(y, TANK.minY + margin, TANK.maxY - margin);
  }

  setTargetZ(z) {
    this.targetPos[2] = clamp(z, 0.045, 0.42);
  }

  adjustTargetZ(dz) {
    this.setTargetZ(this.targetPos[2] + dz);
  }

  _forwardKinematics(qArr) {
    // link0 world transform (fixed on pedestal)
    const m0 = this.linkMats[0];
    mat4Identity(m0);
    m0[12] = this.basePos[0];
    m0[13] = this.basePos[1];
    m0[14] = this.basePos[2];

    for (let i = 0; i < 7; i++) {
      mat4Mul(this._tmpA, this.linkMats[i], this._staticMats[i]);
      mat4RotZ(this._tmpR, qArr[i]);
      mat4Mul(this.linkMats[i + 1], this._tmpA, this._tmpR);
    }

    // gripper_palm frame: link7 translated along local +Z by 0.107m
    const m7 = this.linkMats[7];
    const pm = this.palmMat;
    pm.set(m7);
    pm[12] = m7[12] + m7[8] * PALM_Z_IN_LINK7;
    pm[13] = m7[13] + m7[9] * PALM_Z_IN_LINK7;
    pm[14] = m7[14] + m7[10] * PALM_Z_IN_LINK7;
  }

  // Receive live water drag & DEM contact resistance computed inside FluidDemWorld
  applyDemWaterResistance(totalForce, torqueZ = 0.0, submergedFrac = 0.0, waterOnlyForce = null, contactForce = null) {
    this.hydroForce[0] = clamp(totalForce[0], -50, 50);
    this.hydroForce[1] = clamp(totalForce[1], -50, 50);
    this.hydroForce[2] = clamp(totalForce[2], -50, 50);
    this.hydroTorqueZ = clamp(torqueZ, -8, 8);
    this.submergedFrac = clamp(submergedFrac, 0, 1);
    if (waterOnlyForce) {
      this.demWaterForce[0] = waterOnlyForce[0];
      this.demWaterForce[1] = waterOnlyForce[1];
      this.demWaterForce[2] = waterOnlyForce[2];
    }
    if (contactForce) {
      this.demContactForce[0] = contactForce[0];
      this.demContactForce[1] = contactForce[1];
      this.demContactForce[2] = contactForce[2];
    }
  }

  // Decoupled 5-DOF Exact-Tilt DLS IK on joints q[0..5] + Strictly Locked Flange Joint q[6]!
  // By default (yawRad = 0), q[6] = Q6_FLANGE_HOME (+pi/4) is 100% mechanically locked to link6
  // so the flange NEVER turns during idle, mouse tracking, or auto-stir. Only when wrist spin
  // (R or Q/E) is explicitly enabled does q[6] rotate link7 + flange + gripper as one unit.
  _solveIK(targetPos, yawRad, iters = 8) {
    const q = this.q;
    q[6] = Q6_FLANGE_HOME - yawRad;
    const J = this._J;
    const JJt = this._JJt;
    const err = this._err;
    const y = this._y;
    const dqNull = this._dqNull;
    const jNull = this._jNull;
    const yNull = this._yNull;
    const M5 = this._M5;
    const pEE = this._pEE;

    const wTilt = 0.45;
    const lambda2 = 0.030 * 0.030;

    let updated = false;
    for (let it = 0; it < iters; it++) {
      this._forwardKinematics(q);
      const m7 = this.linkMats[7];
      transformPoint(pEE, m7, 0, 0, GRASP_Z_IN_LINK7);

      const ex = targetPos[0] - pEE[0];
      const ey = targetPos[1] - pEE[1];
      const ez = targetPos[2] - pEE[2];

      // Exact unit-vector tilt error for link7 local +Z axis rc2 -> [0, 0, -1]
      const rc2x = m7[8], rc2y = m7[9], rc2z = m7[10];
      let etx = -rc2x;
      let ety = -rc2y;
      if (rc2z > 0.0) {
        const nxy = Math.hypot(rc2x, rc2y);
        if (nxy < 1e-4) { etx = 1.0; ety = 0.0; }
        else { etx = -rc2x / nxy; ety = -rc2y / nxy; }
      }

      if ((ex * ex + ey * ey + ez * ez) < 1e-9 && (etx * etx + ety * ety) < 1e-6 && rc2z < -0.99) {
        updated = false;
        break;
      }

      err[0] = ex;
      err[1] = ey;
      err[2] = ez;
      err[3] = wTilt * etx;
      err[4] = wTilt * ety;

      // Exact geometric Jacobian for revolute joints 0..5:
      //   dpEE/dq_j = cross(z_j, pEE - p_j)
      //   d(rc2)/dq_j = cross(z_j, rc2)
      for (let j = 0; j < 6; j++) {
        const mj = this.linkMats[j + 1];
        const zx = mj[8], zy = mj[9], zz = mj[10];
        const rx = pEE[0] - mj[12];
        const ry = pEE[1] - mj[13];
        const rz = pEE[2] - mj[14];
        J[0 * 6 + j] = zy * rz - zz * ry;
        J[1 * 6 + j] = zz * rx - zx * rz;
        J[2 * 6 + j] = zx * ry - zy * rx;
        // cross(z_j, rc2) X and Y components
        J[3 * 6 + j] = wTilt * (zy * rc2z - zz * rc2y);
        J[4 * 6 + j] = wTilt * (zz * rc2x - zx * rc2z);
      }

      // A = J * J^T + lambda^2 * I  (5x5)
      for (let r = 0; r < 5; r++) {
        for (let c = 0; c < 5; c++) {
          let sum = (r === c) ? lambda2 : 0.0;
          for (let j = 0; j < 6; j++) sum += J[r * 6 + j] * J[c * 6 + j];
          JJt[r * 5 + c] = sum;
        }
      }

      solve5x5(JJt, err, y, M5);

      // Null-space elbow-up posture regularization on joints 0..5 ONLY
      for (let j = 0; j < 6; j++) dqNull[j] = PANDA_W_NULL[j] * (PANDA_Q_POSTURE[j] - q[j]) * 0.25;
      for (let r = 0; r < 5; r++) {
        let s = 0;
        for (let j = 0; j < 6; j++) s += J[r * 6 + j] * dqNull[j];
        jNull[r] = s;
      }
      solve5x5(JJt, jNull, yNull, M5);

      for (let j = 0; j < 6; j++) {
        let dqt = 0, dqp = 0;
        for (let r = 0; r < 5; r++) {
          const jr = J[r * 6 + j];
          dqt += jr * y[r];
          dqp += jr * yNull[r];
        }
        const dq = clamp(dqt + (dqNull[j] - dqp), -0.32, 0.32);
        q[j] = clamp(q[j] + dq, PANDA_LINKS[j].qMin, PANDA_LINKS[j].qMax);
      }
      updated = true;
    }

    if (updated) this._forwardKinematics(q);
  }

  update(dt, controls) {
    const safeDt = Math.min(Math.max(dt, 1 / 240), 0.033);

    if (controls.zMove !== 0) {
      this.adjustTargetZ(controls.zMove * 0.42 * safeDt);
    }
    if (controls.autoStir) {
      controls.stirTime += safeDt;
      const rpm = controls.autoStirRpm || 38.0;
      const omega = (rpm * 2 * Math.PI) / 60.0;
      const r = 0.165 + 0.015 * Math.sin(controls.stirTime * 1.4);
      const ang = controls.stirTime * omega;
      this.setTargetXY(r * Math.cos(ang), r * Math.sin(ang));
      this.setTargetZ(0.068);
    }
    const wristSpinActive = Boolean(controls.autoSpinWrist) || (controls.yawMove !== 0);
    if (controls.autoSpinWrist) {
      this.targetYaw += 3.8 * safeDt;
    }
    if (controls.yawMove !== 0) {
      this.targetYaw += controls.yawMove * 2.8 * safeDt;
    }
    if (!wristSpinActive) {
      // Strictly lock flange/wrist angle when wrist rotation is OFF (zero coasting or drift!)
      this.targetYaw = this.eeYaw;
    }

    this.targetGrip = (controls.spaceDown || controls.graspToggled) ? 1.0 : 0.0;

    // 1. Time-constant smooth filter on DEM-computed hydrodynamic resistance force & torque
    const alphaF = 1.0 - Math.exp(-safeDt / 0.055);
    for (let i = 0; i < 3; i++) {
      this.hydroForceSmooth[i] += (this.hydroForce[i] - this.hydroForceSmooth[i]) * alphaF;
    }
    this.hydroTorqueSmooth += (this.hydroTorqueZ - this.hydroTorqueSmooth) * alphaF;

    // 2. Force-Dependent Water-Drag Impedance Controller (unconditionally stable, zero chatter!)
    //    - In air (|F| ~ 0 N): crisp 32 rad/s tracking, 0% lag
    //    - In water (|F| rises with speed, depth, viscosity, or grasped ball):
    //        * tracking stiffness omega_eff drops smoothly with |F|
    //        * overdamping ratio zeta_eff rises smoothly (heavy viscous glide, zero overshoot)
    //        * opposing drag enters as unconditional exponential velocity decay
    //        * transverse currents & heavy grasped weight gently deflect equilibrium target
    const fx = this.hydroForceSmooth[0];
    const fy = this.hydroForceSmooth[1];
    const fz = this.hydroForceSmooth[2];
    const fMag = Math.hypot(fx, fy, fz);

    const userGain = clamp(this.waterLagGain, 0.0, 2.5);
    const effGain = controls.autoStir ? userGain * 0.60 : userGain;
    const baseFreq = controls.autoStir ? 24.0 : 32.0;
    const baseMaxSpeed = 2.3;

    const fRef = 4.5; // Newtons: characteristic load where lag becomes strongly perceptible
    const load = effGain * (fMag / fRef);
    const omega = Math.max(4.2, baseFreq / (1.0 + 0.85 * load));
    const zeta = 1.0 + 0.45 * (load / (1.0 + 0.40 * load));
    const maxSpeed = Math.max(0.28, baseMaxSpeed / (1.0 + 0.55 * load));

    this.effectiveFreq = omega;
    this.dragLagPct = clamp((1.0 - omega / baseFreq) * 100.0, 0.0, 95.0);

    // Decompose DEM water resistance along current velocity to separate opposing drag vs push/weight
    const vSpd = Math.hypot(this.eeVel[0], this.eeVel[1], this.eeVel[2]);
    let fOpp = 0.0;
    let vxDir = 0.0, vyDir = 0.0, vzDir = 0.0;
    if (vSpd > 1e-4) {
      vxDir = this.eeVel[0] / vSpd;
      vyDir = this.eeVel[1] / vSpd;
      vzDir = this.eeVel[2] / vSpd;
      fOpp = Math.max(0.0, -(fx * vxDir + fy * vyDir + fz * vzDir));
    }
    // Non-opposing component (cross-current push, buoyant/gravity load of grasped ball)
    const fPushX = fx + fOpp * vxDir;
    const fPushY = fy + fOpp * vyDir;
    const fPushZ = fz + fOpp * vzDir;
    const compScale = 0.0022 * effGain;
    const compMax = 0.045;
    const compX = clamp(fPushX * compScale, -compMax, compMax);
    const compY = clamp(fPushY * compScale, -compMax, compMax);
    const compZ = clamp(fPushZ * compScale, -compMax, compMax);

    // Unconditionally stable implicit spring-damper integration
    const kDt = omega * omega * safeDt;
    const denom = 1.0 + 2.0 * zeta * omega * safeDt + kDt * safeDt;
    const tx = this.targetPos[0] + compX;
    const ty = this.targetPos[1] + compY;
    const tz = this.targetPos[2] + compZ;
    this.eeVel[0] = (this.eeVel[0] + kDt * (tx - this.eePos[0])) / denom;
    this.eeVel[1] = (this.eeVel[1] + kDt * (ty - this.eePos[1])) / denom;
    this.eeVel[2] = (this.eeVel[2] + kDt * (tz - this.eePos[2])) / denom;

    // Apply opposing hydrodynamic resistance as unconditional exponential braking (cannot overshoot/chatter!)
    if (fOpp > 1e-4 && effGain > 0.0) {
      const mEff = 0.65; // Effective reflected gripper inertia (kg)
      const spdNow = Math.hypot(this.eeVel[0], this.eeVel[1], this.eeVel[2]);
      const cOpp = Math.min(22.0, (effGain * fOpp) / (mEff * Math.max(spdNow, 0.12)));
      const brake = Math.exp(-cOpp * safeDt);
      this.eeVel[0] *= brake;
      this.eeVel[1] *= brake;
      this.eeVel[2] *= brake;
    }

    const spd = Math.hypot(this.eeVel[0], this.eeVel[1], this.eeVel[2]);
    if (spd > maxSpeed) {
      const sc = maxSpeed / spd;
      this.eeVel[0] *= sc; this.eeVel[1] *= sc; this.eeVel[2] *= sc;
    }
    for (let i = 0; i < 3; i++) this.eePos[i] += this.eeVel[i] * safeDt;
    const m = 0.048;
    this.eePos[0] = clamp(this.eePos[0], TANK.minX + m, TANK.maxX - m);
    this.eePos[1] = clamp(this.eePos[1], TANK.minY + m, TANK.maxY - m);
    this.eePos[2] = clamp(this.eePos[2], 0.042, 0.44);

    this.followLagMm = Math.hypot(
      this.targetPos[0] - this.eePos[0],
      this.targetPos[1] - this.eePos[1],
      this.targetPos[2] - this.eePos[2],
    ) * 1000.0;

    // Rotational wrist tracking with DEM hydrodynamic drag torque lag
    // (Strictly locked with 0 delta whenever wristSpinActive is false!)
    if (wristSpinActive) {
      const tauLoad = effGain * (Math.abs(this.hydroTorqueSmooth) / 0.014);
      const yawRate = Math.max(2.5, 18.0 / (1.0 + 0.85 * tauLoad));
      this.eeYaw += (this.targetYaw - this.eeYaw) * (1.0 - Math.exp(-yawRate * safeDt));
    }

    this.gripAmount += (this.targetGrip - this.gripAmount) * Math.min(1, 20.0 * safeDt);

    // Solve decoupled 5-DOF exact-tilt IK + locked/commanded wrist joint q[6] (<0.03ms!)
    const prevWorldYaw = Math.atan2(this.palmMat[1], this.palmMat[0]);
    this._solveIK(this.eePos, this.eeYaw, 8);
    const curWorldYaw = Math.atan2(this.palmMat[1], this.palmMat[0]);
    this.lastYawDelta = Math.atan2(
      Math.sin(curWorldYaw - prevWorldYaw),
      Math.cos(curWorldYaw - prevWorldYaw),
    );
    this._updateGripperAndCapsules(safeDt, false);
  }

  _updateGripperAndCapsules(dt, init) {
    const pm = this.palmMat;
    const j = this.joints;

    transformPoint(j.flange, pm, 0, 0, 0.008);
    transformPoint(j.palmRing, pm, 0, 0, 0.098);
    transformPoint(j.palm, pm, 0, 0, PALM_HUB_Z_LOCAL);
    transformPoint(j.graspCenter, pm, 0, 0, GRASP_SITE_Z_LOCAL);

    // 3-Finger geometry strictly attached to link7's palmMat (+Z_palm points downward into tank!)
    const proxAngle = 0.58 - this.gripAmount * 0.46;
    const distAngle = 0.12 - this.gripAmount * 0.54;
    const zMount = 0.114;

    let minTipZ = 999.0;
    for (let f = 0; f < 3; f++) {
      const phi = (f * 2 * Math.PI) / 3;
      const ux = Math.cos(phi), uy = Math.sin(phi);

      const mx = ux * this.fingerMountRadius;
      const my = uy * this.fingerMountRadius;
      const mz = zMount;
      transformPoint(j.fingerMounts[f], pm, mx, my, mz);

      const kx = mx + ux * (this.fingerProxLen * Math.sin(proxAngle));
      const ky = my + uy * (this.fingerProxLen * Math.sin(proxAngle));
      const kz = mz + this.fingerProxLen * Math.cos(proxAngle);
      transformPoint(j.fingerKnuckles[f], pm, kx, ky, kz);

      const tx = kx + ux * (this.fingerDistLen * Math.sin(distAngle));
      const ty = ky + uy * (this.fingerDistLen * Math.sin(distAngle));
      const tz = kz + this.fingerDistLen * Math.cos(distAngle);
      transformPoint(j.fingerTips[f], pm, tx, ty, tz);

      if (j.fingerTips[f][2] - this.fingerRad < minTipZ) {
        minTipZ = j.fingerTips[f][2] - this.fingerRad;
      }
    }
    this.tipClearanceMm = Math.max(0, (minTipZ - TANK.floorZ) * 1000.0);

    // Update 8 Coupled Collision/LBM Capsules
    const setCap = (idx, p0, p1, r) => {
      const c = this.capsules[idx];
      c.p0[0] = p0[0]; c.p0[1] = p0[1]; c.p0[2] = p0[2];
      c.p1[0] = p1[0]; c.p1[1] = p1[1]; c.p1[2] = p1[2];
      const cx = 0.5 * (p0[0] + p1[0]);
      const cy = 0.5 * (p0[1] + p1[1]);
      const cz = 0.5 * (p0[2] + p1[2]);
      if (init) {
        c.prevCx = cx; c.prevCy = cy; c.prevCz = cz;
        c.vx = c.vy = c.vz = 0;
      } else {
        c.vx = (cx - c.prevCx) / dt;
        c.vy = (cy - c.prevCy) / dt;
        c.vz = (cz - c.prevCz) / dt;
        c.prevCx = cx; c.prevCy = cy; c.prevCz = cz;
      }
      c.cx = cx; c.cy = cy; c.cz = cz;
      c.radius = r;
    };

    const hubBot = transformPoint(this._hubBot, pm, 0, 0, PALM_HUB_Z_LOCAL + 0.012);
    const hubTop = transformPoint(this._hubTop, pm, 0, 0, PALM_HUB_Z_LOCAL - 0.012);
    setCap(0, j.flange, j.palm, 0.019);
    setCap(1, hubTop, hubBot, 0.036);
    for (let f = 0; f < 3; f++) {
      setCap(2 + f * 2, j.fingerMounts[f], j.fingerKnuckles[f], this.fingerRad);
      setCap(3 + f * 2, j.fingerKnuckles[f], j.fingerTips[f], this.fingerRad * 0.92);
    }
  }
}
