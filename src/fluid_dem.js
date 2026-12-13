// ============================================================================
// Real-Time Two-Way Coupled 3-Species DEM + Fluid Coupling & 3-Finger Grasp
// Supports instant live adjustment of Count, Density, and Diameter for 3 species!
// ============================================================================

import { clamp } from './math3d.js?v=20261213dem';
import { TANK } from './robot_arm.js?v=20261213dem';

export const MAX_PARTICLES = 360; // Up to 120 x 3 species!

// Species colors (bright, crisp scientific palette)
export const SPECIES_COLORS = [
  [0.99, 0.80, 0.14, 1.0], // Species 0: Yellow (Light / Floating)
  [0.16, 0.86, 0.46, 1.0], // Species 1: Green  (Neutral / Suspended)
  [0.95, 0.22, 0.20, 1.0], // Species 2: Red    (Heavy / Sinking)
];

export class FluidDemWorld {
  constructor() {
    // 3 Fully Customizable Particle Species (Density, Count, Diameter)
    this.species = [
      { id: 0, name: '轻质黄球', count: 24, density: 0.62, diameterMm: 32 },
      { id: 1, name: '悬浮绿球', count: 24, density: 0.98, diameterMm: 32 },
      { id: 2, name: '重质红球', count: 8,  density: 1.85, diameterMm: 52 },
    ];

    // Fluid physical parameters
    this.fluid = {
      waterLevel: 0.225,      // meters above Z=0
      viscosity: 0.16,        // visual/drag viscosity tuning
      surfaceTension: 0.072,  // N/m (0.072 = pure water at 20°C; 0.0 = no surface tension)
      contactAngleDeg: 85.0,  // degrees (15°..160°: <90° hydrophilic climb, 90° flat, >90° hydrophobic)
      gravity: 9.81,
      waveDamping: 0.982,
      swirlStrength: 1.0,
    };

    // DEM solid contact mechanics (live-configurable elasticity, stiffness & friction coefficients)
    this.dem = {
      restitution: 0.25,      // e in [0.00, 0.92]: normal elastic restitution coefficient
      contactStiffness: 1.00, // k_n in [0.25, 2.50]: normal contact stiffness multiplier
      particleFriction: 0.28, // mu_p in [0.00, 1.00]: inter-particle Coulomb sliding friction
      wallFriction: 0.35,     // mu_w in [0.00, 1.00]: tank wall/floor & gripper Coulomb friction
      rollingFriction: 0.06,  // mu_r in [0.00, 0.45]: floor & inter-particle rolling resistance
    };

    // Flat SoA particle buffers (zero GC, fast upload to GPU instance buffer!)
    this.count = 0;
    this.px = new Float32Array(MAX_PARTICLES);
    this.py = new Float32Array(MAX_PARTICLES);
    this.pz = new Float32Array(MAX_PARTICLES);
    this.vx = new Float32Array(MAX_PARTICLES);
    this.vy = new Float32Array(MAX_PARTICLES);
    this.vz = new Float32Array(MAX_PARTICLES);
    this.rad = new Float32Array(MAX_PARTICLES);
    this.rho = new Float32Array(MAX_PARTICLES);
    this.mass = new Float32Array(MAX_PARTICLES);
    this.speciesId = new Uint8Array(MAX_PARTICLES);

    // Packed instance data for GPU rendering: 8 floats per sphere
    // [px, py, pz, radius, r, g, b, highlightFlag]
    this.instanceData = new Float32Array(MAX_PARTICLES * 8);

    // 3-Finger Grasp State
    this.graspedIdx = -1;
    this.candidateIdx = -1; // Closest grabbable sphere (shows target glow halo!)
    this.graspOffset = new Float32Array(3);
    this._graspSlipCooldown = 0.0;
    this._prevEeVel = new Float32Array(3);

    // Coarse CPU Mirror of Fluid State (updated either by WebGPU async readback OR CPU fallback solver)
    this.waveN = 48; // 48x48 free-surface heightfield
    this.waveH = new Float32Array(this.waveN * this.waveN);
    this.waveV = new Float32Array(this.waveN * this.waveN);
    this.waveSpeed = new Float32Array(this.waveN * this.waveN);

    // 3D Eulerian Velocity Grid (24 x 24 x 16 = 9,216 cells -> ultra fast coupling!)
    this.gNx = 24;
    this.gNy = 24;
    this.gNz = 16;
    const gN = this.gNx * this.gNy * this.gNz;
    this.velU = new Float32Array(gN);
    this.velV = new Float32Array(gN);
    this.velW = new Float32Array(gN);
    this.velU2 = new Float32Array(gN);
    this.velV2 = new Float32Array(gN);
    this.velW2 = new Float32Array(gN);

    // Packed impulse buffer sent to WebGPU Compute each frame (arm capsules + fastest particles)
    // Max 64 movers x 8 floats: [x, y, z, radius, vx, vy, vz, strength]
    this.maxMovers = 64;
    this.moverData = new Float32Array(this.maxMovers * 8);
    this.moverCount = 0;

    // Spatial hash for O(N) DEM sphere-sphere collisions
    this._hashDim = 12;
    this._hashHead = new Int32Array(12 * 12 * 12);
    this._hashNext = new Int32Array(MAX_PARTICLES);

    // Live GPU 3D VOF-LBM Feedback Arrays (populated async by WebGPULbmCompute!)
    this.useLbmFeedback = false;
    this.lbmHasData = false;
    this.lbmArmForce = new Float32Array(3);
    this.lbmArmUx = new Float32Array(8);
    this.lbmArmUy = new Float32Array(8);
    this.lbmArmUz = new Float32Array(8);
    this.lbmArmSub = new Float32Array(8);
    this.lbmFx = new Float32Array(MAX_PARTICLES);
    this.lbmFy = new Float32Array(MAX_PARTICLES);
    this.lbmFz = new Float32Array(MAX_PARTICLES);
    this.lbmUx = new Float32Array(MAX_PARTICLES);
    this.lbmUy = new Float32Array(MAX_PARTICLES);
    this.lbmUz = new Float32Array(MAX_PARTICLES);
    this.lbmSurfZ = new Float32Array(MAX_PARTICLES);
    this.lbmSub = new Float32Array(MAX_PARTICLES);
    this.lbmSurfZ.fill(this.fluid.waterLevel);
    this._fvel = new Float32Array(3);

    // DEM-coupled resistance outputs transferred to the robot arm every frame
    this.armWaterDrag = new Float32Array(3);
    this.armDemContactForce = new Float32Array(3);
    this.armTotalResistance = new Float32Array(3);
    this.armWaterTorqueZ = 0.0;
    this.armSubmergedFrac = 0.0;
    this._meniscusRelaxTimer = 1.2;
    this._lastTheta = this.fluid.contactAngleDeg;
    this._lastSigma = this.fluid.surfaceTension;
    this._lastWaterLevel = this.fluid.waterLevel;

    this.resetParticles();
  }

  // Called asynchronously when WebGPU 3D VOF-LBM 16KB feedback buffer arrives (0 GPU stall!)
  applyLbmFeedback(buf, nArm, nDem, fUnit, vUnit, dx, simLz = TANK.Lz) {
    let afx = 0, afy = 0, afz = 0;
    for (let a = 0; a < nArm && a < 8; a++) {
      const o = a * 8;
      // Wen 2014 LBM hydrodynamic force converted from lattice units to Newtons
      afx += buf[o + 0] * fUnit;
      afy += buf[o + 1] * fUnit;
      afz += buf[o + 2] * fUnit;
      this.lbmArmSub[a] = clamp(buf[o + 3], 0, 1);
      this.lbmArmUx[a] = buf[o + 4] * vUnit;
      this.lbmArmUy[a] = buf[o + 5] * vUnit;
      this.lbmArmUz[a] = buf[o + 6] * vUnit;
    }
    this.lbmArmForce[0] = clamp(afx, -45, 45);
    this.lbmArmForce[1] = clamp(afy, -45, 45);
    this.lbmArmForce[2] = clamp(afz, -45, 45);

    const n = Math.min(nDem, this.count);
    const alphaU = this.lbmHasData ? 0.35 : 1.0;
    const alphaZ = this.lbmHasData ? 0.25 : 1.0;
    for (let i = 0; i < n; i++) {
      const o = (nArm + i) * 8;
      this.lbmFx[i] = this.lbmFx[i] * 0.65 + (buf[o + 0] * fUnit) * 0.35;
      this.lbmFy[i] = this.lbmFy[i] * 0.65 + (buf[o + 1] * fUnit) * 0.35;
      this.lbmFz[i] = this.lbmFz[i] * 0.65 + (buf[o + 2] * fUnit) * 0.35;
      this.lbmSub[i] = clamp(buf[o + 3], 0, 1);
      const uxNew = clamp(buf[o + 4] * vUnit, -2.0, 2.0);
      const uyNew = clamp(buf[o + 5] * vUnit, -2.0, 2.0);
      const uzNew = clamp(buf[o + 6] * vUnit, -1.6, 1.6);
      this.lbmUx[i] += (uxNew - this.lbmUx[i]) * alphaU;
      this.lbmUy[i] += (uyNew - this.lbmUy[i]) * alphaU;
      this.lbmUz[i] += (uzNew - this.lbmUz[i]) * alphaU;
      const uLocSpd = Math.hypot(this.lbmUx[i], this.lbmUy[i], this.lbmUz[i]);
      if (uLocSpd < 0.006) {
        this.lbmUx[i] = 0; this.lbmUy[i] = 0; this.lbmUz[i] = 0;
      }
      const rawSz = (buf[o + 7] + 0.5) * dx;
      let targetSz = (rawSz > 0.02 && rawSz < simLz - 0.01)
        ? clamp(rawSz, this.fluid.waterLevel - 0.09, this.fluid.waterLevel + 0.11)
        : this.fluid.waterLevel;
      if (uLocSpd < 0.025 && Math.abs(targetSz - this.fluid.waterLevel) < 1.5 * dx) {
        const waveKeep = clamp(uLocSpd / 0.025, 0.0, 1.0);
        targetSz = this.fluid.waterLevel + (targetSz - this.fluid.waterLevel) * waveKeep;
      }
      this.lbmSurfZ[i] += (targetSz - this.lbmSurfZ[i]) * alphaZ;
    }
    this.lbmHasData = true;
  }

  _calcMass(radius, density) {
    const vol = (4 / 3) * Math.PI * radius * radius * radius;
    return Math.max(0.002, density * 1000.0 * vol);
  }

  resetParticles() {
    this.count = 0;
    this.graspedIdx = -1;
    this.candidateIdx = -1;
    this.lbmHasData = false;
    this.lbmArmForce.fill(0);
    this.armWaterDrag.fill(0);
    this.armDemContactForce.fill(0);
    this.armTotalResistance.fill(0);
    this.armWaterTorqueZ = 0.0;
    this.armSubmergedFrac = 0.0;
    this._meniscusRelaxTimer = 1.2;
    this.lbmSurfZ.fill(this.fluid.waterLevel);
    this.waveH.fill(0);
    this.waveV.fill(0);
    this.waveSpeed.fill(0);
    this.velU.fill(0);
    this.velV.fill(0);
    this.velW.fill(0);

    // Deterministic-friendly pseudo-random with nice initial stratification
    let seed = 13379;
    const rand = () => {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      return seed / 4294967296;
    };

    // Spawn heavy species first at bottom, then medium, then light near top
    for (let s = 2; s >= 0; s--) {
      const sp = this.species[s];
      const r = sp.diameterMm * 0.0005;
      for (let k = 0; k < sp.count && this.count < MAX_PARTICLES; k++) {
        this._spawnOne(s, r, sp.density, rand, false);
      }
    }
    this.packInstanceData();
  }

  _spawnOne(sid, r, density, randFn, dropFromAbove) {
    if (this.count >= MAX_PARTICLES) return;
    const i = this.count++;
    const pad = r + 0.015;
    let bestX = 0, bestY = 0, bestZ = 0.1;

    for (let attempt = 0; attempt < 24; attempt++) {
      const x = TANK.minX + pad + randFn() * (TANK.Lx - 2 * pad);
      const y = TANK.minY + pad + randFn() * (TANK.Ly - 2 * pad);
      let z;
      if (dropFromAbove) {
        z = this.fluid.waterLevel + 0.05 + randFn() * 0.10;
      } else if (density > 1.15) {
        z = TANK.floorZ + r + 0.004 + randFn() * 0.06;
      } else if (density < 0.85) {
        z = this.fluid.waterLevel - r * 0.2 + (randFn() - 0.5) * 0.035;
      } else {
        z = TANK.floorZ + r + 0.04 + randFn() * Math.max(0.04, this.fluid.waterLevel - 0.08);
      }

      let ok = true;
      for (let j = 0; j < i; j++) {
        const dx = x - this.px[j], dy = y - this.py[j], dz = z - this.pz[j];
        const md = r + this.rad[j] + 0.002;
        if (dx * dx + dy * dy + dz * dz < md * md) { ok = false; break; }
      }
      bestX = x; bestY = y; bestZ = z;
      if (ok) break;
    }

    this.px[i] = bestX;
    this.py[i] = bestY;
    this.pz[i] = clamp(bestZ, TANK.floorZ + r, TANK.Lz - r - 0.01);
    this.vx[i] = 0;
    this.vy[i] = 0;
    this.vz[i] = dropFromAbove ? -0.35 : 0;
    this.rad[i] = r;
    this.rho[i] = density;
    this.mass[i] = this._calcMass(r, density);
    this.speciesId[i] = sid;
  }

  // Live update of species density (instant buoyancy reaction!)
  setSpeciesDensity(sid, newDensity) {
    const sp = this.species[sid];
    sp.density = clamp(newDensity, 0.2, 4.0);
    this._meniscusRelaxTimer = 1.2;
    for (let i = 0; i < this.count; i++) {
      if (this.speciesId[i] === sid) {
        this.rho[i] = sp.density;
        this.mass[i] = this._calcMass(this.rad[i], sp.density);
      }
    }
  }

  // Live update of species diameter
  setSpeciesDiameter(sid, newDiamMm) {
    const sp = this.species[sid];
    sp.diameterMm = clamp(newDiamMm, 14, 84);
    this._meniscusRelaxTimer = 1.2;
    const r = sp.diameterMm * 0.0005;
    for (let i = 0; i < this.count; i++) {
      if (this.speciesId[i] === sid) {
        this.rad[i] = r;
        this.mass[i] = this._calcMass(r, this.rho[i]);
        this.pz[i] = Math.max(this.pz[i], TANK.floorZ + r);
      }
    }
  }

  // Live update of species count (smoothly drops new particles or removes extras!)
  setSpeciesCount(sid, targetCount) {
    const sp = this.species[sid];
    const desired = clamp(Math.round(targetCount), 0, 120);
    sp.count = desired;

    let current = 0;
    for (let i = 0; i < this.count; i++) {
      if (this.speciesId[i] === sid) current++;
    }

    if (desired > current) {
      const addN = desired - current;
      const r = sp.diameterMm * 0.0005;
      for (let k = 0; k < addN && this.count < MAX_PARTICLES; k++) {
        this._spawnOne(sid, r, sp.density, Math.random, true);
      }
    } else if (desired < current) {
      let toRemove = current - desired;
      for (let i = this.count - 1; i >= 0 && toRemove > 0; i--) {
        if (this.speciesId[i] === sid) {
          this._removeAt(i);
          toRemove--;
        }
      }
    }
  }

  _removeAt(idx) {
    const last = this.count - 1;
    if (this.graspedIdx === idx) this.graspedIdx = -1;
    else if (this.graspedIdx === last) this.graspedIdx = idx;

    if (idx !== last) {
      this.px[idx] = this.px[last];
      this.py[idx] = this.py[last];
      this.pz[idx] = this.pz[last];
      this.vx[idx] = this.vx[last];
      this.vy[idx] = this.vy[last];
      this.vz[idx] = this.vz[last];
      this.rad[idx] = this.rad[last];
      this.rho[idx] = this.rho[last];
      this.mass[idx] = this.mass[last];
      this.speciesId[idx] = this.speciesId[last];
    }
    this.count--;
  }

  sampleWaveHeight(x, y) {
    const N = this.waveN;
    const fx = clamp((x - TANK.minX) / TANK.Lx, 0, 0.999) * (N - 1);
    const fy = clamp((y - TANK.minY) / TANK.Ly, 0, 0.999) * (N - 1);
    const x0 = fx | 0, y0 = fy | 0;
    const x1 = Math.min(N - 1, x0 + 1), y1 = Math.min(N - 1, y0 + 1);
    const tx = fx - x0, ty = fy - y0;
    const h00 = this.waveH[y0 * N + x0];
    const h10 = this.waveH[y0 * N + x1];
    const h01 = this.waveH[y1 * N + x0];
    const h11 = this.waveH[y1 * N + x1];
    const h = (h00 * (1 - tx) + h10 * tx) * (1 - ty) + (h01 * (1 - tx) + h11 * tx) * ty;
    return this.fluid.waterLevel + h;
  }

  sampleFluidVel(x, y, z, out) {
    const nx = this.gNx, ny = this.gNy, nz = this.gNz;
    const fx = clamp((x - TANK.minX) / TANK.Lx, 0, 0.999) * (nx - 1);
    const fy = clamp((y - TANK.minY) / TANK.Ly, 0, 0.999) * (ny - 1);
    const fz = clamp(z / TANK.Lz, 0, 0.999) * (nz - 1);
    const x0 = fx | 0, y0 = fy | 0, z0 = fz | 0;
    const x1 = Math.min(nx - 1, x0 + 1);
    const y1 = Math.min(ny - 1, y0 + 1);
    const z1 = Math.min(nz - 1, z0 + 1);
    const tx = fx - x0, ty = fy - y0, tz = fz - z0;
    const stride = nx * ny;

    const sample = (arr) => {
      const i000 = z0 * stride + y0 * nx + x0;
      const i100 = z0 * stride + y0 * nx + x1;
      const i010 = z0 * stride + y1 * nx + x0;
      const i110 = z0 * stride + y1 * nx + x1;
      const i001 = z1 * stride + y0 * nx + x0;
      const i101 = z1 * stride + y0 * nx + x1;
      const i011 = z1 * stride + y1 * nx + x0;
      const i111 = z1 * stride + y1 * nx + x1;
      const c00 = arr[i000] * (1 - tx) + arr[i100] * tx;
      const c10 = arr[i010] * (1 - tx) + arr[i110] * tx;
      const c01 = arr[i001] * (1 - tx) + arr[i101] * tx;
      const c11 = arr[i011] * (1 - tx) + arr[i111] * tx;
      const c0 = c00 * (1 - ty) + c10 * ty;
      const c1 = c01 * (1 - ty) + c11 * ty;
      return c0 * (1 - tz) + c1 * tz;
    };

    out[0] = sample(this.velU);
    out[1] = sample(this.velV);
    out[2] = sample(this.velW);
  }

  // Fast CPU fluid fallback step (used when WebGL2 fallback is active, or to mirror subtle drag)
  stepCpuFluid(dt, arm) {
    const nx = this.gNx, ny = this.gNy, nz = this.gNz;
    const stride = nx * ny;
    const u = this.velU, v = this.velV, w = this.velW;
    const u2 = this.velU2, v2 = this.velV2, w2 = this.velW2;

    // 1. Inject arm & moving particles into 3D velocity grid + wave heightfield
    this._injectMoverField(dt, arm, u, v, w);

    // 2. Fast 3D diffusion + advection + wall boundary damping
    const damp = Math.exp(-dt * (0.65 + this.fluid.viscosity * 3.8));
    const diff = clamp(dt * (0.45 + this.fluid.viscosity * 2.2), 0.02, 0.14);
    const invDx = nx / TANK.Lx;
    const invDz = nz / TANK.Lz;

    for (let z = 1; z < nz - 1; z++) {
      const zOff = z * stride;
      for (let y = 1; y < ny - 1; y++) {
        const yOff = zOff + y * nx;
        for (let x = 1; x < nx - 1; x++) {
          const idx = yOff + x;
          // Semi-Lagrangian backtrace
          const bx = clamp(x - u[idx] * dt * invDx, 1, nx - 2.001);
          const by = clamp(y - v[idx] * dt * invDx, 1, ny - 2.001);
          const bz = clamp(z - w[idx] * dt * invDz, 1, nz - 2.001);
          const ix = bx | 0, iy = by | 0, iz = bz | 0;
          const bIdx = iz * stride + iy * nx + ix;

          const lapU = u[idx - 1] + u[idx + 1] + u[idx - nx] + u[idx + nx] + u[idx - stride] + u[idx + stride] - 6 * u[idx];
          const lapV = v[idx - 1] + v[idx + 1] + v[idx - nx] + v[idx + nx] + v[idx - stride] + v[idx + stride] - 6 * v[idx];
          const lapW = w[idx - 1] + w[idx + 1] + w[idx - nx] + w[idx + nx] + w[idx - stride] + w[idx + stride] - 6 * w[idx];

          // Gentle swirl preservation & buoyancy-pressure restoration on wall hits
          let nu = (u[bIdx] + diff * lapU) * damp;
          let nv = (v[bIdx] + diff * lapV) * damp;
          let nw = (w[bIdx] + diff * lapW) * damp;

          // Approximate wall deflection (creates realistic tank recirculation!)
          if (x <= 2 && nu < 0) nu *= -0.35;
          if (x >= nx - 3 && nu > 0) nu *= -0.35;
          if (y <= 2 && nv < 0) nv *= -0.35;
          if (y >= ny - 3 && nv > 0) nv *= -0.35;
          if (z <= 1 && nw < 0) nw *= -0.25;

          u2[idx] = clamp(nu, -2.5, 2.5);
          v2[idx] = clamp(nv, -2.5, 2.5);
          w2[idx] = clamp(nw, -2.5, 2.5);
        }
      }
    }

    // Swap velocity buffers
    this.velU = u2; this.velU2 = u;
    this.velV = v2; this.velV2 = v;
    this.velW = w2; this.velW2 = w;

    // 3. Coupled 2D Free-Surface Shallow-Water Wave Equation (2 substeps for crisp ripples!)
    const N = this.waveN;
    const h = this.waveH;
    const hv = this.waveV;
    const spdArr = this.waveSpeed;
    const c2 = 0.24; // Courant-stable wave speed squared
    const wdamp = this.fluid.waveDamping;

    for (let sub = 0; sub < 2; sub++) {
      for (let y = 1; y < N - 1; y++) {
        const row = y * N;
        for (let x = 1; x < N - 1; x++) {
          const i = row + x;
          const lap = h[i - 1] + h[i + 1] + h[i - N] + h[i + N] - 4 * h[i];
          hv[i] = (hv[i] + c2 * lap) * wdamp;
        }
      }
      // Neumann reflecting tank walls
      for (let k = 0; k < N; k++) {
        h[k] = h[N + k];
        h[(N - 1) * N + k] = h[(N - 2) * N + k];
        h[k * N] = h[k * N + 1];
        h[k * N + (N - 1)] = h[k * N + (N - 2)];
      }
      let meanH = 0;
      for (let i = 0; i < N * N; i++) {
        h[i] = clamp(h[i] + hv[i], -0.085, 0.085);
        meanH += h[i];
      }
      meanH /= (N * N);
      for (let i = 0; i < N * N; i++) h[i] -= meanH * 0.15;
    }

    // Surface foam speed map from 3D velocity at water surface
    const zSurf = clamp(Math.round((this.fluid.waterLevel / TANK.Lz) * (nz - 1)), 1, nz - 2);
    for (let y = 0; y < N; y++) {
      const gy = clamp(Math.floor((y / (N - 1)) * (ny - 1)), 0, ny - 1);
      for (let x = 0; x < N; x++) {
        const gx = clamp(Math.floor((x / (N - 1)) * (nx - 1)), 0, nx - 1);
        const gi = zSurf * stride + gy * nx + gx;
        const velMag = Math.hypot(this.velU[gi], this.velV[gi], this.velW[gi]);
        const slopeMag = Math.abs(hv[y * N + x]) * 26.0;
        spdArr[y * N + x] = clamp(velMag * 0.85 + slopeMag, 0, 2.0);
      }
    }
  }

  _injectMoverField(dt, arm, u, v, w) {
    const nx = this.gNx, ny = this.gNy, nz = this.gNz;
    const stride = nx * ny;
    const N = this.waveN;
    const wl = this.fluid.waterLevel;
    const swirl = this.fluid.swirlStrength;

    const injectSphere = (cx, cy, cz, radius, vx, vy, vz, gain) => {
      const spd = Math.hypot(vx, vy, vz);
      if (spd < 0.008) return;
      if (cz - radius > wl + 0.03) return;

      const fx = ((cx - TANK.minX) / TANK.Lx) * (nx - 1);
      const fy = ((cy - TANK.minY) / TANK.Ly) * (ny - 1);
      const fz = (cz / TANK.Lz) * (nz - 1);
      const rCells = Math.max(1.8, (radius / TANK.Lx) * nx * 2.4);
      const ix0 = Math.max(1, Math.floor(fx - rCells));
      const ix1 = Math.min(nx - 2, Math.ceil(fx + rCells));
      const iy0 = Math.max(1, Math.floor(fy - rCells));
      const iy1 = Math.min(ny - 2, Math.ceil(fy + rCells));
      const iz0 = Math.max(1, Math.floor(fz - rCells));
      const iz1 = Math.min(nz - 2, Math.ceil(fz + rCells));

      const invR2 = 1.0 / (rCells * rCells + 0.25);
      for (let z = iz0; z <= iz1; z++) {
        const dz = z - fz;
        for (let y = iy0; y <= iy1; y++) {
          const dy = y - fy;
          for (let x = ix0; x <= ix1; x++) {
            const dx = x - fx;
            const d2 = dx * dx + dy * dy + dz * dz;
            if (d2 > rCells * rCells) continue;
            const wt = Math.exp(-d2 * invR2 * 2.2) * gain * swirl;
            const idx = z * stride + y * nx + x;
            u[idx] += (vx - u[idx]) * clamp(wt, 0, 0.72);
            v[idx] += (vy - v[idx]) * clamp(wt, 0, 0.72);
            w[idx] += (vz - w[idx]) * clamp(wt, 0, 0.72);
          }
        }
      }

      // Free-surface ripple / bow-wave displacement when near or piercing water surface
      const surfDist = Math.abs(cz - wl);
      if (surfDist < radius + 0.09) {
        const wx = ((cx - TANK.minX) / TANK.Lx) * (N - 1);
        const wy = ((cy - TANK.minY) / TANK.Ly) * (N - 1);
        const wr = Math.max(1.5, (radius / TANK.Lx) * N * 1.9);
        const x0 = Math.max(1, Math.floor(wx - wr));
        const x1 = Math.min(N - 2, Math.ceil(wx + wr));
        const y0 = Math.max(1, Math.floor(wy - wr));
        const y1 = Math.min(N - 2, Math.ceil(wy + wr));
        const depthAtten = clamp(1.0 - surfDist / (radius + 0.095), 0.15, 1.0);

        for (let y = y0; y <= y1; y++) {
          const dy = y - wy;
          for (let x = x0; x <= x1; x++) {
            const dx = x - wx;
            const d2 = dx * dx + dy * dy;
            if (d2 > wr * wr) continue;
            const g = Math.exp(-d2 / (wr * wr * 0.45));
            // Bow wave ahead (+) and trough behind (-) plus vertical splash!
            const bow = (dx * vx + dy * vy) * 0.0085;
            const splash = -vz * 0.0095;
            this.waveV[y * N + x] += clamp((bow + splash) * g * depthAtten * gain, -0.018, 0.018);
          }
        }
      }
    };

    // Inject all 8 robot arm gripper capsules
    for (let c = 0; c < arm.capsules.length; c++) {
      const cap = arm.capsules[c];
      injectSphere(cap.cx, cap.cy, cap.cz, cap.radius * 1.35, cap.vx, cap.vy, cap.vz, 0.62);
    }

    // Inject moving DEM spheres
    for (let i = 0; i < this.count; i++) {
      const spd = Math.hypot(this.vx[i], this.vy[i], this.vz[i]);
      if (spd > 0.05) {
        injectSphere(this.px[i], this.py[i], this.pz[i], this.rad[i], this.vx[i], this.vy[i], this.vz[i], 0.32);
      }
    }
  }

  // Pack active movers for WebGPU WGSL Compute Fluid Shader
  packMoversForGpu(arm) {
    let m = 0;
    const out = this.moverData;
    const push = (x, y, z, r, vx, vy, vz, str) => {
      if (m >= this.maxMovers) return;
      const o = m * 8;
      out[o + 0] = x; out[o + 1] = y; out[o + 2] = z; out[o + 3] = r;
      out[o + 4] = vx; out[o + 5] = vy; out[o + 6] = vz; out[o + 7] = str;
      m++;
    };
    for (let c = 0; c < arm.capsules.length; c++) {
      const cap = arm.capsules[c];
      push(cap.cx, cap.cy, cap.cz, cap.radius * 1.4, cap.vx, cap.vy, cap.vz, 0.72);
    }
    for (let i = 0; i < this.count && m < this.maxMovers; i++) {
      const sp = Math.hypot(this.vx[i], this.vy[i], this.vz[i]);
      if (sp > 0.03) {
        push(this.px[i], this.py[i], this.pz[i], this.rad[i], this.vx[i], this.vy[i], this.vz[i], 0.35);
      }
    }
    this.moverCount = m;
  }

  // Full 3D DEM + Buoyancy + Hydrodynamic Drag + 3-Finger Grasp Step (substepped for rock-solid contacts!)
  stepDemAndGrasp(dt, arm) {
    const safeDt = Math.min(Math.max(dt, 1 / 240), 0.025);
    const substeps = 3;
    const sdt = safeDt / substeps;
    const g = this.fluid.gravity;
    const fvel = this._fvel;

    // Live DEM contact mechanics parameters
    const eRest = clamp(this.dem.restitution, 0.0, 0.94);
    const kStiff = clamp(this.dem.contactStiffness, 0.20, 3.00);
    const muP = clamp(this.dem.particleFriction, 0.0, 1.20);
    const muW = clamp(this.dem.wallFriction, 0.0, 1.20);
    const muR = clamp(this.dem.rollingFriction, 0.0, 0.60);
    const vRest = Math.max(0.024, 0.12 * (1.0 - 0.80 * eRest));
    const posStiff = clamp(0.18 + 0.50 * Math.min(kStiff, 1.60), 0.18, 0.95);
    const armPosStiff = clamp(0.32 + 0.68 * Math.min(kStiff, 1.05), 0.32, 1.0);
    const graspSpring = clamp(0.32 + 0.24 * Math.min(kStiff, 1.50), 0.30, 0.72);

    const invSafeDt = 1.0 / safeDt;
    const eeAx = clamp((arm.eeVel[0] - this._prevEeVel[0]) * invSafeDt, -35, 35);
    const eeAy = clamp((arm.eeVel[1] - this._prevEeVel[1]) * invSafeDt, -35, 35);
    const eeAz = clamp((arm.eeVel[2] - this._prevEeVel[2]) * invSafeDt, -35, 35);
    this._prevEeVel[0] = arm.eeVel[0];
    this._prevEeVel[1] = arm.eeVel[1];
    this._prevEeVel[2] = arm.eeVel[2];
    if (this._graspSlipCooldown > 0) {
      this._graspSlipCooldown = Math.max(0, this._graspSlipCooldown - safeDt);
    }

    if (
      Math.abs(this.fluid.contactAngleDeg - this._lastTheta) > 0.05
      || Math.abs(this.fluid.surfaceTension - this._lastSigma) > 1e-4
      || Math.abs(this.fluid.waterLevel - this._lastWaterLevel) > 1e-4
    ) {
      this._lastTheta = this.fluid.contactAngleDeg;
      this._lastSigma = this.fluid.surfaceTension;
      this._lastWaterLevel = this.fluid.waterLevel;
      this._meniscusRelaxTimer = 1.1;
    } else if (this._meniscusRelaxTimer > 0) {
      this._meniscusRelaxTimer = Math.max(0, this._meniscusRelaxTimer - safeDt);
    }

    // 1. Evaluate 3-Finger Grasp Candidate & Lock/Release
    const gc = arm.joints.graspCenter;
    let bestCand = -1;
    let bestDist = 999.0;
    for (let i = 0; i < this.count; i++) {
      const d = Math.hypot(this.px[i] - gc[0], this.py[i] - gc[1], this.pz[i] - gc[2]);
      const reach = this.rad[i] + 0.042;
      if (d < reach && d < bestDist) {
        bestDist = d;
        bestCand = i;
      }
    }
    this.candidateIdx = bestCand;

    if (arm.gripAmount > 0.55) {
      if (this.graspedIdx < 0 && bestCand >= 0 && this._graspSlipCooldown <= 0) {
        this.graspedIdx = bestCand;
        const ox = this.px[bestCand] - gc[0];
        const oy = this.py[bestCand] - gc[1];
        const oz = this.pz[bestCand] - gc[2];
        const on = Math.hypot(ox, oy, oz);
        const capOff = Math.min(on, 0.012);
        const sc = on > 1e-6 ? capOff / on : 0;
        this.graspOffset[0] = ox * sc;
        this.graspOffset[1] = oy * sc;
        this.graspOffset[2] = oz * sc;
      } else if (this.graspedIdx >= 0 && Math.abs(arm.lastYawDelta) > 1e-6) {
        // Rotate grasped offset smoothly with continuous wrist spin
        const cYaw = Math.cos(arm.lastYawDelta);
        const sYaw = Math.sin(arm.lastYawDelta);
        const ox = this.graspOffset[0], oy = this.graspOffset[1];
        this.graspOffset[0] = cYaw * ox - sYaw * oy;
        this.graspOffset[1] = sYaw * ox + cYaw * oy;
      }
    } else if (arm.gripAmount < 0.35 && this.graspedIdx >= 0) {
      // Clean release with arm's velocity inherited!
      this.vx[this.graspedIdx] = arm.eeVel[0] * 0.92;
      this.vy[this.graspedIdx] = arm.eeVel[1] * 0.92;
      this.vz[this.graspedIdx] = arm.eeVel[2] * 0.92;
      this.graspedIdx = -1;
    }

    // Coulomb friction pinch slip check: ultra-low gripper friction (mu_w -> 0) can drop heavy balls under high load/jerk!
    if (this.graspedIdx >= 0 && this.graspedIdx < this.count) {
      const gi = this.graspedIdx;
      const rG = this.rad[gi];
      const mG = this.mass[gi];
      const useLbmG = this.useLbmFeedback && this.lbmHasData;
      const surfZG = useLbmG ? this.lbmSurfZ[gi] : this.sampleWaveHeight(this.px[gi], this.py[gi]);
      const subFracG = clamp((surfZG - (this.pz[gi] - rG)) / (2 * rG), 0, 1);
      const volG = (4 / 3) * Math.PI * rG * rG * rG;
      const appWeightZ = (mG - 1000.0 * volG * subFracG) * g;
      const loadForce = Math.hypot(mG * eeAx, mG * eeAy, mG * eeAz + appWeightZ);
      const gripClamp = clamp((arm.gripAmount - 0.35) / 0.65, 0.25, 1.0);
      const maxHoldForce = (0.48 + 16.5 * muW) * gripClamp;
      if (loadForce > maxHoldForce) {
        this.vx[gi] = arm.eeVel[0] * 0.85;
        this.vy[gi] = arm.eeVel[1] * 0.85;
        this.vz[gi] = arm.eeVel[2] * 0.85 - 0.05;
        this.graspedIdx = -1;
        this._graspSlipCooldown = 0.38;
      }
    }

    // 2. Compute Arm Hydrodynamic Water Drag & Wrist Torque inside DEM Coupling
    //    (TRUE GPU VOF-LBM Wen-2014 + submerged capsule quadratic/viscous drag + grasped ball load)
    let fxArm = 0, fyArm = 0, fzArm = 0;
    let tauZ = 0.0;
    let subSum = 0.0;
    const palmX = arm.joints.palm[0];
    const palmY = arm.joints.palm[1];
    const cdBase = 1.15 + this.fluid.viscosity * 2.6;
    const viscLin = 120.0 * this.fluid.viscosity + 18.0;

    if (this.useLbmFeedback && this.lbmHasData) {
      let vfx = 0, vfy = 0, vfz = 0;
      let estBuoyZ = 0.0;
      for (let c = 0; c < arm.capsules.length; c++) {
        const cap = arm.capsules[c];
        const subFrac = this.lbmArmSub[c];
        if (subFrac <= 0.01) continue;
        subSum += subFrac;
        const rvx = this.lbmArmUx[c] - cap.vx;
        const rvy = this.lbmArmUy[c] - cap.vy;
        const rvz = this.lbmArmUz[c] - cap.vz;
        const rspd = Math.hypot(rvx, rvy, rvz);
        const len = Math.hypot(cap.p1[0] - cap.p0[0], cap.p1[1] - cap.p0[1], cap.p1[2] - cap.p0[2]);
        const area = (2 * cap.radius * (len + cap.radius)) * subFrac;
        const k = 0.5 * 1000.0 * cdBase * area * rspd + viscLin * area;
        const cfx = k * rvx, cfy = k * rvy, cfz = k * rvz;
        vfx += cfx; vfy += cfy; vfz += cfz;
        tauZ += (cap.cx - palmX) * cfy - (cap.cy - palmY) * cfx;
        const capVol = Math.PI * cap.radius * cap.radius * (len + (4 / 3) * cap.radius);
        estBuoyZ += 1000.0 * capVol * subFrac * g;
      }
      if (subSum > 0.01) {
        // Subtract static capsule buoyancy from LBM Z-momentum so drag reflects dynamic water resistance!
        const lbmDynZ = clamp(this.lbmArmForce[2] - estBuoyZ, -14, 14);
        fxArm = 0.45 * this.lbmArmForce[0] + 0.55 * vfx;
        fyArm = 0.45 * this.lbmArmForce[1] + 0.55 * vfy;
        fzArm = 0.30 * lbmDynZ + 0.70 * vfz;
      }
    } else {
      for (let c = 0; c < arm.capsules.length; c++) {
        const cap = arm.capsules[c];
        const surfZ = this.sampleWaveHeight(cap.cx, cap.cy);
        const subFrac = clamp((surfZ - (cap.cz - cap.radius)) / (2 * cap.radius + 0.03), 0, 1);
        if (subFrac <= 0.01) continue;
        subSum += subFrac;
        this.sampleFluidVel(cap.cx, cap.cy, cap.cz, fvel);
        const rvx = fvel[0] - cap.vx;
        const rvy = fvel[1] - cap.vy;
        const rvz = fvel[2] - cap.vz;
        const rspd = Math.hypot(rvx, rvy, rvz);
        const len = Math.hypot(cap.p1[0] - cap.p0[0], cap.p1[1] - cap.p0[1], cap.p1[2] - cap.p0[2]);
        const area = (2 * cap.radius * (len + cap.radius)) * subFrac;
        const k = 0.5 * 1000.0 * cdBase * area * rspd + viscLin * area;
        const cfx = k * rvx, cfy = k * rvy, cfz = k * rvz;
        fxArm += cfx; fyArm += cfy; fzArm += cfz;
        tauZ += (cap.cx - palmX) * cfy - (cap.cy - palmY) * cfx;
      }
    }

    // Add grasped ball hydrodynamic drag + apparent weight to arm feedback!
    if (this.graspedIdx >= 0 && this.graspedIdx < this.count) {
      const gi = this.graspedIdx;
      const r = this.rad[gi];
      const useLbm = this.useLbmFeedback && this.lbmHasData;
      const surfZ = useLbm ? this.lbmSurfZ[gi] : this.sampleWaveHeight(this.px[gi], this.py[gi]);
      const subFrac = clamp((surfZ - (this.pz[gi] - r)) / (2 * r), 0, 1);
      const vol = (4 / 3) * Math.PI * r * r * r;
      const buoy = 1000.0 * vol * subFrac * g;
      const weight = this.mass[gi] * g;
      fzArm += (buoy - weight);
      if (subFrac > 0) {
        if (useLbm) {
          fvel[0] = this.lbmUx[gi]; fvel[1] = this.lbmUy[gi]; fvel[2] = this.lbmUz[gi];
        } else {
          this.sampleFluidVel(this.px[gi], this.py[gi], this.pz[gi], fvel);
        }
        const rvx = fvel[0] - arm.eeVel[0];
        const rvy = fvel[1] - arm.eeVel[1];
        const rvz = fvel[2] - arm.eeVel[2];
        const rspd = Math.hypot(rvx, rvy, rvz);
        const area = Math.PI * r * r * subFrac;
        const k = 0.5 * 1000.0 * (0.75 + this.fluid.viscosity * 1.6) * area * rspd + (80.0 * this.fluid.viscosity + 12.0) * area;
        const bfx = k * rvx, bfy = k * rvy, bfz = k * rvz;
        fxArm += bfx; fyArm += bfy; fzArm += bfz;
        tauZ += (this.px[gi] - palmX) * bfy - (this.py[gi] - palmY) * bfx;
      }
    }
    this.armWaterDrag[0] = clamp(fxArm, -45, 45);
    this.armWaterDrag[1] = clamp(fyArm, -45, 45);
    this.armWaterDrag[2] = clamp(fzArm, -45, 45);
    this.armWaterTorqueZ = clamp(tauZ, -8, 8);
    this.armSubmergedFrac = clamp(subSum / arm.capsules.length, 0, 1);

    // 3. Substepped 3D DEM Physics
    let demImpX = 0.0, demImpY = 0.0, demImpZ = 0.0;
    const n = this.count;
    for (let sub = 0; sub < substeps; sub++) {
      // 3a. Gravity, Buoyancy, Fluid Drag, Added-Mass, and Surface Wave Surfing
      for (let i = 0; i < n; i++) {
        if (i === this.graspedIdx) {
          // Spring-damped lock inside 3-finger cage (stiffness scales with DEM contactStiffness)
          const tx = gc[0] + this.graspOffset[0];
          const ty = gc[1] + this.graspOffset[1];
          const tz = gc[2] + this.graspOffset[2];
          this.px[i] += (tx - this.px[i]) * graspSpring;
          this.py[i] += (ty - this.py[i]) * graspSpring;
          this.pz[i] += (tz - this.pz[i]) * graspSpring;
          this.vx[i] = arm.eeVel[0];
          this.vy[i] = arm.eeVel[1];
          this.vz[i] = arm.eeVel[2];
          continue;
        }

        const r = this.rad[i];
        const m = this.mass[i];
        const useLbm = this.useLbmFeedback && this.lbmHasData;
        const surfZ = useLbm ? this.lbmSurfZ[i] : this.sampleWaveHeight(this.px[i], this.py[i]);
        // Exact spherical cap submersion fraction (smooth S-curve)
        const hSub = clamp((surfZ - (this.pz[i] - r)) / (2 * r), 0, 1);
        const subVolFrac = hSub * hSub * (3 - 2 * hSub);
        const vol = (4 / 3) * Math.PI * r * r * r;
        const displacedMass = 1000.0 * vol * subVolFrac;
        // Added mass (0.5 * displaced fluid mass) stabilizes light floating balls physically!
        const mEff = m + 0.5 * displacedMass;

        // Gravity, Archimedes buoyancy, and Young-Laplace wetting meniscus capillary force
        let fzCap = 0.0;
        const inMeniscus = (hSub > 0.02 && hSub < 0.98);
        if (inMeniscus && this.fluid.surfaceTension > 1e-4) {
          // Wetted contact perimeter 2*pi*r*sin(alpha), sin(alpha) = 2*sqrt(hSub*(1-hSub))
          const sinAlpha = 2.0 * Math.sqrt(Math.max(0.0, hSub * (1.0 - hSub)));
          const thetaRad = (this.fluid.contactAngleDeg * Math.PI) / 180.0;
          // Hydrophobic (theta > 90, cos < 0) lifts sphere higher in convex dimple;
          // hydrophilic (theta < 90, cos > 0) draws sphere deeper into climbed concave meniscus
          const perim = 2.0 * Math.PI * r * sinAlpha;
          fzCap = -2.4 * perim * this.fluid.surfaceTension * Math.cos(thetaRad) * sinAlpha;
        }
        const accZ = (((displacedMass - m) * g) + fzCap) / mEff;

        if (subVolFrac > 0.001) {
          if (useLbm) {
            fvel[0] = this.lbmUx[i];
            fvel[1] = this.lbmUy[i];
            fvel[2] = this.lbmUz[i];
          } else {
            this.sampleFluidVel(this.px[i], this.py[i], this.pz[i], fvel);
          }
          const fspd = Math.hypot(fvel[0], fvel[1], fvel[2]);
          const calm = 1.0 - clamp(fspd / 0.032, 0.0, 1.0);
          const curSpd = Math.hypot(this.vx[i], this.vy[i], this.vz[i]);

          // Contact-line static equilibrium pinning: once at exact Archimedes + Young-Laplace root in calm water,
          // lock velocity to 0 so surface particles hold a rock-steady static contact angle without creeping!
          if (
            this._meniscusRelaxTimer <= 0
            && calm > 0.85
            && ((inMeniscus && Math.abs(accZ) < 0.12 && curSpd < 0.014)
              || (hSub >= 0.98 && Math.abs(accZ) < 0.05 && curSpd < 0.006))
          ) {
            this.vx[i] = 0;
            this.vy[i] = 0;
            this.vz[i] = 0;
            continue;
          }

          this.vz[i] += accZ * sdt;

          // Unconditionally stable exponential hydrodynamic drag toward local 3D fluid velocity!
          const rvx = this.vx[i] - fvel[0];
          const rvy = this.vy[i] - fvel[1];
          const rvz = this.vz[i] - fvel[2];
          const rspd = Math.hypot(rvx, rvy, rvz);
          const area = Math.PI * r * r * Math.max(0.25, subVolFrac);
          const cd = 0.65 + this.fluid.viscosity * 1.8;
          const dragCoeff = (0.5 * 1000.0 * cd * area * rspd + 6 * Math.PI * (0.045 + this.fluid.viscosity * 0.25) * r * Math.sqrt(subVolFrac)) / mEff;
          const decay = Math.exp(-clamp(dragCoeff, 0.5, 28.0) * sdt);
          this.vx[i] = fvel[0] + rvx * decay;
          this.vy[i] = fvel[1] + rvy * decay;
          this.vz[i] = fvel[2] + rvz * decay;

          // Three-phase contact-line viscous & capillary hysteresis damping across all 3 axes!
          if (inMeniscus) {
            const clDecay = Math.exp(-(9.0 + 18.0 * calm) * sdt);
            this.vx[i] = fvel[0] + (this.vx[i] - fvel[0]) * clDecay;
            this.vy[i] = fvel[1] + (this.vy[i] - fvel[1]) * clDecay;
            this.vz[i] = fvel[2] + (this.vz[i] - fvel[2]) * clDecay;
          }
        } else {
          this.vz[i] += accZ * sdt;
          // Mild air drag
          const airD = Math.exp(-0.15 * sdt);
          this.vx[i] *= airD;
          this.vy[i] *= airD;
          this.vz[i] *= airD;
        }

        // Clamp extreme velocity
        const sp = Math.hypot(this.vx[i], this.vy[i], this.vz[i]);
        if (sp > 2.0) {
          const s = 2.0 / sp;
          this.vx[i] *= s; this.vy[i] *= s; this.vz[i] *= s;
        }

        this.px[i] += this.vx[i] * sdt;
        this.py[i] += this.vy[i] * sdt;
        this.pz[i] += this.vz[i] * sdt;
      }

      // 3b. O(N) Spatial-Hash Sphere-Sphere Collisions (Position + Impulse Resolution)
      const hd = this._hashDim;
      this._hashHead.fill(-1);
      for (let i = 0; i < n; i++) {
        const cx = clamp(Math.floor(((this.px[i] - TANK.minX) / TANK.Lx) * hd), 0, hd - 1);
        const cy = clamp(Math.floor(((this.py[i] - TANK.minY) / TANK.Ly) * hd), 0, hd - 1);
        const cz = clamp(Math.floor((this.pz[i] / TANK.Lz) * hd), 0, hd - 1);
        const cell = (cz * hd + cy) * hd + cx;
        this._hashNext[i] = this._hashHead[cell];
        this._hashHead[cell] = i;
      }

      for (let i = 0; i < n; i++) {
        const cx = clamp(Math.floor(((this.px[i] - TANK.minX) / TANK.Lx) * hd), 0, hd - 1);
        const cy = clamp(Math.floor(((this.py[i] - TANK.minY) / TANK.Ly) * hd), 0, hd - 1);
        const cz = clamp(Math.floor((this.pz[i] / TANK.Lz) * hd), 0, hd - 1);
        const x0 = Math.max(0, cx - 1), x1 = Math.min(hd - 1, cx + 1);
        const y0 = Math.max(0, cy - 1), y1 = Math.min(hd - 1, cy + 1);
        const z0 = Math.max(0, cz - 1), z1 = Math.min(hd - 1, cz + 1);

        for (let zz = z0; zz <= z1; zz++) {
          for (let yy = y0; yy <= y1; yy++) {
            for (let xx = x0; xx <= x1; xx++) {
              let j = this._hashHead[(zz * hd + yy) * hd + xx];
              while (j !== -1) {
                if (j > i) {
                  const dx = this.px[i] - this.px[j];
                  const dy = this.py[i] - this.py[j];
                  const dz = this.pz[i] - this.pz[j];
                  const minDist = this.rad[i] + this.rad[j];
                  const d2 = dx * dx + dy * dy + dz * dz;
                  if (d2 < minDist * minDist && d2 > 1e-12) {
                    const dist = Math.sqrt(d2);
                    const invD = 1.0 / dist;
                    const nx = dx * invD, ny = dy * invD, nz = dz * invD;
                    const pen = minDist - dist;
                    const invMi = i === this.graspedIdx ? 0 : 1 / this.mass[i];
                    const invMj = j === this.graspedIdx ? 0 : 1 / this.mass[j];
                    const invSum = invMi + invMj;
                    if (invSum > 0) {
                      const rvx = this.vx[i] - this.vx[j];
                      const rvy = this.vy[i] - this.vy[j];
                      const rvz = this.vz[i] - this.vz[j];
                      const relSpd = Math.hypot(rvx, rvy, rvz);
                      const effPen = Math.max(0.0, pen - (relSpd < 0.012 ? 0.00008 : 0.0));
                      if (effPen > 0.0) {
                        const corr = (effPen * posStiff) / invSum;
                        this.px[i] += nx * corr * invMi;
                        this.py[i] += ny * corr * invMi;
                        this.pz[i] += nz * corr * invMi;
                        this.px[j] -= nx * corr * invMj;
                        this.py[j] -= ny * corr * invMj;
                        this.pz[j] -= nz * corr * invMj;
                      }

                      const vn = rvx * nx + rvy * ny + rvz * nz;
                      let impNormal = 0.0;
                      if (vn < -0.002) {
                        const rest = Math.abs(vn) < vRest ? 0.0 : eRest;
                        const imp = -(1.0 + rest) * vn / invSum;
                        this.vx[i] += nx * imp * invMi;
                        this.vy[i] += ny * imp * invMi;
                        this.vz[i] += nz * imp * invMi;
                        this.vx[j] -= nx * imp * invMj;
                        this.vy[j] -= ny * imp * invMj;
                        this.vz[j] -= nz * imp * invMj;
                        impNormal += imp;
                      } else if (effPen > 0.00025 && relSpd > 0.025) {
                        // Hertzian spring repulsion during active high-load compression
                        const rEff = (this.rad[i] * this.rad[j]) / minDist;
                        const springImp = (kStiff * 55.0 * Math.sqrt(effPen / Math.max(0.008, rEff)) * effPen * sdt) / invSum;
                        this.vx[i] += nx * springImp * invMi;
                        this.vy[i] += ny * springImp * invMi;
                        this.vz[i] += nz * springImp * invMi;
                        this.vx[j] -= nx * springImp * invMj;
                        this.vy[j] -= ny * springImp * invMj;
                        this.vz[j] -= nz * springImp * invMj;
                        impNormal += springImp;
                      }

                      // Tangential Coulomb sliding friction (mu_p) + inter-particle rolling resistance (mu_r)
                      const tvx = rvx - vn * nx, tvy = rvy - vn * ny, tvz = rvz - vn * nz;
                      const tspd = Math.hypot(tvx, tvy, tvz);
                      if (tspd > 1e-5) {
                        const impPress = effPen > 0.0
                          ? (((effPen * posStiff) / Math.max(sdt, 1e-4)) * 0.22) / invSum
                          : 0.0;
                        const coulombImp = muP * (impNormal + impPress);
                        const rollPairImp = (effPen > 0.0 && Math.abs(vn) < vRest * 1.25)
                          ? (muR * (0.12 + 1.8 * (effPen / minDist)) * sdt * g) / invSum
                          : 0.0;
                        const jt = Math.min(tspd / invSum, coulombImp + rollPairImp);
                        if (jt > 0.0) {
                          const fSc = jt / tspd;
                          this.vx[i] -= tvx * fSc * invMi;
                          this.vy[i] -= tvy * fSc * invMi;
                          this.vz[i] -= tvz * fSc * invMi;
                          this.vx[j] += tvx * fSc * invMj;
                          this.vy[j] += tvy * fSc * invMj;
                          this.vz[j] += tvz * fSc * invMj;
                        }
                      }
                    }
                  }
                }
                j = this._hashNext[j];
              }
            }
          }
        }
      }

      // 3c. Arm Capsule <-> Sphere Contacts (3 fingers push & stir balls physically!)
      for (let i = 0; i < n; i++) {
        if (i === this.graspedIdx) continue;
        const r = this.rad[i];
        for (let c = 0; c < arm.capsules.length; c++) {
          const cap = arm.capsules[c];
          const abx = cap.p1[0] - cap.p0[0];
          const aby = cap.p1[1] - cap.p0[1];
          const abz = cap.p1[2] - cap.p0[2];
          const ab2 = abx * abx + aby * aby + abz * abz;
          let t = 0;
          if (ab2 > 1e-10) {
            t = clamp(((this.px[i] - cap.p0[0]) * abx + (this.py[i] - cap.p0[1]) * aby + (this.pz[i] - cap.p0[2]) * abz) / ab2, 0, 1);
          }
          const cpx = cap.p0[0] + abx * t;
          const cpy = cap.p0[1] + aby * t;
          const cpz = cap.p0[2] + abz * t;
          const dx = this.px[i] - cpx;
          const dy = this.py[i] - cpy;
          const dz = this.pz[i] - cpz;
          const minD = r + cap.radius;
          const d2 = dx * dx + dy * dy + dz * dz;
          if (d2 < minD * minD && d2 > 1e-12) {
            const dist = Math.sqrt(d2);
            const nx = dx / dist, ny = dy / dist, nz = dz / dist;
            const pen = minD - dist;
            const penProj = pen * armPosStiff;
            this.px[i] += nx * penProj;
            this.py[i] += ny * penProj;
            this.pz[i] += nz * penProj;
            const rvx = this.vx[i] - cap.vx;
            const rvy = this.vy[i] - cap.vy;
            const rvz = this.vz[i] - cap.vz;
            const vn = rvx * nx + rvy * ny + rvz * nz;
            const capSpd = Math.hypot(cap.vx, cap.vy, cap.vz);
            if (vn < 0) {
              const isRestingTouch = (Math.abs(vn) < vRest && capSpd < 0.04);
              const restArm = isRestingTouch ? 0.0 : eRest;
              const bounce = 1.0 + restArm;
              const dvN = -bounce * vn + (isRestingTouch ? 0.0 : Math.min(0.45, kStiff * 45.0 * pen * sdt));
              this.vx[i] += dvN * nx;
              this.vy[i] += dvN * ny;
              this.vz[i] += dvN * nz;

              // Tangential finger-sphere Coulomb friction (mu_w)
              const tvx = rvx - vn * nx, tvy = rvy - vn * ny, tvz = rvz - vn * nz;
              const tspd = Math.hypot(tvx, tvy, tvz);
              let dvTan = 0.0;
              if (tspd > 1e-5 && muW > 0.0) {
                dvTan = Math.min(tspd, muW * (dvN + (penProj / Math.max(sdt, 1e-4)) * 0.16));
                const invT = dvTan / tspd;
                this.vx[i] -= tvx * invT;
                this.vy[i] -= tvy * invT;
                this.vz[i] -= tvz * invT;
              }

              if (isRestingTouch && capSpd < 0.015) {
                this.vx[i] *= 0.75;
                this.vy[i] *= 0.75;
                this.vz[i] *= 0.75;
                if (Math.hypot(this.vx[i], this.vy[i], this.vz[i]) < 0.016) {
                  this.vx[i] = 0; this.vy[i] = 0; this.vz[i] = 0;
                }
              }

              // Newton's 3rd Law normal + tangential reaction impulse back onto the robot arm!
              const stiffForceBoost = clamp(0.60 + 0.40 * kStiff, 0.55, 1.60);
              const impArmN = -dvN * this.mass[i] * stiffForceBoost;
              demImpX += impArmN * nx;
              demImpY += impArmN * ny;
              demImpZ += impArmN * nz;
              if (dvTan > 0.0 && tspd > 1e-5) {
                const impArmT = (dvTan * this.mass[i]) / tspd;
                demImpX += impArmT * tvx;
                demImpY += impArmT * tvy;
                demImpZ += impArmT * tvz;
              }
            }
          }
        }
      }

      // 3d. Tank Wall & Floor Boundaries (elasticity e, wall sliding friction mu_w & floor rolling friction mu_r!)
      for (let i = 0; i < n; i++) {
        if (i === this.graspedIdx) continue;
        const r = this.rad[i];
        const minX = TANK.minX + r + 0.004, maxX = TANK.maxX - r - 0.004;
        const minY = TANK.minY + r + 0.004, maxY = TANK.maxY - r - 0.004;
        const minZ = TANK.floorZ + r;
        const maxZ = TANK.Lz + 0.16;

        if (this.px[i] < minX) {
          const penW = minX - this.px[i];
          this.px[i] = minX - penW * (1.0 - armPosStiff);
          let impW = (penW * armPosStiff / Math.max(sdt, 1e-4)) * 0.14;
          if (this.vx[i] < 0) {
            const vIn = -this.vx[i];
            const restW = vIn < vRest ? 0.0 : eRest;
            this.vx[i] = restW * vIn;
            impW += (1.0 + restW) * vIn;
          }
          if (muW > 0.0 && impW > 0.0) {
            const vt = Math.hypot(this.vy[i], this.vz[i]);
            if (vt > 1e-5) {
              const s = Math.max(0.0, vt - muW * impW) / vt;
              this.vy[i] *= s; this.vz[i] *= s;
            }
          }
        } else if (this.px[i] > maxX) {
          const penW = this.px[i] - maxX;
          this.px[i] = maxX + penW * (1.0 - armPosStiff);
          let impW = (penW * armPosStiff / Math.max(sdt, 1e-4)) * 0.14;
          if (this.vx[i] > 0) {
            const vIn = this.vx[i];
            const restW = vIn < vRest ? 0.0 : eRest;
            this.vx[i] = -restW * vIn;
            impW += (1.0 + restW) * vIn;
          }
          if (muW > 0.0 && impW > 0.0) {
            const vt = Math.hypot(this.vy[i], this.vz[i]);
            if (vt > 1e-5) {
              const s = Math.max(0.0, vt - muW * impW) / vt;
              this.vy[i] *= s; this.vz[i] *= s;
            }
          }
        }

        if (this.py[i] < minY) {
          const penW = minY - this.py[i];
          this.py[i] = minY - penW * (1.0 - armPosStiff);
          let impW = (penW * armPosStiff / Math.max(sdt, 1e-4)) * 0.14;
          if (this.vy[i] < 0) {
            const vIn = -this.vy[i];
            const restW = vIn < vRest ? 0.0 : eRest;
            this.vy[i] = restW * vIn;
            impW += (1.0 + restW) * vIn;
          }
          if (muW > 0.0 && impW > 0.0) {
            const vt = Math.hypot(this.vx[i], this.vz[i]);
            if (vt > 1e-5) {
              const s = Math.max(0.0, vt - muW * impW) / vt;
              this.vx[i] *= s; this.vz[i] *= s;
            }
          }
        } else if (this.py[i] > maxY) {
          const penW = this.py[i] - maxY;
          this.py[i] = maxY + penW * (1.0 - armPosStiff);
          let impW = (penW * armPosStiff / Math.max(sdt, 1e-4)) * 0.14;
          if (this.vy[i] > 0) {
            const vIn = this.vy[i];
            const restW = vIn < vRest ? 0.0 : eRest;
            this.vy[i] = -restW * vIn;
            impW += (1.0 + restW) * vIn;
          }
          if (muW > 0.0 && impW > 0.0) {
            const vt = Math.hypot(this.vx[i], this.vz[i]);
            if (vt > 1e-5) {
              const s = Math.max(0.0, vt - muW * impW) / vt;
              this.vx[i] *= s; this.vz[i] *= s;
            }
          }
        }

        if (this.pz[i] < minZ) {
          const penF = minZ - this.pz[i];
          this.pz[i] = minZ - penF * (1.0 - armPosStiff);
          let impFloor = 0.0;
          if (this.vz[i] < 0) {
            const vInZ = -this.vz[i];
            const restF = vInZ < vRest * 1.15 ? 0.0 : eRest * 0.92;
            this.vz[i] = restF * vInZ;
            impFloor = (1.0 + restF) * vInZ;
          }
          const vh = Math.hypot(this.vx[i], this.vy[i]);
          if (vh > 1e-6) {
            const rhoP = Math.max(0.2, this.rho[i]);
            const gNetFloor = Math.max(0.35, Math.abs(rhoP - 1.0) / rhoP) * g;
            const dvImpact = muW * impFloor * 0.62;
            const aRoll = muR * (3.2 + 1.85 * gNetFloor);
            const aSlide = muW * (0.20 * gNetFloor + 0.85 * vh);
            const vhNew = Math.max(0.0, vh - (dvImpact + (aRoll + aSlide) * sdt));
            const sF = vhNew / vh;
            this.vx[i] *= sF;
            this.vy[i] *= sF;
          }
          if ((muR > 0.004 || muW > 0.004) && Math.hypot(this.vx[i], this.vy[i], this.vz[i]) < (0.002 + 0.012 * muR)) {
            this.vx[i] = 0; this.vy[i] = 0; this.vz[i] = 0;
          }
        } else if (this.pz[i] > maxZ) {
          this.pz[i] = maxZ;
          if (this.vz[i] > 0) this.vz[i] *= -Math.min(0.45, eRest);
        }
      }
    }

    // 4. Transfer DEM Water Drag + DEM Contact Reaction Force back onto the Robot Arm!
    const invDt = 1.0 / safeDt;
    this.armDemContactForce[0] = 0.65 * this.armDemContactForce[0] + 0.35 * clamp(demImpX * invDt, -12, 12);
    this.armDemContactForce[1] = 0.65 * this.armDemContactForce[1] + 0.35 * clamp(demImpY * invDt, -12, 12);
    this.armDemContactForce[2] = 0.65 * this.armDemContactForce[2] + 0.35 * clamp(demImpZ * invDt, -12, 12);
    this.armTotalResistance[0] = clamp(this.armWaterDrag[0] + this.armDemContactForce[0], -48, 48);
    this.armTotalResistance[1] = clamp(this.armWaterDrag[1] + this.armDemContactForce[1], -48, 48);
    this.armTotalResistance[2] = clamp(this.armWaterDrag[2] + this.armDemContactForce[2], -48, 48);
    arm.applyDemWaterResistance(
      this.armTotalResistance,
      this.armWaterTorqueZ,
      this.armSubmergedFrac,
      this.armWaterDrag,
      this.armDemContactForce,
    );

    this.packInstanceData();
  }

  packInstanceData() {
    const out = this.instanceData;
    for (let i = 0; i < this.count; i++) {
      const o = i * 8;
      const col = SPECIES_COLORS[this.speciesId[i]];
      out[o + 0] = this.px[i];
      out[o + 1] = this.py[i];
      out[o + 2] = this.pz[i];
      out[o + 3] = this.rad[i];
      out[o + 4] = col[0];
      out[o + 5] = col[1];
      out[o + 6] = col[2];
      // highlight: 2.0 = actively grasped, 1.0 = inside grab zone candidate, 0.0 = normal
      out[o + 7] = (i === this.graspedIdx) ? 2.0 : ((i === this.candidateIdx) ? 1.0 : 0.0);
    }
  }
}
