// ============================================================================
// TRUE WebGPU WGSL Compute Fluid Solver:
//   - 3D Incompressible Navier-Stokes Velocity-Pressure Grid (24 x 24 x 16)
//     (Force Injection -> Semi-Lagrangian Advection -> Divergence -> 6x Jacobi -> Projection)
//   - Coupled 48 x 48 Free-Surface Wave Equation + Velocity Foam Map
//   - Zero-Stall Double-Buffered Async Readback to CPU DEM Particles!
// ============================================================================

import { TANK } from './robot_arm.js';

const COMPUTE_WGSL = /* wgsl */ `
struct SimUniforms {
  gridDim    : vec4<u32>,   // nx, ny, nz, waveN
  tankMin    : vec4<f32>,   // minX, minY, floorZ, waterLevel
  tankSize   : vec4<f32>,   // Lx, Ly, Lz, dt
  fluidParam : vec4<f32>,   // viscosity, waveDamping, swirlStrength, moverCount
};

struct Mover {
  posRad : vec4<f32>,       // cx, cy, cz, radius
  velStr : vec4<f32>,       // vx, vy, vz, strength
};

@group(0) @binding(0) var<uniform> sim : SimUniforms;
@group(0) @binding(1) var<storage, read> movers : array<Mover>;
@group(0) @binding(2) var<storage, read> velIn : array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> velOut : array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> presIn : array<f32>;
@group(0) @binding(5) var<storage, read_write> presOut : array<f32>;
@group(0) @binding(6) var<storage, read> waveIn : array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> waveOut : array<vec4<f32>>;

fn idx3(x: u32, y: u32, z: u32) -> u32 {
  return (z * sim.gridDim.y + y) * sim.gridDim.x + x;
}

fn idx2(x: u32, y: u32) -> u32 {
  return y * sim.gridDim.w + x;
}

fn sampleVelTrilinear(fx: f32, fy: f32, fz: f32) -> vec3<f32> {
  let nx = f32(sim.gridDim.x);
  let ny = f32(sim.gridDim.y);
  let nz = f32(sim.gridDim.z);
  let cx = clamp(fx, 0.0, nx - 1.001);
  let cy = clamp(fy, 0.0, ny - 1.001);
  let cz = clamp(fz, 0.0, nz - 1.001);
  let x0 = u32(cx); let y0 = u32(cy); let z0 = u32(cz);
  let x1 = min(sim.gridDim.x - 1u, x0 + 1u);
  let y1 = min(sim.gridDim.y - 1u, y0 + 1u);
  let z1 = min(sim.gridDim.z - 1u, z0 + 1u);
  let tx = cx - f32(x0);
  let ty = cy - f32(y0);
  let tz = cz - f32(z0);

  let c000 = velIn[idx3(x0, y0, z0)].xyz;
  let c100 = velIn[idx3(x1, y0, z0)].xyz;
  let c010 = velIn[idx3(x0, y1, z0)].xyz;
  let c110 = velIn[idx3(x1, y1, z0)].xyz;
  let c001 = velIn[idx3(x0, y0, z1)].xyz;
  let c101 = velIn[idx3(x1, y0, z1)].xyz;
  let c011 = velIn[idx3(x0, y1, z1)].xyz;
  let c111 = velIn[idx3(x1, y1, z1)].xyz;

  let c00 = mix(c000, c100, tx);
  let c10 = mix(c010, c110, tx);
  let c01 = mix(c001, c101, tx);
  let c11 = mix(c011, c111, tx);
  return mix(mix(c00, c10, ty), mix(c01, c11, ty), tz);
}

// Pass 1: 3D Semi-Lagrangian Advection + Viscous Diffusion + Arm/Particle Momentum Injection
@compute @workgroup_size(4, 4, 4)
fn cs_advect_and_inject(@builtin(global_invocation_id) gid: vec3<u32>) {
  let nx = sim.gridDim.x; let ny = sim.gridDim.y; let nz = sim.gridDim.z;
  if (gid.x >= nx || gid.y >= ny || gid.z >= nz) { return; }
  let id = idx3(gid.x, gid.y, gid.z);

  // Solid tank boundaries: no-through-flow
  if (gid.x == 0u || gid.x == nx - 1u || gid.y == 0u || gid.y == ny - 1u || gid.z == 0u || gid.z == nz - 1u) {
    velOut[id] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    return;
  }

  let dt = sim.tankSize.w;
  let invDx = f32(nx - 1u) / sim.tankSize.x;
  let invDy = f32(ny - 1u) / sim.tankSize.y;
  let invDz = f32(nz - 1u) / sim.tankSize.z;

  let curV = velIn[id].xyz;
  let bx = f32(gid.x) - curV.x * dt * invDx;
  let by = f32(gid.y) - curV.y * dt * invDy;
  let bz = f32(gid.z) - curV.z * dt * invDz;
  var v = sampleVelTrilinear(bx, by, bz);

  // Mild viscous diffusion + global energy damping
  let lap = velIn[idx3(gid.x - 1u, gid.y, gid.z)].xyz + velIn[idx3(gid.x + 1u, gid.y, gid.z)].xyz
          + velIn[idx3(gid.x, gid.y - 1u, gid.z)].xyz + velIn[idx3(gid.x, gid.y + 1u, gid.z)].xyz
          + velIn[idx3(gid.x, gid.y, gid.z - 1u)].xyz + velIn[idx3(gid.x, gid.y, gid.z + 1u)].xyz
          - 6.0 * curV;
  let diff = clamp(dt * (0.45 + sim.fluidParam.x * 2.2), 0.015, 0.13);
  let damp = exp(-dt * (0.55 + sim.fluidParam.x * 3.4));
  v = (v + lap * diff) * damp;

  // World position of cell center
  let wx = sim.tankMin.x + (f32(gid.x) / f32(nx - 1u)) * sim.tankSize.x;
  let wy = sim.tankMin.y + (f32(gid.y) / f32(ny - 1u)) * sim.tankSize.y;
  let wz = (f32(gid.z) / f32(nz - 1u)) * sim.tankSize.z;
  let wl = sim.tankMin.w;

  // Inject momentum from arm capsules and moving DEM particles (only inside water volume)
  if (wz <= wl + 0.04) {
    let mCount = u32(sim.fluidParam.w);
    let swirl = sim.fluidParam.z;
    for (var m: u32 = 0u; m < mCount; m = m + 1u) {
      let mv = movers[m];
      let d = vec3<f32>(wx - mv.posRad.x, wy - mv.posRad.y, wz - mv.posRad.z);
      let rInf = max(0.042, mv.posRad.w * 2.5);
      let d2 = dot(d, d);
      if (d2 < rInf * rInf) {
        let wt = clamp(exp(-d2 / (rInf * rInf * 0.42)) * mv.velStr.w * swirl, 0.0, 0.78);
        v = mix(v, mv.velStr.xyz, wt);
      }
    }
  } else {
    // Rapidly damp air cells above free surface
    v = v * 0.80;
  }

  v = clamp(v, vec3<f32>(-2.6), vec3<f32>(2.6));
  velOut[id] = vec4<f32>(v, 0.0);
}

// Pass 2: Divergence (stored in velOut[id].w so we keep binding count minimal!)
@compute @workgroup_size(4, 4, 4)
fn cs_divergence(@builtin(global_invocation_id) gid: vec3<u32>) {
  let nx = sim.gridDim.x; let ny = sim.gridDim.y; let nz = sim.gridDim.z;
  if (gid.x >= nx || gid.y >= ny || gid.z >= nz) { return; }
  let id = idx3(gid.x, gid.y, gid.z);
  if (gid.x == 0u || gid.x == nx - 1u || gid.y == 0u || gid.y == ny - 1u || gid.z == 0u || gid.z == nz - 1u) {
    velOut[id] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    presOut[id] = 0.0;
    return;
  }
  let uL = velIn[idx3(gid.x - 1u, gid.y, gid.z)].x;
  let uR = velIn[idx3(gid.x + 1u, gid.y, gid.z)].x;
  let vD = velIn[idx3(gid.x, gid.y - 1u, gid.z)].y;
  let vU = velIn[idx3(gid.x, gid.y + 1u, gid.z)].y;
  let wB = velIn[idx3(gid.x, gid.y, gid.z - 1u)].z;
  let wT = velIn[idx3(gid.x, gid.y, gid.z + 1u)].z;
  let div = 0.5 * ((uR - uL) + (vU - vD) + (wT - wB));
  velOut[id] = vec4<f32>(velIn[id].xyz, div);
  presOut[id] = presIn[id] * 0.7; // warm-start pressure
}

// Pass 3: 3D Jacobi Pressure Solver (incompressible divergence-free constraint)
@compute @workgroup_size(4, 4, 4)
fn cs_jacobi(@builtin(global_invocation_id) gid: vec3<u32>) {
  let nx = sim.gridDim.x; let ny = sim.gridDim.y; let nz = sim.gridDim.z;
  if (gid.x >= nx || gid.y >= ny || gid.z >= nz) { return; }
  let id = idx3(gid.x, gid.y, gid.z);
  let x = clamp(gid.x, 1u, nx - 2u);
  let y = clamp(gid.y, 1u, ny - 2u);
  let z = clamp(gid.z, 1u, nz - 2u);
  if (gid.x == 0u || gid.x == nx - 1u || gid.y == 0u || gid.y == ny - 1u || gid.z == 0u || gid.z == nz - 1u) {
    presOut[id] = presIn[idx3(x, y, z)];
    return;
  }
  let pSum = presIn[idx3(gid.x - 1u, gid.y, gid.z)] + presIn[idx3(gid.x + 1u, gid.y, gid.z)]
           + presIn[idx3(gid.x, gid.y - 1u, gid.z)] + presIn[idx3(gid.x, gid.y + 1u, gid.z)]
           + presIn[idx3(gid.x, gid.y, gid.z - 1u)] + presIn[idx3(gid.x, gid.y, gid.z + 1u)];
  let div = velIn[id].w;
  presOut[id] = (pSum - div) / 6.0;
}

// Pass 4: Subtract Pressure Gradient -> Divergence-Free 3D Swirl & Recirculation!
@compute @workgroup_size(4, 4, 4)
fn cs_project(@builtin(global_invocation_id) gid: vec3<u32>) {
  let nx = sim.gridDim.x; let ny = sim.gridDim.y; let nz = sim.gridDim.z;
  if (gid.x >= nx || gid.y >= ny || gid.z >= nz) { return; }
  let id = idx3(gid.x, gid.y, gid.z);
  if (gid.x == 0u || gid.x == nx - 1u || gid.y == 0u || gid.y == ny - 1u || gid.z == 0u || gid.z == nz - 1u) {
    velOut[id] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    return;
  }
  let gx = 0.5 * (presIn[idx3(gid.x + 1u, gid.y, gid.z)] - presIn[idx3(gid.x - 1u, gid.y, gid.z)]);
  let gy = 0.5 * (presIn[idx3(gid.x, gid.y + 1u, gid.z)] - presIn[idx3(gid.x, gid.y - 1u, gid.z)]);
  let gz = 0.5 * (presIn[idx3(gid.x, gid.y, gid.z + 1u)] - presIn[idx3(gid.x, gid.y, gid.z - 1u)]);
  let v = clamp(velIn[id].xyz - vec3<f32>(gx, gy, gz), vec3<f32>(-2.6), vec3<f32>(2.6));
  velOut[id] = vec4<f32>(v, 0.0);
}

// Pass 5: Coupled 2D Free-Surface Shallow-Water Wave Equation + Bow-Wave + Splash + Foam Speed
@compute @workgroup_size(8, 8, 1)
fn cs_wave_step(@builtin(global_invocation_id) gid: vec3<u32>) {
  let N = sim.gridDim.w;
  if (gid.x >= N || gid.y >= N) { return; }
  let id = idx2(gid.x, gid.y);

  // Reflecting Neumann boundary on tank glass walls
  let xm = select(gid.x - 1u, 1u, gid.x == 0u);
  let xp = select(gid.x + 1u, N - 2u, gid.x == N - 1u);
  let ym = select(gid.y - 1u, 1u, gid.y == 0u);
  let yp = select(gid.y + 1u, N - 2u, gid.y == N - 1u);

  let cur = waveIn[id];
  var h = cur.x;
  var vh = cur.y;

  let lap = waveIn[idx2(xm, gid.y)].x + waveIn[idx2(xp, gid.y)].x
          + waveIn[idx2(gid.x, ym)].x + waveIn[idx2(gid.x, yp)].x - 4.0 * h;
  vh = (vh + 0.23 * lap) * sim.fluidParam.y;

  // Coupling with 3D fluid vertical velocity uz at free-surface slice
  let fx = (f32(gid.x) / f32(N - 1u)) * f32(sim.gridDim.x - 1u);
  let fy = (f32(gid.y) / f32(N - 1u)) * f32(sim.gridDim.y - 1u);
  let fz = clamp((sim.tankMin.w / sim.tankSize.z) * f32(sim.gridDim.z - 1u), 1.0, f32(sim.gridDim.z - 2u));
  let fv = sampleVelTrilinear(fx, fy, fz);
  vh = vh + fv.z * 0.0022;

  // Direct bow-wave & splash impulse from arm capsules & spheres piercing the surface
  let wx = sim.tankMin.x + (f32(gid.x) / f32(N - 1u)) * sim.tankSize.x;
  let wy = sim.tankMin.y + (f32(gid.y) / f32(N - 1u)) * sim.tankSize.y;
  let wl = sim.tankMin.w;
  let mCount = u32(sim.fluidParam.w);
  for (var m: u32 = 0u; m < mCount; m = m + 1u) {
    let mv = movers[m];
    let surfDist = abs(mv.posRad.z - wl);
    let rSurf = mv.posRad.w + 0.095;
    if (surfDist < rSurf) {
      let dx = wx - mv.posRad.x;
      let dy = wy - mv.posRad.y;
      let wr = max(0.028, mv.posRad.w * 2.0);
      let d2 = dx * dx + dy * dy;
      if (d2 < wr * wr) {
        let g = exp(-d2 / (wr * wr * 0.42));
        let atten = clamp(1.0 - surfDist / rSurf, 0.15, 1.0);
        let bow = (dx * mv.velStr.x + dy * mv.velStr.y) * 0.14;
        let splash = -mv.velStr.z * 0.0068;
        vh = vh + clamp((bow + splash) * g * atten * mv.velStr.w, -0.015, 0.015);
      }
    }
  }

  // Gentle mean-level restoration so water volume stays rock-solid
  h = clamp((h + vh) * 0.9985, -0.085, 0.085);
  let foamSpd = clamp(length(fv) * 0.85 + abs(vh) * 28.0, 0.0, 2.0);
  waveOut[id] = vec4<f32>(h, vh, foamSpd, 0.0);
}
`;

export class WebGPUFluidCompute {
  constructor(device, world) {
    this.device = device;
    this.world = world;
    this.nx = world.gNx;
    this.ny = world.gNy;
    this.nz = world.gNz;
    this.gridCount = this.nx * this.ny * this.nz;
    this.waveN = world.waveN;
    this.waveCount = this.waveN * this.waveN;

    this.uniformData = new ArrayBuffer(64);
    this.uniformU32 = new Uint32Array(this.uniformData);
    this.uniformF32 = new Float32Array(this.uniformData);

    this.uniformBuf = device.createBuffer({
      size: 64,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.moverBuf = device.createBuffer({
      size: world.maxMovers * 8 * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });

    const velBytes = this.gridCount * 16;
    const presBytes = this.gridCount * 4;
    const waveBytes = this.waveCount * 16;

    this.velBuf = [0, 1].map(() => device.createBuffer({
      size: velBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    }));
    this.presBuf = [0, 1].map(() => device.createBuffer({
      size: presBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    }));
    this.waveBuf = [0, 1].map(() => device.createBuffer({
      size: waveBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    }));

    // Double-buffered async staging buffers for zero-stall CPU readback
    this.velStaging = [0, 1].map(() => ({
      buf: device.createBuffer({ size: velBytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }),
      mapped: false,
      pending: false,
    }));
    this.waveStaging = [0, 1].map(() => ({
      buf: device.createBuffer({ size: waveBytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }),
      mapped: false,
      pending: false,
    }));
    this.stageIdx = 0;
    this.velActive = 0;
    this.waveActive = 0;

    const module = device.createShaderModule({ code: COMPUTE_WGSL });
    this.bindGroupLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [this.bindGroupLayout] });

    this.pAdvect = device.createComputePipeline({ layout, compute: { module, entryPoint: 'cs_advect_and_inject' } });
    this.pDiv    = device.createComputePipeline({ layout, compute: { module, entryPoint: 'cs_divergence' } });
    this.pJacobi = device.createComputePipeline({ layout, compute: { module, entryPoint: 'cs_jacobi' } });
    this.pProj   = device.createComputePipeline({ layout, compute: { module, entryPoint: 'cs_project' } });
    this.pWave   = device.createComputePipeline({ layout, compute: { module, entryPoint: 'cs_wave_step' } });

    // Pre-build bind groups for all 8 ping-pong parity combinations (velPar, presPar, wavePar)
    this.bgCache = new Map();
    for (let vp = 0; vp < 2; vp++) {
      for (let pp = 0; pp < 2; pp++) {
        for (let wp = 0; wp < 2; wp++) {
          const key = (vp << 2) | (pp << 1) | wp;
          this.bgCache.set(key, device.createBindGroup({
            layout: this.bindGroupLayout,
            entries: [
              { binding: 0, resource: { buffer: this.uniformBuf } },
              { binding: 1, resource: { buffer: this.moverBuf } },
              { binding: 2, resource: { buffer: this.velBuf[vp] } },
              { binding: 3, resource: { buffer: this.velBuf[1 - vp] } },
              { binding: 4, resource: { buffer: this.presBuf[pp] } },
              { binding: 5, resource: { buffer: this.presBuf[1 - pp] } },
              { binding: 6, resource: { buffer: this.waveBuf[wp] } },
              { binding: 7, resource: { buffer: this.waveBuf[1 - wp] } },
            ],
          }));
        }
      }
    }
  }

  getActiveWaveBuffer() {
    return this.waveBuf[this.waveActive];
  }

  reset() {
    const zeroVel = new Float32Array(this.gridCount * 4);
    const zeroPres = new Float32Array(this.gridCount);
    const zeroWave = new Float32Array(this.waveCount * 4);
    for (let i = 0; i < 2; i++) {
      this.device.queue.writeBuffer(this.velBuf[i], 0, zeroVel);
      this.device.queue.writeBuffer(this.presBuf[i], 0, zeroPres);
      this.device.queue.writeBuffer(this.waveBuf[i], 0, zeroWave);
    }
  }

  encodeStep(encoder, dt, arm) {
    const w = this.world;
    w.packMoversForGpu(arm);

    // Update uniform & mover buffers
    this.uniformU32[0] = this.nx;
    this.uniformU32[1] = this.ny;
    this.uniformU32[2] = this.nz;
    this.uniformU32[3] = this.waveN;
    this.uniformF32[4] = TANK.minX;
    this.uniformF32[5] = TANK.minY;
    this.uniformF32[6] = TANK.floorZ;
    this.uniformF32[7] = w.fluid.waterLevel;
    this.uniformF32[8] = TANK.Lx;
    this.uniformF32[9] = TANK.Ly;
    this.uniformF32[10] = TANK.Lz;
    this.uniformF32[11] = Math.min(dt, 0.022);
    this.uniformF32[12] = w.fluid.viscosity;
    this.uniformF32[13] = w.fluid.waveDamping;
    this.uniformF32[14] = w.fluid.swirlStrength;
    this.uniformF32[15] = w.moverCount;

    this.device.queue.writeBuffer(this.uniformBuf, 0, this.uniformData);
    if (w.moverCount > 0) {
      this.device.queue.writeBuffer(this.moverBuf, 0, w.moverData, 0, w.moverCount * 8);
    }

    const gx = Math.ceil(this.nx / 4);
    const gy = Math.ceil(this.ny / 4);
    const gz = Math.ceil(this.nz / 4);
    const wg = Math.ceil(this.waveN / 8);

    let vp = this.velActive;
    let pp = 0;
    let wp = this.waveActive;

    const getBG = () => this.bgCache.get((vp << 2) | (pp << 1) | wp);
    const pass = encoder.beginComputePass();

    // 1. Advect + inject arm & particle momentum (vp -> 1-vp)
    pass.setPipeline(this.pAdvect);
    pass.setBindGroup(0, getBG());
    pass.dispatchWorkgroups(gx, gy, gz);
    vp = 1 - vp;

    // 2. Divergence (vp -> 1-vp, pres pp -> 1-pp)
    pass.setPipeline(this.pDiv);
    pass.setBindGroup(0, getBG());
    pass.dispatchWorkgroups(gx, gy, gz);
    vp = 1 - vp;
    pp = 1 - pp;

    // 3. 6x Jacobi Pressure Iterations (keeps incompressible recirculation crisp!)
    pass.setPipeline(this.pJacobi);
    for (let it = 0; it < 6; it++) {
      pass.setBindGroup(0, getBG());
      pass.dispatchWorkgroups(gx, gy, gz);
      pp = 1 - pp;
    }

    // 4. Subtract Pressure Gradient (vp -> 1-vp)
    pass.setPipeline(this.pProj);
    pass.setBindGroup(0, getBG());
    pass.dispatchWorkgroups(gx, gy, gz);
    vp = 1 - vp;

    // 5. 2x Coupled Free-Surface Wave Substeps (wp -> 1-wp -> wp)
    pass.setPipeline(this.pWave);
    for (let s = 0; s < 2; s++) {
      pass.setBindGroup(0, getBG());
      pass.dispatchWorkgroups(wg, wg, 1);
      wp = 1 - wp;
    }

    pass.end();
    this.velActive = vp;
    this.waveActive = wp;

    // Schedule non-blocking async copy to free staging buffer (zero stall!)
    const sIdx = this.stageIdx;
    const vs = this.velStaging[sIdx];
    const ws = this.waveStaging[sIdx];
    if (!vs.pending && !ws.pending) {
      encoder.copyBufferToBuffer(this.velBuf[vp], 0, vs.buf, 0, this.gridCount * 16);
      encoder.copyBufferToBuffer(this.waveBuf[wp], 0, ws.buf, 0, this.waveCount * 16);
      vs.pending = true;
      ws.pending = true;
      this.stageIdx = 1 - sIdx;
      this._pendingReadbackSlot = sIdx;
    } else {
      this._pendingReadbackSlot = -1;
    }
  }

  // Trigger mapAsync right after device.queue.submit()!
  kickReadback() {
    const slot = this._pendingReadbackSlot;
    if (slot === undefined || slot < 0) return;
    const vs = this.velStaging[slot];
    const ws = this.waveStaging[slot];
    const w = this.world;

    vs.buf.mapAsync(GPUMapMode.READ).then(() => {
      const f = new Float32Array(vs.buf.getMappedRange());
      const N = this.gridCount;
      for (let i = 0; i < N; i++) {
        const o = i * 4;
        w.velU[i] = f[o];
        w.velV[i] = f[o + 1];
        w.velW[i] = f[o + 2];
      }
      vs.buf.unmap();
      vs.pending = false;
    }).catch(() => { vs.pending = false; });

    ws.buf.mapAsync(GPUMapMode.READ).then(() => {
      const f = new Float32Array(ws.buf.getMappedRange());
      const N = this.waveCount;
      for (let i = 0; i < N; i++) {
        const o = i * 4;
        w.waveH[i] = f[o];
        w.waveV[i] = f[o + 1];
        w.waveSpeed[i] = f[o + 2];
      }
      ws.buf.unmap();
      ws.pending = false;
    }).catch(() => { ws.pending = false; });
  }
}
