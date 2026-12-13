// ============================================================================
// Native WebGPU 3D PBR + TRUE 3D Volumetric VOF-LBM Water Ray-Marching Renderer
//   - Runs REAL 3D D3Q19 VOF-LBM + Smagorinsky-Lilly LES + Wen 2014 on GPU!
//   - Pass 1: Opaque 3D PBR scene -> sceneColorTex + sceneDepthTex (depth32float)
//   - Pass 2: Fullscreen 3D Volumetric VOF-LBM Ray-Marcher (directly ported from
//             k_render_water_composite in lbm_dem_solver.cu!)
//   - Pass 3: Translucent 3D aiming reticle & floor rings with exact depth test
// ============================================================================

import {
  mat4Identity, mat4Mul, mat4LookAt, mat4PerspectiveZO, mat4Invert,
  mat4Segment, clamp,
} from './math3d.js?v=20261213dem';
import {
  buildUnitBox, buildUnitSphere, buildUnitCylinder, buildUnitCone, buildUnitRing,
} from './mesh_builder.js?v=20261213dem';
import { loadPandaCadMesh, pandaMaterialParams } from './panda_mesh_loader.js?v=20261213dem';
import { TANK } from './robot_arm.js?v=20261213dem';
import { WebGPULbmCompute } from './webgpu_lbm_compute.js?v=20261213dem';

const SOLID_WGSL = /* wgsl */ `
struct FrameUniforms {
  viewProj   : mat4x4<f32>,
  invViewProj: mat4x4<f32>,
  eyePos     : vec4<f32>,   // x, y, z, time
  tankMin    : vec4<f32>,   // minX, minY, minZ(0), dx
  gridInfo   : vec4<f32>,   // nx, ny, nz, waterLevel
  screenInfo : vec4<f32>,   // width, height, 0, 0
};

struct Instance {
  m0 : vec4<f32>,
  m1 : vec4<f32>,
  m2 : vec4<f32>,
  m3 : vec4<f32>,
  color : vec4<f32>,        // rgb, alpha
  mat   : vec4<f32>,        // metallic, roughness, checkerScale, emissiveGlow
};

@group(0) @binding(0) var<uniform> frame : FrameUniforms;
@group(1) @binding(0) var<storage, read> instances : array<Instance>;

struct VSIn {
  @location(0) pos  : vec3<f32>,
  @location(1) norm : vec3<f32>,
  @location(2) uv   : vec2<f32>,
};

struct VSOut {
  @builtin(position) clipPos : vec4<f32>,
  @location(0) worldPos : vec3<f32>,
  @location(1) worldNorm : vec3<f32>,
  @location(2) color : vec4<f32>,
  @location(3) mat : vec4<f32>,
};

@vertex
fn vs_main(in: VSIn, @builtin(instance_index) ii: u32) -> VSOut {
  let inst = instances[ii];
  let model = mat4x4<f32>(inst.m0, inst.m1, inst.m2, inst.m3);
  let wp = model * vec4<f32>(in.pos, 1.0);
  let sx = max(length(inst.m0.xyz), 1e-5);
  let sy = max(length(inst.m1.xyz), 1e-5);
  let sz = max(length(inst.m2.xyz), 1e-5);
  let wn = normalize(
    (inst.m0.xyz / (sx * sx)) * in.norm.x +
    (inst.m1.xyz / (sy * sy)) * in.norm.y +
    (inst.m2.xyz / (sz * sz)) * in.norm.z
  );

  var out: VSOut;
  out.clipPos = frame.viewProj * wp;
  out.worldPos = wp.xyz;
  out.worldNorm = wn;
  out.color = inst.color;
  out.mat = inst.mat;
  return out;
}

@fragment
fn fs_main(in: VSOut, @builtin(front_facing) frontFacing: bool) -> @location(0) vec4<f32> {
  let N = normalize(select(-in.worldNorm, in.worldNorm, frontFacing));
  let V = normalize(frame.eyePos.xyz - in.worldPos);
  var base = in.color.rgb;

  if (in.mat.z > 0.5) {
    let sc = in.mat.z;
    let gx = floor(in.worldPos.x * sc);
    let gy = floor(in.worldPos.y * sc);
    let chk = ((i32(gx) + i32(gy)) & 1);
    base = base * select(0.86, 1.06, chk == 0);
    if (in.worldPos.z < frame.gridInfo.w && abs(in.worldPos.x) < 0.32 && abs(in.worldPos.y) < 0.32) {
      let t = frame.eyePos.w;
      let c1 = sin(in.worldPos.x * 28.0 + t * 2.1) * cos(in.worldPos.y * 26.0 - t * 1.7);
      let c2 = sin((in.worldPos.x + in.worldPos.y) * 34.0 - t * 2.5);
      let caustic = pow(clamp(0.5 + 0.35 * c1 + 0.25 * c2, 0.0, 1.0), 4.0);
      base = base + vec3<f32>(0.04, 0.16, 0.22) * caustic;
    }
  }

  let L1 = normalize(vec3<f32>(0.55, -0.48, 0.95));
  let L2 = normalize(vec3<f32>(-0.65, 0.55, 0.65));
  let diff1 = max(dot(N, L1), 0.0);
  let diff2 = max(dot(N, L2), 0.0);
  let rough = clamp(in.mat.y, 0.08, 0.95);
  let shin = mix(128.0, 14.0, rough);
  let spec1 = pow(max(dot(N, normalize(L1 + V)), 0.0), shin);
  let spec2 = pow(max(dot(N, normalize(L2 + V)), 0.0), shin * 0.5);
  let fres = pow(1.0 - max(dot(N, V), 0.0), 3.4);

  let ao = clamp(0.70 + 0.30 * smoothstep(0.0, 0.08, in.worldPos.z), 0.68, 1.0);
  let amb = mix(vec3<f32>(0.11, 0.15, 0.20), vec3<f32>(0.26, 0.36, 0.48), 0.5 + 0.5 * N.z) * ao;
  let metal = in.mat.x;

  var col = base * (amb + diff1 * 0.88 * vec3<f32>(1.0, 0.98, 0.94) + diff2 * 0.34 * vec3<f32>(0.74, 0.88, 1.0));
  let specTint = mix(vec3<f32>(1.0), base, metal);
  col = col + specTint * (spec1 * (0.45 + 0.55 * metal) + spec2 * 0.18);
  col = col + vec3<f32>(0.22, 0.45, 0.62) * fres * (0.14 + 0.30 * metal);

  if (in.mat.w > 0.5 && in.mat.w < 1.5) {
    let pulse = 0.65 + 0.35 * sin(frame.eyePos.w * 7.5);
    col = col + vec3<f32>(0.14, 0.94, 1.0) * (0.18 + 0.85 * fres) * pulse;
  } else if (in.mat.w >= 1.5 && in.mat.w < 2.5) {
    col = col + vec3<f32>(0.18, 1.0, 0.82) * (0.22 + 0.95 * fres);
  } else if (in.mat.w >= 2.5) {
    col = mix(col, base * 1.25, 0.72);
  }

  col = col / (col + vec3<f32>(0.85));
  col = pow(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 1.08));
  return vec4<f32>(col, in.color.a);
}
`;

// Fullscreen 3D Volumetric VOF-LBM Water Ray-Marcher
//   - Hardware-filtered 3D texture (phiTex3d) -> 1 single cached fetch vs 8 storage loads!
//   - Coarse 4x4x4 occupancy texture (occTex3d) -> skips empty air at 2.8x step size!
const RAYMARCH_WGSL = /* wgsl */ `
struct FrameUniforms {
  viewProj   : mat4x4<f32>,
  invViewProj: mat4x4<f32>,
  eyePos     : vec4<f32>,   // x, y, z, time
  tankMin    : vec4<f32>,   // minX, minY, minZ(0), dx
  gridInfo   : vec4<f32>,   // nx, ny, nz, waterLevel
  screenInfo : vec4<f32>,   // width, height, occNx, occNz
};

@group(0) @binding(0) var<uniform> frame : FrameUniforms;
@group(1) @binding(0) var sceneColor : texture_2d<f32>;
@group(1) @binding(1) var sceneDepth : texture_depth_2d;
@group(1) @binding(2) var phiTex3d   : texture_3d<f32>;
@group(1) @binding(3) var occTex3d   : texture_3d<f32>;
@group(1) @binding(4) var volSampler : sampler;

@vertex
fn vs_full(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
  var pos = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 3.0, -1.0),
    vec2<f32>(-1.0,  3.0)
  );
  return vec4<f32>(pos[vi], 0.0, 1.0);
}

fn sample_vol(worldPos: vec3<f32>, boxMin: vec3<f32>, invBoxSize: vec3<f32>) -> vec2<f32> {
  let uvw = (worldPos - boxMin) * invBoxSize;
  if (any(uvw < vec3<f32>(0.0)) || any(uvw > vec3<f32>(1.0))) {
    return vec2<f32>(0.0);
  }
  return textureSampleLevel(phiTex3d, volSampler, uvw, 0.0).rg;
}

fn sample_occ(worldPos: vec3<f32>, boxMin: vec3<f32>, invOccBox: vec3<f32>) -> f32 {
  let uvw = (worldPos - boxMin) * invOccBox;
  if (any(uvw < vec3<f32>(0.0)) || any(uvw > vec3<f32>(1.0))) {
    return 0.0;
  }
  return textureSampleLevel(occTex3d, volSampler, uvw, 0.0).r;
}

fn ray_box(ro: vec3<f32>, rd: vec3<f32>, lo: vec3<f32>, hi: vec3<f32>) -> vec2<f32> {
  let safeRd = vec3<f32>(
    select(rd.x, 1e-8, abs(rd.x) < 1e-8),
    select(rd.y, 1e-8, abs(rd.y) < 1e-8),
    select(rd.z, 1e-8, abs(rd.z) < 1e-8)
  );
  let inv = 1.0 / safeRd;
  let a = (lo - ro) * inv;
  let b = (hi - ro) * inv;
  let mn = min(a, b);
  let mx = max(a, b);
  return vec2<f32>(max(max(mn.x, mn.y), mn.z), min(min(mx.x, mx.y), mx.z));
}

fn unproject(ndc: vec3<f32>) -> vec3<f32> {
  let p = frame.invViewProj * vec4<f32>(ndc, 1.0);
  return p.xyz / p.w;
}

@fragment
fn fs_raymarch(@builtin(position) fragPos: vec4<f32>) -> @location(0) vec4<f32> {
  let pix = vec2<i32>(fragPos.xy);
  let bg = textureLoad(sceneColor, pix, 0).rgb;
  let depthVal = textureLoad(sceneDepth, pix, 0);

  let ndcX = (fragPos.x / frame.screenInfo.x) * 2.0 - 1.0;
  let ndcY = 1.0 - (fragPos.y / frame.screenInfo.y) * 2.0;

  let ro = frame.eyePos.xyz;
  let pFar = unproject(vec3<f32>(ndcX, ndcY, 0.98));
  let rd = normalize(pFar - ro);

  var t_geom = 1e6;
  if (depthVal < 0.99999) {
    let pHit = unproject(vec3<f32>(ndcX, ndcY, depthVal));
    t_geom = max(0.0, dot(pHit - ro, rd));
  }

  let dimF = frame.gridInfo.xyz;
  let dx = frame.tankMin.w;
  let boxMin = frame.tankMin.xyz;
  let invBoxSize = 1.0 / (dimF * dx);
  let occDimF = vec3<f32>(frame.screenInfo.z, frame.screenInfo.z, frame.screenInfo.w);
  let invOccBox = 1.0 / (occDimF * (4.0 * dx));

  let bmin = boxMin + vec3<f32>(dx);
  let bmax = boxMin + (dimF - vec3<f32>(1.0)) * dx;
  let span = ray_box(ro, rd, bmin, bmax);
  let t_start = max(0.0, span.x);
  let t_end = min(t_geom, span.y);

  var col = bg;
  let hit_tank = (span.y > t_start && span.x < t_geom);

  if (t_end > t_start) {
    let fine_step = 0.72 * dx;
    let air_step  = 2.80 * dx;
    let wet_step  = 2.25 * dx;
    var t = t_start;
    var last_step = fine_step;
    var first_t = -1.0;
    var thickness = 0.0;
    var surf_speed = 0.0;
    var entered_glass = false;

    let s0 = sample_vol(ro + rd * (t_start + 0.15 * dx), boxMin, invBoxSize);
    if (s0.x >= 0.42) {
      first_t = t_start;
      entered_glass = true;
      surf_speed = s0.y * 0.25;
    }

    let max_steps = i32((dimF.x + dimF.y + dimF.z) * 1.15);
    for (var k: i32 = 0; k < max_steps; k = k + 1) {
      if (t > t_end) { break; }
      let wp = ro + rd * t;

      // Fast empty-air skipping via hardware-filtered 4x4x4 occupancy volume!
      if (first_t < 0.0) {
        let occ = sample_occ(wp, boxMin, invOccBox);
        if (occ < 0.02) {
          last_step = air_step;
          t = t + air_step;
          continue;
        }
      }

      let sv = sample_vol(wp, boxMin, invBoxSize);
      let val = sv.x;
      if (val >= 0.42) {
        if (first_t < 0.0) {
          var lo = max(t_start, t - last_step);
          var hi = t;
          for (var r: i32 = 0; r < 5; r = r + 1) {
            let mid = 0.5 * (lo + hi);
            if (sample_vol(ro + rd * mid, boxMin, invBoxSize).x >= 0.42) { hi = mid; } else { lo = mid; }
          }
          first_t = hi;
          surf_speed = sample_vol(ro + rd * hi, boxMin, invBoxSize).y * 0.25;
          thickness = thickness + val * (t - hi);
        } else {
          thickness = thickness + val * wet_step;
        }
        last_step = wet_step;
        t = t + wet_step;
      } else {
        let st = select(fine_step, wet_step, first_t >= 0.0);
        last_step = st;
        t = t + st;
      }
    }

    if (first_t >= 0.0) {
      let hit_w = ro + rd * first_t;
      var n = vec3<f32>(0.0, 0.0, 1.0);
      if (entered_glass) {
        let eps = 1.8 * dx;
        if (abs(hit_w.x - bmin.x) < eps) { n = vec3<f32>(-1.0, 0.0, 0.0); }
        else if (abs(hit_w.x - bmax.x) < eps) { n = vec3<f32>(1.0, 0.0, 0.0); }
        else if (abs(hit_w.y - bmin.y) < eps) { n = vec3<f32>(0.0, -1.0, 0.0); }
        else if (abs(hit_w.y - bmax.y) < eps) { n = vec3<f32>(0.0, 1.0, 0.0); }
      } else {
        let h = 1.15 * dx;
        let g = vec3<f32>(
          sample_vol(hit_w + vec3<f32>(h, 0.0, 0.0), boxMin, invBoxSize).x - sample_vol(hit_w - vec3<f32>(h, 0.0, 0.0), boxMin, invBoxSize).x,
          sample_vol(hit_w + vec3<f32>(0.0, h, 0.0), boxMin, invBoxSize).x - sample_vol(hit_w - vec3<f32>(0.0, h, 0.0), boxMin, invBoxSize).x,
          sample_vol(hit_w + vec3<f32>(0.0, 0.0, h), boxMin, invBoxSize).x - sample_vol(hit_w - vec3<f32>(0.0, 0.0, h), boxMin, invBoxSize).x
        );
        n = select(normalize(-g), vec3<f32>(0.0, 0.0, 1.0), length(g) < 1e-5);
        if (dot(n, rd) > 0.0) { n = -n; }
      }

      let light1 = normalize(vec3<f32>(0.55, -0.45, 1.0));
      let light2 = normalize(vec3<f32>(-0.6, 0.5, 0.75));
      let ndv = max(0.0, dot(n, -rd));
      let fresnel = pow(1.0 - ndv, 3.6);
      let diff1 = max(0.0, dot(n, light1));
      let diff2 = max(0.0, dot(n, light2));
      let spec1 = pow(max(0.0, dot(n, normalize(light1 - rd))), 96.0);
      let spec2 = pow(max(0.0, dot(n, normalize(light2 - rd))), 48.0);

      let trans = vec3<f32>(exp(-thickness * 2.1), exp(-thickness * 0.95), exp(-thickness * 0.62));
      let uw_bg = bg * trans;
      let tint = select(vec3<f32>(0.05, 0.44, 0.60), vec3<f32>(0.06, 0.36, 0.50), entered_glass);
      let samt = 1.0 - exp(-thickness * select(3.0, 2.2, entered_glass));
      let wb = vec3<f32>(
        uw_bg.x * (1.0 - 0.48 * samt) + tint.x * (0.65 + 0.35 * diff1) * samt,
        uw_bg.y * (1.0 - 0.38 * samt) + tint.y * (0.65 + 0.35 * diff1 + 0.12 * diff2) * samt,
        uw_bg.z * (1.0 - 0.32 * samt) + tint.z * (0.65 + 0.35 * diff1 + 0.15 * diff2) * samt
      );
      let sky = vec3<f32>(0.70, 0.87, 0.97);
      let rw = select(0.14 + 0.62 * fresnel, 0.06 + 0.18 * fresnel, entered_glass);
      col = mix(wb, sky, rw);

      if (!entered_glass) {
        let slope_f = clamp((1.0 - abs(n.z)) * 1.35, 0.0, 1.0);
        let speed_f = clamp((surf_speed - 0.016) / 0.045, 0.0, 1.0);
        let foam = clamp(speed_f * (0.35 + 0.65 * slope_f), 0.0, 0.76);
        col = mix(col, vec3<f32>(0.95, 0.98, 1.0), foam);
        col = col + vec3<f32>(0.88 * spec1 + 0.28 * spec2);
      } else {
        col = col + vec3<f32>(0.18 * spec1);
      }
    }
  }

  // Crisp glass tank wall Fresnel edge reflection (clamped to visual tank height 0.44m)
  let glassTop = min(bmax.z - 0.5 * dx, 0.44);
  if (hit_tank && span.x > 0.0 && span.x < t_geom) {
    let ew = ro + rd * span.x;
    if (ew.z < glassTop) {
      var gn = vec3<f32>(0.0, 0.0, 1.0);
      let eps = 1.5 * dx;
      if (abs(ew.x - bmin.x) < eps) { gn = vec3<f32>(-1.0, 0.0, 0.0); }
      else if (abs(ew.x - bmax.x) < eps) { gn = vec3<f32>(1.0, 0.0, 0.0); }
      else if (abs(ew.y - bmin.y) < eps) { gn = vec3<f32>(0.0, -1.0, 0.0); }
      else if (abs(ew.y - bmax.y) < eps) { gn = vec3<f32>(0.0, 1.0, 0.0); }
      let sheen = 0.03 + 0.09 * pow(1.0 - max(0.0, dot(gn, -rd)), 4.0);
      col = mix(col, vec3<f32>(0.78, 0.90, 0.97), sheen);
    }
  }

  return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
`;

export class WebGPURenderer {
  constructor(canvas, world, initialGridNx = 150, initialGridNz = 150) {
    this.canvas = canvas;
    this.world = world;
    this.initialGridNx = initialGridNx;
    this.initialGridNz = initialGridNz;
    this.backendName = 'WebGPU VOF-LBM';
    this.adapterName = 'WebGPU';
    this.useF16 = false;
    this.device = null;
    this.context = null;
    this.format = null;
    this.lbm = null;
    this.sceneColorTex = null;
    this.sceneDepthTex = null;
    this.volSampler = null;
    this.raymarchBG = null;
    this.width = 0;
    this.height = 0;

    // Zero-lag GPU backpressure guard & live GPU frame-time telemetry
    this.gpuFramesInFlight = 0;
    this.gpuFrameMsSmooth = 2.0;
    this.lastSubmittedSubsteps = 0;
    this.skippedSubstepFrames = 0;

    this.viewMat = mat4Identity();
    this.projMat = mat4Identity();
    this.vpMat = mat4Identity();
    this.invVpMat = mat4Identity();

    this.maxBoxes = 32;
    this.maxCyls = 48;
    this.maxSpheres = 420;
    this.maxCones = 8;
    this.maxRings = 12;
    this.maxPandaParts = 32;
    this.boxData = new Float32Array(this.maxBoxes * 24);
    this.cylData = new Float32Array(this.maxCyls * 24);
    this.sphData = new Float32Array(this.maxSpheres * 24);
    this.coneData = new Float32Array(this.maxCones * 24);
    this.ringData = new Float32Array(this.maxRings * 24);
    this.pandaInstData = new Float32Array(this.maxPandaParts * 24);
    this.pandaMesh = null;
    this._tmpMat = mat4Identity();
  }

  async init() {
    if (!navigator.gpu) throw new Error('WebGPU not available');
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('No WebGPU adapter');

    // Request larger storage buffer limit + shader-f16 for 2x LBM memory bandwidth!
    const maxSBB = Math.min(adapter.limits.maxStorageBufferBindingSize || 134217728, 512 * 1024 * 1024);
    const maxBS = Math.min(adapter.limits.maxBufferSize || 268435456, 512 * 1024 * 1024);
    const hasF16 = adapter.features.has('shader-f16');
    const hasTs = adapter.features.has('timestamp-query');
    const requiredFeatures = [];
    if (hasF16) requiredFeatures.push('shader-f16');
    if (hasTs) requiredFeatures.push('timestamp-query');
    const device = await adapter.requestDevice({
      requiredFeatures,
      requiredLimits: {
        maxStorageBufferBindingSize: maxSBB,
        maxBufferSize: maxBS,
      },
    });
    this.device = device;
    this.hasTs = hasTs;
    this.tsComputeMs = 0;
    this.tsRaymarchMs = 0;
    if (hasTs) {
      this.tsQuerySet = device.createQuerySet({ type: 'timestamp', count: 4 });
      this.tsResolveBuf = device.createBuffer({ size: 32, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
      this.tsReadBuf = device.createBuffer({ size: 32, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      this.tsPending = false;
    }
    this.gpuErrors = [];
    device.addEventListener('uncapturederror', (ev) => {
      const msg = ev.error ? ev.error.message : String(ev);
      if (this.gpuErrors.length < 10) this.gpuErrors.push(msg);
      console.error('[WebGPU Error]', msg);
    });
    this.useF16 = hasF16;
    this.maxStorageBytes = maxSBB;
    const info = adapter.info || {};
    const gpuLabel = info.description || info.device || info.architecture || info.vendor || 'WebGPU GPU';
    this.adapterName = gpuLabel;
    this.backendName = `WebGPU ${hasF16 ? 'FP16' : 'FP32'} · ${gpuLabel.slice(0, 26)}`;
    this.context = this.canvas.getContext('webgpu');
    this.format = navigator.gpu.getPreferredCanvasFormat();
    this.context.configure({ device, format: this.format, alphaMode: 'opaque' });

    this.volSampler = device.createSampler({
      magFilter: 'linear',
      minFilter: 'linear',
      mipmapFilter: 'nearest',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
      addressModeW: 'clamp-to-edge',
    });

    // Frame Uniform Buffer (2 mat4 + 4 vec4 = 192 bytes)
    this.frameUniformData = new Float32Array(48);
    this.frameUniformBuf = device.createBuffer({
      size: 192,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.meshes = {
      box: this._uploadMesh(buildUnitBox()),
      cyl: this._uploadMesh(buildUnitCylinder(20)),
      sph: this._uploadMesh(buildUnitSphere(16, 22)),
      cone: this._uploadMesh(buildUnitCone(18)),
      ring: this._uploadMesh(buildUnitRing(32, 10, 0.085)),
    };

    const frameBGL = device.createBindGroupLayout({
      entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } }],
    });
    const instBGL = device.createBindGroupLayout({
      entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } }],
    });
    this.raymarchBGL = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '3d' } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '3d' } },
        { binding: 4, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      ],
    });

    this.frameBG = device.createBindGroup({
      layout: frameBGL,
      entries: [{ binding: 0, resource: { buffer: this.frameUniformBuf } }],
    });

    const mkInstSlot = (maxN) => {
      const buf = device.createBuffer({
        size: maxN * 24 * 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      const bg = device.createBindGroup({ layout: instBGL, entries: [{ binding: 0, resource: { buffer: buf } }] });
      return { buf, bg };
    };
    this.slots = {
      box: mkInstSlot(this.maxBoxes),
      cyl: mkInstSlot(this.maxCyls),
      sph: mkInstSlot(this.maxSpheres),
      cone: mkInstSlot(this.maxCones),
      ring: mkInstSlot(this.maxRings),
      panda: mkInstSlot(this.maxPandaParts),
    };

    // Load Official Franka Emika Panda 7-DOF CAD Meshes (link0..link7)
    try {
      const cad = await loadPandaCadMesh();
      this.pandaMesh = {
        vb: this._createBuf(cad.vertices, GPUBufferUsage.VERTEX),
        ib: this._createBuf(cad.indices, GPUBufferUsage.INDEX),
        parts: cad.parts,
      };
    } catch (e) {
      console.warn('Could not load Panda CAD mesh:', e);
    }

    const solidMod = device.createShaderModule({ code: SOLID_WGSL });
    const rayMod = device.createShaderModule({ code: RAYMARCH_WGSL });
    const solidLayout = device.createPipelineLayout({ bindGroupLayouts: [frameBGL, instBGL] });
    const rayLayout = device.createPipelineLayout({ bindGroupLayouts: [frameBGL, this.raymarchBGL] });

    const solidVertexBuffers = [{
      arrayStride: 32,
      attributes: [
        { shaderLocation: 0, offset: 0, format: 'float32x3' },
        { shaderLocation: 1, offset: 12, format: 'float32x3' },
        { shaderLocation: 2, offset: 24, format: 'float32x2' },
      ],
    }];

    // Pass 1: Opaque PBR scene -> rgba8unorm + depth32float
    this.opaquePipeline = device.createRenderPipeline({
      layout: solidLayout,
      vertex: { module: solidMod, entryPoint: 'vs_main', buffers: solidVertexBuffers },
      fragment: { module: solidMod, entryPoint: 'fs_main', targets: [{ format: 'rgba8unorm' }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
    });

    // Pass 2: Fullscreen 3D Volumetric VOF-LBM Water Ray-March Composite -> swapchain
    this.raymarchPipeline = device.createRenderPipeline({
      layout: rayLayout,
      vertex: { module: rayMod, entryPoint: 'vs_full' },
      fragment: { module: rayMod, entryPoint: 'fs_raymarch', targets: [{ format: this.format }] },
      primitive: { topology: 'triangle-list' },
    });

    // Pass 3: Translucent aiming reticle rings on swapchain using sceneDepthTex
    this.overlayPipeline = device.createRenderPipeline({
      layout: solidLayout,
      vertex: { module: solidMod, entryPoint: 'vs_main', buffers: solidVertexBuffers },
      fragment: {
        module: solidMod,
        entryPoint: 'fs_main',
        targets: [{
          format: this.format,
          blend: {
            color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
            alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
          },
        }],
      },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'less' },
    });

    // Create ULTRA-FAST 3D D3Q19 VOF-LBM GPU Compute Solver!
    this.lbm = new WebGPULbmCompute(device, this.world, this.initialGridNx, this.initialGridNz, this.useF16);
    this.world.useLbmFeedback = true;
    this.resize();
  }

  setLbmGrid(gridNx, gridNz, arm) {
    const oldSub = this.lbm ? this.lbm.substepsPerFrame : 4;
    if (this.lbm) this.lbm.destroy();
    this.lbm = new WebGPULbmCompute(this.device, this.world, gridNx, gridNz, this.useF16);
    this.lbm.substepsPerFrame = oldSub;
    this._rebuildRaymarchBG();
    if (arm) this.lbm.reset(arm);
  }

  setSubsteps(n) {
    if (this.lbm) this.lbm.substepsPerFrame = clamp(Math.round(n), 1, 12);
  }

  getLbmStats() {
    if (!this.lbm) return null;
    return {
      nx: this.lbm.nx,
      ny: this.lbm.ny,
      nz: this.lbm.nz,
      cells: this.lbm.N,
      dxMm: this.lbm.dx * 1000,
      vramMiB: this.lbm.vramBytes / (1024 * 1024),
      substeps: this.lbm.substepsPerFrame,
      useF16: this.useF16,
      activePct: Math.round(this.lbm.activeBrickRatio * 100),
      gpuMs: this.hasTs && (this.tsComputeMs + this.tsRaymarchMs) > 0
        ? (this.tsComputeMs + this.tsRaymarchMs)
        : this.gpuFrameMsSmooth,
      computeMs: this.tsComputeMs,
      raymarchMs: this.tsRaymarchMs,
      wallGpuMs: this.gpuFrameMsSmooth,
      adapterName: this.adapterName,
    };
  }

  _createBuf(arr, usage) {
    const size = Math.ceil(arr.byteLength / 4) * 4;
    const buf = this.device.createBuffer({ size, usage: usage | GPUBufferUsage.COPY_DST });
    this.device.queue.writeBuffer(buf, 0, arr);
    return buf;
  }

  _uploadMesh(m) {
    return {
      vb: this._createBuf(m.vertices, GPUBufferUsage.VERTEX),
      ib: this._createBuf(m.indices, GPUBufferUsage.INDEX),
      count: m.indices.length,
    };
  }

  _rebuildRaymarchBG() {
    if (!this.sceneColorTex || !this.sceneDepthTex || !this.lbm) return;
    this.raymarchBG = this.device.createBindGroup({
      layout: this.raymarchBGL,
      entries: [
        { binding: 0, resource: this.sceneColorTex.createView() },
        { binding: 1, resource: this.sceneDepthTex.createView() },
        { binding: 2, resource: this.lbm.phiTex3d.createView() },
        { binding: 3, resource: this.lbm.occTex3d.createView() },
        { binding: 4, resource: this.volSampler },
      ],
    });
  }

  resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
    const w = Math.max(2, Math.floor(this.canvas.clientWidth * dpr));
    const h = Math.max(2, Math.floor(this.canvas.clientHeight * dpr));
    if (w === this.width && h === this.height && this.sceneColorTex) return;
    this.width = w; this.height = h;
    this.canvas.width = w; this.canvas.height = h;
    if (this.sceneColorTex) this.sceneColorTex.destroy();
    if (this.sceneDepthTex) this.sceneDepthTex.destroy();
    this.sceneColorTex = this.device.createTexture({
      size: [w, h],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.sceneDepthTex = this.device.createTexture({
      size: [w, h],
      format: 'depth32float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this._rebuildRaymarchBG();
  }

  resetFluid(arm) {
    if (this.lbm) this.lbm.reset(arm);
  }

  updateCamera(cam) {
    const aspect = Math.max(0.1, this.width / Math.max(1, this.height));
    mat4LookAt(this.viewMat, cam.eye, cam.target, [0, 0, 1]);
    mat4PerspectiveZO(this.projMat, cam.fovyRad, aspect, 0.04, 15.0);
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

  renderFrame(dt, elapsedSec, cam, arm) {
    this.resize();
    this.updateCamera(cam);

    const w = this.world;
    const j = arm.joints;

    let nBox = 0, nCyl = 0, nSph = 0, nCone = 0, nRing = 0;

    // Lab floor & tank bottom tile
    nBox = this._pushInst(this.boxData, nBox, this._boxMat(0, 0, -0.015, 4.5, 4.5, 0.03), 0.12, 0.16, 0.21, 1, 0.1, 0.72, 3.0, 0);
    nBox = this._pushInst(this.boxData, nBox, this._boxMat(0, 0, TANK.floorZ * 0.5, TANK.Lx, TANK.Ly, TANK.floorZ), 0.16, 0.27, 0.34, 1, 0.15, 0.45, 9.5, 0);

    // 4 brushed aluminum corner posts + bottom frame rails
    const px = 0.5 * TANK.Lx + 0.006, py = 0.5 * TANK.Ly + 0.006, ph = TANK.Lz;
    for (const sx of [-1, 1]) for (const sy of [-1, 1]) {
      nBox = this._pushInst(this.boxData, nBox, this._boxMat(sx * px, sy * py, ph * 0.5, 0.014, 0.014, ph), 0.62, 0.68, 0.75, 1, 0.78, 0.26, 0, 0);
    }
    nBox = this._pushInst(this.boxData, nBox, this._boxMat(0, -py, 0.006, TANK.Lx + 0.026, 0.014, 0.014), 0.52, 0.58, 0.65, 1, 0.75, 0.30, 0, 0);
    nBox = this._pushInst(this.boxData, nBox, this._boxMat(0,  py, 0.006, TANK.Lx + 0.026, 0.014, 0.014), 0.52, 0.58, 0.65, 1, 0.75, 0.30, 0, 0);
    nBox = this._pushInst(this.boxData, nBox, this._boxMat(-px, 0, 0.006, 0.014, TANK.Ly + 0.026, 0.014), 0.52, 0.58, 0.65, 1, 0.75, 0.30, 0, 0);
    nBox = this._pushInst(this.boxData, nBox, this._boxMat( px, 0, 0.006, 0.014, TANK.Ly + 0.026, 0.014), 0.52, 0.58, 0.65, 1, 0.75, 0.30, 0, 0);

    // Sleek Cylindrical Franka Panda Pedestal + Cyan Accent Ring (matches run_case.py!)
    const bx = arm.basePos[0], by = arm.basePos[1], bz = arm.basePos[2];
    nCyl = this._pushInst(this.cylData, nCyl, this._boxMat(bx, by, 0.015, 0.155, 0.155, 0.030), 0.17, 0.21, 0.26, 1, 0.50, 0.40, 0, 0);
    nCyl = this._pushInst(this.cylData, nCyl, this._boxMat(bx, by, 0.03 + (bz - 0.03) * 0.5, 0.105, 0.105, bz - 0.03), 0.17, 0.21, 0.26, 1, 0.50, 0.40, 0, 0);
    nCyl = this._pushInst(this.cylData, nCyl, this._boxMat(bx, by, bz - 0.008, 0.114, 0.114, 0.014), 0.06, 0.76, 0.90, 1, 0.30, 0.25, 0, 0);

    // Pack Official Franka Emika Panda 7-DOF CAD Links (link0..link7)
    let nPanda = 0;
    if (this.pandaMesh) {
      for (const part of this.pandaMesh.parts) {
        const mp = pandaMaterialParams(part.material);
        nPanda = this._pushInst(
          this.pandaInstData, nPanda, arm.linkMats[part.link],
          part.rgba[0], part.rgba[1], part.rgba[2], 1.0,
          mp.metallic, mp.rough, 0, mp.glow,
        );
      }
    }

    // Mounted 3-Finger Articulated Gripper on Panda link7 flange
    // Built directly from palmMat's exact orthonormal basis so flange/shaft/palm NEVER twist relative to link7!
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

    // All 3-Species DEM Particles
    const idata = w.instanceData;
    for (let i = 0; i < w.count && nSph < this.maxSpheres; i++) {
      const o = i * 8;
      nSph = this._pushInst(
        this.sphData, nSph,
        this._sphMat(idata[o], idata[o + 1], idata[o + 2], idata[o + 3]),
        idata[o + 4], idata[o + 5], idata[o + 6], 1.0,
        0.10, 0.24, 0, idata[o + 7],
      );
    }

    // 3D Target Reticle, Drop-Line & Water-Drag Elastic Lag Tether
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

    // 3D Live LBM Hydrodynamic Drag Arrow on Palm
    const fh = arm.hydroForceSmooth;
    const fMag = Math.hypot(fh[0], fh[1], fh[2]);
    if (fMag > 0.22) {
      const aLen = clamp(0.05 + 0.018 * fMag, 0.05, 0.26);
      const dir = [fh[0] / fMag, fh[1] / fMag, fh[2] / fMag];
      const pStart = [j.palm[0], j.palm[1], j.palm[2]];
      const pShaft = [pStart[0] + dir[0] * aLen * 0.78, pStart[1] + dir[1] * aLen * 0.78, pStart[2] + dir[2] * aLen * 0.78];
      const pTip = [pStart[0] + dir[0] * aLen, pStart[1] + dir[1] * aLen, pStart[2] + dir[2] * aLen];
      nCyl = this._pushInst(this.cylData, nCyl, mat4Segment(this._tmpMat, pStart, pShaft, 0.0085), 1.0, 0.26, 0.16, 1, 0.1, 0.3, 0, 3.0);
      nCone = this._pushInst(this.coneData, nCone, mat4Segment(this._tmpMat, pShaft, pTip, 0.019), 1.0, 0.30, 0.18, 1, 0.1, 0.3, 0, 3.0);
    }

    // Upload Uniforms & Instance Buffers
    this.frameUniformData.set(this.vpMat, 0);
    this.frameUniformData.set(this.invVpMat, 16);
    this.frameUniformData[32] = cam.eye[0];
    this.frameUniformData[33] = cam.eye[1];
    this.frameUniformData[34] = cam.eye[2];
    this.frameUniformData[35] = elapsedSec;
    this.frameUniformData[36] = TANK.minX;
    this.frameUniformData[37] = TANK.minY;
    this.frameUniformData[38] = 0.0;
    this.frameUniformData[39] = this.lbm.dx;
    this.frameUniformData[40] = this.lbm.nx;
    this.frameUniformData[41] = this.lbm.ny;
    this.frameUniformData[42] = this.lbm.nz;
    this.frameUniformData[43] = w.fluid.waterLevel;
    this.frameUniformData[44] = this.width;
    this.frameUniformData[45] = this.height;
    this.frameUniformData[46] = this.lbm.occNx;
    this.frameUniformData[47] = this.lbm.occNz;

    this.device.queue.writeBuffer(this.frameUniformBuf, 0, this.frameUniformData);
    if (nBox) this.device.queue.writeBuffer(this.slots.box.buf, 0, this.boxData, 0, nBox * 24);
    if (nCyl) this.device.queue.writeBuffer(this.slots.cyl.buf, 0, this.cylData, 0, nCyl * 24);
    if (nSph) this.device.queue.writeBuffer(this.slots.sph.buf, 0, this.sphData, 0, nSph * 24);
    if (nCone) this.device.queue.writeBuffer(this.slots.cone.buf, 0, this.coneData, 0, nCone * 24);
    if (nRing) this.device.queue.writeBuffer(this.slots.ring.buf, 0, this.ringData, 0, nRing * 24);
    if (nPanda) this.device.queue.writeBuffer(this.slots.panda.buf, 0, this.pandaInstData, 0, nPanda * 24);

    const encoder = this.device.createCommandEncoder();

    // 1. Run ULTRA-FAST 3D D3Q19 VOF-LBM GPU Compute Substeps (with zero-lag backpressure guard!)
    const runSubsteps = this.gpuFramesInFlight < 2;
    if (!runSubsteps) this.skippedSubstepFrames++;
    const doTs = this.hasTs && !this.tsPending && runSubsteps;
    const compTs = doTs ? { querySet: this.tsQuerySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } : undefined;
    this.lbm.encodeSubsteps(encoder, arm, runSubsteps, compTs);
    this.lastSubmittedSubsteps = runSubsteps ? this.lbm.substepsPerFrame : 0;

    // 2. Render Pass 1: Opaque PBR Scene -> sceneColorTex + sceneDepthTex
    const p1 = encoder.beginRenderPass({
      colorAttachments: [{
        view: this.sceneColorTex.createView(),
        clearValue: { r: 0.045, g: 0.072, b: 0.112, a: 1.0 },
        loadOp: 'clear',
        storeOp: 'store',
      }],
      depthStencilAttachment: {
        view: this.sceneDepthTex.createView(),
        depthClearValue: 1.0,
        depthLoadOp: 'clear',
        depthStoreOp: 'store',
      },
    });
    p1.setPipeline(this.opaquePipeline);
    p1.setBindGroup(0, this.frameBG);
    const drawBatch = (pass, mesh, slot, count) => {
      if (count <= 0) return;
      pass.setBindGroup(1, slot.bg);
      pass.setVertexBuffer(0, mesh.vb);
      pass.setIndexBuffer(mesh.ib, 'uint16');
      pass.drawIndexed(mesh.count, count);
    };
    drawBatch(p1, this.meshes.box, this.slots.box, nBox);
    drawBatch(p1, this.meshes.cyl, this.slots.cyl, nCyl);
    drawBatch(p1, this.meshes.sph, this.slots.sph, nSph);
    drawBatch(p1, this.meshes.cone, this.slots.cone, nCone);

    // Draw Official Franka Emika Panda 7-DOF CAD Meshes (single VB/IB bind!)
    if (this.pandaMesh && nPanda > 0) {
      p1.setBindGroup(1, this.slots.panda.bg);
      p1.setVertexBuffer(0, this.pandaMesh.vb);
      p1.setIndexBuffer(this.pandaMesh.ib, 'uint32');
      for (let k = 0; k < this.pandaMesh.parts.length; k++) {
        const part = this.pandaMesh.parts[k];
        p1.drawIndexed(part.indexCount, 1, part.firstIndex, 0, k);
      }
    }
    p1.end();

    // 3. Render Pass 2: Fullscreen 3D Volumetric VOF-LBM Water Ray-March Composite -> Swapchain
    const swapView = this.context.getCurrentTexture().createView();
    const p2 = encoder.beginRenderPass({
      colorAttachments: [{
        view: swapView,
        loadOp: 'clear',
        clearValue: { r: 0.045, g: 0.072, b: 0.112, a: 1.0 },
        storeOp: 'store',
      }],
      timestampWrites: doTs ? { querySet: this.tsQuerySet, beginningOfPassWriteIndex: 2, endOfPassWriteIndex: 3 } : undefined,
    });
    p2.setPipeline(this.raymarchPipeline);
    p2.setBindGroup(0, this.frameBG);
    p2.setBindGroup(1, this.raymarchBG);
    p2.draw(3);
    p2.end();

    if (doTs) {
      encoder.resolveQuerySet(this.tsQuerySet, 0, 4, this.tsResolveBuf, 0);
      encoder.copyBufferToBuffer(this.tsResolveBuf, 0, this.tsReadBuf, 0, 32);
      this.tsPending = true;
    }

    // 4. Render Pass 3: Translucent 3D Aiming Reticle Rings (with exact depth test!)
    const p3 = encoder.beginRenderPass({
      colorAttachments: [{ view: swapView, loadOp: 'load', storeOp: 'store' }],
      depthStencilAttachment: {
        view: this.sceneDepthTex.createView(),
        depthLoadOp: 'load',
        depthStoreOp: 'store',
      },
    });
    p3.setPipeline(this.overlayPipeline);
    p3.setBindGroup(0, this.frameBG);
    drawBatch(p3, this.meshes.ring, this.slots.ring, nRing);
    p3.end();

    const tSubmit = performance.now();
    this.gpuFramesInFlight++;
    this.device.queue.submit([encoder.finish()]);
    this.device.queue.onSubmittedWorkDone().then(() => {
      this.gpuFramesInFlight = Math.max(0, this.gpuFramesInFlight - 1);
      const dtGpu = performance.now() - tSubmit;
      this.gpuFrameMsSmooth = this.gpuFrameMsSmooth * 0.85 + dtGpu * 0.15;
    }).catch(() => {
      this.gpuFramesInFlight = Math.max(0, this.gpuFramesInFlight - 1);
    });
    this.lbm.kickReadback();
    if (doTs) {
      this.tsReadBuf.mapAsync(GPUMapMode.READ, 0, 32).then(() => {
        const t = new BigInt64Array(this.tsReadBuf.getMappedRange(0, 32));
        const cMs = Number(t[1] - t[0]) * 1e-6;
        const rMs = Number(t[3] - t[2]) * 1e-6;
        if (cMs > 0 && cMs < 200) this.tsComputeMs = this.tsComputeMs > 0 ? this.tsComputeMs * 0.8 + cMs * 0.2 : cMs;
        if (rMs > 0 && rMs < 200) this.tsRaymarchMs = this.tsRaymarchMs > 0 ? this.tsRaymarchMs * 0.8 + rMs * 0.2 : rMs;
        this.tsReadBuf.unmap();
        this.tsPending = false;
      }).catch(() => { this.tsPending = false; });
    }
  }
}
