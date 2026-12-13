// ============================================================================
// Main Application Controller:
//   - Auto-selects WebGPU Compute (with seamless WebGL2 fallback)
//   - Zero-latency Mouse Ray-Plane Arm Tracking + Keyboard Grasp & Height Control
//   - Real-Time 3-Species Particle Density / Count / Diameter Configuration
//   - Live Hydrodynamic Drag & Clearance Sparkline Telemetry
// ============================================================================

import { clamp, screenToRay } from './math3d.js?v=20261213dem';
import { PandaArm3Finger, TANK } from './robot_arm.js?v=20261213dem';
import { FluidDemWorld } from './fluid_dem.js?v=20261213dem';
import { WebGPURenderer } from './renderer_webgpu.js?v=20261213dem';
import { WebGL2Renderer } from './renderer_webgl2.js?v=20261213dem';

class OrbitCamera {
  constructor() {
    // Matches run_case.py hero view framing the full official Franka Emika Panda + tank!
    this.target = new Float32Array([-0.06, 0.01, 0.28]);
    this.azimuth = -1.02;
    this.elevation = 0.39;
    this.distance = 1.72;
    this.fovyRad = (43 * Math.PI) / 180;
    this.eye = new Float32Array(3);
    this.update();
  }

  setPreset(name) {
    if (name === 'iso') {
      this.target.set([-0.06, 0.01, 0.28]);
      this.azimuth = -1.02; this.elevation = 0.39; this.distance = 1.72;
    } else if (name === 'top') {
      this.target.set([0.0, 0.0, 0.16]);
      this.azimuth = -1.57; this.elevation = 1.32; this.distance = 1.48;
    } else if (name === 'front') {
      this.target.set([-0.05, 0.0, 0.28]);
      this.azimuth = -1.57; this.elevation = 0.18; this.distance = 1.66;
    }
    this.update();
  }

  orbit(dx, dy) {
    this.azimuth -= dx * 0.0065;
    this.elevation = clamp(this.elevation + dy * 0.0055, 0.08, 1.48);
    this.update();
  }

  zoom(delta) {
    this.distance = clamp(this.distance * (1 + delta * 0.0012), 0.72, 2.8);
    this.update();
  }

  update() {
    const ce = Math.cos(this.elevation);
    this.eye[0] = this.target[0] + this.distance * ce * Math.cos(this.azimuth);
    this.eye[1] = this.target[1] + this.distance * ce * Math.sin(this.azimuth);
    this.eye[2] = this.target[2] + this.distance * Math.sin(this.elevation);
  }
}

async function boot() {
  const canvas = document.getElementById('simCanvas');
  const sparkCanvas = document.getElementById('sparkCanvas');
  const sparkCtx = sparkCanvas.getContext('2d');

  const world = new FluidDemWorld();
  const arm = new PandaArm3Finger();
  const cam = new OrbitCamera();

  // Try WebGPU 3D VOF-LBM first (default 150x150x150 FP16 + Active Bricks!), fallback to WebGL2
  let renderer = null;
  const urlParams = new URLSearchParams(window.location.search);
  const forceWebGL = urlParams.get('backend') === 'webgl2';
  const initGridNx = clamp(Number(urlParams.get('nx')) || 150, 32, 192);
  const initGridNz = urlParams.has('nz') ? clamp(Number(urlParams.get('nz')), 0, 192) : (initGridNx === 150 ? 150 : 0);
  if (!forceWebGL && navigator.gpu) {
    try {
      const r = new WebGPURenderer(canvas, world, initGridNx, initGridNz);
      await r.init();
      renderer = r;
    } catch (err) {
      console.warn('WebGPU VOF-LBM init failed, falling back to WebGL2:', err);
    }
  }
  if (!renderer) {
    const r = new WebGL2Renderer(canvas, world);
    await r.init();
    renderer = r;
  }

  const backendBadge = document.getElementById('backendBadge');
  backendBadge.textContent = renderer.backendName;
  backendBadge.classList.add(renderer.backendName.includes('WebGPU') ? 'badge-webgpu' : 'badge-webgl');

  // Input & Control State
  const controls = {
    mouseFollow: true,     // true = direct hover follow; false = left-click drag follow
    leftDown: false,
    rightDown: false,
    lastMouseX: 0,
    lastMouseY: 0,
    spaceDown: false,
    graspToggled: false,
    zMove: 0,
    yawMove: 0,
    autoStir: false,
    autoStirRpm: 38,
    stirTime: 0,
    autoSpinWrist: false,
  };

  const keysHeld = new Set();
  const rayOrigin = new Float32Array(3);
  const rayDir = new Float32Array(3);

  function projectMouseToArmXY(clientX, clientY) {
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const ndcX = ((clientX - rect.left) / rect.width) * 2 - 1;
    const ndcY = 1 - ((clientY - rect.top) / rect.height) * 2;
    screenToRay(ndcX, ndcY, renderer.invVpMat, rayOrigin, rayDir);

    // Intersect camera ray with horizontal plane z = arm.targetPos[2]
    if (Math.abs(rayDir[2]) > 1e-4) {
      const t = (arm.targetPos[2] - rayOrigin[2]) / rayDir[2];
      if (t > 0.05 && t < 10.0) {
        const wx = rayOrigin[0] + rayDir[0] * t;
        const wy = rayOrigin[1] + rayDir[1] * t;
        arm.setTargetXY(wx, wy);
      }
    }
  }

  canvas.addEventListener('contextmenu', (e) => e.preventDefault());

  canvas.addEventListener('pointerdown', (e) => {
    canvas.setPointerCapture(e.pointerId);
    controls.lastMouseX = e.clientX;
    controls.lastMouseY = e.clientY;
    if (e.button === 2 || (e.button === 0 && e.altKey)) {
      controls.rightDown = true;
    } else if (e.button === 0) {
      controls.leftDown = true;
      if (controls.autoStir) toggleAutoStir(false);
      projectMouseToArmXY(e.clientX, e.clientY);
    }
  });

  canvas.addEventListener('pointermove', (e) => {
    const dx = e.clientX - controls.lastMouseX;
    const dy = e.clientY - controls.lastMouseY;
    controls.lastMouseX = e.clientX;
    controls.lastMouseY = e.clientY;

    // Auto-release stuck drag buttons if pointer was released outside window
    if (controls.rightDown && (e.buttons & 2) === 0 && !(e.altKey && (e.buttons & 1))) {
      controls.rightDown = false;
    }
    if (controls.leftDown && (e.buttons & 1) === 0) {
      controls.leftDown = false;
    }

    if (controls.rightDown) {
      cam.orbit(dx, dy);
    } else if ((controls.mouseFollow || controls.leftDown) && !controls.autoStir) {
      projectMouseToArmXY(e.clientX, e.clientY);
    }
  });

  const clearPointerDrag = () => {
    controls.leftDown = false;
    controls.rightDown = false;
  };
  canvas.addEventListener('pointerup', (e) => {
    if (e.button === 2) controls.rightDown = false;
    if (e.button === 0) { controls.leftDown = false; controls.rightDown = false; }
  });
  canvas.addEventListener('pointercancel', clearPointerDrag);
  canvas.addEventListener('lostpointercapture', clearPointerDrag);
  window.addEventListener('blur', () => {
    clearPointerDrag();
    controls.spaceDown = false;
    keysHeld.clear();
    updateKeyAxes();
    updateGraspUI();
  });

  // Mouse wheel controls gripper height Z (Shift + wheel zooms camera!)
  canvas.addEventListener('wheel', (e) => {
    e.preventDefault();
    if (e.shiftKey) {
      cam.zoom(e.deltaY);
    } else {
      if (controls.autoStir) toggleAutoStir(false);
      arm.adjustTargetZ(-Math.sign(e.deltaY) * 0.022);
      syncHeightSlider();
    }
  }, { passive: false });

  function updateKeyAxes() {
    controls.zMove = (keysHeld.has('KeyW') || keysHeld.has('ArrowUp') ? 1 : 0)
                   - (keysHeld.has('KeyS') || keysHeld.has('ArrowDown') ? 1 : 0);
    controls.yawMove = (keysHeld.has('KeyQ') || keysHeld.has('ArrowLeft') ? 1 : 0)
                     - (keysHeld.has('KeyE') || keysHeld.has('ArrowRight') ? 1 : 0);
  }

  window.addEventListener('keydown', (e) => {
    if (e.target.tagName === 'INPUT') return;
    if (e.code === 'Space') {
      e.preventDefault();
      controls.spaceDown = true;
      updateGraspUI();
    } else if (e.code === 'KeyG' && !e.repeat) {
      controls.graspToggled = !controls.graspToggled;
      updateGraspUI();
    } else if (e.code === 'KeyT' && !e.repeat) {
      toggleAutoStir(!controls.autoStir);
    } else if (e.code === 'KeyR' && !e.repeat) {
      setWristSpin(!controls.autoSpinWrist);
    } else if (e.code === 'KeyC' && !e.repeat) {
      cam.setPreset('iso');
    } else if (e.code === 'KeyX' && !e.repeat) {
      world.resetParticles();
      renderer.resetFluid(arm);
    } else if (e.code === 'Digit1') cam.setPreset('iso');
    else if (e.code === 'Digit2') cam.setPreset('top');
    else if (e.code === 'Digit3') cam.setPreset('front');
    else {
      if (['KeyW', 'KeyS', 'ArrowUp', 'ArrowDown'].includes(e.code) && controls.autoStir) {
        toggleAutoStir(false);
      }
      keysHeld.add(e.code);
      updateKeyAxes();
    }
  });

  window.addEventListener('keyup', (e) => {
    if (e.code === 'Space') {
      controls.spaceDown = false;
      updateGraspUI();
    } else {
      keysHeld.delete(e.code);
      updateKeyAxes();
    }
  });

  // ---- UI Bindings ----
  const elHeightSlider = document.getElementById('sliderZ');
  const elHeightVal = document.getElementById('valZ');
  const elWaterLagSlider = document.getElementById('sliderWaterLag');
  const elWaterLagVal = document.getElementById('valWaterLag');
  const elBtnGrasp = document.getElementById('btnGrasp');
  const elBtnAutoStir = document.getElementById('btnAutoStir');
  const elChkFollow = document.getElementById('chkMouseFollow');

  function syncHeightSlider() {
    const mm = Math.round(arm.targetPos[2] * 1000);
    elHeightSlider.value = String(mm);
    elHeightVal.textContent = `${mm} mm`;
  }

  function updateGraspUI() {
    const active = controls.spaceDown || controls.graspToggled;
    elBtnGrasp.classList.toggle('active', active);
    elBtnGrasp.textContent = active ? '松开抓手 (Space / G)' : '闭合抓取 (Space / G)';
  }

  function toggleAutoStir(on) {
    controls.autoStir = on;
    elBtnAutoStir.classList.toggle('active', on);
    elBtnAutoStir.textContent = on ? '停止自动搅拌 (T)' : '单向自动搅拌演示 (T)';
  }

  const elBtnSpin = document.getElementById('btnSpin');
  function setWristSpin(on) {
    controls.autoSpinWrist = Boolean(on);
    if (elBtnSpin) {
      elBtnSpin.classList.toggle('active', controls.autoSpinWrist);
      elBtnSpin.textContent = controls.autoSpinWrist ? '法兰/手腕: 连续旋转中 (R)' : '法兰/手腕: 默认锁定 (R)';
    }
  }

  elChkFollow.addEventListener('change', () => { controls.mouseFollow = elChkFollow.checked; });
  elHeightSlider.addEventListener('input', () => {
    if (controls.autoStir) toggleAutoStir(false);
    arm.setTargetZ(Number(elHeightSlider.value) / 1000);
    elHeightVal.textContent = `${elHeightSlider.value} mm`;
  });
  if (elWaterLagSlider) {
    elWaterLagSlider.addEventListener('input', () => {
      const g = Number(elWaterLagSlider.value);
      arm.waterLagGain = g;
      elWaterLagVal.textContent = `${g.toFixed(2)}×`;
    });
  }

  elBtnGrasp.addEventListener('click', () => {
    controls.graspToggled = !controls.graspToggled;
    updateGraspUI();
  });
  elBtnAutoStir.addEventListener('click', () => toggleAutoStir(!controls.autoStir));
  elBtnSpin.addEventListener('click', () => setWristSpin(!controls.autoSpinWrist));
  document.getElementById('btnReset').addEventListener('click', () => {
    world.resetParticles();
    renderer.resetFluid(arm);
  });
  document.getElementById('camIso').addEventListener('click', () => cam.setPreset('iso'));
  document.getElementById('camTop').addEventListener('click', () => cam.setPreset('top'));
  document.getElementById('camFront').addEventListener('click', () => cam.setPreset('front'));

  // Live LBM Grid Resolution & Substeps Controls
  const elLbmInfoTag = document.getElementById('lbmInfoTag');
  const elLbmMetaText = document.getElementById('lbmMetaText');
  const elStatGrid = document.getElementById('statGrid');
  const elStatMlups = document.getElementById('statMlups');
  const elStatGpuMs = document.getElementById('statGpuMs');
  const elSubSlider = document.getElementById('sliderSubsteps');
  const elSubVal = document.getElementById('valSubsteps');
  const gridBtns = Array.from(document.querySelectorAll('.grid-btn'));

  function syncLbmMetaUI() {
    const st = renderer.getLbmStats ? renderer.getLbmStats() : null;
    if (st) {
      const tag = `${st.nx}×${st.ny}×${st.nz}`;
      elLbmInfoTag.textContent = tag;
      elStatGrid.textContent = tag;
      elLbmMetaText.textContent = `${(st.cells / 10000).toFixed(1)}万格 · dx=${st.dxMm.toFixed(1)}mm · ${st.useF16 ? 'FP16' : 'FP32'} · 活跃${st.activePct}% · ${st.vramMiB.toFixed(0)} MiB`;
      elSubSlider.value = String(st.substeps);
      elSubVal.textContent = `${st.substeps} 步/帧`;
      gridBtns.forEach((b) => {
        const bnx = Number(b.dataset.nx);
        const bnz = Number(b.dataset.nz || 0);
        const match = bnz > 0 ? (bnx === st.nx && bnz === st.nz) : (bnx === st.nx && st.nz !== st.nx);
        b.classList.toggle('active', match);
      });
    } else {
      elLbmInfoTag.textContent = 'WebGL2 兼容';
      elStatGrid.textContent = '24×24×16';
      elLbmMetaText.textContent = '当前为 WebGL2 兼容模式（开启 WebGPU 可用真实 3D VOF-LBM）';
      document.getElementById('lbmGridRow').style.display = 'none';
      elSubSlider.closest('.slider-row').style.display = 'none';
    }
  }

  gridBtns.forEach((btn) => {
    btn.addEventListener('click', () => {
      if (!renderer.setLbmGrid) return;
      const nx = Number(btn.dataset.nx);
      const nz = Number(btn.dataset.nz || 0);
      renderer.setLbmGrid(nx, nz, arm);
      world.lbmHasData = false;
      syncLbmMetaUI();
    });
  });

  elSubSlider.addEventListener('input', () => {
    const n = Number(elSubSlider.value);
    elSubVal.textContent = `${n} 步/帧`;
    if (renderer.setSubsteps) renderer.setSubsteps(n);
  });

  // Fluid parameter sliders
  const bindFluidSlider = (id, valId, fmt, fn, onCommit) => {
    const el = document.getElementById(id);
    const vel = document.getElementById(valId);
    el.addEventListener('input', () => {
      const v = Number(el.value);
      vel.textContent = fmt(v);
      fn(v);
    });
    if (onCommit) el.addEventListener('change', () => onCommit(Number(el.value)));
  };
  const fmtContactAngle = (deg) => {
    if (deg < 70) return `${deg}° (亲水爬升)`;
    if (deg <= 87) return `${deg}° (微亲水)`;
    if (deg <= 93) return `${deg}° (中性平齐)`;
    if (deg <= 115) return `${deg}° (微疏水)`;
    return `${deg}° (疏水凹陷)`;
  };
  bindFluidSlider('sliderWaterLevel', 'valWaterLevel', (v) => `${v} mm`, (v) => { world.fluid.waterLevel = v / 1000; }, () => { renderer.resetFluid(arm); });
  bindFluidSlider('sliderViscosity', 'valViscosity', (v) => v.toFixed(2), (v) => { world.fluid.viscosity = v; });
  bindFluidSlider('sliderSurfaceTension', 'valSurfaceTension', (v) => `${v.toFixed(3)} N/m`, (v) => { world.fluid.surfaceTension = v; });
  bindFluidSlider('sliderContactAngle', 'valContactAngle', fmtContactAngle, (v) => { world.fluid.contactAngleDeg = v; });
  bindFluidSlider('sliderSwirl', 'valSwirl', (v) => `${v.toFixed(1)}×`, (v) => { world.fluid.swirlStrength = v; });

  // DEM Elasticity, Stiffness & Friction Controls + Material Presets
  const DEM_PRESETS = {
    std:    { label: '标准湿润', btnId: 'demPreStd',    restitution: 0.25, contactStiffness: 1.00, particleFriction: 0.28, wallFriction: 0.35, rollingFriction: 0.06 },
    glass:  { label: '高弹玻璃', btnId: 'demPreGlass',  restitution: 0.88, contactStiffness: 2.10, particleFriction: 0.12, wallFriction: 0.16, rollingFriction: 0.02 },
    rubber: { label: '高摩橡胶', btnId: 'demPreRubber', restitution: 0.56, contactStiffness: 0.45, particleFriction: 0.85, wallFriction: 0.90, rollingFriction: 0.28 },
    ice:    { label: '超滑冰球', btnId: 'demPreIce',    restitution: 0.36, contactStiffness: 1.40, particleFriction: 0.00, wallFriction: 0.02, rollingFriction: 0.00 },
  };
  const elDemPresetTag = document.getElementById('demPresetTag');
  const demPresetBtns = Object.values(DEM_PRESETS)
    .map((p) => ({ ...p, el: document.getElementById(p.btnId) }))
    .filter((p) => p.el);

  function setActiveDemPresetUI(activeBtnId, labelText) {
    if (elDemPresetTag) elDemPresetTag.textContent = labelText;
    demPresetBtns.forEach((p) => p.el.classList.toggle('active', p.btnId === activeBtnId));
  }

  function syncDemSlidersFromWorld() {
    const d = world.dem;
    const setSl = (slId, valId, num, txt) => {
      const sl = document.getElementById(slId);
      const vl = document.getElementById(valId);
      if (sl) sl.value = String(num);
      if (vl) vl.textContent = txt;
    };
    setSl('sliderDemRest',  'valDemRest',  d.restitution.toFixed(2),      d.restitution.toFixed(2));
    setSl('sliderDemStiff', 'valDemStiff', d.contactStiffness.toFixed(2), `${d.contactStiffness.toFixed(2)}×`);
    setSl('sliderDemMuP',   'valDemMuP',   d.particleFriction.toFixed(2), d.particleFriction.toFixed(2));
    setSl('sliderDemMuW',   'valDemMuW',   d.wallFriction.toFixed(2),     d.wallFriction.toFixed(2));
    setSl('sliderDemMuR',   'valDemMuR',   d.rollingFriction.toFixed(2),  d.rollingFriction.toFixed(2));
  }

  function applyDemPreset(key) {
    const p = DEM_PRESETS[key];
    if (!p) return;
    world.dem.restitution = p.restitution;
    world.dem.contactStiffness = p.contactStiffness;
    world.dem.particleFriction = p.particleFriction;
    world.dem.wallFriction = p.wallFriction;
    world.dem.rollingFriction = p.rollingFriction;
    syncDemSlidersFromWorld();
    setActiveDemPresetUI(p.btnId, p.label);
  }

  const bindDemSlider = (id, valId, fmt, setter) => {
    const el = document.getElementById(id);
    const vel = document.getElementById(valId);
    if (!el || !vel) return;
    el.addEventListener('input', () => {
      const v = Number(el.value);
      vel.textContent = fmt(v);
      setter(v);
      setActiveDemPresetUI('', '自定义参数');
    });
  };
  bindDemSlider('sliderDemRest',  'valDemRest',  (v) => v.toFixed(2),      (v) => { world.dem.restitution = v; });
  bindDemSlider('sliderDemStiff', 'valDemStiff', (v) => `${v.toFixed(2)}×`, (v) => { world.dem.contactStiffness = v; });
  bindDemSlider('sliderDemMuP',   'valDemMuP',   (v) => v.toFixed(2),      (v) => { world.dem.particleFriction = v; });
  bindDemSlider('sliderDemMuW',   'valDemMuW',   (v) => v.toFixed(2),      (v) => { world.dem.wallFriction = v; });
  bindDemSlider('sliderDemMuR',   'valDemMuR',   (v) => v.toFixed(2),      (v) => { world.dem.rollingFriction = v; });

  Object.keys(DEM_PRESETS).forEach((k) => {
    const btn = document.getElementById(DEM_PRESETS[k].btnId);
    if (btn) btn.addEventListener('click', () => applyDemPreset(k));
  });
  syncDemSlidersFromWorld();

  // 3 Customizable Particle Species Controls (Count, Density, Diameter)
  function syncSpeciesInputs() {
    for (let s = 0; s < 3; s++) {
      const sp = world.species[s];
      document.getElementById(`sp${s}_cnt`).value = String(sp.count);
      document.getElementById(`sp${s}_cnt_val`).textContent = `${sp.count} 颗`;
      document.getElementById(`sp${s}_rho`).value = sp.density.toFixed(2);
      document.getElementById(`sp${s}_rho_val`).textContent = `${sp.density.toFixed(2)} g/cm³`;
      document.getElementById(`sp${s}_dia`).value = String(sp.diameterMm);
      document.getElementById(`sp${s}_dia_val`).textContent = `${sp.diameterMm} mm`;
    }
    document.getElementById('totalParticles').textContent = `${world.count} 颗`;
  }

  for (let s = 0; s < 3; s++) {
    const cntEl = document.getElementById(`sp${s}_cnt`);
    const rhoEl = document.getElementById(`sp${s}_rho`);
    const diaEl = document.getElementById(`sp${s}_dia`);

    cntEl.addEventListener('input', () => {
      const n = Number(cntEl.value);
      world.setSpeciesCount(s, n);
      document.getElementById(`sp${s}_cnt_val`).textContent = `${n} 颗`;
      document.getElementById('totalParticles').textContent = `${world.count} 颗`;
    });
    rhoEl.addEventListener('input', () => {
      const r = Number(rhoEl.value);
      world.setSpeciesDensity(s, r);
      document.getElementById(`sp${s}_rho_val`).textContent = `${r.toFixed(2)} g/cm³`;
    });
    diaEl.addEventListener('input', () => {
      const d = Number(diaEl.value);
      world.setSpeciesDiameter(s, d);
      document.getElementById(`sp${s}_dia_val`).textContent = `${d} mm`;
    });
  }

  // Prevent focused panel buttons from hijacking Space/Enter hotkeys
  document.querySelectorAll('#panel button').forEach((btn) => {
    btn.addEventListener('click', () => btn.blur());
  });

  // Quick 3-Species Presets
  const applyPreset = (specs) => {
    for (let s = 0; s < 3; s++) {
      world.species[s].count = specs[s].count;
      world.species[s].density = specs[s].density;
      world.species[s].diameterMm = specs[s].diameterMm;
    }
    world.resetParticles();
    renderer.resetFluid(arm);
    syncSpeciesInputs();
  };

  document.getElementById('preDefault').addEventListener('click', () => applyPreset([
    { count: 24, density: 0.62, diameterMm: 32 },
    { count: 24, density: 0.98, diameterMm: 32 },
    { count: 8,  density: 1.85, diameterMm: 52 },
  ]));
  document.getElementById('preBigRed').addEventListener('click', () => applyPreset([
    { count: 25, density: 0.70, diameterMm: 32 },
    { count: 25, density: 1.00, diameterMm: 32 },
    { count: 1,  density: 2.20, diameterMm: 68 },
  ]));
  document.getElementById('preSwarm').addEventListener('click', () => applyPreset([
    { count: 60, density: 0.55, diameterMm: 24 },
    { count: 60, density: 1.00, diameterMm: 24 },
    { count: 40, density: 2.10, diameterMm: 28 },
  ]));

  // Live Sparkline History (Hydrodynamic Drag & Clearance)
  const histLen = 140;
  const histDrag = new Float32Array(histLen);
  const histClr = new Float32Array(histLen);
  let histPtr = 0;

  function drawSparkline() {
    const w = sparkCanvas.width, h = sparkCanvas.height;
    sparkCtx.fillStyle = '#09111c';
    sparkCtx.fillRect(0, 0, w, h);

    // Subtle grid lines
    sparkCtx.strokeStyle = 'rgba(72, 118, 150, 0.20)';
    sparkCtx.lineWidth = 1;
    for (let g = 1; g < 4; g++) {
      const y = (h * g) / 4;
      sparkCtx.beginPath(); sparkCtx.moveTo(0, y); sparkCtx.lineTo(w, y); sparkCtx.stroke();
    }

    const plotLine = (arr, maxV, color) => {
      sparkCtx.strokeStyle = color;
      sparkCtx.lineWidth = 1.8;
      sparkCtx.beginPath();
      for (let i = 0; i < histLen; i++) {
        const v = arr[(histPtr + i) % histLen];
        const x = (i / (histLen - 1)) * w;
        const y = h - 4 - clamp(v / maxV, 0, 1) * (h - 8);
        if (i === 0) sparkCtx.moveTo(x, y);
        else sparkCtx.lineTo(x, y);
      }
      sparkCtx.stroke();
    };
    plotLine(histClr, 240, '#38d8f8');
    plotLine(histDrag, 18, '#ff5c48');
  }

  syncHeightSlider();
  syncSpeciesInputs();
  syncLbmMetaUI();

  // ---- Main Real-Time 60-120 FPS Loop ----
  const elFps = document.getElementById('statFps');
  const elDrag = document.getElementById('statDrag');
  const elLag = document.getElementById('statLag');
  const elClr = document.getElementById('statClr');
  const elGraspStatus = document.getElementById('statGrasp');

  let lastTs = performance.now();
  let startTs = lastTs;
  let fpsFrames = 0;
  let fpsTimer = lastTs;
  let substepsAcc = 0;
  let smoothCpuMs = 1.0;

  window.__simDebug = {
    getStats: () => ({
      backend: renderer.backendName,
      lbm: renderer.getLbmStats ? renderer.getLbmStats() : null,
      fpsText: elFps.textContent,
      mlupsText: elStatMlups.textContent,
      gpuMsText: elStatGpuMs ? elStatGpuMs.textContent : '',
      cpuMs: smoothCpuMs,
      skippedFrames: renderer.skippedSubstepFrames || 0,
      armDragN: Math.hypot(arm.hydroForceSmooth[0], arm.hydroForceSmooth[1], arm.hydroForceSmooth[2]),
      demWaterDragN: Math.hypot(arm.demWaterForce[0], arm.demWaterForce[1], arm.demWaterForce[2]),
      demContactN: Math.hypot(arm.demContactForce[0], arm.demContactForce[1], arm.demContactForce[2]),
      hydroTorqueZ: arm.hydroTorqueSmooth,
      submergedFrac: arm.submergedFrac,
      followLagMm: arm.followLagMm,
      dragLagPct: arm.dragLagPct,
      effectiveFreq: arm.effectiveFreq,
      waterLagGain: arm.waterLagGain,
      armQ: Array.from(arm.q),
      eePos: Array.from(arm.eePos),
      graspCenter: Array.from(arm.joints.graspCenter),
      targetPos: Array.from(arm.targetPos),
      eeYaw: arm.eeYaw,
      targetYaw: arm.targetYaw,
      rc2: [arm.linkMats[7][8], arm.linkMats[7][9], arm.linkMats[7][10]],
      surfaceTension: world.fluid.surfaceTension,
      contactAngleDeg: world.fluid.contactAngleDeg,
      dem: { ...world.dem },
      graspedIdx: world.graspedIdx,
      particleCount: world.count,
      lbmHasData: world.lbmHasData,
      gpuErrors: renderer.gpuErrors || [],
    }),
    getWorld: () => world,
    applyDemPreset: (key) => applyDemPreset(key),
    setDemParams: (opts = {}) => {
      if (opts.restitution !== undefined) world.dem.restitution = clamp(Number(opts.restitution), 0.0, 0.92);
      if (opts.contactStiffness !== undefined) world.dem.contactStiffness = clamp(Number(opts.contactStiffness), 0.25, 2.50);
      if (opts.particleFriction !== undefined) world.dem.particleFriction = clamp(Number(opts.particleFriction), 0.0, 1.00);
      if (opts.wallFriction !== undefined) world.dem.wallFriction = clamp(Number(opts.wallFriction), 0.0, 1.00);
      if (opts.rollingFriction !== undefined) world.dem.rollingFriction = clamp(Number(opts.rollingFriction), 0.0, 0.45);
      syncDemSlidersFromWorld();
      setActiveDemPresetUI('', '自定义参数');
    },
    setAutoStir: (on) => toggleAutoStir(Boolean(on)),
    setAutoSpinWrist: (on) => setWristSpin(Boolean(on)),
    setSurfaceTension: (v) => {
      world.fluid.surfaceTension = clamp(Number(v), 0.0, 0.20);
      const sl = document.getElementById('sliderSurfaceTension');
      const vl = document.getElementById('valSurfaceTension');
      if (sl) sl.value = String(world.fluid.surfaceTension);
      if (vl) vl.textContent = `${world.fluid.surfaceTension.toFixed(3)} N/m`;
    },
    setContactAngle: (deg) => {
      world.fluid.contactAngleDeg = clamp(Math.round(Number(deg)), 15, 160);
      const sl = document.getElementById('sliderContactAngle');
      const vl = document.getElementById('valContactAngle');
      if (sl) sl.value = String(world.fluid.contactAngleDeg);
      if (vl) vl.textContent = fmtContactAngle(world.fluid.contactAngleDeg);
    },
    setWaterLagGain: (g) => {
      arm.waterLagGain = clamp(Number(g), 0.0, 2.5);
      if (elWaterLagSlider) {
        elWaterLagSlider.value = String(arm.waterLagGain);
        elWaterLagVal.textContent = `${arm.waterLagGain.toFixed(2)}×`;
      }
    },
    setTargetXYZ: (x, y, z) => {
      if (controls.autoStir) toggleAutoStir(false);
      arm.setTargetXY(Number(x), Number(y));
      if (z !== undefined) {
        arm.setTargetZ(Number(z));
        syncHeightSlider();
      }
    },
    setViscosity: (v) => {
      world.fluid.viscosity = clamp(Number(v), 0.02, 0.80);
      const sl = document.getElementById('sliderViscosity');
      const vl = document.getElementById('valViscosity');
      if (sl) sl.value = String(world.fluid.viscosity);
      if (vl) vl.textContent = world.fluid.viscosity.toFixed(2);
    },
    setSubsteps: (n) => {
      elSubSlider.value = String(n);
      elSubVal.textContent = `${n} 步/帧`;
      if (renderer.setSubsteps) renderer.setSubsteps(n);
    },
    stepFrame: (dt = 1 / 60) => {
      const elapsedSec = (performance.now() - startTs) * 0.001;
      arm.update(dt, controls);
      world.stepDemAndGrasp(dt, arm);
      renderer.renderFrame(dt, elapsedSec, cam, arm);
      const fh = arm.hydroForceSmooth;
      const fMag = Math.hypot(fh[0], fh[1], fh[2]);
      elDrag.textContent = `${fMag.toFixed(2)} N`;
      if (elLag) elLag.textContent = `${arm.followLagMm.toFixed(0)} mm · ${arm.dragLagPct.toFixed(0)}%`;
      elClr.textContent = `${arm.tipClearanceMm.toFixed(1)} mm`;
    },
  };

  function frame(now) {
    const dt = Math.min((now - lastTs) * 0.001, 0.033);
    lastTs = now;
    const elapsedSec = (now - startTs) * 0.001;

    const t0 = performance.now();
    arm.update(dt, controls);
    world.stepDemAndGrasp(dt, arm);
    renderer.renderFrame(dt, elapsedSec, cam, arm);
    const cpuMs = performance.now() - t0;
    smoothCpuMs = smoothCpuMs * 0.9 + cpuMs * 0.1;
    substepsAcc += (renderer.lastSubmittedSubsteps || 0);

    // Sync height slider if keyboard or auto-stir moved Z
    if (controls.zMove !== 0 || controls.autoStir) {
      syncHeightSlider();
    }

    // Telemetry update
    const fh = arm.hydroForceSmooth;
    const fMag = Math.hypot(fh[0], fh[1], fh[2]);
    histDrag[histPtr] = fMag;
    histClr[histPtr] = arm.tipClearanceMm;
    histPtr = (histPtr + 1) % histLen;

    fpsFrames++;
    if (now - fpsTimer >= 220) {
      const elapsedWindowSec = (now - fpsTimer) / 1000;
      const fps = fpsFrames / elapsedWindowSec;
      elFps.textContent = `${Math.round(fps)} FPS`;
      const lbmSt = renderer.getLbmStats ? renderer.getLbmStats() : null;
      if (lbmSt) {
        const mlups = (lbmSt.cells * (substepsAcc / elapsedWindowSec)) / 1e6;
        elStatMlups.textContent = `${mlups.toFixed(0)} MLUPS`;
        if (elStatGpuMs) elStatGpuMs.textContent = `${lbmSt.gpuMs.toFixed(1)} ms`;
        elLbmMetaText.textContent = `${(lbmSt.cells / 10000).toFixed(1)}万格 · dx=${lbmSt.dxMm.toFixed(1)}mm · ${lbmSt.useF16 ? 'FP16' : 'FP32'} · 活跃${lbmSt.activePct}% · ${lbmSt.vramMiB.toFixed(0)} MiB`;
      } else {
        elStatMlups.textContent = `${smoothCpuMs.toFixed(1)} ms`;
        if (elStatGpuMs) elStatGpuMs.textContent = '--';
      }
      elDrag.textContent = `${fMag.toFixed(2)} N`;
      if (elLag) {
        elLag.textContent = `${arm.followLagMm.toFixed(0)} mm · ${arm.dragLagPct.toFixed(0)}%`;
      }
      elClr.textContent = `${arm.tipClearanceMm.toFixed(1)} mm`;

      if (world.graspedIdx >= 0 && world.graspedIdx < world.count) {
        const sid = world.speciesId[world.graspedIdx];
        const sp = world.species[sid];
        elGraspStatus.textContent = `已抓取 · ${sp.name} (ρ=${sp.density.toFixed(2)})`;
        elGraspStatus.className = 'pill pill-grasped';
      } else if (world.candidateIdx >= 0 && world.candidateIdx < world.count) {
        const sid = world.speciesId[world.candidateIdx];
        const sp = world.species[sid];
        elGraspStatus.textContent = `可抓取 · ${sp.name} (按 Space)`;
        elGraspStatus.className = 'pill pill-ready';
      } else {
        elGraspStatus.textContent = '空手移动中';
        elGraspStatus.className = 'pill pill-idle';
      }
      drawSparkline();
      fpsFrames = 0;
      substepsAcc = 0;
      fpsTimer = now;
    }

    requestAnimationFrame(frame);
  }

  requestAnimationFrame(frame);
}

boot().catch((err) => {
  console.error(err);
  document.body.innerHTML = `<div style="color:#ff8080;padding:32px;font-family:sans-serif">
    <h2>初始化 WebGPU / WebGL2 失败</h2><pre>${err.stack || err.message}</pre></div>`;
});
