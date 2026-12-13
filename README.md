# WebGPU Arm Fluid Sim

**[Launch the demo](https://dongwang22.github.io/webgpu-arm-fluid-sim/)** · [Smaller grid](https://dongwang22.github.io/webgpu-arm-fluid-sim/?nx=64) · [简体中文](README.zh-CN.md) · [Dong Wang](https://dongwang22.github.io/)

Guide a seven-axis Panda arm through a tank of floating and sinking particles. Pick up a ball with the three-finger gripper, lift it through the water surface, then change the grip friction and try again. The fluid, particles and arm all run in your browser.

[![A three-finger Panda gripper lifting a red ball through the water surface in the WebGPU simulation](docs/underwater-grasp.jpg)](https://dongwang22.github.io/webgpu-arm-fluid-sim/)

## Try your first grasp

Open the [demo](https://dongwang22.github.io/webgpu-arm-fluid-sim/) in desktop Chrome or Edge with hardware acceleration enabled. The controls are labeled in Chinese.

1. Choose **单颗大红球** (one large red ball) and **高摩橡胶** (high-friction rubber) in the right panel.
2. Press **2** for a top view. Move the pointer over the red ball and lower the gripper with **S**. Adjust your aim until **可抓取** (in reach) appears.
3. Hold **Space** to close the fingers. When the status reads **已抓取** (grasped), press **W** to lift. Release **Space** to drop the ball.

Switch to **超滑冰球** (low friction) and repeat the lift. For a different experiment, select **160 颗漩涡** and press **T** to stir. Watch how the yellow, green and red particles separate as the water settles.

## Run locally

The repository includes the robot meshes. Python 3 serves the files using its standard library. There is no build step or package install.

```sh
git clone https://github.com/dongwang22/webgpu-arm-fluid-sim.git
cd webgpu-arm-fluid-sim
python server.py 8765
```

The server opens [localhost:8765](http://localhost:8765/) automatically. On Windows, double-click `start.bat` for the same result. Use `python3` if that is your Python executable. Stop the server with **Ctrl+C**.

Use localhost or HTTPS so the browser can load ES modules, fetch the meshes and request WebGPU. Opening `index.html` directly as a file can prevent the app from starting.

## Controls

| Action | Input |
| --- | --- |
| Move across the tank | Move the pointer, or turn off hover tracking and drag with the left button |
| Raise / lower | Mouse wheel, `W` / `S` or `↑` / `↓` |
| Grip / release | Hold / release `Space`, or press `G` to toggle the grip |
| Rotate the wrist | `Q` / `E` or `←` / `→`. Press `R` for continuous rotation |
| Start / stop stirring | `T` |
| Orbit / zoom | Right-drag or `Alt` + left-drag / `Shift` + wheel |
| Perspective / top / front | `1` / `2` / `3`. Press `C` to restore perspective |
| Reset particles and water | `X` |

If a slider has keyboard focus, click the 3D view before using shortcuts.

## How the simulation works

| Component | Implementation |
| --- | --- |
| [Free-surface flow](src/webgpu_lbm_compute.js) | WebGPU compute shaders advance a D3Q19 lattice Boltzmann model with a volume-of-fluid interface, Smagorinsky turbulence model and moving solid boundaries. Active blocks skip empty air. |
| [Particles and contact](src/fluid_dem.js) | A CPU discrete element model (DEM) handles up to 360 spheres. Spatial hashing narrows collision pairs. Each of the three groups has independent count, density and diameter controls. |
| [Arm and gripper](src/robot_arm.js) | Damped least-squares inverse kinematics keeps the gripper pointing down while the wrist can turn independently. Eight capsules represent the gripper assembly for contact and fluid interaction. |
| [Rendering and feedback](src/renderer_webgpu.js) | The renderer combines the robot meshes with a ray-marched water volume. An asynchronous GPU readback supplies forces, local velocities and immersion data to the CPU simulation. |

The grasp model selects a nearby sphere as the fingers close and tests whether the grip can carry the load. It is a simplified constraint with a slip condition. Treat the displayed forces as simulation feedback for comparing settings. Quantitative use would require calibration and validation.

### Performance and compatibility

- **WebGPU** starts at **150 × 150 × 150** cells and four fluid substeps per frame. The solver uses FP16 storage when `shader-f16` is available and FP32 otherwise. The panel exposes grid resolution, 1–12 substeps, viscosity, surface tension and contact angle.
- **On a slower GPU**, start with [`?nx=64`](https://dongwang22.github.io/webgpu-arm-fluid-sim/?nx=64) for a 64 × 64 × 44 grid. Reduce substeps to lower the work per frame. The top-left display shows the active backend and grid.
- **[WebGL2 compatibility mode](https://dongwang22.github.io/webgpu-arm-fluid-sim/?backend=webgl2)** uses [WebGL2 rendering](src/renderer_webgl2.js) with a CPU velocity grid (24 × 24 × 16) and water height field (48 × 48). The app tries this path when WebGPU is unavailable. The 3D VOF-LBM solver requires WebGPU.

## Development

[`src/main.js`](src/main.js) connects input, presets and the frame loop. Inspect `window.__simDebug.getStats()` in the browser console for the backend, grid, particle count, grasp state and GPU errors.

<details>
<summary>Rebuild the Panda meshes (optional)</summary>

Download the [Franka Emika Panda model from MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/franka_emika_panda). Point the converter at the directory containing `panda.xml` and `assets/`.

```sh
python bake_panda_assets.py /path/to/mujoco_menagerie/franka_emika_panda
```

This regenerates `assets/panda_links.bin` and `assets/panda_manifest.json`. Running the browser demo does not require MuJoCo.

</details>

Issues and pull requests are welcome. For [bug reports](https://github.com/dongwang22/webgpu-arm-fluid-sim/issues), include the browser version, GPU, active backend, grid size and steps to reproduce.

## License and credits

[Dong Wang](https://dongwang22.github.io/) releases the original code under the [MIT License](LICENSE). The converted Franka Emika Panda meshes and manifest retain their [Apache-2.0 license](assets/LICENSE-Panda.txt). See [model credits and conversion notes](assets/NOTICE.md).
