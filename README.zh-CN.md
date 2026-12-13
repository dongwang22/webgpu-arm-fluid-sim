# WebGPU Arm Fluid Sim · 水下抓取仿真

**[在线体验](https://dongwang22.github.io/webgpu-arm-fluid-sim/)** · [低分辨率模式](https://dongwang22.github.io/webgpu-arm-fluid-sim/?nx=64) · [English](README.md) · [王东的个人主页](https://dongwang22.github.io/)

用七轴 Panda 机械臂从水底夹起一颗红球，观察夹爪出水时的波纹。把夹爪摩擦系数调低，再试一次，看看红球能否留在指间。水流、颗粒和机械臂的运动都由浏览器实时计算。

[![三指夹爪从水中提起红球，水面上漂浮着黄色和绿色颗粒](docs/underwater-grasp.jpg)](https://dongwang22.github.io/webgpu-arm-fluid-sim/)

## 第一次抓取

建议用开启硬件加速的桌面版 Chrome 或 Edge 打开[在线演示](https://dongwang22.github.io/webgpu-arm-fluid-sim/)。

1. 在右侧面板选择 **「单颗大红球」** 和 **「高摩橡胶」**。
2. 按 **2** 切到俯视视角。用鼠标对准红球，按 **S** 降下夹爪，微调位置直到左上角出现 **「可抓取」**。
3. 按住 **空格键** 闭合夹爪。看到 **「已抓取」** 后，按 **W** 提起红球，松开空格键让它落回水中。

换成「超滑冰球」，比较红球在两种摩擦条件下的滑落情况。想观察颗粒分层，可以选择「160 颗漩涡」，按 **T** 开始搅拌，再按一次停止，观察三种颜色的小球分别停在哪个深度。

## 本地运行

项目已包含机械臂模型。只需 Python 3 标准库提供静态文件服务，无需安装第三方包或编译前端。

```sh
git clone https://github.com/dongwang22/webgpu-arm-fluid-sim.git
cd webgpu-arm-fluid-sim
python server.py 8765
```

服务启动后会自动打开 [localhost:8765](http://localhost:8765/)。Windows 用户也可以双击 `start.bat`。如果系统使用 `python3` 命令，替换最后一行的 `python` 即可。按 **Ctrl+C** 停止服务。

请通过 localhost 或 HTTPS 访问。直接双击 `index.html` 可能导致浏览器拦截 JavaScript 模块或模型文件的加载。

## 操作速查

| 操作 | 按键或鼠标 |
| --- | --- |
| 水平移动夹爪 | 移动鼠标。关闭「鼠标直接悬停跟随」后改为左键拖动 |
| 升高 / 降低 | 滚轮、`W` / `S` 或 `↑` / `↓` |
| 抓取 / 释放 | 按住 / 松开空格键，或按 `G` 切换持续闭合状态 |
| 旋转手腕 | `Q` / `E` 或 `←` / `→`，按 `R` 切换连续旋转 |
| 开始 / 停止自动搅拌 | `T` |
| 旋转 / 缩放视角 | 右键拖动或 `Alt` + 左键拖动 / `Shift` + 滚轮 |
| 透视 / 俯视 / 正视 | `1` / `2` / `3`，按 `C` 恢复透视视角 |
| 重置颗粒与水面 | `X` |

调完滑块后，如果快捷键没有响应，先点击三维视图，让键盘焦点离开滑块。

## 仿真原理

| 模块 | 实现方式 |
| --- | --- |
| [自由液面流动](src/webgpu_lbm_compute.js) | WebGPU 计算着色器用 D3Q19 格子玻尔兹曼法（LBM）求解流动，用流体体积分数法（VOF）追踪自由液面。求解器包含 Smagorinsky 湍流模型和移动固体边界，按网格块跳过空的气相区域。 |
| [颗粒与接触](src/fluid_dem.js) | CPU 端用离散元法（DEM）模拟最多 360 颗球，通过空间哈希筛选可能碰撞的颗粒对。黄、绿、红三组可分别调节数量、密度和直径。 |
| [机械臂与夹爪](src/robot_arm.js) | 阻尼最小二乘逆运动学让夹爪保持朝下，手腕可独立旋转。8 个胶囊体近似夹爪组件的几何形状，参与接触和流体计算。 |
| [渲染与反馈](src/renderer_webgpu.js) | 渲染器用光线步进绘制水体并与机械臂模型合成。CPU 异步读取 GPU 计算的受力、局部流速和浸没程度，用于更新颗粒与机械臂运动。 |

夹爪闭合时，程序会选取范围内最近的球，用简化约束维持抓取。当负载超过可承受的夹持力时，球会滑落。界面中的力值适合比较参数变化的影响，定量使用前需另行标定和验证。

### 性能与兼容性

- **WebGPU** 默认采用 **150 × 150 × 150** 网格，每帧执行 4 个流体子步。支持 `shader-f16` 时使用 FP16 存储，否则使用 FP32。面板可调整网格、每帧子步数（1–12）、黏度、表面张力和接触角。
- **运行卡顿时**，可打开 [`?nx=64`](https://dongwang22.github.io/webgpu-arm-fluid-sim/?nx=64)，用 64 × 64 × 44 网格启动，再按需调低每帧子步数。左上角会显示实际后端和网格尺寸。
- **[WebGL2 兼容模式](https://dongwang22.github.io/webgpu-arm-fluid-sim/?backend=webgl2)** 使用 [WebGL2 渲染](src/renderer_webgl2.js)，CPU 负责计算 24 × 24 × 16 速度场和 48 × 48 水面高度场。WebGPU 不可用时程序会尝试此模式。完整的三维 VOF-LBM 求解需要 WebGPU。

## 开发与反馈

[`src/main.js`](src/main.js) 负责输入、预设与逐帧更新。在浏览器控制台执行 `window.__simDebug.getStats()` 可以查看后端、网格、颗粒数量、抓取状态及 GPU 错误。

<details>
<summary>重新生成 Panda 模型文件（可选）</summary>

下载 [MuJoCo Menagerie 中的 Franka Emika Panda 模型](https://github.com/google-deepmind/mujoco_menagerie/tree/main/franka_emika_panda)，将包含 `panda.xml` 和 `assets/` 的目录传给转换脚本。

```sh
python bake_panda_assets.py /path/to/mujoco_menagerie/franka_emika_panda
```

脚本会重新生成 `assets/panda_links.bin` 和 `assets/panda_manifest.json`。直接运行仿真无需安装 MuJoCo。

</details>

欢迎提交 [Issue](https://github.com/dongwang22/webgpu-arm-fluid-sim/issues) 或 Pull Request。报告问题时请附浏览器版本、显卡型号、实际运行后端、网格尺寸及复现步骤。

## 许可证与致谢

[王东（Dong Wang）](https://dongwang22.github.io/)以 [MIT 许可证](LICENSE) 发布原创代码。转换后的 Franka Emika Panda 模型和清单保留上游的 [Apache-2.0 许可证](assets/LICENSE-Panda.txt)，详见[模型来源与转换说明](assets/NOTICE.md)。
