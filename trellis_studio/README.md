# TRELLIS Studio · 三维资产期末项目

输入一张物体图像，基于同一个 SLAT 生成 Gaussian、Mesh 和 Radiance Field，支持查看、编辑、导出、历史恢复与实验记录。官方 TRELLIS 源码保持独立，本项目代码均位于本目录。

现场操作见 [交付与演示指南](交付与演示指南.md)，三表示专属编辑的方案、实现和测试记录见 [优化计划](三表示编辑优化计划.md) 与 [浏览器实测](reports/specialty-verification/结果.md)。局部表面笔刷、UV/PBR 材质和多视图输入的验收记录见 [新增功能实测](reports/新增功能实测.md)。项目总结果见 [项目报告](reports/项目报告.md) / [HTML 报告](reports/project-report.html)。运行 `python -m trellis_studio.scripts.build_delivery` 可将源码、示例和报告打包到 `reports/studio-delivery.zip`。

## 启动和访问

```bash
CUDA_VISIBLE_DEVICES=0 bash trellis_studio/start.sh
```

在项目根目录运行上述命令。默认监听 `0.0.0.0:1796`，本机打开 <http://127.0.0.1:1796>。通过远程 SSH 使用时可在自己电脑运行下面的端口转发命令。

```bash
ssh -L 1796:127.0.0.1:1796 你的用户名@服务器地址
```

然后在电脑浏览器打开 `http://127.0.0.1:1796`。先运行 `nvidia-smi`，将启动命令里的 `0` 改为空闲卡编号。通过 `STUDIO_HOST`、`STUDIO_PORT` 修改监听地址或端口，也可通过 `STUDIO_CONDA_ENV` 指定环境名称。

浏览器回归脚本沿用 `7860` 端口。运行这些脚本前用 `STUDIO_PORT=7860 bash trellis_studio/start.sh` 启动服务。

## 操作

1. 上传 PNG/JPEG，或展开自建示例选择物体；默认处理前景。透明 PNG 使用 alpha，普通照片使用本地 U2Netp。若分割不理想，可自行提供透明 PNG，或取消处理前景（保留整张图像）。
2. 设置随机种子、采样步数和引导强度，点击生成。首次加载较慢，后续复用内存中的模型；图片按任务排队执行。
3. 从三个工作台卡片选择表示。Gaussian 是点基元工作台，调点大小、局部颜色、透明度和清理阈值；Mesh 是表面工作台，可在 GLB 查看窗里拖动笔刷选中真实表面，再推拉、平滑、减面和检查线框；Radiance Field 是空间场工作台，保留 X/Y/Z 薄层、调局部密度并切换颜色、不透明度和深度视图。卡片上的快速任务可直接演示各自优势。
4. “选上半部 / 选下半部 / 作用于整体”快速设定空间范围；盒形框显示实际作用范围，选区边缘可柔化。比较显示与修改效果，实时报数分别显示高斯点数、Mesh 顶点/面数、RF 叶节点数。
5. 预览会先用交互分辨率，再自动生成清晰帧；状态栏显示分辨率和渲染时间。三种资产也都支持三轴旋转、缩放和平移。Mesh 支持法线表面、线框叠加、纯线框和顶点色。
6. 每种表示独立保留自己的修改，可逐步撤销、重做，或恢复该表示的原始状态。预览和导出都从未修改的源资产重新计算。
7. Gaussian 的高斯大小、透明度、清理和颜色写入 PLY；Mesh 笔刷选区、推拉、平滑、简化及顶点色写入 GLB。开启 PBR 后导出 ZIP，包含带嵌入标准 glTF 2.0 metallic-roughness 材质的 GLB、基础颜色/切线空间法线/金属粗糙度贴图和材质清单。UV 生成前默认把超高面数 Mesh 简化至 100,000 面，可选 50,000、100,000、200,000 面上限。RF 空间薄层、局部密度和颜色写入 ZIP，三轴场景变换记入 `scene.json`。Mesh 推拉可能造成局部自交，RF 薄层不代表真实内部扫描。
8. 查看历史、下载完整资产 ZIP，或在实验页下载 CSV 和记录真实观察者评分。

| 表示 | 默认导出 | 修改如何保存 |
| --- | --- | --- |
| Gaussian | `.ply` | XYZ 平移/旋转、尺度、裁剪、局部透明度/大小/颜色、弱点清理 |
| Mesh | `.glb` | XYZ 平移/旋转、尺度、裁剪、局部表面推拉、顶点色、简化与平滑 |
| Radiance Field | `.zip`（原生 NPZ + scene.json） | 空间薄层、裁剪、局部密度/颜色写入 NPZ；三轴变换写入场景参数 |

RF 原生资产不是通用网格。每次任务另外保存三种表示的无 pickle NPZ，便于无损恢复；`assets.py` 定义了版本化格式。

Gaussian 大小修改缩放点的协方差，不创建表面；清理阈值会删除低透明度点，页面显示修改前后的点数。Mesh 表面推拉改变所选三角面顶点坐标，柔化边缘不能修复自交。RF 薄层按照叶节点中心保留整个稀疏节点，边界精度受其尺寸限制；不透明度和深度视图仅供观察，不写入资产。局部颜色/密度/高斯大小/透明度与 Mesh 推拉支持柔化影响边缘；几何移除仍按盒选边界执行。不同工作台保存独立状态。拖动时采用 256px 快速预览，松手后恢复 512px；渲染器与网格拓扑结果使用短期缓存。

多视图生成支持 2–4 张同一物体照片，使用 TRELLIS 官方多视图采样，可选择 MultiDiffusion 融合或逐步轮换视角。视角标签会随历史记录保存，官方采样器按图片条件顺序采样，不使用相机标定。

游戏 PBR 材质由当前 Mesh 顶点颜色烘焙成 Base Color，由几何法线生成切线空间 Normal，Metallic-Roughness 贴图按用户的粗糙度/金属度设置填充。这是可编辑的游戏材质起点，单一颜色输入不能推断可靠的真实材质属性。

## 目录与后续修改

```text
trellis_studio/
  server.py            # FastAPI 接口、任务队列、评分、CSV
  engine.py            # 共享生成、编辑、计时、渲染与导出
  assets.py            # 三种原生表示保存/重载和 GLB 导出
  schemas.py           # 输入参数和范围
  config.py / env.sh   # 模型、缓存、环境配置
  static/              # 中文网页，Three.js 本地依赖，无外部 CDN
  scripts/             # 数据准备、短训、批量实验、浏览器核验、报告生成
  data/                # 自建合成物体集和真实照片集成案例
  runs/<任务ID>/       # 输入、SLAT、三种资产、预览、参数、指标、编辑导出
  training/ss_vae/     # 官方训练配置、50 步日志、loss 和检查点
  reports/             # 报告、图表、测试结果、实验汇总和网页截图
  tests/               # 原生重载、编辑、导出及接口验证
```

改界面主要编辑 `static/index.html`、`style.css`、`app.js`；改生成步骤和编辑能力主要编辑 `engine.py`。静态文件刷新浏览器生效；Python 代码修改后需要重启服务。GPU 工作使用单个执行线程，避免同一服务内多次推理争用显存；历史保存到磁盘，重启后仍可查看。

每次任务的 `metrics.json` 区分模型加载、前景处理、条件提取、结构生成、SLAT、各解码器和导出。共享阶段不重复计入每个表示。渲染测量先预热一次再同步计时三次；测量含编辑、renderer 创建、GPU 渲染、CPU 回传和 PNG 编码，是本机查看流程的耗时。它不等同于浏览器端 FPS，也不能代表各表示的理论速度。RF 网页渲染固定采样随机数以稳定重载比较。

## 复现实验和训练

```bash
source trellis_studio/env.sh
CUDA_VISIBLE_DEVICES=3 python -m trellis_studio.scripts.prepare_dataset
CUDA_VISIBLE_DEVICES=3 python -m trellis_studio.scripts.train_short
CUDA_VISIBLE_DEVICES=3 python -m trellis_studio.scripts.batch_experiments
CUDA_VISIBLE_DEVICES=0 python -m pytest trellis_studio/tests -q
python -m trellis_studio.scripts.build_report
```

这些命令需要在项目根目录执行。数据准备会重建同名合成数据；短训会执行新的 50 步，覆盖同名检查点，并保留上一次 loss 日志。批量实验按完整实验标识跳过已经成功的记录；初次运行为 20 张主实验、5 张各追加三次预热后计时、5 张 seed=7 对照和一张 12 步对照。

短训使用官方模型结构、官方损失和 `SparseStructureVaeTrainer`。初始化官方 SS encoder/decoder 权重，调整 batch=1、float32、数据线程=0 和日志/快照间隔，完成 50 次真实更新，再用官方加载器恢复模型、优化器、EMA 和采样状态。自建数据无美学人工分数，以 0 作“未评分”标记，并在配置中显式将筛选阈值设为 0。该训练只验证链路，不证明收敛或论文规模复现；应用继续使用官方预训练权重。

重新加载原生资产，无需加载生成模型：

```bash
source trellis_studio/env.sh
CUDA_VISIBLE_DEVICES=1 python -m trellis_studio.scripts.render_asset \
  trellis_studio/runs/<任务ID>/radiance_field.npz --output rf-reloaded.png
# 同一入口也接受网页导出的 RF ZIP，自动恢复保存的场景变换。
```

## 环境、来源和边界

环境路径为 `/home/yixin/miniconda3/envs/trellis`，PyTorch 2.4.0 / CUDA 11.8，RTX 4090。代码固定于 `193e0502b5cb3eb5997ec457d5340e95d09b158e`；TRELLIS 权重 revision 为 `25e0d31ffbebe4b5a97464dd851910efc3002d96`。权重和扩展来源见 `../results/official-example/model-and-source-manifest.json`。DINOv2 直接使用本机官方 Torch Hub 缓存，避免启动时请求 GitHub；其历史下载来自 main，未独立固定 commit。U2Netp 来自官方 rembg release，MD5 为 `8e83ca70e441ab06c318d82300c84806`。

已修复 PyTorch 的 MKL 符号问题和 C++ 运行库链接；完整推理与官方短训均已实测。环境仍存在已登记的 Conda 原生依赖约束不一致，详见 `../results/official-example/environment/conda-dependency-audit.json`；`pip check` 不检查这些约束。不要在此环境无约束升级 torch/MKL/Transformers；迁移时依据固定版本建立新的环境验证。

新增 Python 依赖版本见 `requirements-app.txt`；它是应用层依赖清单，不是 CUDA 算子的一键安装文件。

主实验使用 CC0 自建程序化合成图片，真实照片仅作 RGB/去背景集成案例；小样本结果不代表真实照片泛化能力。单图未见的背面由模型补全。未组织真实人工评审时不报告人工分数；网页提供评分入口，方便后续加入 3–5 名观察者评价。

Three.js 0.170.0 按 MIT 使用，许可在 `static/vendor/THREE-LICENSE.txt`；TRELLIS、模型和各算子沿用各自上游许可，不因本项目而变更。合成数据的许可见 `data/procedural/LICENSE.txt`，真实照片来源见 `data/real-photo/SOURCE.txt`。
