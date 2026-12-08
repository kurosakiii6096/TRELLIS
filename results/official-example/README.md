# TRELLIS 官方图像示例：运行与产物

2026-11-11 已完成官方图像条件模型的推理、三种表示渲染、Gaussian PLY 与纹理 GLB 导出，产物已重新核验。此目录提供本机运行入口和实际环境记录。

## 查看结果

![输入与三种表示的四个视角](./preview.png)

| 产物 | 内容 | 大小 |
| --- | --- | ---: |
| `sample_gs.mp4` | Gaussian 旋转渲染 | 666,671 B |
| `sample_rf.mp4` | Radiance Field 旋转渲染 | 543,182 B |
| `sample_mesh.mp4` | Mesh 法线旋转渲染 | 856,749 B |
| `sample.glb` | 纹理 Mesh，可使用兼容 glTF 的查看器加载 | 2,510,868 B |
| `sample.ply` | 3D Gaussian，需 Gaussian splatting 查看器 | 32,520,736 B |

上述二进制产物由重跑脚本生成至本目录。

三个视频均逐帧解码通过：512×512，300 帧，30 fps，10 秒。GLB 重载得到 28,833 个三角面、29,031 个导出顶点和 1024×1024 纹理；PLY 含 478,240 个 Gaussian。Mesh 视频为法线显示，GLB 提供烘焙后的颜色纹理。

## 算法与输入输出

输入为官方 [T.png](https://github.com/microsoft/TRELLIS/blob/193e0502b5cb3eb5997ec457d5340e95d09b158e/assets/example_image/T.png)，使用透明通道确定前景。DINOv2 提取图像条件，稀疏结构流模型及解码器产生活跃体素坐标，SLAT 流模型生成结构化潜表示；同一个 SLAT 分别经过 Gaussian、Radiance Field 和 Mesh 解码器生成资产。

本次 seed=1；稀疏结构和 SLAT 各采样 25 步，CFG strength 均为 5.0，其他参数取本地 `pipeline.json` 默认值。每种表示渲染 300 个视角；GLB 使用官方后处理设置 `simplify=0.95`、`texture_size=1024`，从 Gaussian 烘焙纹理。其 2,500 次纹理优化属于后处理，不是生成模型训练。

## 本机重跑

环境位于 `/home/yixin/miniconda3/envs/trellis`。先查看 GPU 占用，再选择空闲卡，例如将下方的 `1` 换为当前可用 GPU 编号：

```bash
nvidia-smi
CUDA_VISIBLE_DEVICES=1 bash /cold_disk/data/zyx_data/3DV/results/official-example/run_official_example.sh
```

脚本激活 `trellis`，指定项目盘内的模型和 Torch Hub 缓存、xformers attention、spconv native 算法、CUDA 11.8 编译器及 GCC/G++ 11.4。本机路径是固定的，迁移时需要修改。再次运行会覆盖同名视频、GLB 和 PLY，控制台日志另存为 `logs/run-<UTC时间>.log`。首次成功运行的完整控制台日志未归档，因此没有可用于报告的可靠端到端耗时或峰值显存。

Python 文件是官方 `example.py` 的副本，仅调整模型加载目录和输出路径；原 TRELLIS 仓库未修改。官方管线内部仍使用 Torch Hub 获取 DINOv2，已存在缓存；不能据此承诺在任意网络环境下完全离线。当前示例使用 RGBA 输入，不会触发背景去除权重下载；普通 RGB 照片的 rembg 分支仍待验证。

只核验现有产物并重建预览，不运行模型：

```bash
PYTHONDONTWRITEBYTECODE=1 /home/yixin/miniconda3/envs/trellis/bin/python \
  /cold_disk/data/zyx_data/3DV/results/official-example/verify_artifacts.py
```

核验结果保存在 [artifact-check.json](./artifact-check.json)。它包括文件 SHA256、视频解码统计、GLB 几何纹理与 PLY 数值检查。

## 模型和代码来源

- TRELLIS：<https://github.com/microsoft/TRELLIS>，commit `193e0502b5cb3eb5997ec457d5340e95d09b158e`。
- 权重：<https://huggingface.co/microsoft/TRELLIS-image-large>，revision `25e0d31ffbebe4b5a97464dd851910efc3002d96`；通过 `https://hf-mirror.com` 下载到 `../../models/TRELLIS-image-large/`。
- 图像编码器：官方 DINOv2 `dinov2_vitl14_reg4_pretrain.pth`，由 `dl.fbaipublicfiles.com` 下载到 `../../torch-cache/hub/checkpoints/`。Torch Hub 代码来自官方 `main` 缓存，没有独立核实并固定 Git commit。
- [model-and-source-manifest.json](./model-and-source-manifest.json) 保存文件 SHA256、大小、revision、下载 ETag 和扩展仓库提交。全部 8 个 TRELLIS safetensors 的 SHA256 匹配下载元数据中的 LFS ETag。

核验本地权重：

```bash
cd /cold_disk/data/zyx_data/3DV
sha256sum -c results/official-example/weights.sha256
```

## 环境状态和限制

PyTorch 为 2.4.0 / CUDA 11.8，torchvision 为 0.19.0。原 `iJIT_NotifyEvent` 错误通过在 `trellis` 内将 MKL 和 Intel OpenMP 回退至 2022.1.0 解决；PyTorch CUDA 构建保留，共享 base 环境未修改。CUDA 张量、xformers attention、Open3D 操作及 CUDA `sm_89` 编译运行测试通过。

扩展版本为 xformers 0.0.27.post2+cu118、spconv-cu118 2.3.8、nvdiffrast 0.4.0、diffoctreerast 0.0.0、diff-gaussian-rasterization 0.0.0、Kaolin 0.18.0 和 Warp 1.19.0。Transformers 固定为 4.46.3、huggingface-hub 为 0.26.2。Kaolin 使用官方脚本指定的 Torch 2.4/cu121 wheel，当前仅验证本示例使用的功能。Warp 的启动输出有自身 CUDA 构建版本，不能将它当成本机 nvcc 版本。

[environment](./environment/) 提供 Conda explicit、环境 YAML、pip freeze、包列表、编译核验结果和依赖审计。这些是实际状态快照，含本机路径，不能保证直接重建：`pip check` 已通过，但 Conda 依然存在 13 项原生依赖/约束不一致，涉及 MKL 与 NumPy 相关包、OpenMP/zlib、binutils/ld、sysroot 头文件和部分 CUDA 开发组件。NumPy/SciPy 基本计算与完整示例实测通过；后续迁移或训练前应在独立环境整理一致的依赖，避免无约束更新替换 CUDA PyTorch。

PLY 中 9 个原始 opacity logit 为正无穷：官方导出对 alpha=1 取 inverse sigmoid 导致该值，sigmoid 后的实际不透明度仍为 1；其余属性均有限，无 NaN。原文件保留，外部查看器的兼容性待验证。

本轮完成的是官方推理链路验证。尚未进行模型训练、自选图像实验或统一交互界面开发。RF 原生表示没有落盘，GLB 使用 Gaussian 烘焙外观，现有文件大小也不能直接作为三种原生表示的公平存储比较。完整说明见 [第一阶段检查记录](../../docs/TRELLIS第一阶段检查记录.md)。
