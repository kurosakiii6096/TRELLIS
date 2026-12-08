# TRELLIS 第一阶段：算法、环境与训练数据检查记录

**检查时间：** 2026 年 11 月 11 日，UTC。硬件空闲情况、磁盘空间与网络状态会变化。  
**检查范围：** 本机硬件、现有源码和 Conda 环境、下载连通性、官方训练数据与配置，以及官方图像推理示例的实际运行。

> **后续状态（2026-11-13）：** 本文是第一阶段的历史检查记录，下文“尚未训练/未实现界面”描述的是当时状态。后续已完成 50 步真实训练验证、20 张自建合成主实验和可上传、生成、编辑、导出的网页。最新入口为 [系统说明](../trellis_studio/README.md) 和 [实际项目报告](../trellis_studio/reports/项目报告.md)。

## 一、检查结论

本文前六节保留了 11 月 10 日首次检查时的原始状态，表格中的“失败/缺失”描述均指修复前状态；第八节是 11 月 11 日完成修复后的实测结果。

机器有满足官方最低显存要求的 NVIDIA GPU，项目数据盘空间充足，TRELLIS 源码和一个 `trellis` Conda 环境已经存在。首轮检查发现 PyTorch 的 `iJIT_NotifyEvent` 动态符号错误和关键扩展缺失；本轮已修复并完成官方示例。当前 `trellis` 可导入 PyTorch 2.4.0+cu118，识别 4 张 GPU 并完成 CUDA 张量运算；CUDA 11.8 编译器、宿主 GCC 11.4 工具链和推理所需扩展已配置。模型和 DINOv2 权重均保存在项目盘。

官方示例已完成三种表示生成、渲染及 GLB/PLY 导出，逐帧解码和模型重载核验已通过；结果入口见 [运行与产物说明](../results/official-example/README.md)。`pip check` 已通过，但 Conda 包仍有 13 项依赖或约束不一致，已单独记录，不能视为可直接迁移的完整环境锁文件。

训练方面尚未执行真实参数更新。若继续验证最小训练流程，可使用官方稀疏结构 VAE 配置，另行准备体素化三维数据。计划中的 50 次短训需要修改日志和保存间隔；只执行 `--tryrun` 不会进行训练。

## 二、算法流程笔记

本项目采用 TRELLIS 图像条件模型：

1. 接收一张单物体图片。预处理会使用透明通道或背景去除，裁切并调整输入尺寸，再提取图像条件特征。
2. 第一阶段根据图像条件采样稀疏结构：生成占据结构的潜变量，并解码为活跃体素坐标。
3. 第二阶段根据相同图像条件与活跃体素坐标采样 SLAT，得到附着在稀疏三维位置上的局部特征。
4. 对同一个 SLAT 调用各自的解码器，得到 Gaussian、Radiance Field 和 Mesh。
5. 使用对应渲染器查看结果。官方示例提供 Gaussian 的 PLY 输出，以及结合 Gaussian 和 Mesh 的带纹理 GLB 输出；Radiance Field 在示例中提供渲染，没有演示独立文件导出。

核对代码可参考[图像推理管线](https://github.com/microsoft/TRELLIS/blob/193e0502b5cb3eb5997ec457d5340e95d09b158e/trellis/pipelines/trellis_image_to_3d.py)、[官方示例](https://github.com/microsoft/TRELLIS/blob/193e0502b5cb3eb5997ec457d5340e95d09b158e/example.py)和[项目论文](https://arxiv.org/abs/2412.01506v3)。单张图片看不到的背面是生成模型补全的结果，不能直接作为真实物体的精确重建。

## 三、硬件与系统

| 项目 | 检查结果 | 判断 |
| --- | --- | --- |
| 系统 | Ubuntu 24.04.4 LTS，x86_64 | 符合官方 Linux 要求；官方并未据此保证此系统与所有依赖组合都经过测试 |
| GPU | 4 × NVIDIA GeForce RTX 4090，各 24,564 MiB | 单卡显存高于官方列出的 16 GB 最低要求；尚未实测三种表示同时生成的峰值显存 |
| GPU 当前占用 | 0/1/2/3 号卡分别约 480/4/6,800/10,996 MiB | 1 号卡检查时基本空闲，开始运行时需重新检查；避免影响他人任务 |
| 驱动 | NVIDIA 590.48.01；`nvidia-smi` 显示 CUDA 13.1 | 显示值是驱动支持的 CUDA 版本信息，不代表系统已安装 CUDA 13.1 Toolkit |
| 主内存 | 共 125 GiB，可用约 38 GiB；8 GiB swap 基本用满 | 依赖编译时观察内存与 swap；不可把当前读数当成资源预约 |
| 项目数据盘 | `/cold_disk` 剩余约 3.0 TB | 可用于模型、缓存、数据与结果 |
| 系统盘 | `/` 剩余约 76 GB，使用率 92% | Conda、默认 Hugging Face 缓存和 `/tmp` 所在盘空间相对紧张，下载前规划缓存位置并保留余量 |

官方 README 指出 NVIDIA GPU 至少 16 GB，测试过 CUDA Toolkit 11.8 和 12.2，默认示例环境使用 PyTorch 2.4.0 和 CUDA 11.8。具体版本和驱动兼容性仍需通过实际安装、扩展导入和示例推理验证。

## 四、源码和 Conda 环境

### 4.1 源码

- 路径：`/cold_disk/data/zyx_data/3DV/TRELLIS`。
- 当前 Git 提交：`193e0502b5cb3eb5997ec457d5340e95d09b158e`；工作树检查未显示本地更改。
- Mesh 子模块已检出，当前提交为 `815e075a2a400d06c48d94c347674344ed6ae5c5`。
- 上游 [README](https://github.com/microsoft/TRELLIS/blob/193e0502b5cb3eb5997ec457d5340e95d09b158e/README.md) 包含安装、预训练模型、推理及训练说明。[DATASET.md](https://github.com/microsoft/TRELLIS/blob/193e0502b5cb3eb5997ec457d5340e95d09b158e/DATASET.md) 包含数据准备流程。

### 4.2 现有 `trellis` 环境（首次检查，修复前）

| 项目 | 检查结果 |
| --- | --- |
| Conda | 23.11.0 |
| 环境位置 | `/home/yixin/miniconda3/envs/trellis` |
| Python | 3.10.22 |
| 已登记的 PyTorch | 2.4.0，构建版本为 CUDA 11.8；`pytorch-cuda` 为 11.8 |
| PyTorch 实际导入 | **失败**：`libtorch_cpu.so: undefined symbol: iJIT_NotifyEvent` |
| 数学库 | `mkl` 2025.0.0、`intel-openmp` 2025.0.0。需进一步验证动态库兼容性，不能仅根据版本断定根因 |
| CUDA 包 | 运行时相关包多为 11.8；同时存在 `cuda-version` 13.3 元包，需核对包之间的解析结果和实际编译工具链 |
| Python 扩展包发现检查 | `xformers`、`flash_attn`、`spconv`、`kaolin`、`nvdiffrast`、`diffoctreerast`、Gaussian rasterization 和 `gradio` 未被发现；`rembg`、`transformers`、`huggingface_hub`、`PIL`、`utils3d` 可被发现 |

“可被发现”仅表示 Python 能找到对应包，并不等于能够成功导入或运行。`trellis` 环境的 PyTorch 导入失败后，尚未测试其 GPU 张量运算和后续扩展导入。对照检查：当前 base 环境的 PyTorch 2.2.2+cu121 可以导入并识别 4 张 GPU，这证明驱动和 base 环境的 CUDA 通路可用，但不证明 `trellis` 环境可用。

### 4.3 编译工具链（首次检查，修复前）

- 当前 PATH 中没有 `nvcc`，也未发现 `/usr/local/cuda`；在 `trellis` 环境目录中未发现 `bin/nvcc`。
- Conda 包缓存中有 `/home/yixin/miniconda3/pkgs/cuda-nvcc-11.8.89-0/bin/nvcc`，执行 `--version` 显示 CUDA 11.8.89；对应的 CUDA 11.8 头文件出现在另一个缓存包中。
- 系统默认 GCC 为 13.3.0；检查时未发现 `/usr/bin/gcc-11` 或 `/usr/bin/gcc-12`。CUDA 扩展编译可能涉及宿主编译器兼容问题，需结合实际 Toolkit、PyTorch、扩展要求验证。
- **不能把缓存中的 `nvcc` 路径直接当成完整可用的 CUDA Toolkit。**应检查编译器、头文件和开发库是否在同一可用前缀中，以及宿主编译器版本是否兼容，再尝试构建。

## 五、网络与模型文件（首次检查，修复前）

检查时针对 GitHub TRELLIS 页面、Hugging Face 模型页面和 GitHub raw 文件的 HTTPS 请求均在约 15 秒后超时；Hugging Face 模型元数据请求也在约 20 秒后超时。此结果只说明**当前时刻当前运行环境的请求失败**，不能据此断言网站永久不可用或推断具体网络原因。

默认 Hugging Face 模型缓存未发现 `microsoft/TRELLIS-image-large`；默认 Torch Hub 目录未发现 `facebookresearch_dinov2_main`；源码目录下常见的 `ckpts` 和 `models` 路径也不存在。其他位置是否已有完整权重没有全盘搜索，因此不能排除已有离线副本。模型 revision 与文件总大小因元数据请求失败尚未核实。首次推理还可能需要额外下载图像编码器与前景分割相关资产，应在实际加载日志中确认完整依赖。

恢复网络或找到可信的本地权重后，应记录模型仓库 revision、文件完整性与缓存位置；使用官方文档支持的本地模型目录加载方式，避免默认缓存占满系统盘。

## 六、训练数据与短训方案

### 6.1 官方数据准备

TRELLIS-500K 提供的是来源资产的元数据清单；需要根据来源获取 3D 资产并按训练目标进行预处理。官方工具链包括元数据构建、资产下载、多视角渲染、体素化、图像特征提取和潜变量编码。SLAT VAE 和图像条件生成器需要的预处理，比最简单的稀疏结构 VAE 更复杂。部分来源可能要求额外下载方式或登录，许可和可用性需逐项确认。

项目自采的单张物体照片用于**推理测试**，不能直接代替上述三维监督数据。短训应另选不少于 8 个许可明确的 3D 资产；来源、许可及资产是否能下载仍待确定。

### 6.2 建议的最小训练入口

建议先从官方[稀疏结构 VAE 配置](https://github.com/microsoft/TRELLIS/blob/193e0502b5cb3eb5997ec457d5340e95d09b158e/configs/vae/ss_vae_conv3d_16l8_fp16.json)入手。该配置使用 `SparseStructure` 数据集，数据加载器需要以下输入。

- 数据根目录需要 `metadata.csv`，其中包括 `sha256`、`voxelized` 和 `aesthetic_score` 等该配置筛选所需字段。
- 每个样本需要与 `sha256` 对应的 `voxels/<sha256>.ply`；数据加载器将点的位置转换为 64³ 占据网格。
- 官方[体素化脚本](https://github.com/microsoft/TRELLIS/blob/193e0502b5cb3eb5997ec457d5340e95d09b158e/dataset_toolkits/voxelize.py)从 `renders/<sha256>/mesh.ply` 读取几何，输出 `voxels/<sha256>.ply`。还需按工具链更新元数据并确认样本能通过筛选。
- 不应编造美学分数来通过筛选。若数据没有分数，应在复制后的实验配置中明确设置合理筛选策略并记录修改，或取得真实元数据。

该配置原本设置 `max_steps=1000000`、`i_log=500`、`i_save=10000`。50 步短训应另建配置副本，设置 `max_steps=50`、缩短 `i_log` 和 `i_save`，同时检查打印间隔、批大小与显存需求；应指定单 GPU，并在独立输出目录保存日志及检查点。配置和超参数调整须随实验结果保留。实际是否能在现有 24 GB 单卡成功运行，尚未验证。

训练成功的最低证据应包括：数据可加载、至少 50 次真实参数更新、loss 与运行日志、保存的模型/优化器检查点以及检查点重载验证。`--tryrun` 只用于配置检查，不触发训练；若真实训练失败，应如实标记未完成。该短训只验证训练流程，并不证明模型收敛、完整训练复现或论文质量复现。

## 七、当前完成状态与后续顺序

| 工作 | 当前状态 |
| --- | --- |
| PyTorch 导入、GPU 识别与张量计算 | 已完成 |
| 确认官方权重、固定 TRELLIS revision 并保存本地副本 | 已完成；8 个 safetensors 的 SHA256 均匹配下载元数据中的 LFS ETag |
| 配置 CUDA 编译器及推理、渲染扩展 | 已完成；再次编译运行 `sm_89` kernel 成功 |
| 官方图像示例的完整推理、三种表示渲染与文件导出 | 已完成；视频逐帧解码、GLB 几何与纹理重载通过 |
| 保存环境清单、脚本、校验清单和预览 | 已完成；Conda 遗留约束单独记录 |
| 严格统计耗时、峰值显存与原生表示存储 | 尚未开展；本轮没有可靠的全流程耗时和显存峰值记录 |
| 真实训练与检查点重载 | 尚未开展 |
| 自选图像实验、统一界面与系统比较 | 尚未开展 |

后续先整理独立、依赖一致的可迁移环境，再开展自选图像实验并加入计时和显存统计。训练验证需要另行准备少量三维资产及体素数据，建立稀疏结构 VAE 短训配置，完成真实参数更新与检查点重载；最后集成展示界面并开展三表示对比。当前这轮任务止于官方推理链路验证。

## 八、本轮实际修复与官方示例结果

### 8.1 PyTorch 导入修复

错误来自 `torch/lib/libtorch_cpu.so` 未解析的 `iJIT_NotifyEvent`、`iJIT_GetNewMethodID` 和 `iJIT_IsProfilingActive`。在不替换 PyTorch CUDA 构建的前提下，通过本地缓存及 `--offline --no-deps` 将 `trellis` 环境中的 `mkl` 和 `intel-openmp` 从 2025.0.0 回退到 2022.1.0；旧版 MKL 的动态符号表提供上述符号。`ittapi==1.2.2` 单独安装不能解决该问题，已卸载。共享 base 环境未改动。修复后的验证结果为：

```text
torch 2.4.0, CUDA build 11.8, cuda available=True, device_count=4
CUDA tensor test: torch.ones((2, 3), device='cuda').sum() == 6.0
```

### 8.2 模型权重来源

- 仓库：`microsoft/TRELLIS-image-large`。
- 来源：Hugging Face，通过 `HF_ENDPOINT=https://hf-mirror.com` 下载；模型文件未使用未核实的第三方权重。
- revision：`25e0d31ffbebe4b5a97464dd851910efc3002d96`。
- 本地目录：`/cold_disk/data/zyx_data/3DV/models/TRELLIS-image-large`，总大小约 3.1 GB。
- 模型目录包含 `pipeline.json`、稀疏结构/SLAT 流模型、三种 SLAT 解码器的 JSON 与 safetensors 文件。图像条件模型 DINOv2 `dinov2_vitl14_reg4_pretrain.pth` 位于 `/cold_disk/data/zyx_data/3DV/torch-cache/hub/checkpoints/`，大小约 1.13 GB。
- DINOv2 权重的官方 URL 为 `https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_reg4_pretrain.pth`。其代码由官方 Torch Hub `main` 缓存，未固定到独立核实的 Git commit。
- [来源与 SHA256 清单](../results/official-example/model-and-source-manifest.json) 保存 19 个 TRELLIS 文件、DINOv2 权重及扩展源码提交。8 个 TRELLIS safetensors 均通过下载元数据中的 LFS SHA256 校验。可在项目根目录执行 `sha256sum -c results/official-example/weights.sha256`。[权重校验文件](../results/official-example/weights.sha256)

### 8.3 CUDA 扩展和版本

`trellis` 环境安装了 CUDA 11.8 的 `nvcc 11.8.89`、头文件及本轮扩展所需的开发库，`nvcc` 已通过 `sm_89` CUDA 小程序编译和运行。开发库并非全部为同一旧版（例如 `libcurand-dev` 为 10.4.3.29），`cuda-libraries-dev` 元包声明的若干额外组件尚未齐全，因此不将其描述为完整统一的 Toolkit 安装。

已安装并成功导入：`xformers 0.0.27.post2+cu118`、`spconv-cu118 2.3.8`、`nvdiffrast 0.4.0`、`diffoctreerast 0.0.0`、`diff-gaussian-rasterization 0.0.0`、`kaolin 0.18.0` 和 `warp-lang 1.19.0`。为兼容 PyTorch 2.4，`transformers` 固定为 4.46.3，`huggingface-hub` 固定为 0.26.2。编译自定义扩展时使用 `CUDA_HOME=$CONDA_PREFIX`、GCC/G++ 11.4 和 `-I/usr/include -I/usr/include/x86_64-linux-gnu`；系统 GCC 13 会被 CUDA 11.8 拒绝。Kaolin 采用官方安装脚本指定的 Torch 2.4 / cu121 wheel，和本机 Torch cu118 并非完全匹配；本轮所用功能和官方示例实际通过，不据此保证其所有算子可用。

收尾时重新安装 GCC 15.2 的 `libgcc`、`libstdcxx`、`libgomp` 运行库，恢复环境内缺失的 `libstdc++.so.6` 和 `libgcc_s.so.1` 等文件或链接。Open3D 动态链接现指向该环境，导入及点云操作通过。xformers GPU attention 计算输出有限。[CUDA/GCC 编译核验记录](../results/official-example/environment/cuda-toolchain-check.txt)

### 8.4 官方示例

使用仓库自带 `assets/example_image/T.png`，将官方 `example.py` 的模型路径指向上述本地模型目录，设置 `SPCONV_ALGO=native`、`ATTN_BACKEND=xformers`，执行完整 25 步稀疏结构采样、25 步 SLAT 采样和三种表示渲染。运行脚本保存在[官方示例结果](../results/official-example/)，运行后在该目录生成以下产物。

| 产物 | 大小 | 说明 |
| --- | ---: | --- |
| `sample_gs.mp4` | 666,671 B | Gaussian 旋转渲染，10 s |
| `sample_rf.mp4` | 543,182 B | Radiance Field 体渲染，10 s |
| `sample_mesh.mp4` | 856,749 B | Mesh 法线旋转渲染，10 s |
| `sample.ply` | 32,520,736 B | 生成的 3D Gaussian |
| `sample.glb` | 2,510,868 B | 简化并烘焙纹理后的 GLB |

本次官方示例已成功生成 Gaussian、Radiance Field 和 Mesh 三种输出及 PLY/GLB 文件；TRELLIS 子模块工作树已恢复干净。示例使用单张输入图像，背面和不可见区域属于生成模型推断结果，不应解释为精确多视图重建。

### 8.5 产物核验与可复现材料

- 三个视频均逐帧解码通过，规格为 512×512、300 帧、30 fps、10 s。Gaussian 和 Radiance Field 保留主要木架及植被外观，Mesh 法线图可观察几何结构。[输入和三种表示各四个视角的预览](../results/official-example/preview.png)
- GLB 重载含 28,833 个三角面、29,031 个导出顶点和 1024×1024 纹理。导出顶点可能因 UV 接缝拆分，不能直接等同于日志中纹理展开前的几何顶点数。
- PLY 含 478,240 个 Gaussian，位置、颜色、尺度和旋转字段均为有限值；9 个 opacity logit 为正无穷，无 NaN。官方 `save_ply` 对饱和不透明度执行 `log(alpha/(1-alpha))`，alpha=1 会得到正无穷；sigmoid 后不透明度仍为有限的 1。保留原始 PLY，未做裁剪修改；外部查看器是否接受该数值需单独验证。
- [artifact-check.json](../results/official-example/artifact-check.json) 保存核验统计和产物 SHA256，[verify_artifacts.py](../results/official-example/verify_artifacts.py) 可重新执行核验与预览生成。
- [run_official_example.sh](../results/official-example/run_official_example.sh) 固定本机环境、模型及缓存路径，并为后续运行记录日志。Python 副本只调整官方模型加载路径和输出路径。再次运行会覆盖同名产物。
- [environment 目录](../results/official-example/environment/) 保存最终 Conda explicit 清单、环境 YAML、包列表、pip freeze、pip check 和编译核验记录。这些文件是实际环境快照，部分包含本机路径。

### 8.6 已知限制

补齐 Kaolin 声明的 `ipycanvas`、`ipyevents`、`jupyter-client<8`、`tornado` 和 `usd-core` 后，`pip check` 显示 `No broken requirements found.`。Conda 原生包审计仍记录 13 项不一致，涉及 MKL 2022 与 NumPy/相关包要求的 MKL 2025、旧 OpenMP 与 zlib、binutils/ld 版本、sysroot 内核头文件及部分 CUDA 开发元包组件。NumPy 2.2.5 / SciPy 1.15.3 的线性求解、SVD、FFT 及相关 MKL 模块导入实测通过。Numba 提示 TBB 2021.5 较旧，禁用其 TBB 线程层后本轮推理通过。[Conda 依赖审计](../results/official-example/environment/conda-dependency-audit.json)

本轮未执行模型训练；GLB 导出过程的 2,500 次纹理优化属于后处理，不是 TRELLIS 模型训练。未取得可靠的端到端耗时及显存峰值。RF 当前仅有渲染视频，没有保存其原生表示；GLB 又结合 Gaussian 外观进行了纹理烘焙，因此不能用当前三个视频或 GLB/PLY 文件大小直接完成三种原生表示的存储对比。官方示例为带 alpha 的图片，尚未覆盖普通照片的背景去除模型下载与推理流程。
