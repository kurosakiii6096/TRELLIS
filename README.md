# TRELLIS Studio

**上传物体图片，生成同一个物体的 Gaussian、Mesh 和 Radiance Field，并在浏览器中编辑和导出。**

```bash
# 已配置 TRELLIS CUDA 环境时，在仓库根目录运行
CUDA_VISIBLE_DEVICES=0 bash trellis_studio/start.sh
```

打开 `http://127.0.0.1:1796`，上传 PNG/JPEG 或选取内置示例，然后点击「开始生成三维资产」。支持同一物体的 2–4 张多视角照片。

| 表示 | 编辑与导出 |
| --- | --- |
| Gaussian | 调整点大小、透明度和局部颜色，导出 `.ply` |
| Mesh | 用笔刷选择表面并推拉、平滑或减面，导出 `.glb` 或 PBR 材质包 |
| Radiance Field | 查看空间切片、调整局部密度，导出包含原生 `.npz` 和场景参数的 `.zip` |

## 新机器配置

准备 Linux、NVIDIA GPU（官方要求至少 16 GB 显存）、CUDA 工具链和 Conda。在仓库根目录检出项目验证过的 TRELLIS 版本及其子模块。

```bash
git clone https://github.com/microsoft/TRELLIS.git TRELLIS
git -C TRELLIS checkout 193e0502b5cb3eb5997ec457d5340e95d09b158e
git -C TRELLIS submodule update --init --recursive
```

按 [TRELLIS 安装说明](https://github.com/microsoft/TRELLIS/blob/193e0502b5cb3eb5997ec457d5340e95d09b158e/README.md#-installation) 安装 CUDA 算子和 Python 依赖。激活该环境后，在项目根目录安装应用依赖并下载验证过的权重。

```bash
python -m pip install -r trellis_studio/requirements-app.txt
python -c 'from huggingface_hub import snapshot_download; snapshot_download("microsoft/TRELLIS-image-large", revision="25e0d31ffbebe4b5a97464dd851910efc3002d96", local_dir="models/TRELLIS-image-large")'
```

通过 `TRELLIS_MODEL` 可指定其他本地权重目录。权重校验和及扩展版本见 [模型与源码清单](results/official-example/model-and-source-manifest.json)。

`start.sh` 默认激活 `trellis` Conda 环境，可通过 `STUDIO_CONDA_ENV` 指定环境名。若 Conda 未加入 `PATH` 且位于自定义目录，通过 `STUDIO_CONDA_SH` 指定其 `etc/profile.d/conda.sh` 路径。

## 仓库结构

| 目录 | 内容 |
| --- | --- |
| `trellis_studio/` | FastAPI 服务、生成与导出逻辑、网页、示例数据、脚本和测试 |
| `trellis_studio/reports/` | 项目报告、演示视频及验证截图 |
| `docs/` | 项目方案与第一阶段记录 |
| `results/official-example/` | 官方示例脚本、预览、模型清单和环境记录 |

现有机器的 `TRELLIS/`、权重、缓存、生成历史和训练检查点由 `.gitignore` 排除。已有任务保存在 `trellis_studio/runs/`。

操作与复现实验见 [使用说明](trellis_studio/README.md)。现场演示流程见 [演示指南](trellis_studio/交付与演示指南.md)。
