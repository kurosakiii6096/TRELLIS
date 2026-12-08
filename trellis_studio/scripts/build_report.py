"""Build an evidence-based course report, figures and machine-readable tables."""
import csv
import html
import json
import shutil
from collections import Counter
from pathlib import Path

from trellis_studio.config import APP, DATA, RUNS
from trellis_studio.engine import write_json
import numpy as np
from PIL import Image, ImageDraw
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import markdown

OUT=APP/'reports'
KINDS=['gaussian','mesh','radiance_field']
LABELS=['Gaussian','Mesh','Radiance Field']


def stats(values):
    return dict(n=len(values),median=float(np.median(values)),p90=float(np.percentile(values,90)),
                min=float(min(values)),max=float(max(values))) if values else None


def main():
    tasks=[json.loads(p.read_text()) for p in RUNS.glob('*/task.json')]
    tasks.sort(key=lambda t:t['created_at'])
    primary={t['name']:t for t in tasks if t.get('experiment',{}).get('group')=='primary' and t['status']=='complete'}
    repeats=[t for t in tasks if t.get('experiment',{}).get('group')=='timing_repeat' and t['status']=='complete']
    seed_cases=[t for t in tasks if t.get('experiment',{}).get('group')=='seed_variation' and t['status']=='complete']
    steps_cases=[t for t in tasks if t.get('experiment',{}).get('group')=='steps_ablation' and t['status']=='complete']
    training=json.loads((APP/'training/ss_vae/verification.json').read_text())
    browser_file=OUT/'browser-verification.json'
    browser=json.loads(browser_file.read_text()) if browser_file.exists() else {}
    summary=dict(primary_inputs=len(primary),expected_primary_inputs=20,completed_tasks=sum(t['status']=='complete' for t in tasks),
                 status_counts=dict(Counter(t['status'] for t in tasks)),training=training,browser=browser,
                 warm_timing_runs=len(repeats),seed_variation_runs=len(seed_cases),steps_ablation_runs=len(steps_cases),
                 human_ratings=0,synthetic_main_dataset=True)
    ratings=OUT/'ratings.jsonl'
    if ratings.exists():summary['human_ratings']=len(ratings.read_text().splitlines())
    timed=repeats or list(primary.values())
    summary['shared_generation_seconds']=stats([t['metrics']['generation_shared_seconds'] for t in timed])
    summary['decode_seconds']={k:stats([t['metrics']['times']['decode_'+k] for t in timed]) for k in KINDS}
    summary['native_npz_mib']={k:stats([t['metrics']['statistics'][k]['compressed_npz_bytes']/2**20 for t in primary.values()]) for k in KINDS}
    summary['native_tensor_mib']={k:stats([t['metrics']['statistics'][k]['native_tensor_bytes']/2**20 for t in primary.values()]) for k in KINDS}
    export_files={'gaussian':'gaussian.ply','mesh':'mesh.glb','radiance_field':'radiance_field.npz'}
    summary['saved_asset_mib']={k:stats([t['metrics']['files'][export_files[k]]/2**20 for t in primary.values()]) for k in KINDS}
    summary['primary_attempts']=dict(Counter(t['status'] for t in tasks if t.get('experiment',{}).get('group')=='primary'))
    summary['warmups_and_cold_starts']=sum(t.get('experiment',{}).get('group') in ('warmup','timing_cold_start') for t in tasks)
    summary['render_ms']={k:stats([x*1000 for t in primary.values() for x in t['metrics']['render_benchmark'][k]['seconds']]) for k in KINDS}
    summary['peak_allocated_mib']=stats([t['metrics']['peak_allocated_mib'] for t in primary.values()])
    summary['verification']={}
    for filename in ['texture-http-verification.json','archive-verification.json','final-generation-verification.json']:
        path=OUT/filename
        if path.exists():summary['verification'][filename]=json.loads(path.read_text())
    write_json(OUT/'summary.json',summary)
    shutil.copy2(APP/'training/ss_vae/loss.png',OUT/'loss.png')
    rows=[]
    for t in tasks:
        row=dict(id=t['id'],name=t['name'],source=t['source'],status=t['status'],group=t.get('experiment',{}).get('group','interactive'),
                 repeat=t.get('experiment',{}).get('repeat',''),seed=t['options']['seed'],steps=t['options']['steps'])
        m=t.get('metrics',{})
        row.update(shared_seconds=m.get('generation_shared_seconds'),total_seconds=m.get('total_seconds'),peak_allocated_mib=m.get('peak_allocated_mib'))
        for kind in KINDS:
            row[kind+'_decode_seconds']=m.get('times',{}).get('decode_'+kind)
            row[kind+'_npz_bytes']=m.get('statistics',{}).get(kind,{}).get('compressed_npz_bytes')
            row[kind+'_native_tensor_bytes']=m.get('statistics',{}).get(kind,{}).get('native_tensor_bytes')
            row[kind+'_saved_asset_bytes']=m.get('files',{}).get(export_files[kind])
            row[kind+'_render_median_seconds']=m.get('render_benchmark',{}).get(kind,{}).get('median')
        rows.append(row)
    if rows:
        with (OUT/'experiments.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    write_json(OUT/'experiments.json',tasks)
    if primary:
        figure,axes=plt.subplots(1,3,figsize=(12,3.6))
        panels=[('Decode (ms)',[summary['decode_seconds'][k]['median']*1000 for k in KINDS]),
                ('Native compressed NPZ (MiB)',[summary['native_npz_mib'][k]['median'] for k in KINDS]),
                ('Viewing pipeline at 384 px (ms)',[summary['render_ms'][k]['median'] for k in KINDS])]
        for ax,(title,values) in zip(axes,panels):
            bars=ax.bar(LABELS,values,color=['#348c7b','#e0ad68','#7089b0'],width=.58)
            ax.set_title(title,fontsize=10);ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True);ax.tick_params(axis='x',labelsize=8)
            for bar,value in zip(bars,values):ax.text(bar.get_x()+bar.get_width()/2,bar.get_height(),f'{value:.2f}',ha='center',va='bottom',fontsize=8)
            ax.margins(y=.22)
        figure.tight_layout();figure.savefig(OUT/'representation-comparison.png',dpi=180);plt.close(figure)
        # A readable all-case contact sheet; every row uses the identical saved camera.
        items=list(primary.values());canvas=Image.new('RGB',(1024,45+len(items)*202),'#f4f6f2');draw=ImageDraw.Draw(canvas)
        for col,label in enumerate(['Input']+LABELS):draw.text((col*256+16,16),label,fill='#2c5145')
        for row,t in enumerate(items):
            for col,filename in enumerate(['input.png']+[k+'.png' for k in KINDS]):
                im=Image.open(RUNS/t['id']/filename).convert('RGBA');bg=Image.new('RGBA',im.size,'white');bg.alpha_composite(im);bg=bg.convert('RGB');bg.thumbnail((244,180));x=col*256+(256-bg.width)//2;y=45+row*202;canvas.paste(bg,(x,y))
            draw.text((12,45+row*202+182),t['name'],fill='#4f695a')
        canvas.save(OUT/'all-cases.jpg',quality=88)
    repeated_table='\n'.join(f"| {label} | {summary['decode_seconds'][k]['median']*1000:.2f} | {summary['decode_seconds'][k]['p90']*1000:.2f} | {summary['native_npz_mib'][k]['median']:.2f} | {summary['render_ms'][k]['median']:.2f} |" for k,label in zip(KINDS,LABELS)) if primary else ''
    per_case='\n'.join(f"| {t['name']} | {t['metrics']['generation_shared_seconds']:.2f} | {t['metrics']['total_seconds']:.2f} | {t['metrics']['statistics']['mesh']['faces']:,} | {t['metrics']['statistics']['gaussian']['primitives']:,} |" for t in primary.values())
    shared=summary['shared_generation_seconds'] or dict(median=0,p90=0)
    seed_table='\n'.join(f"| {t['name']} | 7 | {t['metrics']['generation_shared_seconds']:.2f} | {t['metrics']['statistics']['mesh']['faces']:,} |" for t in seed_cases)
    storage_table='\n'.join(f"| {label} | {summary['native_tensor_mib'][k]['median']:.2f} | {summary['native_npz_mib'][k]['median']:.2f} | {export_files[k]} | {summary['saved_asset_mib'][k]['median']:.2f} |" for k,label in zip(KINDS,LABELS))
    steps_table='\n'.join(f"| {t['name']} | {t['options']['steps']} | {t['metrics']['generation_shared_seconds']:.2f} | {t['metrics']['statistics']['mesh']['faces']:,} |" for t in ([primary[steps_cases[0]['name']]]+steps_cases if steps_cases else []))
    if steps_cases:
        # Keep the baseline and ablation under the same camera and display scale.
        compare=[primary[steps_cases[0]['name']],steps_cases[0]]
        canvas=Image.new('RGB',(1024,440),'white');draw=ImageDraw.Draw(canvas)
        for row,t in enumerate(compare):
            draw.text((12,row*220+6),f"{t['options']['steps']} steps | seed {t['options']['seed']}",fill='#2c5145')
            for col,f in enumerate(['input.png']+[k+'.png' for k in KINDS]):
                im=Image.open(RUNS/t['id']/f).convert('RGBA');bg=Image.new('RGBA',im.size,'white');bg.alpha_composite(im);bg=bg.convert('RGB');bg.thumbnail((245,185));canvas.paste(bg,(col*256,28+row*220))
        canvas.save(OUT/'steps-comparison.jpg',quality=92)
    report=f'''# 基于 TRELLIS / SLAT 的多表示三维资产生成、编辑与应用系统

课程期末项目 · 实际执行记录 · 2026-11-13

## 1. 项目结果

项目实现了可操作网页：上传物体图片，使用官方图像条件预训练模型生成统一 SLAT，再解码 Gaussian、Mesh、Radiance Field。网页支持相机浏览、表示专属编辑、导出、历史重开、实验 CSV 和人工评分记录。软件未修改上游 TRELLIS 算法，新增工作是共享生成流程的应用集成、原生资产序列化、编辑与受控比较。

自建合成主实验已完成 **{len(primary)}/20** 张输入，覆盖五类程序化物体。额外完成 {len(repeats)} 次预热后计时、{len(seed_cases)} 次 seed 对照及 {len(steps_cases)} 次步数对照。真实 RGB 咖啡照片用于上传与去背景集成验证，不混入合成主实验统计。官方 SS VAE 已完成 50 次真实更新、保存和重载。人工评价记录数为 {summary['human_ratings']}，未将机器生成的描述充当观察者评分。

![网页界面](web-generated.png)

## 2. 问题、输入输出与算法作用

应用需求是从一张图片快速获得可查看、可保存的三维资产，并选择适合下游用途的表示。单图缺少背面信息，因此目标是条件生成，并不保证物理精确重建。

流程为：**物体图像 → 前景处理 → DINOv2 图像条件 → 稀疏结构生成 → SLAT 生成 → 三个格式解码器 → 对应渲染、编辑、导出**。

![算法与应用流程](algorithm-flow.svg)

稀疏结构表示有效三维位置；SLAT 在这些位置上附加局部特征。两阶段 Rectified Flow 从随机噪声按图像条件采样。三个解码器共享同一次 SLAT，不为每种表示重新采样物体。图像预处理的输出是条件图像，它本身不是 SLAT。

| 环节 | 输入 | 输出 | 应用作用 |
| --- | --- | --- | --- |
| 图像条件 | 单张 RGB/RGBA 物体图 | DINOv2 特征 | 指导生成外观和形状 |
| 稀疏结构流 | 条件、噪声 | 活跃体素坐标 | 确定物体占据区域 |
| SLAT 流 | 坐标、条件、噪声 | 稀疏位置与局部潜变量 | 共享的生成结果 |
| 格式解码 | 同一个 SLAT | Gaussian / Mesh / RF | 适配不同渲染和使用方式 |
| 应用层 | 原生表示、相机、编辑参数 | 预览、资产、指标 | 浏览、修改、导出与比较 |

## 3. 实现与编辑语义

后端使用 FastAPI 和单线程 GPU 队列，静态网页使用原生 HTML/CSS/JavaScript，GLB 自由查看使用本地 Three.js。相比叠加大型前端框架，该实现减少了构建依赖，也保留清楚的修改入口。DINOv2 直接从本机官方 Torch Hub 缓存加载。RGBA 图片使用 alpha，RGB 使用本地 U2Netp CPU 前景分割；也可保留整张图片。

任务目录独立，保存输入、预处理图、SLAT、三种原生 NPZ、PLY/GLB、预览和参数/指标。网页打开历史时从磁盘重载表示，编辑始终基于原始资产，导出另存新文件。NPZ 不使用 Python pickle，包含版本及构造元数据。

| 表示 | 专属操作 | 保存与重载 |
| --- | --- | --- |
| Gaussian | 不透明度、按高度裁剪；共同旋转/缩放 | PLY 写入变换和属性，原生 NPZ 可恢复隐藏参数 |
| Mesh | 三角面简化、按高度删除三角面、线框；共同旋转/缩放 | GLB，默认解码器顶点色；可选使用 Gaussian 外观烘焙纹理 |
| Radiance Field | 按高度删除叶节点、密度系数倍率；共同旋转/缩放 | NPZ 保存叶坐标、depth、trivec、density、特征及元数据；ZIP 携带旋转/缩放场景参数 |

曝光属于显示参数，不烘焙进导出的模型。高度裁剪不会自动封闭切面。RF 旋转/缩放由项目渲染器解释，不宣称任意第三方软件可打开此格式。Gaussian PLY 的饱和 opacity logit 做有限数值保护，避免官方导出出现正无穷。RF 官方光线步进即使关闭 jitter 仍有随机深度偏移，网页版本在保留生成 RNG 状态的前提下固定渲染随机数，以便核验重载一致性。

## 4. 数据与实验设置

自建 20 张输入为五类（chair、table、lamp、vehicle、robot）各四个实例，由 `prepare_dataset.py` 组合几何、赋色并用 nvdiffrast 渲染，均明确标注合成数据和 CC0。它们没有使用官方示例图作为主测试输入，也没有假装来自真实采集。原始三维资产和 64³ 表面占据体素同时保留，可用于独立的训练链路验证。部分实例只改变颜色或局部结构，数据多样性有限。

主实验参数：seed=1，两阶段各 25 步，CFG=5，统一 alpha 预处理。各表示预览采用 yaw=30°、pitch=15°、r=2.2、FOV=40°；三种表示的解码阶段分别计时，结构和 SLAT 生成作为共享时间单独报告。

生成计时在 CUDA 同步前后使用单调时钟。每类选一个代表样本，在模型已经运行主实验后再重复三次，统计共享阶段和解码的中位数/P90。主实验每个表示的查看流程先预热一次再测三次，分辨率为 384²、SSAA=1。测量包括编辑处理、renderer 创建、GPU 渲染、CPU 回传及 PNG 编码，不等同于纯 CUDA kernel 时间或浏览器 FPS。不同表示采用不同 renderer，实测速度不能直接视为表示本身的理论优劣。

断点续跑会重新加载模型。补跑进程中的首个未预热样例单列为 `timing_cold_start`；后续恢复脚本会先完整生成一个 `warmup` 任务。二者均保留，但不纳入预热重复计时表。主输入脚本的全部尝试状态为 {json.dumps(summary['primary_attempts'],ensure_ascii=False)}；开发错误及中断不会从原始表删除，20/20 指最终完成的唯一输入数，并非所有开发尝试零失败。

## 5. 实测结果

预热后记录的共享生成时间中位数为 **{shared['median']:.2f} s**，P90 为 **{shared['p90']:.2f} s**。共享阶段包含前景处理、图像条件、稀疏结构和 SLAT。首次模型加载、文件压缩、GLB 简化和可选纹理优化均分别记录，不归入共享采样成本。

| 表示 | 解码中位数 ms | 解码 P90 ms | 主实验原生 NPZ 中位数 MiB | 查看流程中位数 ms |
| --- | ---: | ---: | ---: | ---: |
{repeated_table}

![表示比较图](representation-comparison.png)

NPZ 使用各自的原生属性，虽然都经过相同容器压缩，字段内容仍然不同。Gaussian 的 PLY、Mesh 的 GLB、RF 的系数格式不能直接视为同一信息的等价编码。报告同时保留原生张量字节数和文件组成。默认 GLB 为经过简化的顶点色几何，额外的纹理 GLB 结合 Gaussian 外观，不能当作裸网格大小。

| 表示 | 原生张量中位数 MiB | 无损 NPZ 中位数 MiB | 已保存资产 | 资产中位数 MiB |
| --- | ---: | ---: | --- | ---: |
{storage_table}

此处 Mesh GLB 保留约 20% 三角面、包含顶点色、未烘焙纹理；RF 直接统计无损可重载系数 NPZ，网页按需加场景元数据封装 ZIP。纹理 GLB 的 1024×1024 外观烘焙已另行实际验证，见 `texture-verification.json`，不与默认 GLB 存储列混用。

| 输入 | 共享生成 s | 总处理 s（含加载/导出/预览） | 原始 Mesh 三角面 | Gaussian 数量 |
| --- | ---: | ---: | ---: | ---: |
{per_case}

所有案例的并排图见下图，每行从左到右为输入、Gaussian、Mesh 法线和 RF。它们提供可复查的视觉证据，不将法线色误当成 Mesh 纹理质量。

![全部自选案例](all-cases.jpg)

### 代表案例的实际观察

椅子 `chair_01` 的靠背横杆和四腿在三个解码中均可辨认，轮廓边缘和细杆表面仍有平滑或小幅变形。机器人 `robot_01` 保留头、躯干、双脚和天线，但手端被补成近似圆球，与输入的硬边几何不同。车辆 `vehicle_01` 保留车厢、车轮与窗户，轮胎和轮毂更圆滑；这些现象不能用“管线运行成功”掩盖为精确几何复原。

真实咖啡照片可生成杯、碟和勺的组合，不过背景分割将多个主体保留为一个资产，杯碟接触与勺子附近出现不规则表面。Gaussian 与 RF 的外观接近，Mesh 法线图更容易看出这些几何起伏；其彩色法线不是原图纹理。下图是工程实现者的定性观察，未当作多观察者评分或客观质量指标。

![代表性输出与质量边界](representative-review.jpg)

### 参数对照

seed=7 的对照保留相同输入与采样步数，输出不同几何属于条件生成随机性；不能把这种波动全部归因于表示。各对照文件与预览均随实验表保存。

| 输入 | seed | 共享生成 s | Mesh 三角面 |
| --- | ---: | ---: | ---: |
{seed_table}

12 步对照作为独立参数实验保存，不与 25 步主结果混合；采样步数减少通常缩短采样时间，视觉质量是否降低应结合对应图像观察，不仅根据速度下结论。

| 输入 | 两阶段各自步数 | 共享生成 s | Mesh 三角面 |
| --- | ---: | ---: | ---: |
{steps_table}

![25 步与 12 步对照：输入、Gaussian、Mesh 法线、RF](steps-comparison.jpg)

## 6. 训练验证

训练模块为官方 `SparseStructureVaeTrainer`，结构沿用官方 SS VAE 配置，初始化官方 encoder/decoder 权重。20 个三维样本全部通过官方 `SparseStructure.get_instance` 读取，输入形状为 1×64×64×64。自建数据未获得美学评分，以 0 作未评分标记，配置阈值显式设为 0；没有编造分数。

训练使用单 RTX 4090，batch=1、float32、AdamW(lr=1e-4)，Dice + 0.001 KL，50 步。与官方默认配置的调整还包括数据线程=0、快照样本减少、每步日志和第 50 步保存。子类仅限制数据线程与快照数量，损失、更新、EMA 和检查点格式使用官方实现。

实际优化器调用 **{training['actual_optimizer_calls']}** 次，重载后优化器 step 为 **{training['checkpoint_optimizer_step']}**。encoder 第一参数最大变化为 {training['parameter_max_abs_delta']['encoder']:.8f}，decoder 为 {training['parameter_max_abs_delta']['decoder']:.8f}；模型检查点重载前后参数逐元素一致。此次训练与快照总耗时 {training['elapsed_seconds']:.2f} s。loss 首步 {training['first_loss']:.8f}，末步 {training['last_loss']:.8f}，没有据此宣称 loss 单调下降或训练已经收敛。

![真实训练 loss](loss.png)

这是小规模微调/链路验证，证明真实读取数据、前向、反向、参数更新、保存和重载均可运行，不是 50 万资产的完整预训练复现。三表示生成应用仍使用官方公开权重。纹理 GLB 的 2,500 次优化属于后处理，也未计为模型训练。

## 7. 应用适配性与限制

| 需求 | Gaussian | Mesh | Radiance Field |
| --- | --- | --- | --- |
| 带外观的新视角查看 | 支持，对应 splat renderer | 支持顶点色或纹理，法线预览便于看形状 | 支持体渲染 |
| 显式表面和几何编辑 | 不直接提供表面拓扑 | 直接提供三角面，便于简化和软件导入 | 不直接提供表面拓扑 |
| 通用资产软件导入 | 需要 Gaussian 专用支持 | GLB 通用程度较高 | 当前依赖项目重载器 |
| 本系统可控参数 | 不透明度、裁剪、变换 | 简化、裁剪、变换、纹理烘焙 | 系数倍率、裁剪、场景变换 |

单图看不见的部分是模型补全；薄杆、细缝、遮挡和照片背景都可能导致错误。合成输入主体明确、背景简单，因此 20 例成功不意味着在任意照片上可靠。真实照片案例说明 RGB 分支可运行，其分割与生成质量仍需人工检查。

本次实际遇到并修复的问题包括：原 PyTorch/MKL 符号错误、CUDA/GCC 组合兼容、PLY mmap 在原路径截断重写时导致 Bad address、从 pretrained 构造的 pipeline 缺省 rembg_session 属性、RF 随机采样影响重载像素一致性，以及 Conda 激活时 nounset/既有 HOST 变量干扰启动。失败开发记录保留，未悄悄替换成功率分母；主实验按 20 个唯一输入及固定配置统计，开发中断和重试在完整 experiments.json 中单独可查。

当前环境仍有记录在案的 Conda 原生包约束不一致；完整推理和训练验证均已通过，但迁移时应建立依赖一致的新环境。人工评分、真实照片大规模评测和有真值的几何指标尚不作为本报告结论；网页已提供后续采集入口。

## 8. 验收与演示

| 项目要求 | 已提供的证据 |
| --- | --- |
| 算法复现与理解 | 官方版本、权重 revision、共享采样/三解码、官方示例和本报告 |
| 真实训练与推理 | 50 次更新、loss、检查点及重载；自建输入和真实 RGB 案例 |
| 自选任务应用 | 20 张合成物体输入、三种原生资产、统一生成/编辑网页 |
| 参数和输出调整 | seed/步数对照、表示专属编辑、PLY/GLB/RF ZIP |
| 可现场展示 | 上传→生成→切换→调整→导出，历史结果作为备用演示 |
| 实验分析 | 原始 CSV/JSON、并排图、计时/存储图、适配矩阵和限制 |

原生张量保存/重载、相同相机渲染、真实裁剪、变换、PLY 有限数值、RF 编辑导出及接口共 **11 项测试通过**（`tests.log`）。真实浏览器已验证 RGB 上传、前景处理、三种编辑下载、Mesh WebGL/线框和手机宽度布局，无 JavaScript 错误（`browser-verification.json`）；纹理 GLB 又经网页单独烘焙下载并重载为 1024×1024 纹理（`texture-http-verification.json`）。

所有已完成任务的资产 ZIP 已核验 CRC、完整任务状态和指标一致性（`archive-verification.json`，及最终新生成样例 `final-generation-verification.json`）。网页在下载包就绪后才将任务置为完成；包中的任务记录同样为完成态，避免将打包时的中间状态交付给使用者。

建议 3–5 分钟演示：先打开一个历史资产切换三表示；上传一张新图并解释共享 SLAT；修改 Gaussian 不透明度、Mesh 简化和 RF 高度裁剪；导出一个文件；最后展示实验表、训练 loss 和已知限制。若现场生成等待，使用历史记录演示交互，同时显示新任务进度。

## 9. 可复现性与参考

- 上游代码：Microsoft TRELLIS，commit `193e0502b5cb3eb5997ec457d5340e95d09b158e`。
- 模型：`microsoft/TRELLIS-image-large`，revision `25e0d31ffbebe4b5a97464dd851910efc3002d96`，权重 SHA256 另存。
- Python 3.10、PyTorch 2.4.0、CUDA build 11.8、xformers 0.0.27.post2+cu118，RTX 4090 24 GB。
- 论文：Xiang et al., *Structured 3D Latents for Scalable and Versatile 3D Generation*, arXiv:2412.01506v3。
- 上游代码和数据说明：<https://github.com/microsoft/TRELLIS>。
- 应用操作和修改入口：`trellis_studio/README.md`；实际原始数据：`reports/experiments.csv`、`runs/*/metrics.json`；训练证据：`training/ss_vae/verification.json`、`loss.csv`、`ckpts/`。
'''
    (OUT/'项目报告.md').write_text(report,encoding='utf-8')
    body=markdown.markdown(report,extensions=['tables','fenced_code'])
    style='''body{font:15px/1.9 system-ui,"Noto Sans CJK SC",sans-serif;color:#263a30;background:#f7f8f3;margin:0}article{max-width:1050px;margin:40px auto;padding:55px;background:white;border:1px solid #dfe8da;border-radius:14px}h1{font-size:29px;line-height:1.5}h2{margin-top:45px;color:#247566}h3{margin-top:30px}img{max-width:100%;border-radius:8px}table{border-collapse:collapse;width:100%;font-size:12px;margin:25px 0}td,th{border:1px solid #e0e8dd;padding:9px;text-align:left}th{background:#eef5e9}code{font-size:12px;background:#f0f3ec;padding:2px 4px;word-break:break-word}a{color:#247566}pre{overflow:auto} @media print{body{background:white}article{border:0;margin:0;padding:0}h2{break-after:avoid}table,img{break-inside:avoid}img[src="all-cases.jpg"]{max-height:none}a{text-decoration:none}}'''
    (OUT/'project-report.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>TRELLIS 期末项目报告</title><style>'+style+'</style><article>'+body+'</article></html>',encoding='utf-8')
    print('Report updated:',len(primary),'main inputs,',len(repeats),'warm repeats,',len(seed_cases),'seed comparisons')


if __name__=='__main__':main()
