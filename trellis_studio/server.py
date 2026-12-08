"""HTTP API and local, self-hosted UI; a single worker serializes GPU access."""
import asyncio
import csv
import io
import json
import os
import re
import threading
import traceback
import uuid
from typing import List
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import ValidationError

from .config import APP, DATA, RUNS
from .engine import Engine, now, write_json
from .schemas import GenerateOptions, ViewOptions, ExportOptions, Rating

app = FastAPI(title="TRELLIS Studio", version="1.0.0")
engine = Engine()
worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="trellis-gpu")
operations = {}
state_lock = threading.Lock()


def run_folder(run_id):
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", run_id):
        raise HTTPException(400, "任务编号无效")
    folder = RUNS / run_id
    if not (folder / "task.json").is_file():
        raise HTTPException(404, "任务不存在")
    return folder


def read_task(run_id):
    return json.loads((run_folder(run_id) / "task.json").read_text())


def update_task(run_id, status, message, progress, **extra):
    with state_lock:
        task = read_task(run_id)
        task.update(status=status, message=message, progress=progress, updated_at=now(), **extra)
        write_json(RUNS / run_id / "task.json",task)


def generate_work(run_id, options):
    try:
        engine.generate(run_id,options,lambda *a,**kw:update_task(run_id,*a,**kw))
    except Exception as exc:
        traceback.print_exc()
        (RUNS / run_id / "error.log").write_text(traceback.format_exc())
        update_task(run_id,"failed",str(exc),0)
        engine.cache = None; engine.cache_id = None
        import torch
        torch.cuda.empty_cache()


def create_task(image, options, name, source="upload", views=None):
    run_id = uuid.uuid4().hex[:16]
    folder = RUNS / run_id; folder.mkdir()
    image.save(folder / "input.png")
    task = dict(id=run_id, name=name[:100], source=source, status="queued",message="任务已排队",progress=0,
                created_at=now(),updated_at=now(), options=options.model_dump())
    if views and len(views) > 1:
        view_folder = folder / "views"
        view_folder.mkdir()
        records = []
        for index, (role, view_image, filename) in enumerate(views):
            relative = f"views/{index + 1:02d}_{role}.png"
            view_image.save(folder / relative)
            records.append(dict(role=role, file=relative, name=Path(filename).stem[:100]))
        task["views"] = records
    write_json(folder / "task.json",task)
    worker.submit(generate_work,run_id,options)
    return task


def decode_uploaded_image(content, filename):
    try:
        im=Image.open(io.BytesIO(content)); im.load()
        if im.width*im.height > 25_000_000:
            raise HTTPException(400,"请使用不超过 2500 万像素的图片")
        im=ImageOps.exif_transpose(im).convert("RGBA")
        if im.getchannel("A").getextrema()[1] == 0:
            raise HTTPException(400,"图片完全透明，请上传包含可见物体的图片")
        im.thumbnail((2048,2048))
        return im
    except (UnidentifiedImageError,OSError) as exc:
        raise HTTPException(400,"图片无法读取，请上传 PNG、JPEG 或 WebP") from exc


@app.on_event("startup")
def recover_interrupted():
    for p in RUNS.glob("*/task.json"):
        task=json.loads(p.read_text())
        if task["status"] in ("running","queued") and "experiment" not in task:
            task.update(status="interrupted",message="上次服务关闭时任务未完成，请重新提交",progress=0)
            write_json(p,task)


@app.get("/")
def index():
    return FileResponse(APP / "static/index.html")


@app.get("/api/health")
def health():
    return dict(ok=True,model_loaded=engine.pipeline is not None,loading=engine.loading,
                queued=sum(read_task(p.parent.name)["status"]=="queued" for p in RUNS.glob("*/task.json")))


@app.get("/api/examples")
def examples():
    manifest=DATA / "procedural/manifest.json"
    items=json.loads(manifest.read_text()) if manifest.exists() else []
    return [dict(id=r["id"],category=r["category"],url="/data/"+r["image"],synthetic=True) for r in items]


@app.post("/api/generate")
async def generate(image: UploadFile=File(...),options: str=Form("{}")):
    try:
        parsed=GenerateOptions.model_validate_json(options)
    except ValidationError as exc:
        raise HTTPException(422,str(exc))
    content=await image.read(20*1024*1024+1)
    if len(content)>20*1024*1024:
        raise HTTPException(413,"图片不能超过 20 MB")
    im=decode_uploaded_image(content,image.filename or "object.png")
    return create_task(im,parsed,Path(image.filename or "物体图片").stem)


@app.post("/api/generate-multi")
async def generate_multi(images: List[UploadFile]=File(...), options: str=Form("{}"), view_roles: str=Form("[]")):
    try:
        parsed=GenerateOptions.model_validate_json(options)
        roles=json.loads(view_roles)
    except (ValidationError, json.JSONDecodeError) as exc:
        raise HTTPException(422,str(exc))
    if not 2 <= len(images) <= 4:
        raise HTTPException(422,"多视图需要上传 2 到 4 张同一物体的照片")
    if len(roles) != len(images):
        raise HTTPException(422,"请为每张图片指定视角")
    allowed={"正面","左侧","右侧","背面","斜侧","其他"}
    if any(role not in allowed for role in roles):
        raise HTTPException(422,"视角标签无效")
    if len(set(roles)) != len(roles):
        raise HTTPException(422,"每张图片的视角标签不能重复")
    decoded=[]
    total_bytes=0
    for image, role in zip(images,roles):
        content=await image.read(20*1024*1024+1)
        total_bytes += len(content)
        if len(content)>20*1024*1024:
            raise HTTPException(413,"每张图片不能超过 20 MB")
        if total_bytes>60*1024*1024:
            raise HTTPException(413,"多视图图片总计不能超过 60 MB")
        decoded.append((role,decode_uploaded_image(content,image.filename or "view.png"),image.filename or "view.png"))
    return create_task(decoded[0][1],parsed,Path(images[0].filename or "多视图物体").stem,views=decoded)


@app.post("/api/examples/{example_id}/generate")
def generate_example(example_id:str, options:GenerateOptions):
    manifest=json.loads((DATA / "procedural/manifest.json").read_text())
    item=next((r for r in manifest if r["id"]==example_id),None)
    if item is None:raise HTTPException(404,"示例不存在")
    return create_task(Image.open(DATA/item["image"]),options,example_id,"procedural")


@app.get("/api/tasks")
def list_tasks():
    items=[json.loads(p.read_text()) for p in RUNS.glob("*/task.json")]
    return sorted(items,key=lambda t:t["created_at"],reverse=True)


@app.get("/api/tasks/{run_id}")
def task(run_id:str):
    record=read_task(run_id)
    record.setdefault("views",[])
    return record


@app.post("/api/tasks/{run_id}/view")
async def render(run_id:str,view:ViewOptions):
    task=read_task(run_id)
    if task["status"]!="complete":raise HTTPException(409,"请等待生成完成")
    try:
        png,stats=await asyncio.get_running_loop().run_in_executor(worker,partial(engine.render,run_id,view,include_stats=True))
        return Response(png,media_type="image/png",headers={"Cache-Control":"no-store", "X-Asset-Stats":json.dumps(stats), "Server-Timing":"render;dur={}".format(stats.get("render_ms",0))})
    except ValueError as exc:raise HTTPException(400,str(exc))


@app.post("/api/tasks/{run_id}/export")
def export(run_id:str,options:ExportOptions):
    if read_task(run_id)["status"]!="complete":raise HTTPException(409,"请等待生成完成")
    op_id=uuid.uuid4().hex[:16]
    operations[op_id]=dict(id=op_id,status="queued",message="导出已排队")
    def work():
        try:
            operations[op_id].update(status="running",message="正在生成可下载文件")
            file=engine.export(run_id,options)
            operations[op_id].update(status="complete",url="/runs/"+file,message="导出完成")
        except Exception as exc:
            traceback.print_exc();operations[op_id].update(status="failed",message=str(exc))
    worker.submit(work)
    return operations[op_id]


@app.get("/api/operations/{op_id}")
def operation(op_id:str):
    if op_id not in operations:raise HTTPException(404,"导出任务不存在")
    return operations[op_id]


@app.post("/api/tasks/{run_id}/rating")
def rating(run_id:str,rating:Rating):
    run_folder(run_id)
    row=dict(run_id=run_id,timestamp=now(),**rating.model_dump())
    with state_lock:
        with (APP / "reports/ratings.jsonl").open("a") as f:f.write(json.dumps(row,ensure_ascii=False)+"\n")
    return {"ok":True}


@app.get("/api/metrics.csv")
def metrics_csv():
    stream=io.StringIO();columns=["id","name","source","status","shared_seconds","gaussian_decode","mesh_decode","rf_decode","peak_mib","gs_npz_bytes","mesh_npz_bytes","rf_npz_bytes"]
    writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader()
    for t in list_tasks():
        m=t.get("metrics",{});times=m.get("times",{});stats=m.get("statistics",{})
        writer.writerow(dict(id=t["id"],name=t["name"],source=t["source"],status=t["status"],
            shared_seconds=m.get("generation_shared_seconds"),gaussian_decode=times.get("decode_gaussian"),
            mesh_decode=times.get("decode_mesh"),rf_decode=times.get("decode_radiance_field"),peak_mib=m.get("peak_allocated_mib"),
            gs_npz_bytes=stats.get("gaussian",{}).get("compressed_npz_bytes"),mesh_npz_bytes=stats.get("mesh",{}).get("compressed_npz_bytes"),rf_npz_bytes=stats.get("radiance_field",{}).get("compressed_npz_bytes")))
    return Response("\ufeff"+stream.getvalue(),media_type="text/csv",headers={"Content-Disposition":"attachment; filename=experiments.csv"})


@app.get("/api/project")
def project():
    report=APP/"reports/summary.json"
    return json.loads(report.read_text()) if report.exists() else {"message":"实验记录将随任务自动保存"}


app.mount("/static",StaticFiles(directory=APP/"static"),name="static")
app.mount("/runs",StaticFiles(directory=RUNS),name="runs")
app.mount("/data",StaticFiles(directory=DATA),name="data")
app.mount("/reports",StaticFiles(directory=APP/"reports"),name="reports")
