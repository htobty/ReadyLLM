"""智能调优 API

启动两阶段调优压测任务（后台执行，返回 job_id），轮询查询进度与结果。
"""

from fastapi import APIRouter
from pydantic import BaseModel
from typing import Optional, Dict

from ..services import tuner, tune_history
from ..services.i18n import L

router = APIRouter()


class TuneRequest(BaseModel):
    target_id: str
    model: str
    ctx_size: int = 8192                 # 用户固定的上下文长度（约束，不被优化）
    goal: str = "latency"                # latency | throughput | prefill
    baseline_cfg: Optional[Dict] = None  # 用户当前参数，作为基线先测对比
    model_size_gb: float = 0.0           # 模型权重 GB，0 则后端自动探测
    # 试启动预检：默认关。关闭时校准值只作参考、不拦截（实测校准值不稳，
    # 拦错的代价比放过更高）；开启后每组候选先真启动一次，起得来才参赛。
    vram_precheck: bool = False
    # 本次调优指定的 GPU 设备（如 Vulkan1 / CUDA0 / ROCm0）；None 则沿用目标机配置
    gpu_device: Optional[str] = None


@router.post("/start")
def start(req: TuneRequest):
    """启动两阶段调优任务"""
    return tuner.start_tune(
        req.target_id, req.model, req.ctx_size, req.goal,
        req.baseline_cfg, req.model_size_gb, req.vram_precheck,
        req.gpu_device,
    )


@router.get("/status/{job_id}")
def status(job_id: str):
    """查询调优进度与结果"""
    job = tuner.get_job(job_id)
    if not job:
        return {"status": "not_found", "logs": [], "results": []}
    return job


@router.get("/active")
def active(target_id: str):
    """返回该目标机正在运行的调优任务，供前端刷新后恢复轮询"""
    return {"jobs": tuner.list_active_jobs(target_id)}


@router.get("/options")
def options():
    """返回可选的优化目标与基线参数取值范围，供前端渲染"""
    return {
        "goals": [{"value": k, "label": tuner.goal_label(k)} for k in tuner.GOAL_KEYS],
        "spec_options": tuner.SPEC_OPTIONS,
        "cache_options": tuner.CACHE_OPTIONS,
        "ngl_options": tuner.NGL_OPTIONS,
    }



class SaveTuneRequest(BaseModel):
    target_id: str
    model: str
    ctx_size: int                        # 固定上下文长度，随参数一并保存
    params: Dict[str, str]               # 最优参数（扁平字典，不含 ctx-size）
    score: float = 0.0


@router.post("/save")
def save(req: SaveTuneRequest):
    """把某次调优的最优参数（含固定 ctx_size）保存到该模型，
    作为部署页 default-args 的回填来源。用户在结果界面点「保存并应用」时调用。"""
    if not req.params:
        return {"ok": False, "message": L("tune.save.empty")}
    tune_history.save_latest(
        req.target_id, req.model, req.ctx_size, req.params,
        source="tuner", score=req.score,
    )
    return {"ok": True, "message": L("tune.save.ok", model=req.model, ctx=req.ctx_size)}
