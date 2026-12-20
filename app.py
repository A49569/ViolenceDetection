import json
import shutil
import subprocess
import sys
import threading
import uuid
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.models.components.anomaly_clip import AnomalyCLIP
from src.models.components.clip import clip

CFG = json.loads((ROOT / "model_config.json").read_text(encoding="utf-8"))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TOKENS = CFG["num_segments"] * CFG["seg_length"]
FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()

JOBS_DIR = ROOT / "web_jobs"
JOBS_DIR.mkdir(exist_ok=True)
STATIC_DIR = ROOT / "static"
STATIC_DIR.mkdir(exist_ok=True)

# Load CLIP + Ensemble once at startup
clip_model, clip_preprocess = clip.load(CFG["arch"], device=DEVICE, jit=False)
clip_model = clip_model.float().eval()

MODEL_CONFIG = dict(
    arch=CFG["arch"],
    labels_file=str(ROOT / "weights" / "anomalyclip_labels.csv"),
    shared_context=False,
    ctx_init="",
    n_ctx=CFG["n_ctx"],
    emb_size=CFG["emb_size"],
    depth=CFG["depth"],
    heads=CFG["heads"],
    dim_heads=None,
    num_segments=CFG["num_segments"],
    seg_length=CFG["seg_length"],
    concat_features=True,
    normal_id=1,
    stride=1,
    load_from_features=True,
    select_idx_dropout_topk=0.1,
    select_idx_dropout_bottomk=0.1,
    ncrops=1,
    num_topk=1,
    num_bottomk=1,
)


def load_ensemble():
    models = []
    for name in CFG["ckpts"]:
        ck = torch.load(ROOT / "weights" / name, map_location=DEVICE, weights_only=True)
        m = AnomalyCLIP(**MODEL_CONFIG).to(DEVICE).float()
        m.tokenized_prompts = m.tokenized_prompts.to(DEVICE)
        m.load_state_dict(ck["state"], strict=False)
        m.eval()
        models.append((m, ck["centroid"].to(DEVICE)))
    return models


ENSEMBLE = load_ensemble()
JOBS = {}
JOBS_LOCK = threading.Lock()


def set_job(job_id, **kwargs):
    with JOBS_LOCK:
        JOBS[job_id].update(kwargs)


def frame_to_pil(frame_bgr, use_crop=True):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    if use_crop and CFG.get("crop_box"):
        t_, b_, l_, r_ = CFG["crop_box"]
        h_, w_ = rgb.shape[:2]
        rgb = rgb[int(h_ * t_):int(h_ * b_), int(w_ * l_):int(w_ * r_)]
    img = Image.fromarray(np.ascontiguousarray(rgb))
    if CFG["preproc"] == "pad":
        w, h = img.size
        s = max(w, h)
        c = Image.new("RGB", (s, s), (0, 0, 0))
        c.paste(img, ((s - w) // 2, (s - h) // 2))
        img = c
    return img


def smooth_scores(s, win):
    s = np.asarray(s, float)
    if len(s) <= 1:
        return s
    w = min(win, len(s))
    pl = w // 2
    pr = w - 1 - pl
    return np.convolve(np.pad(s, (pl, pr), mode="edge"), np.ones(w) / w, mode="valid")


def events_from_scores(times, scores, duration, threshold, min_seconds=0.5, merge_gap=0.5):
    times = np.asarray(times)
    scores = np.asarray(scores)
    if len(times) == 0:
        return []
    ends = np.r_[times[1:], duration]
    intervals = []
    start = None
    for i, pos in enumerate(scores >= threshold):
        if pos and start is None:
            start = i
        if start is not None and (not pos or i == len(scores) - 1):
            last = i if pos else i - 1
            intervals.append([float(times[start]), float(ends[last])])
            start = None
    merged = []
    for a, b in intervals:
        if merged and a - merged[-1][1] <= merge_gap + 1e-9:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return [
        {
            "start_seconds": round(a, 2),
            "end_seconds": round(b, 2),
            "duration_seconds": round(b - a, 2),
        }
        for a, b in merged
        if b - a + 1e-9 >= min_seconds
    ]


@torch.inference_mode()
def process_video_job(job_id: str, input_path: Path, thr: float, use_crop: bool):
    job_dir = input_path.parent
    raw_out = job_dir / "annotated_raw.mp4"
    final_out = job_dir / "demo_output.mp4"

    try:
        set_job(job_id, status="running", progress=2, stage="Đang đọc thông tin video...")
        cap = cv2.VideoCapture(str(input_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or fps <= 0 or nframes < 8:
            cap.release()
            raise ValueError("Không đọc được video hoặc video quá ngắn (< 8 khung hình).")

        duration = nframes / fps
        targets = np.unique(
            np.clip(
                np.round(np.arange(0, duration, 1.0 / CFG["feature_fps"]) * fps),
                0,
                nframes - 1,
            ).astype(int)
        )

        # Stage 1: Decode & extract CLIP features (2% -> 35%)
        items, times = [], []
        cur, fid = 0, 0
        while cur < len(targets) and cap.grab():
            if fid == targets[cur]:
                ok, fr = cap.retrieve()
                if not ok:
                    break
                items.append(clip_preprocess(frame_to_pil(fr, use_crop=use_crop)))
                times.append(fid / fps)
                cur += 1
                if cur % 12 == 0 or cur == len(targets):
                    pct = 2 + int(18 * (cur / max(len(targets), 1)))
                    set_job(
                        job_id,
                        progress=pct,
                        stage=f"Đang trích xuất khung hình ({cur}/{len(targets)} mẫu)...",
                    )
            fid += 1
        cap.release()

        if len(items) < 2:
            raise ValueError("Không đủ khung hình hợp lệ để phân tích.")

        feats_list = []
        batch_sz = 32
        total_batches = max(1, (len(items) + batch_sz - 1) // batch_sz)
        for bi, i in enumerate(range(0, len(items), batch_sz)):
            x = torch.stack(items[i:i + batch_sz]).to(DEVICE)
            feats_list.append(clip_model.encode_image(x).float().cpu().numpy())
            pct = 20 + int(15 * ((bi + 1) / total_batches))
            set_job(
                job_id,
                progress=pct,
                stage=f"Đang mã hóa đặc trưng CLIP ({bi + 1}/{total_batches} batch)...",
            )

        feats = np.concatenate(feats_list, axis=0)
        times_arr = np.asarray(times, dtype=np.float64)
        n = len(feats)

        # Stage 2: AnomalyCLIP Ensemble + TTA inference (35% -> 65%)
        tot = np.zeros(n)
        n_models = len(ENSEMBLE)
        for mi, (model, cent) in enumerate(ENSEMBLE):
            acc = np.zeros(n)
            offsets = CFG["tta_offsets"]
            k = 0
            for o in offsets:
                if o > 0 and n - o < 2 * CFG["seg_length"]:
                    continue
                sub = feats[o:]
                m = len(sub)
                if m < TOKENS:
                    ids = np.linspace(0, m - 1, TOKENS).round().astype(int)
                    x = torch.from_numpy(sub[ids]).float().unsqueeze(0).unsqueeze(0).to(DEVICE)
                    _, sc = model(x, torch.tensor([1], device=DEVICE), cent, segment_size=1, test_mode=True)
                    sc = sc.cpu().numpy().reshape(-1)[:TOKENS]
                    s = np.bincount(ids, weights=sc, minlength=m) / np.bincount(ids, minlength=m)
                else:
                    starts = list(range(0, m - TOKENS + 1, TOKENS // 2))
                    if starts[-1] != m - TOKENS:
                        starts.append(m - TOKENS)
                    s_sum, s_cnt = np.zeros(m), np.zeros(m)
                    for st in starts:
                        x = torch.from_numpy(sub[st:st + TOKENS]).float().unsqueeze(0).unsqueeze(0).to(DEVICE)
                        _, sc = model(x, torch.tensor([1], device=DEVICE), cent, segment_size=1, test_mode=True)
                        s_sum[st:st + TOKENS] += sc.cpu().numpy().reshape(-1)[:TOKENS]
                        s_cnt[st:st + TOKENS] += 1
                    s = s_sum / s_cnt
                if o:
                    s = np.concatenate([np.full(o, s[0]), s])
                acc += s
                k += 1
            tot += acc / max(k, 1)
            pct = 35 + int(30 * ((mi + 1) / n_models))
            set_job(
                job_id,
                progress=pct,
                stage=f"Đang phân tích chuỗi hành vi (Model {mi + 1}/{n_models})...",
            )

        scores = np.clip(tot / n_models, 0.0, 1.0)
        smooth = np.clip(smooth_scores(scores, CFG["video_score_win"]), 0.0, 1.0)
        win = CFG["video_score_win"]
        vscore = (
            float(scores.mean())
            if n <= win
            else float(np.nanmax(np.convolve(scores, np.ones(win) / win, mode="valid")))
        )
        events = events_from_scores(times_arr, smooth, duration, thr, 0.5, 0.5)

        # Stage 3: Render annotated frames (65% -> 92%)
        set_job(job_id, progress=66, stage="Đang vẽ cảnh báo lên từng khung hình...")
        cap = cv2.VideoCapture(str(input_path))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        scale = min(1.0, 960.0 / max(w, 1))
        out_w = max(2, int(round(w * scale)) // 2 * 2)
        out_h = max(2, int(round(h * scale)) // 2 * 2)
        writer = cv2.VideoWriter(str(raw_out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_w, out_h))
        if not writer.isOpened():
            cap.release()
            raise RuntimeError("Không tạo được luồng ghi video đầu ra.")

        fid = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if (out_w, out_h) != (w, h):
                frame = cv2.resize(frame, (out_w, out_h))

            t_cur = fid / fps
            idx = int(np.clip(np.searchsorted(times_arr, t_cur, side="right") - 1, 0, len(smooth) - 1))
            sc = float(smooth[idx])
            is_fight = sc >= thr
            color = (0, 0, 255) if is_fight else (0, 185, 0)
            label = "1 = FIGHT" if is_fight else "0 = NON-FIGHT"

            cv2.rectangle(frame, (0, 0), (out_w, 46), (20, 20, 20), -1)
            cv2.rectangle(frame, (0, 0), (out_w - 1, out_h - 1), color, 4 if is_fight else 2)
            text = f"{label} | Score: {sc:.3f} (Thr: {thr:.2f}) | {t_cur:5.1f}s"
            cv2.putText(frame, text, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)

            bar_w = min(180, max(90, out_w // 4))
            bx0, by0 = out_w - bar_w - 16, 14
            cv2.rectangle(frame, (bx0, by0), (bx0 + bar_w, by0 + 18), (80, 80, 80), -1)
            fill_w = int(round(bar_w * sc))
            cv2.rectangle(frame, (bx0, by0), (bx0 + fill_w, by0 + 18), color, -1)
            tx = bx0 + int(round(bar_w * thr))
            cv2.line(frame, (tx, by0 - 3), (tx, by0 + 21), (255, 255, 255), 2)

            writer.write(frame)
            fid += 1
            if fid % 25 == 0 or fid >= nframes:
                pct = 65 + int(27 * min(1.0, fid / max(nframes, 1)))
                set_job(
                    job_id,
                    progress=pct,
                    stage=f"Đang xuất video kết quả ({fid}/{nframes} frames)...",
                )

        cap.release()
        writer.release()

        # Stage 4: Re-encode H.264 for universal HTML5 browser playback (92% -> 100%)
        set_job(job_id, progress=93, stage="Đang chuyển mã H.264 để phát trực tiếp trên web...")
        cmd = [
            FFMPEG_EXE,
            "-y",
            "-i",
            str(raw_out),
            "-i",
            str(input_path),
            "-map",
            "0:v:0",
            "-map",
            "1:a?",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-movflags",
            "+faststart",
            str(final_out),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        raw_out.unlink(missing_ok=True)

        set_job(
            job_id,
            status="done",
            progress=100,
            stage="Hoàn tất phân tích!",
            result={
                "video_score": round(vscore, 4),
                "threshold": round(thr, 2),
                "is_fight": vscore >= thr,
                "duration_s": round(duration, 2),
                "events": events,
                "times": [round(float(x), 2) for x in times_arr],
                "raw_scores": [round(float(x), 4) for x in scores],
                "smooth_scores": [round(float(x), 4) for x in smooth],
                "video_url": f"/api/video/{job_id}",
            },
        )
    except Exception as exc:
        set_job(job_id, status="error", stage="Có lỗi xảy ra", error=str(exc))


app = FastAPI(title="AnomalyCLIP Violence Detection Demo")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
def index():
    return (STATIC_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/api/config")
def get_config():
    return {
        "default_threshold": CFG["threshold"],
        "device": str(DEVICE),
        "n_models": len(ENSEMBLE),
        "crop_box": CFG.get("crop_box"),
    }


@app.post("/api/analyze")
async def analyze_video(
    file: UploadFile = File(...),
):
    ext = Path(file.filename or "video.mp4").suffix.lower() or ".mp4"
    if ext not in {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}:
        raise HTTPException(status_code=400, detail="Định dạng video không được hỗ trợ.")
    thr = float(CFG["threshold"])
    use_crop = bool(CFG.get("crop_box"))

    job_id = uuid.uuid4().hex[:12]
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    input_path = job_dir / f"input{ext}"
    with input_path.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    with JOBS_LOCK:
        JOBS[job_id] = {
            "job_id": job_id,
            "filename": file.filename,
            "status": "queued",
            "progress": 0,
            "stage": "Đã nhận video, đang xếp hàng xử lý...",
            "error": None,
            "result": None,
        }

    t = threading.Thread(
        target=process_video_job,
        args=(job_id, input_path, thr, use_crop),
        daemon=True,
    )
    t.start()
    return {"job_id": job_id}


@app.get("/api/status/{job_id}")
def job_status(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Không tìm thấy phiên phân tích.")
        return job


@app.get("/api/video/{job_id}")
def get_output_video(job_id: str):
    out = JOBS_DIR / job_id / "demo_output.mp4"
    if not out.exists():
        raise HTTPException(status_code=404, detail="Video kết quả chưa sẵn sàng.")
    return FileResponse(path=str(out), media_type="video/mp4", filename=f"{job_id}_demo.mp4")
