import json, sys
from pathlib import Path
import cv2, numpy as np, torch
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))   # để import được `src/...` của AnomalyCLIP

from src.models.components.clip import clip
from src.models.components.anomaly_clip import AnomalyCLIP

CFG = json.loads((ROOT / "model_config.json").read_text())
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TOKENS = CFG["num_segments"] * CFG["seg_length"]   # 8 * 16 = 128

# 1. Nạp CLIP backbone (tự tải ViT-B/16 ở lần đầu)
clip_model, clip_preprocess = clip.load(CFG["arch"], device=DEVICE, jit=False)
clip_model = clip_model.float().eval()

# 2. Hàm dựng khung AnomalyCLIP và nạp từng checkpoint (.pt)
MODEL_CONFIG = dict(
    arch=CFG["arch"],
    labels_file=str(ROOT / "weights" / "anomalyclip_labels.csv"),
    shared_context=False, ctx_init="", n_ctx=CFG["n_ctx"],
    emb_size=CFG["emb_size"], depth=CFG["depth"], heads=CFG["heads"], dim_heads=None,
    num_segments=CFG["num_segments"], seg_length=CFG["seg_length"],
    concat_features=True, normal_id=1, stride=1, load_from_features=True,
    select_idx_dropout_topk=0.1, select_idx_dropout_bottomk=0.1, ncrops=1,
    num_topk=1, num_bottomk=1,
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

ENSEMBLE = load_ensemble()   # Nạp sẵn lúc start server / demo

# 3. Tiền xử lý frame (có hỗ trợ cắt logo giống Cell 27) + trích feature CLIP
def frame_to_pil(frame_bgr):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    if CFG.get("crop_box"):
        t_, b_, l_, r_ = CFG["crop_box"]
        h_, w_ = rgb.shape[:2]
        rgb = rgb[int(h_ * t_):int(h_ * b_), int(w_ * l_):int(w_ * r_)]
    img = Image.fromarray(np.ascontiguousarray(rgb))
    if CFG["preproc"] == "pad":
        w, h = img.size; s = max(w, h)
        c = Image.new("RGB", (s, s), (0, 0, 0)); c.paste(img, ((s - w) // 2, (s - h) // 2)); img = c
    return img

video_path = ROOT / '2.mp4'
@torch.inference_mode()
def extract_video_features(video_path):
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS); nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    targets = np.unique(np.clip(np.round(np.arange(0, nframes / fps, 1 / CFG["feature_fps"]) * fps), 0, nframes - 1).astype(int))
    items, times, cur, fid = [], [], 0, 0
    while cur < len(targets) and cap.grab():
        if fid == targets[cur]:
            ok, fr = cap.retrieve()
            if not ok: break
            items.append(clip_preprocess(frame_to_pil(fr)))
            times.append(fid / fps); cur += 1
        fid += 1
    cap.release()
    feats = []
    for i in range(0, len(items), 32):
        x = torch.stack(items[i:i + 32]).to(DEVICE)
        feats.append(clip_model.encode_image(x).float().cpu().numpy())
    return np.concatenate(feats, axis=0), np.asarray(times), nframes / fps

@torch.inference_mode()
def predict_video(video_path):
    feats, times, duration = extract_video_features(video_path)
    n = len(feats)
    tot = np.zeros(n)
    for model, cent in ENSEMBLE:
        # Chấm từng cửa sổ 128 frame trượt bước 64 (giống predict_sequence + TTA)
        acc = np.zeros(n); offsets = CFG["tta_offsets"]; k = 0
        for o in offsets:
            if o > 0 and n - o < 2 * CFG["seg_length"]: continue
            sub = feats[o:]; m = len(sub)
            if m < TOKENS:
                ids = np.linspace(0, m - 1, TOKENS).round().astype(int)
                x = torch.from_numpy(sub[ids]).float().unsqueeze(0).unsqueeze(0).to(DEVICE)
                _, sc = model(x, torch.tensor([1], device=DEVICE), cent, segment_size=1, test_mode=True)
                sc = sc.cpu().numpy().reshape(-1)[:TOKENS]
                s = np.bincount(ids, weights=sc, minlength=m) / np.bincount(ids, minlength=m)
            else:
                starts = list(range(0, m - TOKENS + 1, TOKENS // 2))
                if starts[-1] != m - TOKENS: starts.append(m - TOKENS)
                s_sum, s_cnt = np.zeros(m), np.zeros(m)
                for st in starts:
                    x = torch.from_numpy(sub[st:st + TOKENS]).float().unsqueeze(0).unsqueeze(0).to(DEVICE)
                    _, sc = model(x, torch.tensor([1], device=DEVICE), cent, segment_size=1, test_mode=True)
                    s_sum[st:st + TOKENS] += sc.cpu().numpy().reshape(-1)[:TOKENS]
                    s_cnt[st:st + TOKENS] += 1
                s = s_sum / s_cnt
            if o: s = np.concatenate([np.full(o, s[0]), s])
            acc += s; k += 1
        tot += acc / k

    scores = tot / len(ENSEMBLE)
    win = CFG["video_score_win"]
    vscore = float(scores.mean()) if n <= win else float(np.nanmax(np.convolve(scores, np.ones(win) / win, mode="valid")))
    return {
        "video_score": round(vscore, 4),
        "threshold": CFG["threshold"],
        "is_fight": vscore >= CFG["threshold"],
        "duration_s": round(duration, 2),
        "times": times.tolist(),
        "scores": scores.tolist(),
    }


def smooth_scores(s, win):
    s = np.asarray(s, float)
    if len(s) <= 1:
        return s
    w = min(win, len(s))
    pl = w // 2
    pr = w - 1 - pl
    return np.convolve(np.pad(s, (pl, pr), mode="edge"), np.ones(w) / w, mode="valid")


def render_demo_video(src_path, res, out_path):
    times = np.asarray(res["times"], dtype=np.float64)
    smooth = smooth_scores(res["scores"], CFG["video_score_win"])
    thr = float(res["threshold"])

    cap = cv2.VideoCapture(str(src_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Resize nhẹ nếu > 960px để xuất nhanh hơn mà vẫn nét
    scale = min(1.0, 960.0 / max(w, 1))
    out_w = max(2, int(round(w * scale)) // 2 * 2)
    out_h = max(2, int(round(h * scale)) // 2 * 2)

    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_w, out_h))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Không tạo được file video: {out_path}")

    fid = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if (out_w, out_h) != (w, h):
            frame = cv2.resize(frame, (out_w, out_h))

        t_cur = fid / fps
        idx = int(np.clip(np.searchsorted(times, t_cur, side="right") - 1, 0, len(smooth) - 1))
        sc = float(smooth[idx])
        is_fight = sc >= thr

        color = (0, 0, 255) if is_fight else (0, 180, 0)
        label = "FIGHT DETECTED" if is_fight else "NORMAL"

        # Thanh nền trên cùng + viền cảnh báo
        cv2.rectangle(frame, (0, 0), (out_w, 46), (20, 20, 20), -1)
        cv2.rectangle(frame, (0, 0), (out_w - 1, out_h - 1), color, 4 if is_fight else 2)
        text = f"{label} | Score: {sc:.3f} (Thr: {thr:.2f}) | {t_cur:5.1f}s"
        cv2.putText(frame, text, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.72, color, 2, cv2.LINE_AA)

        # Thanh bar điểm bên phải
        bar_w = 180
        bx0, by0 = out_w - bar_w - 16, 14
        cv2.rectangle(frame, (bx0, by0), (bx0 + bar_w, by0 + 18), (80, 80, 80), -1)
        fill_w = int(round(bar_w * max(0.0, min(1.0, sc))))
        cv2.rectangle(frame, (bx0, by0), (bx0 + fill_w, by0 + 18), color, -1)
        tx = bx0 + int(round(bar_w * thr))
        cv2.line(frame, (tx, by0 - 3), (tx, by0 + 21), (255, 255, 255), 2)

        writer.write(frame)
        fid += 1

    cap.release()
    writer.release()
    print(f"Đã xuất video demo ({fid}/{total_frames} frames) -> {out_path}")


if __name__ == "__main__":
    print(f"Đang chấm video: {Path(video_path).name} ...")
    res = predict_video(video_path)
    print(
        f"Kết quả: video_score={res['video_score']:.4f} | "
        f"threshold={res['threshold']:.2f} | "
        f"is_fight={res['is_fight']} | duration={res['duration_s']}s"
    )
    out_demo = ROOT / (Path(video_path).stem + "_demo.mp4")
    render_demo_video(video_path, res, out_demo)
