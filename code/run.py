"""
run.py — 主程式：照片 → AI 估計深度 → 背景虛化

用法：
  # 處理一張照片
  python run.py --input photos/me.jpg

  # 處理整個資料夾
  python run.py --input photos/

  # 換成比較大的 Base 模型（比較準，但比較慢）
  python run.py --input photos/ --model base

  # 互動模式（上台 demo 用）：點畫面換對焦點、拉桿調模糊強度
  python run.py --input photos/me.jpg --interactive

輸出（放在 outputs/<模型名稱>/）：
  xxx_depth.png    深度圖（上色過）
  xxx_bokeh.png    虛化結果（有防光暈）
  xxx_bokeh_basic.png  基本版虛化（沒有防光暈，拿來跟上面對照）
  xxx_compare.png  原圖｜深度圖｜虛化 三張並排（直接放簡報）
  timing.csv       每張照片的處理時間（做 Small vs Base 比較表用）
"""
import argparse
import csv
import os
import time

import cv2
import numpy as np
from PIL import Image, ImageOps

try:                                            # 讓 iPhone 的 HEIC 照片也能直接讀
    from pillow_heif import register_heif_opener
    register_heif_opener()
    HEIC_OK = True
except ImportError:
    HEIC_OK = False

from bokeh import normalize_depth, auto_focus_depth, apply_bokeh, colorize_depth

MODELS = {
    "small": "depth-anything/Depth-Anything-V2-Small-hf",   # 約 2,480 萬參數，CPU 跑得動
    "base": "depth-anything/Depth-Anything-V2-Base-hf",     # 約 9,750 萬參數，較準但較慢
}
IMG_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif")


def load_model(name):
    """載入 Hugging Face 的深度估計模型（第一次會自動下載，需要網路）。"""
    from transformers import pipeline          # 放在這裡 import，沒裝 torch 也能用 bokeh.py
    print(f"載入模型 {MODELS[name]} ...（第一次會下載，請稍等）")
    return pipeline(task="depth-estimation", model=MODELS[name], device="cpu")


def estimate_depth(pipe, img_bgr):
    """把照片丟給模型，拿回 0~1 的深度圖（大小跟原圖一樣）。"""
    rgb = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    result = pipe(rgb)
    depth = np.array(result["depth"])           # pipeline 已經縮放回原圖大小
    if depth.shape[:2] != img_bgr.shape[:2]:    # 保險起見再對一次大小
        depth = cv2.resize(depth, (img_bgr.shape[1], img_bgr.shape[0]))
    return normalize_depth(depth)


def read_photo(path):
    """
    用 PIL 讀照片並依照 EXIF 轉正（手機直拍的照片不轉會躺著），回傳 BGR 陣列。
    HEIC 需要 pillow-heif（requirements.txt 已包含）。
    """
    if path.lower().endswith((".heic", ".heif")) and not HEIC_OK:
        raise SystemExit("讀不到 HEIC：請執行 pip install pillow-heif，或把照片轉成 JPG")
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


def load_image(path, max_size):
    """讀照片，太大就縮小（手機照片常常 4000 像素以上，會很慢）。"""
    img = read_photo(path)
    h, w = img.shape[:2]
    scale = max_size / max(h, w)
    if scale < 1:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return img


def list_images(path):
    if os.path.isdir(path):
        return sorted(os.path.join(path, f) for f in os.listdir(path)
                      if f.lower().endswith(IMG_EXTS))
    return [path]


def side_by_side(img, depth_color, bokeh):
    """三張圖並排，中間留白線。"""
    gap = np.full((img.shape[0], 10, 3), 255, np.uint8)
    return np.hstack([img, gap, depth_color, gap, bokeh])


def interactive(img, depth01):
    """互動 demo：滑鼠點哪裡就對焦哪裡，拉桿調模糊強度。按 s 存檔、q 離開。"""
    win = "Portrait mode demo (click = focus, s = save, q = quit)"
    state = {"focus": auto_focus_depth(depth01), "dirty": True}

    def on_click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            state["focus"] = auto_focus_depth(depth01, x, y)
            state["dirty"] = True

    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_click)
    cv2.createTrackbar("strength x10", win, 10, 30, lambda v: state.update(dirty=True))

    while True:
        if state["dirty"]:
            strength = max(cv2.getTrackbarPos("strength x10", win), 1) / 10
            shown = apply_bokeh(img, depth01, focus=state["focus"], strength=strength)
            cv2.imshow(win, shown)
            state["dirty"] = False
        key = cv2.waitKey(30) & 0xFF
        if key == ord("s"):
            cv2.imwrite("interactive_result.png", shown)
            print("已存成 interactive_result.png")
        elif key == ord("q"):
            break
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="一張照片或一個資料夾")
    ap.add_argument("--model", choices=MODELS, default="small")
    ap.add_argument("--strength", type=float, default=1.0, help="模糊強度（預設 1.0）")
    ap.add_argument("--max-size", type=int, default=1280, help="長邊最多幾像素（越大越慢）")
    ap.add_argument("--interactive", action="store_true", help="開啟互動 demo 視窗")
    args = ap.parse_args()

    pipe = load_model(args.model)
    paths = list_images(args.input)
    if not paths:
        raise SystemExit(f"在 {args.input} 找不到照片")

    if args.interactive:
        img = load_image(paths[0], args.max_size)
        interactive(img, estimate_depth(pipe, img))
        return

    out_dir = os.path.join("outputs", args.model)
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for p in paths:
        name = os.path.splitext(os.path.basename(p))[0]
        img = load_image(p, args.max_size)

        t0 = time.perf_counter()
        depth01 = estimate_depth(pipe, img)                 # AI 模型的部分
        t1 = time.perf_counter()
        bokeh = apply_bokeh(img, depth01, strength=args.strength)   # 我們自己做的部分（含防光暈）
        t2 = time.perf_counter()
        basic = apply_bokeh(img, depth01, strength=args.strength, anti_halo=False)  # 對照組：沒有防光暈

        depth_color = colorize_depth(depth01)
        cv2.imwrite(os.path.join(out_dir, f"{name}_depth.png"), depth_color)
        cv2.imwrite(os.path.join(out_dir, f"{name}_bokeh.png"), bokeh)
        cv2.imwrite(os.path.join(out_dir, f"{name}_bokeh_basic.png"), basic)
        cv2.imwrite(os.path.join(out_dir, f"{name}_compare.png"), side_by_side(img, depth_color, bokeh))

        rows.append({"image": name, "model": args.model,
                     "width": img.shape[1], "height": img.shape[0],
                     "depth_sec": round(t1 - t0, 3), "bokeh_sec": round(t2 - t1, 3)})
        print(f"{name}: 深度 {t1 - t0:.2f}s, 虛化 {t2 - t1:.2f}s")

    with open(os.path.join(out_dir, "timing.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    avg = sum(r["depth_sec"] for r in rows) / len(rows)
    print(f"\n完成 {len(rows)} 張，平均深度估計時間 {avg:.2f} 秒，結果在 {out_dir}/")


if __name__ == "__main__":
    main()
