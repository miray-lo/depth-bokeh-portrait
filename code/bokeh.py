"""
bokeh.py — 依照深度圖做「人像模式」背景虛化（不需要 AI 模型，可單獨測試）

核心想法（上台要能講出來）：
  1. 深度圖每個像素有一個值：越大 = 越近（Depth Anything 輸出的是「相對深度」）
  2. 選一個「對焦深度」（例如畫面中間的人）
  3. 每個像素跟對焦深度差越多 → 模糊越強；差很少 → 保持清晰
  4. 先做好幾張「不同模糊程度」的圖層，再依每個像素該有的模糊程度，
     在相鄰兩層之間混合 → 模糊會平滑漸變，不會一塊一塊的
"""
import cv2
import numpy as np


def normalize_depth(depth):
    """把深度圖拉到 0~1 之間（0 = 最遠，1 = 最近）。"""
    depth = depth.astype(np.float32)
    lo, hi = np.percentile(depth, 1), np.percentile(depth, 99)  # 用百分位數，避免少數極端值影響
    return np.clip((depth - lo) / (hi - lo + 1e-6), 0.0, 1.0)


def auto_focus_depth(depth01, x=None, y=None):
    """
    決定要對焦在哪個深度。
    - 有給 (x, y)：用那個點附近一小塊的深度（中位數）
    - 沒給：用畫面中間區域的深度（人像照通常主體在中間）
    """
    h, w = depth01.shape
    if x is None or y is None:
        x, y = w // 2, h // 2
        r = max(h, w) // 10          # 中間區域大一點，比較穩定
    else:
        r = max(h, w) // 40          # 點選時取小一點，對得比較準
    patch = depth01[max(0, y - r):y + r, max(0, x - r):x + r]
    return float(np.median(patch))


def make_blur_layers(img, max_sigma, n_layers, bg_weight=None):
    """
    預先做好 n_layers 張圖層：第 0 層是原圖（完全清晰），最後一層最模糊。
    為了速度，模糊是在縮小 1/4 的圖上做再放大回來（大範圍模糊縮小做，肉眼看不出差別）。

    bg_weight（防光暈用，可不給）：0~1 的圖，1 = 背景、0 = 主體。
      一般模糊會把主體的顏色「抹」到背景上，主體邊緣出現一圈光暈。
      防光暈做法：模糊時只用背景像素 → blur(圖 × 權重) ÷ blur(權重)，
      這樣背景被模糊時不會混到主體的顏色。
    """
    h, w = img.shape[:2]
    small = cv2.resize(img, (w // 4, h // 4), interpolation=cv2.INTER_AREA).astype(np.float32)
    if bg_weight is not None:
        wt = cv2.resize(bg_weight.astype(np.float32), (w // 4, h // 4), interpolation=cv2.INTER_AREA)
        small_w = small * wt[..., None]
    layers = [img]
    for k in range(1, n_layers):
        sigma = max_sigma * k / (n_layers - 1) / 4   # 縮小 4 倍，sigma 也除以 4
        if bg_weight is None:
            b = cv2.GaussianBlur(small, (0, 0), sigmaX=sigma)
        else:
            num = cv2.GaussianBlur(small_w, (0, 0), sigmaX=sigma)
            den = cv2.GaussianBlur(wt, (0, 0), sigmaX=sigma)[..., None]
            b = num / np.maximum(den, 1e-3)
        b = cv2.resize(np.clip(b, 0, 255).astype(np.uint8), (w, h), interpolation=cv2.INTER_LINEAR)
        layers.append(b)
    return layers


def apply_bokeh(img, depth01, focus=None, strength=1.0, focus_range=0.08,
                max_sigma=25, n_layers=6, layers=None, anti_halo=True):
    """
    img      : 原圖（BGR, uint8）
    depth01  : 0~1 深度圖，大小要跟 img 一樣
    focus    : 對焦深度（0~1），None = 自動
    strength : 模糊強度倍率（1.0 = 預設；2.0 = 更模糊）
    focus_range : 對焦深度附近多少範圍保持完全清晰（模擬「景深」）
    anti_halo : True = 開啟防光暈（我們的改進），False = 最基本的做法（拿來對照）
    回傳：虛化後的圖（BGR, uint8）
    """
    if focus is None:
        focus = auto_focus_depth(depth01)

    # 每個像素「該有多模糊」：0 = 清晰，1 = 最模糊
    dist = np.abs(depth01 - focus) - focus_range        # 景深範圍內 → 負數 → 清晰
    blur_level = np.clip(dist * 3.0 * strength, 0.0, 1.0).astype(np.float32)

    # 把模糊程度圖本身稍微柔化，主體邊緣才不會出現硬邊
    blur_level = cv2.GaussianBlur(blur_level, (0, 0), sigmaX=3)

    if layers is None:
        # 防光暈：清晰的部分（主體）權重 0，要模糊的部分（背景）權重 1
        bg_weight = (blur_level > 0.15).astype(np.float32) if anti_halo else None
        layers = make_blur_layers(img, max_sigma, n_layers, bg_weight)
    n_layers = len(layers)

    # 依模糊程度，在相鄰兩張圖層之間做線性混合
    idx = blur_level * (n_layers - 1)
    lo = np.floor(idx).astype(np.int32)
    lo = np.clip(lo, 0, n_layers - 2)
    w = (idx - lo)[..., None]                           # 混合比例，加一維給 BGR 三個通道用

    out = np.zeros_like(img, dtype=np.float32)
    for k in range(n_layers - 1):
        mask = (lo == k)[..., None]
        if not mask.any():
            continue
        a = layers[k].astype(np.float32)
        b = layers[k + 1].astype(np.float32)
        out += np.where(mask, a * (1 - w) + b * w, 0.0)
    return np.clip(out, 0, 255).astype(np.uint8)


def colorize_depth(depth01):
    """深度圖上色，方便放簡報（近 = 亮黃，遠 = 暗紫）。"""
    return cv2.applyColorMap((depth01 * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
