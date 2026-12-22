"""
test_synthetic.py — 用「假場景」測試虛化效果（不需要 AI 模型，也不需要網路）

為什麼要做假場景？
  真實照片沒有「標準答案」，很難量化好壞。
  假場景是我們自己畫的：主體在哪、深度多少都完全知道，
  所以可以精準量測：
    1. 主體有沒有保持清晰
    2. 背景有沒有被模糊
    3. 主體邊緣有沒有「光暈」（主體顏色暈到背景上）

用法：
  python test_synthetic.py
輸出：
  outputs/synthetic/ 裡的對照圖，並印出數值表（可直接放報告）
"""
import os

import cv2
import numpy as np

from bokeh import normalize_depth, apply_bokeh, colorize_depth


def make_scene(h=720, w=1280):
    """畫一個假場景：棋盤格背景（遠）＋中間紅色圓形主體（近）。"""
    img = np.zeros((h, w, 3), np.uint8)
    for y in range(0, h, 40):
        for x in range(0, w, 40):
            if (x // 40 + y // 40) % 2:
                img[y:y + 40, x:x + 40] = (200, 180, 60)
    yy, xx = np.mgrid[0:h, 0:w]
    r2 = (xx - w / 2) ** 2 + (yy - h / 2) ** 2
    subject = r2 < 200 ** 2
    img[subject] = (60, 60, 220)
    cv2.putText(img, "SUBJECT", (w // 2 - 120, h // 2 + 15),
                cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 255, 255), 4)
    depth = 0.2 + 0.3 * yy / h          # 背景：越下面越近
    depth[subject] = 0.9                # 主體：最近
    return img, normalize_depth(depth * 255), r2


def sharpness(img, mask):
    """清晰度 = 拉普拉斯（邊緣強度）的變異數，越大越清晰。"""
    lap = cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F)
    return lap[mask].var()


def main():
    out_dir = os.path.join("outputs", "synthetic")
    os.makedirs(out_dir, exist_ok=True)
    img, depth, r2 = make_scene()

    inner = r2 < 150 ** 2                        # 主體內部
    background = r2 > 260 ** 2                   # 遠離主體的背景
    ring = (r2 > 215 ** 2) & (r2 < 260 ** 2)     # 主體外面一圈（光暈最容易出現的地方）

    results = {"Original": img,
               "Basic blur": apply_bokeh(img, depth, anti_halo=False),
               "Anti-halo (ours)": apply_bokeh(img, depth, anti_halo=True)}

    print(f"{'Method':<20}{'Subject sharp.':>16}{'Background sharp.':>20}{'Halo (red in ring)':>20}")
    for name, im in results.items():
        halo = im[ring][:, 2].astype(float).mean()   # 紅色通道平均值：越接近原圖越好
        print(f"{name:<20}{sharpness(im, inner):>16.0f}{sharpness(im, background):>20.1f}{halo:>20.1f}")

    gap = np.full((img.shape[0], 10, 3), 255, np.uint8)
    cv2.imwrite(os.path.join(out_dir, "scene.png"),
                np.hstack([img, gap, colorize_depth(depth), gap, results["Anti-halo (ours)"]]))
    crop = lambda m: m[120:420, 700:1050]
    gap2 = np.full((300, 10, 3), 255, np.uint8)
    cv2.imwrite(os.path.join(out_dir, "halo_basic_vs_ours.png"),
                np.hstack([crop(results["Basic blur"]), gap2, crop(results["Anti-halo (ours)"])]))
    print(f"\n對照圖已存到 {out_dir}/")


if __name__ == "__main__":
    main()
