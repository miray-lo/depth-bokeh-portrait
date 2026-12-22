"""
make_figures.py — 把結果整理成報告／簡報要用的表、圖和評分統計

做的事：
  1. Small vs Base 速度比較表（需要先各跑一次 run.py --model small / --model base）
  2. 「原圖 | 我們的虛化 | 手機人像模式」並排圖 → outputs/vs_phone/
     做法：手機人像模式的照片放進 phone/，檔名（不含副檔名）要跟 photos/ 裡的一樣
  3. 評分表 scores.csv：第一次執行時自動建立，列出每個場景，讓兩人填評分
     再執行一次，就會自動算出「我們比較好 / 差不多 / 手機比較好」各幾個
  4. 全部數字寫進 outputs/results_summary.txt

用法：
  python make_figures.py --photos photos/ --phone phone/
"""
import argparse
import csv
import os
from collections import Counter

import cv2
import numpy as np

from run import read_photo, IMG_EXTS

SCORES = "scores.csv"
VALID = {"ours": "ours better", "similar": "similar", "phone": "phone better"}
RATERS = ["rater_1133512", "rater_1133508"]


def read_timing(model):
    path = os.path.join("outputs", model, "timing.csv")
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        return list(csv.DictReader(f))


def speed_table(lines):
    lines.append("=== Table II: Small vs Base（每張照片平均秒數）===")
    lines.append(f"{'Model':<8}{'Images':>8}{'Depth (s)':>12}{'Bokeh (s)':>12}")
    for m in ("small", "base"):
        rows = read_timing(m)
        if not rows:
            lines.append(f"{m:<8}  （還沒跑：python run.py --input photos/ --model {m}）")
            continue
        dep = np.mean([float(r["depth_sec"]) for r in rows])
        bok = np.mean([float(r["bokeh_sec"]) for r in rows])
        lines.append(f"{m:<8}{len(rows):>8}{dep:>12.2f}{bok:>12.2f}")


def label(img, text):
    """在圖片上方加一條白底標題。"""
    bar = np.full((48, img.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, text, (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 33, 61), 2, cv2.LINE_AA)
    return np.vstack([bar, img])


def find_by_stem(folder, stem):
    for f in os.listdir(folder):
        if os.path.splitext(f)[0] == stem and f.lower().endswith(IMG_EXTS):
            return os.path.join(folder, f)
    return None


def phone_comparison(photos_dir, phone_dir, lines, model="small"):
    out_dir = os.path.join("outputs", "vs_phone")
    os.makedirs(out_dir, exist_ok=True)
    scenes = []
    for f in sorted(os.listdir(phone_dir)):
        if not f.lower().endswith(IMG_EXTS):
            continue
        name = os.path.splitext(f)[0]
        ours_path = os.path.join("outputs", model, f"{name}_bokeh.png")
        orig_path = find_by_stem(photos_dir, name)
        if not os.path.isfile(ours_path) or not orig_path:
            lines.append(f"（跳過 {f}：photos/ 裡沒有同名照片，或還沒用 run.py 處理）")
            continue
        ours = cv2.imread(ours_path)
        h, w = ours.shape[:2]
        fit = lambda im: cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
        phone = read_photo(os.path.join(phone_dir, f))
        if abs(phone.shape[1] / phone.shape[0] - w / h) > 0.05:
            lines.append(f"（注意 {f}：手機照片的長寬比跟原圖不同，可能是人像模式裁切或變焦了，對照圖會被拉伸）")
        gap = np.full((h + 48, 12, 3), 255, np.uint8)
        grid = np.hstack([label(fit(read_photo(orig_path)), "Original"), gap,
                          label(ours, "Ours"), gap,
                          label(fit(phone), "Phone portrait mode")])
        cv2.imwrite(os.path.join(out_dir, f"{name}_vs_phone.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 90])
        scenes.append(name)
    lines.append(f"已產生 {len(scenes)} 張對照圖，在 {out_dir}/")
    return scenes


def ensure_scores(scenes, lines):
    """建立或補齊評分表：每個場景一列，兩人各填 ours / similar / phone。"""
    rows = {}
    if os.path.isfile(SCORES):
        with open(SCORES, newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                # 容許欄名被改過（例如把 rater_1133512 改成 1133512）
                r = {(k or "").strip(): (v or "") for k, v in r.items()}
                for rater in RATERS:
                    short = rater.replace("rater_", "")
                    if rater not in r and short in r:
                        r[rater] = r.pop(short)
                fixed = {k: r.get(k, "") for k in ["scene", *RATERS, "final", "category", "notes"]}
                if fixed["scene"]:
                    rows[fixed["scene"]] = fixed
    added = 0
    for s in scenes:
        if s not in rows:
            rows[s] = {"scene": s, RATERS[0]: "", RATERS[1]: "", "final": "", "category": "", "notes": ""}
            added += 1
    tmp = SCORES + ".tmp"   # 先寫到暫存檔，成功才取代，避免出錯時把評分清空
    with open(tmp, "w", newline="", encoding="utf-8-sig") as f:   # utf-8-sig：Excel 開中文不會亂碼
        w = csv.DictWriter(f, fieldnames=["scene", *RATERS, "final", "category", "notes"])
        w.writeheader()
        for s in sorted(rows):
            w.writerow(rows[s])
    os.replace(tmp, SCORES)
    if added:
        lines.append(f"評分表 {SCORES} 新增 {added} 個場景。")
    return list(rows.values())


def tally(rows, lines):
    """統計評分：兩人一致 → 直接採用；不一致 → 看 final 欄（討論後的結果）。"""
    lines.append("")
    lines.append("=== Table III: 跟手機人像模式比較 ===")
    finals, agree, both_rated, missing = [], 0, 0, []
    for r in rows:
        a, b = r[RATERS[0]].strip().lower(), r[RATERS[1]].strip().lower()
        if a in VALID and b in VALID:
            both_rated += 1
            agree += (a == b)
        final = r["final"].strip().lower() or (a if a == b and a in VALID else "")
        if final in VALID:
            finals.append(final)
        else:
            missing.append(r["scene"])
    if not finals:
        lines.append(f"還沒有評分。打開 {SCORES}，兩人各自在自己那一欄填 ours / similar / phone；")
        lines.append("兩人意見不同的場景，討論後在 final 欄填結果。填完再執行一次這個程式。")
        return
    c = Counter(finals)
    lines.append(f"Ours better (x): {c['ours']}   Similar (y): {c['similar']}   "
                 f"Phone better (z): {c['phone']}   Total (N): {len(finals)}")
    if both_rated:
        lines.append(f"兩人評分一致率：{agree}/{both_rated} = {agree / both_rated:.0%}")
    cats = Counter(r["category"].strip() for r in rows if r["category"].strip())
    if cats:
        lines.append("場景類別：" + ", ".join(f"{k} {v}" for k, v in cats.most_common()))
    if missing:
        lines.append(f"還缺評分（兩人不一致又沒填 final，或沒填）：{', '.join(missing)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--photos", default="photos")
    ap.add_argument("--phone", default="phone")
    args = ap.parse_args()

    lines = []
    speed_table(lines)
    lines.append("")
    if os.path.isdir(args.phone):
        scenes = phone_comparison(args.photos, args.phone, lines)
        tally(ensure_scores(scenes, lines), lines)
    else:
        lines.append(f"（沒有 {args.phone}/ 資料夾，跳過手機對照圖和評分）")

    text = "\n".join(lines)
    print(text)
    os.makedirs("outputs", exist_ok=True)
    with open(os.path.join("outputs", "results_summary.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print("\n以上內容也存到 outputs/results_summary.txt。")


if __name__ == "__main__":
    main()
