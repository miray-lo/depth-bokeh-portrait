"""
run_all.py — 一鍵跑完全部實驗（明天只要跑這個）

  python run_all.py

依序做：
  0. 檢查 photos/ 和 phone/ 資料夾，列出哪些照片沒有配對
  1. 假場景測試（實驗一）
  2. Small 模型處理全部照片
  3. Base 模型處理全部照片（比較慢；加 --skip-base 可跳過）
  4. 產生對照圖、速度表、評分表 scores.csv、results_summary.txt

評分表填完後，只要再跑一次：python make_figures.py
"""
import argparse
import os
import subprocess
import sys

from run import IMG_EXTS


def stems(folder):
    if not os.path.isdir(folder):
        return set()
    return {os.path.splitext(f)[0] for f in os.listdir(folder) if f.lower().endswith(IMG_EXTS)}


def step(title, args):
    print(f"\n{'=' * 60}\n{title}\n{'=' * 60}")
    r = subprocess.run([sys.executable, *args])
    if r.returncode != 0:
        raise SystemExit(f"\n這一步失敗了：{title}。請看上面的錯誤訊息。")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--photos", default="photos")
    ap.add_argument("--phone", default="phone")
    ap.add_argument("--skip-base", action="store_true", help="跳過 Base 模型（省時間）")
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    os.chdir(here)                                  # 不管從哪裡執行，都以 code/ 為工作資料夾

    p, q = stems(args.photos), stems(args.phone)
    if not p:
        raise SystemExit(f"{args.photos}/ 裡沒有照片。先把一般模式拍的照片放進 code/{args.photos}/")
    print(f"一般模式照片 {len(p)} 張，人像模式照片 {len(q)} 張，配對成功 {len(p & q)} 組。")
    if p - q:
        print("  這些沒有人像模式的配對（仍會處理，但不會進對照圖）：" + ", ".join(sorted(p - q)))
    if q - p:
        print("  這些人像模式照片找不到同名的一般照片：" + ", ".join(sorted(q - p)))

    step("1/4 假場景測試（實驗一）", ["test_synthetic.py"])
    step("2/4 Small 模型", ["run.py", "--input", args.photos, "--model", "small"])
    if not args.skip_base:
        step("3/4 Base 模型（比較慢，請耐心等）", ["run.py", "--input", args.photos, "--model", "base"])
    step("4/4 整理表格和對照圖", ["make_figures.py", "--photos", args.photos, "--phone", args.phone])

    print("\n全部完成！接下來：")
    print("  1. 打開 outputs/vs_phone/ 看每一組對照圖")
    print("  2. 打開 scores.csv（可以用 Excel），兩人各自在自己那欄填 ours / similar / phone")
    print("     category 欄可填場景類型（portrait / pet / object / plant / hard），notes 欄寫原因")
    print("  3. 填完再跑一次：python make_figures.py")
    print("  4. 結果整理在 outputs/results_summary.txt")


if __name__ == "__main__":
    main()
