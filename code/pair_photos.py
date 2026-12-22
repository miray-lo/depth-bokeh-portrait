"""
pair_photos.py — 自動把照片配對、改檔名（不用手動一張一張改）

拍照規則：每個場景「先拍一般模式，再拍人像模式」，一組接一組拍。
把手機裡這些照片全部（原檔）放進 code/raw/，然後：

  python pair_photos.py

它會依照拍攝時間排序，第 1、3、5… 張當一般照（放進 photos/），
第 2、4、6… 張當人像照（放進 phone/），並改成 scene01、scene02… 這種相同檔名。
原始照片不會被刪除或修改，只是複製一份。

執行後請打開 photos/ 和 phone/ 快速看一下：同一個編號應該是同一個場景。
"""
import os
import shutil
from datetime import datetime

from PIL import Image

try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

RAW, NORMAL, PORTRAIT = "raw", "photos", "phone"
EXTS = (".jpg", ".jpeg", ".png", ".heic", ".heif")


def shot_time(path):
    """讀 EXIF 的拍攝時間；讀不到就用檔案修改時間。"""
    try:
        exif = Image.open(path).getexif()
        t = exif.get_ifd(0x8769).get(36867) or exif.get(306)   # DateTimeOriginal，或 DateTime
        if t:
            return datetime.strptime(str(t).strip("\x00"), "%Y:%m:%d %H:%M:%S"), True
    except Exception:
        pass
    return datetime.fromtimestamp(os.path.getmtime(path)), False


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    if not os.path.isdir(RAW):
        raise SystemExit(f"找不到 {RAW}/ 資料夾。請在 code/ 裡建立 {RAW}/，把照片全部放進去。")
    files = [os.path.join(RAW, f) for f in os.listdir(RAW) if f.lower().endswith(EXTS)]
    if not files:
        raise SystemExit(f"{RAW}/ 裡沒有照片。")

    timed = sorted((shot_time(f) + (f,) for f in files), key=lambda x: (x[0], x[2]))
    if not all(t[1] for t in timed):
        print("注意：有些照片讀不到拍攝時間，改用檔案時間排序，順序可能不準。")
    if len(timed) % 2:
        print(f"注意：照片有 {len(timed)} 張（單數），最後一張 {os.path.basename(timed[-1][2])} 沒有配對，會被略過。")

    for d in (NORMAL, PORTRAIT):
        os.makedirs(d, exist_ok=True)
        if os.listdir(d):
            raise SystemExit(f"{d}/ 裡已經有檔案。為了避免覆蓋，請先清空或改名後再執行。")

    print(f"{'編號':<9}{'一般模式（photos/）':<28}{'人像模式（phone/）':<28}間隔")
    for i in range(len(timed) // 2):
        (t1, _, a), (t2, _, b) = timed[2 * i], timed[2 * i + 1]
        name = f"scene{i + 1:02d}"
        shutil.copy2(a, os.path.join(NORMAL, name + os.path.splitext(a)[1].lower()))
        shutil.copy2(b, os.path.join(PORTRAIT, name + os.path.splitext(b)[1].lower()))
        gap = (t2 - t1).total_seconds()
        warn = "  ← 間隔很久，請確認是不是同一個場景" if gap > 90 else ""
        print(f"{name:<9}{os.path.basename(a):<28}{os.path.basename(b):<28}{gap:>4.0f} 秒{warn}")
    print(f"\n完成 {len(timed) // 2} 組。請打開 {NORMAL}/ 和 {PORTRAIT}/ 確認同編號是同一個場景。")


if __name__ == "__main__":
    main()
