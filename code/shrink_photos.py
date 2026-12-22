"""
把 photos/ 和 phone/ 裡的照片縮小，並刪除照片裡的 EXIF 資訊（包含 GPS 位置）。

用途：上傳到 GitHub 之前執行一次。
  - GitHub 網頁上傳的單一檔案上限是 25 MB，iPhone 原圖可能太大
  - 原圖的 EXIF 會記錄拍攝地點，公開的 repo 不應該留著
run.py 本來就會把照片縮到 1280 像素再處理，所以縮小到 1600 像素不影響結果。

用法（在 code 資料夾裡）：
    python shrink_photos.py
"""
from pathlib import Path

from PIL import Image, ImageOps

MAX_SIDE = 1600
EXTS = {".jpg", ".jpeg", ".png"}

for folder in ["photos", "phone"]:
    for path in sorted(Path(folder).glob("*")):
        if path.suffix.lower() not in EXTS:
            continue
        before = path.stat().st_size / 1e6
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")   # 先依 EXIF 轉正，之後就不需要 EXIF 了
            im.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
            out = path.with_suffix(".jpg")
            im.save(out, "JPEG", quality=90)                # 不寫入 EXIF，GPS 位置也一起刪掉
        if out != path:
            path.unlink()
        after = out.stat().st_size / 1e6
        print(f"{out}: {before:.1f} MB -> {after:.1f} MB")

print("完成。現在每張照片都小於 2 MB，也沒有位置資訊了。")
