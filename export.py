"""抽出結果の書き出し。"""

import json
import os

import cv2
from PIL import Image


def _to_pil(img):
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


def save_pngs(frames, outdir):
    """連番PNGと、タイムスタンプを収めた index.json を書き出す。"""
    os.makedirs(outdir, exist_ok=True)
    index = []
    for i, (ts, img) in enumerate(frames, start=1):
        name = f"slide_{i:03d}.png"
        cv2.imwrite(os.path.join(outdir, name), img)
        index.append({"page": i, "file": name, "time_sec": round(ts, 3)})
    with open(os.path.join(outdir, "index.json"), "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, indent=2)
    return len(index)


def save_pdf(frames, path):
    """1画像1ページで束ねる。"""
    if not frames:
        raise ValueError("書き出す画像がありません")
    pages = [_to_pil(img) for _, img in frames]
    pages[0].save(path, "PDF", save_all=True, append_images=pages[1:], resolution=150.0)
    return len(pages)
