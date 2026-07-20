"""スライド抽出の中核処理。UIには依存しない。"""

import cv2
import numpy as np
import imagehash
from PIL import Image


def open_video(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f"動画を開けません: {path}")
    return cap


def video_info(path):
    """(幅, 高さ, fps, 総フレーム数, 長さ秒) を返す。"""
    cap = open_video(path)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return w, h, fps, n, (n / fps if fps else 0.0)


def grab_frame(path, sec):
    """指定秒のフレームをBGRで取得する。プレビュー用。"""
    cap = open_video(path)
    cap.set(cv2.CAP_PROP_POS_MSEC, sec * 1000.0)
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def _grow_to_background(mean, top, bottom, left, right, tol=12.0, cross=3, band=6):
    """本文領域の外側へ、一様な背景が続く限り矩形を広げる。

    スライドの余白は全ページ同一なので分散ゼロになり、変化検出だけでは
    拾えない。外側の背景色を基準に、それと同じ色が続く範囲までを
    スライドとみなして回収する。枠線や罫線で止まらないよう、tolを外れる
    行が cross 本以内なら跨いで進む。
    """
    h, w = mean.shape

    def bg_value(strip):
        return float(np.median(strip)) if strip.size else None

    # 上へ
    ref = bg_value(mean[max(0, top - band):top, left:right])
    if ref is not None:
        miss = 0
        for y in range(top - 1, -1, -1):
            if np.abs(mean[y, left:right] - ref).mean() < tol:
                top, miss = y, 0
            else:
                miss += 1
                if miss > cross:
                    break
    # 下へ
    ref = bg_value(mean[bottom:min(h, bottom + band), left:right])
    if ref is not None:
        miss = 0
        for y in range(bottom, h):
            if np.abs(mean[y, left:right] - ref).mean() < tol:
                bottom, miss = y + 1, 0
            else:
                miss += 1
                if miss > cross:
                    break
    # 左へ
    ref = bg_value(mean[top:bottom, max(0, left - band):left])
    if ref is not None:
        miss = 0
        for x in range(left - 1, -1, -1):
            if np.abs(mean[top:bottom, x] - ref).mean() < tol:
                left, miss = x, 0
            else:
                miss += 1
                if miss > cross:
                    break
    # 右へ
    ref = bg_value(mean[top:bottom, right:min(w, right + band)])
    if ref is not None:
        miss = 0
        for x in range(right, w):
            if np.abs(mean[top:bottom, x] - ref).mean() < tol:
                right, miss = x + 1, 0
            else:
                miss += 1
                if miss > cross:
                    break
    return top, bottom, left, right


def estimate_crop(path, samples=120, max_trim=0.30, progress=None):
    """時間方向の分散から、常に静止している外周を削った矩形を推定する。

    手順は2段。まず「時間的に変化するピクセル」の最大連結成分を取って
    本文領域の芯を掴み、次にその外側へ、背景色が一様に続く限り矩形を
    広げてスライドの余白を回収する。

    分散の合計値を行ごとに足す方式は使わない。大きな見出しがある行だけが
    突出し、本文だけの行が相対的に「静的」と判定されて削られるため。
    連結成分にすることで、タスクバーの時計のような小さく孤立した変化も
    自然に落ちる。
    """
    cap = open_video(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if total <= 0 or src_w <= 0:
        cap.release()
        return (0, 0, src_w, src_h)

    idxs = np.unique(np.linspace(0, total - 1, min(samples, total)).astype(int))
    small_w = 480
    small_h = max(1, int(round(small_w * src_h / src_w)))

    acc = None
    acc_sq = None
    count = 0
    for i, fi in enumerate(idxs):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
        ok, frame = cap.read()
        if not ok:
            continue
        g = cv2.cvtColor(cv2.resize(frame, (small_w, small_h)), cv2.COLOR_BGR2GRAY)
        g = g.astype(np.float32)
        if acc is None:
            acc = np.zeros_like(g)
            acc_sq = np.zeros_like(g)
        acc += g
        acc_sq += g * g
        count += 1
        if progress:
            progress((i + 1) / len(idxs))
    cap.release()

    if count < 2:
        return (0, 0, src_w, src_h)

    mean = acc / count
    var = np.maximum(acc_sq / count - mean ** 2, 0.0)

    # 標準偏差5を超えるピクセルを「動いている」とみなす
    active = (var > 25).astype(np.uint8)
    active = cv2.dilate(active, np.ones((9, 9), np.uint8))
    n_labels, _, stats, _ = cv2.connectedComponentsWithStats(active, connectivity=8)
    if n_labels <= 1:
        return (0, 0, src_w, src_h)

    # 最大成分ひとつでは足りない。面積の大きい図形だけが選ばれて、離れた
    # 位置にある文字が範囲から外れる。一定以上の大きさの成分をすべて束ねる。
    areas = stats[1:, cv2.CC_STAT_AREA]
    floor = max(0.05 * float(areas.max()), 0.0005 * small_w * small_h)
    keep = [i + 1 for i, a in enumerate(areas) if a >= floor]
    if not keep:
        return (0, 0, src_w, src_h)
    left = min(int(stats[i, cv2.CC_STAT_LEFT]) for i in keep)
    top = min(int(stats[i, cv2.CC_STAT_TOP]) for i in keep)
    right = max(int(stats[i, cv2.CC_STAT_LEFT]) + int(stats[i, cv2.CC_STAT_WIDTH]) for i in keep)
    bottom = max(int(stats[i, cv2.CC_STAT_TOP]) + int(stats[i, cv2.CC_STAT_HEIGHT]) for i in keep)

    top, bottom, left, right = _grow_to_background(mean, top, bottom, left, right)

    # 削りすぎ防止。各辺の削り量に上限をかける
    top = min(top, int(small_h * max_trim))
    bottom = max(bottom, small_h - int(small_h * max_trim))
    left = min(left, int(small_w * max_trim))
    right = max(right, small_w - int(small_w * max_trim))

    sx = src_w / small_w
    sy = src_h / small_h
    x = int(round(left * sx))
    y = int(round(top * sy))
    w = int(round((right - left) * sx))
    h = int(round((bottom - top) * sy))

    x = max(0, min(x, src_w - 1))
    y = max(0, min(y, src_h - 1))
    w = max(1, min(w, src_w - x))
    h = max(1, min(h, src_h - y))
    return (x, y, w, h)


def extract_slides(path, rect, threshold=0.02, settle=0.4, sample_fps=10,
                   progress=None, should_stop=None):
    """矩形内の変化を検出し、変化が収まって settle 秒静止したフレームを採用する。

    戻り値は [(タイムスタンプ秒, BGR画像), ...]。
    切り替え直後は遷移アニメーションの途中なので、静止を待たずに採ると
    フェード中の半端な画が混ざる。stable_since からの経過で判定している。
    """
    cap = open_video(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    x, y, w, h = rect
    step = max(1, int(round(fps / sample_fps)))
    small_w = 320
    small_h = max(1, int(round(small_w * h / w)))

    prev = None
    pending = None
    stable_since = None
    results = []
    idx = -1

    while True:
        if should_stop and should_stop():
            break
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        if idx % step:
            continue
        if progress and total > 0:
            progress(idx / total)

        ts = idx / fps
        crop = frame[y:y + h, x:x + w]
        if crop.size == 0:
            continue
        small = cv2.cvtColor(cv2.resize(crop, (small_w, small_h)), cv2.COLOR_BGR2GRAY)
        small = cv2.GaussianBlur(small, (5, 5), 0)

        if prev is None:
            prev = small
            pending = (ts, crop.copy())
            stable_since = ts
            continue

        frac = float((cv2.absdiff(small, prev) > 25).mean())
        prev = small

        if frac > threshold:
            stable_since = None
            pending = None
        else:
            if stable_since is None:
                stable_since = ts
                pending = (ts, crop.copy())
            elif pending is not None and ts - stable_since >= settle:
                results.append(pending)
                pending = None

    cap.release()
    return results


def dedupe(frames, cutoff=5):
    """pHash が近いものを取り除く。同じスライドに戻った場合も1枚に畳む。"""
    kept = []
    hashes = []
    for ts, img in frames:
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        hh = imagehash.phash(pil)
        if any(hh - prev <= cutoff for prev in hashes):
            continue
        hashes.append(hh)
        kept.append((ts, img))
    return kept
