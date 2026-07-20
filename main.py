"""slidegrab - 画面録画からスライドを抽出してPNG/PDFに書き出すGUI。"""

import os
import sys

import cv2
from PySide6.QtCore import QPoint, QRect, QSize, Qt, QThread, Signal
from PySide6.QtGui import QColor, QCursor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QFileDialog, QGroupBox, QHBoxLayout, QLabel,
    QListWidget, QListWidgetItem, QMainWindow, QMessageBox, QProgressBar,
    QPushButton, QRadioButton, QSlider, QSpinBox, QVBoxLayout, QWidget,
)

import detect
import export

HANDLE = 8  # 掴み判定の許容幅（表示座標のpx）


def bgr_to_pixmap(img):
    h, w = img.shape[:2]
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888)
    return QPixmap.fromImage(qimg.copy())


def fmt_time(sec):
    return f"{int(sec) // 60:02d}:{int(sec) % 60:02d}"


class PreviewWidget(QWidget):
    """フレーム表示と矩形指定。座標は常に動画の原寸で保持する。

    表示は縮小されるため、矩形を表示座標で持つと拡大率のぶん誤差が乗り、
    数値欄に入れた値と実際の出力がズレる。変換はこのクラスの中だけに閉じる。
    """

    rectChanged = Signal(QRect)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(480, 320)
        self.setMouseTracking(True)
        self._pix = None
        self._native = QSize(0, 0)
        self._rect = QRect()
        self._mode = None
        self._origin = QPoint()
        self._start_rect = QRect()

    def set_native_size(self, w, h):
        self._native = QSize(w, h)

    def set_frame(self, pix):
        self._pix = pix
        self.update()

    def set_rect(self, r):
        self._rect = QRect(r)
        self.update()

    def rect_native(self):
        return QRect(self._rect)

    # --- 座標変換 ---

    def _geom(self):
        if self._native.isEmpty():
            return 1.0, 0, 0
        scale = min(self.width() / self._native.width(),
                    self.height() / self._native.height())
        ox = (self.width() - self._native.width() * scale) / 2
        oy = (self.height() - self._native.height() * scale) / 2
        return scale, ox, oy

    def _to_widget(self, r):
        s, ox, oy = self._geom()
        return QRect(int(r.x() * s + ox), int(r.y() * s + oy),
                     int(r.width() * s), int(r.height() * s))

    def _to_native(self, p):
        s, ox, oy = self._geom()
        if s <= 0:
            return QPoint(0, 0)
        x = int(round((p.x() - ox) / s))
        y = int(round((p.y() - oy) / s))
        x = max(0, min(x, self._native.width()))
        y = max(0, min(y, self._native.height()))
        return QPoint(x, y)

    # --- 描画 ---

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(60, 60, 60))
        if self._pix is None:
            p.setPen(QColor(200, 200, 200))
            p.drawText(self.rect(), Qt.AlignCenter, "動画を開いてください")
            return
        s, ox, oy = self._geom()
        target = QRect(int(ox), int(oy),
                       int(self._native.width() * s), int(self._native.height() * s))
        p.drawPixmap(target, self._pix)

        if self._rect.isNull() or self._rect.isEmpty():
            return
        r = self._to_widget(self._rect)
        shade = QColor(0, 0, 0, 110)
        p.setClipRegion(self.rect())
        for band in (QRect(target.left(), target.top(), target.width(), r.top() - target.top()),
                     QRect(target.left(), r.bottom() + 1, target.width(), target.bottom() - r.bottom()),
                     QRect(target.left(), r.top(), r.left() - target.left(), r.height()),
                     QRect(r.right() + 1, r.top(), target.right() - r.right(), r.height())):
            if band.isValid():
                p.fillRect(band, shade)
        p.setPen(QPen(QColor(255, 220, 0), 1))
        p.drawRect(r)
        p.setBrush(QColor(255, 220, 0))
        for pt in self._handle_points(r):
            p.drawRect(QRect(pt.x() - 3, pt.y() - 3, 6, 6))

    @staticmethod
    def _handle_points(r):
        cx, cy = r.center().x(), r.center().y()
        return [QPoint(r.left(), r.top()), QPoint(cx, r.top()), QPoint(r.right(), r.top()),
                QPoint(r.left(), cy), QPoint(r.right(), cy),
                QPoint(r.left(), r.bottom()), QPoint(cx, r.bottom()), QPoint(r.right(), r.bottom())]

    # --- マウス ---

    def _hit(self, pos):
        if self._rect.isNull() or self._rect.isEmpty():
            return None
        r = self._to_widget(self._rect)
        near = lambda a, b: abs(a - b) <= HANDLE
        left, right = near(pos.x(), r.left()), near(pos.x(), r.right())
        top, bottom = near(pos.y(), r.top()), near(pos.y(), r.bottom())
        in_x = r.left() - HANDLE <= pos.x() <= r.right() + HANDLE
        in_y = r.top() - HANDLE <= pos.y() <= r.bottom() + HANDLE
        if left and top:
            return "tl"
        if right and top:
            return "tr"
        if left and bottom:
            return "bl"
        if right and bottom:
            return "br"
        if left and in_y:
            return "l"
        if right and in_y:
            return "r"
        if top and in_x:
            return "t"
        if bottom and in_x:
            return "b"
        if r.contains(pos):
            # 矩形が全面に近いときに「移動」を返すと、クランプされて動かないうえ
            # 内側から新しい範囲を描き始められなくなる。新規描画を優先する。
            area = self._native.width() * self._native.height()
            if area and self._rect.width() * self._rect.height() >= 0.98 * area:
                return None
            return "move"
        return None

    _CURSORS = {"tl": Qt.SizeFDiagCursor, "br": Qt.SizeFDiagCursor,
                "tr": Qt.SizeBDiagCursor, "bl": Qt.SizeBDiagCursor,
                "l": Qt.SizeHorCursor, "r": Qt.SizeHorCursor,
                "t": Qt.SizeVerCursor, "b": Qt.SizeVerCursor,
                "move": Qt.SizeAllCursor}

    def mousePressEvent(self, e):
        if self._pix is None or e.button() != Qt.LeftButton:
            return
        self._mode = self._hit(e.position().toPoint()) or "new"
        self._origin = self._to_native(e.position().toPoint())
        self._start_rect = QRect(self._rect)
        if self._mode == "new":
            self._rect = QRect(self._origin, self._origin)

    def mouseMoveEvent(self, e):
        pos = e.position().toPoint()
        if self._mode is None:
            self.setCursor(QCursor(self._CURSORS.get(self._hit(pos), Qt.CrossCursor)))
            return
        cur = self._to_native(pos)
        r = QRect(self._start_rect)
        if self._mode == "new":
            self._rect = QRect(self._origin, cur).normalized()
        elif self._mode == "move":
            d = cur - self._origin
            r.translate(d)
            r.moveLeft(max(0, min(r.left(), self._native.width() - r.width())))
            r.moveTop(max(0, min(r.top(), self._native.height() - r.height())))
            self._rect = r
        else:
            if "l" in self._mode:
                r.setLeft(min(cur.x(), r.right() - 1))
            if "r" in self._mode:
                r.setRight(max(cur.x(), r.left() + 1))
            if "t" in self._mode:
                r.setTop(min(cur.y(), r.bottom() - 1))
            if "b" in self._mode:
                r.setBottom(max(cur.y(), r.top() + 1))
            self._rect = r.normalized()
        self._clamp()
        self.update()
        self.rectChanged.emit(self._rect)

    def mouseReleaseEvent(self, _):
        if self._mode is None:
            return
        self._mode = None
        self._clamp()
        if self._rect.width() < 8 or self._rect.height() < 8:
            self._rect = QRect()
        self.update()
        self.rectChanged.emit(self._rect)

    def _clamp(self):
        bounds = QRect(0, 0, self._native.width(), self._native.height())
        self._rect = self._rect.intersected(bounds)


class Worker(QThread):
    """重い処理をUIスレッドから逃がす。"""

    progressed = Signal(int)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, job):
        super().__init__()
        self._job = job
        self._stop = False

    def stop(self):
        self._stop = True

    def run(self):
        try:
            result = self._job(lambda f: self.progressed.emit(int(f * 100)),
                               lambda: self._stop)
            self.done.emit(result)
        except Exception as exc:  # noqa: BLE001 - UIへそのまま伝える
            self.failed.emit(str(exc))


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("slidegrab")
        self.resize(1200, 780)
        self.path = None
        self.duration = 0.0
        self.frames = []
        self.worker = None
        self._syncing = False
        self._build()
        self._update_enabled()

    # --- 組み立て ---

    def _build(self):
        root = QWidget()
        outer = QVBoxLayout(root)

        top = QHBoxLayout()
        self.btn_open = QPushButton("動画を開く")
        self.btn_open.clicked.connect(self.on_open)
        self.lbl_file = QLabel("（未選択）")
        top.addWidget(self.btn_open)
        top.addWidget(self.lbl_file, 1)
        outer.addLayout(top)

        middle = QHBoxLayout()

        left = QVBoxLayout()
        self.preview = PreviewWidget()
        self.preview.rectChanged.connect(self.on_rect_from_preview)
        left.addWidget(self.preview, 1)
        seek = QHBoxLayout()
        self.slider_seek = QSlider(Qt.Horizontal)
        self.slider_seek.setRange(0, 1000)
        self.slider_seek.valueChanged.connect(self.on_seek)
        self.lbl_time = QLabel("00:00 / 00:00")
        seek.addWidget(self.slider_seek, 1)
        seek.addWidget(self.lbl_time)
        left.addLayout(seek)
        middle.addLayout(left, 3)

        right = QVBoxLayout()
        self.lbl_count = QLabel("抽出結果 0枚")
        self.list = QListWidget()
        self.list.setViewMode(QListWidget.IconMode)
        self.list.setIconSize(QSize(160, 120))
        self.list.setGridSize(QSize(180, 160))
        self.list.setResizeMode(QListWidget.Adjust)
        self.list.setMovement(QListWidget.Snap)
        self.list.setDragDropMode(QListWidget.InternalMove)
        right.addWidget(self.lbl_count)
        right.addWidget(self.list, 1)
        right.addWidget(QLabel("チェックを外すと除外／ドラッグで並べ替え"))
        middle.addLayout(right, 2)

        outer.addLayout(middle, 1)

        mode_box = QGroupBox("モード")
        mode_layout = QHBoxLayout(mode_box)
        self.rb_auto = QRadioButton("オート")
        self.rb_manual = QRadioButton("マニュアル")
        self.rb_auto.setChecked(True)
        group = QButtonGroup(self)
        group.addButton(self.rb_auto)
        group.addButton(self.rb_manual)
        self.rb_auto.toggled.connect(self._update_enabled)
        mode_layout.addWidget(self.rb_auto)
        mode_layout.addWidget(self.rb_manual)
        mode_layout.addStretch(1)

        rect_box = QGroupBox("切り抜き範囲（px・動画の原寸基準）")
        rect_layout = QHBoxLayout(rect_box)
        self.spins = {}
        for key, label in (("x", "X"), ("y", "Y"), ("w", "幅"), ("h", "高さ")):
            sp = QSpinBox()
            sp.setRange(0, 100000)
            sp.setSingleStep(1)
            sp.valueChanged.connect(self.on_rect_from_spins)
            self.spins[key] = sp
            rect_layout.addWidget(QLabel(label))
            rect_layout.addWidget(sp)
        self.btn_estimate = QPushButton("範囲を推定")
        self.btn_estimate.clicked.connect(self.on_estimate)
        rect_layout.addWidget(self.btn_estimate)
        rect_layout.addStretch(1)

        param_box = QGroupBox("検出パラメータ")
        param_layout = QHBoxLayout(param_box)
        self.slider_sens = QSlider(Qt.Horizontal)
        self.slider_sens.setRange(1, 100)
        self.slider_sens.setValue(81)
        self.lbl_sens = QLabel()
        self.slider_sens.valueChanged.connect(self._update_param_labels)
        self.slider_settle = QSlider(Qt.Horizontal)
        self.slider_settle.setRange(0, 20)
        self.slider_settle.setValue(4)
        self.lbl_settle = QLabel()
        self.slider_settle.valueChanged.connect(self._update_param_labels)
        param_layout.addWidget(QLabel("感度"))
        param_layout.addWidget(self.slider_sens, 1)
        param_layout.addWidget(self.lbl_sens)
        param_layout.addSpacing(16)
        param_layout.addWidget(QLabel("安定待ち"))
        param_layout.addWidget(self.slider_settle, 1)
        param_layout.addWidget(self.lbl_settle)
        self._update_param_labels()

        action = QHBoxLayout()
        self.btn_extract = QPushButton("抽出実行")
        self.btn_extract.clicked.connect(self.on_extract)
        self.btn_png = QPushButton("PNG保存")
        self.btn_png.clicked.connect(self.on_save_png)
        self.btn_pdf = QPushButton("PDF書き出し")
        self.btn_pdf.clicked.connect(self.on_save_pdf)
        action.addStretch(1)
        for b in (self.btn_extract, self.btn_png, self.btn_pdf):
            action.addWidget(b)

        outer.addWidget(mode_box)
        outer.addWidget(rect_box)
        outer.addWidget(param_box)
        outer.addLayout(action)

        self.progress = QProgressBar()
        self.progress.setVisible(False)
        self.statusBar().addPermanentWidget(self.progress)
        self.setCentralWidget(root)

    def _update_param_labels(self):
        self.lbl_sens.setText(f"しきい値 {self._threshold() * 100:.1f}%")
        self.lbl_settle.setText(f"{self._settle():.1f}秒")

    def _threshold(self):
        return (101 - self.slider_sens.value()) / 1000.0

    def _settle(self):
        return self.slider_settle.value() / 10.0

    def _update_enabled(self):
        has = self.path is not None
        busy = self.worker is not None and self.worker.isRunning()
        manual = self.rb_manual.isChecked()
        self.btn_estimate.setEnabled(has and not busy)
        self.btn_extract.setEnabled(has and not busy)
        self.btn_open.setEnabled(not busy)
        for sp in self.spins.values():
            sp.setEnabled(has and manual and not busy)
        self.preview.setEnabled(has and manual)
        ok = bool(self._selected_frames()) and not busy
        self.btn_png.setEnabled(ok)
        self.btn_pdf.setEnabled(ok)

    # --- 動画 ---

    def on_open(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "動画を選択", "", "動画ファイル (*.mp4 *.mov *.mkv *.avi *.m4v);;すべて (*)")
        if not path:
            return
        try:
            w, h, _fps, _n, dur = detect.video_info(path)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "エラー", str(exc))
            return
        self.path = path
        self.duration = dur
        self.lbl_file.setText(f"{os.path.basename(path)}  ({w}x{h}, {fmt_time(dur)})")
        self.preview.set_native_size(w, h)
        self._set_rect(QRect(0, 0, w, h))
        for key, val in (("x", w), ("y", h), ("w", w), ("h", h)):
            self.spins[key].setMaximum(val)
        self.list.clear()
        self.frames = []
        self.lbl_count.setText("抽出結果 0枚")
        self.slider_seek.setValue(0)
        self.on_seek(0)
        self._update_enabled()

    def on_seek(self, value):
        if not self.path:
            return
        sec = self.duration * value / 1000.0
        self.lbl_time.setText(f"{fmt_time(sec)} / {fmt_time(self.duration)}")
        frame = detect.grab_frame(self.path, sec)
        if frame is not None:
            self.preview.set_frame(bgr_to_pixmap(frame))

    # --- 矩形の双方向同期 ---

    def _set_rect(self, r):
        self._syncing = True
        self.preview.set_rect(r)
        self.spins["x"].setValue(r.x())
        self.spins["y"].setValue(r.y())
        self.spins["w"].setValue(r.width())
        self.spins["h"].setValue(r.height())
        self._syncing = False

    def on_rect_from_preview(self, r):
        if self._syncing:
            return
        self._syncing = True
        self.spins["x"].setValue(r.x())
        self.spins["y"].setValue(r.y())
        self.spins["w"].setValue(r.width())
        self.spins["h"].setValue(r.height())
        self._syncing = False

    def on_rect_from_spins(self):
        if self._syncing:
            return
        self._syncing = True
        self.preview.set_rect(QRect(self.spins["x"].value(), self.spins["y"].value(),
                                    self.spins["w"].value(), self.spins["h"].value()))
        self._syncing = False

    def _current_rect(self):
        r = self.preview.rect_native()
        if r.isNull() or r.width() < 8 or r.height() < 8:
            return None
        return (r.x(), r.y(), r.width(), r.height())

    # --- 処理の実行 ---

    def _run(self, job, on_done):
        self.worker = Worker(job)
        self.worker.progressed.connect(self.progress.setValue)
        self.worker.done.connect(on_done)
        self.worker.failed.connect(self._on_failed)
        self.worker.finished.connect(self._on_finished)
        self.progress.setValue(0)
        self.progress.setVisible(True)
        self._update_enabled()
        self.worker.start()

    def _on_finished(self):
        self.progress.setVisible(False)
        self.worker = None
        self._update_enabled()

    def _on_failed(self, msg):
        self.statusBar().showMessage("失敗しました")
        QMessageBox.critical(self, "エラー", msg)

    def on_estimate(self):
        path = self.path
        self.statusBar().showMessage("範囲を推定中...")
        self._run(lambda prog, stop: detect.estimate_crop(path, progress=prog),
                  self._on_estimated)

    def _on_estimated(self, rect):
        x, y, w, h = rect
        self._set_rect(QRect(x, y, w, h))
        self.statusBar().showMessage(f"推定範囲 X={x} Y={y} 幅={w} 高さ={h}")

    def on_extract(self):
        path = self.path
        thr = self._threshold()
        settle = self._settle()
        auto = self.rb_auto.isChecked()
        rect = self._current_rect()
        if not auto and rect is None:
            QMessageBox.warning(self, "範囲が未指定",
                                "プレビュー上でドラッグするか、数値を入力してください。")
            return

        def job(prog, stop):
            r = rect
            if auto:
                r = detect.estimate_crop(path, progress=lambda f: prog(f * 0.2))
                found = detect.extract_slides(path, r, thr, settle,
                                              progress=lambda f: prog(0.2 + f * 0.8),
                                              should_stop=stop)
            else:
                found = detect.extract_slides(path, r, thr, settle,
                                              progress=prog, should_stop=stop)
            return r, detect.dedupe(found)

        self.statusBar().showMessage("抽出中...")
        self._run(job, self._on_extracted)

    def _on_extracted(self, result):
        rect, frames = result
        x, y, w, h = rect
        self._set_rect(QRect(x, y, w, h))
        self.frames = frames
        self.list.clear()
        for i, (ts, img) in enumerate(frames):
            item = QListWidgetItem(f"{i + 1}  {fmt_time(ts)}")
            item.setIcon(bgr_to_pixmap(img))
            item.setData(Qt.UserRole, i)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked)
            self.list.addItem(item)
        self.lbl_count.setText(f"抽出結果 {len(frames)}枚")
        self.statusBar().showMessage(f"{len(frames)}枚を抽出しました")
        self._update_enabled()

    # --- 書き出し ---

    def _selected_frames(self):
        out = []
        for row in range(self.list.count()):
            item = self.list.item(row)
            if item.checkState() == Qt.Checked:
                out.append(self.frames[item.data(Qt.UserRole)])
        return out

    def on_save_png(self):
        frames = self._selected_frames()
        outdir = QFileDialog.getExistingDirectory(self, "保存先フォルダ")
        if not outdir:
            return
        try:
            n = export.save_pngs(frames, outdir)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "エラー", str(exc))
            return
        self.statusBar().showMessage(f"{n}枚を保存しました: {outdir}")

    def on_save_pdf(self):
        frames = self._selected_frames()
        path, _ = QFileDialog.getSaveFileName(self, "PDFの保存先", "slides.pdf", "PDF (*.pdf)")
        if not path:
            return
        try:
            n = export.save_pdf(frames, path)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "エラー", str(exc))
            return
        self.statusBar().showMessage(f"{n}ページを書き出しました: {path}")

    def closeEvent(self, e):
        if self.worker and self.worker.isRunning():
            self.worker.stop()
            self.worker.wait(3000)
        e.accept()


def main():
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
