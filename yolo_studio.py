# -*- coding: utf-8 -*-
r"""
YOLO 实时识别 —— 桌面窗口版（屏幕识别 / 摄像头识别 / 图片 / 视频 合一）
启动：双击桌面「YOLO实时识别」快捷方式，或运行本文件
快捷键：1 屏幕识别   2 摄像头识别   B 手动框选   T 多目标追踪   S 截图   Q / Esc 退出
作者 / Author: szh20070110-dotcom
联系 / Contact: szh20070110@gaiml.com（如有需要请联系）
"""
import ctypes
import csv
import json
import os
import queue
import shutil
import sys
import threading
import time
import traceback
import zipfile
from collections import Counter, OrderedDict, deque
from ctypes import wintypes
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageGrab, ImageOps, ImageTk
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog, scrolledtext
import yaml

# 打包后的 exe 没有 pip，且 sys.executable 就是本程序；禁止 Ultralytics 自动
# 执行 "python -m pip install ..."（否则会递归拉起本窗口程序）
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

if getattr(sys, "frozen", False):
    # PyInstaller 打包后：__file__ 位于 _internal，数据目录用 exe 所在目录
    HERE = Path(sys.executable).resolve().parent
    RES_DIR = Path(getattr(sys, "_MEIPASS", HERE))
else:
    HERE = Path(__file__).resolve().parent
    RES_DIR = HERE
SNAP_DIR = HERE / "snapshots"
RECORD_DIR = HERE / "records"
RECORD_IMG_DIR = RECORD_DIR / "images"
SETTINGS_PATH = HERE / "yolo_settings.json"
ICON_PATH = RES_DIR / "yolo_icon.ico"
APP_TITLE = "YOLO 实时识别"
MODEL_CHOICES = ["yolo11n.pt", "yolo11s.pt", "yolo11m.pt", "yolo11l.pt", "yolo26n.pt"]
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
TRAIN_ROOT = HERE / "runs" / "train_custom"
EXPORT_ROOT = HERE / "exports"          # 训练完成后自动导出的可移植训练包目录
DATASET_TEMPLATE = HERE / "dataset_template"
TRAIN_IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
LOG_COOLDOWN = 2.0          # 同一来源、同一类别 2 秒内只记一条 CSV
ALARM_COOLDOWN = 2.5        # 报警音最短间隔
AUTO_SHOT_INTERVAL = 1.5    # 自动截图最短间隔
CSV_HEADER = ["时间", "来源", "类别", "置信度", "x1", "y1", "x2", "y2"]
MANUAL_DIR = HERE / "manual_dataset"   # 手动框选保存的训练样本
MANUAL_COLOR = (245, 158, 11)          # 手动框颜色（RGB 琥珀色）
DRAG_COLOR = (56, 189, 248)            # 拖框预览颜色（RGB 天蓝色）
TRACK_TRAIL = 45                       # 每条轨迹最多保留的坐标点数
TRACK_MAX_AGE = 1.5                    # 目标消失超过该秒数后清除其轨迹
TRACK_COLORS = [                       # 轨迹/ID 配色（BGR）
    (71, 99, 255), (83, 200, 0), (246, 182, 41), (40, 202, 255),
    (188, 71, 171), (255, 229, 0), (67, 112, 255), (80, 175, 76),
    (122, 64, 236), (255, 167, 38), (218, 198, 38), (255, 120, 120),
]

TEMPLATE_README = """YOLO 数据集模板使用说明
=======================
1. 把训练图片放进 images/train/ ，验证图片放进 images/val/ （建议按 8:2 划分）。
2. 把标注好的标签文件放进 labels/train/ 和 labels/val/ ，文件名与图片同名，扩展名 .txt。
   每行一个目标，格式为：类别编号  x中心  y中心  宽  高
   （坐标和宽高都是 0~1 之间的小数，相对于图片宽高归一化）
   例如：0 0.512 0.430 0.220 0.360
3. 用记事本打开 data.yaml，把 names 改成你自己的类别名称；
   如果有更多/更少类别，按编号增删。
4. 也可以直接用本软件工具栏的「数据标注」：自动标注 + 手动框选修正，保存后直接选择输出目录训练。
5. 完成后回到「YOLO 实时识别 → 训练模型」，选择本文件夹，软件会自动生成 data.yaml 或检查数据集。
"""

# 配色
BG = "#0f1216"
PANEL = "#171b21"
BORDER = "#262c36"
FG = "#e8ebf0"
MUTED = "#8b93a1"
DARK = "#0b0d11"
ACCENT = "#2563eb"
ACCENT_HOVER = "#1d4ed8"
BTN_BG = "#242a33"
BTN_HOVER = "#313947"
ANNOT_COLORS = [                       # 数据标注框配色（RGB）
    (251, 146, 60), (74, 222, 128), (244, 114, 182), (250, 204, 21),
    (167, 139, 250), (248, 113, 113), (45, 212, 191), (96, 165, 250),
    (253, 186, 116), (163, 230, 53),
]
ANNOT_SELECTED = (56, 189, 248)
ANNOT_NEW = (56, 189, 248)


def make_dpi_aware():
    """统一窗口、截屏、坐标使用的物理像素。"""
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def find_window_rect(title):
    try:
        u = ctypes.windll.user32
        hwnd = u.FindWindowW(None, title)
        if not hwnd:
            return None
        r = wintypes.RECT()
        if u.GetWindowRect(hwnd, ctypes.byref(r)):
            return (r.left, r.top, r.right - r.left, r.bottom - r.top)
    except Exception:
        pass
    return None


def grab_screen_masked(title):
    """截取整屏并把自己窗口的区域涂灰，避免屏幕画面无限套娃。"""
    try:
        import mss
        with mss.MSS() as sct:
            mon = sct.monitors[0]
            g = sct.grab(mon)
            arr = np.frombuffer(g.bgra, dtype=np.uint8).reshape(g.height, g.width, 4).copy()
        rect = find_window_rect(title)
        if rect:
            x, y, w, h = rect
            H, W = arr.shape[:2]
            x0, y0 = max(0, x), max(0, y)
            x1, y1 = min(W, x + w), min(H, y + h)
            if x1 > x0 and y1 > y0:
                arr[y0:y1, x0:x1, :3] = 30
                cv2.putText(arr, "YOLO window", (x0 + 24, min(y0 + 52, y1 - 14)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.95, (170, 180, 195), 2, cv2.LINE_AA)
        return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
    except Exception:
        pass
    img = ImageGrab.grab(all_screens=True)  # PIL RGB
    arr = np.asarray(img).copy()
    rect = find_window_rect(title)
    if rect:
        x, y, w, h = rect
        H, W = arr.shape[:2]
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(W, x + w), min(H, y + h)
        if x1 > x0 and y1 > y0:
            arr[y0:y1, x0:x1] = 30
            cv2.putText(arr, "YOLO window", (x0 + 24, min(y0 + 52, y1 - 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.95, (170, 180, 195), 2, cv2.LINE_AA)
    return arr[:, :, ::-1].copy()  # BGR


class CaptureWorker(threading.Thread):
    """后台采集线程：屏幕 / 摄像头 / 视频持续取帧，只保留最新一帧供主线程推理显示。

    采集与推理/界面显示并行后，屏幕模式和摄像头模式都能稳定在 ~25-30 FPS。
    只在本线程内操作采集设备，不触碰任何 Tk 控件。
    """

    def __init__(self, kind, cap=None, title=None):
        super().__init__(daemon=True)
        self.kind = kind                 # screen / camera / video
        self.cap = cap
        self.title = title
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.frame = None
        self.serial = 0
        self.error = None

    def run(self):
        try:
            if self.kind == "screen":
                self._run_screen()
            else:
                self._run_cap()
        except Exception as e:
            self.error = str(e)
        finally:
            if self.cap is not None:
                try:
                    self.cap.release()
                except Exception:
                    pass

    def _run_screen(self):
        # 优先 DXGI Desktop Duplication（dxcam，非阻塞 grab() 轮询，~几毫秒取帧）；失败时回退 mss
        try:
            import dxcam as _dxcam
            cam = _dxcam.create(output_idx=0, output_color="BGR")
            if cam is not None:
                try:
                    next_t = time.perf_counter()
                    while not self.stop_event.is_set():
                        img = cam.grab()  # 非阻塞：无新帧（静态屏幕）时返回 None
                        if img is None:
                            self.stop_event.wait(0.004)
                            continue
                        arr = img.copy()
                        rect = find_window_rect(self.title)
                        if rect:
                            x, y, w, h = rect
                            H, W = arr.shape[:2]
                            x0, y0 = max(0, x), max(0, y)
                            x1, y1 = min(W, x + w), min(H, y + h)
                            if x1 > x0 and y1 > y0:
                                arr[y0:y1, x0:x1] = 30
                                cv2.putText(arr, "YOLO window", (x0 + 24, min(y0 + 52, y1 - 14)),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.95, (170, 180, 195), 2, cv2.LINE_AA)
                        with self.lock:
                            self.frame = arr
                            self.serial += 1
                        next_t += 0.0166  # 限制到约 60 FPS，省 CPU/GPU
                        wait = next_t - time.perf_counter()
                        if wait > 0:
                            self.stop_event.wait(wait)
                        else:
                            next_t = time.perf_counter()
                finally:
                    try:
                        cam.release()
                    except Exception:
                        pass
                    del cam
                return
        except Exception:
            if self.stop_event.is_set():
                return
        import mss
        sct = mss.MSS()
        mon = sct.monitors[0]
        while not self.stop_event.is_set():
            g = sct.grab(mon)
            arr = np.frombuffer(g.bgra, dtype=np.uint8).reshape(g.height, g.width, 4).copy()
            rect = find_window_rect(self.title)
            if rect:
                x, y, w, h = rect
                H, W = arr.shape[:2]
                x0, y0 = max(0, x), max(0, y)
                x1, y1 = min(W, x + w), min(H, y + h)
                if x1 > x0 and y1 > y0:
                    arr[y0:y1, x0:x1, :3] = 30
                    cv2.putText(arr, "YOLO window", (x0 + 24, min(y0 + 52, y1 - 14)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.95, (170, 180, 195), 2, cv2.LINE_AA)
            bgr = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
            with self.lock:
                self.frame = bgr
                self.serial += 1

    def _run_cap(self):
        cap = self.cap
        fps = 30.0
        if self.kind == "video":
            try:
                v = float(cap.get(cv2.CAP_PROP_FPS) or 0)
                if 1.0 <= v <= 120.0:
                    fps = v
            except Exception:
                pass
        interval = 1.0 / fps if self.kind == "video" else 0.0
        next_t = time.perf_counter()
        fail_count = 0
        while not self.stop_event.is_set():
            if interval > 0:
                now = time.perf_counter()
                if now < next_t:
                    self.stop_event.wait(min(next_t - now, 0.05))
                    continue
                next_t = max(next_t + interval, now - 0.05)
            ok, frame = cap.read()
            if self.stop_event.is_set():
                break
            if not ok or frame is None:
                if self.kind == "video":
                    try:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    except Exception:
                        pass
                    self.stop_event.wait(0.03)
                    continue
                fail_count += 1
                if fail_count >= 3:
                    self.error = "摄像头读取失败"
                    break
                self.stop_event.wait(0.02)
                continue
            fail_count = 0
            with self.lock:
                self.frame = frame
                self.serial += 1

    def latest(self):
        with self.lock:
            return self.frame, self.serial

    def stop(self):
        self.stop_event.set()


def open_camera():
    # MSMF 在多数摄像头上能跑满 30 FPS，DSHOW 只有 10 FPS；优先 MSMF
    cap = cv2.VideoCapture(0, cv2.CAP_MSMF)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)
        return cap
    try:
        cap.release()
    except Exception:
        pass
    return None


def beep_alarm():
    """后台线程播放两段提示音；失败时退回系统提示音。"""
    try:
        import winsound
        try:
            winsound.Beep(1000, 140)
            time.sleep(0.04)
            winsound.Beep(1400, 180)
        except Exception:
            winsound.MessageBeep(winsound.MB_ICONEXCLAMATION)
    except Exception:
        pass


class FlowFrame(tk.Frame):
    """自动换行的工具栏容器：窗口变窄时把放不下的控件流到下一行。

    拖拽窗口边框时用防抖合并重排：只有换行结果真正变化才调用 place/改高度，
    避免每个像素都触发整窗布局造成拖动卡顿。
    """

    def __init__(self, parent, bg=PANEL, hgap=8, vgap=8):
        super().__init__(parent, bg=bg)
        self._items = []
        self._hgap = hgap
        self._vgap = vgap
        self._last_width = -1
        self._reflow_id = None
        self._layout_sig = None
        self._first_layout = True
        self.bind("<Configure>", self._on_configure)
        self.after(30, self._schedule)

    def add(self, widget):
        self._items.append(widget)
        return widget

    def _on_configure(self, event):
        if event.width != self._last_width:
            self._last_width = event.width
            self._schedule()

    def _schedule(self):
        if self._reflow_id is not None:
            try:
                self.after_cancel(self._reflow_id)
            except Exception:
                pass
        delay = 8 if self._first_layout else 70
        self._reflow_id = self.after(delay, self._reflow)

    def _reflow(self):
        self._reflow_id = None
        w = self.winfo_width()
        if w <= 1:
            return
        layout = []
        x = y = row_h = 0
        for widget in self._items:
            try:
                ww, wh = widget.winfo_reqwidth(), widget.winfo_reqheight()
            except Exception:
                continue
            if x > 0 and x + ww > w:
                x = 0
                y += row_h + self._vgap
                row_h = 0
            layout.append((widget, x, y, ww, wh))
            x += ww + self._hgap
            row_h = max(row_h, wh)
        total = (y + row_h) if layout else 0
        sig = (tuple((px, py, ww, wh) for _, px, py, ww, wh in layout), total)
        self._first_layout = False
        if sig == self._layout_sig:
            return
        self._layout_sig = sig
        for widget, px, py, ww, wh in layout:
            widget.place(x=px, y=py, width=ww, height=wh)
        try:
            if int(float(self.cget("height"))) != total:
                self.configure(height=total)
        except Exception:
            pass


class YoloStudio:
    def __init__(self, root):
        self.root = root
        self.root.title(APP_TITLE)
        self.root.configure(bg=BG)
        if ICON_PATH.exists():
            try:
                self.root.iconbitmap(str(ICON_PATH))
            except Exception:
                pass
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.attributes("-topmost", True)

        # 状态
        self.mode = None                 # None / screen / camera / video / image
        self.cap = None
        self._capture = None             # 后台采集线程 CaptureWorker
        self._last_cap_serial = 0
        self.video_name = ""
        self.model = None
        self.model_name = None
        self.model_cache = {}
        self.model_values = list(MODEL_CHOICES)
        self.model_paths = {m: str(HERE / m) if (HERE / m).exists() else m for m in MODEL_CHOICES}
        self.train_dialog = None
        self.class_dialog = None
        self.records_dialog = None
        self.annotation_dialog = None
        self._after_id = None
        self._save_after = None
        self._flash_after = None
        self.alive = True
        self._photo = None
        self.last_annotated = None
        self.fps = 0.0
        self.last_time = time.perf_counter()
        # 类别筛选 / 检测记录 / 报警状态
        self.allowed_classes = None      # None = 全部类别；set() = 全部不显示
        self._class_filters = {}         # {模型名: [允许的类别名...]}
        self._last_log_time = {}         # (来源, 类别) -> 上次写 CSV 的时间
        self._last_alarm_time = 0.0
        self._last_auto_shot = 0.0
        self._reset_session_stats()
        # 多目标追踪 / 轨迹状态
        self._traj = {}                  # {track_id: {"pts": deque[(cx,cy)], "t": 最后出现时间}}
        self._track_warn = ""
        # 响应式布局 / 手动框选状态
        self._status_compact = None
        self._last_stats = None
        self._status_wrap = None
        self._header_narrow = None
        self._resize_after = None
        self.draw_mode = False
        self.manual_dialog = None
        self.manual_boxes = []          # [{"label": str, "box": 归一化(x1,y1,x2,y2), "sample": bool}]
        self._last_manual_label = ""
        self._drag = None               # 拖动框选 {"x0","y0","x1","y1"}（画面像素）
        self._disp_meta = None          # (ox, oy, nw, nh, fw, fh) 画面到控件的映射
        self._base_annotated = None     # 仅 YOLO 结果的底图
        self._raw_frame = None          # 当前原始帧（保存训练样本用）
        self._raw_serial = 0
        self._manual_sample = None      # (serial, stem) 同一帧多个框复用图片
        self._manual_fonts = {}
        self._last_video_size = None
        # 平滑缩放：拖动窗口时暂停取帧、合并重排
        self._last_root_size = None
        self._resize_pause_until = 0.0
        self._resize_idle_after = None
        self._placeholder_wrap_after = None
        self._status_apply_after = None
        self._last_status_w = None
        self._status_rows_state = None

        # 设备
        self.device = "cpu"
        self.device_text = "设备: CPU"
        try:
            import torch
            if torch.cuda.is_available():
                self.device = 0
                self.device_text = "GPU · " + torch.cuda.get_device_name(0)
        except Exception:
            pass

        # 读取上次保存的设置（模型 / 置信度 / 置顶 / 报警 / 类别筛选 / 自定义模型）
        self._load_settings()
        self._build_style()
        self._build_ui()

        sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        w, h = min(1720, sw - 80), min(980, sh - 140)
        x, y = (sw - w) // 2, max(20, (sh - h) // 2 - 20)
        self.root.geometry(f"{w}x{h}+{x}+{y}")
        self.root.minsize(720, 520)
        try:
            self.root.attributes("-topmost", bool(self.top_var.get()))
        except Exception:
            pass

        self._bind_keys()
        self.root.bind("<Configure>", self._on_root_configure, add="+")
        self._show_placeholder()
        # 启动后自动开始屏幕识别
        self.root.after(500, self.start_screen)

    # ---------- UI ----------
    def _build_style(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure(".", background=BG, foreground=FG, font=("Microsoft YaHei UI", 10))
        style.configure("TButton", background=BTN_BG, foreground=FG, borderwidth=0,
                        focusthickness=0, padding=(14, 8), font=("Microsoft YaHei UI", 10))
        style.map("TButton",
                  background=[("pressed", "#1b212a"), ("active", BTN_HOVER), ("disabled", "#1a1f26")],
                  foreground=[("disabled", "#5b6472")])
        style.configure("Accent.TButton", background=ACCENT, foreground="#ffffff",
                        font=("Microsoft YaHei UI", 10, "bold"))
        style.map("Accent.TButton",
                  background=[("pressed", ACCENT_HOVER), ("active", "#3b82f6")],
                  foreground=[("pressed", "#ffffff"), ("active", "#ffffff")])
        style.configure("Train.TButton", background="#7c3aed", foreground="#ffffff",
                        font=("Microsoft YaHei UI", 10, "bold"))
        style.map("Train.TButton",
                  background=[("pressed", "#6d28d9"), ("active", "#8b5cf6"), ("disabled", "#2b2440")],
                  foreground=[("disabled", "#77738f")])
        style.configure("Draw.TButton", background="#b45309", foreground="#ffffff",
                        font=("Microsoft YaHei UI", 10, "bold"))
        style.map("Draw.TButton",
                  background=[("pressed", "#92400e"), ("active", "#d97706")],
                  foreground=[("pressed", "#ffffff"), ("active", "#ffffff")])
        style.configure("DrawOn.TButton", background="#f59e0b", foreground="#111827",
                        font=("Microsoft YaHei UI", 10, "bold"))
        style.map("DrawOn.TButton",
                  background=[("pressed", "#d97706"), ("active", "#fbbf24")],
                  foreground=[("pressed", "#111827"), ("active", "#111827")])
        style.configure("Small.TButton", background=BTN_BG, foreground=FG, borderwidth=0,
                        focusthickness=0, padding=(10, 5), font=("Microsoft YaHei UI", 9))
        style.map("Small.TButton",
                  background=[("pressed", "#1b212a"), ("active", BTN_HOVER), ("disabled", "#1a1f26")],
                  foreground=[("disabled", "#5b6472")])
        style.configure("AccentSm.TButton", background=ACCENT, foreground="#ffffff",
                        padding=(12, 5), font=("Microsoft YaHei UI", 9, "bold"))
        style.map("AccentSm.TButton",
                  background=[("pressed", ACCENT_HOVER), ("active", "#3b82f6"), ("disabled", "#1f2b45")],
                  foreground=[("disabled", "#6b7896")])
        style.configure("Train.Horizontal.TProgressbar", troughcolor=BTN_BG, background="#8b5cf6",
                        bordercolor=BORDER, lightcolor="#8b5cf6", darkcolor="#8b5cf6", thickness=12)
        style.configure("TCombobox", fieldbackground=BTN_BG, background=BTN_BG,
                        foreground=FG, arrowcolor=FG, bordercolor=BORDER,
                        lightcolor=BORDER, darkcolor=BORDER, padding=4)
        style.map("TCombobox",
                  fieldbackground=[("readonly", BTN_BG)],
                  foreground=[("readonly", FG)],
                  selectbackground=[("readonly", BTN_BG)],
                  selectforeground=[("readonly", FG)])
        style.configure("TScale", background=PANEL, troughcolor=BTN_BG, bordercolor=PANEL)
        style.configure("TCheckbutton", background=PANEL, foreground=FG,
                        font=("Microsoft YaHei UI", 10))
        style.map("TCheckbutton", background=[("active", PANEL)], foreground=[("active", FG)])
        style.configure("Header.Horizontal.TScale", background=BG, troughcolor=BTN_BG, bordercolor=BG)
        style.configure("Header.TCheckbutton", background=BG, foreground=FG,
                        font=("Microsoft YaHei UI", 10))
        style.map("Header.TCheckbutton", background=[("active", BG)], foreground=[("active", FG)])
        self.root.option_add("*TCombobox*Listbox.background", BTN_BG)
        self.root.option_add("*TCombobox*Listbox.foreground", FG)
        self.root.option_add("*TCombobox*Listbox.selectBackground", ACCENT)
        self.root.option_add("*TCombobox*Listbox.selectForeground", "#ffffff")
        self.root.option_add("*TCombobox*Listbox.font", ("Microsoft YaHei UI", 10))

    def _build_ui(self):
        # 顶栏：第一行 标题 + 设备徽标；第二行 模型 / 置信度 / 置顶（窄窗口也不挤）
        header = tk.Frame(self.root, bg=BG)
        header.pack(fill=tk.X, padx=18, pady=(14, 0))
        top = tk.Frame(header, bg=BG)
        top.pack(fill=tk.X)
        self._title_label = tk.Label(top, text="YOLO 实时识别", bg=BG, fg=FG,
                                     font=("Microsoft YaHei UI", 18, "bold"))
        self._title_label.pack(side=tk.LEFT)
        badge = self.device_text
        if badge.startswith("GPU · "):
            badge = "GPU · " + (badge[len("GPU · "):]
                                .replace("NVIDIA ", "").replace("GeForce ", "")
                                .replace(" Laptop GPU", " Laptop"))
        self._badge_label = tk.Label(top, text=badge, bg="#15233c", fg="#7dd3fc",
                                     font=("Microsoft YaHei UI", 10), padx=12, pady=5)
        self._badge_label.pack(side=tk.RIGHT)
        self._subtitle_label = tk.Label(top, text="屏幕 · 摄像头 · 图片 · 视频", bg=BG, fg=MUTED,
                                        font=("Microsoft YaHei UI", 10))
        self._subtitle_label.pack(side=tk.LEFT, padx=(14, 0), pady=(8, 0), after=self._title_label)
        top.bind("<Configure>", self._on_header_configure)

        right = tk.Frame(header, bg=BG)
        right.pack(fill=tk.X, pady=(8, 0))
        tk.Label(right, text="模型", bg=BG, fg=MUTED,
                 font=("Microsoft YaHei UI", 10)).pack(side=tk.LEFT, padx=(0, 6))
        self.model_var = tk.StringVar(value=self._saved_model)
        self.model_combo = ttk.Combobox(right, textvariable=self.model_var,
                                        values=self.model_values, width=13,
                                        state="readonly", font=("Microsoft YaHei UI", 10))
        self.model_combo.pack(side=tk.LEFT)
        self.model_combo.bind("<<ComboboxSelected>>", self._on_model_selected)
        tk.Label(right, text="置信度", bg=BG, fg=MUTED,
                 font=("Microsoft YaHei UI", 10)).pack(side=tk.LEFT, padx=(14, 4))
        self.conf_var = tk.DoubleVar(value=self._saved_conf)
        self.conf_scale = ttk.Scale(right, from_=0.05, to=0.95, orient=tk.HORIZONTAL,
                                    variable=self.conf_var, length=110, command=self._on_conf,
                                    style="Header.Horizontal.TScale")
        self.conf_scale.pack(side=tk.LEFT, padx=(0, 4))
        self.conf_label = tk.Label(right, text=f"{self._saved_conf:.2f}", bg=BG, fg=FG, width=4,
                                   anchor="w", font=("Consolas", 10))
        self.conf_label.pack(side=tk.LEFT)
        self.top_var = tk.BooleanVar(value=self._saved_topmost)
        self.top_check = ttk.Checkbutton(right, text="置顶", variable=self.top_var,
                                         style="Header.TCheckbutton",
                                         command=self._toggle_topmost)
        self.top_check.pack(side=tk.LEFT, padx=(8, 0))

        # 工具栏：FlowFrame 自动换行，窄窗口下按钮不会被裁掉
        bar = tk.Frame(self.root, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)
        bar.pack(fill=tk.X, padx=18, pady=(12, 10))
        self.flow = FlowFrame(bar, bg=PANEL, hgap=6, vgap=8)
        self.flow.pack(fill=tk.X, padx=12, pady=10)
        self.flow.add(ttk.Button(self.flow, text="屏幕识别", style="Accent.TButton",
                                 command=self.start_screen))
        self.flow.add(ttk.Button(self.flow, text="摄像头识别", style="Accent.TButton",
                                 command=self.start_camera))
        self.flow.add(ttk.Button(self.flow, text="打开图片 / 视频…",
                                 command=self.open_file))
        self.flow.add(ttk.Button(self.flow, text="训练模型", style="Train.TButton",
                                 command=self.open_train))
        self.flow.add(ttk.Button(self.flow, text="数据标注", command=self.open_annotation))
        self.manual_btn = ttk.Button(self.flow, text="手动框选", style="Draw.TButton",
                                     command=self.toggle_draw_mode)
        self.flow.add(self.manual_btn)
        self.flow.add(ttk.Button(self.flow, text="截图", command=self.snapshot))
        self.flow.add(ttk.Button(self.flow, text="停止", command=self.stop_clicked))
        self.class_btn = ttk.Button(self.flow, text="类别: 全部", width=11,
                                    command=self.open_class_filter)
        self.flow.add(self.class_btn)
        self.track_var = tk.BooleanVar(value=self._saved_track)
        self.track_check = ttk.Checkbutton(self.flow, text="追踪", variable=self.track_var,
                                           style="TCheckbutton", command=self._on_track_toggle)
        self.flow.add(self.track_check)
        self.alarm_var = tk.BooleanVar(value=self._saved_alarm)
        self.alarm_check = ttk.Checkbutton(self.flow, text="报警", variable=self.alarm_var,
                                           style="TCheckbutton", command=self._on_alarm_toggle)
        self.flow.add(self.alarm_check)
        self.records_btn = ttk.Button(self.flow, text="检测记录", command=self.open_records)
        self.flow.add(self.records_btn)
        self.auto_record_var = tk.BooleanVar(value=self._saved_auto_record)

        # 状态栏（先占住底部，再让视频区域撑满剩余空间）；窄窗口自动换成两行
        status_bar = tk.Frame(self.root, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)
        status_bar.pack(side=tk.BOTTOM, fill=tk.X, padx=18, pady=(0, 14))
        status_bar.grid_columnconfigure(0, weight=1)
        status_bar.grid_rowconfigure(0, weight=0)
        self.status_var = tk.StringVar(value="就绪")
        self.stats_var = tk.StringVar(value="")
        self.status_label = tk.Label(status_bar, textvariable=self.status_var, bg=PANEL, fg=MUTED,
                                     font=("Microsoft YaHei UI", 10), anchor="w", justify="left")
        self.stats_label = tk.Label(status_bar, textvariable=self.stats_var, bg=PANEL, fg=FG,
                                    font=("Consolas", 10), anchor="e", justify="right")
        self._status_bar = status_bar
        status_bar.bind("<Configure>", self._on_status_configure)

        # 视频区域
        self.video_box = tk.Frame(self.root, bg=DARK, highlightbackground=BORDER, highlightthickness=1)
        self.video_box.pack(fill=tk.BOTH, expand=True, padx=18, pady=(0, 10))
        self.video_label = tk.Label(self.video_box, bg=DARK, fg=MUTED,
                                    font=("Microsoft YaHei UI", 14), justify="center")
        self.video_label.pack(fill=tk.BOTH, expand=True)
        # 鼠标：手动框选 / 双击截图 / 右键移除
        self.video_label.bind("<ButtonPress-1>", self._on_video_press)
        self.video_label.bind("<B1-Motion>", self._on_video_drag)
        self.video_label.bind("<ButtonRelease-1>", self._on_video_release)
        self.video_label.bind("<Double-Button-1>", self._on_video_double_click)
        self.video_label.bind("<Button-3>", self._on_video_right_click)
        self.video_label.bind("<Configure>", self._on_video_configure)

    # ---------- 响应式布局 ----------
    def _on_root_configure(self, event):
        """只有窗口宽高真的变了才判定为缩放；拖动标题栏移动窗口不触发暂停。"""
        if event.widget is not self.root:
            return
        size = (event.width, event.height)
        if size == self._last_root_size:
            return
        self._last_root_size = size
        # 拖动改窗口大小时短暂暂停取帧/推理，让 Tk 主线程优先处理重绘
        self._resize_pause_until = time.monotonic() + 0.18
        if self._resize_idle_after is not None:
            try:
                self.root.after_cancel(self._resize_idle_after)
            except Exception:
                pass
        self._resize_idle_after = self.root.after(230, self._on_resize_idle)

    def _on_resize_idle(self):
        self._resize_idle_after = None
        self._resize_pause_until = 0.0

    def _on_header_configure(self, event):
        narrow = event.width < 820
        if narrow == self._header_narrow:
            return
        self._header_narrow = narrow
        try:
            if narrow:
                self._subtitle_label.pack_forget()
            else:
                self._subtitle_label.pack(side=tk.LEFT, padx=(14, 0), pady=(8, 0),
                                          after=self._title_label)
        except Exception:
            pass

    def _on_status_configure(self, event):
        w = event.width
        if w == self._last_status_w:
            return
        self._last_status_w = w
        if self._status_apply_after is not None:
            try:
                self.root.after_cancel(self._status_apply_after)
            except Exception:
                pass
        self._status_apply_after = self.root.after(70, lambda: self._apply_status_width(w))

    def _apply_status_width(self, w):
        self._status_apply_after = None
        # 状态文字较长，窄于 1340 时换成两行，避免左侧状态被右侧统计挤压截断
        compact = w < 1340
        wraplength = max(200, w - 28) if compact else 0
        try:
            changed_mode = (compact != self._status_compact)
            old_wrap = self._status_wrap or 0
            if not changed_mode and abs(wraplength - old_wrap) < 24:
                return
            self._status_compact = compact
            self._status_wrap = wraplength
            self.stats_label.configure(
                wraplength=wraplength,
                justify="left" if compact else "right",
                anchor="w" if compact else "e")
            if changed_mode:
                self.status_label.grid_forget()
                self.stats_label.grid_forget()
                if compact:
                    self.status_label.grid(row=0, column=0, sticky="w", padx=12, pady=(6, 0))
                    self.stats_label.grid(row=1, column=0, sticky="w", padx=12, pady=(0, 6))
                else:
                    self.status_label.grid(row=0, column=0, sticky="w", padx=12, pady=7)
                    self.stats_label.grid(row=0, column=1, sticky="e", padx=12, pady=7)
                if self._last_stats is not None:
                    self.stats_var.set(self._format_stats_line())
            self._status_rows_state = None
            self._refresh_status_rows()
        except Exception:
            pass

    def _format_stats_line(self):
        st = getattr(self, "_last_stats", None)
        if not st:
            return ""
        fps_txt, n, cls_txt, ms, src_label = st
        if self._status_compact:
            c = f" | {cls_txt}" if cls_txt else ""
            return (f"FPS {fps_txt} | 目标 {n}{c}\n"
                    f"推理 {ms:.0f} ms | 源: {src_label} | {self.model_name}")
        c = f"   |   {cls_txt}" if cls_txt else ""
        return (f"FPS {fps_txt}   |   目标 {n}{c}   |   推理 {ms:.0f} ms   |   "
                f"源: {src_label}   |   {self.model_name}")

    def _refresh_status_rows(self):
        """窄窗口下统计为空时收起第二行，避免状态栏留一大块空白。"""
        try:
            empty = not self.stats_var.get().strip()
            state = (bool(self._status_compact), empty)
            if state == self._status_rows_state:
                return
            self._status_rows_state = state
            if self._status_compact:
                if empty:
                    self.stats_label.grid_remove()
                    self.status_label.grid_configure(pady=(6, 6))
                else:
                    self.stats_label.grid()
                    self.status_label.grid_configure(pady=(6, 0))
            else:
                self.stats_label.grid()
                self.status_label.grid_configure(pady=7)
        except Exception:
            pass

    def _bind_keys(self):
        self.root.bind_all("<KeyPress-1>", lambda e: self._hotkey_ok() and self.start_screen())
        self.root.bind_all("<KeyPress-2>", lambda e: self._hotkey_ok() and self.start_camera())
        self.root.bind_all("<KeyPress-b>", lambda e: self._hotkey_ok(allow_draw=True) and self.toggle_draw_mode())
        self.root.bind_all("<KeyPress-B>", lambda e: self._hotkey_ok(allow_draw=True) and self.toggle_draw_mode())
        self.root.bind_all("<KeyPress-s>", lambda e: self._hotkey_ok() and self.snapshot())
        self.root.bind_all("<KeyPress-S>", lambda e: self._hotkey_ok() and self.snapshot())
        self.root.bind_all("<KeyPress-t>", lambda e: self._hotkey_ok() and self.toggle_track())
        self.root.bind_all("<KeyPress-T>", lambda e: self._hotkey_ok() and self.toggle_track())
        self.root.bind_all("<KeyPress-q>", lambda e: self._hotkey_ok() and self.on_close())
        self.root.bind_all("<KeyPress-Q>", lambda e: self._hotkey_ok() and self.on_close())
        self.root.bind_all("<Escape>", self._on_escape)

    def _on_escape(self):
        if self.draw_mode:
            self.toggle_draw_mode(force_off=True)
            return "break"
        try:
            if self._hotkey_ok():
                self.on_close()
        except Exception:
            pass
        return "break"

    def _hotkey_ok(self, allow_draw=False):
        """在输入框打字 / 弹窗打开时，不触发全局快捷键。"""
        if self.draw_mode and not allow_draw:
            return False
        for attr in ("train_dialog", "class_dialog", "records_dialog", "manual_dialog",
                     "annotation_dialog"):
            dlg = getattr(self, attr, None)
            try:
                if dlg is not None and dlg.winfo_exists():
                    return False
            except Exception:
                pass
        try:
            w = self.root.focus_get()
            if w is not None and w.winfo_class() in (
                    "Entry", "TEntry", "Text", "Spinbox", "TSpinbox", "TCombobox", "Listbox"):
                return False
        except Exception:
            pass
        return True

    # ---------- 设置持久化 ----------
    def _load_settings(self):
        self._saved_model = "yolo11n.pt"
        self._saved_conf = 0.25
        self._saved_topmost = True
        self._saved_alarm = False
        self._saved_auto_record = False
        self._saved_track = False
        self._saved_annot_out = str(HERE / "annotated_dataset")
        data = {}
        try:
            if SETTINGS_PATH.exists():
                data = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    data = {}
        except Exception:
            data = {}
        cm = data.get("custom_models")
        if isinstance(cm, dict):
            for disp, p in cm.items():
                if not isinstance(disp, str) or not isinstance(p, str):
                    continue
                if disp in MODEL_CHOICES or disp in self.model_paths:
                    continue
                try:
                    if Path(p).exists():
                        self.model_paths[disp] = p
                        if disp not in self.model_values:
                            self.model_values.append(disp)
                except Exception:
                    pass
        model = data.get("model")
        if isinstance(model, str) and model in self.model_values:
            self._saved_model = model
        try:
            self._saved_conf = min(0.95, max(0.05, float(data.get("conf", 0.25))))
        except Exception:
            pass
        self._saved_topmost = bool(data.get("topmost", True))
        self._saved_alarm = bool(data.get("alarm", False))
        self._saved_auto_record = bool(data.get("auto_record", False))
        self._saved_track = bool(data.get("track", False))
        ao = data.get("annot_out")
        if isinstance(ao, str) and ao.strip():
            self._saved_annot_out = ao.strip()
        cf = data.get("class_filters")
        if isinstance(cf, dict):
            for k, v in cf.items():
                if isinstance(k, str) and isinstance(v, list):
                    self._class_filters[k] = [str(n) for n in v]

    def _collect_settings(self):
        custom = {k: v for k, v in self.model_paths.items() if k not in MODEL_CHOICES}
        return {
            "model": self.model_var.get(),
            "conf": round(float(self.conf_var.get()), 2),
            "topmost": bool(self.top_var.get()),
            "alarm": bool(self.alarm_var.get()),
            "auto_record": bool(self.auto_record_var.get()),
            "track": bool(self.track_var.get()),
            "annot_out": getattr(self, "_saved_annot_out", str(HERE / "annotated_dataset")),
            "class_filters": self._class_filters,
            "custom_models": custom,
        }

    def _save_settings_now(self):
        self._save_after = None
        try:
            data = self._collect_settings()
            tmp = SETTINGS_PATH.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(SETTINGS_PATH)
            return True
        except Exception:
            return False

    def _schedule_save(self, delay=400):
        if not self.alive:
            return
        if self._save_after is not None:
            try:
                self.root.after_cancel(self._save_after)
            except Exception:
                pass
        try:
            self._save_after = self.root.after(delay, self._save_settings_now)
        except Exception:
            self._save_after = None

    def _on_conf(self, val):
        try:
            self.conf_label.configure(text=f"{float(val):.2f}")
        except Exception:
            pass
        self._schedule_save()

    def _on_model_selected(self, event=None):
        self.set_status(f"已选择模型 {self.model_var.get()}，下一帧生效")
        self._schedule_save(50)

    def _toggle_topmost(self):
        try:
            self.root.attributes("-topmost", bool(self.top_var.get()))
        except Exception:
            pass
        self._schedule_save()

    def _on_alarm_toggle(self):
        self._save_settings_now()
        self.set_status("报警提示音: 开" if self.alarm_var.get() else "报警提示音: 关")

    def _on_auto_record_toggle(self):
        self._save_settings_now()
        self.set_status("自动保存检测截图: 开" if self.auto_record_var.get() else "自动保存检测截图: 关")

    # ---------- 多目标追踪 / 轨迹 ----------
    def _on_track_toggle(self):
        self._save_settings_now()
        self._reset_tracker()
        if self.track_var.get():
            self.set_status("多目标追踪: 开（ByteTrack + 轨迹绘制，T 键可切换）")
        else:
            self.set_status("多目标追踪: 已关闭")
        # 图片模式没有连续帧，重新处理当前图片以便立刻显示/清除轨迹
        if self.mode == "image" and self._raw_frame is not None:
            label = self._last_stats[4] if self._last_stats else "图片"
            try:
                self._infer_and_show(self._raw_frame.copy(), label)
            except Exception as e:
                self.set_status(f"追踪刷新失败: {e}")

    def toggle_track(self):
        self.track_var.set(not bool(self.track_var.get()))
        self._on_track_toggle()

    def _reset_tracker(self):
        """清空轨迹历史与 Ultralytics/ByteTrack 内部状态，让新来源/再次开启时 ID 从 1 开始。"""
        self._traj.clear()
        m = getattr(self, "model", None)
        pred = getattr(m, "predictor", None) if m is not None else None
        if pred is not None:
            try:
                pred.trackers = []
            except Exception:
                pass

    def _prune_trails(self, now):
        dead = [tid for tid, rec in self._traj.items() if now - rec["t"] > TRACK_MAX_AGE]
        for tid in dead:
            self._traj.pop(tid, None)

    def _update_trails(self, r, now):
        """把本帧跟踪结果并入轨迹；返回 (ids, xyxy) 或 None（没有 ID 信息时）。"""
        boxes = r.boxes
        ids = None
        xyxy = None
        if boxes is not None and len(boxes) > 0:
            try:
                if getattr(boxes, "id", None) is not None:
                    ids = [int(v) for v in boxes.id.int().cpu().tolist()]
                xywh = boxes.xywh.cpu().tolist()
                xyxy = boxes.xyxy.cpu().tolist()
            except Exception:
                ids, xyxy, xywh = None, None, []
            if ids is not None:
                for i, tid in enumerate(ids):
                    if i >= len(xywh):
                        break
                    cx, cy = float(xywh[i][0]), float(xywh[i][1])
                    rec = self._traj.get(tid)
                    if rec is None:
                        rec = {"pts": deque(maxlen=TRACK_TRAIL), "t": now}
                        self._traj[tid] = rec
                    rec["t"] = now
                    pts = rec["pts"]
                    if not pts or abs(pts[-1][0] - cx) + abs(pts[-1][1] - cy) >= 2.0:
                        pts.append((cx, cy))
        self._prune_trails(now)
        return (ids, xyxy) if ids is not None else None

    def _draw_trails(self, frame, track_info):
        """在原始帧副本上画轨迹折线与 #ID 标签，随后再交给 YOLO 画检测框。"""
        if not self._traj:
            return frame
        img = frame.copy()
        H, W = img.shape[:2]
        for tid, rec in self._traj.items():
            pts = rec["pts"]
            if len(pts) < 2:
                continue
            color = TRACK_COLORS[(int(tid) - 1) % len(TRACK_COLORS)]
            arr = np.array(pts, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(img, [arr], False, (15, 15, 15), 4, cv2.LINE_AA)
            cv2.polylines(img, [arr], False, color, 2, cv2.LINE_AA)
            ex, ey = int(pts[-1][0]), int(pts[-1][1])
            cv2.circle(img, (ex, ey), 5, (15, 15, 15), -1, cv2.LINE_AA)
            cv2.circle(img, (ex, ey), 4, color, -1, cv2.LINE_AA)
        ids, xyxy = track_info
        for tid, bb in zip(ids, xyxy):
            color = TRACK_COLORS[(int(tid) - 1) % len(TRACK_COLORS)]
            text = f"#{int(tid)}"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            bw, bh = tw + 12, th + 10
            tx = int(bb[2]) - bw
            tx = max(0, min(W - bw, tx))
            ty = int(bb[1])
            if ty + bh > H:
                ty = max(0, int(bb[3]) - bh)
            cv2.rectangle(img, (tx, ty), (tx + bw, ty + bh), color, -1)
            cv2.putText(img, text, (tx + 6, ty + th + 4), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (15, 15, 15), 2, cv2.LINE_AA)
        return img

    # ---------- 类别筛选 ----------
    def _class_names(self):
        names = getattr(self.model, "names", None) if self.model is not None else None
        if not names:
            return {}
        if isinstance(names, dict):
            return {int(k): str(v) for k, v in names.items()}
        return {i: str(v) for i, v in enumerate(names)}

    def _apply_model_filter(self, name):
        names = self._class_names()
        valid = set(names.values())
        if not valid:
            self.allowed_classes = None
        else:
            stored = self._class_filters.get(name)
            if stored is None:
                self.allowed_classes = None
            elif len(stored) == 0:
                self.allowed_classes = set()
            else:
                sel = valid.intersection(stored)
                self.allowed_classes = sel if sel else None
        self._update_class_btn()

    def _update_class_btn(self):
        btn = getattr(self, "class_btn", None)
        if btn is None:
            return
        names = self._class_names()
        total = len(set(names.values()))
        if self.allowed_classes is None or total == 0:
            txt = "类别: 全部"
        else:
            sel = len(set(names.values()).intersection(self.allowed_classes))
            txt = f"类别: {sel}/{total}"
        try:
            btn.configure(text=txt)
        except Exception:
            pass

    def set_class_filter(self, selected):
        names = self._class_names()
        valid = set(names.values())
        sel = set(selected).intersection(valid)
        if len(sel) >= len(valid):
            self.allowed_classes = None
            self._class_filters.pop(self.model_name, None)
            msg = f"类别筛选: 全部类别（{len(valid)}）"
        else:
            self.allowed_classes = sel
            self._class_filters[self.model_name] = sorted(sel)
            msg = ("类别筛选: 未选择任何类别（不显示目标）" if not sel
                   else f"类别筛选: 已选 {len(sel)}/{len(valid)} 类")
        self._update_class_btn()
        self._save_settings_now()
        self.set_status(msg)

    def open_class_filter(self):
        dlg = self.class_dialog
        try:
            if dlg is not None and dlg.winfo_exists():
                dlg.lift()
                dlg.focus_force()
                return
        except Exception:
            pass
        want = (self.model_var.get() or "yolo11n.pt").strip()
        if self.model is None or self.model_name != want:
            if not self._load_model(want):
                return
        self.class_dialog = ClassFilterDialog(self)

    # ---------- 检测记录 / 报警 ----------
    def _reset_session_stats(self):
        self.session_frames = 0
        self.session_hit_frames = 0
        self.session_boxes = 0
        self.session_class_counts = {}

    def open_records(self):
        dlg = self.records_dialog
        try:
            if dlg is not None and dlg.winfo_exists():
                dlg.lift()
                dlg.focus_force()
                return
        except Exception:
            pass
        self.records_dialog = RecordsDialog(self)

    # ---------- 基础 ----------
    def set_status(self, text):
        self.status_var.set(text)

    # ---------- 手动框选 ----------
    def toggle_draw_mode(self, force_off=False):
        btn = getattr(self, "manual_btn", None)
        if btn is None:
            return
        if force_off and not self.draw_mode:
            return
        if not self.draw_mode:
            if self._disp_meta is None or self._base_annotated is None:
                self.set_status("先开始识别或打开图片 / 视频，再点「手动框选」")
                return
            self.draw_mode = True
            try:
                btn.configure(text="框选中…", style="DrawOn.TButton")
                self.video_label.configure(cursor="crosshair")
            except Exception:
                pass
            self.set_status("手动框选：在画面上按住左键拖动；Esc 退出，右键移除最后一个框")
        else:
            self.draw_mode = False
            self._drag = None
            try:
                btn.configure(text="手动框选", style="Draw.TButton")
                self.video_label.configure(cursor="")
            except Exception:
                pass
            self._redraw_current()
            self.set_status("已退出框选模式")

    def _widget_to_frame(self, wx, wy):
        """控件坐标 → 画面像素坐标（落在画面外返回 None）。"""
        meta = self._disp_meta
        if not meta:
            return None
        ox, oy, nw, nh, fw, fh = meta
        if wx < ox or wy < oy or wx > ox + nw or wy > oy + nh:
            return None
        fx = (wx - ox) * fw / max(1, nw)
        fy = (wy - oy) * fh / max(1, nh)
        return (max(0, min(fw, int(round(fx)))), max(0, min(fh, int(round(fy)))))

    def _drag_to_frame(self, wx, wy, clamp=True):
        meta = self._disp_meta
        if not meta:
            return None
        p = self._widget_to_frame(wx, wy)
        if p is not None or not clamp:
            return p
        ox, oy, nw, nh, fw, fh = meta
        fx = (wx - ox) * fw / max(1, nw)
        fy = (wy - oy) * fh / max(1, nh)
        return (max(0, min(fw, int(round(fx)))), max(0, min(fh, int(round(fy)))))

    def _on_video_press(self, event):
        if not self.draw_mode or self._base_annotated is None:
            return
        p = self._widget_to_frame(event.x, event.y)
        if p is None:
            return
        self._drag = {"x0": p[0], "y0": p[1], "x1": p[0], "y1": p[1]}
        self._redraw_current()

    def _on_video_drag(self, event):
        if not self.draw_mode or self._drag is None:
            return
        p = self._drag_to_frame(event.x, event.y)
        if p is None:
            return
        self._drag["x1"], self._drag["y1"] = p
        self._redraw_current()

    def _on_video_release(self, event):
        if not self.draw_mode or self._drag is None:
            return
        d = self._drag
        p = self._drag_to_frame(event.x, event.y)
        if p is not None:
            d["x1"], d["y1"] = p
        x1, x2 = sorted((d["x0"], d["x1"]))
        y1, y2 = sorted((d["y0"], d["y1"]))
        self._drag = None
        if (x2 - x1) < 5 or (y2 - y1) < 5:
            self._redraw_current()
            self.set_status("框选太小，已忽略：请按住左键拖出一个更大的框")
            return
        self._redraw_current()
        self.open_manual_dialog((x1, y1, x2, y2))

    def _on_video_double_click(self, event):
        if self.draw_mode:
            return
        self.snapshot()

    def _on_video_right_click(self, event):
        if not self.draw_mode:
            return
        if self._drag is not None:
            self._drag = None
            self._redraw_current()
            self.set_status("已取消本次框选")
            return
        if self.manual_boxes:
            self.manual_boxes.pop()
            self._redraw_current()
            self.set_status(f"已移除一个手动框，剩余 {len(self.manual_boxes)} 个")
        else:
            self.set_status("当前没有手动框；按住左键拖动可添加")

    def _on_video_configure(self, event):
        if self.mode is None:
            # 占位提示文字：防抖后按新宽度换行，避免拖动时每个像素都重排文字
            if self._placeholder_wrap_after is not None:
                try:
                    self.root.after_cancel(self._placeholder_wrap_after)
                except Exception:
                    pass
            ww = event.width
            self._placeholder_wrap_after = self.root.after(70, lambda: self._apply_placeholder_wrap(ww))
            return
        # 静态图片模式下窗口缩放后要重新排版显示（实时模式会在下一帧自动重绘）
        if self.mode != "image" or self._base_annotated is None:
            return
        if self._last_video_size == (event.width, event.height):
            return
        self._last_video_size = (event.width, event.height)
        # 节流：拖动过程中约每 40ms 重排一次（而不是每个像素一次，也不是拖完才动）
        if self._resize_after is None:
            self._resize_after = self.root.after(40, self._redraw_after_resize)

    def _apply_placeholder_wrap(self, ww):
        self._placeholder_wrap_after = None
        if self.mode is not None:
            return
        wrap = max(160, ww - 30)
        try:
            if abs(int(float(self.video_label.cget("wraplength") or 0)) - wrap) > 4:
                self.video_label.configure(wraplength=wrap)
        except Exception:
            pass

    def _redraw_after_resize(self):
        self._resize_after = None
        if self.alive and self.mode == "image" and self._base_annotated is not None:
            self._redraw_current()

    def _redraw_current(self):
        base = self._base_annotated
        if base is None:
            return
        try:
            composed = self._compose_annotated(base)
            self.last_annotated = composed
            self._display(composed)
        except Exception:
            pass

    def _get_manual_font(self, size):
        font = self._manual_fonts.get(size)
        if font is not None:
            return font
        for fp in ("C:/Windows/Fonts/msyhbd.ttc", "C:/Windows/Fonts/msyh.ttc",
                   "C:/Windows/Fonts/simhei.ttf"):
            try:
                if Path(fp).exists():
                    font = ImageFont.truetype(fp, size)
                    break
            except Exception:
                font = None
        if font is None:
            try:
                font = ImageFont.load_default(size)
            except Exception:
                font = ImageFont.load_default()
        self._manual_fonts[size] = font
        return font

    def _compose_annotated(self, base):
        """在 YOLO 标注底图上叠加手动框/拖框预览，返回 BGR 图像。"""
        drag = self._drag
        if not self.manual_boxes and drag is None:
            return base
        fh, fw = base.shape[:2]
        rgb = cv2.cvtColor(base, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        draw = ImageDraw.Draw(pil)
        fsize = max(14, int(min(fw, fh) * 0.028))
        font = self._get_manual_font(fsize)
        lw = max(2, int(round(min(fw, fh) / 420)))

        def _text_size(text):
            try:
                tb = draw.textbbox((0, 0), text, font=font)
                return tb, tb[2] - tb[0], tb[3] - tb[1]
            except Exception:
                tw, th = len(text) * fsize, fsize
                return (0, 0, tw, th), tw, th

        for mb in self.manual_boxes:
            bx = mb["box"]
            x1, y1 = int(bx[0] * fw), int(bx[1] * fh)
            x2, y2 = int(bx[2] * fw), int(bx[3] * fh)
            draw.rectangle([x1, y1, x2, y2], outline=MANUAL_COLOR, width=lw)
            text = f"手动·{mb['label']}"
            tb, tw, th = _text_size(text)
            pad = max(3, th // 5)
            bw, bh = tw + 2 * pad, th + 2 * pad
            tx = max(0, min(x1, pil.width - bw))
            ty = y1 - bh - 3
            if ty < 0:
                ty = min(pil.height - bh, y1 + 3)
            draw.rectangle([tx, ty, tx + bw, ty + bh], fill=MANUAL_COLOR)
            draw.text((tx + pad, ty + pad - tb[1]), text, font=font, fill=(15, 18, 22))

        if drag is not None:
            x1, x2 = sorted((drag["x0"], drag["x1"]))
            y1, y2 = sorted((drag["y0"], drag["y1"]))
            draw.rectangle([x1, y1, x2, y2], outline=DRAG_COLOR, width=lw)
            text = f"{x2 - x1} × {y2 - y1}"
            tb, tw, th = _text_size(text)
            pad = max(3, th // 5)
            bw, bh = tw + 2 * pad, th + 2 * pad
            tx = max(0, min(x1, pil.width - bw))
            ty = y1 - bh - 3
            if ty < 0:
                ty = min(pil.height - bh, y1 + 3)
            draw.rectangle([tx, ty, tx + bw, ty + bh], fill=DRAG_COLOR)
            draw.text((tx + pad, ty + pad - tb[1]), text, font=font, fill=(8, 15, 22))
        return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)

    def _manual_class_values(self):
        vals, seen = [], set()
        for n in self._class_names().values():
            if n not in seen:
                seen.add(n)
                vals.append(n)
        try:
            cf = MANUAL_DIR / "classes.txt"
            if cf.exists():
                for line in cf.read_text(encoding="utf-8").splitlines():
                    n = line.strip()
                    if n and n not in seen:
                        seen.add(n)
                        vals.append(n)
        except Exception:
            pass
        return vals

    def open_manual_dialog(self, box_px):
        if self._raw_frame is None:
            self.set_status("没有可框选的画面")
            return
        dlg = self.manual_dialog
        try:
            if dlg is not None and dlg.winfo_exists():
                dlg.lift()
                dlg.focus_force()
                return
        except Exception:
            pass
        self.manual_dialog = ManualBoxDialog(self, box_px)

    def _commit_manual_box(self, box_px, label, save_sample):
        raw = self._raw_frame
        if raw is None:
            self.set_status("画面已变化，请重新框选")
            return
        fh, fw = raw.shape[:2]
        x1, y1, x2, y2 = box_px
        x1 = max(0, min(fw - 1, int(x1)))
        x2 = max(0, min(fw, int(x2)))
        y1 = max(0, min(fh - 1, int(y1)))
        y2 = max(0, min(fh, int(y2)))
        if x2 <= x1 or y2 <= y1:
            self.set_status("框选区域无效，请重新框选")
            return
        mb = {"label": label, "box": (x1 / fw, y1 / fh, x2 / fw, y2 / fh),
              "sample": bool(save_sample)}
        self.manual_boxes.append(mb)
        self._last_manual_label = label
        saved_err = ""
        saved_note = ""
        if save_sample:
            try:
                n_imgs, n_cls = self._save_manual_sample(raw, self._raw_serial, label,
                                                         (x1, y1, x2, y2))
                saved_note = f" · 已保存训练样本（manual_dataset 共 {n_imgs} 张 / {n_cls} 类）"
            except Exception as e:
                saved_err = str(e)
        self._redraw_current()
        if saved_err:
            self.set_status(f"已添加手动框「{label}」，但保存训练样本失败：{saved_err}")
        else:
            self.set_status(f"已添加手动框「{label}」{saved_note}")

    def _save_manual_sample(self, raw, serial, label, box_px):
        """把当前帧与框保存为 YOLO 训练样本（train/val 共用），并维护 data.yaml。"""
        for sub in ("images/train", "images/val", "labels/train", "labels/val"):
            (MANUAL_DIR / sub).mkdir(parents=True, exist_ok=True)
        classes_file = MANUAL_DIR / "classes.txt"
        classes = []
        if classes_file.exists():
            classes = [ln.strip() for ln in classes_file.read_text(encoding="utf-8").splitlines()
                       if ln.strip()]
        if label not in classes:
            classes.append(label)
            classes_file.write_text("\n".join(classes) + "\n", encoding="utf-8")
        cls_id = classes.index(label)
        cfg = {
            "path": str(MANUAL_DIR).replace("\\", "/"),
            "train": "images/train",
            "val": "images/val",
            "names": {i: n for i, n in enumerate(classes)},
        }
        (MANUAL_DIR / "data.yaml").write_text(
            yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
        fh, fw = raw.shape[:2]
        x1, y1, x2, y2 = box_px
        cx = ((x1 + x2) / 2.0) / fw
        cy = ((y1 + y2) / 2.0) / fh
        bw = abs(x2 - x1) / fw
        bh = abs(y2 - y1) / fh
        line = f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n"
        if self._manual_sample is not None and self._manual_sample[0] == serial:
            stem = self._manual_sample[1]
        else:
            ms = int(time.time() * 1000) % 1000
            stem = f"{time.strftime('manual_%Y%m%d_%H%M%S')}_{ms:03d}"
            ok, buf = cv2.imencode(".jpg", raw, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            if not ok:
                raise RuntimeError("图片编码失败")
            for sub in ("images/train", "images/val"):
                buf.tofile(str(MANUAL_DIR / sub / (stem + ".jpg")))
            self._manual_sample = (serial, stem)
        for sub in ("labels/train", "labels/val"):
            with open(MANUAL_DIR / sub / (stem + ".txt"), "a", encoding="utf-8") as f:
                f.write(line)
        n_imgs = len(list((MANUAL_DIR / "images/train").glob("*.jpg")))
        return n_imgs, len(classes)

    def _clear_manual_state(self):
        self.manual_boxes = []
        self._drag = None
        self._base_annotated = None
        self._raw_frame = None
        self._disp_meta = None
        self._manual_sample = None
        self._last_video_size = None
        if self.draw_mode:
            self.draw_mode = False
            try:
                self.manual_btn.configure(text="手动框选", style="Draw.TButton")
                self.video_label.configure(cursor="")
            except Exception:
                pass

    def _show_placeholder(self):
        self._photo = None
        self._base_annotated = None
        self._disp_meta = None
        self._raw_frame = None
        self._drag = None
        if self._placeholder_wrap_after is not None:
            try:
                self.root.after_cancel(self._placeholder_wrap_after)
            except Exception:
                pass
            self._placeholder_wrap_after = None
        vw = self.video_label.winfo_width()
        if vw < 200:
            vw = max(360, self.root.winfo_width() - 80)
        self.video_label.configure(
            image="",
            wraplength=max(240, vw - 30),
            text=("点击上方「屏幕识别」或「摄像头识别」开始\n\n"
                  "1 屏幕识别 · 2 摄像头识别 · B 手动框选 · T 追踪\nS 截图 · Q 退出"))

    def _load_model(self, name):
        if name in self.model_cache:
            self.model = self.model_cache[name]
            self.model_name = name
            self._reset_tracker()
            self._apply_model_filter(name)
            return True
        self.set_status(f"正在加载模型 {name}（首次使用会自动下载权重）…")
        self.root.update_idletasks()
        try:
            from ultralytics import YOLO
            actual = self.model_paths.get(name, name)
            p = Path(actual)
            if not p.is_absolute() and (HERE / actual).exists():
                p = HERE / actual
            m = YOLO(str(p) if p.exists() else actual)
            self.model_cache[name] = m
            self.model = m
            self.model_name = name
            self._reset_tracker()
            self._apply_model_filter(name)
            self.set_status(f"模型 {name} 已就绪")
            return True
        except Exception as e:
            self.set_status(f"模型加载失败: {name}")
            messagebox.showerror(APP_TITLE, f"模型 {name} 加载失败：\n{e}")
            return False

    def _stop_source(self, keep_status=False):
        if self._after_id is not None:
            try:
                self.root.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None
        if self._capture is not None:
            worker = self._capture
            self._capture = None
            try:
                worker.stop()
                worker.join(1.0)
            except Exception:
                pass
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None
        self.mode = None
        self._clear_manual_state()
        self._reset_tracker()
        if not keep_status:
            self.set_status("已停止")

    def stop_clicked(self):
        self._clear_flash()
        self._stop_source()
        self._last_stats = None
        self.stats_var.set("")
        self._refresh_status_rows()
        self._show_placeholder()

    # ---------- 识别源 ----------
    def start_screen(self):
        self._stop_source(keep_status=True)
        self.mode = "screen"
        self.fps = 0.0
        self.last_time = time.perf_counter()
        self._last_cap_serial = 0
        worker = CaptureWorker("screen", title=APP_TITLE)
        self._capture = worker
        worker.start()
        self.set_status("正在识别电脑屏幕…（窗口自身区域会显示为灰色）")
        self._tick()

    def start_camera(self):
        self._stop_source(keep_status=True)
        cap = open_camera()
        if cap is None:
            self.set_status("未检测到可用摄像头")
            self._show_placeholder()
            messagebox.showwarning(APP_TITLE, "未检测到可用摄像头。\n请检查摄像头是否被其他程序占用。")
            return
        self.cap = cap
        self.mode = "camera"
        self.fps = 0.0
        self.last_time = time.perf_counter()
        self._last_cap_serial = 0
        worker = CaptureWorker("camera", cap=cap)
        self._capture = worker
        worker.start()
        self.set_status("正在识别摄像头…")
        self._tick()

    def open_file(self):
        path = filedialog.askopenfilename(
            title="选择图片或视频",
            filetypes=[("图片 / 视频", "*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff *.mp4 *.avi *.mov *.mkv *.webm *.wmv"),
                       ("所有文件", "*.*")])
        if not path:
            return
        self._stop_source(keep_status=True)
        p = Path(path)
        ext = p.suffix.lower()
        if ext in IMAGE_EXTS:
            try:
                data = np.fromfile(str(p), dtype=np.uint8)
                frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
            except Exception as e:
                frame = None
                messagebox.showerror(APP_TITLE, f"图片读取失败：\n{e}")
            if frame is None:
                self.set_status("图片读取失败")
                self._show_placeholder()
                return
            self.mode = "image"
            self.fps = 0.0
            self.last_time = time.perf_counter()
            self.set_status(f"图片: {p.name}")
            self._infer_and_show(frame, p.name)
        else:
            cap = cv2.VideoCapture(str(p))
            if not cap.isOpened():
                messagebox.showerror(APP_TITLE, "视频打开失败。")
                self.set_status("视频打开失败")
                self._show_placeholder()
                return
            self.cap = cap
            self.video_name = p.name
            self.mode = "video"
            self.fps = 0.0
            self.last_time = time.perf_counter()
            self._last_cap_serial = 0
            worker = CaptureWorker("video", cap=cap)
            self._capture = worker
            worker.start()
            self.set_status(f"视频: {p.name}")
            self._tick()

    # ---------- 主循环 ----------
    def _tick(self):
        self._after_id = None
        if not self.alive or self.mode is None:
            return
        if time.monotonic() < self._resize_pause_until:
            self._after_id = self.root.after(25, self._tick)
            return
        if self.mode in ("screen", "camera", "video"):
            worker = self._capture
            if worker is not None:
                if worker.error:
                    self.set_status(f"{worker.error}，已停止")
                    self._stop_source(keep_status=True)
                    self._show_placeholder()
                    return
                frame, serial = worker.latest()
                if frame is not None and serial != self._last_cap_serial:
                    self._last_cap_serial = serial
                    if self.mode == "screen":
                        label = "电脑屏幕"
                    elif self.mode == "camera":
                        label = "摄像头"
                    else:
                        label = self.video_name
                    self._infer_and_show(frame, label)
        if self.alive and self.mode is not None:
            self._after_id = self.root.after(1, self._tick)

    def _predict(self, frame):
        conf = float(self.conf_var.get())
        dev = None if self.device == "cpu" else self.device
        if bool(getattr(self, "track_var", None) and self.track_var.get()):
            try:
                return self.model.track(frame, persist=True, conf=conf, imgsz=640,
                                        device=dev, verbose=False,
                                        tracker="bytetrack.yaml")[0]
            except Exception as e:
                self._track_warn = f"追踪不可用，已回退普通检测: {e}"
        return self.model.predict(frame, conf=conf, imgsz=640, device=dev, verbose=False)[0]

    def _infer_and_show(self, frame, src_label):
        want = (self.model_var.get() or "yolo11n.pt").strip()
        if self.model is None or self.model_name != want:
            if not self._load_model(want):
                self._stop_source()
                self._show_placeholder()
                return
        t0 = time.perf_counter()
        try:
            r = self._predict(frame)
        except Exception as e:
            if self.device != "cpu":
                self.device = "cpu"
                try:
                    r = self._predict(frame)
                except Exception as e2:
                    self.set_status(f"推理失败（CPU）: {e2}")
                    return
            else:
                self.set_status(f"推理失败: {e}")
                return
        # 类别筛选：只保留选中的类别，再画框
        names = self._class_names()
        boxes = r.boxes
        if self.allowed_classes is not None and boxes is not None and len(boxes) > 0:
            keep = []
            for i, cid in enumerate(boxes.cls.int().tolist()):
                if names.get(int(cid), str(cid)) in self.allowed_classes:
                    keep.append(i)
            if len(keep) != len(boxes):
                r.boxes = boxes[keep]
        now = time.perf_counter()
        # 多目标追踪：更新轨迹，并把轨迹画到原帧副本上，再让 YOLO 画框（框在轨迹上层）
        track_info = None
        if bool(getattr(self, "track_var", None) and self.track_var.get()):
            track_info = self._update_trails(r, now)
        else:
            self._traj.clear()
        track_frame = self._draw_trails(frame, track_info) if track_info is not None else frame
        annotated = r.plot(img=track_frame)
        self._base_annotated = annotated
        self._raw_frame = frame
        self._raw_serial += 1
        composed = self._compose_annotated(annotated)
        labels = self._record_detections(r, names, src_label, composed, now)
        n = len(labels)
        ms = (now - t0) * 1000
        dt = now - self.last_time
        self.last_time = now
        if dt > 0:
            inst = 1.0 / dt
            self.fps = inst if self.fps <= 0 else self.fps * 0.85 + inst * 0.15
        self.last_annotated = composed
        if self._track_warn:
            self.set_status(self._track_warn)
            self._track_warn = ""
        fps_txt = f"{self.fps:5.1f}" if self.mode != "image" else "  —  "
        cls_txt = ""
        if labels:
            cnt = Counter(labels)
            parts = [f"{k}×{v}" for k, v in cnt.most_common(3)]
            if len(cnt) > 3:
                parts.append("…")
            cls_txt = ", ".join(parts)
        self._last_stats = (fps_txt, n, cls_txt, ms, src_label)
        self.stats_var.set(self._format_stats_line())
        self._refresh_status_rows()
        self._display(composed)

    def _record_detections(self, r, names, src_label, annotated, now):
        """统计数据、写 CSV 日志、自动截图、触发报警（均为已筛选后的目标）。"""
        self.session_frames += 1
        boxes = r.boxes
        n = len(boxes) if boxes is not None else 0
        if n <= 0:
            return []
        labels = [names.get(int(c), str(c)) for c in boxes.cls.int().tolist()]
        try:
            confs = boxes.conf.tolist()
            coords = boxes.xyxy.tolist()
        except Exception:
            confs, coords = [], []
        self.session_hit_frames += 1
        self.session_boxes += n
        for label, c in Counter(labels).items():
            self.session_class_counts[label] = self.session_class_counts.get(label, 0) + c
        # 检测日志（同来源、同类别 2 秒内只记一次，避免刷屏）
        rows = []
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        for i, label in enumerate(labels):
            key = (src_label, label)
            if now - self._last_log_time.get(key, -1e9) < LOG_COOLDOWN:
                continue
            self._last_log_time[key] = now
            if i < len(confs) and i < len(coords):
                x1, y1, x2, y2 = coords[i]
                rows.append([ts, src_label, label, f"{float(confs[i]):.3f}",
                             int(x1), int(y1), int(x2), int(y2)])
        if rows:
            self._write_csv_rows(rows)
        # 自动保存带框截图
        if self.auto_record_var.get() and now - self._last_auto_shot >= AUTO_SHOT_INTERVAL:
            self._last_auto_shot = now
            self._save_auto_shot(annotated)
        # 报警提示音 + 边框闪烁
        if self.alarm_var.get() and now - self._last_alarm_time >= ALARM_COOLDOWN:
            self._last_alarm_time = now
            self._trigger_alarm()
        return labels

    def _write_csv_rows(self, rows):
        try:
            RECORD_DIR.mkdir(parents=True, exist_ok=True)
            fn = RECORD_DIR / f"detections_{time.strftime('%Y%m%d')}.csv"
            new_file = (not fn.exists()) or fn.stat().st_size == 0
            with open(fn, "a", newline="", encoding="utf-8-sig") as f:
                w = csv.writer(f)
                if new_file:
                    w.writerow(CSV_HEADER)
                w.writerows(rows)
        except Exception:
            pass

    def _save_auto_shot(self, annotated):
        try:
            RECORD_IMG_DIR.mkdir(parents=True, exist_ok=True)
            ms = int(time.time() * 1000) % 1000
            fn = RECORD_IMG_DIR / f"{time.strftime('auto_%Y%m%d_%H%M%S')}_{ms:03d}.jpg"
            img = annotated.copy()
        except Exception:
            return

        def _save():
            try:
                ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
                if ok:
                    buf.tofile(str(fn))
            except Exception:
                pass

        threading.Thread(target=_save, daemon=True).start()

    def _trigger_alarm(self):
        try:
            self.video_box.configure(highlightbackground="#ef4444", highlightthickness=2)
        except Exception:
            pass
        if self._flash_after is not None:
            try:
                self.root.after_cancel(self._flash_after)
            except Exception:
                pass
        try:
            self._flash_after = self.root.after(360, self._clear_flash)
        except Exception:
            self._flash_after = None
        threading.Thread(target=beep_alarm, daemon=True).start()

    def _clear_flash(self):
        self._flash_after = None
        try:
            self.video_box.configure(highlightbackground=BORDER, highlightthickness=1)
        except Exception:
            pass

    def _display(self, bgr):
        h, w = bgr.shape[:2]
        lw = self.video_label.winfo_width()
        lh = self.video_label.winfo_height()
        if lw < 50 or lh < 50:
            lw, lh = 1200, 720
        scale = min(lw / w, lh / h)
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        ox, oy = (lw - nw) // 2, (lh - nh) // 2
        self._disp_meta = (ox, oy, nw, nh, w, h)
        # 用 cv2 缩放（比 PIL 快几倍），并复用同一个 PhotoImage 原地 paste，
        # 避免每帧新建 Tk 图像对象导致界面线程卡顿
        res = bgr if (nw, nh) == (w, h) else cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(res, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        photo = self._photo
        if (photo is None or not self._photo_attached
                or photo.width() != nw or photo.height() != nh):
            photo = ImageTk.PhotoImage(pil)
            self._photo = photo
            self._photo_attached = True
            self.video_label.configure(image=photo, text="")
        else:
            try:
                photo.paste(pil)
            except Exception:
                photo = ImageTk.PhotoImage(pil)
                self._photo = photo
                self.video_label.configure(image=photo, text="")

    # ---------- 截图 / 退出 ----------
    def snapshot(self):
        if self.last_annotated is None:
            self.set_status("还没有可保存的画面")
            return
        try:
            SNAP_DIR.mkdir(exist_ok=True)
            ms = int(time.time() * 1000) % 1000
            fn = SNAP_DIR / f"{time.strftime('yolo_%Y%m%d_%H%M%S')}_{ms:03d}.jpg"
            ok, buf = cv2.imencode(".jpg", self.last_annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            if ok:
                buf.tofile(str(fn))
                self.set_status(f"截图已保存: {fn}")
            else:
                self.set_status("截图保存失败")
        except Exception as e:
            self.set_status(f"截图保存失败: {e}")

    # ---------- 训练 ----------
    def open_train(self):
        td = self.train_dialog
        try:
            if td is not None and td.winfo_exists():
                td.lift()
                td.focus_force()
                return
        except Exception:
            pass
        self.train_dialog = TrainingDialog(self)

    # ---------- 数据标注 ----------
    def open_annotation(self):
        ad = self.annotation_dialog
        try:
            if ad is not None and ad.winfo_exists():
                ad.deiconify()
                ad.lift()
                ad.focus_force()
                return
        except Exception:
            pass
        self.annotation_dialog = AnnotationDialog(self)

    def apply_custom_model(self, path):
        """把训练好的权重加入模型下拉框并设为当前模型。"""
        p = Path(path)
        display = f"{p.parent.parent.name}-{p.name}"
        base = display
        n = 2
        while display in self.model_paths and self.model_paths[display] != str(p):
            display = f"{base}-{n}"
            n += 1
        self.model_paths[display] = str(p)
        if display not in self.model_values:
            self.model_values.append(display)
            self.model_combo.configure(values=self.model_values)
        self.model_var.set(display)
        if self._load_model(display):
            self.set_status(f"已切换到训练好的模型: {display}")
        self._save_settings_now()
        return display

    def on_close(self):
        self.alive = False
        self._clear_flash()
        try:
            self._save_settings_now()
        except Exception:
            pass
        td = getattr(self, "train_dialog", None)
        if td is not None:
            try:
                td.alive = False
                td.stop_event.set()
                td.destroy()
            except Exception:
                pass
            self.train_dialog = None
        ad = getattr(self, "annotation_dialog", None)
        if ad is not None:
            try:
                ad.alive = False
                ad.stop_event.set()
                ad.destroy()
            except Exception:
                pass
            self.annotation_dialog = None
        self._stop_source(keep_status=True)
        try:
            self.root.destroy()
        except Exception:
            pass


class ClassFilterDialog(tk.Toplevel):
    """选择要显示的类别（按当前模型的类别名）。"""

    def __init__(self, main):
        super().__init__(main.root)
        self.main = main
        self.title(f"类别筛选 - {main.model_name}")
        self.configure(bg=BG)
        self.transient(main.root)
        self.attributes("-topmost", True)
        seen = set()
        self.class_names = []
        for n in main._class_names().values():
            if n not in seen:
                seen.add(n)
                self.class_names.append(n)
        allowed = main.allowed_classes
        self.vars = {}
        self.rows = {}

        header = tk.Frame(self, bg=BG)
        header.pack(fill=tk.X, padx=16, pady=(14, 0))
        tk.Label(header, text="选择要显示的类别", bg=BG, fg=FG,
                 font=("Microsoft YaHei UI", 15, "bold")).pack(anchor="w")
        tk.Label(header, text=f"模型 {main.model_name} 共 {len(self.class_names)} 类 · 只画勾选的类别（全选 = 全部显示）",
                 bg=BG, fg=MUTED, font=("Microsoft YaHei UI", 9)).pack(anchor="w", pady=(3, 0))

        search = tk.Frame(self, bg=BG)
        search.pack(fill=tk.X, padx=16, pady=(10, 6))
        tk.Label(search, text="搜索", bg=BG, fg=MUTED,
                 font=("Microsoft YaHei UI", 10)).pack(side=tk.LEFT, padx=(0, 6))
        self.count_var = tk.StringVar(value="")
        tk.Label(search, textvariable=self.count_var, bg=BG, fg=MUTED,
                 font=("Microsoft YaHei UI", 9)).pack(side=tk.RIGHT, padx=(8, 0))
        self.search_var = tk.StringVar()
        self.search_entry = tk.Entry(search, textvariable=self.search_var, bg=BTN_BG, fg=FG,
                                     insertbackground=FG, relief=tk.FLAT, highlightthickness=1,
                                     highlightbackground=BORDER, highlightcolor=ACCENT,
                                     font=("Microsoft YaHei UI", 10))
        self.search_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=4)
        self.search_var.trace_add("write", lambda *a: self._apply_search())

        list_wrap = tk.Frame(self, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)
        list_wrap.pack(fill=tk.BOTH, expand=True, padx=16, pady=(0, 8))
        self.canvas = tk.Canvas(list_wrap, bg=PANEL, highlightthickness=0, bd=0)
        self.vbar = ttk.Scrollbar(list_wrap, orient=tk.VERTICAL, command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.vbar.set)
        self.vbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.inner = tk.Frame(self.canvas, bg=PANEL)
        self._win = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.inner.bind("<Configure>",
                        lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>",
                         lambda e: self.canvas.itemconfigure(self._win, width=e.width))
        self.canvas.bind("<MouseWheel>", self._on_wheel)
        self.bind("<MouseWheel>", self._on_wheel)

        for name in self.class_names:
            var = tk.BooleanVar(value=(allowed is None or name in allowed))
            cb = tk.Checkbutton(self.inner, text=name, variable=var, command=self._update_count,
                                bg=PANEL, fg=FG, activebackground=PANEL, activeforeground=FG,
                                selectcolor=BTN_BG, anchor="w", highlightthickness=0,
                                font=("Microsoft YaHei UI", 10), padx=6, pady=3)
            cb.pack(fill=tk.X, padx=4, pady=1)
            cb.bind("<MouseWheel>", self._on_wheel)
            self.vars[name] = var
            self.rows[name] = cb

        bottom = tk.Frame(self, bg=BG)
        bottom.pack(fill=tk.X, padx=16, pady=(0, 14))
        ttk.Button(bottom, text="全选", style="Small.TButton",
                   command=lambda: self._set_all(True)).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(bottom, text="清空", style="Small.TButton",
                   command=lambda: self._set_all(False)).pack(side=tk.LEFT)
        ttk.Button(bottom, text="确定", style="AccentSm.TButton",
                   command=self._confirm).pack(side=tk.RIGHT)
        ttk.Button(bottom, text="取消", style="Small.TButton",
                   command=self.destroy).pack(side=tk.RIGHT, padx=(0, 6))

        self._update_count()
        self._apply_search()
        w = min(620, max(520, main.root.winfo_width() - 60))
        h = min(720, max(420, main.root.winfo_screenheight() - 220))
        x = main.root.winfo_rootx() + max(0, (main.root.winfo_width() - w) // 2)
        y = main.root.winfo_rooty() + max(0, (main.root.winfo_height() - h) // 2)
        self.geometry(f"{w}x{h}+{x}+{y}")
        self.minsize(420, 380)
        self.after(60, self._grab)

    def _grab(self):
        try:
            self.grab_set()
            self.search_entry.focus_set()
        except Exception:
            pass

    def _on_wheel(self, event):
        try:
            self.canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
        except Exception:
            pass
        return "break"

    def _apply_search(self):
        q = self.search_var.get().strip().lower()
        for name, cb in self.rows.items():
            if not q or q in name.lower():
                cb.pack(fill=tk.X, padx=4, pady=1)
            else:
                cb.pack_forget()

    def _set_all(self, value):
        for var in self.vars.values():
            var.set(value)
        self._update_count()

    def _update_count(self):
        try:
            selected = sum(1 for v in self.vars.values() if v.get())
            self.count_var.set(f"已勾选 {selected}/{len(self.vars)}")
        except Exception:
            pass

    def _confirm(self):
        selected = {name for name, var in self.vars.items() if var.get()}
        self.main.set_class_filter(selected)
        self.destroy()

    def destroy(self):
        try:
            self.grab_release()
        except Exception:
            pass
        super().destroy()


class ManualBoxDialog(tk.Toplevel):
    """确认手动框的类别，并选择是否保存到 manual_dataset。"""

    def __init__(self, main, box_px):
        super().__init__(main.root)
        self.main = main
        self.box_px = tuple(int(v) for v in box_px)
        self.title("添加识别框 - " + APP_TITLE)
        self.configure(bg=BG)
        self.transient(main.root)
        self.attributes("-topmost", True)
        self.resizable(False, False)
        fw = fh = 0
        if main._raw_frame is not None:
            fh, fw = main._raw_frame.shape[:2]
        x1, y1, x2, y2 = self.box_px

        header = tk.Frame(self, bg=BG)
        header.pack(fill=tk.X, padx=16, pady=(14, 0))
        tk.Label(header, text="手动添加识别框", bg=BG, fg=FG,
                 font=("Microsoft YaHei UI", 15, "bold")).pack(anchor="w")
        tk.Label(header,
                 text=f"框选区域: ({x1}, {y1}) → ({x2}, {y2}) · 尺寸 {x2 - x1}×{y2 - y1} px（画面 {fw}×{fh}）",
                 bg=BG, fg=MUTED, font=("Microsoft YaHei UI", 9), justify="left",
                 wraplength=600).pack(anchor="w", pady=(3, 0))

        box = tk.Frame(self, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)
        box.pack(fill=tk.X, padx=16, pady=(10, 8))
        tk.Label(box, text="类别名称（可选模型类别，也可直接输入新类别）", bg=PANEL, fg=FG,
                 font=("Microsoft YaHei UI", 10, "bold")).pack(anchor="w", padx=12, pady=(10, 4))
        self.label_var = tk.StringVar(value=getattr(main, "_last_manual_label", "") or "")
        # 用普通 Entry 而不是 Combobox：ttk.Combobox 在部分输入法下无法输入中文新类别
        self.entry = tk.Entry(box, textvariable=self.label_var, bg=BTN_BG, fg=FG,
                              insertbackground=FG, relief=tk.FLAT, highlightthickness=1,
                              highlightbackground=BORDER, highlightcolor=ACCENT,
                              font=("Microsoft YaHei UI", 11))
        self.entry.pack(fill=tk.X, padx=12, pady=(0, 4), ipady=6)
        self.combo = self.entry  # 兼容旧引用
        tk.Label(box, text="例如 person / car，或新类别「我的猫」。新类别会写入 manual_dataset/classes.txt。",
                 bg=PANEL, fg=MUTED, font=("Microsoft YaHei UI", 9), justify="left",
                 wraplength=580).pack(anchor="w", padx=12, pady=(0, 6))

        vals = main._manual_class_values()
        self.class_list = None
        if vals:
            tk.Label(box, text="已有类别（点击填入，也可在上方直接输入新类别）", bg=PANEL, fg=MUTED,
                     font=("Microsoft YaHei UI", 9)).pack(anchor="w", padx=12)
            list_row = tk.Frame(box, bg=PANEL)
            list_row.pack(fill=tk.X, padx=12, pady=(2, 8))
            self.class_list = tk.Listbox(list_row, height=min(4, len(vals)), bg=DARK, fg=FG,
                                         selectbackground=ACCENT, selectforeground="white",
                                         relief=tk.FLAT, highlightthickness=1,
                                         highlightbackground=BORDER, activestyle="none",
                                         exportselection=False,
                                         font=("Microsoft YaHei UI", 10))
            for v in vals:
                self.class_list.insert(tk.END, v)
            self.class_list.pack(side=tk.LEFT, fill=tk.X, expand=True)
            sb = ttk.Scrollbar(list_row, orient="vertical", command=self.class_list.yview)
            sb.pack(side=tk.RIGHT, fill=tk.Y)
            self.class_list.configure(yscrollcommand=sb.set)
            self.class_list.bind("<<ListboxSelect>>", self._pick_class)

        self.save_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(box, text="保存为训练样本（写入 manual_dataset）",
                        variable=self.save_var, style="TCheckbutton",
                        command=self._toggle_hint).pack(anchor="w", padx=12, pady=(0, 4))
        self.hint_var = tk.StringVar()
        self.hint_label = tk.Label(box, textvariable=self.hint_var, bg=PANEL, fg="#9ec1ff",
                                   font=("Microsoft YaHei UI", 9), justify="left", wraplength=580)
        self.hint_label.pack(anchor="w", padx=12, pady=(0, 10))

        bottom = tk.Frame(self, bg=BG)
        bottom.pack(fill=tk.X, padx=16, pady=(0, 14))
        if main.manual_boxes:
            ttk.Button(bottom, text="清除全部手动框", style="Small.TButton",
                       command=self._clear_all).pack(side=tk.LEFT)
        ttk.Button(bottom, text="确定", style="AccentSm.TButton",
                   command=self._confirm).pack(side=tk.RIGHT)
        ttk.Button(bottom, text="取消", style="Small.TButton",
                   command=self._close).pack(side=tk.RIGHT, padx=(0, 6))

        self._toggle_hint()
        self.protocol("WM_DELETE_WINDOW", self._close)
        self.entry.bind("<Return>", lambda e: (self._confirm(), "break")[1])
        self.bind("<Return>", lambda e: (self._confirm(), "break")[1])
        self.bind("<Escape>", lambda e: (self._close(), "break")[1])
        self.update_idletasks()
        w = 640
        h = max(360, self.winfo_reqheight())
        x = main.root.winfo_rootx() + max(0, (main.root.winfo_width() - w) // 2)
        y = main.root.winfo_rooty() + max(0, (main.root.winfo_height() - h) // 2)
        self.geometry(f"{w}x{h}+{x}+{y}")
        self.after(60, self._grab)

    def _grab(self):
        try:
            self.grab_set()
            self.lift()
            self.entry.focus_force()
        except Exception:
            pass

    def _pick_class(self, event=None):
        try:
            sel = self.class_list.curselection()
            if sel:
                self.label_var.set(self.class_list.get(sel[0]))
                self.entry.focus_set()
                self.entry.icursor(tk.END)
        except Exception:
            pass

    def _toggle_hint(self):
        if self.save_var.get():
            self.hint_var.set("保存后同一张图片的多个框会自动合并；train / val 共用这批样本，"
                              "新类别会写入 manual_dataset/classes.txt，可在「训练模型」里直接训练。")
        else:
            self.hint_var.set("不保存：这个框只在当前画面显示，也会一起出现在截图 / 自动截图里，"
                              "不写入训练数据集。")
        self.hint_label.configure(fg="#9ec1ff" if self.save_var.get() else MUTED)

    def _clear_all(self):
        self.main.manual_boxes = []
        self.main._redraw_current()
        self.main.set_status("已清除全部手动框")
        self._close()

    def _confirm(self):
        label = self.label_var.get().strip()
        if not label:
            try:
                messagebox.showwarning("缺少类别", "请输入或选择一个类别名称。", parent=self)
                self.combo.focus_set()
            except Exception:
                pass
            return
        save = bool(self.save_var.get())
        box = self.box_px
        self._close()
        self.main._commit_manual_box(box, label, save)

    def _close(self):
        try:
            self.grab_release()
        except Exception:
            pass
        if getattr(self.main, "manual_dialog", None) is self:
            self.main.manual_dialog = None
        try:
            self.destroy()
        except Exception:
            pass


class AnnotationDialog(tk.Toplevel):
    """数据标注：自动标注（当前/全部）+ 手动框选修正，保存为 YOLO 数据集。"""

    HANDLES = ("nw", "ne", "se", "sw", "n", "e", "s", "w")

    def __init__(self, main):
        super().__init__(main.root)
        self.main = main
        self.alive = True
        self.title("数据标注 - " + APP_TITLE)
        self.configure(bg=BG)
        self.transient(main.root)
        self.attributes("-topmost", True)
        self.protocol("WM_DELETE_WINDOW", self._close)
        self.minsize(1020, 680)

        # 数据状态
        self.images = []          # [Path]
        self._out_stems = {}      # {idx: 输出文件名主干}
        self.idx = -1
        self.boxes = {}           # {idx: [{"x1","y1","x2","y2","cls","conf"}]}（原图像素坐标）
        self.dirty = set()
        self.saved = set()
        self.undo_stack = []
        self.sel = None
        self.drag = None
        self._pil = None
        self._base_key = None
        self._base_small = None
        self._img_size = (0, 0)
        self._disp = None
        self._photo = None
        self._render_after = None
        self._syncing_list = False
        self._class_values = []
        self._auto_running = False
        self._auto_queue = queue.Queue()
        self._auto_thread = None
        self._poll_id = None
        self.stop_event = threading.Event()
        self._auto_model = None
        self._auto_model_path = None
        self._auto_names = []
        self._pil_cache = OrderedDict()
        self._auto_plan_total = 0
        self._auto_plan_done = 0
        self._auto_plan_skipped = 0
        self._auto_t0 = 0.0

        out = Path(str(getattr(main, "_saved_annot_out", "") or (HERE / "annotated_dataset")))
        self.out_dir = out
        self.class_ids = {}
        self._load_out_classes(out)

        conf0 = 0.25
        try:
            conf0 = min(0.95, max(0.05, float(main.conf_var.get())))
        except Exception:
            pass
        self._conf0 = conf0
        self.conf_var = tk.DoubleVar(value=conf0)
        self.model_var = tk.StringVar(value=self._resolve_model_path())
        self.model_show_var = tk.StringVar(
            value=Path(self.model_var.get()).name or str(self.model_var.get()))
        self.cls_var = tk.StringVar(value="")
        self.new_cls_var = tk.StringVar(value="")
        self.split_var = tk.StringVar(value="自动 (约 8:2)")
        self.skip_auto_var = tk.BooleanVar(value=True)
        self.out_var = tk.StringVar(value=str(out))
        self.status_var = tk.StringVar(value="打开图片或文件夹开始标注")
        self.file_var = tk.StringVar(value="未打开图片")
        self.info_var = tk.StringVar(value="")
        self.nav_var = tk.StringVar(value="0 / 0")
        self.auto_info_var = tk.StringVar(value="")
        self.count_var = tk.StringVar(value="")
        try:
            self.main._saved_annot_out = str(out)
        except Exception:
            pass

        self._build_ui()
        self._refresh_class_values()
        first = self._default_class()
        if first:
            self.cls_var.set(first)
        self._bind_events()

        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        w = min(1440, max(1100, main.root.winfo_width() + 30))
        h = min(1100, max(720, sh - 140))
        if main.root.winfo_width() < 200:
            w, h = 1340, 880
        x = max(0, (sw - w) // 2)
        y = max(0, (sh - h) // 2 - 20)
        self.geometry(f"{w}x{h}+{x}+{y}")
        self._poll_id = self.after(120, self._poll_auto)

    # ---------- 模型路径 / 输出类别 ----------
    def _resolve_model_path(self):
        name = ""
        try:
            name = self.main.model_var.get()
        except Exception:
            pass
        if not name:
            name = "yolo11n.pt"
        try:
            p = self.main.model_paths.get(name, name)
        except Exception:
            p = name
        try:
            pp = Path(p)
            if not pp.is_absolute() and (HERE / p).exists():
                pp = HERE / p
            if pp.exists():
                return str(pp)
        except Exception:
            pass
        try:
            if (HERE / name).exists():
                return str(HERE / name)
        except Exception:
            pass
        return name

    def _model_path(self):
        raw = self.model_var.get().strip() or "yolo11n.pt"
        try:
            p = Path(raw)
            if p.exists():
                return str(p)
            if (HERE / raw).exists():
                return str(HERE / raw)
        except Exception:
            pass
        return raw

    def _load_out_classes(self, out):
        self.class_ids = {}
        try:
            y = Path(out) / "data.yaml"
            if y.exists():
                d = yaml.safe_load(y.read_text(encoding="utf-8")) or {}
                names = d.get("names") if isinstance(d, dict) else None
                if isinstance(names, dict):
                    for k, v in names.items():
                        try:
                            self.class_ids[str(v)] = int(k)
                        except Exception:
                            pass
                elif isinstance(names, (list, tuple)):
                    for i, v in enumerate(names):
                        self.class_ids[str(v)] = i
        except Exception:
            pass
        if not self.class_ids:
            try:
                c = Path(out) / "classes.txt"
                if c.exists():
                    names = [x.strip() for x in c.read_text(encoding="utf-8").splitlines() if x.strip()]
                    self.class_ids = {n: i for i, n in enumerate(names)}
            except Exception:
                pass

    def _ensure_class(self, name):
        name = str(name or "").strip()
        if not name:
            return None
        if name not in self.class_ids:
            nid = (max(self.class_ids.values()) + 1) if self.class_ids else 0
            self.class_ids[name] = nid
        return self.class_ids[name]

    def _refresh_class_values(self):
        names = []
        for n, _i in sorted(self.class_ids.items(), key=lambda kv: kv[1]):
            if n and n not in names:
                names.append(n)
        for n in self._auto_names:
            if n and n not in names:
                names.append(n)
        try:
            main_names = self.main._class_names()
            if isinstance(main_names, dict):
                main_names = list(main_names.values())
            for n in main_names:
                if n and n not in names:
                    names.append(n)
        except Exception:
            pass
        self._class_values = names
        try:
            self.cls_combo.configure(values=names)
        except Exception:
            pass

    def _default_class(self):
        cur = self.cls_var.get().strip()
        if cur:
            return cur
        names = getattr(self, "_class_values", []) or []
        last = ""
        try:
            last = self.main._last_manual_label or ""
        except Exception:
            pass
        for pref in (last, "person", "bus"):
            if pref and pref in names:
                return pref
        return names[0] if names else ""

    def _persist_dataset_meta(self, out):
        out.mkdir(parents=True, exist_ok=True)
        items = sorted(self.class_ids.items(), key=lambda kv: kv[1])
        (out / "classes.txt").write_text("".join(f"{n}\n" for n, _ in items), encoding="utf-8")
        data = {
            "path": out.as_posix(),
            "train": "images/train",
            "val": "images/val",
            "names": {int(i): n for n, i in items},
        }
        (out / "data.yaml").write_text(
            yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")

    # ---------- UI ----------
    def _build_ui(self):
        header = tk.Frame(self, bg=BG)
        header.pack(fill=tk.X, padx=16, pady=(12, 0))
        tk.Label(header, text="数据标注", bg=BG, fg=FG,
                 font=("Microsoft YaHei UI", 15, "bold")).pack(side=tk.LEFT)
        tk.Label(header, text="自动标注 + 手动框选修正 → YOLO 数据集（images + labels + data.yaml）",
                 bg=BG, fg=MUTED, font=("Microsoft YaHei UI", 9)).pack(
            side=tk.LEFT, padx=(12, 0), pady=(6, 0))

        sbar = tk.Frame(self, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)
        sbar.pack(side=tk.BOTTOM, fill=tk.X, padx=16, pady=(0, 12))
        tk.Label(sbar, textvariable=self.status_var, bg=PANEL, fg=FG,
                 font=("Microsoft YaHei UI", 9), anchor="w").pack(
            side=tk.LEFT, fill=tk.X, expand=True, padx=10, pady=6)
        tk.Label(sbar, textvariable=self.info_var, bg=PANEL, fg=MUTED,
                 font=("Consolas", 9), anchor="e").pack(side=tk.RIGHT, padx=10, pady=6)

        body = tk.Frame(self, bg=BG)
        body.pack(fill=tk.BOTH, expand=True, padx=16, pady=(10, 8))
        left = tk.Frame(body, bg=BG)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        row = tk.Frame(left, bg=BG)
        row.pack(fill=tk.X, pady=(0, 6))
        ttk.Button(row, text="打开图片…", style="Small.TButton",
                   command=self.open_images).pack(side=tk.LEFT)
        ttk.Button(row, text="打开文件夹…", style="Small.TButton",
                   command=self.open_folder).pack(side=tk.LEFT, padx=(6, 0))
        tk.Label(row, textvariable=self.file_var, bg=BG, fg=MUTED,
                 font=("Microsoft YaHei UI", 9), anchor="w").pack(
            side=tk.LEFT, padx=(10, 0), fill=tk.X, expand=True)
        ttk.Button(row, text="下一张 ▶", style="Small.TButton",
                   command=lambda: self._step(1)).pack(side=tk.RIGHT)
        tk.Label(row, textvariable=self.nav_var, bg=BG, fg=FG,
                 font=("Consolas", 10), width=9).pack(side=tk.RIGHT, padx=(6, 6))
        ttk.Button(row, text="◀ 上一张", style="Small.TButton",
                   command=lambda: self._step(-1)).pack(side=tk.RIGHT)

        canvas_wrap = tk.Frame(left, bg=DARK, highlightbackground=BORDER, highlightthickness=1)
        canvas_wrap.pack(fill=tk.BOTH, expand=True)
        self.canvas = tk.Canvas(canvas_wrap, bg=DARK, highlightthickness=0, bd=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)

        right = tk.Frame(body, bg=BG, width=390)
        right.pack(side=tk.RIGHT, fill=tk.Y, padx=(12, 0))
        right.pack_propagate(False)

        # 自动标注
        s1 = tk.Frame(right, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)
        s1.pack(fill=tk.X, pady=(0, 8))
        tk.Label(s1, text="自动标注（YOLO 模型）", bg=PANEL, fg=FG,
                 font=("Microsoft YaHei UI", 9, "bold")).pack(anchor="w", padx=10, pady=(8, 4))
        mrow = tk.Frame(s1, bg=PANEL)
        mrow.pack(fill=tk.X, padx=10, pady=(0, 4))
        tk.Label(mrow, text="模型", bg=PANEL, fg=MUTED,
                 font=("Microsoft YaHei UI", 9)).pack(side=tk.LEFT)
        tk.Label(mrow, textvariable=self.model_show_var, bg=DARK, fg=FG,
                 font=("Consolas", 9), anchor="w").pack(
            side=tk.LEFT, fill=tk.X, expand=True, padx=(6, 4), ipady=2)
        ttk.Button(mrow, text="选择模型…", style="Small.TButton",
                   command=self._choose_model).pack(side=tk.RIGHT)
        crow = tk.Frame(s1, bg=PANEL)
        crow.pack(fill=tk.X, padx=10, pady=(0, 6))
        tk.Label(crow, text="置信度", bg=PANEL, fg=MUTED,
                 font=("Microsoft YaHei UI", 9)).pack(side=tk.LEFT)
        ttk.Scale(crow, from_=0.05, to=0.95, orient=tk.HORIZONTAL,
                  variable=self.conf_var, length=110, command=self._on_conf).pack(
            side=tk.LEFT, padx=(6, 4))
        self.conf_label = tk.Label(crow, text=f"{self._conf0:.2f}", bg=PANEL, fg=FG,
                                   width=4, anchor="w", font=("Consolas", 9))
        self.conf_label.pack(side=tk.LEFT)
        brow = tk.Frame(s1, bg=PANEL)
        brow.pack(fill=tk.X, padx=10, pady=(0, 4))
        self.auto_cur_btn = ttk.Button(brow, text="自动标注当前", style="AccentSm.TButton",
                                       command=self.auto_current)
        self.auto_cur_btn.pack(side=tk.LEFT)
        self.auto_all_btn = ttk.Button(brow, text="自动标注全部", style="Small.TButton",
                                       command=self.auto_all)
        self.auto_all_btn.pack(side=tk.LEFT, padx=(6, 0))
        self.auto_stop_btn = ttk.Button(brow, text="停止", style="Small.TButton",
                                        command=self._stop_auto, state="disabled")
        self.auto_stop_btn.pack(side=tk.RIGHT)
        self.skip_auto_check = ttk.Checkbutton(
            s1, text="跳过已有框的图片（保留手动修改）", variable=self.skip_auto_var,
            style="TCheckbutton", takefocus=False)
        self.skip_auto_check.pack(anchor="w", padx=10, pady=(0, 3))
        self.auto_bar = ttk.Progressbar(s1, mode="determinate", maximum=100, value=0)
        self.auto_bar.pack(fill=tk.X, padx=10, pady=(0, 4))
        tk.Label(s1, textvariable=self.auto_info_var, bg=PANEL, fg="#9ec1ff",
                 font=("Microsoft YaHei UI", 9), anchor="w", justify="left",
                 wraplength=354).pack(fill=tk.X, padx=10, pady=(0, 8))

        # 手动标注
        s2 = tk.Frame(right, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)
        s2.pack(fill=tk.X, pady=(0, 8))
        tk.Label(s2, text="手动标注", bg=PANEL, fg=FG,
                 font=("Microsoft YaHei UI", 9, "bold")).pack(anchor="w", padx=10, pady=(8, 4))
        c1 = tk.Frame(s2, bg=PANEL)
        c1.pack(fill=tk.X, padx=10, pady=(0, 4))
        tk.Label(c1, text="当前类别", bg=PANEL, fg=MUTED,
                 font=("Microsoft YaHei UI", 9)).pack(side=tk.LEFT)
        self.cls_combo = ttk.Combobox(c1, textvariable=self.cls_var, width=18,
                                      font=("Microsoft YaHei UI", 9))
        self.cls_combo.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(6, 0))
        c2 = tk.Frame(s2, bg=PANEL)
        c2.pack(fill=tk.X, padx=10, pady=(0, 4))
        tk.Label(c2, text="新类别", bg=PANEL, fg=MUTED,
                 font=("Microsoft YaHei UI", 9)).pack(side=tk.LEFT)
        self.new_cls_entry = tk.Entry(c2, textvariable=self.new_cls_var, width=12,
                                      bg=DARK, fg=FG, insertbackground=FG, relief=tk.FLAT,
                                      font=("Microsoft YaHei UI", 9))
        self.new_cls_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(6, 4), ipady=2)
        ttk.Button(c2, text="添加", style="Small.TButton",
                   command=self._add_class).pack(side=tk.LEFT)
        tk.Label(s2, text="拖空白处画框 · 拖内部移动 · 拖控制点缩放 · 点框选中\n"
                          "Delete 删除 · Ctrl+Z 撤销 · 右键删框 · 改类别选好后回车\n"
                          "←/→ 切换图片 · A 自动标注当前 · Ctrl+S 保存当前",
                 bg=PANEL, fg=MUTED, font=("Microsoft YaHei UI", 8), justify="left",
                 wraplength=354).pack(anchor="w", padx=10, pady=(0, 4))
        lwrap = tk.Frame(s2, bg=PANEL)
        lwrap.pack(fill=tk.X, padx=10, pady=(0, 4))
        self.box_list = tk.Listbox(
            lwrap, height=5, bg=DARK, fg=FG, selectbackground=ACCENT, selectforeground="#ffffff",
            relief=tk.FLAT, highlightthickness=1, highlightbackground=BORDER,
            font=("Consolas", 9), exportselection=False, activestyle="none")
        self.box_scroll = ttk.Scrollbar(lwrap, orient=tk.VERTICAL, command=self.box_list.yview)
        self.box_list.configure(yscrollcommand=self.box_scroll.set)
        self.box_list.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.box_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        c3 = tk.Frame(s2, bg=PANEL)
        c3.pack(fill=tk.X, padx=10, pady=(0, 2))
        ttk.Button(c3, text="设为所选类别", style="Small.TButton",
                   command=self._apply_class_to_selected).pack(side=tk.LEFT)
        ttk.Button(c3, text="删除所选", style="Small.TButton",
                   command=self._delete_selected).pack(side=tk.LEFT, padx=(4, 0))
        c4 = tk.Frame(s2, bg=PANEL)
        c4.pack(fill=tk.X, padx=10, pady=(0, 2))
        ttk.Button(c4, text="撤销", style="Small.TButton",
                   command=self._undo).pack(side=tk.LEFT)
        ttk.Button(c4, text="清空", style="Small.TButton",
                   command=self._clear_current).pack(side=tk.LEFT, padx=(4, 0))
        tk.Label(s2, textvariable=self.count_var, bg=PANEL, fg=MUTED,
                 font=("Microsoft YaHei UI", 9)).pack(anchor="w", padx=10, pady=(2, 6))

        # 保存
        s3 = tk.Frame(right, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)
        s3.pack(fill=tk.X)
        tk.Label(s3, text="保存为 YOLO 数据集", bg=PANEL, fg=FG,
                 font=("Microsoft YaHei UI", 9, "bold")).pack(anchor="w", padx=10, pady=(8, 4))
        r1 = tk.Frame(s3, bg=PANEL)
        r1.pack(fill=tk.X, padx=10, pady=(0, 4))
        tk.Label(r1, text="保存到", bg=PANEL, fg=MUTED,
                 font=("Microsoft YaHei UI", 9)).pack(side=tk.LEFT)
        ttk.Combobox(r1, textvariable=self.split_var,
                     values=["自动 (约 8:2)", "训练集", "验证集"], state="readonly",
                     width=13, font=("Microsoft YaHei UI", 9)).pack(side=tk.LEFT, padx=(6, 0))
        r2 = tk.Frame(s3, bg=PANEL)
        r2.pack(fill=tk.X, padx=10, pady=(0, 4))
        self.out_entry = tk.Entry(r2, textvariable=self.out_var, bg=DARK, fg=FG,
                                  insertbackground=FG, relief=tk.FLAT,
                                  font=("Microsoft YaHei UI", 8))
        self.out_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=2)
        ttk.Button(r2, text="选择…", style="Small.TButton",
                   command=self._choose_out).pack(side=tk.LEFT, padx=(4, 0))
        r3 = tk.Frame(s3, bg=PANEL)
        r3.pack(fill=tk.X, padx=10, pady=(0, 4))
        ttk.Button(r3, text="保存当前", style="AccentSm.TButton",
                   command=self._save_current).pack(side=tk.LEFT)
        ttk.Button(r3, text="保存全部", style="Small.TButton",
                   command=self._save_all).pack(side=tk.LEFT, padx=(6, 0))
        tk.Label(s3, text="图片存 images/train|val，标签存同名 .txt，自动更新 data.yaml。"
                          "保存后可在「训练模型」里直接选择该目录。",
                 bg=PANEL, fg=MUTED, font=("Microsoft YaHei UI", 8), justify="left",
                 wraplength=354).pack(anchor="w", padx=10, pady=(0, 8))

    def _bind_events(self):
        self.canvas.bind("<Configure>", self._on_canvas_configure)
        self.canvas.bind("<ButtonPress-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_motion)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)
        self.canvas.bind("<Button-3>", self._on_right_click)
        self.cls_combo.bind("<<ComboboxSelected>>", lambda e: self._apply_class_to_selected())
        self.cls_combo.bind("<Return>", lambda e: (self._apply_class_to_selected(), "break")[1])
        self.new_cls_entry.bind("<Return>", lambda e: (self._add_class(), "break")[1])
        self.box_list.bind("<<ListboxSelect>>", self._on_list_select)
        self.box_list.bind("<MouseWheel>", lambda e: (
            self.box_list.yview_scroll(int(-e.delta / 120), "units"), "break")[1])
        self.out_entry.bind("<FocusOut>", lambda e: self._on_out_changed())
        self.out_entry.bind("<Return>", lambda e: (self._on_out_changed(), "break")[1])
        self.bind("<Delete>", self._on_delete_key)
        self.bind("<BackSpace>", self._on_delete_key)
        self.bind("<Control-z>", self._on_undo_key)
        self.bind("<Control-Z>", self._on_undo_key)
        self.bind("<Left>", self._on_left_key)
        self.bind("<Right>", self._on_right_key)
        self.bind("<Escape>", self._on_escape_key)
        self.bind("<Control-s>", self._on_save_key)
        self.bind("<Control-S>", self._on_save_key)
        self.bind("<Home>", self._on_home_key)
        self.bind("<End>", self._on_end_key)
        self.bind("<a>", self._on_auto_key)
        self.bind("<A>", self._on_auto_key)

    # ---------- 小工具 ----------
    def _set_status(self, msg):
        try:
            self.status_var.set(str(msg))
        except Exception:
            pass

    def _typing(self):
        try:
            w = self.focus_get()
            if w is not None and w.winfo_class() in (
                    "Entry", "TEntry", "Text", "TCombobox", "Spinbox", "TSpinbox"):
                return True
        except Exception:
            pass
        return False

    def _on_conf(self, val):
        try:
            self.conf_label.configure(text=f"{float(val):.2f}")
        except Exception:
            pass

    def _choose_model(self):
        p = filedialog.askopenfilename(
            parent=self, title="选择 YOLO 权重文件", initialdir=str(HERE),
            filetypes=[("YOLO 权重", "*.pt"), ("所有文件", "*.*")])
        if p:
            self.model_var.set(p)
            self.model_show_var.set(Path(p).name or p)
            self._auto_model = None
            self._auto_model_path = None
            self._auto_names = []
            self._set_status(f"已选择模型: {p}")

    def _font(self, size=13):
        try:
            return self.main._get_manual_font(size)
        except Exception:
            try:
                return ImageFont.truetype("msyh.ttc", max(8, int(size * 1.5)))
            except Exception:
                return ImageFont.load_default()

    def _class_color(self, cls):
        idx = self.class_ids.get(str(cls))
        if idx is None:
            idx = sum(ord(ch) for ch in str(cls))
        return ANNOT_COLORS[int(idx) % len(ANNOT_COLORS)]

    def _draw_tag(self, draw, x1, y1, x2, y2, text, col, font, nw, nh):
        try:
            tb = draw.textbbox((0, 0), text, font=font)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
        except Exception:
            tw, th = len(text) * 8, 14
        ty = y1 - th - 7
        if ty < 0:
            ty = min(nh - th - 4, y1 + 2)
        tx = min(max(0, x1), max(0, nw - tw - 8))
        draw.rectangle([tx, ty, tx + tw + 6, ty + th + 5], fill=col)
        lum = 0.299 * col[0] + 0.587 * col[1] + 0.114 * col[2]
        fg = (17, 24, 39) if lum > 150 else (255, 255, 255)
        draw.text((tx + 3, ty + 1), text, fill=fg, font=font)

    def _handle_points_disp(self, x1, y1, x2, y2):
        return [
            (x1, y1), (x2, y1), (x2, y2), (x1, y2),
            ((x1 + x2) / 2, y1), (x2, (y1 + y2) / 2),
            ((x1 + x2) / 2, y2), (x1, (y1 + y2) / 2),
        ]

    # ---------- 图片列表与切换 ----------
    def _guard_auto_busy(self):
        if self._auto_running:
            self._set_status("自动标注全部进行中，请等结束或先点停止")
            return True
        return False

    def open_images(self):
        if self._guard_auto_busy():
            return
        paths = filedialog.askopenfilenames(
            parent=self, title="选择图片",
            filetypes=[("图片文件", "*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff"),
                       ("所有文件", "*.*")])
        if not paths:
            return
        files = [Path(p) for p in paths
                 if Path(p).is_file() and Path(p).suffix.lower() in IMAGE_EXTS]
        if not files:
            self._set_status("没有可用的图片文件")
            return
        self._set_images(files)

    def open_folder(self):
        if self._guard_auto_busy():
            return
        folder = filedialog.askdirectory(parent=self, title="选择图片文件夹")
        if not folder:
            return
        root = Path(folder)
        out_res = None
        try:
            out_res = self._current_out().resolve()
        except Exception:
            pass
        skip_dirs = {".git", "__pycache__", "node_modules", "runs", "records", ".venv", "venv"}
        paths = []
        try:
            for p in sorted(root.rglob("*")):
                if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS or p.name.startswith("."):
                    continue
                if any(part in skip_dirs for part in p.parts):
                    continue
                if out_res is not None:
                    try:
                        if out_res in p.resolve().parents or p.resolve() == out_res:
                            continue
                    except Exception:
                        pass
                paths.append(p)
                if len(paths) >= 3000:
                    break
        except Exception as e:
            self._set_status(f"读取文件夹失败: {e}")
            return
        if not paths:
            messagebox.showinfo("没有图片", f"文件夹里没有找到支持的图片：\n{root}", parent=self)
            return
        self._set_images(paths)

    def _set_images(self, paths):
        self.images = [Path(p) for p in paths]
        self.boxes = {}
        self.dirty = set()
        self.saved = set()
        self.undo_stack = []
        self.sel = None
        self.drag = None
        counts = Counter(p.stem for p in self.images)
        self._out_stems = {}
        self._pil_cache.clear()
        for i, p in enumerate(self.images):
            self._out_stems[i] = f"{p.stem}_{i + 1}" if counts[p.stem] > 1 else p.stem
        self.idx = -1
        self._pil = None
        self._img_size = (0, 0)
        self._base_key = None
        self._base_small = None
        if self.images:
            self._show_index(0)
            self._set_status(f"已加载 {len(self.images)} 张图片：可点「自动标注当前/全部」或直接拖拽画框")
        else:
            self.file_var.set("未打开图片")
            self.nav_var.set("0 / 0")
            self._sync_listbox()
            self._render()
        self._refresh_dataset_info()

    def _step(self, delta):
        if not self.images:
            return
        ni = self.idx + delta
        if ni < 0:
            self._set_status("已经是第一张")
            return
        if ni >= len(self.images):
            self._set_status("已经是最后一张")
            return
        self._show_index(ni)

    def _show_index(self, i):
        if not (0 <= i < len(self.images)):
            return
        self.idx = i
        self.sel = None
        self.drag = None
        self.undo_stack = []
        self.nav_var.set(f"{i + 1} / {len(self.images)}")
        self._update_file_var()
        p = self.images[i]
        try:
            self._pil = self._get_pil(i)
        except Exception as e:
            self._pil = None
            self._img_size = (0, 0)
            self._base_key = None
            self._base_small = None
            self.boxes.setdefault(i, [])
            self._sync_listbox()
            self._render()
            self._set_status(f"图片读取失败: {p.name} ({e})")
            return
        self._img_size = self._pil.size
        self._base_key = None
        self._base_small = None
        self.boxes.setdefault(i, [])
        self._sync_listbox()
        self._render()

    def _update_file_var(self):
        if self.idx < 0 or not self.images:
            self.file_var.set("未打开图片")
            self._refresh_dataset_info()
            return
        p = self.images[self.idx]
        mark = "  ● 未保存" if self.idx in self.dirty else ("  ✓ 已保存" if self.idx in self.saved else "")
        self.file_var.set(f"{p.name}{mark}   共 {len(self.images)} 张")
        self._refresh_dataset_info()

    def _refresh_dataset_info(self):
        try:
            n = len(self.images)
            if n == 0:
                self.info_var.set("")
                return
            txt = f"已保存 {len(self.saved)} / {n} 张"
            if self.dirty:
                txt += f" · 未保存 {len(self.dirty)} 张"
            self.info_var.set(txt)
        except Exception:
            pass

    def _get_pil(self, i):
        """带 LRU 缓存的图片解码：上一张/下一张来回切换时无需重复解码。"""
        if i in self._pil_cache:
            self._pil_cache.move_to_end(i)
            return self._pil_cache[i]
        with Image.open(self.images[i]) as im:
            img = ImageOps.exif_transpose(im).convert("RGB").copy()
        self._pil_cache[i] = img
        while len(self._pil_cache) > 4:
            self._pil_cache.popitem(last=False)
        return img

    # ---------- 渲染 ----------
    def _on_canvas_configure(self, event):
        if self._render_after is not None:
            try:
                self.after_cancel(self._render_after)
            except Exception:
                pass
        self._render_after = self.after(25, self._render)

    def _request_render(self):
        """拖动时把多次重绘合并到下一帧，避免鼠标事件刷屏造成卡顿。"""
        if self._render_after is not None:
            return
        self._render_after = self.after(10, self._render)

    def _cur_boxes(self):
        if self.idx < 0:
            return []
        return self.boxes.setdefault(self.idx, [])

    def _render(self):
        if self._render_after is not None:
            try:
                self.after_cancel(self._render_after)
            except Exception:
                pass
            self._render_after = None
        if not self.alive:
            return
        try:
            cw = self.canvas.winfo_width()
            ch = self.canvas.winfo_height()
        except Exception:
            return
        if cw < 20 or ch < 20:
            return
        self.canvas.delete("all")
        if self.idx < 0 or self._pil is None or self._img_size == (0, 0):
            self.canvas.create_text(
                cw // 2, ch // 2,
                text="打开图片或文件夹开始标注\n支持自动标注当前/全部图片，再手动框选修正\n最后保存为 YOLO 数据集（images + labels + data.yaml）",
                fill=MUTED, font=("Microsoft YaHei UI", 12), justify="center",
                width=max(200, cw - 40))
            return
        fw, fh = self._img_size
        scale = min(cw / fw, ch / fh)
        nw, nh = max(1, int(round(fw * scale))), max(1, int(round(fh * scale)))
        ox, oy = (cw - nw) // 2, (ch - nh) // 2
        self._disp = (ox, oy, nw, nh)
        key = (nw, nh)
        if self._base_key != key or self._base_small is None:
            self._base_small = self._pil.resize((nw, nh), Image.BILINEAR)
            self._base_key = key
        img = self._base_small.copy()
        draw = ImageDraw.Draw(img)
        font = self._font(13)
        sx = nw / fw
        sy = nh / fh
        boxes = self._cur_boxes()
        for i, b in enumerate(boxes):
            col = ANNOT_SELECTED if i == self.sel else self._class_color(b.get("cls", ""))
            x1 = int(round(b["x1"] * sx))
            y1 = int(round(b["y1"] * sy))
            x2 = int(round(b["x2"] * sx))
            y2 = int(round(b["y2"] * sy))
            if i == self.sel:
                draw.rectangle([x1 - 1, y1 - 1, x2 + 1, y2 + 1], outline=(255, 255, 255), width=1)
            draw.rectangle([x1, y1, x2, y2], outline=col, width=3 if i == self.sel else 2)
            label = str(b.get("cls", ""))
            if b.get("conf") is not None:
                try:
                    label += f" {float(b['conf']):.2f}"
                except Exception:
                    pass
            self._draw_tag(draw, x1, y1, x2, y2, label, col, font, nw, nh)
            if i == self.sel:
                for hx, hy in self._handle_points_disp(x1, y1, x2, y2):
                    draw.rectangle([hx - 4, hy - 4, hx + 4, hy + 4], fill=col, outline=(255, 255, 255))
        d = self.drag
        if d and d["mode"] == "new":
            sx1, sy1 = d["start"]
            sx2, sy2 = d.get("cur", d["start"])
            x1 = int(round(min(sx1, sx2) * sx))
            y1 = int(round(min(sy1, sy2) * sy))
            x2 = int(round(max(sx1, sx2) * sx))
            y2 = int(round(max(sy1, sy2) * sy))
            draw.rectangle([x1, y1, x2, y2], outline=ANNOT_NEW, width=2)
            txt = f"{d.get('cls', '')} {int(abs(sx2 - sx1))}×{int(abs(sy2 - sy1))}"
            self._draw_tag(draw, x1, y1, x2, y2, txt, ANNOT_NEW, font, nw, nh)
        try:
            if self._photo is None or self._photo.width() != nw or self._photo.height() != nh:
                self._photo = ImageTk.PhotoImage(img)
            else:
                self._photo.paste(img)
            self.canvas.create_image(ox, oy, anchor="nw", image=self._photo)
        except Exception:
            pass

    def _to_img(self, wx, wy, clamp=True):
        if not self._disp or self._img_size == (0, 0):
            return None
        ox, oy, nw, nh = self._disp
        fw, fh = self._img_size
        x = (wx - ox) * fw / max(1, nw)
        y = (wy - oy) * fh / max(1, nh)
        if clamp:
            x = min(max(x, 0.0), fw - 1.0)
            y = min(max(y, 0.0), fh - 1.0)
        return x, y

    def _tol_img(self):
        ox, oy, nw, nh = self._disp
        fw, fh = self._img_size
        return max(6.0, 9 * fw / max(1, nw)), max(6.0, 9 * fh / max(1, nh))

    def _handle_at(self, ix, iy, box):
        x1, y1, x2, y2 = box
        tolx, toly = self._tol_img()
        pts = {
            "nw": (x1, y1), "ne": (x2, y1), "se": (x2, y2), "sw": (x1, y2),
            "n": ((x1 + x2) / 2, y1), "e": (x2, (y1 + y2) / 2),
            "s": ((x1 + x2) / 2, y2), "w": (x1, (y1 + y2) / 2),
        }
        for name in self.HANDLES:
            px, py = pts[name]
            if abs(ix - px) <= tolx and abs(iy - py) <= toly:
                return name
        return None

    def _hit_box(self, ix, iy):
        boxes = self._cur_boxes()
        for i in range(len(boxes) - 1, -1, -1):
            b = boxes[i]
            if b["x1"] <= ix <= b["x2"] and b["y1"] <= iy <= b["y2"]:
                return i
        return None

    # ---------- 撤销 / 选择 / 列表框 ----------
    def _snapshot(self):
        return [dict(b) for b in self._cur_boxes()]

    def _push_undo(self):
        self.undo_stack.append(self._snapshot())
        if len(self.undo_stack) > 50:
            del self.undo_stack[:len(self.undo_stack) - 50]

    def _push_snapshot(self, snap):
        self.undo_stack.append([dict(b) for b in snap])
        if len(self.undo_stack) > 50:
            del self.undo_stack[:len(self.undo_stack) - 50]

    def _mark_dirty(self, i):
        self.dirty.add(i)
        self.saved.discard(i)
        self._update_file_var()

    def _undo(self):
        if self.idx < 0:
            return
        if not self.undo_stack:
            self._set_status("没有可撤销的操作")
            return
        self.boxes[self.idx] = self.undo_stack.pop()
        self.sel = None
        self.drag = None
        self._mark_dirty(self.idx)
        self._sync_listbox()
        self._render()
        self._set_status("已撤销上一步")

    def _sync_listbox(self):
        self._syncing_list = True
        try:
            self.box_list.delete(0, tk.END)
            boxes = self._cur_boxes()
            for i, b in enumerate(boxes):
                if b.get("conf") is not None:
                    try:
                        suffix = f"  {float(b['conf']):.2f}"
                    except Exception:
                        suffix = "  自动"
                else:
                    suffix = "  手动"
                self.box_list.insert(tk.END, f"{i + 1}. {b.get('cls', '')}{suffix}")
            if self.sel is not None and 0 <= self.sel < len(boxes):
                self.box_list.selection_set(self.sel)
                self.box_list.see(self.sel)
            self.count_var.set(f"当前图片共 {len(boxes)} 个框")
        except Exception:
            pass
        finally:
            self._syncing_list = False

    def _sync_cls_to_sel(self):
        boxes = self._cur_boxes()
        if self.sel is not None and 0 <= self.sel < len(boxes):
            self.cls_var.set(str(boxes[self.sel].get("cls", "")))

    def _on_list_select(self, event=None):
        if self._syncing_list:
            return
        sel = self.box_list.curselection()
        if not sel:
            return
        i = int(sel[0])
        boxes = self._cur_boxes()
        if 0 <= i < len(boxes):
            self.sel = i
            self._sync_cls_to_sel()
            self._render()

    # ---------- 类别 ----------
    def _add_class(self):
        name = self.new_cls_var.get().strip()
        if not name:
            self._set_status("请输入新类别名称，例如：我的猫")
            return
        cid = self._ensure_class(name)
        self.new_cls_var.set("")
        self.cls_var.set(name)
        self._refresh_class_values()
        try:
            self._persist_dataset_meta(self._current_out())
        except Exception as e:
            self._set_status(f"类别已加入当前会话（写入输出目录失败: {e}）")
            return
        self._set_status(f"已添加类别「{name}」（编号 {cid}），已写入 data.yaml / classes.txt")

    def _apply_class_to_selected(self):
        name = self.cls_var.get().strip()
        if not name:
            self._set_status("请先填写或选择类别名称")
            return
        self._ensure_class(name)
        self._refresh_class_values()
        boxes = self._cur_boxes()
        if self.sel is None or not (0 <= self.sel < len(boxes)):
            self._set_status(f"当前类别: {name}（点选一个框后可修改其类别）")
            return
        b = boxes[self.sel]
        if str(b.get("cls", "")) == name:
            self._set_status(f"该框类别已经是「{name}」")
            return
        self._push_undo()
        b["cls"] = name
        b["conf"] = None
        self._mark_dirty(self.idx)
        self._sync_listbox()
        self._render()
        self._set_status(f"已将选中的框类别改为「{name}」")

    # ---------- 鼠标 / 键盘 ----------
    def _on_press(self, event):
        if self._guard_auto_busy():
            return
        if self.idx < 0 or self._pil is None:
            return
        try:
            self.focus_set()
        except Exception:
            pass
        pt = self._to_img(event.x, event.y)
        if pt is None:
            return
        ix, iy = pt
        boxes = self._cur_boxes()
        if self.sel is not None and 0 <= self.sel < len(boxes):
            b = boxes[self.sel]
            h = self._handle_at(ix, iy, (b["x1"], b["y1"], b["x2"], b["y2"]))
            if h:
                self.drag = {
                    "mode": "resize", "idx": self.sel, "handle": h,
                    "orig": (b["x1"], b["y1"], b["x2"], b["y2"]),
                    "snap": self._snapshot(), "start": (ix, iy), "cur": (ix, iy), "changed": False,
                }
                return
        hit = self._hit_box(ix, iy)
        if hit is not None:
            self.sel = hit
            b = boxes[hit]
            self.drag = {
                "mode": "move", "idx": hit,
                "orig": (b["x1"], b["y1"], b["x2"], b["y2"]),
                "snap": self._snapshot(), "start": (ix, iy), "cur": (ix, iy), "moved": False,
            }
            self._sync_cls_to_sel()
            self._sync_listbox()
            self._render()
            return
        label = self.cls_var.get().strip() or self._default_class()
        if not label:
            self._set_status("请在右侧填写「当前类别」，或在组合框里选择一个类别")
            return
        self.cls_var.set(label)
        self.sel = None
        self.drag = {"mode": "new", "start": (ix, iy), "cur": (ix, iy), "cls": label}
        self._sync_listbox()
        self._render()

    def _on_motion(self, event):
        d = self.drag
        if not d:
            return
        pt = self._to_img(event.x, event.y)
        if pt is None:
            return
        ix, iy = pt
        d["cur"] = (ix, iy)
        boxes = self._cur_boxes()
        if d["mode"] == "new":
            self._request_render()
            return
        if d["mode"] == "move":
            b = boxes[d["idx"]]
            ox1, oy1, ox2, oy2 = d["orig"]
            fw, fh = self._img_size
            dx = ix - d["start"][0]
            dy = iy - d["start"][1]
            bw, bh = ox2 - ox1, oy2 - oy1
            nx1 = min(max(0.0, ox1 + dx), max(0.0, fw - bw))
            ny1 = min(max(0.0, oy1 + dy), max(0.0, fh - bh))
            if abs(dx) > 0.01 or abs(dy) > 0.01:
                d["moved"] = True
            b["x1"], b["y1"], b["x2"], b["y2"] = nx1, ny1, nx1 + bw, ny1 + bh
            self._request_render()
            return
        if d["mode"] == "resize":
            b = boxes[d["idx"]]
            ox1, oy1, ox2, oy2 = d["orig"]
            h = d["handle"]
            fw, fh = self._img_size
            x1, y1, x2, y2 = ox1, oy1, ox2, oy2
            if "w" in h:
                x1 = min(max(0.0, ix), x2 - 2.0)
            if "e" in h:
                x2 = max(min(fw, ix), x1 + 2.0)
            if "n" in h:
                y1 = min(max(0.0, iy), y2 - 2.0)
            if "s" in h:
                y2 = max(min(fh, iy), y1 + 2.0)
            b["x1"], b["y1"], b["x2"], b["y2"] = x1, y1, x2, y2
            d["changed"] = True
            self._request_render()

    def _on_release(self, event):
        d = self.drag
        if not d:
            return
        self.drag = None
        boxes = self._cur_boxes()
        if d["mode"] == "new":
            x1, y1 = d["start"]
            x2, y2 = d.get("cur", d["start"])
            bx1, bx2 = sorted((x1, x2))
            by1, by2 = sorted((y1, y2))
            if bx2 - bx1 < 3 or by2 - by1 < 3:
                self._render()
                self._set_status("框太小，已取消")
                return
            self._push_undo()
            boxes.append({
                "x1": float(bx1), "y1": float(by1), "x2": float(bx2), "y2": float(by2),
                "cls": d["cls"], "conf": None,
            })
            self.sel = len(boxes) - 1
            self._mark_dirty(self.idx)
            self._sync_listbox()
            self._render()
            self._set_status(f"已添加手动框: {d['cls']}（{bx2 - bx1:.0f}×{by2 - by1:.0f}px）")
            return
        if d["mode"] == "move":
            if d.get("moved"):
                self._push_snapshot(d["snap"])
                self._mark_dirty(self.idx)
                self._set_status("已移动框")
            else:
                b = boxes[d["idx"]]
                b["x1"], b["y1"], b["x2"], b["y2"] = d["orig"]
            self._sync_listbox()
            self._render()
            return
        if d["mode"] == "resize":
            if d.get("changed"):
                self._push_snapshot(d["snap"])
                self._mark_dirty(self.idx)
                self._set_status("已调整框大小")
            self._sync_listbox()
            self._render()

    def _on_right_click(self, event):
        if self._guard_auto_busy():
            return
        if self.idx < 0 or self._pil is None:
            return
        pt = self._to_img(event.x, event.y)
        if pt is None:
            return
        ix, iy = pt
        hit = self._hit_box(ix, iy)
        if hit is None:
            return
        self._push_undo()
        boxes = self._cur_boxes()
        b = boxes.pop(hit)
        self.sel = None
        self._mark_dirty(self.idx)
        self._sync_listbox()
        self._render()
        self._set_status(f"已删除框: {b.get('cls', '')}")

    def _delete_selected(self):
        if self._guard_auto_busy():
            return
        boxes = self._cur_boxes()
        if self.sel is None or not (0 <= self.sel < len(boxes)):
            self._set_status("请先点选一个框")
            return
        self._push_undo()
        b = boxes.pop(self.sel)
        self.sel = None
        self._mark_dirty(self.idx)
        self._sync_listbox()
        self._render()
        self._set_status(f"已删除框: {b.get('cls', '')}")

    def _clear_current(self):
        if self._guard_auto_busy():
            return
        boxes = self._cur_boxes()
        if not boxes:
            self._set_status("当前图片没有框")
            return
        self._push_undo()
        self.boxes[self.idx] = []
        self.sel = None
        self._mark_dirty(self.idx)
        self._sync_listbox()
        self._render()
        self._set_status("已清空当前图片的框（可 Ctrl+Z 撤销）")

    def _on_delete_key(self, event=None):
        if self._typing():
            return None
        self._delete_selected()
        return "break"

    def _on_undo_key(self, event=None):
        if self._typing():
            return None
        self._undo()
        return "break"

    def _on_left_key(self, event=None):
        if self._typing():
            return None
        self._step(-1)
        return "break"

    def _on_right_key(self, event=None):
        if self._typing():
            return None
        self._step(1)
        return "break"

    def _on_escape_key(self, event=None):
        if self._typing():
            try:
                self.canvas.focus_set()
            except Exception:
                pass
            return "break"
        self._close()
        return "break"

    def _on_save_key(self, event=None):
        self._save_current()
        return "break"

    def _on_auto_key(self, event=None):
        if self._typing():
            return None
        self.auto_current()
        return "break"

    def _on_home_key(self, event=None):
        if self._typing():
            return None
        if self.images:
            self._show_index(0)
        return "break"

    def _on_end_key(self, event=None):
        if self._typing():
            return None
        if self.images:
            self._show_index(len(self.images) - 1)
        return "break"

    # ---------- 自动标注 ----------
    def _get_auto_model(self):
        path = self._model_path()
        if self._auto_model is not None and self._auto_model_path == path:
            return self._auto_model
        from ultralytics import YOLO
        m = YOLO(path)
        self._auto_model = m
        self._auto_model_path = path
        try:
            names = m.names
            if isinstance(names, dict):
                self._auto_names = [str(names[k]) for k in sorted(names, key=lambda x: int(x))]
            else:
                self._auto_names = [str(x) for x in names]
        except Exception:
            self._auto_names = []
        self._refresh_class_values()
        return m

    def _predict_boxes(self, model, bgr, conf):
        device = getattr(self.main, "device", "cpu")
        r = model.predict(bgr, conf=float(conf), imgsz=640, device=device, verbose=False)[0]
        h, w = bgr.shape[:2]
        return self._boxes_from_result(r, w, h)

    def _boxes_from_result(self, r, w, h):
        out = []
        names = getattr(r, "names", {}) or {}
        boxes = getattr(r, "boxes", None)
        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy
            cls = boxes.cls
            cf = boxes.conf
            for j in range(len(xyxy)):
                x1, y1, x2, y2 = [float(v) for v in xyxy[j].tolist()]
                ci = int(cls[j].item()) if cls is not None else 0
                cv_ = float(cf[j].item()) if cf is not None else 0.0
                name = str(names.get(ci, str(ci))) if isinstance(names, dict) else str(ci)
                out.append({
                    "x1": max(0.0, min(w - 1.0, x1)), "y1": max(0.0, min(h - 1.0, y1)),
                    "x2": max(0.0, min(w - 1.0, x2)), "y2": max(0.0, min(h - 1.0, y2)),
                    "cls": name, "conf": round(cv_, 3),
                })
        return out

    def auto_current(self):
        if self.idx < 0 or self._pil is None:
            self._set_status("请先打开图片")
            return
        if self._guard_auto_busy():
            return
        self._set_status("正在自动标注当前图片…")
        try:
            self.update_idletasks()
        except Exception:
            pass
        try:
            model = self._get_auto_model()
            bgr = cv2.cvtColor(np.array(self._pil), cv2.COLOR_RGB2BGR)
            boxes = self._predict_boxes(model, bgr, float(self.conf_var.get()))
        except Exception as e:
            messagebox.showerror("自动标注失败", f"模型加载或推理失败：\n{e}", parent=self)
            self._set_status("自动标注失败")
            return
        self._push_undo()
        self.boxes[self.idx] = boxes
        self.sel = None
        for b in boxes:
            self._ensure_class(b["cls"])
        self._refresh_class_values()
        self._mark_dirty(self.idx)
        self._sync_listbox()
        self._render()
        self._set_status(f"自动标注当前完成：{len(boxes)} 个框（可手动修正后保存）")

    def auto_all(self):
        if not self.images:
            self._set_status("请先打开图片或文件夹")
            return
        if self._auto_running:
            return
        path = self._model_path()
        conf = float(self.conf_var.get())
        try:
            model = self._get_auto_model()
        except Exception as e:
            messagebox.showerror("自动标注失败", f"模型加载失败：\n{e}", parent=self)
            self._set_status("自动标注失败")
            return
        skip_existing = bool(self.skip_auto_var.get())
        if skip_existing:
            skip_set = {i for i in range(len(self.images))
                        if self.boxes.get(i) or i in self.saved}
        else:
            skip_set = set()
        todo = [i for i in range(len(self.images)) if i not in skip_set]
        if not todo:
            self.auto_info_var.set(
                f"全部 {len(self.images)} 张都已有标注，已跳过（取消勾选「跳过已有框的图片」可重新标注）")
            self._set_status("没有需要自动标注的图片（均已存在标注）")
            return
        self._auto_plan_total = len(todo)
        self._auto_plan_done = 0
        self._auto_plan_skipped = len(skip_set)
        self._auto_t0 = time.perf_counter()
        self._auto_running = True
        self.stop_event.clear()
        self.auto_cur_btn.configure(state="disabled")
        self.auto_all_btn.configure(state="disabled")
        self.auto_stop_btn.configure(state="normal")
        try:
            self.auto_bar.configure(maximum=max(1, len(todo)), value=0)
        except Exception:
            pass
        skip_txt = f"（跳过已有标注 {len(skip_set)} 张）" if skip_set else ""
        self.auto_info_var.set(f"准备自动标注 {len(todo)} 张图片{skip_txt}…")
        self._set_status("自动标注全部：进行中…")
        self._auto_thread = threading.Thread(
            target=self._auto_worker, args=(model, conf, todo), daemon=True)
        self._auto_thread.start()

    def _auto_worker(self, model, conf, todo):
        try:
            total = len(todo)
            done = 0
            batch_size = 8
            device = getattr(self.main, "device", "cpu")
            for k in range(0, total, batch_size):
                if self.stop_event.is_set():
                    self._auto_queue.put(("stopped", done, total))
                    return
                chunk = []
                for i in todo[k:k + batch_size]:
                    p = self.images[i]
                    try:
                        with Image.open(p) as im:
                            im = ImageOps.exif_transpose(im).convert("RGB")
                            bgr = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
                        chunk.append((i, bgr))
                    except Exception:
                        self._auto_queue.put(("skip", i))
                        done += 1
                        self._auto_queue.put(("tick", done))
                if not chunk:
                    continue
                self._auto_queue.put(
                    ("progress", done, total, self.images[chunk[0][0]].name))
                results = model.predict(
                    [b for _i, b in chunk], conf=float(conf), imgsz=640,
                    device=device, verbose=False)
                for (i, bgr), r in zip(chunk, results):
                    if self.stop_event.is_set():
                        self._auto_queue.put(("stopped", done, total))
                        return
                    h, w = bgr.shape[:2]
                    boxes = self._boxes_from_result(r, w, h)
                    self._auto_queue.put(("result", i, boxes))
                    done += 1
                    self._auto_queue.put(("tick", done))
            self._auto_queue.put(("done", done, total))
        except Exception as e:
            self._auto_queue.put(("error", str(e)))

    def _set_auto_progress(self, done, total):
        try:
            self.auto_bar.configure(maximum=max(1, total), value=min(done, total))
        except Exception:
            pass

    def _stop_auto(self):
        if self._auto_running:
            self.stop_event.set()
            self.auto_info_var.set("正在停止自动标注…")

    def _finish_auto(self, msg):
        self._auto_running = False
        try:
            self.auto_cur_btn.configure(state="normal")
            self.auto_all_btn.configure(state="normal")
            self.auto_stop_btn.configure(state="disabled")
            self._update_file_var()
            self._sync_listbox()
            self._render()
        except Exception:
            pass
        self._set_status(msg)

    def _poll_auto(self):
        self._poll_id = None
        if not self.alive:
            return
        try:
            while True:
                msg = self._auto_queue.get_nowait()
                kind = msg[0]
                if kind == "names":
                    self._auto_names = msg[1]
                    self._refresh_class_values()
                elif kind == "progress":
                    done, total, name = msg[1], msg[2], msg[3]
                    self._auto_plan_done = done
                    self._set_auto_progress(done, total)
                    skip_txt = (f"（跳过已有标注 {self._auto_plan_skipped} 张）"
                                if self._auto_plan_skipped else "")
                    self.auto_info_var.set(
                        f"正在自动标注 {min(done + 1, total)}/{total}：{name}{skip_txt}")
                    self._set_status(f"自动标注中 {done}/{total} …")
                elif kind == "tick":
                    done = msg[1]
                    self._auto_plan_done = done
                    self._set_auto_progress(done, self._auto_plan_total)
                    self._set_status(f"自动标注中 {done}/{self._auto_plan_total} …")
                elif kind == "result":
                    i, boxes = msg[1], msg[2]
                    self.boxes[i] = boxes
                    for b in boxes:
                        self._ensure_class(b["cls"])
                    self._mark_dirty(i)
                    if i == self.idx:
                        self.sel = None
                        self.undo_stack = []
                        self._sync_listbox()
                        self._render()
                    self._refresh_class_values()
                elif kind == "skip":
                    pass
                elif kind == "stopped":
                    done, total = msg[1], msg[2]
                    self.auto_info_var.set(f"已停止自动标注：完成 {done}/{total} 张")
                    self._finish_auto(f"自动标注已停止（完成 {done}/{total} 张）")
                elif kind == "done":
                    done, total = msg[1], msg[2]
                    elapsed = max(0.0, time.perf_counter() - self._auto_t0)
                    skip_txt = (f"，跳过已有标注 {self._auto_plan_skipped} 张"
                                if self._auto_plan_skipped else "")
                    self._set_auto_progress(total, total)
                    self.auto_info_var.set(
                        f"自动标注完成：{done} 张（{elapsed:.1f}s）{skip_txt}")
                    self._finish_auto(
                        f"自动标注完成：{done} 张图片{skip_txt}，用时 {elapsed:.1f}s，请检查并点击「保存全部」")
                elif kind == "error":
                    self._finish_auto("自动标注失败")
                    messagebox.showerror("自动标注失败", f"模型加载或推理失败：\n{msg[1]}", parent=self)
        except queue.Empty:
            pass
        except Exception:
            pass
        try:
            if self.alive and self.winfo_exists():
                self._poll_id = self.after(100, self._poll_auto)
        except Exception:
            pass

    # ---------- 保存 ----------
    def _current_out(self):
        raw = self.out_var.get().strip() or str(HERE / "annotated_dataset")
        p = Path(raw).expanduser()
        if not p.is_absolute():
            p = HERE / p
        return p

    def _choose_out(self):
        d = filedialog.askdirectory(parent=self, title="选择标注输出目录",
                                    initialdir=str(self._current_out().parent))
        if d:
            self.out_var.set(d)
            self._on_out_changed()

    def _on_out_changed(self):
        raw = self.out_var.get().strip()
        if not raw:
            out = HERE / "annotated_dataset"
        else:
            out = Path(raw).expanduser()
            if not out.is_absolute():
                out = HERE / out
        self.out_dir = out
        self.out_var.set(str(out))
        self._load_out_classes(out)
        self._refresh_class_values()
        try:
            self.main._saved_annot_out = str(out)
            self.main._schedule_save()
        except Exception:
            pass
        self._set_status(f"输出目录: {out}")

    def _split_for(self, i, n, mode):
        if mode == "训练集":
            return "train"
        if mode == "验证集":
            return "val"
        if n < 2:
            return "train"
        if n < 5:
            return "val" if i == n - 1 else "train"
        return "val" if i % 5 == 4 else "train"

    def _save_current(self):
        if self.idx < 0:
            self._set_status("请先打开图片")
            return
        if self._guard_auto_busy():
            return
        self._save_indices([self.idx])

    def _save_all(self):
        if not self.images:
            self._set_status("请先打开图片")
            return
        if self._guard_auto_busy():
            return
        idxs = sorted(self.dirty & set(self.boxes.keys()))
        if not idxs:
            self._set_status("没有待保存的标注（自动/手动修改后才会标记为未保存）")
            return
        self._save_indices(idxs)

    def _save_indices(self, idxs):
        try:
            out = self._current_out()
            self.out_dir = out
            self.out_var.set(str(out))
            try:
                self.main._saved_annot_out = str(out)
                self.main._schedule_save()
            except Exception:
                pass
            for sub in ("images/train", "images/val", "labels/train", "labels/val"):
                (out / sub).mkdir(parents=True, exist_ok=True)
            mode = self.split_var.get()
            n = len(self.images)
            saved_imgs = 0
            saved_boxes = 0
            t_cnt = 0
            v_cnt = 0
            total_save = len(idxs)
            for pos, i in enumerate(idxs):
                if total_save > 3 and pos % 3 == 0:
                    self._set_status(f"正在保存 {pos + 1}/{total_save} …")
                    try:
                        self.update_idletasks()
                    except Exception:
                        pass
                if not (0 <= i < n):
                    continue
                p = self.images[i]
                boxes = self.boxes.get(i, [])
                split = self._split_for(i, n, mode)
                stem = self._out_stems.get(i, p.stem)
                try:
                    with Image.open(p) as im:
                        im = ImageOps.exif_transpose(im).convert("RGB")
                        fw, fh = im.size
                        im.save(out / "images" / split / f"{stem}.jpg", format="JPEG", quality=95)
                except Exception as e:
                    raise RuntimeError(f"图片 {p.name} 保存失败：{e}")
                lines = []
                for b in boxes:
                    name = str(b.get("cls", "")).strip()
                    if not name:
                        continue
                    cid = self._ensure_class(name)
                    x1 = max(0.0, min(float(fw), float(b["x1"])))
                    x2 = max(0.0, min(float(fw), float(b["x2"])))
                    y1 = max(0.0, min(float(fh), float(b["y1"])))
                    y2 = max(0.0, min(float(fh), float(b["y2"])))
                    if x2 - x1 < 1 or y2 - y1 < 1:
                        continue
                    cx = (x1 + x2) / 2.0 / fw
                    cy = (y1 + y2) / 2.0 / fh
                    bw = (x2 - x1) / fw
                    bh = (y2 - y1) / fh
                    lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                (out / "labels" / split / f"{stem}.txt").write_text(
                    "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
                for other in ("train", "val"):
                    if other == split:
                        continue
                    for f in (out / "images" / other / f"{stem}.jpg",
                              out / "labels" / other / f"{stem}.txt"):
                        try:
                            if f.exists():
                                f.unlink()
                        except Exception:
                            pass
                self.dirty.discard(i)
                self.saved.add(i)
                saved_imgs += 1
                saved_boxes += len(lines)
                if split == "train":
                    t_cnt += 1
                else:
                    v_cnt += 1
            self._persist_dataset_meta(out)
            self._refresh_class_values()
            self._update_file_var()
            self._sync_listbox()
            msg = f"已保存 {saved_imgs} 张图片（{saved_boxes} 个框）到 {out} · train {t_cnt} / val {v_cnt}"
            if t_cnt == 0 or v_cnt == 0:
                msg += "（提示：训练集/验证集有一侧为空，建议至少 2 张图片，或把「保存到」设为对应集合）"
            self._set_status(msg)
        except Exception as e:
            messagebox.showerror("保存失败", str(e), parent=self)
            self._set_status("保存失败")

    def _close(self):
        self.alive = False
        self.stop_event.set()
        if self._poll_id is not None:
            try:
                self.after_cancel(self._poll_id)
            except Exception:
                pass
            self._poll_id = None
        if self._render_after is not None:
            try:
                self.after_cancel(self._render_after)
            except Exception:
                pass
            self._render_after = None
        try:
            self.main._saved_annot_out = str(self.out_dir)
            self.main._schedule_save()
        except Exception:
            pass
        if getattr(self.main, "annotation_dialog", None) is self:
            self.main.annotation_dialog = None
        try:
            self.destroy()
        except Exception:
            pass


class RecordsDialog(tk.Toplevel):
    """检测记录：自动截图/报警设置、本次会话统计、CSV 导出。"""

    def __init__(self, main):
        super().__init__(main.root)
        self.main = main
        self.alive = True
        self.title("检测记录 - YOLO 实时识别")
        self.configure(bg=BG)
        self.transient(main.root)
        self.attributes("-topmost", True)
        self.protocol("WM_DELETE_WINDOW", self._close)

        header = tk.Frame(self, bg=BG)
        header.pack(fill=tk.X, padx=16, pady=(14, 0))
        tk.Label(header, text="检测记录与报警", bg=BG, fg=FG,
                 font=("Microsoft YaHei UI", 15, "bold")).pack(anchor="w")
        tk.Label(header, text="检测到的目标自动写 CSV 日志；可开启自动截图与报警提示音",
                 bg=BG, fg=MUTED, font=("Microsoft YaHei UI", 9)).pack(anchor="w", pady=(3, 0))

        # 设置区
        box1 = tk.Frame(self, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)
        box1.pack(fill=tk.X, padx=16, pady=(10, 8))
        ttk.Checkbutton(box1, text="自动保存带框截图（检测到目标时，每 1.5 秒最多一张 → records/images）",
                        variable=main.auto_record_var, command=self._toggle_auto).pack(
            anchor="w", padx=12, pady=(10, 2))
        ttk.Checkbutton(box1, text="报警提示音（检测到目标时响铃，画面边框闪红）",
                        variable=main.alarm_var, command=self._toggle_alarm).pack(
            anchor="w", padx=12, pady=(2, 2))
        tk.Label(box1, text="检测日志始终记录：records\\detections_日期.csv（同一类别 2 秒内只记一条）",
                 bg=PANEL, fg=MUTED, font=("Microsoft YaHei UI", 9)).pack(anchor="w", padx=12, pady=(2, 8))
        self.state_var = tk.StringVar()
        tk.Label(box1, textvariable=self.state_var, bg=PANEL, fg="#7dd3fc",
                 font=("Microsoft YaHei UI", 9)).pack(anchor="w", padx=12, pady=(0, 10))

        # 统计区
        box2 = tk.Frame(self, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)
        box2.pack(fill=tk.BOTH, expand=True, padx=16, pady=(0, 8))
        self.summary_var = tk.StringVar()
        tk.Label(box2, textvariable=self.summary_var, bg=PANEL, fg=FG,
                 font=("Consolas", 11, "bold"), anchor="w").pack(
            fill=tk.X, padx=12, pady=(10, 4))
        tk.Label(box2, text="各类别累计目标数", bg=PANEL, fg=MUTED,
                 font=("Microsoft YaHei UI", 9), anchor="w").pack(fill=tk.X, padx=12)
        self.classes_text = scrolledtext.ScrolledText(
            box2, height=7, bg=DARK, fg=FG, insertbackground=FG, relief=tk.FLAT,
            font=("Consolas", 10), highlightthickness=1, highlightbackground=BORDER,
            state="disabled", wrap=tk.NONE)
        self.classes_text.pack(fill=tk.BOTH, expand=True, padx=12, pady=(4, 10))

        # 文件区
        box3 = tk.Frame(self, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)
        box3.pack(fill=tk.X, padx=16, pady=(0, 8))
        tk.Label(box3, text=f"记录文件夹：{RECORD_DIR}", bg=PANEL, fg=MUTED,
                 font=("Microsoft YaHei UI", 9), anchor="w").pack(fill=tk.X, padx=12, pady=(8, 6))
        btns = tk.Frame(box3, bg=PANEL)
        btns.pack(fill=tk.X, padx=12, pady=(0, 10))
        ttk.Button(btns, text="打开记录文件夹", style="Small.TButton",
                   command=self._open_folder).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(btns, text="导出统计 CSV", style="Small.TButton",
                   command=self._export).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(btns, text="清空统计", style="Small.TButton",
                   command=self._clear).pack(side=tk.LEFT)
        ttk.Button(btns, text="关闭", style="AccentSm.TButton",
                   command=self._close).pack(side=tk.RIGHT)

        self._refresh()
        w = min(820, max(620, main.root.winfo_width() - 80))
        h = min(660, max(500, main.root.winfo_screenheight() - 260))
        x = main.root.winfo_rootx() + max(0, (main.root.winfo_width() - w) // 2)
        y = main.root.winfo_rooty() + max(0, (main.root.winfo_height() - h) // 2)
        self.geometry(f"{w}x{h}+{x}+{y}")
        self.minsize(600, 470)
        self._poll_id = self.after(700, self._poll)

    def _toggle_auto(self):
        self.main._on_auto_record_toggle()
        self._refresh()

    def _toggle_alarm(self):
        self.main._on_alarm_toggle()
        self._refresh()

    def _poll(self):
        if not self.alive:
            return
        try:
            if not self.winfo_exists():
                return
        except Exception:
            return
        self._refresh()
        try:
            self._poll_id = self.after(700, self._poll)
        except Exception:
            pass

    def _refresh(self):
        m = self.main
        try:
            self.summary_var.set(
                f"识别帧数 {m.session_frames}      有目标帧数 {m.session_hit_frames}      累计目标数 {m.session_boxes}")
            lines = [f"{name}  ×{cnt}" for name, cnt in
                     sorted(m.session_class_counts.items(), key=lambda kv: (-kv[1], kv[0]))]
            text = "\n".join(lines) if lines else "暂时还没有检测到目标"
            self.classes_text.configure(state="normal")
            self.classes_text.delete("1.0", tk.END)
            self.classes_text.insert("1.0", text)
            self.classes_text.configure(state="disabled")
            self.state_var.set(
                f"自动截图: {'开' if m.auto_record_var.get() else '关'}      "
                f"报警提示音: {'开' if m.alarm_var.get() else '关'}      CSV 日志: 始终记录")
        except Exception:
            pass

    def _open_folder(self):
        try:
            RECORD_DIR.mkdir(parents=True, exist_ok=True)
            os.startfile(str(RECORD_DIR))
        except Exception as e:
            messagebox.showerror(APP_TITLE, f"打开文件夹失败：\n{e}", parent=self)

    def _export(self):
        m = self.main
        if not m.session_class_counts:
            messagebox.showinfo(APP_TITLE, "本次会话还没有检测到目标，暂无统计数据。", parent=self)
            return
        default = f"检测统计_{time.strftime('%Y%m%d_%H%M%S')}.csv"
        path = filedialog.asksaveasfilename(
            parent=self, title="导出检测统计", initialdir=str(HERE), initialfile=default,
            defaultextension=".csv", filetypes=[("CSV 文件", "*.csv")])
        if not path:
            return
        try:
            with open(path, "w", newline="", encoding="utf-8-sig") as f:
                w = csv.writer(f)
                w.writerow(["类别", "累计目标数"])
                for name, cnt in sorted(m.session_class_counts.items(), key=lambda kv: (-kv[1], kv[0])):
                    w.writerow([name, cnt])
                w.writerow(["合计", m.session_boxes])
            messagebox.showinfo(APP_TITLE, f"统计已导出：\n{path}", parent=self)
        except Exception as e:
            messagebox.showerror(APP_TITLE, f"导出失败：\n{e}", parent=self)

    def _clear(self):
        if messagebox.askyesno(APP_TITLE, "清空本次会话的检测统计？\n（已写入的 CSV 和截图不会被删除）", parent=self):
            self.main._reset_session_stats()
            self._refresh()

    def _close(self):
        self.alive = False
        try:
            self.after_cancel(self._poll_id)
        except Exception:
            pass
        try:
            self.grab_release()
        except Exception:
            pass
        self.destroy()


def _count_files(folder, exts):
    p = Path(folder)
    if not p.exists():
        return 0
    if p.is_file():
        try:
            return sum(1 for line in p.read_text(encoding="utf-8", errors="ignore").splitlines() if line.strip())
        except Exception:
            return 0
    return sum(1 for f in p.rglob("*") if f.suffix.lower() in exts)


def _image_stems(folder):
    p = Path(folder)
    if not p.exists() or p.is_file():
        return set()
    return {f.stem for f in p.rglob("*") if f.suffix.lower() in TRAIN_IMG_EXTS}


def _count_labels(labels_dir):
    p = Path(labels_dir)
    if not p.exists():
        return 0
    return sum(1 for f in p.rglob("*.txt"))


def _labels_dir_for(images_dir):
    """把路径中的 images 段替换为 labels（与 Ultralytics 的 img2label_paths 一致）。"""
    parts = list(Path(images_dir).parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i].lower() == "images":
            parts[i] = "labels"
            return Path(*parts)
    return Path(images_dir) / "labels"


def _max_class_id(labels_dir):
    mx = -1
    p = Path(labels_dir)
    if not p.exists():
        return mx
    for f in p.rglob("*.txt"):
        try:
            for line in f.read_text(encoding="utf-8", errors="ignore").splitlines():
                t = line.strip().split()
                if t:
                    mx = max(mx, int(float(t[0])))
        except Exception:
            continue
    return mx


def inspect_dataset_yaml(yaml_path):
    """解析并检查 YOLO 数据集配置，返回统计信息或抛出中文错误。"""
    yaml_path = Path(yaml_path)
    try:
        cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    except Exception as e:
        raise ValueError(f"data.yaml 读取/解析失败：{e}")
    if not isinstance(cfg, dict):
        raise ValueError("data.yaml 内容格式不正确（应为键值对）")
    names = cfg.get("names")
    if not names:
        raise ValueError("data.yaml 缺少 names（类别名称）")
    if isinstance(names, dict):
        try:
            names_list = [str(names[k]) for k in sorted(names, key=lambda x: int(x))]
        except Exception:
            names_list = [str(v) for v in names.values()]
    elif isinstance(names, (list, tuple)):
        names_list = [str(x) for x in names]
    else:
        raise ValueError("data.yaml 的 names 应为列表或字典")
    train_spec, val_spec = cfg.get("train"), cfg.get("val")
    if not train_spec or not val_spec:
        raise ValueError("data.yaml 缺少 train 或 val 路径")
    yaml_dir = yaml_path.parent
    base = Path(cfg.get("path") or yaml_dir)
    if not base.is_absolute():
        base_cand = (yaml_dir / base)
        base = base_cand if base_cand.exists() else base

    def resolve(spec):
        p = Path(spec)
        if p.is_absolute():
            return p
        cands = [base / p, yaml_dir / p]
        for c in cands:
            if c.exists():
                return c
        return cands[0]

    train_dir = resolve(train_spec)
    val_dir = resolve(val_spec)
    train_labels_dir = _labels_dir_for(train_dir)
    val_labels_dir = _labels_dir_for(val_dir)
    train_imgs = _count_files(train_dir, TRAIN_IMG_EXTS)
    val_imgs = _count_files(val_dir, TRAIN_IMG_EXTS)
    tr_stems, va_stems = _image_stems(train_dir), _image_stems(val_dir)
    # 标签文件是 .txt，需单独统计
    tr_lbl_stems = {f.stem for f in train_labels_dir.rglob("*.txt")} if train_labels_dir.exists() else set()
    va_lbl_stems = {f.stem for f in val_labels_dir.rglob("*.txt")} if val_labels_dir.exists() else set()
    present_tr, present_va = tr_stems & tr_lbl_stems, va_stems & va_lbl_stems
    if train_imgs == 0:
        raise ValueError(f"训练集没有图片：{train_dir}\n请检查 data.yaml 的 train 路径。")
    if val_imgs == 0:
        raise ValueError(f"验证集没有图片：{val_dir}\n请检查 data.yaml 的 val 路径。")
    if not tr_lbl_stems:
        raise ValueError(f"训练集没有标签文件（*.txt）：{train_labels_dir}\nYOLO 训练需要先标注图片。可点「生成数据集模板」查看格式。")
    if not va_lbl_stems:
        raise ValueError(f"验证集没有标签文件（*.txt）：{val_labels_dir}\n请补充验证集的 YOLO 标注。")
    return {
        "yaml": str(yaml_path),
        "train_dir": str(train_dir),
        "val_dir": str(val_dir),
        "train_imgs": train_imgs,
        "val_imgs": val_imgs,
        "train_labels": _count_labels(train_labels_dir),
        "val_labels": _count_labels(val_labels_dir),
        "train_matched": len(present_tr),
        "val_matched": len(present_va),
        "train_unlabeled": len(tr_stems - present_tr),
        "val_unlabeled": len(va_stems - present_va),
        "names": names_list,
        "classes": len(names_list),
    }


def _ultralytics_version():
    try:
        import ultralytics
        return str(getattr(ultralytics, "__version__", ""))
    except Exception:
        return ""


def _copy_dataset_split(images_dir, labels_dir, out_images_dir, out_labels_dir, log=None):
    """把一个 split 的图片与同名标签扁平复制到导出目录，返回 (图片数, 标签数)。"""
    src_img = Path(images_dir)
    out_images_dir.mkdir(parents=True, exist_ok=True)
    out_labels_dir.mkdir(parents=True, exist_ok=True)
    images = []
    if src_img.is_dir():
        for f in sorted(src_img.rglob("*")):
            if f.is_file() and f.suffix.lower() in TRAIN_IMG_EXTS:
                images.append(f)
    elif src_img.is_file():
        # 兼容 YOLO 的 train: train.txt 清单写法
        try:
            for line in src_img.read_text(encoding="utf-8", errors="ignore").splitlines():
                s = line.strip()
                if not s:
                    continue
                cand = Path(s)
                if not cand.is_absolute():
                    cand = src_img.parent / cand
                if cand.is_file():
                    images.append(cand)
        except Exception:
            pass
    lbl_map = {}
    src_lbl = Path(labels_dir)
    if src_lbl.is_dir():
        for lf in src_lbl.rglob("*.txt"):
            lbl_map.setdefault(lf.stem, lf)
    used = set()
    img_n = lbl_n = 0
    for img in images:
        stem = img.stem
        out_stem = stem
        k = 1
        while out_stem.lower() in used:
            out_stem = f"{stem}_{k}"
            k += 1
        used.add(out_stem.lower())
        shutil.copy2(img, out_images_dir / (out_stem + img.suffix.lower()))
        img_n += 1
        lf = lbl_map.get(stem)
        if lf is None:
            same = img.with_suffix(".txt")
            if same.is_file():
                lf = same
        if lf is not None:
            shutil.copy2(lf, out_labels_dir / (out_stem + ".txt"))
            lbl_n += 1
        if log and img_n % 100 == 0:
            log(f"已复制图片 {img_n} 张…")
    return img_n, lbl_n


def export_training_package(yaml_path, weights_path, save_dir, run_name,
                            out_root=None, meta=None, log=None):
    """导出可移植训练包：images/labels(train+val) + 权重 + 相对路径 data.yaml + 训练脚本/说明 + zip。

    生成的文件夹可直接复制到其它电脑，在任意安装 ultralytics 的 YOLO 环境中
    运行 `python train.py` 或 `yolo detect train data=data.yaml ...` 继续/重新训练。
    """
    def _log(text):
        if log:
            try:
                log(str(text))
            except Exception:
                pass

    yaml_path = Path(yaml_path)
    weights_path = Path(weights_path) if weights_path else None
    save_dir = Path(save_dir) if save_dir else None
    meta = dict(meta or {})
    info = inspect_dataset_yaml(yaml_path)
    names = list(info["names"])
    stamp = time.strftime("%Y%m%d-%H%M%S")
    base_name = "".join(ch if (ch.isalnum() or ch in "-_.") else "_"
                        for ch in (run_name or "trained"))[:40] or "trained"
    root = Path(out_root) if out_root else EXPORT_ROOT
    root.mkdir(parents=True, exist_ok=True)
    pkg_dir = root / f"{base_name}_export_{stamp}"
    k = 1
    while pkg_dir.exists():
        pkg_dir = root / f"{base_name}_export_{stamp}_{k}"
        k += 1
    pkg_dir.mkdir(parents=True)
    _log(f"导出训练包: {pkg_dir}")
    _log("复制训练集图片与标签…")
    tr_img, tr_lbl = _copy_dataset_split(
        info["train_dir"], _labels_dir_for(Path(info["train_dir"])),
        pkg_dir / "images" / "train", pkg_dir / "labels" / "train", _log)
    _log(f"训练集 {tr_img} 张图片 / {tr_lbl} 个标签")
    _log("复制验证集图片与标签…")
    va_img, va_lbl = _copy_dataset_split(
        info["val_dir"], _labels_dir_for(Path(info["val_dir"])),
        pkg_dir / "images" / "val", pkg_dir / "labels" / "val", _log)
    _log(f"验证集 {va_img} 张图片 / {va_lbl} 个标签")

    # 可移植 data.yaml：不写绝对 path（也不写相对 path），Ultralytics 默认相对 yaml 所在目录解析
    data_cfg = {
        "train": "images/train",
        "val": "images/val",
        "names": {i: nm for i, nm in enumerate(names)},
    }
    (pkg_dir / "data.yaml").write_text(
        yaml.safe_dump(data_cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")

    # 权重（优先带上 best.pt + last.pt）
    wdir = pkg_dir / "weights"
    wdir.mkdir(exist_ok=True)
    copied_w = []
    if save_dir is not None:
        for fn in ("best.pt", "last.pt"):
            fp = save_dir / "weights" / fn
            if fp.is_file():
                shutil.copy2(fp, wdir / fn)
                copied_w.append(fn)
    if not copied_w and weights_path is not None and weights_path.is_file():
        target = wdir / "best.pt"
        shutil.copy2(weights_path, target)
        copied_w.append("best.pt")
    w_rel = None
    if copied_w:
        w_rel = "weights/best.pt" if "best.pt" in copied_w else f"weights/{copied_w[0]}"
        _log(f"权重: {', '.join('weights/' + w for w in copied_w)}")

    # 原始训练参数与指标
    if save_dir is not None:
        for fn in ("args.yaml", "results.csv"):
            fp = save_dir / fn
            if fp.is_file():
                shutil.copy2(fp, pkg_dir / fn)
    metrics = {}
    for mk, mv in (meta.get("metrics") or {}).items():
        try:
            metrics[str(mk)] = float(mv)
        except Exception:
            pass
    train_args = dict(meta.get("train_args") or {})
    epochs = int(train_args.get("epochs") or 50)
    imgsz = int(train_args.get("imgsz") or 640)
    batch = train_args.get("batch") or 8
    base_model = str(train_args.get("base_model") or "yolo11n.pt")
    export_info = {
        "exported_at": stamp,
        "run_name": run_name,
        "ultralytics_version": _ultralytics_version(),
        "python": sys.version.split()[0],
        "dataset": {
            "train_images": tr_img, "train_labels": tr_lbl,
            "val_images": va_img, "val_labels": va_lbl,
            "classes": names, "source_yaml": str(yaml_path),
        },
        "weights": copied_w,
        "metrics": metrics,
        "train_args": train_args,
    }
    (pkg_dir / "export_info.yaml").write_text(
        yaml.safe_dump(export_info, allow_unicode=True, sort_keys=False), encoding="utf-8")

    resume_model = w_rel or base_model
    train_py = "\n".join([
        "# -*- coding: utf-8 -*-",
        '"""在其他电脑 / 其他 YOLO 环境中直接训练本训练包（需要 pip install ultralytics）。"""',
        "from pathlib import Path",
        "from ultralytics import YOLO",
        "",
        "HERE = Path(__file__).resolve().parent",
        "",
        'if __name__ == "__main__":',
        f'    # 从本次训练好的权重继续训练；想从预训练模型从头训练可改成 YOLO("{base_model}")',
        f'    model = YOLO(str(HERE / "{resume_model}"))',
        "    model.train(",
        '        data=str(HERE / "data.yaml"),',
        f"        epochs={epochs},",
        f"        imgsz={imgsz},",
        f"        batch={batch},",
        '        device=0,  # 没有 GPU 时改成 "cpu"',
        '        project=str(HERE / "runs"),',
        '        name="retrain",',
        "    )",
        "",
    ])
    (pkg_dir / "train.py").write_text(train_py, encoding="utf-8")
    train_bat = "\r\n".join([
        "@echo off",
        "chcp 65001 >nul",
        'cd /d "%~dp0"',
        "where python >nul 2>nul || (echo 未找到 Python，请先安装 Python 和 ultralytics & pause & exit /b 1)",
        "python -c \"import ultralytics\" 2>nul || python -m pip install ultralytics",
        "python train.py",
        "pause",
        "",
    ])
    (pkg_dir / "train.bat").write_text(train_bat, encoding="utf-8")

    class_txt = "\n".join(f"{i}: {nm}" for i, nm in enumerate(names))
    readme_lines = [
        "YOLO 训练包使用说明",
        "====================",
        f"导出时间: {stamp}    运行名称: {run_name or 'trained'}",
        f"数据集: 训练集 {tr_img} 张 / 验证集 {va_img} 张 / 类别 {len(names)} 个",
        "类别: " + ", ".join(f"{i}={nm}" for i, nm in enumerate(names)),
        "",
        "一、这个文件夹里有什么",
        "  images/train, images/val  训练/验证图片",
        "  labels/train, labels/val  与图片同名的 YOLO 标签 .txt",
        "  data.yaml                  可直接使用的数据集配置（相对路径，整个文件夹可随意移动）",
        "  weights/best.pt, last.pt   本次训练得到的权重（可以直接拿来推理或继续训练）",
        "  train.py / train.bat       一键重新训练脚本",
        "  args.yaml / results.csv    原始训练参数与每轮指标（来自本次训练）",
        "  export_info.yaml           导出清单与最终指标",
        "",
        "二、在其他电脑上直接用 YOLO 训练",
        "  1) 安装环境: pip install ultralytics   (如需 GPU 请按官网安装对应 PyTorch)",
        "  2) 进入本文件夹，执行:",
        "       python train.py",
        "     或者双击 train.bat",
        "     或者用 YOLO 命令行:",
        f"       yolo detect train data=data.yaml model={resume_model} epochs={epochs} imgsz={imgsz} batch={batch} device=0",
        "     也可以不用本次权重，从官方预训练模型开始:",
        f"       yolo detect train data=data.yaml model={base_model} epochs={epochs} imgsz={imgsz} batch={batch} device=0",
        "  3) 中断后用 last.pt 续训:",
        "       yolo detect train resume model=weights/last.pt",
        "  4) 推理:",
        "       yolo predict model=weights/best.pt source=图片或视频路径",
        "",
        "三、注意事项",
        "  - data.yaml 只有相对路径 train: images/train / val: images/val，",
        "    Ultralytics 会自动相对 data.yaml 所在目录解析，所以整个文件夹可复制到任意位置/任意系统。",
        "  - 如果你的 YOLO 版本较旧不认相对路径，可在 data.yaml 第一行加: path: 本文件夹绝对路径",
        "  - train.py 默认 device=0 (GPU)，没有 GPU 改成 device=\"cpu\"。",
        "  - 本训练包仅依赖 ultralytics 本身，不依赖生成它的这个软件。",
        "",
        "四、最终指标（来自本次训练）",
    ]
    if metrics:
        for mk in ("metrics/mAP50(B)", "metrics/mAP50-95(B)",
                   "metrics/precision(B)", "metrics/recall(B)"):
            if mk in metrics:
                readme_lines.append(f"  {mk}: {metrics[mk]:.4f}")
        if not any(mk in metrics for mk in ("metrics/mAP50(B)",)):
            for mk, mv in metrics.items():
                readme_lines.append(f"  {mk}: {mv:.4f}")
    else:
        readme_lines.append("  （未记录）")
    readme_lines += ["", "五、类别列表", class_txt, ""]
    (pkg_dir / "README.txt").write_text("\n".join(readme_lines), encoding="utf-8")

    # 打包 zip（单文件传输更方便；图片本身已压缩，采用快速存储模式）
    _log("压缩训练包…")
    zip_path = root / (pkg_dir.name + ".zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED, allowZip64=True) as zf:
        for fp in sorted(pkg_dir.rglob("*")):
            if fp.is_file():
                zf.write(fp, fp.relative_to(pkg_dir))
    _log(f"训练包已导出: {pkg_dir}")
    _log(f"压缩包: {zip_path}")
    return {
        "dir": str(pkg_dir),
        "zip": str(zip_path),
        "train_images": tr_img,
        "val_images": va_img,
        "weights": w_rel,
    }


class TrainingDialog(tk.Toplevel):
    """自定义数据集训练窗口：选数据集 → 设参数 → 实时看日志/进度 → 应用模型。"""

    def __init__(self, main):
        super().__init__(main.root)
        self.main = main
        self.title("训练模型 - " + APP_TITLE)
        self.configure(bg=BG)
        if ICON_PATH.exists():
            try:
                self.iconbitmap(str(ICON_PATH))
            except Exception:
                pass
        self.attributes("-topmost", True)
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.training = False
        self.alive = True
        self.stop_event = threading.Event()
        self.queue = queue.Queue()
        self.trained_path = None
        self.epochs_total = 0
        self.dataset_info = None
        self._poll_id = None
        # 导出训练包状态
        self.exporting = False
        self._last_yaml = None
        self._last_save_dir = None
        self._last_run_name = "custom"
        self._last_metrics = {}
        self._last_train_args = {}
        self._last_export_dir = None

        self._build()
        self.bind("<Escape>", lambda e: (self._on_close(), "break")[1])
        self.transient(main.root)
        self.update_idletasks()
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        w, h = min(1040, sw - 60), min(860, sh - 90)
        x = main.root.winfo_x() + (main.root.winfo_width() - w) // 2
        y = main.root.winfo_y() + 40
        x = max(0, min(x, sw - w))
        y = max(0, min(y, sh - h - 40))
        self.geometry(f"{w}x{h}+{x}+{y}")
        self.minsize(860, 660)
        try:
            self.grab_set()
        except Exception:
            pass
        self.after(120, self._poll_queue)

    # ---------- UI ----------
    def _build(self):
        header = tk.Frame(self, bg=BG)
        header.pack(fill=tk.X, padx=18, pady=(14, 6))
        tk.Label(header, text="训练自己的模型", bg=BG, fg=FG,
                 font=("Microsoft YaHei UI", 16, "bold")).pack(side=tk.LEFT)
        tk.Label(header, text="用自己的图片训练，导出可移植训练包，一键应用", bg=BG, fg=MUTED,
                 font=("Microsoft YaHei UI", 10)).pack(side=tk.LEFT, padx=(12, 0), pady=(6, 0))
        dev_txt = self.main.device_text
        if dev_txt.startswith("GPU · NVIDIA "):
            dev_txt = "GPU · " + dev_txt[len("GPU · NVIDIA "):].replace(" Laptop GPU", "")
        tk.Label(header, text=dev_txt, bg="#231a3d", fg="#c4b5fd",
                 font=("Microsoft YaHei UI", 10), padx=12, pady=5).pack(side=tk.RIGHT)

        # ---- 数据集 ----
        dbox = tk.Frame(self, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)
        dbox.pack(fill=tk.X, padx=18, pady=(8, 10))
        din = tk.Frame(dbox, bg=PANEL)
        din.pack(fill=tk.X, padx=14, pady=12)
        row = tk.Frame(din, bg=PANEL)
        row.pack(fill=tk.X)
        tk.Label(row, text="数据集", bg=PANEL, fg=FG,
                 font=("Microsoft YaHei UI", 10, "bold")).pack(side=tk.LEFT)
        self.dataset_var = tk.StringVar()
        self.dataset_entry = tk.Entry(row, textvariable=self.dataset_var, bg=BTN_BG, fg=FG,
                                      insertbackground=FG, relief=tk.FLAT,
                                      font=("Microsoft YaHei UI", 10),
                                      highlightbackground=BORDER, highlightcolor=ACCENT,
                                      highlightthickness=1, width=10)
        ttk.Button(row, text="生成数据集模板", style="Small.TButton",
                   command=self._make_template).pack(side=tk.RIGHT)
        ttk.Button(row, text="选择文件夹…", style="Small.TButton",
                   command=self._pick_folder).pack(side=tk.RIGHT, padx=(0, 6))
        ttk.Button(row, text="选择 data.yaml…", style="Small.TButton",
                   command=self._pick_yaml).pack(side=tk.RIGHT, padx=(0, 6))
        self.dataset_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(10, 8), ipady=5)
        row2 = tk.Frame(din, bg=PANEL)
        row2.pack(fill=tk.X, pady=(9, 0))
        ttk.Button(row2, text="检查数据集", style="Small.TButton",
                   command=lambda: self._resolve_dataset(show_error=True)).pack(side=tk.RIGHT)
        tk.Label(row2,
                 text="YOLO 格式：images/train、images/val + labels 标签 + data.yaml",
                 bg=PANEL, fg=MUTED, font=("Microsoft YaHei UI", 9)
                 ).pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.info_var = tk.StringVar(
            value="尚未选择数据集。没有现成数据？点「生成数据集模板」查看格式说明并打开模板文件夹。")
        self.info_label = tk.Label(din, textvariable=self.info_var, bg=PANEL, fg="#9ec1ff",
                                   font=("Microsoft YaHei UI", 9), anchor="w", justify="left",
                                   wraplength=980)
        self.info_label.pack(fill=tk.X, pady=(8, 0))

        # ---- 训练参数 ----
        pbox = tk.Frame(self, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)
        pbox.pack(fill=tk.X, padx=18, pady=(0, 10))
        pin = tk.Frame(pbox, bg=PANEL)
        pin.pack(fill=tk.X, padx=14, pady=12)

        def lab(text):
            return tk.Label(pin, text=text, bg=PANEL, fg=MUTED, font=("Microsoft YaHei UI", 9), anchor="w")

        base_vals = list(self.main.model_values) or list(MODEL_CHOICES)
        self.base_var = tk.StringVar(value="yolo11n.pt" if "yolo11n.pt" in base_vals else base_vals[0])
        self.epochs_var = tk.StringVar(value="50")
        self.imgsz_var = tk.StringVar(value="640")
        self.batch_var = tk.StringVar(value="8")
        self.name_var = tk.StringVar(value="custom")

        lab("基础模型").grid(row=0, column=0, sticky="w", padx=(0, 6), pady=5)
        ttk.Combobox(pin, textvariable=self.base_var, values=base_vals, width=13,
                     state="readonly", font=("Microsoft YaHei UI", 10)
                     ).grid(row=0, column=1, sticky="w", padx=(0, 18), pady=5)
        lab("训练轮数").grid(row=0, column=2, sticky="w", padx=(0, 6), pady=5)
        tk.Spinbox(pin, from_=1, to=1000, textvariable=self.epochs_var, width=7, bg=BTN_BG, fg=FG,
                   buttonbackground=BTN_BG, insertbackground=FG, relief=tk.FLAT,
                   font=("Consolas", 10), highlightthickness=1, highlightbackground=BORDER,
                   highlightcolor=ACCENT).grid(row=0, column=3, sticky="w", padx=(0, 18), pady=5)
        lab("图像尺寸").grid(row=0, column=4, sticky="w", padx=(0, 6), pady=5)
        self.imgsz_combo = ttk.Combobox(pin, textvariable=self.imgsz_var, width=7, state="readonly",
                                        values=["320", "480", "640", "800", "1280"],
                                        font=("Microsoft YaHei UI", 10))
        self.imgsz_combo.grid(row=0, column=5, sticky="w", padx=(0, 18), pady=5)
        lab("批大小").grid(row=0, column=6, sticky="w", padx=(0, 6), pady=5)
        self.batch_combo = ttk.Combobox(pin, textvariable=self.batch_var, width=7, state="readonly",
                                        values=["4", "8", "16", "32", "64", "auto"],
                                        font=("Microsoft YaHei UI", 10))
        self.batch_combo.grid(row=0, column=7, sticky="w", pady=5)

        lab("运行名称").grid(row=1, column=0, sticky="w", padx=(0, 6), pady=(8, 0))
        tk.Entry(pin, textvariable=self.name_var, bg=BTN_BG, fg=FG, insertbackground=FG,
                 relief=tk.FLAT, width=14, font=("Consolas", 10),
                 highlightbackground=BORDER, highlightcolor=ACCENT, highlightthickness=1
                 ).grid(row=1, column=1, sticky="w", padx=(0, 18), pady=(8, 0), ipady=4)
        lab("输出目录").grid(row=1, column=2, sticky="w", padx=(0, 6), pady=(8, 0))
        self.out_label = tk.Label(pin, text="", bg=PANEL, fg=MUTED,
                                  font=("Consolas", 9), anchor="w")
        self.out_label.grid(row=1, column=3, columnspan=5, sticky="w", pady=(8, 0))

        def _upd_out(*_):
            rn = self.name_var.get().strip() or "custom"
            self.out_label.configure(text=str(TRAIN_ROOT / rn))
        self.name_var.trace_add("write", _upd_out)
        _upd_out()

        # ---- 训练控制 ----
        cbox = tk.Frame(self, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)
        cbox.pack(fill=tk.X, padx=18, pady=(0, 10))
        cin = tk.Frame(cbox, bg=PANEL)
        cin.pack(fill=tk.X, padx=14, pady=12)
        self.start_btn = ttk.Button(cin, text="开始训练", style="Train.TButton",
                                    command=self._start_training)
        self.start_btn.pack(side=tk.LEFT, padx=(0, 8))
        self.stop_btn = ttk.Button(cin, text="停止训练", style="Small.TButton",
                                   command=self._stop_training, state="disabled")
        self.stop_btn.pack(side=tk.LEFT)
        self.progress_var = tk.StringVar(value="第 0 / 0 轮")
        tk.Label(cin, textvariable=self.progress_var, bg=PANEL, fg=FG,
                 font=("Consolas", 10)).pack(side=tk.LEFT, padx=(18, 10))
        self.run_state = tk.Label(cin, text="空闲", bg=PANEL, fg=MUTED,
                                  font=("Microsoft YaHei UI", 9), width=8)
        self.run_state.pack(side=tk.RIGHT, padx=(8, 0))
        self.progress = ttk.Progressbar(cin, style="Train.Horizontal.TProgressbar",
                                        orient=tk.HORIZONTAL, mode="determinate",
                                        maximum=100, value=0)
        self.progress.pack(side=tk.LEFT, fill=tk.X, expand=True)

        # ---- 日志 ----
        lbox = tk.Frame(self, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)
        lbox.pack(fill=tk.BOTH, expand=True, padx=18, pady=(0, 10))
        lin = tk.Frame(lbox, bg=PANEL)
        lin.pack(fill=tk.BOTH, expand=True, padx=12, pady=10)
        tk.Label(lin, text="训练日志", bg=PANEL, fg=MUTED,
                 font=("Microsoft YaHei UI", 9)).pack(anchor="w", pady=(0, 6))
        self.log_box = scrolledtext.ScrolledText(
            lin, height=10, bg=DARK, fg="#d7dde7", insertbackground=FG, relief=tk.FLAT,
            font=("Consolas", 10), wrap=tk.WORD, state="disabled")
        self.log_box.pack(fill=tk.BOTH, expand=True)

        # ---- 底部 ----
        foot = tk.Frame(self, bg=BG)
        foot.pack(fill=tk.X, padx=18, pady=(0, 14))
        self.auto_export_var = tk.BooleanVar(value=True)
        tk.Checkbutton(
            foot,
            text="训练完成后自动导出训练包（数据集 + 权重 + data.yaml + 训练脚本，可被其他 YOLO 直接训练）",
            variable=self.auto_export_var, bg=BG, fg="#9ec1ff", selectcolor=PANEL,
            activebackground=BG, activeforeground=FG,
            font=("Microsoft YaHei UI", 9), highlightthickness=0, bd=0,
            anchor="w").pack(fill=tk.X, pady=(0, 6))
        frow = tk.Frame(foot, bg=BG)
        frow.pack(fill=tk.X)
        self.foot_var = tk.StringVar(
            value="提示：训练会占用 GPU，期间主窗口识别会暂停；训练结束后点右侧按钮即可换用新模型。")
        tk.Label(frow, textvariable=self.foot_var, bg=BG, fg=MUTED,
                 font=("Microsoft YaHei UI", 9), anchor="w", justify="left",
                 wraplength=500).pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.open_export_btn = ttk.Button(frow, text="打开导出文件夹", style="Small.TButton",
                                          command=self._open_export_dir, state="disabled")
        self.open_export_btn.pack(side=tk.RIGHT, padx=(6, 0))
        self.export_btn = ttk.Button(frow, text="导出训练包", style="Small.TButton",
                                     command=lambda: self._start_export(False), state="disabled")
        self.export_btn.pack(side=tk.RIGHT, padx=(6, 0))
        self.apply_btn = ttk.Button(frow, text="应用训练好的模型", style="AccentSm.TButton",
                                    command=self._apply_model, state="disabled")
        self.apply_btn.pack(side=tk.RIGHT, padx=(6, 0))
        self.close_btn = ttk.Button(frow, text="关闭", style="Small.TButton",
                                    command=self._on_close)
        self.close_btn.pack(side=tk.RIGHT)

    # ---------- 工具 ----------
    def _log(self, text):
        try:
            self.log_box.configure(state="normal")
            self.log_box.insert(tk.END, str(text).rstrip() + "\n")
            self.log_box.see(tk.END)
            self.log_box.configure(state="disabled")
        except Exception:
            pass

    def _pick_yaml(self):
        p = filedialog.askopenfilename(parent=self, title="选择 data.yaml",
                                       initialdir=str(HERE),
                                       filetypes=[("YOLO 数据配置", "*.yaml *.yml"), ("所有文件", "*.*")])
        if p:
            self.dataset_var.set(p)
            self._resolve_dataset(show_error=True)

    def _pick_folder(self):
        d = filedialog.askdirectory(parent=self, title="选择数据集文件夹", initialdir=str(HERE))
        if d:
            self.dataset_var.set(d)
            self._resolve_dataset(show_error=True)

    def _make_template(self):
        try:
            for sub in ("images/train", "images/val", "labels/train", "labels/val"):
                (DATASET_TEMPLATE / sub).mkdir(parents=True, exist_ok=True)
            yml = DATASET_TEMPLATE / "data.yaml"
            if not yml.exists():
                yml.write_text(
                    "path: " + DATASET_TEMPLATE.as_posix() + "\n"
                    "train: images/train\n"
                    "val: images/val\n"
                    "names:\n"
                    "  0: class_a\n"
                    "  1: class_b\n", encoding="utf-8")
            readme = DATASET_TEMPLATE / "README.txt"
            if not readme.exists():
                readme.write_text(TEMPLATE_README, encoding="utf-8")
            self.dataset_var.set(str(yml))
            self.info_var.set("模板已创建。把标注好的图片放入 images/train、images/val，标签 txt 放入 labels/train、labels/val，并修改 data.yaml 里的 names。")
            self.info_label.configure(fg="#9ec1ff")
            try:
                os.startfile(str(DATASET_TEMPLATE))
            except Exception:
                pass
        except Exception as e:
            messagebox.showerror("生成模板失败", str(e), parent=self)

    def _auto_yaml_for_folder(self, root):
        """文件夹没有 data.yaml 时，按常见结构自动生成 autodata.yaml。"""
        root = Path(root)
        train_rel = val_rel = None
        layouts = [
            ("images/train", ["images/val", "images/valid", "images/validate"]),
            ("train/images", ["valid/images", "val/images", "validate/images"]),
        ]
        for tr, vals in layouts:
            if (root / tr).is_dir() and _count_files(root / tr, TRAIN_IMG_EXTS) > 0:
                for vr in vals:
                    if (root / vr).is_dir() and _count_files(root / vr, TRAIN_IMG_EXTS) > 0:
                        train_rel, val_rel = tr, vr
                        break
            if train_rel:
                break
        if not train_rel:
            raise ValueError(
                "未找到标准 YOLO 数据集结构。\n"
                "请使用 images/train、images/val（或 train/images、valid/images）+ images 同级的 labels 目录。\n"
                "可点「生成数据集模板」查看标准结构。")
        assert val_rel is not None
        labels_train = root / train_rel.replace("images", "labels", 1)
        labels_val = root / val_rel.replace("images", "labels", 1)
        if _count_labels(labels_train) == 0:
            raise ValueError(
                f"没有找到标签文件：{labels_train}\n"
                "每张图片需要一个同名的 .txt 标注文件（YOLO 格式），可点「生成数据集模板」查看格式。")
        if _count_labels(labels_val) == 0:
            raise ValueError(
                f"验证集没有标签文件：{labels_val}\n请补充验证集的 YOLO 标注。")
        max_id = _max_class_id(labels_train)
        n = max(1, max_id + 1)
        default_names = ",".join(f"class{i}" for i in range(n))
        names_txt = simpledialog.askstring(
            "设置类别名称",
            f"检测到 {n} 个类别编号（0–{n - 1}）。\n请输入类别名称（英文逗号分隔，按编号顺序）：",
            initialvalue=default_names, parent=self)
        if names_txt is None:
            raise ValueError("已取消生成 data.yaml，请重新选择或手动准备 data.yaml。")
        parts = [s.strip() for s in names_txt.replace("，", ",").split(",") if s.strip()]
        if not parts:
            raise ValueError("类别名称不能为空。")
        if len(parts) < n:
            parts += [f"class{i}" for i in range(len(parts), n)]
        if len(parts) > n:
            parts = parts[:n]
        yml = root / "autodata.yaml"
        lines = ["path: " + root.as_posix(), "train: " + train_rel, "val: " + val_rel, "names:"]
        lines += [f'  {i}: "{name}"' for i, name in enumerate(parts)]
        yml.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return yml

    def _resolve_dataset(self, show_error=True):
        s = self.dataset_var.get().strip().strip('"')
        if not s:
            if show_error:
                messagebox.showwarning("未选择数据集", "请先选择数据集文件夹或 data.yaml。", parent=self)
            return None
        p = Path(s)
        self.dataset_info = None
        try:
            if p.is_dir():
                yml = None
                for fn in ("data.yaml", "data.yml", "dataset.yaml", "autodata.yaml"):
                    if (p / fn).is_file():
                        yml = p / fn
                        break
                if yml is None:
                    yml = self._auto_yaml_for_folder(p)
                    if yml is None:
                        return None
                    self.dataset_var.set(str(yml))
            elif p.is_file() and p.suffix.lower() in (".yaml", ".yml"):
                yml = p
            else:
                raise ValueError(f"路径不存在或不是文件夹 / yaml 文件：\n{p}")
            info = inspect_dataset_yaml(yml)
        except Exception as e:
            self.info_var.set("数据集无效：" + str(e).splitlines()[0])
            self.info_label.configure(fg="#fca5a5")
            if show_error:
                messagebox.showerror("数据集无效", str(e), parent=self)
            return None
        self.dataset_info = info
        names_preview = ", ".join(info["names"][:6]) + ("…" if len(info["names"]) > 6 else "")
        msg = (f"训练集 {info['train_imgs']} 张（有标签 {info['train_matched']}） · "
               f"验证集 {info['val_imgs']} 张（有标签 {info['val_matched']}） · "
               f"类别 {info['classes']} 个: {names_preview}")
        if info["train_unlabeled"] > 0:
            msg += f" · 注意: {info['train_unlabeled']} 张训练图片没有标签（会当背景图）"
        if info["val_unlabeled"] > 0:
            msg += f" · {info['val_unlabeled']} 张验证图片没有标签（会被跳过）"
        self.info_var.set(msg)
        self.info_label.configure(fg="#86efac")
        return yml

    # ---------- 训练线程 ----------
    def _train_worker(self, yaml_path, base_arg, epochs, imgsz, batch, run_name):
        q = self.queue
        model = None
        try:
            from ultralytics import YOLO
            q.put(("log", f"加载基础模型: {base_arg}"))
            model = YOLO(base_arg)

            def _num(d, key):
                try:
                    v = d.get(key)
                    return None if v is None else float(v)
                except Exception:
                    return None

            def on_fit_epoch_end(trainer):
                if self.stop_event.is_set():
                    raise KeyboardInterrupt
                ep = int(getattr(trainer, "epoch", 0) or 0) + 1
                tot = int(getattr(trainer, "epochs", epochs) or epochs)
                if ep > tot:
                    return
                loss = {}
                try:
                    loss = trainer.label_loss_items(trainer.tloss, prefix="train") or {}
                except Exception:
                    pass
                m = getattr(trainer, "metrics", None) or {}
                parts = [f"Epoch {ep:3d}/{tot}"]
                for label, keys in (("box", ("train/box_loss", "box_loss")),
                                    ("cls", ("train/cls_loss", "cls_loss")),
                                    ("dfl", ("train/dfl_loss", "dfl_loss"))):
                    v = None
                    for k in keys:
                        v = _num(loss, k)
                        if v is None:
                            v = _num(m, k)
                        if v is not None:
                            break
                    if v is not None:
                        parts.append(f"{label} {v:.3f}")
                for label, keys in (("mAP50", ("metrics/mAP50(B)",)),
                                    ("mAP50-95", ("metrics/mAP50-95(B)",)),
                                    ("P", ("metrics/precision(B)",)),
                                    ("R", ("metrics/recall(B)",))):
                    v = None
                    for k in keys:
                        v = _num(m, k)
                        if v is not None:
                            break
                    if v is not None:
                        parts.append(f"{label} {v:.3f}")
                q.put(("epoch", ep, tot, " | ".join(parts)))

            model.add_callback("on_fit_epoch_end", on_fit_epoch_end)
            q.put(("log", "开始训练，请稍候…（每完成一轮显示一行指标）"))
            model.train(data=yaml_path, epochs=epochs, imgsz=imgsz, batch=batch,
                        device=self.main.device, project=str(TRAIN_ROOT), name=run_name,
                        exist_ok=False, workers=0, verbose=False, plots=True, seed=0)
            trainer = getattr(model, "trainer", None)
            save_dir = Path(getattr(trainer, "save_dir", TRAIN_ROOT / run_name))
            if self.stop_event.is_set():
                last = save_dir / "weights" / "last.pt"
                q.put(("stopped", str(last) if last.exists() else None, str(save_dir)))
                return
            best = save_dir / "weights" / "best.pt"
            last = save_dir / "weights" / "last.pt"
            chosen = best if best.exists() else last
            metrics = {}
            try:
                for k, v in (getattr(trainer, "metrics", None) or {}).items():
                    try:
                        metrics[k] = float(v)
                    except Exception:
                        pass
            except Exception:
                pass
            q.put(("done", str(chosen) if chosen.exists() else None, str(save_dir), metrics))
        except KeyboardInterrupt:
            save_dir = None
            try:
                trainer = getattr(model, "trainer", None) if model is not None else None
                if trainer is not None:
                    save_dir = Path(getattr(trainer, "save_dir", TRAIN_ROOT / run_name))
            except Exception:
                save_dir = None
            chosen = None
            if save_dir is not None:
                for fn in ("last.pt", "best.pt"):
                    fp = save_dir / "weights" / fn
                    if fp.exists():
                        chosen = str(fp)
                        break
            q.put(("stopped", chosen, str(save_dir) if save_dir else ""))
        except Exception:
            q.put(("error", traceback.format_exc()))

    def _start_training(self):
        if self.training:
            return
        yml = self._resolve_dataset(show_error=True)
        if yml is None:
            return
        try:
            epochs = int(str(self.epochs_var.get()).strip())
            if not (1 <= epochs <= 1000):
                raise ValueError
        except Exception:
            messagebox.showwarning("参数错误", "训练轮数需为 1–1000 的整数。", parent=self)
            return
        try:
            imgsz = int(self.imgsz_var.get())
        except Exception:
            imgsz = 640
        btxt = self.batch_var.get().strip()
        try:
            batch = -1 if btxt == "auto" else int(btxt)
        except Exception:
            batch = 8
        base_display = self.base_var.get().strip()
        base_arg = self.main.model_paths.get(base_display, base_display)
        bp = Path(base_arg)
        if not bp.is_absolute() and (HERE / base_arg).exists():
            base_arg = str(HERE / base_arg)
        run_name = self.name_var.get().strip() or "custom"
        run_name = "".join(ch if (ch.isalnum() or ch in "-_.") else "_" for ch in run_name)[:40] or "custom"
        self.epochs_total = epochs
        self.trained_path = None
        self._last_yaml = str(yml)
        self._last_run_name = run_name
        self._last_save_dir = None
        self._last_metrics = {}
        self._last_export_dir = None
        self._last_train_args = {
            "base_model": base_display,
            "base_model_path": str(base_arg),
            "epochs": epochs,
            "imgsz": imgsz,
            "batch": batch,
        }
        self.exporting = False
        self.apply_btn.configure(state="disabled")
        self.export_btn.configure(state="disabled")
        self.open_export_btn.configure(state="disabled")
        self.training = True
        self.stop_event.clear()
        self.log_box.configure(state="normal")
        self.log_box.delete("1.0", tk.END)
        self.log_box.configure(state="disabled")
        self._log(f"数据集: {yml}")
        self._log(f"参数: 基础模型={base_arg}  epochs={epochs}  imgsz={imgsz}  batch={batch}  "
                  f"device={'GPU' if self.main.device != 'cpu' else 'CPU'}")
        self.progress.configure(maximum=epochs, value=0)
        self.progress_var.set(f"第 0 / {epochs} 轮")
        self.run_state.configure(text="训练中", fg="#c4b5fd")
        self.start_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.foot_var.set("训练进行中… 请保持窗口打开；可随时点「停止训练」，当前轮结束后停止并保留 last.pt。")
        # 停止主窗口识别，避免显存争用
        try:
            self.main.stop_clicked()
        except Exception:
            pass
        self.main.set_status("正在训练模型…")
        self.main.stats_var.set("")
        try:
            self.main._refresh_status_rows()
        except Exception:
            pass
        self._log("开始训练…")
        threading.Thread(target=self._train_worker,
                         args=(str(yml), base_arg, epochs, imgsz, batch, run_name),
                         daemon=True).start()

    def _stop_training(self):
        if not self.training:
            return
        self.stop_event.set()
        self.stop_btn.configure(state="disabled")
        self.run_state.configure(text="停止中", fg="#fbbf24")
        self._log("已请求停止：将在当前这一轮结束后停止…")

    # ---------- 队列轮询 ----------
    def _poll_queue(self):
        if not self.alive:
            return
        try:
            while True:
                self._handle_msg(self.queue.get_nowait())
        except queue.Empty:
            pass
        except Exception:
            pass
        if self.alive:
            try:
                self._poll_id = self.after(120, self._poll_queue)
            except Exception:
                self._poll_id = None

    def _handle_msg(self, msg):
        kind = msg[0]
        if kind == "log":
            self._log(msg[1])
        elif kind == "epoch":
            _, ep, tot, line = msg
            self.progress.configure(maximum=tot, value=ep)
            self.progress_var.set(f"第 {ep} / {tot} 轮")
            self._log(line)
        elif kind == "done":
            _, path, save_dir, metrics = msg
            self.training = False
            self.start_btn.configure(state="normal")
            self.stop_btn.configure(state="disabled")
            self.progress.configure(value=self.epochs_total or self.progress.cget("maximum"))
            self.progress_var.set(f"完成 · {self.epochs_total} / {self.epochs_total} 轮")
            self.run_state.configure(text="已完成", fg="#86efac")
            self.foot_var.set("训练完成！点击右侧「应用训练好的模型」即可在主窗口使用。")
            self._log("=" * 60)
            self._log(f"训练完成！输出目录: {save_dir}")
            if metrics:
                for k in ("metrics/mAP50(B)", "metrics/mAP50-95(B)",
                          "metrics/precision(B)", "metrics/recall(B)"):
                    if k in metrics:
                        self._log(f"{k}: {metrics[k]:.4f}")
            if path and Path(path).exists():
                self.trained_path = path
                self._last_save_dir = save_dir
                self._last_metrics = metrics or {}
                self._log(f"权重文件: {path}")
                self.apply_btn.configure(state="normal")
                self.export_btn.configure(state="normal")
                self.main.set_status(f"训练完成: {Path(path).parent.parent.name}/{Path(path).name} — 点「应用训练好的模型」")
                if self.auto_export_var.get():
                    self._start_export(True)
            else:
                self._log("警告：未找到权重文件，请查看输出目录日志。")
                self.main.set_status("训练完成，但未找到权重文件")
        elif kind == "stopped":
            _, path, save_dir = msg
            self.training = False
            self.start_btn.configure(state="normal")
            self.stop_btn.configure(state="disabled")
            self.run_state.configure(text="已停止", fg="#fbbf24")
            self.foot_var.set("训练已停止。")
            self._log(f"训练已停止。输出目录: {save_dir or '未知'}")
            if path and Path(path).exists():
                self.trained_path = path
                self._last_save_dir = save_dir
                self._log(f"已保存权重: {path}")
                self.apply_btn.configure(state="normal")
                self.export_btn.configure(state="normal")
                self.foot_var.set("训练已停止，但已保留上一轮权重，可点击右侧按钮应用它。")
                if self.auto_export_var.get():
                    self._start_export(True)
            self.main.set_status("训练已停止")
        elif kind == "export_log":
            self._log(msg[1])
        elif kind == "export_done":
            _, result = msg
            self.exporting = False
            self._last_export_dir = result.get("dir")
            self.export_btn.configure(state="normal")
            self.open_export_btn.configure(state="normal")
            self._log("=" * 60)
            self._log("训练包导出完成（可被其他 YOLO 直接训练）")
            self._log(f"训练集 {result.get('train_images', 0)} 张 / 验证集 {result.get('val_images', 0)} 张"
                      f" / 权重 {result.get('weights') or '无'}")
            self._log(f"导出文件夹: {result.get('dir')}")
            self._log(f"压缩包: {result.get('zip')}")
            txt = ("训练包已导出（其他 YOLO 可直接训练）: "
                   + Path(str(result.get("zip", ""))).name)
            self.foot_var.set(txt)
            try:
                self.main.set_status("训练包已导出: " + Path(str(result.get("zip", ""))).name)
            except Exception:
                pass
        elif kind == "export_error":
            _, tb, _auto = msg
            self.exporting = False
            self.export_btn.configure(state="normal")
            self._log("导出训练包失败：\n" + tb)
            self.foot_var.set("导出训练包失败，请查看日志。")
            try:
                self.main.set_status("导出训练包失败")
            except Exception:
                pass
        elif kind == "error":
            _, tb = msg
            self.training = False
            self.start_btn.configure(state="normal")
            self.stop_btn.configure(state="disabled")
            self.run_state.configure(text="失败", fg="#fca5a5")
            self.foot_var.set("训练失败，请查看日志。")
            self._log("训练失败：\n" + tb)
            self.main.set_status("训练失败")
            last_line = tb.strip().splitlines()[-1] if tb.strip() else "未知错误"
            messagebox.showerror("训练失败", last_line[-800:], parent=self)

    def _apply_model(self):
        if not self.trained_path:
            return
        try:
            display = self.main.apply_custom_model(self.trained_path)
            self.foot_var.set(f"已应用：{display}。关闭本窗口后点击「屏幕识别」或「摄像头识别」即可使用新模型。")
            self._log(f"已应用到主窗口模型下拉框: {display}")
            self.apply_btn.configure(state="disabled")
        except Exception as e:
            messagebox.showerror("应用模型失败", str(e), parent=self)

    # ---------- 导出训练包 ----------
    def _start_export(self, auto=False):
        if self.exporting:
            if not auto:
                self._log("正在导出训练包，请稍候…")
            return
        if not self.trained_path or not Path(self.trained_path).exists():
            if not auto:
                messagebox.showwarning("无法导出", "还没有训练好的权重文件，请先完成训练。", parent=self)
            return
        if not self._last_yaml or not Path(self._last_yaml).exists():
            if not auto:
                messagebox.showwarning("无法导出", "找不到训练时使用的数据集配置 data.yaml。", parent=self)
            return
        self.exporting = True
        self.export_btn.configure(state="disabled")
        self._log("=" * 60)
        self._log(("开始自动导出训练包（数据集 + 权重 + data.yaml + 训练脚本 + zip）…" if auto
                   else "开始导出训练包（数据集 + 权重 + data.yaml + 训练脚本 + zip）…"))
        self.foot_var.set("正在导出训练包（复制数据集并压缩）…")
        threading.Thread(target=self._export_worker, args=(bool(auto),), daemon=True).start()

    def _export_worker(self, auto=False):
        try:
            def log(text):
                self.queue.put(("export_log", text))
            result = export_training_package(
                self._last_yaml, self.trained_path, self._last_save_dir,
                self._last_run_name, out_root=EXPORT_ROOT,
                meta={"metrics": self._last_metrics, "train_args": self._last_train_args},
                log=log)
            self.queue.put(("export_done", result))
        except Exception:
            self.queue.put(("export_error", traceback.format_exc(), auto))

    def _open_export_dir(self):
        target = Path(self._last_export_dir) if self._last_export_dir else EXPORT_ROOT
        try:
            target.mkdir(parents=True, exist_ok=True)
            os.startfile(str(target))
        except Exception as e:
            messagebox.showerror("打开失败", str(e), parent=self)

    def _on_close(self):
        if self.exporting:
            if not messagebox.askyesno("正在导出训练包", "训练包还在导出中，现在关闭会中断导出，确定关闭吗？", parent=self):
                return
        if self.training:
            if not messagebox.askyesno("正在训练", "训练还在进行中，确定要停止并关闭窗口吗？", parent=self):
                return
            self.stop_event.set()
        self.alive = False
        if self._poll_id is not None:
            try:
                self.after_cancel(self._poll_id)
            except Exception:
                pass
            self._poll_id = None
        try:
            self.grab_release()
        except Exception:
            pass
        if self.main.train_dialog is self:
            self.main.train_dialog = None
        if self.training:
            self.main.set_status("已停止训练")
        try:
            self.destroy()
        except Exception:
            pass


def main():
    make_dpi_aware()
    root = tk.Tk()
    YoloStudio(root)
    root.mainloop()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        err = traceback.format_exc()
        try:
            (HERE / "yolo_studio_error.log").write_text(err, encoding="utf-8")
        except Exception:
            pass
        try:
            from tkinter import messagebox
            messagebox.showerror(APP_TITLE, err[-1500:])
        except Exception:
            pass
