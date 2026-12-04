# -*- coding: utf-8 -*-
"""
按键精灵：录制鼠标键盘 -> 保存脚本 -> 回放；支持多任务定时回放，
每个任务可设多个时间点（一次/每天），定时前置启动指定程序，以及手动打开指定程序。

依赖：pip install pynput wxPython
运行：python key_wizard.py
"""

import json
import os
import subprocess
import threading
import time
import uuid
import wx
import numpy as np
from wx.lib.scrolledpanel import ScrolledPanel
from datetime import datetime, timedelta

from pynput import keyboard, mouse

APP_DIR = os.path.dirname(os.path.abspath(__file__))
SCRIPT_DIR = os.path.join(APP_DIR, "scripts")
ICON_DIR = os.path.join(APP_DIR, "icons")
TASK_FILE = os.path.join(APP_DIR, "tasks.json")
TASKS_FORMAT = "key-wizard/tasks-2"
SCRIPT_FORMAT = "key-wizard/script"
DEFAULT_TASK = {
    "id": "", "name": "", "enabled": False, "mode": "daily",
    "triggers": [], "last_run": {}, "script": "", "loop": 1,
    "app_path": "", "app_args": "", "app_delay": 2,
}


def new_task_id():
    return "t_" + uuid.uuid4().hex[:8]


def _safe_int(value, default=0):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def normalize_task(raw):
    """规范化单个任务，兼容旧字段 trigger -> triggers。"""
    t = {**DEFAULT_TASK, **raw}
    t["mode"] = "daily" if t.get("mode") == "daily" else "once"
    triggers = t.get("triggers")
    if not isinstance(triggers, list):
        legacy = t.get("trigger", "")
        triggers = [legacy] if legacy else []
    t["triggers"] = [str(x).strip() for x in triggers if str(x).strip()]
    last_run = t.get("last_run")
    t["last_run"] = dict(last_run) if isinstance(last_run, dict) else {}
    t["loop"] = max(1, _safe_int(t.get("loop"), 1))
    t["app_delay"] = max(0, _safe_int(t.get("app_delay"), 0))
    t["id"] = str(t.get("id") or new_task_id())
    if not t.get("name"):
        t["name"] = os.path.basename(t.get("script", "")) or "未命名任务"
    return t


def load_tasks_file(path=TASK_FILE):
    """读取任务列表；旧版单任务 tasks.json 会被自动迁移。"""
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return []
    if isinstance(data, dict) and isinstance(data.get("tasks"), list):
        raw = data["tasks"]
    elif isinstance(data, list):
        raw = data
    elif isinstance(data, dict) and "trigger" in data:
        old = dict(data)
        trigger = old.pop("trigger", "")
        old["triggers"] = [trigger] if trigger else []
        raw = [old]
    else:
        return []
    return [normalize_task(x) for x in raw if isinstance(x, dict)]


def save_tasks_file(tasks, path=TASK_FILE):
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"format": TASKS_FORMAT, "tasks": tasks}, f, ensure_ascii=False, indent=1)


# ---------- 按键序列化：支持普通字符、功能键、中文字符 ----------
def key_to_str(key):
    if getattr(key, "char", None):
        return "char:" + key.char.encode("unicode_escape").decode("ascii")
    if isinstance(key, keyboard.Key):
        return "key:" + key.name
    return None


def str_to_key(value):
    if value.startswith("char:"):
        return bytes(value[5:], "ascii").decode("unicode_escape")
    if value.startswith("key:"):
        return getattr(keyboard.Key, value[4:], None)
    return None


def parse_trigger(mode, text):
    """解析触发时间：once 支持到分/秒，daily 支持 HH:MM 或 HH:MM:SS。"""
    formats = ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M") if mode == "once" else ("%H:%M:%S", "%H:%M")
    for fmt in formats:
        try:
            dt = datetime.strptime(text, fmt)
            return dt.time() if mode == "daily" else dt
        except ValueError:
            continue
    return None


# ---------- 图标比对：wx 截图 + numpy 归一化互相关，零新增依赖 ----------
def grab_screen(region=None):
    """截取屏幕，返回 (H, W, 3) uint8 RGB 数组；region=(x, y, w, h)。"""
    if region:
        x, y, w, h = [int(v) for v in region]
    else:
        x, y = 0, 0
        w, h = wx.GetDisplaySize()
    w, h = max(1, w), max(1, h)
    screen_dc = wx.ScreenDC()
    bitmap = wx.Bitmap(w, h)
    mem_dc = wx.MemoryDC(bitmap)
    mem_dc.Blit(0, 0, w, h, screen_dc, x, y)
    mem_dc.SelectObject(wx.NullBitmap)
    image = bitmap.ConvertToImage()
    arr = np.frombuffer(image.GetData(), dtype=np.uint8).reshape(h, w, 3)
    return arr.copy()


def load_icon(path):
    """加载图标模板为 (H, W, 3) uint8 RGB 数组。"""
    image = wx.Image(path, wx.BITMAP_TYPE_ANY)
    if not image.IsOk():
        raise ValueError(f"无法读取图标：{path}")
    w, h = image.GetWidth(), image.GetHeight()
    arr = np.frombuffer(image.GetData(), dtype=np.uint8).reshape(h, w, 3)
    return arr.copy()


def _ncc_fft(screen, template):
    """FFT 加速的归一化互相关，一次算出全图每个位置的匹配度。"""
    sh, sw = screen.shape[:2]
    th, tw = template.shape[:2]
    n = float(th * tw * 3)
    s = screen.astype(np.float32)
    t = template.astype(np.float32)

    # 互相关 = sum_c FFT(screen_c) * conj(FFT(template_c padded))
    shape = (sh, sw // 2 + 1)
    acc = np.zeros(shape, dtype=np.complex128)
    for c in range(3):
        sf = np.fft.rfft2(s[:, :, c])
        padded = np.zeros((sh, sw), dtype=np.float32)
        padded[:th, :tw] = t[:, :, c]
        acc += sf * np.conj(np.fft.rfft2(padded))
    corr = np.fft.irfft2(acc, s=(sh, sw))

    # 积分图求局部像素和与平方和
    ii = np.pad(np.cumsum(np.cumsum(s.sum(axis=2), axis=0), axis=1), ((1, 0), (1, 0)))
    iiq = np.pad(np.cumsum(np.cumsum((s * s).sum(axis=2), axis=0), axis=1), ((1, 0), (1, 0)))
    win_sum = (ii[th:, tw:] - ii[:-th, tw:] - ii[th:, :-tw] + ii[:-th, :-tw])
    win_sq = (iiq[th:, tw:] - iiq[:-th, tw:] - iiq[th:, :-tw] + iiq[:-th, :-tw])
    var_s = win_sq - win_sum * win_sum / n

    t_sum = float(t.sum())
    var_t = float((t * t).sum()) - t_sum * t_sum / n
    if var_t <= 1e-6:
        return np.zeros((sh - th + 1, sw - tw + 1), dtype=np.float32)
    num = corr[:sh - th + 1, :sw - tw + 1] - win_sum * (t_sum / n)
    den = np.sqrt(np.maximum(var_s, 0) * var_t)
    return np.divide(num, den, out=np.zeros_like(num), where=den > 1e-6).astype(np.float32)


def find_icon(screen, template, threshold=0.9, region=None):
    """在 screen 中查找 template；返回 (x, y, score, w, h) 或 None。"""
    if screen is None or template is None:
        return None
    sh, sw = screen.shape[:2]
    th, tw = template.shape[:2]
    if th > sh or tw > sw:
        return None
    if region:
        rx, ry, rw, rh = [int(v) for v in region]
        rx, ry = max(0, rx), max(0, ry)
        rw, rh = min(rw, sw - rx), min(rh, sh - ry)
        screen = screen[ry:ry + rh, rx:rx + rw]
        sh, sw = screen.shape[:2]
        if th > sh or tw > sw:
            return None
    else:
        rx = ry = 0

    scores = _ncc_fft(screen, template)
    iy, ix = np.unravel_index(int(np.argmax(scores)), scores.shape)
    score = float(scores[iy, ix])
    if score < threshold:
        return None
    return (rx + int(ix), ry + int(iy), score, tw, th)


# ---------- 统一脚本：动作定义与录制事件转换 ----------
ACTION_TYPES = ["click", "move", "key", "text", "scroll", "wait",
                "find", "click_icon", "move_icon", "if_icon", "if", "loop"]
ACTION_FIELDS = {
    "click": [("x", "X 坐标"), ("y", "Y 坐标"),
              ("button", "按钮 (left/right/middle)"), ("count", "点击次数")],
    "move": [("x", "X 坐标"), ("y", "Y 坐标")],
    "key": [("key", "按键 (enter / ctrl / a)")],
    "text": [("text", "文本内容")],
    "scroll": [("x", "X 坐标"), ("y", "Y 坐标"), ("dx", "水平滚动"), ("dy", "垂直滚动")],
    "wait": [("ms", "等待毫秒")],
    "find": [("icon", "图标路径"), ("threshold", "相似度阈值 0~1"),
             ("timeout", "超时毫秒"), ("save_as", "保存变量名")],
    "click_icon": [("icon", "图标路径"), ("threshold", "相似度阈值 0~1"),
                   ("timeout", "超时毫秒"), ("button", "按钮"),
                   ("offset_x", "中心 X 偏移"), ("offset_y", "中心 Y 偏移")],
    "move_icon": [("icon", "图标路径"), ("threshold", "相似度阈值 0~1"),
                  ("timeout", "超时毫秒"), ("offset_x", "中心 X 偏移"), ("offset_y", "中心 Y 偏移")],
    "if_icon": [("icon", "图标路径"), ("threshold", "相似度阈值 0~1"), ("timeout", "超时毫秒")],
    "if": [("var", "条件变量名")],
    "loop": [("count", "循环次数")],
}


def events_to_actions(events):
    """把录制期间的原始事件（内存时间轴）转成统一脚本的动作列表。

    录制事件用 t（相对起点的毫秒）表达时序，脚本动作用 pause（动作后暂停），
    所以把相邻事件的时间差写进 pause，回放节奏与录制基本一致。
    相邻的鼠标按下/抬起合并为一次点击，按键按下/抬起合并为一次按键。
    注意：动作模型没有“按住”，多键组合（如按住 Ctrl 点击）不保证完全等价。
    """
    actions = []
    last_t = 0
    pending = None  # 等待配对的 press 事件

    def emit(gap, action):
        action["pause"] = max(0, int(gap))
        actions.append(action)

    for ev in events:
        if not isinstance(ev, dict):
            continue
        kind = ev.get("type")
        t = max(0, _safe_int(ev.get("t"), 0))
        gap = max(0, t - last_t)
        last_t = t

        if kind == "move":
            emit(gap, {"type": "move", "x": _safe_int(ev.get("x")), "y": _safe_int(ev.get("y"))})
        elif kind == "click":
            x, y = _safe_int(ev.get("x")), _safe_int(ev.get("y"))
            button = str(ev.get("button") or "left")
            if ev.get("pressed"):
                if pending is None:
                    pending = {"type": "click", "x": x, "y": y, "button": button,
                               "count": 1, "_gap": gap}
            elif (pending is not None and pending.get("type") == "click"
                  and pending["x"] == x and pending["y"] == y
                  and pending["button"] == button):
                emit(pending.pop("_gap"), pending)
                pending = None
            else:
                emit(gap, {"type": "click", "x": x, "y": y, "button": button, "count": 1})
        elif kind == "key":
            value = str(ev.get("key") or "")
            if ev.get("pressed"):
                if pending is None:
                    pending = {"type": "key", "key": value, "_gap": gap}
            elif pending is not None and pending.get("type") == "key" and pending["key"] == value:
                emit(pending.pop("_gap"), pending)
                pending = None
            else:
                emit(gap, {"type": "key", "key": value})
        elif kind == "scroll":
            emit(gap, {"type": "scroll", "x": _safe_int(ev.get("x")), "y": _safe_int(ev.get("y")),
                       "dx": _safe_int(ev.get("dx")), "dy": _safe_int(ev.get("dy"))})
        elif kind == "text":
            emit(gap, {"type": "text", "text": str(ev.get("text") or "")})

    if pending is not None:
        emit(pending.pop("_gap"), pending)
    return actions


class ScreenCaptureDialog(wx.Dialog):
    """全屏半透明遮罩，拖拽框选屏幕区域，结果存到 self.result。"""

    def __init__(self, parent):
        super().__init__(parent, style=wx.BORDER_NONE)
        self.SetSize(wx.GetDisplaySize())
        self.Move((0, 0))
        self.SetTransparent(110)
        self.start = None
        self.end = None
        self.result = None
        self.Bind(wx.EVT_LEFT_DOWN, self.on_down)
        self.Bind(wx.EVT_MOTION, self.on_move)
        self.Bind(wx.EVT_LEFT_UP, self.on_up)
        self.Bind(wx.EVT_PAINT, self.on_paint)
        self.Bind(wx.EVT_KEY_DOWN, self.on_key)

    def on_down(self, e):
        self.start = e.GetPosition()
        self.end = self.start
        self.Refresh()

    def on_move(self, e):
        if self.start is not None:
            self.end = e.GetPosition()
            self.Refresh()

    def on_up(self, e):
        if self.start is not None:
            self.end = e.GetPosition()
            x1, y1 = self.start
            x2, y2 = self.end
            x, y = min(x1, x2), min(y1, y2)
            w, h = abs(x2 - x1), abs(y2 - y1)
            if w >= 4 and h >= 4:
                self.result = (x, y, w, h)
        self.EndModal(wx.ID_OK)

    def on_key(self, e):
        if e.GetKeyCode() == wx.WXK_ESCAPE:
            self.EndModal(wx.ID_CANCEL)

    def on_paint(self, e):
        dc = wx.PaintDC(self)
        dc.SetTextForeground(wx.Colour(255, 255, 255))
        dc.DrawText("拖拽框选图标区域，按 Esc 取消", 20, 20)
        if self.start is not None and self.end is not None:
            x1, y1 = self.start
            x2, y2 = self.end
            dc.SetPen(wx.Pen(wx.Colour(255, 60, 60), 2))
            dc.SetBrush(wx.Brush(wx.Colour(255, 60, 60), wx.TRANSPARENT))
            dc.DrawRectangle(min(x1, x2), min(y1, y2), abs(x2 - x1), abs(y2 - y1))


class MacroFrame(wx.Frame):
    def __init__(self):
        # 初始尺寸跟随屏幕，避免小屏显示器上窗口超出屏幕；同时留出足够内容空间
        screen_w, screen_h = wx.DisplaySize()
        init_w = min(1000, max(820, screen_w - 80))
        init_h = min(860, max(640, screen_h - 100))
        super().__init__(None, title="按键精灵 - 录制 / 回放 / 定时 / 启动程序",
                         size=(init_w, init_h))
        self.SetMinSize((760, 520))
        self.panel = wx.Panel(self)
        self.events = []
        self.recording = False
        self.playing = False
        self.stop_event = threading.Event()
        self.play_lock = threading.Lock()
        self.record_start = 0.0
        self.last_move_t = 0
        self.last_pos = None
        self.scheduler_alive = True
        self._hints = []
        self.tasks = load_tasks_file()
        self.editing_id = None
        self.script_actions = []
        self.script_path = ""
        self.action_map = {}
        self._editing_action = None   # 参数表单当前绑定的动作对象
        self.picking_coord = False
        self.pick_target = None

        self.mouse_ctl = mouse.Controller()
        self.key_ctl = keyboard.Controller()
        os.makedirs(SCRIPT_DIR, exist_ok=True)
        os.makedirs(ICON_DIR, exist_ok=True)

        self.build_ui()
        self.refresh_task_list()
        if self.tasks:
            self.load_task_to_editor(self.tasks[0])

        self.mouse_listener = mouse.Listener(
            on_move=self.on_move, on_click=self.on_click, on_scroll=self.on_scroll)
        self.key_listener = keyboard.Listener(
            on_press=self.on_key_press, on_release=self.on_key_release)
        self.mouse_listener.start()
        self.key_listener.start()

        self.scheduler = threading.Thread(target=self.scheduler_loop, daemon=True)
        self.scheduler.start()
        self.log("就绪。热键：F9 开始/停止录制，F10 停止回放。")
        self.Bind(wx.EVT_CLOSE, self.on_close)
        self.Bind(wx.EVT_SIZE, self.on_resize)
        self.on_resize()

    # ---------------- UI ----------------
    def lbl(self, parent, text, bold=False):
        st = wx.StaticText(parent, label=text)
        if bold:
            st.SetFont(st.GetFont().Bold())
        return st

    def row(self, parent, sizer, label, *controls, stretch=True):
        """一行「标签 + 控件」；TextCtrl 默认撑满剩余宽度，小数值框传 stretch=False。"""
        line = wx.BoxSizer(wx.HORIZONTAL)
        line.Add(self.lbl(parent, label), 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 8)
        for c in controls:
            if stretch and isinstance(c, wx.TextCtrl):
                line.Add(c, 1, wx.RIGHT, 6)
            else:
                line.Add(c, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 6)
        sizer.Add(line, 0, wx.EXPAND | wx.BOTTOM, 8)

    def buttons(self, parent, sizer, items, bottom=8):
        """按钮行：按钮保持固有宽度，不随窗口拉伸。"""
        line = wx.BoxSizer(wx.HORIZONTAL)
        for label, handler in items:
            b = wx.Button(parent, label=label)
            if handler:
                b.Bind(wx.EVT_BUTTON, handler)
            line.Add(b, 0, wx.RIGHT | wx.BOTTOM, 6)
        sizer.Add(line, 0, wx.EXPAND | wx.BOTTOM, bottom)
        return line

    def hint(self, parent, text, sizer, flags=0, border=0):
        """灰色提示文字，宽度随窗口自适应。"""
        st = self.lbl(parent, text)
        st.SetForegroundColour(wx.Colour(90, 90, 90))
        self._hints.append((st, parent))
        sizer.Add(st, 0, flags, border)
        return st

    def section(self, parent, sizer, title):
        sizer.Add(self.lbl(parent, title, bold=True), 0, wx.BOTTOM, 6)
        box = wx.BoxSizer(wx.VERTICAL)
        sizer.Add(box, 0, wx.EXPAND | wx.BOTTOM, 12)
        return box

    def build_ui(self):
        root = wx.BoxSizer(wx.VERTICAL)
        self.nb = wx.Notebook(self.panel)
        # 内容高度交给各页面自己的滚动条，Notebook 只需一个较小的下限
        self.nb.SetMinSize((400, 200))
        self.tab_record = ScrolledPanel(self.nb)
        self.tab_timer = ScrolledPanel(self.nb)
        self.tab_maker = ScrolledPanel(self.nb)
        self.tab_app = ScrolledPanel(self.nb)
        self.nb.AddPage(self.tab_record, "录制 / 回放")
        self.nb.AddPage(self.tab_timer, "定时任务")
        self.nb.AddPage(self.tab_maker, "脚本制作")
        self.nb.AddPage(self.tab_app, "打开程序")
        # 切回隐藏页面时重排一次，确保滚动区域按当前宽度计算
        self.nb.Bind(wx.EVT_NOTEBOOK_PAGE_CHANGED, self.on_page_changed)
        root.Add(self.nb, 1, wx.EXPAND | wx.ALL, 8)

        # ---- 录制 / 回放 ----
        s = wx.BoxSizer(wx.VERTICAL)
        p = self.tab_record
        self.status = self.lbl(p, "状态：空闲", bold=True)
        s.Add(self.status, 0, wx.BOTTOM, 6)
        s.Add(self.lbl(p, "点“开始录制”后有 3 秒倒计时，请切换到目标窗口；F9 可随时停止录制。"), 0, wx.BOTTOM, 10)

        btns = wx.BoxSizer(wx.HORIZONTAL)
        self.btn_start = wx.Button(p, label="开始录制 (F9)")
        self.btn_stop_rec = wx.Button(p, label="停止录制 (F9)")
        self.btn_play = wx.Button(p, label="立即回放")
        self.btn_stop_play = wx.Button(p, label="停止回放 (F10)")
        for b in (self.btn_start, self.btn_stop_rec, self.btn_play, self.btn_stop_play):
            btns.Add(b, 0, wx.RIGHT | wx.BOTTOM, 8)
        self.btn_stop_rec.Disable()
        self.btn_stop_play.Disable()
        s.Add(btns, 0, wx.EXPAND | wx.BOTTOM, 12)
        self.btn_start.Bind(wx.EVT_BUTTON, self.start_record)
        self.btn_stop_rec.Bind(wx.EVT_BUTTON, self.stop_record)
        self.btn_play.Bind(wx.EVT_BUTTON, self.play_current)
        self.btn_stop_play.Bind(wx.EVT_BUTTON, self.stop_play)

        box1 = self.section(p, s, "脚本文件")
        self.script_txt = wx.TextCtrl(p)
        b_save = wx.Button(p, label="保存脚本")
        b_load = wx.Button(p, label="载入脚本")
        b_dir = wx.Button(p, label="脚本目录")
        line = wx.BoxSizer(wx.HORIZONTAL)
        line.Add(self.script_txt, 1, wx.RIGHT, 6)
        for b in (b_save, b_load, b_dir):
            line.Add(b, 0, wx.RIGHT, 6)
        box1.Add(line, 0, wx.EXPAND | wx.BOTTOM, 8)
        b_save.Bind(wx.EVT_BUTTON, self.save_script)
        b_load.Bind(wx.EVT_BUTTON, self.load_script)
        b_dir.Bind(wx.EVT_BUTTON, lambda e: os.startfile(SCRIPT_DIR))

        box2 = self.section(p, s, "回放参数")
        self.speed_txt = wx.TextCtrl(p, value="1.0", size=(70, -1))
        self.loop_txt = wx.TextCtrl(p, value="1", size=(70, -1))
        self.event_label = self.lbl(p, "已录制事件：0")
        line = wx.BoxSizer(wx.HORIZONTAL)
        for text, ctl in (("速度", self.speed_txt), ("循环次数", self.loop_txt)):
            line.Add(self.lbl(p, text), 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 6)
            line.Add(ctl, 0, wx.RIGHT, 20)
        line.AddStretchSpacer()
        line.Add(self.event_label, 0, wx.ALIGN_CENTER_VERTICAL)
        box2.Add(line, 0, wx.EXPAND | wx.BOTTOM, 8)

        hint = self.lbl(p, "提示：录制时鼠标移动、点击、滚轮和键盘按下/抬起都会按原始时间间隔记录；"
                           "回放期间请勿操作鼠标键盘。")
        self._hints.append((hint, p))
        s.Add(hint, 0, wx.BOTTOM, 8)
        p.SetSizer(s)
        p.SetupScrolling()

        # ---- 定时任务 ----
        s = wx.BoxSizer(wx.VERTICAL)
        p = self.tab_timer
        s.Add(self.lbl(p, "支持多个任务，每个任务可设置多个时间点；程序退出后任务不执行。", bold=True),
              0, wx.BOTTOM, 10)

        box = self.section(p, s, "任务列表")
        self.task_list = wx.ListCtrl(p, style=wx.LC_REPORT | wx.LC_SINGLE_SEL | wx.BORDER_SUNKEN,
                                     size=(-1, 120))
        for i, (name, width) in enumerate((("名称", 130), ("脚本", 190), ("方式", 55),
                                           ("时间点", 190), ("状态", 60))):
            self.task_list.InsertColumn(i, name, width=width)
        box.Add(self.task_list, 0, wx.EXPAND | wx.BOTTOM, 6)
        self.task_list.Bind(wx.EVT_LIST_ITEM_SELECTED, self.on_task_select)

        line = wx.BoxSizer(wx.HORIZONTAL)
        b_new = wx.Button(p, label="新增任务")
        b_save = wx.Button(p, label="保存当前")
        b_del = wx.Button(p, label="删除任务")
        b_toggle = wx.Button(p, label="启用/停用")
        for b in (b_new, b_save, b_del, b_toggle):
            line.Add(b, 0, wx.RIGHT | wx.BOTTOM, 8)
        box.Add(line, 0, wx.EXPAND | wx.BOTTOM, 6)
        b_new.Bind(wx.EVT_BUTTON, self.new_task)
        b_save.Bind(wx.EVT_BUTTON, self.save_editor_task)
        b_del.Bind(wx.EVT_BUTTON, self.delete_task)
        b_toggle.Bind(wx.EVT_BUTTON, self.toggle_task_enabled)

        box = self.section(p, s, "编辑任务")
        self.task_name = wx.TextCtrl(p)
        self.row(p, box, "任务名称", self.task_name)
        self.task_script = wx.TextCtrl(p)
        b1 = wx.Button(p, label="浏览")
        self.row(p, box, "脚本文件", self.task_script, b1)
        b1.Bind(wx.EVT_BUTTON, lambda e: self.browse_file(self.task_script, "JSON 脚本 (*.json)|*.json"))

        self.mode = wx.Choice(p, choices=["daily", "once"], size=(100, -1))
        self.row(p, box, "触发方式", self.mode)
        self.trigger_txt = wx.TextCtrl(p, size=(-1, 84), style=wx.TE_MULTILINE)
        self.row(p, box, "触发时间", self.trigger_txt)
        hint = self.hint(p, "一行一个时间点；daily 填 09:40:00，once 填 2026-11-23 10:30:00",
                         box, wx.LEFT | wx.BOTTOM, 6)
        self.task_loop = wx.TextCtrl(p, value="1", size=(70, -1))
        self.row(p, box, "回放循环", self.task_loop, stretch=False)
        box.AddSpacer(2)

        box = self.section(p, s, "回放前启动程序（可选）")
        self.task_app = wx.TextCtrl(p)
        b2 = wx.Button(p, label="浏览")
        self.row(p, box, "程序路径", self.task_app, b2)
        b2.Bind(wx.EVT_BUTTON, lambda e: self.browse_file(self.task_app, self.APP_FILTER))
        self.task_args = wx.TextCtrl(p)
        self.row(p, box, "启动参数", self.task_args)
        self.task_delay = wx.TextCtrl(p, value="2", size=(70, -1))
        self.row(p, box, "启动后等待(秒)", self.task_delay, stretch=False)
        box.AddSpacer(2)

        self.task_status = self.lbl(p, "当前状态：无任务", bold=True)
        self.task_status.SetForegroundColour(wx.Colour(0, 100, 200))
        s.Add(self.task_status, 0)
        p.SetSizer(s)
        p.SetupScrolling()

        # ---- 脚本制作 ----
        s = wx.BoxSizer(wx.VERTICAL)
        p = self.tab_maker
        s.Add(self.lbl(p, "手动编排动作序列：支持图标比对与条件分支；录制脚本也可在这里编辑。", bold=True),
              0, wx.BOTTOM, 8)

        box = self.section(p, s, "脚本")
        line = wx.BoxSizer(wx.HORIZONTAL)
        line.Add(self.lbl(p, "名称"), 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 6)
        self.mk_name = wx.TextCtrl(p, size=(180, -1))
        line.Add(self.mk_name, 0, wx.RIGHT, 8)
        for label, handler in (("新建", self.new_script), ("载入", self.load_maker_script),
                               ("保存", self.save_maker_script), ("试运行", self.run_maker_script)):
            b = wx.Button(p, label=label)
            b.Bind(wx.EVT_BUTTON, handler)
            line.Add(b, 0, wx.RIGHT | wx.BOTTOM, 6)
        box.Add(line, 0, wx.EXPAND | wx.BOTTOM, 6)

        box = self.section(p, s, "动作序列")
        self.action_tree = wx.TreeCtrl(p, style=wx.TR_DEFAULT_STYLE | wx.TR_HIDE_ROOT | wx.BORDER_SUNKEN,
                                       size=(-1, 130))
        self.action_tree.Bind(wx.EVT_TREE_SEL_CHANGED, self.on_action_select)
        box.Add(self.action_tree, 0, wx.EXPAND | wx.BOTTOM, 6)
        line = wx.BoxSizer(wx.HORIZONTAL)
        self.action_type = wx.Choice(p, choices=ACTION_TYPES)
        self.action_type.SetSelection(0)
        line.Add(self.action_type, 0, wx.RIGHT | wx.BOTTOM, 6)
        for label, handler in (("添加动作", self.add_action), ("添加分支", self.add_branch),
                               ("删除", self.remove_action), ("上移", self.move_action_up),
                               ("下移", self.move_action_down)):
            b = wx.Button(p, label=label)
            b.Bind(wx.EVT_BUTTON, handler)
            line.Add(b, 0, wx.RIGHT | wx.BOTTOM, 6)
        box.Add(line, 0, wx.EXPAND | wx.BOTTOM, 6)

        box = self.section(p, s, "动作参数")
        grid = wx.FlexGridSizer(cols=2, hgap=6, vgap=6)
        grid.AddGrowableCol(1, 1)
        self.param_fields = []
        for _ in range(6):
            label = self.lbl(p, "")
            ctl = wx.TextCtrl(p)
            grid.Add(label, 0, wx.ALIGN_CENTER_VERTICAL)
            grid.Add(ctl, 0, wx.EXPAND)
            self.param_fields.append((label, ctl))
        box.Add(grid, 0, wx.EXPAND | wx.BOTTOM, 6)
        line = wx.BoxSizer(wx.HORIZONTAL)
        b_pick = wx.Button(p, label="选择图标文件…")
        b_capture = wx.Button(p, label="框选截图…")
        b_locate = wx.Button(p, label="定位图标")
        b_coord = wx.Button(p, label="拾取坐标 (F8)")
        for b, handler in ((b_pick, self.pick_icon), (b_capture, self.capture_icon),
                           (b_locate, self.locate_icon), (b_coord, self.pick_coord)):
            b.Bind(wx.EVT_BUTTON, handler)
            line.Add(b, 0, wx.RIGHT | wx.BOTTOM, 6)
        line.Add(self.lbl(p, "动作后暂停(ms)"), 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 6)
        self.mk_pause = wx.TextCtrl(p, value="0", size=(70, -1))
        line.Add(self.mk_pause, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT | wx.BOTTOM, 6)
        box.Add(line, 0, wx.EXPAND | wx.BOTTOM, 6)
        self.mk_hint = self.hint(p, "选中动作后编辑参数；「添加分支」生成 if/else 结构。",
                                 box, wx.BOTTOM, 4)
        p.SetSizer(s)
        p.SetupScrolling()

        # ---- 打开程序 ----
        APP_FILTER = "程序 (*.exe;*.bat;*.cmd;*.lnk)|*.exe;*.bat;*.cmd;*.lnk|所有文件 (*.*)|*.*"
        self.APP_FILTER = APP_FILTER
        s = wx.BoxSizer(wx.VERTICAL)
        p = self.tab_app
        s.Add(self.lbl(p, "手动启动一个程序或文件（与定时任务中的前置启动互相独立）。", bold=True), 0, wx.BOTTOM, 14)
        box = self.section(p, s, "目标")
        self.app_path = wx.TextCtrl(p)
        b_browse = wx.Button(p, label="浏览…")
        self.row(p, box, "路径", self.app_path, b_browse)
        b_browse.Bind(wx.EVT_BUTTON, lambda e: self.browse_file(self.app_path, APP_FILTER))
        self.app_args = wx.TextCtrl(p)
        self.row(p, box, "参数", self.app_args)
        b_open = wx.Button(p, label="打开")
        line = wx.BoxSizer(wx.HORIZONTAL)
        line.AddStretchSpacer()
        line.Add(b_open, 0)
        box.Add(line, 0, wx.EXPAND | wx.TOP, 6)
        b_open.Bind(wx.EVT_BUTTON, self.launch_manual_app)
        box.AddSpacer(6)
        self.hint(p, "支持 .exe / .bat / 快捷方式，也支持直接用默认程序打开文档（如 .txt）。",
                  box, wx.LEFT, 90)
        p.SetSizer(s)
        p.SetupScrolling()

        # ---- 日志 ----
        logbox = self.section(self.panel, root, "运行日志")
        line = wx.BoxSizer(wx.HORIZONTAL)
        self.log_txt = wx.TextCtrl(self.panel, style=wx.TE_MULTILINE | wx.TE_READONLY, size=(-1, 100))
        b_clear = wx.Button(self.panel, label="清空", size=(70, -1))
        line.Add(self.log_txt, 1, wx.EXPAND | wx.RIGHT, 6)
        line.Add(b_clear, 0)
        logbox.Add(line, 1, wx.EXPAND | wx.BOTTOM, 6)
        b_clear.Bind(wx.EVT_BUTTON, self.clear_log)
        self.panel.SetSizer(root)
        self.Layout()

    def on_page_changed(self, e=None):
        """切换标签页后按当前宽度重排，滚动区域与控件位置同步。"""
        page = self.nb.GetCurrentPage()
        if page is not None:
            page.Layout()
            page.SetupScrolling(scrollToTop=False)
        if e:
            e.Skip()

    def on_resize(self, e=None):
        """窗口缩放后重新折行提示文字，并让各页面重算滚动区域。"""
        width = max(280, self.GetClientSize().x - 48)
        for st, _ in getattr(self, "_hints", []):
            st.Wrap(width)
        self.Layout()
        for page in (getattr(self, "tab_record", None), getattr(self, "tab_timer", None),
                     getattr(self, "tab_maker", None), getattr(self, "tab_app", None)):
            if page is not None:
                page.Layout()
        if e:
            e.Skip()

    # ---------------- 日志（线程安全） ----------------
    def log(self, text):
        wx.CallAfter(self._log_ui, text)

    def _log_ui(self, text):
        self.log_txt.AppendText(datetime.now().strftime("[%H:%M:%S] ") + str(text) + "\n")

    def clear_log(self, e=None):
        self.log_txt.Clear()

    def set_status(self, text):
        wx.CallAfter(self.status.SetLabel, "状态：" + text)

    # ---------------- 录制 ----------------
    def start_record(self, e=None):
        if self.recording or self.playing:
            return
        self.btn_start.Disable()
        self.set_status("3 秒后开始录制，请切换到目标窗口…")
        threading.Thread(target=self._start_record_countdown, daemon=True).start()

    def _start_record_countdown(self):
        for i in (3, 2, 1):
            self.set_status(f"{i} 秒后开始录制…")
            time.sleep(1)
        self.events = []
        self.record_start = time.perf_counter()
        self.last_move_t = 0
        self.last_pos = None
        self.recording = True
        self.set_status("录制中… (F9 停止)")
        self.log("开始录制")
        wx.CallAfter(self.btn_start.Disable)
        wx.CallAfter(self.btn_stop_rec.Enable)
        wx.CallAfter(self.event_label.SetLabel, "已录制事件：0")

    def stop_record(self, e=None):
        if not self.recording:
            return
        self.recording = False
        count = len(self.events)
        self.set_status(f"录制结束，共 {count} 个事件")
        self.log(f"录制结束，共 {count} 个事件")
        wx.CallAfter(self.btn_start.Enable)
        wx.CallAfter(self.btn_stop_rec.Disable)
        wx.CallAfter(self.event_label.SetLabel, f"已录制事件：{count}")

    def _now_ms(self):
        return int((time.perf_counter() - self.record_start) * 1000)

    def on_move(self, x, y):
        if not self.recording or self.playing:
            return
        now = self._now_ms()
        if now - self.last_move_t < 8 or self.last_pos == (x, y):
            return
        self.last_move_t = now
        self.last_pos = (x, y)
        self.events.append({"t": now, "type": "move", "x": x, "y": y})

    def on_click(self, x, y, button, pressed):
        if not self.recording or self.playing:
            return
        self.events.append({"t": self._now_ms(), "type": "click", "x": x, "y": y,
                            "button": button.name, "pressed": pressed})

    def on_scroll(self, x, y, dx, dy):
        if not self.recording or self.playing:
            return
        self.events.append({"t": self._now_ms(), "type": "scroll", "x": x, "y": y, "dx": dx, "dy": dy})

    def on_key_press(self, key):
        if self.picking_coord:
            # 在按键瞬间取鼠标位置，避免回调排队时鼠标已经移开
            if key == keyboard.Key.f8:
                pos = tuple(self.mouse_ctl.position)
                wx.CallAfter(self._finish_pick_coord, pos)
            elif key == getattr(keyboard.Key, "esc", None):
                wx.CallAfter(self._cancel_pick_coord)
            return
        if key == keyboard.Key.f9:
            wx.CallAfter(self.toggle_record)
            return
        if key == keyboard.Key.f10 and self.playing:
            wx.CallAfter(self.stop_play)
            return
        if not self.recording or self.playing:
            return
        value = key_to_str(key)
        if value:
            self.events.append({"t": self._now_ms(), "type": "key", "key": value, "pressed": True})

    def on_key_release(self, key):
        if not self.recording or self.playing or key == keyboard.Key.f9:
            return
        value = key_to_str(key)
        if value:
            self.events.append({"t": self._now_ms(), "type": "key", "key": value, "pressed": False})

    def toggle_record(self):
        if self.recording:
            self.stop_record()
        elif not self.playing and self.btn_start.IsEnabled():
            self.start_record()

    # ---------------- 脚本存取 ----------------
    def save_script(self, e=None):
        if not self.events:
            wx.MessageBox("还没有录制内容", "提示", wx.OK | wx.ICON_INFORMATION)
            return
        dlg = wx.FileDialog(self, "保存脚本", SCRIPT_DIR, "", "按键精灵脚本 (*.json)|*.json", wx.FD_SAVE | wx.FD_OVERWRITE_PROMPT)
        if dlg.ShowModal() != wx.ID_OK:
            dlg.Destroy()
            return
        path = dlg.GetPath()
        dlg.Destroy()
        if not path.endswith(".json"):
            path += ".json"
        data = {"format": SCRIPT_FORMAT,
                "name": os.path.splitext(os.path.basename(path))[0],
                "created": datetime.now().isoformat(timespec="seconds"),
                "actions": events_to_actions(self.events)}
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=1)
            self.script_txt.SetValue(path)
            self.log(f"脚本已保存：{path}")
        except OSError as ex:
            wx.MessageBox(str(ex), "保存失败", wx.OK | wx.ICON_ERROR)

    def load_script(self, e=None):
        dlg = wx.FileDialog(self, "载入脚本", SCRIPT_DIR, "", "按键精灵脚本 (*.json)|*.json", wx.FD_OPEN)
        if dlg.ShowModal() == wx.ID_OK:
            self.script_txt.SetValue(dlg.GetPath())
            self.log(f"已载入脚本：{dlg.GetPath()}")
        dlg.Destroy()

    @staticmethod
    def read_script(path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if (not isinstance(data, dict) or data.get("format") != SCRIPT_FORMAT
                or not isinstance(data.get("actions"), list)):
            raise ValueError("脚本格式不正确（需要 key-wizard/script 格式，含 actions 数组）")
        return data

    # ---------------- 回放 ----------------
    def play_current(self, e=None):
        path = self.script_txt.GetValue().strip()
        if not path or not os.path.isfile(path):
            wx.MessageBox("请先保存或载入一个脚本文件", "提示", wx.OK | wx.ICON_INFORMATION)
            return
        try:
            loop = max(1, int(self.loop_txt.GetValue()))
            speed = max(0.25, float(self.speed_txt.GetValue()))
        except ValueError:
            wx.MessageBox("速度或循环次数输入有误", "提示", wx.OK | wx.ICON_INFORMATION)
            return
        threading.Thread(target=self.play_file, args=(path, loop, speed), daemon=True).start()

    def stop_play(self, e=None):
        self.stop_event.set()
        self.log("已请求停止回放")

    def play_file(self, path, loop=1, speed=1.0):
        if not self.play_lock.acquire(blocking=False):
            self.log("已有回放正在执行，本次触发被忽略")
            return
        self.playing = True
        self.stop_event.clear()
        self.set_status(f"回放中：{os.path.basename(path)}")
        wx.CallAfter(self.btn_play.Disable)
        wx.CallAfter(self.btn_stop_play.Enable)
        try:
            data = self.read_script(path)
            actions = data.get("actions", [])
            self.log(f"开始回放 {os.path.basename(path)}，{len(actions)} 个动作，{loop} 次，速度 {speed}x")
            for _ in range(loop):
                if not self.run_actions(actions, speed=speed):
                    break
            self.log("回放结束" if not self.stop_event.is_set() else "回放已停止")
        except Exception as ex:
            self.log(f"回放失败：{ex}")
        finally:
            self.playing = False
            self.set_status("空闲")
            wx.CallAfter(self.btn_play.Enable)
            wx.CallAfter(self.btn_stop_play.Disable)
            self.play_lock.release()

    # ---------------- 动作脚本执行 ----------------
    def run_actions(self, actions, ctx=None, speed=1.0):
        """递归执行动作列表；返回 False 表示被用户停止。"""
        ctx = {} if ctx is None else ctx
        for action in actions:
            if self.stop_event.is_set():
                return False
            kind = action.get("type")
            try:
                if kind in ("if", "if_icon"):
                    matched = (self.do_find(action, ctx, speed) if kind == "if_icon"
                               else self.eval_condition(action.get("cond", {}), ctx, speed))
                    branch = action.get("then", []) if matched else action.get("else", [])
                    if not self.run_actions(branch, ctx, speed):
                        return False
                elif kind == "loop":
                    for _ in range(max(1, _safe_int(action.get("count"), 1))):
                        if not self.run_actions(action.get("actions", []), ctx, speed):
                            return False
                elif kind == "find":
                    ctx[action.get("save_as", "_found")] = self.do_find(action, ctx, speed)
                elif kind == "click_icon":
                    self.do_click_icon(action, ctx, speed)
                elif kind == "move_icon":
                    self.do_move_icon(action, ctx, speed)
                elif kind == "wait":
                    ms = max(0, _safe_int(action.get("ms"), 0))
                    if ms and self.stop_event.wait(ms / 1000.0 / speed):
                        return False
                else:
                    self.apply_event(action)
            except Exception as ex:
                self.log(f"动作执行失败 {kind}: {ex}")
            pause = max(0, _safe_int(action.get("pause"), 0))
            if pause and self.stop_event.wait(pause / 1000.0 / speed):
                return False
        return True

    def eval_condition(self, cond, ctx, speed=1.0):
        op = cond.get("op", "found")
        if op == "found":
            return bool(ctx.get(cond.get("var", "")))
        if op == "icon":
            return self.do_find(cond, ctx, speed)
        return False

    def do_find(self, action, ctx, speed=1.0):
        """轮询查找图标；找到记录位置到 ctx 并返回 True。"""
        path = action.get("icon", "")
        if not path or not os.path.isfile(path):
            self.log(f"图标文件不存在：{path}")
            return False
        try:
            template = load_icon(path)
        except Exception as ex:
            self.log(f"图标加载失败：{ex}")
            return False
        threshold = float(action.get("threshold", 0.9))
        timeout = max(0, _safe_int(action.get("timeout"), 5000))
        region = action.get("region")
        deadline = time.perf_counter() + timeout / 1000.0
        while True:
            if self.stop_event.is_set():
                return False
            try:
                hit = find_icon(grab_screen(region), template, threshold)
                if hit:
                    ctx["_last_hit"] = hit
                    self.log(f"找到图标 {os.path.basename(path)} @ ({hit[0]},{hit[1]}) score={hit[2]:.2f}")
                    return True
            except Exception as ex:
                self.log(f"图标比对失败：{ex}")
                return False
            if time.perf_counter() >= deadline:
                self.log(f"未找到图标 {os.path.basename(path)}（超时 {timeout}ms）")
                return False
            self.stop_event.wait(0.15)

    def do_click_icon(self, action, ctx, speed=1.0):
        if not self.do_find(action, ctx, speed):
            return
        x, y, _, w, h = ctx["_last_hit"]
        cx = x + w // 2 + _safe_int(action.get("offset_x"), 0)
        cy = y + h // 2 + _safe_int(action.get("offset_y"), 0)
        btn = getattr(mouse.Button, action.get("button", "left"), mouse.Button.left)
        self.mouse_ctl.position = (cx, cy)
        self.mouse_ctl.click(btn)
        self.log(f"点击图标中心 ({cx},{cy})")

    def do_move_icon(self, action, ctx, speed=1.0):
        """找到图标后把鼠标移到图标中心，不点击。"""
        if not self.do_find(action, ctx, speed):
            return False
        x, y, _, w, h = ctx["_last_hit"]
        cx = x + w // 2 + _safe_int(action.get("offset_x"), 0)
        cy = y + h // 2 + _safe_int(action.get("offset_y"), 0)
        self.mouse_ctl.position = (cx, cy)
        self.log(f"鼠标已移动到图标中心 ({cx},{cy})")
        return True

    def apply_event(self, ev):
        kind = ev.get("type")
        try:
            if kind == "move":
                self.mouse_ctl.position = (int(ev["x"]), int(ev["y"]))
            elif kind == "click":
                self.mouse_ctl.position = (int(ev["x"]), int(ev["y"]))
                btn = getattr(mouse.Button, ev.get("button", "left"), mouse.Button.left)
                self.mouse_ctl.click(btn, max(1, _safe_int(ev.get("count"), 1)))
            elif kind == "scroll":
                self.mouse_ctl.scroll(int(ev["dx"]), int(ev["dy"]))
            elif kind == "key":
                value = ev["key"]
                if str(value).startswith(("char:", "key:")):
                    k = str_to_key(value)
                else:
                    k = getattr(keyboard.Key, value, value if len(str(value)) == 1 else None)
                if k is not None:
                    self.key_ctl.tap(k)
            elif kind == "text":
                self.key_ctl.type(str(ev.get("text", "")))
        except Exception as ex:
            self.log(f"跳过异常事件 {kind}: {ex}")

    # ---------------- 打开程序 ----------------
    @staticmethod
    def launch_app(path, args=""):
        path = os.path.expanduser(path.strip().strip('"'))
        if not path:
            raise ValueError("程序路径为空")
        argv = [path]
        if args.strip():
            argv.extend(args.strip().split())
        if os.path.isfile(path) and not path.lower().endswith((".exe", ".bat", ".cmd")):
            os.startfile(path)
        else:
            subprocess.Popen(argv)
        return path

    def browse_file(self, textctrl, wildcard):
        dlg = wx.FileDialog(self, "选择文件", "", "", wildcard, wx.FD_OPEN)
        if dlg.ShowModal() == wx.ID_OK:
            textctrl.SetValue(dlg.GetPath())
        dlg.Destroy()

    def launch_manual_app(self, e=None):
        try:
            path = self.launch_app(self.app_path.GetValue(), self.app_args.GetValue())
            self.log(f"已启动：{path}")
        except Exception as ex:
            wx.MessageBox(str(ex), "启动失败", wx.OK | wx.ICON_ERROR)
            self.log(f"启动失败：{ex}")

    # ---------------- 定时任务 ----------------
    def save_task_file(self):
        try:
            save_tasks_file(self.tasks)
        except OSError as ex:
            self.log(f"任务配置保存失败：{ex}")

    def find_task(self, task_id):
        return next((t for t in self.tasks if t.get("id") == task_id), None)

    def refresh_task_list(self):
        self.task_list.DeleteAllItems()
        for task in self.tasks:
            idx = self.task_list.InsertItem(self.task_list.GetItemCount(), task.get("name", ""))
            self.task_list.SetItem(idx, 1, os.path.basename(task.get("script", "")))
            self.task_list.SetItem(idx, 2, task.get("mode", "daily"))
            self.task_list.SetItem(idx, 3, ", ".join(task.get("triggers", [])) or "-")
            self.task_list.SetItem(idx, 4, "启用" if task.get("enabled") else "停用")
        enabled = sum(1 for t in self.tasks if t.get("enabled"))
        self.task_status.SetLabel(f"当前状态：{len(self.tasks)} 个任务，{enabled} 个启用")

    def on_task_select(self, e=None):
        idx = self.task_list.GetFirstSelected()
        if 0 <= idx < len(self.tasks):
            self.load_task_to_editor(self.tasks[idx])

    def load_task_to_editor(self, task):
        self.editing_id = task.get("id")
        self.task_name.SetValue(task.get("name", ""))
        self.task_script.SetValue(task.get("script", ""))
        self.mode.SetSelection(0 if task.get("mode", "daily") == "daily" else 1)
        self.trigger_txt.SetValue("\n".join(task.get("triggers", [])))
        self.task_loop.SetValue(str(task.get("loop", 1)))
        self.task_app.SetValue(task.get("app_path", ""))
        self.task_args.SetValue(task.get("app_args", ""))
        self.task_delay.SetValue(str(task.get("app_delay", 2)))

    def new_task(self, e=None):
        self.editing_id = None
        self.task_name.SetValue("")
        self.task_script.SetValue("")
        self.mode.SetSelection(0)
        self.trigger_txt.SetValue((datetime.now() + timedelta(minutes=10)).strftime("%H:%M:%S"))
        self.task_loop.SetValue("1")
        self.task_app.SetValue("")
        self.task_args.SetValue("")
        self.task_delay.SetValue("2")

    def read_editor_task(self):
        """从表单读取任务，返回 (task, parsed) 或 (None, 错误信息)。"""
        mode = self.mode.GetStringSelection()
        script = self.task_script.GetValue().strip()
        if not script or not os.path.isfile(script):
            return None, "请选择要定时回放的脚本文件"
        triggers = [x.strip() for x in self.trigger_txt.GetValue().splitlines() if x.strip()]
        if not triggers:
            return None, "请至少填写一个触发时间点"
        parsed = {}
        for text in triggers:
            dt = parse_trigger(mode, text)
            if dt is None:
                sample = "2026-11-23 10:30:00" if mode == "once" else "09:40:00"
                return None, f"触发时间格式不正确，示例：{sample}"
            parsed[text] = dt
        try:
            loop = max(1, int(self.task_loop.GetValue()))
            delay = max(0, int(self.task_delay.GetValue()))
        except ValueError:
            return None, "循环次数或等待时间输入有误"
        task = {
            "id": self.editing_id or new_task_id(),
            "name": self.task_name.GetValue().strip() or os.path.basename(script),
            "enabled": True,
            "mode": mode,
            "triggers": triggers,
            "script": script,
            "loop": loop,
            "app_path": self.task_app.GetValue().strip(),
            "app_args": self.task_args.GetValue().strip(),
            "app_delay": delay,
        }
        return task, parsed

    def save_editor_task(self, e=None):
        task, parsed = self.read_editor_task()
        if task is None:
            wx.MessageBox(parsed, "提示", wx.OK | wx.ICON_INFORMATION)
            return
        old = self.find_task(task["id"])
        task["last_run"] = {}
        if old:
            # 保留未删改时间点的触发记录，编辑任务不改变启停状态
            task["last_run"] = {k: v for k, v in old.get("last_run", {}).items()
                                if k in task["triggers"]}
            task["enabled"] = old.get("enabled", True)
        if task["mode"] == "daily":
            now = datetime.now()
            for text, dt in parsed.items():
                if now.time() >= dt:
                    task["last_run"][text] = now.date().isoformat()
        if old:
            self.tasks[self.tasks.index(old)] = task
        else:
            self.tasks.append(task)
        self.editing_id = task["id"]
        self.save_task_file()
        self.refresh_task_list()
        self.task_status.SetLabel(
            f"当前状态：任务「{task['name']}」已保存，{len(task['triggers'])} 个时间点")
        self.log(f"定时任务已保存：{task['name']} / {task['mode']} / "
                 f"{len(task['triggers'])} 个时间点 -> {os.path.basename(task['script'])}")
        if task["mode"] == "daily" and len(task["last_run"]) == len(task["triggers"]):
            self.log("所有时间点今天均已过，将从明天开始执行")

    def delete_task(self, e=None):
        idx = self.task_list.GetFirstSelected()
        if not 0 <= idx < len(self.tasks):
            wx.MessageBox("请先在列表中选择一个任务", "提示", wx.OK | wx.ICON_INFORMATION)
            return
        task = self.tasks[idx]
        if wx.MessageBox(f"确定删除任务「{task['name']}」吗？", "确认",
                         wx.YES_NO | wx.NO_DEFAULT | wx.ICON_QUESTION) != wx.YES:
            return
        self.tasks.pop(idx)
        self.save_task_file()
        self.editing_id = None
        self.refresh_task_list()
        self.log(f"定时任务已删除：{task['name']}")

    def toggle_task_enabled(self, e=None):
        idx = self.task_list.GetFirstSelected()
        if not 0 <= idx < len(self.tasks):
            wx.MessageBox("请先在列表中选择一个任务", "提示", wx.OK | wx.ICON_INFORMATION)
            return
        task = self.tasks[idx]
        task["enabled"] = not task.get("enabled", False)
        self.save_task_file()
        self.refresh_task_list()
        self.log(f"任务「{task['name']}」已{'启用' if task['enabled'] else '停用'}")

    def scheduler_loop(self):
        while self.scheduler_alive:
            try:
                if not self.playing:
                    for task in list(self.tasks):
                        if not task.get("enabled"):
                            continue
                        idx = self.due_trigger_index(task)
                        if idx is None:
                            continue
                        self.mark_trigger_run(task, idx)
                        wx.CallAfter(self.task_status.SetLabel,
                                     f"当前状态：任务「{task.get('name')}」已触发，正在准备…")
                        self.run_task(dict(task))
                time.sleep(0.5)
            except Exception as ex:
                self.log(f"定时任务异常：{ex}")
                time.sleep(1)

    def due_trigger_index(self, task):
        """返回第一个到点且当天未执行过的时间点下标。"""
        now = datetime.now()
        mode = task.get("mode", "daily")
        today = now.date().isoformat()
        for i, text in enumerate(task.get("triggers", [])):
            parsed = parse_trigger(mode, text)
            if parsed is None:
                continue
            if mode == "daily":
                if now.time() >= parsed and task.get("last_run", {}).get(text) != today:
                    return i
            elif now >= parsed:
                return i
        return None

    def mark_trigger_run(self, task, idx):
        """触发前先记账，避免同一时间点被重复执行。"""
        text = task["triggers"][idx]
        if task.get("mode") == "once":
            task["triggers"].pop(idx)
            task.get("last_run", {}).pop(text, None)
            if not task["triggers"]:
                task["enabled"] = False
                self.log(f"任务「{task.get('name')}」所有时间点已完成，已自动停用")
        else:
            task.setdefault("last_run", {})[text] = datetime.now().date().isoformat()
        self.save_task_file()
        wx.CallAfter(self.refresh_task_list)

    def run_task(self, task):
        path = task.get("script", "")
        if not path or not os.path.isfile(path):
            self.log(f"定时任务失败：脚本不存在 {path}")
            return
        app_path = task.get("app_path", "")
        if app_path:
            try:
                self.launch_app(app_path, task.get("app_args", ""))
                self.log(f"定时任务：已启动程序 {os.path.basename(app_path)}，等待 {task.get('app_delay', 0)} 秒")
                time.sleep(max(0, int(task.get("app_delay", 0))))
            except Exception as ex:
                self.log(f"定时任务：启动程序失败 {ex}")
        self.play_file(path, loop=int(task.get("loop", 1)), speed=1.0)
        self.log(f"定时任务完成：{task.get('name')}")

    # ---------------- 脚本制作 ----------------
    def action_summary(self, action):
        kind = action.get("type", "")
        name = os.path.basename(str(action.get("icon", "")))
        if kind == "click":
            return f"点击 ({action.get('x', 0)},{action.get('y', 0)}) {action.get('button', 'left')}"
        if kind == "move":
            return f"移动 ({action.get('x', 0)},{action.get('y', 0)})"
        if kind == "key":
            return f"按键 {action.get('key', '')}"
        if kind == "text":
            return f"输入 {str(action.get('text', ''))[:16]}"
        if kind == "scroll":
            return f"滚动 ({action.get('dx', 0)},{action.get('dy', 0)})"
        if kind == "wait":
            return f"等待 {action.get('ms', 0)}ms"
        if kind == "find":
            return f"找图 {name}"
        if kind == "click_icon":
            return f"点击图标 {name}"
        if kind == "move_icon":
            return f"移动到图标 {name}"
        if kind == "if_icon":
            return f"若找到图标 {name}"
        if kind == "if":
            return f"若变量 {action.get('var', '')} 成立"
        if kind == "loop":
            return f"循环 {action.get('count', 1)} 次"
        return kind

    def rebuild_action_tree(self):
        self.action_tree.DeleteAllItems()
        self.action_root = self.action_tree.AddRoot("脚本")
        self.action_map = {}
        self._fill_tree(self.action_root, self.script_actions)
        self.action_tree.ExpandAll()
        # 树重建后同步参数表单，避免残留上一个动作的参数
        self.on_action_select()

    def _fill_tree(self, parent_item, actions):
        for index, action in enumerate(actions):
            kind = action.get("type")
            item = self.action_tree.AppendItem(parent_item, self.action_summary(action))
            self.action_map[item] = {"action": action, "list": actions, "index": index}
            if kind in ("if", "if_icon"):
                for role, title in (("then", "则 (then)"), ("else", "否则 (else)")):
                    child = action.setdefault(role, [])
                    node = self.action_tree.AppendItem(item, title)
                    self.action_map[node] = {"action": None, "list": child, "role": role}
                    self._fill_tree(node, child)
            elif kind == "loop":
                child = action.setdefault("actions", [])
                node = self.action_tree.AppendItem(item, "循环体")
                self.action_map[node] = {"action": None, "list": child, "role": "body"}
                self._fill_tree(node, child)

    def _target_list(self):
        item = self.action_tree.GetSelection()
        if item.IsOk() and item in self.action_map:
            return self.action_map[item]["list"]
        return self.script_actions

    def _select_action(self, target):
        for item, info in self.action_map.items():
            if info.get("action") is target:
                self.action_tree.SelectItem(item)
                return

    def on_action_select(self, e=None):
        # 切换动作前先把表单里已改的参数写回它绑定的动作，避免修改丢失
        self._commit_form()
        item = self.action_tree.GetSelection()
        if not item.IsOk() or item not in self.action_map:
            # 没有选中动作（如新建脚本后）时清空表单，避免残留旧参数
            self._editing_action = None
            for label, ctl in self.param_fields:
                label.SetLabel("")
                ctl.SetValue("")
            self.mk_pause.SetValue("0")
            self.mk_hint.SetLabel("选中动作后编辑参数；「添加分支」生成 if/else 结构。")
            self.tab_maker.Layout()
            return
        action = self.action_map[item].get("action")
        if action is None:
            self._editing_action = None
            self.mk_hint.SetLabel("这是分支容器，请选中其中的动作编辑参数")
            for label, ctl in self.param_fields:
                label.SetLabel("")
                label.Hide()
                ctl.SetValue("")
                ctl.Hide()
            self.mk_pause.SetValue("0")
            self.tab_maker.Layout()
            self.tab_maker.SetupScrolling(scrollToTop=False)
            return
        kind = action.get("type", "")
        fields = ACTION_FIELDS.get(kind, [])
        for i, (label, ctl) in enumerate(self.param_fields):
            if i < len(fields):
                key, title = fields[i]
                label.SetLabel(title)
                label.Show()
                ctl.SetValue(str(action.get(key, "")))
                ctl.Show()
            else:
                # 隐藏时清空旧值和旧标签，避免下次切动作时残留
                label.SetLabel("")
                label.Hide()
                ctl.SetValue("")
                ctl.Hide()
        self._editing_action = action
        self.mk_pause.SetValue(str(action.get("pause", 0)))
        self.mk_hint.SetLabel(f"当前类型：{kind}；修改后切换到别的动作会自动保留，点「保存」写入文件")
        # Show/Hide 后必须重排，否则表单会留下空白占位或错位
        self.tab_maker.Layout()
        self.tab_maker.SetupScrolling(scrollToTop=False)

    def _write_form_to(self, action):
        """把表单值写回指定动作对象，不依赖树当前选中项。"""
        if action is None:
            return
        fields = ACTION_FIELDS.get(action.get("type", ""), [])
        for i, (label, ctl) in enumerate(self.param_fields):
            if i >= len(fields):
                break
            key = fields[i][0]
            value = ctl.GetValue().strip()
            if key in ("x", "y", "dx", "dy", "ms", "timeout", "count"):
                action[key] = _safe_int(value, 0)
            elif key == "threshold":
                try:
                    action[key] = max(0.0, min(1.0, float(value)))
                except ValueError:
                    action[key] = 0.9
            else:
                action[key] = value
        action["pause"] = max(0, _safe_int(self.mk_pause.GetValue(), 0))
        # 同步树上的摘要文字，但不重建树、不改动选中状态
        for item, info in self.action_map.items():
            if info.get("action") is action:
                if item.IsOk():
                    self.action_tree.SetItemText(item, self.action_summary(action))
                break

    def _commit_form(self):
        """提交表单到它绑定的动作；切换动作 / 保存前调用，避免修改丢失。"""
        target = getattr(self, "_editing_action", None)
        if target is not None:
            self._write_form_to(target)

    def _apply_form(self):
        """兼容原调用点：提交当前表单到绑定的动作。"""
        self._commit_form()

    @staticmethod
    def _default_action(kind):
        action = {"type": kind}
        defaults = {"x": 0, "y": 0, "dx": 0, "dy": 0, "ms": 500, "timeout": 5000,
                    "threshold": 0.9, "count": 1, "button": "left", "icon": "",
                    "key": "", "text": "", "save_as": "_found", "var": "",
                    "offset_x": 0, "offset_y": 0}
        for key, _ in ACTION_FIELDS.get(kind, []):
            action[key] = defaults.get(key, "")
        action["pause"] = 0
        return action

    def new_script(self, e=None):
        self.script_actions = []
        self.script_path = ""
        self._editing_action = None
        self.mk_name.SetValue("")
        self.rebuild_action_tree()
        self.log("已新建空白脚本")

    def add_action(self, e=None):
        self._apply_form()
        kind = self.action_type.GetStringSelection() or "click"
        action = self._default_action(kind)
        self._target_list().append(action)
        self.rebuild_action_tree()
        self._select_action(action)
        # 树选中事件在重建后不一定触发，主动刷新表单保证参数与选中动作一致
        self.on_action_select()
        self.log(f"已添加动作：{self.action_summary(action)}")

    def add_branch(self, e=None):
        self._apply_form()
        kind = self.action_type.GetStringSelection()
        if kind in ("find", "click_icon", "move_icon", "if_icon"):
            action = {"type": "if_icon", "icon": "", "threshold": 0.9,
                      "timeout": 5000, "then": [], "else": [], "pause": 0}
        else:
            action = {"type": "if", "var": "", "then": [], "else": [], "pause": 0}
        self._target_list().append(action)
        self.rebuild_action_tree()
        self._select_action(action)
        self.on_action_select()
        self.log(f"已添加条件分支：{self.action_summary(action)}")

    def remove_action(self, e=None):
        item = self.action_tree.GetSelection()
        if not item.IsOk() or item not in self.action_map:
            wx.MessageBox("请先选中一个动作", "提示", wx.OK | wx.ICON_INFORMATION)
            return
        info = self.action_map[item]
        if wx.MessageBox("确定删除这个动作吗？", "确认",
                         wx.YES_NO | wx.NO_DEFAULT | wx.ICON_QUESTION) != wx.YES:
            return
        info["list"].pop(info["index"])
        self._editing_action = None
        self.rebuild_action_tree()
        self.log("动作已删除")

    def move_action(self, delta):
        self._apply_form()
        item = self.action_tree.GetSelection()
        if not item.IsOk() or item not in self.action_map:
            return
        info = self.action_map[item]
        if info.get("action") is None:
            return
        lst, i = info["list"], info["index"]
        j = i + delta
        if not 0 <= j < len(lst):
            return
        lst[i], lst[j] = lst[j], lst[i]
        action = lst[j]
        self.rebuild_action_tree()
        self._select_action(action)

    def move_action_up(self, e=None):
        self.move_action(-1)

    def move_action_down(self, e=None):
        self.move_action(1)

    def save_maker_script(self, e=None):
        self._apply_form()
        if not self.script_actions:
            wx.MessageBox("还没有动作，请先添加", "提示", wx.OK | wx.ICON_INFORMATION)
            return
        if not self.script_path:
            dlg = wx.FileDialog(self, "保存脚本", SCRIPT_DIR, "", "脚本 (*.json)|*.json",
                                wx.FD_SAVE | wx.FD_OVERWRITE_PROMPT)
            if dlg.ShowModal() != wx.ID_OK:
                dlg.Destroy()
                return
            self.script_path = dlg.GetPath()
            dlg.Destroy()
            if not self.script_path.endswith(".json"):
                self.script_path += ".json"
        name = self.mk_name.GetValue().strip() or os.path.basename(self.script_path)
        data = {"format": SCRIPT_FORMAT, "name": name,
                "created": datetime.now().isoformat(timespec="seconds"),
                "actions": self.script_actions}
        try:
            with open(self.script_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=1)
            self.log(f"脚本已保存：{self.script_path}")
        except OSError as ex:
            wx.MessageBox(str(ex), "保存失败", wx.OK | wx.ICON_ERROR)

    def load_maker_script(self, e=None):
        dlg = wx.FileDialog(self, "载入脚本", SCRIPT_DIR, "", "脚本 (*.json)|*.json", wx.FD_OPEN)
        if dlg.ShowModal() != wx.ID_OK:
            dlg.Destroy()
            return
        path = dlg.GetPath()
        dlg.Destroy()
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError) as ex:
            wx.MessageBox(str(ex), "载入失败", wx.OK | wx.ICON_ERROR)
            return
        if (not isinstance(data, dict) or data.get("format") != SCRIPT_FORMAT
                or not isinstance(data.get("actions"), list)):
            wx.MessageBox("脚本格式不正确（需要 key-wizard/script 格式）",
                          "提示", wx.OK | wx.ICON_INFORMATION)
            return
        actions = data["actions"]
        self.script_actions = actions
        self.script_path = path
        self._editing_action = None
        self.mk_name.SetValue(data.get("name", ""))
        self.rebuild_action_tree()
        self.log(f"脚本已载入：{os.path.basename(path)}，{len(actions)} 个顶层动作")

    def run_maker_script(self, e=None):
        self.save_maker_script()
        if not self.script_path or not self.script_actions:
            return
        threading.Thread(target=self.play_file, args=(self.script_path, 1, 1.0), daemon=True).start()

    def locate_icon(self, e=None):
        """按当前图标立即定位：找到后把鼠标移到图标中心（不点击）。"""
        self._apply_form()
        item = self.action_tree.GetSelection()
        info = self.action_map.get(item) if item.IsOk() else None
        action = info.get("action") if info else None
        path = str(action.get("icon", "")).strip() if action else ""
        if not path:
            dlg = wx.FileDialog(self, "选择要定位的图标", ICON_DIR, "",
                                "图片 (*.png;*.jpg;*.bmp)|*.png;*.jpg;*.bmp", wx.FD_OPEN)
            if dlg.ShowModal() != wx.ID_OK:
                dlg.Destroy()
                return
            path = dlg.GetPath()
            dlg.Destroy()
        if not path or not os.path.isfile(path):
            wx.MessageBox("请先选择或截取一个图标", "提示", wx.OK | wx.ICON_INFORMATION)
            return
        try:
            threshold = float(action.get("threshold", 0.9)) if action else 0.9
        except (TypeError, ValueError):
            threshold = 0.9
        timeout = max(0, _safe_int(action.get("timeout"), 5000)) if action else 5000
        off_x = _safe_int(action.get("offset_x"), 0) if action else 0
        off_y = _safe_int(action.get("offset_y"), 0) if action else 0
        self.log(f"开始定位图标：{os.path.basename(path)}")
        threading.Thread(target=self._locate_icon_worker,
                         args=(path, threshold, timeout, off_x, off_y), daemon=True).start()

    def _locate_icon_worker(self, path, threshold, timeout, off_x, off_y):
        try:
            template = load_icon(path)
        except Exception as ex:
            self.log(f"定位失败：图标加载失败 {ex}")
            return
        deadline = time.perf_counter() + timeout / 1000.0
        while True:
            try:
                hit = find_icon(grab_screen(), template, threshold)
            except Exception as ex:
                self.log(f"定位失败：图标比对失败 {ex}")
                return
            if hit:
                x, y, score, w, h = hit
                cx, cy = x + w // 2 + off_x, y + h // 2 + off_y
                self.mouse_ctl.position = (cx, cy)
                self.log(f"已定位图标：中心 ({cx},{cy})，score={score:.2f}")
                self.set_status(f"已定位图标 @ ({cx},{cy})")
                return
            if time.perf_counter() >= deadline:
                self.log(f"未找到图标 {os.path.basename(path)}（超时 {timeout}ms）")
                self.set_status("定位图标失败")
                return
            time.sleep(0.15)

    def pick_coord(self, e=None):
        """启动坐标拾取：把鼠标移到目标位置后按 F8，Esc 取消。"""
        self._apply_form()
        item = self.action_tree.GetSelection()
        info = self.action_map.get(item) if item.IsOk() else None
        action = info.get("action") if info else None
        fields = ACTION_FIELDS.get(action.get("type", ""), []) if action else []
        if action is None or not any(k in ("x", "y") for k, _ in fields):
            wx.MessageBox("请先选中一个带坐标的动作（点击 / 移动 / 滚动）",
                          "提示", wx.OK | wx.ICON_INFORMATION)
            return
        self.pick_target = action
        self.picking_coord = True
        self.set_status("坐标拾取中：鼠标移到目标位置，按 F8 记录，Esc 取消")
        self.log("坐标拾取已启动：移动鼠标到目标位置后按 F8")

    def _finish_pick_coord(self, pos):
        if not self.picking_coord:
            return
        self.picking_coord = False
        action = self.pick_target
        self.pick_target = None
        if action is None:
            return
        x, y = int(pos[0]), int(pos[1])
        for key in ("x", "y"):
            if key in action:
                action[key] = x if key == "x" else y
        fields = ACTION_FIELDS.get(action.get("type", ""), [])
        for i, (key, _) in enumerate(fields):
            if key in ("x", "y") and i < len(self.param_fields):
                self.param_fields[i][1].SetValue(str(action[key]))
        if any(info.get("action") is action for info in self.action_map.values()):
            self._select_action(action)  # 触发表单刷新
        item = self.action_tree.GetSelection()
        if item.IsOk():
            self.action_tree.SetItemText(item, self.action_summary(action))
        self.set_status("空闲")
        self.log(f"坐标已拾取：({x}, {y}) -> {self.action_summary(action)}")

    def _cancel_pick_coord(self):
        if not self.picking_coord:
            return
        self.picking_coord = False
        self.pick_target = None
        self.set_status("空闲")
        self.log("坐标拾取已取消")

    def _set_icon_path(self, path):
        for label, ctl in self.param_fields:
            if label.GetLabel() == "图标路径":
                ctl.SetValue(path)
                self._apply_form()
                return
        wx.MessageBox("请先选中一个需要图标的动作", "提示", wx.OK | wx.ICON_INFORMATION)

    def pick_icon(self, e=None):
        dlg = wx.FileDialog(self, "选择图标", ICON_DIR, "",
                            "图片 (*.png;*.jpg;*.bmp)|*.png;*.jpg;*.bmp", wx.FD_OPEN)
        if dlg.ShowModal() == wx.ID_OK:
            self._set_icon_path(dlg.GetPath())
        dlg.Destroy()

    def capture_icon(self, e=None):
        dialog = ScreenCaptureDialog(self)
        if dialog.ShowModal() != wx.ID_OK or not dialog.result:
            dialog.Destroy()
            return
        x, y, w, h = dialog.result
        dialog.Destroy()
        try:
            arr = grab_screen((x, y, w, h))
            image = wx.Image(w, h)
            image.SetData(arr.tobytes())
            name = "icon_" + datetime.now().strftime("%H%M%S") + ".png"
            path = os.path.join(ICON_DIR, name)
            image.SaveFile(path, wx.BITMAP_TYPE_PNG)
            self._set_icon_path(path)
            self.log(f"图标已截取：{path} ({w}x{h})")
        except Exception as ex:
            wx.MessageBox(str(ex), "截图失败", wx.OK | wx.ICON_ERROR)

    # ---------------- 退出 ----------------
    def on_close(self, e=None):
        if self.recording and self.events and not self.script_txt.GetValue():
            if wx.MessageBox("当前录制尚未保存为脚本，确定退出吗？", "未保存的录制",
                             wx.YES_NO | wx.NO_DEFAULT | wx.ICON_QUESTION) != wx.YES:
                return
        self.scheduler_alive = False
        self.recording = False
        self.stop_event.set()
        try:
            self.mouse_listener.stop()
            self.key_listener.stop()
        except Exception:
            pass
        self.Destroy()


if __name__ == "__main__":
    app = wx.App(False)
    MacroFrame().Show()
    app.MainLoop()
