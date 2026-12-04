# -*- coding: utf-8 -*-
"""
按键精灵：录制鼠标键盘 -> 保存脚本 -> 回放；支持定时回放（一次/每天）、
定时前置启动指定程序，以及手动打开指定程序。

依赖：pip install pynput wxPython
运行：python key_wizard.py
"""

import json
import os
import subprocess
import threading
import time
import wx
from datetime import datetime, timedelta

from pynput import keyboard, mouse

APP_DIR = os.path.dirname(os.path.abspath(__file__))
SCRIPT_DIR = os.path.join(APP_DIR, "scripts")
TASK_FILE = os.path.join(APP_DIR, "tasks.json")
DEFAULT_TASK = {
    "enabled": False, "mode": "once", "trigger": "", "script": "",
    "loop": 1, "app_path": "", "app_args": "", "app_delay": 2,
}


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


class MacroFrame(wx.Frame):
    def __init__(self):
        super().__init__(None, title="按键精灵 - 录制 / 回放 / 定时 / 启动程序", size=(940, 790))
        self.panel = wx.Panel(self)
        self.events = []
        self.recording = False
        self.playing = False
        self.stop_event = threading.Event()
        self.play_lock = threading.Lock()
        self.record_start = 0.0
        self.last_move_t = 0
        self.last_pos = None
        self.last_daily_run = None
        self.scheduler_alive = True
        self.task = self.load_task()

        self.mouse_ctl = mouse.Controller()
        self.key_ctl = keyboard.Controller()
        os.makedirs(SCRIPT_DIR, exist_ok=True)

        self.build_ui()
        self.apply_task_to_ui(self.task)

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

    # ---------------- UI ----------------
    def lbl(self, parent, text, bold=False):
        st = wx.StaticText(parent, label=text)
        if bold:
            st.SetFont(st.GetFont().Bold())
        return st

    def row(self, parent, sizer, label, *controls):
        line = wx.BoxSizer(wx.HORIZONTAL)
        line.Add(self.lbl(parent, label), 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 8)
        for c in controls:
            line.Add(c, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 6)
        sizer.Add(line, 0, wx.BOTTOM, 8)

    def section(self, parent, sizer, title):
        sizer.Add(self.lbl(parent, title, bold=True), 0, wx.BOTTOM, 6)
        box = wx.BoxSizer(wx.VERTICAL)
        sizer.Add(box, 0, wx.EXPAND | wx.BOTTOM, 12)
        return box

    def build_ui(self):
        root = wx.BoxSizer(wx.VERTICAL)
        self.nb = wx.Notebook(self.panel)
        self.tab_record = wx.Panel(self.nb)
        self.tab_timer = wx.Panel(self.nb)
        self.tab_app = wx.Panel(self.nb)
        self.nb.AddPage(self.tab_record, "录制 / 回放")
        self.nb.AddPage(self.tab_timer, "定时任务")
        self.nb.AddPage(self.tab_app, "打开程序")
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
            btns.Add(b, 0, wx.RIGHT, 8)
        self.btn_stop_rec.Disable()
        self.btn_stop_play.Disable()
        s.Add(btns, 0, wx.BOTTOM, 12)
        self.btn_start.Bind(wx.EVT_BUTTON, self.start_record)
        self.btn_stop_rec.Bind(wx.EVT_BUTTON, self.stop_record)
        self.btn_play.Bind(wx.EVT_BUTTON, self.play_current)
        self.btn_stop_play.Bind(wx.EVT_BUTTON, self.stop_play)

        box1 = self.section(p, s, "脚本文件")
        self.script_txt = wx.TextCtrl(p, size=(560, -1))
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
        line.Add(self.event_label, 0, wx.ALIGN_CENTER_VERTICAL)
        box2.Add(line, 0, wx.BOTTOM, 8)

        hint = self.lbl(p, "提示：录制时鼠标移动、点击、滚轮和键盘按下/抬起都会按原始时间间隔记录；"
                           "回放期间请勿操作鼠标键盘。")
        hint.Wrap(880)
        s.Add(hint, 0, wx.BOTTOM, 8)
        p.SetSizer(s)

        # ---- 定时任务 ----
        s = wx.BoxSizer(wx.VERTICAL)
        p = self.tab_timer
        s.Add(self.lbl(p, "录制一次脚本，设置时间后自动回放；可选在回放前先启动指定程序。", bold=True), 0, wx.BOTTOM, 12)

        box = self.section(p, s, "任务内容")
        self.task_script = wx.TextCtrl(p, size=(540, -1))
        b1 = wx.Button(p, label="浏览")
        self.row(p, box, "脚本文件", self.task_script, b1)
        b1.Bind(wx.EVT_BUTTON, lambda e: self.browse_file(self.task_script, "JSON 脚本 (*.json)|*.json"))

        self.mode = wx.Choice(p, choices=["once", "daily"], size=(560, -1))
        self.row(p, box, "触发方式", self.mode)
        self.row(p, box, "", self.lbl(p, "once=指定日期时间执行一次；daily=每天同一时间"))

        self.trigger_txt = wx.TextCtrl(p, size=(260, -1))
        self.row(p, box, "触发时间", self.trigger_txt)
        self.row(p, box, "", self.lbl(p, "once 填 2026-11-23 10:30:00；daily 填 10:30:00"))

        self.task_loop = wx.TextCtrl(p, value="1", size=(70, -1))
        self.row(p, box, "回放循环", self.task_loop)
        box.AddSpacer(4)

        box = self.section(p, s, "回放前启动程序（可选）")
        self.task_app = wx.TextCtrl(p, size=(540, -1))
        b2 = wx.Button(p, label="浏览")
        self.row(p, box, "程序路径", self.task_app, b2)
        b2.Bind(wx.EVT_BUTTON, lambda e: self.browse_file(self.task_app, self.APP_FILTER))
        self.task_args = wx.TextCtrl(p, size=(540, -1))
        self.row(p, box, "启动参数", self.task_args)
        self.task_delay = wx.TextCtrl(p, value="2", size=(70, -1))
        self.row(p, box, "启动后等待(秒)", self.task_delay)
        box.AddSpacer(4)

        self.enable_chk = wx.CheckBox(p, label="启用定时任务（程序退出后任务不执行）")
        s.Add(self.enable_chk, 0, wx.BOTTOM, 8)
        line = wx.BoxSizer(wx.HORIZONTAL)
        b_save_task = wx.Button(p, label="保存并启用任务")
        b_cancel_task = wx.Button(p, label="取消任务")
        line.Add(b_save_task, 0, wx.RIGHT, 8)
        line.Add(b_cancel_task, 0)
        s.Add(line, 0, wx.BOTTOM, 10)
        b_save_task.Bind(wx.EVT_BUTTON, self.save_task)
        b_cancel_task.Bind(wx.EVT_BUTTON, self.cancel_task)
        self.task_status = self.lbl(p, "当前任务：未启用", bold=True)
        self.task_status.SetForegroundColour(wx.Colour(0, 100, 200))
        s.Add(self.task_status, 0)
        p.SetSizer(s)

        # ---- 打开程序 ----
        APP_FILTER = "程序 (*.exe;*.bat;*.cmd;*.lnk)|*.exe;*.bat;*.cmd;*.lnk|所有文件 (*.*)|*.*"
        self.APP_FILTER = APP_FILTER
        s = wx.BoxSizer(wx.VERTICAL)
        p = self.tab_app
        s.Add(self.lbl(p, "手动启动一个程序或文件（与定时任务中的前置启动互相独立）。", bold=True), 0, wx.BOTTOM, 14)
        box = self.section(p, s, "目标")
        self.app_path = wx.TextCtrl(p, size=(560, -1))
        b_browse = wx.Button(p, label="浏览…")
        self.row(p, box, "路径", self.app_path, b_browse)
        b_browse.Bind(wx.EVT_BUTTON, lambda e: self.browse_file(self.app_path, APP_FILTER))
        self.app_args = wx.TextCtrl(p, size=(560, -1))
        self.row(p, box, "参数", self.app_args)
        b_open = wx.Button(p, label="打开")
        line = wx.BoxSizer(wx.HORIZONTAL)
        line.AddStretchSpacer()
        line.Add(b_open, 0)
        box.Add(line, 0, wx.EXPAND | wx.TOP, 6)
        b_open.Bind(wx.EVT_BUTTON, self.launch_manual_app)
        box.AddSpacer(6)
        hint = self.lbl(p, "支持 .exe / .bat / 快捷方式，也支持直接用默认程序打开文档（如 .txt）。")
        hint.SetForegroundColour(wx.Colour(90, 90, 90))
        box.Add(hint, 0, wx.LEFT, 90)
        p.SetSizer(s)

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
        data = {"format": "key-wizard/1", "created": datetime.now().isoformat(timespec="seconds"),
                "events": self.events}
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
        if not isinstance(data, dict) or not isinstance(data.get("events"), list):
            raise ValueError("脚本格式不正确（缺少 events 数组）")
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
            events = self.read_script(path)["events"]
            self.log(f"开始回放 {os.path.basename(path)}，{len(events)} 个事件，{loop} 次，速度 {speed}x")
            for _ in range(loop):
                last_t = 0
                for ev in events:
                    if self.stop_event.is_set():
                        break
                    delay = max(0, (int(ev.get("t", 0)) - last_t) / 1000.0 / speed)
                    if delay:
                        self.stop_event.wait(delay)
                    last_t = int(ev.get("t", 0))
                    self.apply_event(ev)
                if self.stop_event.is_set():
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

    def apply_event(self, ev):
        kind = ev.get("type")
        try:
            if kind == "move":
                self.mouse_ctl.position = (int(ev["x"]), int(ev["y"]))
            elif kind == "click":
                self.mouse_ctl.position = (int(ev["x"]), int(ev["y"]))
                btn = getattr(mouse.Button, ev["button"], mouse.Button.left)
                (self.mouse_ctl.press if ev["pressed"] else self.mouse_ctl.release)(btn)
            elif kind == "scroll":
                self.mouse_ctl.scroll(int(ev["dx"]), int(ev["dy"]))
            elif kind == "key":
                k = str_to_key(ev["key"])
                if k is not None:
                    (self.key_ctl.press if ev["pressed"] else self.key_ctl.release)(k)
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
    def load_task(self):
        try:
            with open(TASK_FILE, "r", encoding="utf-8") as f:
                task = {**DEFAULT_TASK, **json.load(f)}
        except (OSError, ValueError):
            task = DEFAULT_TASK.copy()
        if not task.get("trigger"):
            task["trigger"] = (datetime.now() + timedelta(minutes=10)).strftime("%Y-%m-%d %H:%M:%S")
        return task

    def save_task_file(self):
        try:
            with open(TASK_FILE, "w", encoding="utf-8") as f:
                json.dump(self.task, f, ensure_ascii=False, indent=1)
        except OSError as ex:
            self.log(f"任务配置保存失败：{ex}")

    def apply_task_to_ui(self, task):
        self.task_script.SetValue(task.get("script", ""))
        self.mode.SetSelection(0 if task.get("mode", "once") == "once" else 1)
        self.trigger_txt.SetValue(task.get("trigger", ""))
        self.task_loop.SetValue(str(task.get("loop", 1)))
        self.task_app.SetValue(task.get("app_path", ""))
        self.task_args.SetValue(task.get("app_args", ""))
        self.task_delay.SetValue(str(task.get("app_delay", 2)))
        self.enable_chk.SetValue(bool(task.get("enabled", False)))
        if self.enable_chk.GetValue():
            self.task_status.SetLabel(f"当前任务：已启用，触发时间 {task.get('trigger')}")

    def save_task(self, e=None):
        script = self.task_script.GetValue().strip()
        if not script or not os.path.isfile(script):
            wx.MessageBox("请选择要定时回放的脚本文件", "提示", wx.OK | wx.ICON_INFORMATION)
            return
        mode = self.mode.GetStringSelection()
        trigger = self.trigger_txt.GetValue().strip()
        parsed = parse_trigger(mode, trigger)
        if parsed is None:
            sample = "2026-11-23 10:30:00" if mode == "once" else "10:30:00"
            wx.MessageBox(f"触发时间格式不正确，示例：{sample}", "提示", wx.OK | wx.ICON_INFORMATION)
            return
        try:
            loop = max(1, int(self.task_loop.GetValue()))
            delay = max(0, int(self.task_delay.GetValue()))
        except ValueError:
            wx.MessageBox("循环次数或等待时间输入有误", "提示", wx.OK | wx.ICON_INFORMATION)
            return
        self.task = {
            "enabled": True, "mode": mode, "trigger": trigger, "script": script,
            "loop": loop, "app_path": self.task_app.GetValue().strip(),
            "app_args": self.task_args.GetValue().strip(), "app_delay": delay,
        }
        if mode == "daily" and datetime.now().time() >= parsed:
            self.last_daily_run = datetime.now().date()
            self.log("今天的触发时间已过，将从明天开始执行")
        else:
            self.last_daily_run = None
        self.save_task_file()
        self.task_status.SetLabel(f"当前任务：已启用，{mode} @ {trigger}")
        self.log(f"定时任务已保存：{mode} @ {trigger} -> {os.path.basename(script)}")

    def cancel_task(self, e=None):
        self.task["enabled"] = False
        self.enable_chk.SetValue(False)
        self.save_task_file()
        self.task_status.SetLabel("当前任务：已取消")
        self.log("定时任务已取消")

    def scheduler_loop(self):
        while self.scheduler_alive:
            try:
                if self.task.get("enabled") and not self.playing:
                    if self.is_due():
                        wx.CallAfter(self.task_status.SetLabel, "当前任务：已触发，正在执行…")
                        self.run_task(dict(self.task))
                time.sleep(0.5)
            except Exception as ex:
                self.log(f"定时任务异常：{ex}")
                time.sleep(1)

    def is_due(self):
        now = datetime.now()
        parsed = parse_trigger(self.task.get("mode", "once"), self.task.get("trigger", ""))
        if parsed is None:
            return False
        if self.task.get("mode") == "daily":
            if now.time() >= parsed and self.last_daily_run != now.date():
                self.last_daily_run = now.date()
                return True
            return False
        return now >= parsed

    def run_task(self, task):
        path = task.get("script", "")
        if not path or not os.path.isfile(path):
            self.log(f"定时任务失败：脚本不存在 {path}")
        else:
            app_path = task.get("app_path", "")
            if app_path:
                try:
                    self.launch_app(app_path, task.get("app_args", ""))
                    self.log(f"定时任务：已启动程序 {os.path.basename(app_path)}，等待 {task.get('app_delay', 0)} 秒")
                    time.sleep(max(0, int(task.get("app_delay", 0))))
                except Exception as ex:
                    self.log(f"定时任务：启动程序失败 {ex}")
            self.play_file(path, loop=int(task.get("loop", 1)), speed=1.0)
        if task.get("mode") == "once":
            def done():
                self.enable_chk.SetValue(False)
                self.task["enabled"] = False
                self.save_task_file()
                self.task_status.SetLabel("当前任务：已完成（一次性任务自动关闭）")
            wx.CallAfter(done)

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
