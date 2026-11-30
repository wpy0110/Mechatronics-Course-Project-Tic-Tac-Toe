# -*- coding: utf-8 -*-
"""
serial_link.py —— PC 与下位机（Arduino / STM32）的串口通信

采用行协议，ASCII，方便单片机端用 Serial.readStringUntil('\\n') 解析：
    PC → 下位机： MOVE,<格号1~9>,<放子x>,<放子y>,<取子x>,<取子y>
                  坐标单位为 mm（棋盘坐标系，见 coordinate.py）
    PC → 下位机： RESET / PING
    下位机 → PC： OK     表示已收到指令
                  DONE   表示动作执行完成
                  ERR,... 表示出错
读线程把收到的行放进队列，界面定时 poll() 取出，避免阻塞 UI。
"""

import queue
import threading

try:
    import serial
    from serial.tools import list_ports
except Exception:  # 未安装 pyserial 时仍允许界面启动
    serial = None
    list_ports = None


class SerialLink:
    def __init__(self):
        self._ser = None
        self._lock = threading.Lock()
        self._rx = queue.Queue()
        self._running = False
        self._thread = None
        self.port = None

    @staticmethod
    def available_ports():
        if list_ports is None:
            return []
        return [p.device for p in list_ports.comports()]

    @property
    def is_connected(self):
        return self._ser is not None

    def connect(self, port, baud=115200):
        if serial is None:
            return False, "未安装 pyserial，请先 pip install pyserial"
        self.disconnect()
        try:
            self._ser = serial.Serial(port, baud, timeout=0.1)
            self.port = port
            self._running = True
            self._thread = threading.Thread(target=self._read_loop, daemon=True)
            self._thread.start()
            return True, "串口已连接: %s @ %d" % (port, baud)
        except Exception as exc:
            self._ser = None
            return False, "串口连接失败: %s" % exc

    def disconnect(self):
        self._running = False
        if self._ser is not None:
            try:
                self._ser.close()
            except Exception:
                pass
        self._ser = None
        self.port = None

    def _read_loop(self):
        while self._running and self._ser is not None:
            try:
                line = self._ser.readline()
                if line:
                    text = line.decode("utf-8", "ignore").strip()
                    if text:
                        self._rx.put(text)
            except Exception:
                break
        self._running = False

    def send(self, text):
        if self._ser is None:
            return False
        try:
            with self._lock:
                self._ser.write((text + "\n").encode("utf-8"))
            return True
        except Exception:
            return False

    def poll(self):
        """取出自上次调用以来收到的所有行。"""
        lines = []
        while True:
            try:
                lines.append(self._rx.get_nowait())
            except queue.Empty:
                break
        return lines
