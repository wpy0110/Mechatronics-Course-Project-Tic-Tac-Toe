# -*- coding: utf-8 -*-
"""
qt_env.py —— PyQt5 启动环境修复（必须在 import PyQt5 之前调用）

Windows 下 pip 安装的 PyQt5 偶尔会报：
    "This application failed to start because no Qt platform plugin could be initialized."
原因通常是：
    1) Qt5/bin 不在 DLL 搜索路径，qwindows.dll 的依赖找不到；
    2) QT_PLUGIN_PATH / QT_QPA_PLATFORM_PLUGIN_PATH 被其他软件改坏；
    3) 从错误的目录启动导致找错 platforms 插件目录。
这里显式把 PyQt5 自带的 bin 与 plugins 目录配置好。
"""

import os
import sys


def prepare_qt():
    if sys.platform != "win32":
        return
    try:
        import PyQt5
    except Exception:
        return

    # 机器上其他软件可能把平台插件变量改坏，这里统一清理为 windows
    bad_platform = os.environ.get("QT_QPA_PLATFORM", "").lower()
    if bad_platform and bad_platform != "windows":
        os.environ.pop("QT_QPA_PLATFORM", None)

    pyqt_dir = os.path.dirname(PyQt5.__file__)
    qt_bin = os.path.join(pyqt_dir, "Qt5", "bin")
    qt_plugins = os.path.join(pyqt_dir, "Qt5", "plugins")
    platforms = os.path.join(qt_plugins, "platforms")

    if os.path.isdir(qt_bin):
        try:
            os.add_dll_directory(qt_bin)
        except Exception:
            pass
        os.environ["PATH"] = qt_bin + os.pathsep + os.environ.get("PATH", "")

    if os.path.isdir(platforms):
        # 强制覆盖，避免被机器上其他 Qt 软件写坏
        os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = platforms
    if os.path.isdir(qt_plugins):
        os.environ["QT_PLUGIN_PATH"] = qt_plugins
