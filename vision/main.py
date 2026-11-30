# -*- coding: utf-8 -*-
"""
main.py —— 程序入口

运行：
    cd vision
    python main.py

依赖安装：
    pip install -r requirements.txt
"""

import sys


def main():
    try:
        from qt_env import prepare_qt
        prepare_qt()   # 先修复 Qt 插件路径，再创建 QApplication
        from PyQt5.QtWidgets import QApplication
    except ImportError:
        print("未安装 PyQt5，请先执行: pip install -r requirements.txt")
        return 1

    from ui_main import MainWindow

    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
