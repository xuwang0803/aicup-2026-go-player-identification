"""把目前程序設成「低於一般」優先順序，再在同一個程序裡執行指定的 Python 程式（runpy；原程式不動）。
用法: python -I -X utf8 experiments/round5/hardneg_lowrun.py <程式路徑> [程式參數...]
"""
import ctypes
import runpy
import sys

k = ctypes.windll.kernel32
k.GetCurrentProcess.restype = ctypes.c_void_p
k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
k.SetPriorityClass(k.GetCurrentProcess(), 0x4000)
target = sys.argv[1]
sys.argv = sys.argv[1:]
runpy.run_path(target, run_name='__main__')
