"""未壓縮 npz 的成員直接 mmap（不整個載入）。也可以列出成員的 shape／dtype。
用法（列出）：python -I -X utf8 npzmap.py 檔案.npz"""
import sys
import zipfile
import struct
import numpy as np


def members(path):
    out = {}
    with zipfile.ZipFile(path) as zf, open(path, 'rb') as fh:
        for zi in zf.infolist():
            assert zi.compress_type == zipfile.ZIP_STORED, f'{zi.filename} 有壓縮，不能 mmap'
            fh.seek(zi.header_offset)
            h = fh.read(30)
            assert h[:4] == b'PK\x03\x04'
            nlen, xlen = struct.unpack('<HH', h[26:30])
            data_off = zi.header_offset + 30 + nlen + xlen
            fh.seek(data_off)
            ver = np.lib.format.read_magic(fh)
            rd = np.lib.format.read_array_header_1_0 if ver == (1, 0) else np.lib.format.read_array_header_2_0
            shape, fortran, dtype = rd(fh)
            out[zi.filename[:-4] if zi.filename.endswith('.npy') else zi.filename] = (fh.tell(), shape, fortran, dtype)
    return out


def mmap(path, name):
    off, shape, fortran, dtype = members(path)[name]
    return np.memmap(path, dtype=dtype, mode='r', offset=off, shape=shape, order='F' if fortran else 'C')


if __name__ == '__main__':
    for nm, (off, shape, fo, dt) in members(sys.argv[1]).items():
        print(nm, shape, dt, 'fortran' if fo else '', 'offset', off)
