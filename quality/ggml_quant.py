"""llama.cpp's own quantizers on PyTorch weights, through its libggml-base library.

Calls ggml_quantize_chunk(), the function llama-quantize uses, and converts the
result back to fp32, so both projects are scored with the same model code.
"""
import ctypes
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

_P, _I64, _SZ, _INT = ctypes.c_void_p, ctypes.c_int64, ctypes.c_size_t, ctypes.c_int


class Ggml:
    def __init__(self, llama_dir, threads=None):
        root = Path(llama_dir)
        libs = sorted(root.glob("build/**/libggml-base.so"))
        if not libs:
            raise FileNotFoundError(f"libggml-base.so not found under {root}/build")
        self.lib = ctypes.CDLL(str(libs[0]))
        self.lib.ggml_quantize_chunk.argtypes = [_INT, _P, _P, _I64, _I64, _I64, _P]
        self.lib.ggml_quantize_chunk.restype = _SZ
        self.lib.ggml_row_size.argtypes = [_INT, _I64]
        self.lib.ggml_row_size.restype = _SZ
        self.header = (root / "ggml/include/ggml.h").read_text()
        self.threads = threads or os.cpu_count()

    def type_id(self, name):
        return int(re.search(rf"GGML_TYPE_{name.upper()}\s*=\s*(\d+)", self.header)[1])

    def bits_per_weight(self, name, k):
        return 8 * self.lib.ggml_row_size(self.type_id(name), k) / k

    def roundtrip(self, w, name, imatrix):
        """Quantize w (rows x columns) to a ggml type and back."""
        src = w.detach().float().cpu().contiguous()
        im = imatrix.detach().float().cpu().contiguous()
        N, K = src.shape
        assert im.shape == (K,)
        tid = self.type_id(name)
        row = self.lib.ggml_row_size(tid, K)
        buf = torch.empty(N * row, dtype=torch.uint8)
        dst = torch.empty_like(src)
        dequant = getattr(self.lib, f"dequantize_row_{name}")
        dequant.argtypes, dequant.restype = [_P, _P, _I64], None

        def work(r0):
            n = min(step, N - r0)
            got = self.lib.ggml_quantize_chunk(tid, src.data_ptr(), buf.data_ptr(), r0 * K, n, K, im.data_ptr())
            assert got == n * row
            dequant(buf.data_ptr() + r0 * row, dst.data_ptr() + r0 * K * 4, n * K)

        step = max(1, N // (4 * self.threads))
        with ThreadPoolExecutor(self.threads) as pool:
            list(pool.map(work, range(0, N, step)))
        return dst
