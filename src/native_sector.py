"""Optional float64 kernel for the large full-label solver (requires a C compiler)."""
import ctypes
import functools
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np


@functools.lru_cache(maxsize=1)
def library():
    with tempfile.TemporaryDirectory() as d:
        module = Path(d, "sector_jump.so")
        subprocess.run([os.environ.get("CC", "cc"), "-O3", "-shared", "-fPIC",
                        str(Path(__file__).with_name("sector_jump.c")), "-o", str(module)], check=True)
        fn = ctypes.CDLL(str(module)).sector_jump
    i32 = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    f64 = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    fn.argtypes = [ctypes.c_int]*2 + [i32]*4 + [f64]*4
    fn.restype = None
    return fn


def jump_function(model, offset):
    from .dynamics import parity
    factors = [model.edge_factors(e, offset) for e in range(model.lat.N)]
    arrays = [np.asarray(model.lat.columns[p],np.int32) for p in ("X","Z")]
    for p in ("X","Z"):
        arrays.append(np.array([(-1)**parity(offset & model.basis.pauli(e,p)[1])
                                for e in range(model.lat.N)],np.int32))
    arrays.extend(np.stack(a) for a in zip(*factors))
    fn = library()
    def jump(v):
        if np.iscomplexobj(v):
            return jump(v.real) + 1j*jump(v.imag)
        out = np.empty(v.shape, dtype=np.float64)
        fn(model.n, model.lat.N, *arrays, np.ascontiguousarray(v,np.float64), out)
        return out
    return jump
