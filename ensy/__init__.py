"""ENSy: Embedding Navigation System.

Importing the package fixes the floating-point code paths that change t-SNE and
UMAP from one processor to another, so every machine reproduces the canonical
results (see docs/AUDIT.md, section 4):

- ``OPENBLAS_CORETYPE=Haswell``: OpenBLAS otherwise picks its matrix kernels
  for the processor (AVX-512 kernels on some CPUs, AVX2 on others);
- ``NUMBA_CPU_NAME=haswell``: Numba (UMAP) otherwise compiles for the host CPU.

Both are AVX2 targets, so they are set only on x86-64 processors with AVX2 and
FMA, and only when the variable is unset. They act only if this package is
imported before NumPy and Numba (``python -m ensy...`` and ``app.py`` do so).
Set ``ENSY_NATIVE_KERNELS=1`` to keep the libraries' own choice.
"""
from __future__ import annotations

import os
import platform
import sys


def _has_avx2_fma() -> bool:
    if platform.machine().lower() not in ("x86_64", "amd64"):
        return False
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/cpuinfo", encoding="ascii", errors="ignore") as f:
                for line in f:
                    if line.startswith("flags"):
                        flags = line.split()
                        return "avx2" in flags and "fma" in flags
        except OSError:
            return False
        return False
    if sys.platform == "win32":
        import ctypes

        # PF_AVX2_INSTRUCTIONS_AVAILABLE = 40 (Windows 10+); AVX2 processors have FMA
        return bool(ctypes.windll.kernel32.IsProcessorFeaturePresent(40))
    return False


def _pin_kernels() -> None:
    if os.environ.get("ENSY_NATIVE_KERNELS") == "1" or not _has_avx2_fma():
        return
    os.environ.setdefault("OPENBLAS_CORETYPE", "Haswell")
    os.environ.setdefault("NUMBA_CPU_NAME", "haswell")


_pin_kernels()
