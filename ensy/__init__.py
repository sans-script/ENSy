"""ENSy: Embedding Navigation System.

Importing the package sets ``OPENBLAS_CORETYPE=Haswell``: OpenBLAS otherwise
picks its matrix kernels for the processor (AVX-512 kernels on some CPUs, AVX2
on others), which changes t-SNE and UMAP even with a fixed seed (see
docs/AUDIT.md, section 4). Haswell is an AVX2 target, so it is set only on
x86-64 processors with AVX2 and FMA, and only when the variable is unset. It
acts only if this package is imported before NumPy (``python -m ensy...``,
``app.py`` and ``docs/make_projection_gif.py`` do so). Set
``ENSY_NATIVE_KERNELS=1`` to keep OpenBLAS's own choice.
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


_pin_kernels()
