"""ENSy: Embedding Navigation System.

Importing the package pins every CPU-dependent numerical kernel to one x86-64
target, so that the projections are bit-identical across x86-64 Linux machines
with AVX2 and FMA (an AVX-512 Xeon and an AVX2 Core i9 give the same layouts;
see docs/AUDIT.md, section 4). Windows is not covered: with the same pins and
package versions, PCA differs from Linux in the last bits (about 2e-15) and
t-SNE and UMAP, which amplify such differences, give different layouts
(README, "Reproducibility across machines"). Three libraries choose kernels by processor:

* OpenBLAS (matrix products): ``OPENBLAS_CORETYPE=Haswell``.
* NumPy's own SIMD loops (``exp``, ``power``, ``log``...), which have AVX-512
  versions whose last bits differ: ``NPY_DISABLE_CPU_FEATURES`` lists the
  AVX-512 groups. UMAP's curve fit (``find_ab_params``) goes through them.
* numba, which compiles UMAP's code for the host: ``NUMBA_CPU_NAME=haswell``
  and an explicit ``NUMBA_CPU_FEATURES`` list. The name alone is not enough:
  without a feature list numba keeps the host's features (AVX-512 included).

The thread count is pinned separately (``ensy.projection``). The settings are
applied only on x86-64 processors with AVX2 and FMA, only to variables that
are unset, and only if this package is imported before NumPy and numba
(``python -m ensy...``, ``app.py`` and the scripts in ``docs/`` do so). Set
``ENSY_NATIVE_KERNELS=1`` to keep each library's own choice.
"""
from __future__ import annotations

import os
import platform
import sys

# The x86-64 feature set of an AVX2 + FMA processor (LLVM names). AVX-512 is
# switched off explicitly so a host that has it does not add it back.
NUMBA_FEATURES = ("+64bit,+avx,+avx2,+bmi,+bmi2,+cmov,+cx16,+cx8,+f16c,+fma,+fxsr,+lzcnt,+mmx,+movbe,"
                  "+popcnt,+sahf,+sse,+sse2,+sse3,+sse4.1,+sse4.2,+ssse3,+xsave,"
                  "-avx512f,-avx512bw,-avx512cd,-avx512dq,-avx512vl,-avx512vnni")
# NumPy's dispatch groups above AVX2 (numpy/_core/src/common/npy_cpu_features.h)
NUMPY_DISABLED = "AVX512F AVX512CD AVX512_KNL AVX512_KNM AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL AVX512_SPR"

KERNEL_ENV = {
    "OPENBLAS_CORETYPE": "Haswell",
    "NPY_DISABLE_CPU_FEATURES": NUMPY_DISABLED,
    "NUMBA_CPU_NAME": "haswell",
    "NUMBA_CPU_FEATURES": NUMBA_FEATURES,
}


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
    for k, v in KERNEL_ENV.items():
        os.environ.setdefault(k, v)
    # NumPy and numba read these variables when they are imported; too late here
    late = [m for m in ("numpy", "numba") if m in sys.modules]
    if late:
        import warnings

        warnings.warn(f"ensy imported after {', '.join(late)}: the kernel settings may not apply "
                      "(import ensy first; see the module docstring)", RuntimeWarning, stacklevel=2)


_pin_kernels()
