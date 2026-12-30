"""Import this FIRST (before numpy / torch / sklearn) so the run stays light on a shared laptop.

- Every maths library is limited to ONE thread (torch.set_num_threads alone does not cover NumPy/SciPy/sklearn BLAS).
- The process drops to below-normal priority, so the user's other work always wins the CPU.
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_v] = "1"


def lower_priority():
    try:
        import psutil
        p = psutil.Process()
        p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
    except Exception as e:          # never fail the run because of this
        print("could not lower priority:", e)


def usage():
    """(cpu seconds used by this process, current RSS in MB, peak working set in MB)."""
    import psutil
    p = psutil.Process()
    t = p.cpu_times()
    mi = p.memory_info()
    peak = getattr(mi, "peak_wset", mi.rss)
    return t.user + t.system, mi.rss / 2**20, peak / 2**20
