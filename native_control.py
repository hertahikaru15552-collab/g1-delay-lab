import ctypes as ct
import weakref

import numpy as np

from _control_lib import bind

array = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
_new = bind("create_queue", ct.c_void_p)
_delete = bind("destroy_queue", None, ct.c_void_p)
_deliver = bind("deliver", ct.c_int, ct.c_void_p, ct.c_int, ct.c_int)
_window = bind("reference_window", None, array, ct.c_int, ct.c_int, ct.c_int, ct.c_double, array)
_pd = bind("joint_pd", None, ct.c_int, *([array] * 8))


class DelayLine:
    def __init__(self):
        self._queue = _new()
        if not self._queue:
            raise MemoryError("Could not allocate delay queue")
        weakref.finalize(self, _delete, self._queue)

    def step(self, tick, delay):
        if not 0 <= tick <= 2147483647 or not 0 <= delay <= 2147483647 - tick:
            raise ValueError("Invalid schedule tick")
        active = _deliver(self._queue, tick, delay)
        if active == -2:
            raise MemoryError("Could not enqueue command")
        return active


def reference_window(table, frame, advance):
    if table.ndim != 2 or min(table.shape) <= 0 or not np.isfinite(advance):
        raise ValueError("Invalid reference table or offset")
    rows, columns = table.shape
    result = np.empty(10 * columns)
    _window(table, rows, columns, frame, advance, result)
    return result


class JointPD:
    def __init__(self, cfg):
        self.kp, self.kd, self.effort = (np.ascontiguousarray(a, dtype=float)
                                         for a in (cfg.kp, cfg.kd, cfg.effort_limit))
        if self.kp.ndim != 1 or self.kp.shape != self.kd.shape or self.kp.shape != self.effort.shape:
            raise ValueError("Inconsistent PD gain or limit dimensions")
        self.desired = np.empty_like(self.kp)
        self.command = np.empty_like(self.kp)

    def compute(self, target, position, velocity):
        args = [np.ascontiguousarray(a, dtype=float) for a in (target, position, velocity)]
        if any(a.shape != self.kp.shape for a in args):
            raise ValueError("Inconsistent joint vector dimensions")
        _pd(self.kp.size, *args, self.kp, self.kd, self.effort, self.desired, self.command)
