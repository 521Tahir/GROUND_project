"""Exit guard for vLLM jobs. vLLM 0.11 can hang after a worker error (e.g. CUDA OOM during warm-up): the main process raises, but the
engine-core and tensor-parallel worker processes stay alive and keep the GPUs. install() makes an unhandled exception in THIS job print its
traceback and then terminate the job's own process group (the job's shell, engine core and workers -- nothing else), so the queue records a
failure instead of a hung job holding GPUs."""
import os, signal, sys, traceback
def install():
    def hook(t, v, tb):
        traceback.print_exception(t, v, tb); sys.stderr.flush(); sys.stdout.flush()
        try: os.killpg(os.getpgrp(), signal.SIGKILL)
        finally: os._exit(1)
    sys.excepthook = hook
