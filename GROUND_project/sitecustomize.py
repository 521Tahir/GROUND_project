# Loaded automatically by Python when this directory is on PYTHONPATH (every vNext/V2 job): sets the process title used on the shared GPUs.
try:
    import setproctitle; setproctitle.setproctitle("Tahir-Code")
except Exception:
    pass
