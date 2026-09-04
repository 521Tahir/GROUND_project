"""GROUND package. Sets the process title so jobs are identifiable on the
shared box (requested by Tahir); no-op if setproctitle is unavailable."""
try:
    import setproctitle as _spt
    _spt.setproctitle("Tahir_Code")
except Exception:
    pass
