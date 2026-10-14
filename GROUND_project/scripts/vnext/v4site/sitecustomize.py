# Same process-title mechanism as the repository's sitecustomize.py ("Tahir-Code"), for vLLM jobs: vLLM renames its worker processes, so
# setproctitle is pinned to the repository's title in every process (engine core and tensor-parallel workers included).
try:
    import setproctitle as _spt
    _orig = _spt.setproctitle
    _orig("Tahir-Code")
    _spt.setproctitle = lambda *a, **k: _orig("Tahir-Code")
except Exception:
    pass
