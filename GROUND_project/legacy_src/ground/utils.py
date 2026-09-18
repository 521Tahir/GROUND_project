from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True


def set_proc_title(tag: str) -> str:
    """Set an identifiable process title so admins can attribute GPU processes.
    Sets both the full cmdline (ps/top, and nvidia-smi on recent drivers) and the
    15-char kernel comm (what most nvidia-smi versions display). Returns the title.
    """
    user = os.environ.get("USER") or os.environ.get("LOGNAME") or "tahirahmad"
    # Title leads with GROUND (project id) and keeps the username so admins can
    # attribute the GPU process; tag carries the run details.
    full = f"Tahir_ground-Code"
    short = "Tahir_ground"  # kernel comm is capped at 15 chars
    try:
        import setproctitle
        setproctitle.setproctitle(full)
        
        try:
            setproctitle.setthreadtitle(short)
        except Exception:
            pass
    except Exception:
        pass
    # Belt-and-suspenders: write kernel comm directly (15-char limit).
    try:
        with open("/proc/self/comm", "w") as fh:
            fh.write(short)
    except Exception:
        pass
    return full


def is_main_process() -> bool:
    return int(os.environ.get("RANK", "0")) == 0


def rank0_print(*args: Any, **kwargs: Any) -> None:
    if is_main_process():
        print(*args, **kwargs, flush=True)


def write_json(data: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def append_jsonl(record: Dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> Iterator[Dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def flatten(nested: Iterable[Iterable[Any]]) -> List[Any]:
    return [x for group in nested for x in group]


def safe_str(x: Any) -> str:
    if x is None:
        return ""
    if isinstance(x, bytes):
        return x.decode("utf-8", errors="ignore")
    if isinstance(x, (list, tuple)):
        return ", ".join(safe_str(v) for v in x)
    if isinstance(x, dict):
        return json.dumps(x, ensure_ascii=False)
    return str(x)


def move_to_device(batch: Dict[str, Any], device: torch.device | str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            out[key] = value.to(device, non_blocking=True)
        else:
            out[key] = value
    return out


def count_parameters(model: torch.nn.Module) -> Dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}
