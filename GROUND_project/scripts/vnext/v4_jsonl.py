"""Crash/power-loss safety for resumable JSONL outputs: a reboot can leave the last line(s) of an output file zero-filled or truncated.
repair(path) keeps the longest prefix of valid JSON lines (copying the original to <path>.corrupt-<time> first if anything is dropped), so
a resumed job recomputes exactly the rows whose write did not reach the disk. Valid rows are never changed."""
import json, os, shutil, time
def repair(path):
    if not os.path.exists(path): return path
    good, bad = [], False
    with open(path, "rb") as fh:
        for l in fh:
            try: json.loads(l); good.append(l)
            except Exception: bad = True; break
    if bad:
        shutil.copy(path, f"{path}.corrupt-{int(time.time())}")
        with open(path, "wb") as fh: fh.writelines(good)
        print(f"v4_jsonl.repair: {path}: kept {len(good)} valid lines, dropped an invalid tail", flush=True)
    return path
