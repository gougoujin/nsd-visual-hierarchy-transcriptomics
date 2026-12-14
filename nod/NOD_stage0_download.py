#!/usr/bin/env python3
"""NOD / ds004496 selective anonymous S3 download. Keep ds004496.csv.gz beside this file.
Python 3.9+ and requests. Use plan, probe, download, verify. No AWS credentials.
The index pins all paths. Missing n02 image lengths and MD5-style ETags
are completed from S3 listings on the user's machine by plan --exact or download.
"""
import argparse
import csv
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import random
import shutil
import sys
import threading
import time
import re
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import quote

MANIFEST_SHA256 = "bfd158878819955c7015e3cd3ffc913a186bd9604caf86c9e0c5d063f2eccb2f"
GIB = 1024**3
FIELDS = ["Key", "Bytes", "ETag", "Subject", "Type", "Object", "Test"]
LOCAL = threading.local()
STOP = threading.Event()
BAR = None


def new_session():
    import requests
    s = requests.Session()
    s.headers.update({"Accept-Encoding": "identity", "User-Agent": "NOD-Stage0/1.1"})
    return s


def require_requests():
    try:
        import requests
    except ImportError:
        sys.exit("Install requests before using network modes.")


def duration(sec):
    if sec is None:
        return "--:--:--"
    h, rem = divmod(max(0,int(sec)),3600)
    return f"{h:02}:{rem//60:02}:{rem%60:02}"


class Progress:
    """Single-line display. Failed files never count as complete."""
    def __init__(self, title, total, files, unit="bytes"):
        self.lock = threading.Lock()
        self.title, self.total, self.files, self.unit = title, total, files, unit
        self.active = {}
        self.done = self.count = self.errors = self.net = self.last_net = 0
        self.start = self.tick = time.monotonic()
        self.last = self.width = 0
        self.rate = 0
        self.show(True)

    def block(self, key, position, received):
        with self.lock:
            self.active[key] = position
            self.net += received
            self.show()

    def finish(self, key, amount, ok=True):
        with self.lock:
            self.active.pop(key, None)
            if ok:
                self.done += amount
                self.count += 1
            else:
                self.errors += 1
            self.show()

    def show(self, end=False):
        now = time.monotonic()
        if not end and now-self.last < (0.25 if sys.stdout.isatty() else 5):
            return
        self.last = now
        current = self.done + sum(self.active.values())
        portion = min(1, current/max(1,self.total))
        elapsed = max(now-self.start, .001)
        if now-self.tick >= .75 or end:
            self.rate = (self.net-self.last_net) / max(.001, now-self.tick)
            self.tick, self.last_net = now, self.net
        eta = (self.total-current)*elapsed/current if current else None
        if self.unit == "bytes":
            speed = self.rate if self.title != "Verify" else self.done/elapsed
            tail = (f" {current/GIB:.2f}/{self.total/GIB:.2f}GiB"
                    f" {speed/1048576:.1f}MiB/s ETA {duration(eta)}")
        else:
            tail = ""
        tail += f" {self.count}/{self.files} err={self.errors}"
        prefix = f"{self.title} {portion:6.2%} "
        cols = shutil.get_terminal_size((110,24)).columns
        length = max(6, min(32, cols-len(prefix)-len(tail)-5))
        marks = int(length*portion)
        line = prefix + "[" + "#"*marks + "-"*(length-marks) + "]" + tail
        if sys.stdout.isatty():
            print("\r"+line.ljust(self.width), end="", flush=True)
        else:
            print(line, flush=True)
        self.width = len(line)

    def close(self):
        with self.lock:
            self.show(True)
            if sys.stdout.isatty():
                print()


def read_index():
    raw = Path(__file__).with_name("ds004496.csv.gz").read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA256:
        raise ValueError("Manifest changed. Extract the original script and ds004496.csv.gz together.")
    rows = list(csv.DictReader(io.StringIO(gzip.decompress(raw).decode("utf8"))))
    for row in rows:
        row["Bytes"] = int(row["Bytes"])
    return rows


def resolve_sizes(rows, meta, online, attempts):
    """Only ListObjectsV2 metadata. Save each page for resuming on slow networks."""
    prefix = "ds004496/stimuli/imagenet/n02"
    missing = {r["Key"]: r for r in rows if not r["Bytes"]}
    if not missing:
        return
    cache = meta / ("sizes_" + MANIFEST_SHA256[:10])
    cache.mkdir(exist_ok=True)
    progress = Progress("Index",len(missing),len(missing),"objects") if online else None
    token = ""
    session = None
    for page in range(1, 101):
        dest = cache / f"{page:03}.json"
        if dest.exists():
            payload = json.loads(dest.read_text(encoding="utf8"))
        else:
            if not online:
                return
            import requests
            if session is None:
                session = new_session()
            params = {"list-type":"2", "prefix":prefix}
            if token:
                params["continuation-token"] = token
            for i in range(attempts):
                try:
                    resp = session.get("https://s3.amazonaws.com/openneuro.org", params=params,
                                       timeout=(15, 90))
                    resp.raise_for_status()
                    doc = ET.fromstring(resp.content)
                    if doc.findtext("{*}Prefix") != prefix:
                        raise ValueError("Unexpected S3 listing")
                    break
                except (requests.RequestException, ValueError, ET.ParseError):
                    if i+1 == attempts:
                        raise
                    time.sleep(min(45,2**i)+random.random())
            values = {entry.findtext("{*}Key")[9:]:
                      [int(entry.findtext("{*}Size")), entry.findtext("{*}ETag").strip('"')]
                      for entry in doc.findall("{*}Contents")}
            payload = {"items":values, "next":doc.findtext("{*}NextContinuationToken")}
            tmp = dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload), encoding="utf8")
            os.replace(tmp,dest)
        for key, (n,h) in payload["items"].items():
            if key in missing:
                if n <= 0 or not re.fullmatch("[0-9a-f]{32}", h):
                    raise ValueError("Unexpected size/ETag for "+key)
                r = missing.pop(key)
                r["Bytes"], r["ETag"] = n, h
                if progress:
                    progress.finish(key, 1)
        if not missing:
            if progress:
                progress.close()
            if session is not None:
                session.close()
            return
        token = payload["next"]
        if not token:
            break
    raise ValueError(f"Unresolved objects: {len(missing)}. First: {next(iter(missing))}")


def write_csv(path, rows, fields=FIELDS):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def checksum(path):
    h = hashlib.md5()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024**2), b""):
            h.update(block)
    return h.hexdigest()


def partial(path):
    return path.with_name(path.name + ".part")


def valid_file(path, row):
    return path.is_file() and path.stat().st_size == row["Bytes"] and checksum(path) == row["ETag"]


def size(n):
    return f"{n:,} bytes ({n/1e9:.4f} GB, {n/GIB:.4f} GiB)"


def get_one(row, path, attempts):
    import requests
    if not hasattr(LOCAL, "s"):
        LOCAL.s = new_session()
    src = row["Object"]
    # Anonymous S3 HTTPS GET. All hosts and keys are pinned by the packaged index.
    url = "https://s3.amazonaws.com/" + quote(src, safe="/")
    target = partial(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = row["Bytes"]
    err = ""
    for i in range(attempts):
        if STOP.is_set():
            raise InterruptedError()
        offset = target.stat().st_size if target.exists() else 0
        if offset == n and valid_file(target, row):
            os.replace(target, path)
            return
        if offset >= n:
            target.unlink()
            offset = 0
        hdr = {"Range": f"bytes={offset}-"} if offset else {}
        try:
            with LOCAL.s.get(url, headers=hdr, timeout=(15, 90), stream=True) as res:
                if res.status_code == 416 and offset:
                    target.unlink()
                    raise ValueError("Stale partial content, restarting")
                res.raise_for_status()
                if res.status_code == 206:
                    if res.headers.get("Content-Range") != f"bytes {offset}-{n-1}/{n}":
                        raise ValueError("Unexpected Content-Range")
                elif res.status_code == 200:
                    offset = 0  # Never append a full response to a partial file.
                else:
                    raise ValueError("Unexpected HTTP status")
                etag = res.headers.get("ETag", "").strip('"')
                if etag and etag != row["ETag"]:
                    raise ValueError("Remote ETag differs from pinned version")
                with target.open("ab" if offset else "wb") as f:
                    for block in res.iter_content(256*1024):
                        if STOP.is_set():
                            raise InterruptedError()
                        if f.tell() + len(block) > n:
                            raise ValueError("Response too large")
                        f.write(block)
                        if BAR:
                            BAR.block(row["Key"], f.tell(), len(block))
            if not valid_file(target, row):
                if target.stat().st_size >= n:
                    target.unlink()
                raise ValueError("Incomplete response or MD5 mismatch")
            os.replace(target, path)
            return
        except (requests.RequestException, ValueError) as exc:
            err = str(exc)
            if i + 1 < attempts:
                STOP.wait(min(45, 2**i) + random.random())
    raise RuntimeError(err)


def process(root, row, mode, attempts):
    path = root / row["Key"]
    if valid_file(path, row):
        return "ok"
    if mode == "verify":
        raise ValueError("Missing" if not path.exists() else "Wrong length or MD5")
    # Do not replace user files silently. Keep a mismatched copy at a unique name.
    if path.exists():
        if not path.is_file():
            raise ValueError("Not a regular file")
        backup = path.with_name(path.name + ".bad." + str(time.time_ns()))
        path.rename(backup)
        print("Saved old copy:", backup, flush=True)
    get_one(row, path, attempts)
    return "fetched"


def plan(root, rows):
    total = sum(r["Bytes"] for r in rows)
    for group in sorted({r["Type"] for r in rows}):
        part = [r["Bytes"] for r in rows if r["Type"] == group]
        print(f"{group:10} {len(part):6,}  {size(sum(part))}")
    print("Total:", len(rows), "files,", size(total))
    todo = 0
    scan = Progress("Scan",len(rows),len(rows),"objects")
    for r in rows:
        scan.finish(r["Key"],1)
        p = root / r["Key"]
        if p.is_file() and p.stat().st_size == r["Bytes"]:
            continue
        q = partial(p)
        n = q.stat().st_size if q.is_file() else 0
        todo += r["Bytes"] - (n if n < r["Bytes"] else 0)
    scan.close()
    print("Remaining (size only):", size(todo))
    print("Free on target:", size(shutil.disk_usage(root).free), flush=True)
    return total, todo


def main():
    global BAR
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["plan", "probe", "download", "verify"])
    ap.add_argument("--root", type=Path, default=Path("data/nsd/NOD"))
    ap.add_argument("--exact", action="store_true", help="plan with remote S3 listing only")
    ap.add_argument("--subjects", type=int, nargs="+", choices=range(1, 10))
    ap.add_argument("--workers", type=int, choices=range(1, 33))
    ap.add_argument("--attempts", type=int, default=7)
    args = ap.parse_args()
    if args.workers is None:
        args.workers = 1 if args.mode == "verify" else 4
    if args.attempts < 1 or (args.mode == "probe" and args.subjects):
        ap.error("probe is fixed to sub-01. attempts must be positive.")
    rows = read_index()
    ids = sorted(set(args.subjects or range(1, 10)))
    scope = "all" if len(ids) == 9 else "_".join(f"{i:02d}" for i in ids)
    if args.mode == "probe":
        rows = [r for r in rows if r["Test"] == "1"]
        scope = "probe"
    else:
        keep = {"all"} | {f"sub-{i:02d}" for i in ids}
        rows = [r for r in rows if r["Subject"] in keep]
    root = args.root.resolve()
    meta = root / "_manifest"
    meta.mkdir(parents=True, exist_ok=True)
    print("Target:", root, "scope:", scope)
    prefix = "nod_selected_objects" + ("" if scope == "all" else "_"+scope)
    online = args.mode in ("download","probe") or (args.mode == "plan" and args.exact)
    if online:
        require_requests()
    resolve_sizes(rows, meta, online, args.attempts)
    unknown = [r for r in rows if not r["Bytes"]]
    if unknown:
        if args.mode != "plan":
            sys.exit("Size cache missing. Run plan --exact on this computer before verify.")
        print(f"OFFLINE ESTIMATE: {len(unknown)} ImageNet JPEGs estimated at 28,000 bytes each.")
        for row in unknown:
            row["Bytes"] = 28000
        prefix += "_estimate"
    write_csv(meta/(prefix+".csv"), rows)
    total, todo = plan(root, rows)
    if args.mode == "plan":
        return 0
    if args.mode != "verify":
        import requests
        if shutil.disk_usage(root).free < todo:
            sys.exit("Insufficient disk space. Change --root or free disk space first.")
    rows.sort(key=lambda r: r["Key"])
    report = dict(scope=scope, mode=args.mode, manifest=MANIFEST_SHA256, bytes=total,
                  files=len(rows), ok=0, fetched=0, failed=0, complete=False)
    log = meta/f"{args.mode}_{scope}.json"
    log.write_text(json.dumps(report, indent=2), encoding="utf8")
    failed = []
    BAR = Progress(args.mode.title(), total, len(rows))
    with ThreadPoolExecutor(args.workers) as pool:
        try:
            jobs = {pool.submit(process, root, r, args.mode, args.attempts): r for r in rows}
            for i, job in enumerate(as_completed(jobs), 1):
                r = jobs[job]
                try:
                    report[job.result()] += 1
                    BAR.finish(r["Key"], r["Bytes"])
                except Exception as exc:
                    BAR.finish(r["Key"], r["Bytes"], False)
                    failed.append(dict(Key=r["Key"], Error=str(exc)))
                    report["failed"] += 1
                    if len(failed) <= 10:
                        print("\nFailed:", r["Key"], exc, flush=True)
        except KeyboardInterrupt:
            STOP.set()
            pool.shutdown(wait=False, cancel_futures=True)
            raise
    BAR.close()
    BAR = None
    report["complete"] = not failed
    write_csv(meta/f"{args.mode}_{scope}_errors.csv", failed, ["Key", "Error"])
    log.write_text(json.dumps(report, indent=2), encoding="utf8")
    print("Report:", log)
    if failed:
        print("Review the errors CSV. Rerun download with the same subjects.")
        return 1
    print("PASS:", scope, args.mode)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit("Stopped. Rerun the same command to continue.")
