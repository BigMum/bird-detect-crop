import concurrent.futures
import os
import sys
import time

import requests

URL = sys.argv[1]
DEST = sys.argv[2]
WORKERS = 8
CHUNK = 4 * 1024 * 1024

s = requests.Session()
head = s.head(URL, allow_redirects=True, timeout=30)
total = int(head.headers["Content-Length"])
print("total", total, flush=True)
part = DEST + ".part"
if not os.path.exists(part) or os.path.getsize(part) != total:
    with open(part, "wb") as f:
        f.truncate(total)

ranges = [(a, min(a + CHUNK - 1, total - 1)) for a in range(0, total, CHUNK)]
print("chunks", len(ranges), flush=True)


def fetch(rng):
    a, b = rng
    for attempt in range(6):
        try:
            r = requests.get(URL, headers={"Range": f"bytes={a}-{b}"}, timeout=90, stream=True)
            r.raise_for_status()
            data = r.content
            if len(data) != b - a + 1:
                raise RuntimeError(f"short {len(data)}")
            with open(part, "r+b") as f:
                f.seek(a)
                f.write(data)
            return True
        except Exception as e:  # noqa: BLE001
            print("retry", rng, repr(e), flush=True)
            time.sleep(2)
    return False


t0 = time.time()
done = 0
with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as ex:
    for ok in ex.map(fetch, ranges):
        done += 1
        if done % 3 == 0:
            print(f"{done}/{len(ranges)} {time.time() - t0:.1f}s", flush=True)
        if not ok:
            raise SystemExit("failed")
os.replace(part, DEST)
print("done", os.path.getsize(DEST), f"{time.time() - t0:.1f}s")
