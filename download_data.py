"""Download Elliptic, and print where DGraph-Fin and IEEE-CIS must be placed.

Elliptic classes and the edge list are ordinary files in
https://github.com/shaoyuhsuvictor/elliptic-data-set
(203,769 transactions, 234,355 edges).

The feature matrix in that repository is a Git LFS pointer whose object was
never uploaded. The same transactions are in Elliptic++ with a header. This
script downloads that file. The loader keeps the time step, the 93 local
features and the 72 aggregate features, which are the original 166-column
Elliptic block, and drops the extra raw Bitcoin columns Elliptic++ added.

Export http_proxy and https_proxy if the login node cannot connect directly.
The feature file is about 663 MiB. The script resumes and refreshes the
signed LFS URL until the file is complete.
"""

import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.abspath(__file__))
ELLIPTIC_DIR = os.path.join(ROOT, "data", "elliptic")
FEATURE_OID = "2db326ec8ddb68f1d810c1834e1ff62e0a8300378f0984a1e3b2ca82a439821b"
FEATURE_SIZE = 694789588
LFS_ENDPOINT = "https://github.com/git-disl/EllipticPlusPlus.git/info/lfs/objects/batch"
CLASSES_TARBALL = "https://codeload.github.com/shaoyuhsuvictor/elliptic-data-set/tar.gz/refs/heads/main"


def proxy_opener():
    proxies = {}
    for key in ("http", "https"):
        value = os.environ.get(key + "_proxy") or os.environ.get(key.upper() + "_PROXY")
        if value:
            proxies[key] = value
    if not proxies:
        return urllib.request.build_opener()
    return urllib.request.build_opener(urllib.request.ProxyHandler(proxies))


def feature_url():
    body = json.dumps({
        "operation": "download",
        "transfers": ["basic"],
        "objects": [{"oid": FEATURE_OID, "size": FEATURE_SIZE}],
    }).encode()
    req = urllib.request.Request(
        LFS_ENDPOINT,
        data=body,
        headers={
            "Accept": "application/vnd.git-lfs+json",
            "Content-Type": "application/vnd.git-lfs+json",
            "User-Agent": "git-lfs/3.4.0",
        },
    )
    with proxy_opener().open(req, timeout=60) as response:
        payload = json.load(response)
    return payload["objects"][0]["actions"]["download"]["href"]


def ensure_classes_and_edges():
    os.makedirs(ELLIPTIC_DIR, exist_ok=True)
    needed = {
        "elliptic-data-set-main/data/raw/elliptic_txs_classes.csv": "elliptic_txs_classes.csv",
        "elliptic-data-set-main/data/raw/elliptic_txs_edgelist.csv": "elliptic_txs_edgelist.csv",
    }
    if all(os.path.exists(os.path.join(ELLIPTIC_DIR, name)) and os.path.getsize(os.path.join(ELLIPTIC_DIR, name)) > 1000 for name in needed.values()):
        return
    archive = os.path.join(ELLIPTIC_DIR, "classes_repo.tar.gz")
    print("downloading class and edge list")
    subprocess.check_call(["curl", "-L", "--fail", "--retry", "3", "-o", archive, CLASSES_TARBALL])
    with tarfile.open(archive) as tar:
        for member, dest_name in needed.items():
            extracted = tar.extractfile(member)
            with open(os.path.join(ELLIPTIC_DIR, dest_name), "wb") as handle:
                handle.write(extracted.read())
    os.remove(archive)


def _fetch_range(url, start, end, dest):
    expected = end - start + 1
    cmd = [
        "curl", "-sS", "-L", "--fail", "--retry", "2",
        "-r", f"{start}-{end}", "-o", dest, url,
    ]
    code = subprocess.call(cmd)
    return code == 0 and os.path.exists(dest) and os.path.getsize(dest) == expected


def download_features(workers=6, chunk=8 * 1024 * 1024):
    """Parallel ranged download. The signed LFS URL expires, so it is refreshed."""
    dest = os.path.join(ELLIPTIC_DIR, "elliptic_txs_features.csv")
    part_dir = dest + ".parts"
    os.makedirs(part_dir, exist_ok=True)
    if os.path.exists(dest) and os.path.getsize(dest) == FEATURE_SIZE:
        with open(dest) as handle:
            if handle.readline().startswith("txId"):
                print("features already complete")
                return
    ranges = []
    start = 0
    while start < FEATURE_SIZE:
        end = min(start + chunk, FEATURE_SIZE) - 1
        ranges.append((start, end))
        start = end + 1
    state = {"url": feature_url(), "fetched": time.time()}

    def url_now(force=False):
        if force or time.time() - state["fetched"] > 2400:
            state["url"] = feature_url()
            state["fetched"] = time.time()
            print("refreshed download URL", flush=True)
        return state["url"]

    def one(index, start, end):
        part = os.path.join(part_dir, f"{index:05d}.bin")
        expected = end - start + 1
        if os.path.exists(part) and os.path.getsize(part) == expected:
            return index
        for attempt in range(8):
            tmp = part + ".tmp"
            if _fetch_range(url_now(force=attempt > 0), start, end, tmp):
                os.replace(tmp, part)
                done = sum(
                    1 for i in range(len(ranges))
                    if os.path.exists(os.path.join(part_dir, f"{i:05d}.bin"))
                    and os.path.getsize(os.path.join(part_dir, f"{i:05d}.bin")) > 0
                )
                if done % 10 == 0 or done == len(ranges):
                    print(f"chunks {done}/{len(ranges)}", flush=True)
                return index
            print(f"chunk {index} attempt {attempt + 1} failed", flush=True)
            time.sleep(2)
        raise RuntimeError(f"chunk {index} failed")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(one, i, a, b) for i, (a, b) in enumerate(ranges)]
        for future in as_completed(futures):
            future.result()
    print("joining chunks", flush=True)
    with open(dest, "wb") as out:
        for i in range(len(ranges)):
            part = os.path.join(part_dir, f"{i:05d}.bin")
            with open(part, "rb") as handle:
                shutil.copyfileobj(handle, out, length=1024 * 1024)
    shutil.rmtree(part_dir)
    print("features complete", os.path.getsize(dest), flush=True)


def main():
    ensure_classes_and_edges()
    download_features()
    print("DGraph-Fin: put dgraphfin.npz in data/dgraph/ (from https://dgraph.xinye.com).")
    print("IEEE-CIS: put train_transaction.csv in data/ieee/ (Kaggle, needs your own account).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
