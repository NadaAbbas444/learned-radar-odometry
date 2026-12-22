"""Fetch only the needed parts of ColoRadar sequences, without downloading the whole
multi-GB zips: the zip directory and the chosen members are read with HTTP range requests
from the dataset's public file share.

python scripts/fetch_coloradar.py --out data/coloradar_raw --what imu 12_21_2020_ec_hallways_run4 ...
python scripts/fetch_coloradar.py --out data/coloradar_raw --what imu,radar,groundtruth 2_24_2021_aspen_run0

  imu          imu/*.txt                              about 1 MB per run
  groundtruth  groundtruth/*.txt                      under 1 MB
  radar        cascade/heatmaps (data + timestamps)   1-2.5 GB per run (of a 3-10 GB zip)
"""
import argparse
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

SHARE = ("https://o365coloradoedu-my.sharepoint.com/:f:/g/personal/chhe5305_colorado_edu/"
         "Em9OXSOuarJCnm2Oyfr_6XgBtgLbtFuUOmjKKHSD-h5q_w?e=zHt1st")
SITE = "https://o365coloradoedu-my.sharepoint.com/personal/chhe5305_colorado_edu"
FOLDER = "/personal/chhe5305_colorado_edu/Documents/ColoRadar/kitti"


class HttpFile:
    """Read-only seekable file over HTTP range requests, with a read-ahead buffer."""

    def __init__(self, session: requests.Session, url: str, ahead: int = 1 << 20):
        self.s, self.url, self.pos, self.ahead = session, url, 0, ahead
        self.buf_start, self.buf = 0, b""
        r = self.s.get(url, headers={"Range": "bytes=0-0"}, timeout=60, stream=True)
        r.raise_for_status()
        if r.status_code != 206:
            raise RuntimeError("server ignored the Range header")
        self.size = int(r.headers["Content-Range"].split("/")[1])
        r.close()

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def read(self, n=-1):
        if n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        lo = self.pos - self.buf_start
        if lo < 0 or lo + n > len(self.buf):
            end = min(self.pos + max(n, self.ahead), self.size) - 1
            r = self.s.get(self.url, headers={"Range": f"bytes={self.pos}-{end}"}, timeout=600)
            r.raise_for_status()
            self.buf_start, self.buf, lo = self.pos, r.content, 0
        self.pos += n
        return self.buf[lo:lo + n]


PARTS = {"imu": "/imu/", "groundtruth": "/groundtruth/", "radar": "/cascade/heatmaps/"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--what", default="imu", help="comma-separated: " + ", ".join(sorted(PARTS)))
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("sequences", nargs="+")
    a = ap.parse_args()
    what = a.what.split(",")
    if not set(what) <= set(PARTS):
        ap.error(f"--what must be a comma-separated list of {sorted(PARTS)}")
    s = requests.Session()
    s.headers["User-Agent"] = "Mozilla/5.0"
    s.get(SHARE, timeout=60).raise_for_status()  # anonymous access cookie for the shared folder
    for name in a.sequences:
        url = f"{SITE}/_layouts/15/download.aspx?SourceUrl={FOLDER}/{name}.zip"
        local = threading.local()

        def archive():  # one connection and zip reader per thread
            if not hasattr(local, "zf"):
                local.zf = zipfile.ZipFile(HttpFile(s, url))
            return local.zf

        zf = archive()
        members = [m for m in zf.infolist()
                   if not m.is_dir() and any(PARTS[w] in m.filename for w in what)]
        if not members:
            raise RuntimeError(f"{name}: nothing matching {what} in the zip")

        def get(m):
            dst = Path(a.out) / m.filename
            if not (dst.exists() and dst.stat().st_size == m.file_size):
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_name(dst.name + ".part")
                tmp.write_bytes(archive().read(m.filename))
                tmp.replace(dst)
            return m.file_size

        total = 0
        with ThreadPoolExecutor(a.threads) as pool:
            for i, size in enumerate(pool.map(get, members)):
                total += size
                if (i + 1) % 100 == 0 or i + 1 == len(members):
                    print(f"{name}: {i + 1}/{len(members)} files, {total / 1e6:.0f} MB", flush=True)


if __name__ == "__main__":
    main()
