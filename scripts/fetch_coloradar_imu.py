"""Fetch only the IMU files of ColoRadar sequences (a few MB) without downloading the
multi-GB sequence zips: the zip directory and the two IMU members are read with HTTP
range requests from the dataset's public file share.

python scripts/fetch_coloradar_imu.py --out data/coloradar_raw 12_21_2020_ec_hallways_run4 ...

Writes <out>/<seq>/imu/imu_data.txt and <out>/<seq>/imu/timestamps.txt.
"""
import argparse
import zipfile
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("sequences", nargs="+")
    a = ap.parse_args()
    s = requests.Session()
    s.headers["User-Agent"] = "Mozilla/5.0"
    s.get(SHARE, timeout=60).raise_for_status()  # anonymous access cookie for the shared folder
    for name in a.sequences:
        url = f"{SITE}/_layouts/15/download.aspx?SourceUrl={FOLDER}/{name}.zip"
        zf = zipfile.ZipFile(HttpFile(s, url))
        members = [m for m in zf.namelist() if "/imu/" in m and m.endswith(".txt")]
        if not members:
            raise RuntimeError(f"{name}: no imu/*.txt in the zip")
        for m in members:
            dst = Path(a.out) / name / "imu" / Path(m).name
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(zf.read(m))
            print(f"{name}: {m} -> {dst} ({dst.stat().st_size / 1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
