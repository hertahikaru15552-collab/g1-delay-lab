"""Download the pinned release in verified, resumable byte ranges."""
import concurrent.futures as cf
import hashlib
import os
import tarfile
import time
import urllib.request as req
from pathlib import Path

ROOT = Path(__file__).resolve().parent
URL = "https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real/releases/download/v1.1/e24_0355000_lean35kfs.tar.gz"
SIZE = 276493506
DIGEST = "16a85ae9df669e2516c721050d2fa5fe2fa67627ac5b2edc76a3271732afaf9d"
PART = 2**20
CACHE = ROOT / ".cache"
ARCHIVE = CACHE / "v1.1.tar.gz"

def get_part(i, signed_url):
    start = i * PART
    end = min(start + PART, SIZE) - 1
    out = CACHE / f"{i:04}.part"
    if out.exists() and out.stat().st_size == end - start + 1:
        return out
    for attempt in range(5):
        try:
            request = req.Request(signed_url, headers={"Range": f"bytes={start}-{end}"})
            with req.urlopen(request, timeout=100) as response:
                assert response.status == 206 and response.headers["Content-Range"].startswith(f"bytes {start}-{end}/")
                payload = response.read()
            assert len(payload) == end - start + 1
            tmp = out.with_suffix(".tmp")
            tmp.write_bytes(payload)
            os.replace(tmp, out)
            return out
        except Exception:
            if attempt == 4:
                raise
            time.sleep(attempt + 1)

def main():
    CACHE.mkdir(exist_ok=True)
    if not ARCHIVE.exists():
        api = "https://api.github.com/repos/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real/releases/assets/681071515"
        with req.urlopen(req.Request(api, headers={"Accept":"application/octet-stream","Range":"bytes=0-0"})) as res:
            signed_url = res.url
        with cf.ThreadPoolExecutor(max_workers=12) as pool, ARCHIVE.with_suffix(".tmp").open("wb") as joined:
            for i, part in enumerate(pool.map(lambda i: get_part(i, signed_url), range((SIZE + PART - 1)//PART))):
                joined.write(part.read_bytes())
                if i % 32 == 0:
                    print("verified byte range", i, flush=True)
        ARCHIVE.with_suffix(".tmp").replace(ARCHIVE)
    with ARCHIVE.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == DIGEST
    with tarfile.open(ARCHIVE) as tar:
        tar.extractall(ROOT / "upstream", filter="data")
    for part in CACHE.glob("*.part"):
        part.unlink()

if __name__ == "__main__":
    main()

