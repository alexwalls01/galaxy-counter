"""
Download the coadds holding the cross-match's galaxies: HSC PDR3 deep/ultradeep calexps (5 bands)
and Legacy DR10 south brick images (4 bands). Only tiles with at least one galaxy are fetched.

HSC calexps are downloaded only up to the end of the image extension (~64 of ~555 MB), which keeps
the pixels, WCS and FILTER. The HSC login is read from ~/.netrc. Files missing on the server (e.g.
Legacy bricks without i) are recorded. Finished files are skipped on a rerun.

    python -m galaxy_counter.s2z.coadds --metadata metadata.parquet --out-dir coadds [--limit 2] [--dry-run]
"""

from __future__ import annotations

import argparse
import base64
import json
import netrc
import random
import socket
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from http.client import HTTPException
from pathlib import Path

import pandas as pd

from galaxy_counter.s2z import SURVEY_BANDS

HSC_BASE_URL = "https://hsc-release.mtk.nao.ac.jp/archive/filetree/pdr3_dud_rev/deepCoadd-results"
LEGACY_BASE_URL = "https://portal.nersc.gov/cfs/cosmo/data/legacysurvey/dr10/south/coadd"
USER_AGENT = "galaxy-counter-coadds"
FITS_BLOCK = 2880
CARD = 80
CHUNK = 8 << 20


def hsc_patch_of(hsc_object_id: pd.Series) -> pd.DataFrame:
    """tract, patch_x, patch_y per galaxy."""
    ids = hsc_object_id.astype(str).str.extract(r"(\d+)")[0]
    if ids.isna().any():
        raise ValueError(f"{int(ids.isna().sum())} HSC object ids are not integers")
    ids = ids.astype("int64").to_numpy()
    # PDR3 object ids encode the tract and patch
    return pd.DataFrame({"tract": ids >> 42, "patch_x": (ids >> 37) & 31, "patch_y": (ids >> 32) & 31})


def hsc_tile_of(hsc_object_id: pd.Series) -> pd.Series:
    """'<tract>-<x>,<y>' per galaxy, as in the calexp file names."""
    p = hsc_patch_of(hsc_object_id)
    return p["tract"].astype(str) + "-" + p["patch_x"].astype(str) + "," + p["patch_y"].astype(str)


def legacy_brick_of(legacysurvey_object_id: pd.Series) -> pd.Series:
    """Brick name per galaxy."""
    brick = legacysurvey_object_id.astype(str).str.rsplit("-", n=1).str[0]
    bad = ~brick.str.fullmatch(r"\d{4}[pm]\d{3}")
    if bad.any():
        raise ValueError(f"{int(bad.sum())} Legacy object ids don't start with a brick name, e.g. "
                         f"{legacysurvey_object_id[bad].head(3).tolist()}")
    return brick


def hsc_patches(metadata: pd.DataFrame) -> pd.DataFrame:
    tiles = hsc_patch_of(metadata["hsc_object_id"])
    return tiles.value_counts().rename("n_galaxies").reset_index().sort_values(["tract", "patch_x", "patch_y"])


def legacy_bricks(metadata: pd.DataFrame) -> pd.DataFrame:
    brick = legacy_brick_of(metadata["legacysurvey_object_id"])
    return brick.value_counts().rename_axis("brickname").rename("n_galaxies").reset_index().sort_values("brickname")


@dataclass
class File:
    survey: str
    band: str
    tile: str
    n_galaxies: int
    url: str
    path: str
    status: str = "pending"  # downloaded, skipped, missing or failed
    bytes: int = 0
    error: str = ""


def file_list(metadata: pd.DataFrame, out_dir: Path, surveys, hsc_base_url=HSC_BASE_URL,
              legacy_base_url=LEGACY_BASE_URL, limit: int | None = None) -> list[File]:
    files = []
    if "hsc" in surveys:
        patches = hsc_patches(metadata)
        if limit:
            patches = patches.head(limit)
        for band in SURVEY_BANDS["hsc"]:
            b = band.upper()
            for t in patches.itertuples():
                tile = f"{t.tract}-{t.patch_x},{t.patch_y}"
                name = f"calexp-HSC-{b}-{tile}.fits"
                files.append(File("hsc", band, tile, int(t.n_galaxies),
                                  f"{hsc_base_url}/HSC-{b}/{t.tract}/{t.patch_x},{t.patch_y}/{name}",
                                  str(out_dir / "hsc" / band / name)))
    if "legacy" in surveys:
        bricks = legacy_bricks(metadata)
        if limit:
            bricks = bricks.head(limit)
        for band in SURVEY_BANDS["legacy"]:
            for t in bricks.itertuples():
                name = f"legacysurvey-{t.brickname}-image-{band}.fits.fz"
                files.append(File("legacy", band, t.brickname, int(t.n_galaxies),
                                  f"{legacy_base_url}/{t.brickname[:3]}/{t.brickname}/{name}",
                                  str(out_dir / "legacy" / band / name)))
    return files


class NeedMoreBytes(Exception):
    pass


def _header(buf: bytes, pos: int) -> tuple[dict, int]:
    """(keywords, data offset) of the header starting at pos."""
    cards = {}
    p = pos
    while True:
        if p + CARD > len(buf):
            raise NeedMoreBytes
        card = buf[p:p + CARD].decode("ascii", errors="replace")
        p += CARD
        key = card[:8].strip()
        if key == "END":
            break
        if card[8:10] == "= " and key not in cards:
            value = card[10:].split("/", 1)[0].strip().strip("'").strip()
            cards[key] = value
    end = pos + -(-(p - pos) // FITS_BLOCK) * FITS_BLOCK
    if end > len(buf):
        raise NeedMoreBytes
    return cards, end


def _data_bytes(cards: dict) -> int:
    """Size of an HDU's data, padded to whole FITS blocks."""
    naxis = int(cards.get("NAXIS", 0))
    if naxis == 0:
        return 0
    n = 1
    for i in range(1, naxis + 1):
        n *= int(cards[f"NAXIS{i}"])
    size = abs(int(cards["BITPIX"])) // 8 * int(cards.get("GCOUNT", 1)) * (int(cards.get("PCOUNT", 0)) + n)
    return -(-size // FITS_BLOCK) * FITS_BLOCK


def image_extension_end(read_prefix) -> int:
    """Byte offset where the first extension ends; read_prefix(n) returns the file's first n bytes."""
    n = 16 * FITS_BLOCK
    while True:
        buf = read_prefix(n)
        try:
            primary, pos = _header(buf, 0)
            pos += _data_bytes(primary)
            ext, data = _header(buf, pos)
        except NeedMoreBytes:
            if len(buf) < n:
                raise ValueError("the file ends inside a FITS header")
            n *= 4
            continue
        image = ext.get("XTENSION") == "IMAGE" or (ext.get("XTENSION") == "BINTABLE" and ext.get("ZIMAGE") == "T")
        if not image:
            raise ValueError(f"the first extension is not an image (XTENSION={ext.get('XTENSION')!r})")
        return data + _data_bytes(ext)


def check_fits(path: Path, survey: str, band: str) -> None:
    """Raise unless the file has an image extension in the expected band."""
    from astropy.io import fits
    with fits.open(path) as h:
        if len(h) < 2:
            raise ValueError(f"{len(h)} HDU(s), expected an image extension")
        hdr = h[1].header
        shape = (hdr.get("ZNAXIS2", hdr.get("NAXIS2")), hdr.get("ZNAXIS1", hdr.get("NAXIS1")))
        if not all(shape):
            raise ValueError("the first extension has no image size")
        if survey == "hsc":
            filt = str(h[0].header.get("FILTER", "")).strip().lower()
            if filt and filt[0] != band:
                raise ValueError(f"FILTER is {filt!r}, expected band {band}")


class AuthError(Exception):
    pass


class Missing(Exception):
    pass


RETRYABLE = (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError, HTTPException)


class Downloader:
    def __init__(self, hsc_auth: str | None, timeout: float, retries: int):
        self.hsc_auth = hsc_auth
        self.timeout = timeout
        self.retries = retries
        self.stop = threading.Event()

    def _open(self, f: File, start: int | None = None, end: int | None = None):
        headers = {"User-Agent": USER_AGENT}
        if f.survey == "hsc" and self.hsc_auth:
            headers["Authorization"] = self.hsc_auth
        if end is not None:
            headers["Range"] = f"bytes={start or 0}-{end - 1}"
        try:
            return urllib.request.urlopen(urllib.request.Request(f.url, headers=headers), timeout=self.timeout)
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                raise AuthError(f"HTTP {e.code} from {urllib.parse.urlsplit(f.url).netloc}") from None
            if e.code == 404:
                raise Missing("HTTP 404") from None
            if e.code == 429 or e.code >= 500:
                raise ConnectionError(f"HTTP {e.code}") from None
            raise

    def _prefix(self, f: File, n: int) -> bytes:
        with self._open(f, 0, n) as r:
            return r.read(n)  # in case the server ignores Range

    def _stream(self, f: File, part: Path, n: int | None) -> int:
        """Write the first n bytes (all if None) of f.url to part."""
        with self._open(f, 0 if n else None, n) as r, open(part, "wb") as out:
            expected = n
            if n is None and r.headers.get("Content-Length"):
                expected = int(r.headers["Content-Length"])
            written = 0
            while n is None or written < n:
                chunk = r.read(CHUNK if n is None else min(CHUNK, n - written))
                if not chunk:
                    break
                out.write(chunk)
                written += len(chunk)
        if expected is not None and written != expected:
            raise ConnectionError(f"got {written} of {expected} bytes")
        return written

    def fetch(self, f: File) -> File:
        path = Path(f.path)
        if path.exists():
            f.status, f.bytes = "skipped", path.stat().st_size
            return f
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        for attempt in range(self.retries + 1):
            if self.stop.is_set():
                f.status, f.error = "failed", "stopped (another download hit an error that stops the run)"
                return f
            try:
                n = image_extension_end(lambda k: self._prefix(f, k)) if f.survey == "hsc" else None
                f.bytes = self._stream(f, part, n)
                check_fits(part, f.survey, f.band)
                part.rename(path)
                f.status, f.error = "downloaded", ""
                return f
            except Missing as e:
                f.status, f.error = "missing", str(e)
                return f
            except AuthError as e:
                self.stop.set()
                f.status, f.error = "failed", f"{e} (check the ~/.netrc login for this host)"
                return f
            except RETRYABLE + (ValueError, OSError) as e:
                f.status, f.error = "failed", f"{type(e).__name__}: {e}"
                if attempt < self.retries:
                    time.sleep(min(300, 10 * 2 ** attempt) * (0.5 + random.random()))
            finally:
                if part.exists() and f.status != "downloaded":
                    part.unlink()
        return f


def hsc_authorization(netrc_path: str | None, url: str = HSC_BASE_URL) -> str:
    """Basic auth header for the HSC archive from ~/.netrc."""
    host = urllib.parse.urlsplit(url).hostname
    path = Path(netrc_path or Path.home() / ".netrc")
    if path.exists() and path.stat().st_mode & 0o077:
        sys.exit(f"ERROR: {path} can be read by other users; chmod 600 it")
    try:
        entry = netrc.netrc(netrc_path).authenticators(host)
    except FileNotFoundError:
        sys.exit(f"ERROR: no {netrc_path or '~/.netrc'}; add a line 'machine {host} login <user> password <password>'")
    except netrc.NetrcParseError as e:
        sys.exit(f"ERROR: can't use {netrc_path or '~/.netrc'}: {e.msg} (chmod 600 it)")
    if not entry or not entry[0] or not entry[2]:
        sys.exit(f"ERROR: {netrc_path or '~/.netrc'} has no login for {host}")
    token = base64.b64encode(f"{entry[0]}:{entry[2]}".encode()).decode()
    return f"Basic {token}"


def gb(n: int) -> str:
    return f"{n / 1e9:.1f} GB"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--metadata", required=True, help="parquet with hsc_object_id and legacysurvey_object_id")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--surveys", nargs="+", default=["hsc", "legacy"], choices=["hsc", "legacy"])
    p.add_argument("--workers", type=int, default=8, help="parallel downloads")
    p.add_argument("--limit", type=int, default=None, help="only the first N tiles per survey (a test run)")
    p.add_argument("--retries", type=int, default=5)
    p.add_argument("--timeout", type=float, default=300, help="seconds without data before a retry")
    p.add_argument("--netrc", default=None, help="netrc file with the HSC login (default ~/.netrc)")
    p.add_argument("--hsc-base-url", default=HSC_BASE_URL)
    p.add_argument("--legacy-base-url", default=LEGACY_BASE_URL)
    p.add_argument("--dry-run", action="store_true", help="list the files and exit")
    args = p.parse_args(argv)

    out_dir = Path(args.out_dir)
    meta = pd.read_parquet(args.metadata, columns=["hsc_object_id", "legacysurvey_object_id"])
    files = file_list(meta, out_dir, args.surveys, args.hsc_base_url, args.legacy_base_url, args.limit)
    tiles = Counter((f.survey, f.tile) for f in files)
    print(f"{len(meta)} galaxies -> " + ", ".join(
        f"{s}: {len({t for (sv, t) in tiles if sv == s})} tiles, {sum(f.survey == s for f in files)} files"
        for s in args.surveys), flush=True)
    if args.dry_run:
        for s in args.surveys:
            for f in [f for f in files if f.survey == s][:3]:
                print(f"  {f.url}\n    -> {f.path}")
        return

    hsc_auth = hsc_authorization(args.netrc, args.hsc_base_url) if "hsc" in args.surveys else None
    dl = Downloader(hsc_auth, args.timeout, args.retries)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0, last, done, total_bytes = time.time(), 0.0, Counter(), 0
    with ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(dl.fetch, f) for f in files]
        for i, fut in enumerate(as_completed(futures), 1):
            f = fut.result()
            done[(f.survey, f.status)] += 1
            if f.status == "downloaded":
                total_bytes += f.bytes
            if f.status in ("failed", "missing"):
                print(f"  {f.status}: {f.url} ({f.error})", flush=True)
            if time.time() - last > 60 or i == len(files):
                last = time.time()
                rate = total_bytes / max(1.0, last - t0)
                print(f"[{time.strftime('%H:%M:%S')}] {i}/{len(files)} files: "
                      + ", ".join(f"{s} {st} {n}" for (s, st), n in sorted(done.items()))
                      + f" | {gb(total_bytes)} at {rate / 1e6:.1f} MB/s", flush=True)

    pd.DataFrame([asdict(f) for f in files]).to_csv(out_dir / "files.csv", index=False)
    summary = {
        "metadata": str(args.metadata),
        "galaxies": int(len(meta)),
        "surveys": {s: {st: n for (sv, st), n in done.items() if sv == s} for s in args.surveys},
        "bytes_downloaded": total_bytes,
        "missing": [{"survey": f.survey, "band": f.band, "tile": f.tile, "n_galaxies": f.n_galaxies}
                    for f in files if f.status == "missing"],
        "failed": [{"url": f.url, "error": f.error} for f in files if f.status == "failed"],
        "hsc_partial": "HSC files hold the calexp's primary header and image extension only",
    }
    failed = bool(summary["failed"])
    name = "FAILED_download_summary.json" if failed else "download_summary.json"
    for stale in ("download_summary.json", "FAILED_download_summary.json"):
        if stale != name and (out_dir / stale).exists():
            (out_dir / stale).unlink()
    (out_dir / name).write_text(json.dumps(summary, indent=2) + "\n")
    if summary["missing"]:
        per_band = Counter()
        for m in summary["missing"]:
            per_band[(m["survey"], m["band"])] += m["n_galaxies"]
        print(f"{len(summary['missing'])} files don't exist on the server; galaxies without that band: "
              + ", ".join(f"{s} {b} {n}" for (s, b), n in sorted(per_band.items())) + f" (see {name})")
    print(f"Wrote {out_dir / 'files.csv'} and {out_dir / name}")
    if dl.stop.is_set():
        sys.exit("ERROR: the HSC archive refused the login (HTTP 401/403). Check the "
                 "hsc-release.mtk.nao.ac.jp line in ~/.netrc, then rerun (finished files are kept)")
    if failed:
        sys.exit(f"ERROR: {len(summary['failed'])} downloads failed; rerun to retry them (finished files are kept)")


if __name__ == "__main__":
    main()
