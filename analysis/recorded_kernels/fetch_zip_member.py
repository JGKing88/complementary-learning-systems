"""Download one member of a remote zip with HTTP range requests and inflate it.

Usage:
    python -I fetch_zip_member.py URL LISTING_TSV MEMBER_SUBSTRING OUT_FILE

LISTING_TSV comes from `zip_remote.py list`. The script asks the server for the
member's local header, then streams the compressed bytes through zlib, so the
compressed copy never touches the disk.
"""
import struct
import subprocess
import sys
import zlib

CURL = ["curl", "-sL", "--fail", "--retry", "3", "-m", "7200"]


def main():
    url, listing, key, out = sys.argv[1:5]
    rows = [ln.rstrip("\n").split("\t") for ln in open(listing)]
    hits = [r for r in rows if key in r[4] and int(r[1]) > 0]
    if len(hits) != 1:
        raise SystemExit(f"{len(hits)} members match {key!r}")
    offset, csize, usize, method = (int(x) for x in hits[0][:4])
    head = subprocess.run(CURL + ["-r", f"{offset}-{offset + 29}", url],
                          capture_output=True, check=True).stdout
    if head[:4] != b"PK\x03\x04":
        raise SystemExit("local header not found")
    nlen, elen = struct.unpack("<HH", head[26:30])
    start = offset + 30 + nlen + elen
    proc = subprocess.Popen(CURL + ["-r", f"{start}-{start + csize - 1}", url],
                            stdout=subprocess.PIPE)
    inflater = zlib.decompressobj(-15) if method == 8 else None
    written = 0
    with open(out, "wb") as fh:
        while True:
            chunk = proc.stdout.read(1 << 22)
            if not chunk:
                break
            data = inflater.decompress(chunk) if inflater else chunk
            fh.write(data)
            written += len(data)
        if inflater:
            data = inflater.flush()
            fh.write(data)
            written += len(data)
    if proc.wait() != 0:
        raise SystemExit(f"curl exited with {proc.returncode}")
    if written != usize:
        raise SystemExit(f"wrote {written} bytes, expected {usize}")
    print(f"{out}: {written} bytes from {csize} compressed")


if __name__ == "__main__":
    main()
