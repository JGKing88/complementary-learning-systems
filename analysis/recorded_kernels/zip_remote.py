"""Read the central directory of a large remote zip from its saved tail.

Usage:
    python -I zip_remote.py list TAIL_FILE TOTAL_SIZE
    python -I zip_remote.py local HEADER_FILE

`list` prints one line per member: local-header offset, compressed size,
uncompressed size, compression method, name.
`local` prints the length of a member's local header (30 + name + extra),
given a file holding the first bytes of that header.
"""
import struct
import sys


def parse_central_directory(tail: bytes, total_size: int):
    tail_start = total_size - len(tail)
    eocd = tail.rfind(b"PK\x05\x06")
    if eocd < 0:
        raise SystemExit("no end-of-central-directory record in tail")
    (_, _, _, _, n_entries, cd_size, cd_offset, _) = struct.unpack(
        "<IHHHHIIH", tail[eocd:eocd + 22])
    loc = tail.rfind(b"PK\x06\x07", 0, eocd)
    if loc >= 0:
        _, _, z64_offset, _ = struct.unpack("<IIQI", tail[loc:loc + 20])
        z = z64_offset - tail_start
        if z < 0:
            raise SystemExit("zip64 record lies before the saved tail")
        (_, _, _, _, _, _, _, n_entries, cd_size, cd_offset) = struct.unpack(
            "<IQHHIIQQQQ", tail[z:z + 56])
    start = cd_offset - tail_start
    if start < 0:
        raise SystemExit(f"central directory starts {-start} bytes before the tail")
    entries = []
    p = start
    for _ in range(n_entries):
        if tail[p:p + 4] != b"PK\x01\x02":
            raise SystemExit("bad central directory entry")
        (_, _, _, _, method, _, _, _, csize, usize, nlen, elen, clen, _, _, _,
         offset) = struct.unpack("<IHHHHHHIIIHHHHHII", tail[p:p + 46])
        name = tail[p + 46:p + 46 + nlen].decode("utf-8", "replace")
        extra = tail[p + 46 + nlen:p + 46 + nlen + elen]
        q = 0
        while q + 4 <= len(extra):
            hid, hlen = struct.unpack("<HH", extra[q:q + 4])
            body = extra[q + 4:q + 4 + hlen]
            if hid == 1:
                k = 0
                if usize == 0xFFFFFFFF:
                    usize = struct.unpack("<Q", body[k:k + 8])[0]
                    k += 8
                if csize == 0xFFFFFFFF:
                    csize = struct.unpack("<Q", body[k:k + 8])[0]
                    k += 8
                if offset == 0xFFFFFFFF:
                    offset = struct.unpack("<Q", body[k:k + 8])[0]
            q += 4 + hlen
        entries.append((offset, csize, usize, method, name))
        p += 46 + nlen + elen + clen
    return entries


def main():
    mode = sys.argv[1]
    if mode == "list":
        with open(sys.argv[2], "rb") as fh:
            tail = fh.read()
        for offset, csize, usize, method, name in parse_central_directory(
                tail, int(sys.argv[3])):
            print(f"{offset}\t{csize}\t{usize}\t{method}\t{name}")
    elif mode == "local":
        with open(sys.argv[2], "rb") as fh:
            head = fh.read(30)
        if head[:4] != b"PK\x03\x04":
            raise SystemExit("not a local file header")
        nlen, elen = struct.unpack("<HH", head[26:30])
        print(30 + nlen + elen)


if __name__ == "__main__":
    main()
