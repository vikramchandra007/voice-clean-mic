"""Extract every complete file from a truncated .zip by walking its local file headers
(the central directory at the end is missing). Incomplete last entry is skipped.
Usage: python -I salvage_zip.py <zip> <out_dir> [suffix]"""
import os
import struct
import sys
import zlib

zpath, out = sys.argv[1], sys.argv[2]
suffix = sys.argv[3] if len(sys.argv) > 3 else ".wav"
os.makedirs(out, exist_ok=True)
data = open(zpath, "rb").read()
pos, ok, skipped = 0, 0, 0
while True:
    pos = data.find(b"PK\x03\x04", pos)
    if pos < 0 or pos + 30 > len(data):
        break
    (_, _, flags, method, _, _, crc, csize, usize, nlen, xlen) = struct.unpack("<IHHHHHIIIHH", data[pos: pos + 30])
    name = data[pos + 30: pos + 30 + nlen].decode("utf-8", "replace")
    start = pos + 30 + nlen + xlen
    if flags & 8 and csize == 0:  # sizes in a trailing data descriptor: stream-decompress to find the end
        if method != 8:
            break
        d = zlib.decompressobj(-15)
        parts, p, CH = [], start, 1 << 20
        try:
            while not d.eof and p < len(data):
                parts.append(d.decompress(data[p: p + CH]))
                p += CH
        except zlib.error:
            break
        if not d.eof:
            break  # truncated entry
        body = b"".join(parts)
        csize = (p - start) - len(d.unused_data)
        if crc == 0 and start + csize + 16 <= len(data):  # descriptor: [sig] crc csize usize
            dd = data[start + csize: start + csize + 16]
            crc = struct.unpack("<I", dd[4:8] if dd[:4] == b"PK\x07\x08" else dd[0:4])[0]
    else:
        if start + csize > len(data):
            break  # truncated entry
        raw = data[start: start + csize]
        body = raw if method == 0 else zlib.decompress(raw, -15) if method == 8 else None
    if body is not None and name.endswith(suffix) and zlib.crc32(body) & 0xFFFFFFFF == (crc or zlib.crc32(body) & 0xFFFFFFFF):
        with open(os.path.join(out, os.path.basename(name)), "wb") as f:
            f.write(body)
        ok += 1
    else:
        skipped += 1
    pos = start + csize
print(f"extracted {ok} complete files, skipped {skipped}")
