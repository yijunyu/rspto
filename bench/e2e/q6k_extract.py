import struct, sys
# Extract one GGUF tensor's first N output rows as raw bytes, so ggml's own
# routines can be run on exactly the bytes a rung consumes (see probe_q6k.c).
# A GGUF tensor's data starts at the aligned end of the header plus its own
# offset; general.alignment defaults to 32 and is read here rather than assumed.
# Extract the raw bytes of the first N output rows of a GGUF tensor.
# Usage: q6k_extract.py <shard> <tensor name> <bytes per output row> <n rows> <out>
def rd(f, fmt):
    n = struct.calcsize(fmt)
    return struct.unpack(fmt, f.read(n))
def rstr(f):
    (n,) = rd(f, '<Q')
    return f.read(n).decode('utf-8', 'replace')
def rval(f, t):
    # returns the value for the kv types we care about (alignment), else None
    if t in (0, 1, 7):   return rd(f, '<B')[0]
    if t in (2, 3):      return rd(f, '<H')[0]
    if t in (4, 5):      return rd(f, '<I')[0]
    if t == 6:           return rd(f, '<f')[0]
    if t in (10, 11):    return rd(f, '<Q')[0]
    if t == 12:          return rd(f, '<d')[0]
    if t == 8:           return rstr(f)
    if t == 9:
        (et,) = rd(f, '<I'); (n,) = rd(f, '<Q')
        return [rval(f, et) for _ in range(n)]
    raise SystemExit('bad kv type %d' % t)
path, want, row_bytes, n_rows, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
with open(path, 'rb') as f:
    f.read(4); (ver,) = rd(f, '<I'); (ntens,) = rd(f, '<Q'); (nkv,) = rd(f, '<Q')
    alignment = 32
    for _ in range(nkv):
        k = rstr(f); (t,) = rd(f, '<I'); v = rval(f, t)
        if k == 'general.alignment':
            alignment = int(v)
    found = None
    for _ in range(ntens):
        name = rstr(f); (nd,) = rd(f, '<I')
        dims = [rd(f, '<Q')[0] for _ in range(nd)]
        (ttype,) = rd(f, '<I'); (off,) = rd(f, '<Q')
        if name == want:
            found = (dims, ttype, off)
    end = f.tell()
data_start = end + (-end) % alignment
if found is None:
    raise SystemExit('tensor %s not in %s' % (want, path))
dims, ttype, off = found
abs_off = data_start + off
with open(path, 'rb') as f:
    f.seek(abs_off)
    blob = f.read(row_bytes * n_rows)
with open(out, 'wb') as g:
    g.write(blob)
print('tensor', want, 'dims', dims, 'type', ttype, 'alignment', alignment)
print('data_start', data_start, 'tensor offset', off, 'abs', abs_off)
print('wrote', len(blob), 'bytes to', out)
