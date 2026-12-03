"""Orthographic flat-shaded renders of model.sdf's meshes (base_link frame) to check scale and orientation."""
import math, os, re, struct, sys, zlib
import xml.etree.ElementTree as ET

MODEL, OUT = sys.argv[1], sys.argv[2]
root = ET.parse(os.path.join(MODEL, 'model.sdf')).getroot()
nested = root.find('model/model')


def load_stl(path):
    data = open(path, 'rb').read()
    n = struct.unpack_from('<I', data, 80)[0]
    return [struct.unpack_from('<12f', data, 84 + 50 * t)[3:] for t in range(n)]


def pose_of(el):
    p = el.find('pose')
    return [float(v) for v in p.text.split()] if p is not None and p.text and '<' not in p.text else [0] * 6


def rot(rpy):
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]]


def apply(pose, v):
    R = rot(pose[3:])
    return tuple(sum(R[i][k] * v[k] for k in range(3)) + pose[i] for i in range(3))


tris = []  # (v0, v1, v2, color)
for link in nested.findall('link'):
    lp = pose_of(link)
    for vis in link.findall('visual'):
        uri = vis.find('geometry/mesh/uri')
        if uri is None:
            continue
        path = uri.text.replace('model://supernova/', MODEL + '/')
        if 'd435' in path:
            continue
        vp = pose_of(vis)
        col = [float(x) for x in vis.find('material/diffuse').text.split()[:3]]
        col = [min(1, c * 1.6 + 0.12) for c in col]
        for t in load_stl(path):
            tris.append(tuple(apply(lp, apply(vp, t[3 * k:3 * k + 3])) for k in range(3)) + (col,))
# camera/collision boxes as wireframe-ish markers: add d435 include box
inc = [i for i in nested.findall('include') if i.findtext('name') == 'd435'][0]
print('triangles', len(tris))

lo = [min(v[i] for t in tris for v in t[:3]) for i in range(3)]
hi = [max(v[i] for t in tris for v in t[:3]) for i in range(3)]
print('render bbox (m):', [round(x, 3) for x in lo], [round(x, 3) for x in hi], 'size', [round(hi[i] - lo[i], 3) for i in range(3)])

S = 1100  # px per metre
VIEWS = [('top (looking down -Z): +X up, +Y left', (0, 1), 2, (1, -1)), ('side (from -Y): +X right, +Z up', (0, 2), 1, (1, 1)),
         ('front (from +X): +Y right?', (1, 2), 0, (-1, 1))]


def render(axes, depth_axis, sign):
    a, b = axes
    W = int((hi[a] - lo[a]) * S) + 40; H = int((hi[b] - lo[b]) * S) + 40
    img = [[(255, 255, 255)] * W for _ in range(H)]
    zb = [[-1e9] * W for _ in range(H)]
    light = [0.3, 0.4, 0.85]
    for t in tris:
        v = t[:3]
        u = [v[1][i] - v[0][i] for i in range(3)]; w = [v[2][i] - v[0][i] for i in range(3)]
        n = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]]
        ln = math.sqrt(sum(x * x for x in n)) or 1
        shade = 0.35 + 0.65 * abs(sum(n[i] / ln * light[i] for i in range(3)))
        col = tuple(int(255 * c * shade) for c in t[3])
        P = []
        for p in v:
            x = (p[a] - lo[a]) * S + 20
            y = (hi[b] - p[b]) * S + 20
            if sign[0] < 0:
                x = W - x
            P.append((x, y, p[depth_axis] * (1 if depth_axis != 0 else 1)))
        minx = max(int(min(p[0] for p in P)), 0); maxx = min(int(max(p[0] for p in P)) + 1, W - 1)
        miny = max(int(min(p[1] for p in P)), 0); maxy = min(int(max(p[1] for p in P)) + 1, H - 1)
        (x0, y0, z0), (x1, y1, z1), (x2, y2, z2) = P
        den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(den) < 1e-9:
            continue
        for yy in range(miny, maxy + 1):
            for xx in range(minx, maxx + 1):
                l0 = ((y1 - y2) * (xx - x2) + (x2 - x1) * (yy - y2)) / den
                l1 = ((y2 - y0) * (xx - x2) + (x0 - x2) * (yy - y2)) / den
                l2 = 1 - l0 - l1
                if l0 < -0.01 or l1 < -0.01 or l2 < -0.01:
                    continue
                z = l0 * z0 + l1 * z1 + l2 * z2
                if z > zb[yy][xx]:
                    zb[yy][xx] = z; img[yy][xx] = col
    # 10 cm grid ticks on the border and the origin cross
    ox = int((0 - lo[a]) * S + 20); oy = int((hi[b] - 0) * S + 20)
    if sign[0] < 0:
        ox = W - ox
    for k in range(-15, 16):
        for yy in range(max(oy - 4, 0), min(oy + 5, H)):
            xx = ox + int(k * 0.1 * S)
            if 0 <= xx < W:
                img[yy][xx] = (255, 0, 0)
        for xx in range(max(ox - 4, 0), min(ox + 5, W)):
            yy = oy + int(k * 0.1 * S)
            if 0 <= yy < H:
                img[yy][xx] = (255, 0, 0)
    return img


def png(path, rows):
    H, W = len(rows), len(rows[0])
    raw = b''.join(b'\x00' + bytes(c for px in r for c in px) for r in rows)
    chunk = lambda t, d: struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d) & 0xffffffff)
    open(path, 'wb').write(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', W, H, 8, 2, 0, 0, 0)) +
                           chunk(b'IDAT', zlib.compress(raw, 6)) + chunk(b'IEND', b''))


imgs = [render(*v[1:]) for v in VIEWS]
# stack vertically with gaps
W = max(len(i[0]) for i in imgs)
rows = []
for im in imgs:
    for r in im:
        rows.append(r + [(255, 255, 255)] * (W - len(r)))
    rows.extend([[(200, 200, 200)] * W for _ in range(6)])
png(OUT, rows)
print('wrote', OUT)
