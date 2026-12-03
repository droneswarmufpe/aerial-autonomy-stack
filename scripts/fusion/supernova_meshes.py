"""Convert the Fusion dump (cm, Fusion frame: X forward, Y up, Z right) into Gazebo meshes (m, base_link frame:
X forward, Y left, Z up) and compute the vehicle's mass properties.

Usage: python supernova_meshes.py <SupernovaExport dump dir> <output meshes dir>
Writes the visual meshes (one STL per material group, two propellers) and <dump dir>/derived.json for supernova_sdf.py.
"""
import json, math, os, struct, sys

SRC, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
m = json.load(open(os.path.join(SRC, 'manifest.json')))
bodies = [b for b in m['bodies'] if b.get('visible') and b.get('stl')]

# ---- base_link origin: centre of the four motor axes, at the flight controller board height -----------------------
motor_axes = {}
for b in bodies:
    if 'Motor' in b['path'] and b['name'] == 'Corpo2':  # motor bell
        arm = b['path'].split('+')[0]  # ARM-ASM:N
        bb = b['mesh_bbox']
        motor_axes[arm] = ((bb[0][0] + bb[1][0]) / 2, (bb[0][2] + bb[1][2]) / 2)
fc = next(b for b in bodies if b['path'].startswith('LUCID H7 FC') and b['name'] == 'Corpo1')
O = (sum(a[0] for a in motor_axes.values()) / 4, (fc['bbox_cm'][0][1] + fc['bbox_cm'][1][1]) / 2,
     sum(a[1] for a in motor_axes.values()) / 4)


def to_gz(p):
    """Fusion point (cm) -> base_link point (m)."""
    return ((p[0] - O[0]) / 100.0, -(p[2] - O[2]) / 100.0, (p[1] - O[1]) / 100.0)


def bbox_gz(bb):
    a, b = to_gz(bb[0]), to_gz(bb[1])
    lo = tuple(min(a[i], b[i]) for i in range(3)); hi = tuple(max(a[i], b[i]) for i in range(3))
    return lo, hi


def load(b):
    data = open(os.path.join(SRC, 'bodies', b['stl']), 'rb').read()
    n = struct.unpack_from('<I', data, 80)[0]
    return [struct.unpack_from('<12f', data, 84 + 50 * t)[3:] for t in range(n)]


def write_stl(path, tris):
    with open(path, 'wb') as f:
        f.write(b'SUPERNOVA-FRAME_CBR2026 (Fusion export, metres, Gazebo base_link frame)'.ljust(80, b' '))
        f.write(struct.pack('<I', len(tris)))
        for a, b, c in tris:
            u = [b[i] - a[i] for i in range(3)]; v = [c[i] - a[i] for i in range(3)]
            n = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
            l = math.sqrt(sum(x * x for x in n)) or 1.0
            f.write(struct.pack('<12fH', *(x / l for x in n), *a, *b, *c, 0))


# ---- visual groups --------------------------------------------------------------------------------------------------
def group_of(path):
    comp = path.split('/')[0].split('+')[-1]
    if comp.startswith('Intel Realsense D435'):
        return None  # D435:1 is the simulated d435 include, D435:2 is drawn with the d435 sensor mesh
    if 'Propeller' in comp:
        return None  # rotor links
    if comp.split(':')[0] in ('BOTTOM-PLATE', 'TOP-PLATE', 'ARM-PART', 'MOTOR-HOLDER', 'CAMERA-PLATE', 'standoff-camera-support-M2'):
        return 'carbon'
    if comp.startswith(('LANDING-GEAR', 'Jetson-CASE', 'Jetson-LID', 'Lora-CASE', 'Lora-LID', 'base:', 'dispenser', 'circular-disc')):
        return 'printed'
    if comp.startswith(('standoff-', 'GPS-ZHIJIA', 'GAN-GPSV5', 'GPSV5-ZHIJIA')):
        return 'metal'
    if comp.startswith('Motor'):
        return 'motors'
    if comp.startswith('Lipo'):
        return 'battery'
    return 'electronics'  # FC, ESC, Jetson module, GPS module, LoRa antenna, servo


groups = {}
for b in bodies:
    g = group_of(b['path'])
    if g is None:
        continue
    tris = [tuple(to_gz(t[3 * k:3 * k + 3]) for k in range(3)) for t in load(b)]
    groups.setdefault(g, []).extend(tris)
for g, tris in groups.items():
    write_stl(os.path.join(OUT, f'supernova_{g}.stl'), tris)
    print('mesh', g, len(tris), 'triangles')

# ---- propeller meshes, in the rotor frame (axis = +Z) ----------------------------------------------------------------
prop = next(b for b in bodies if b['path'].startswith('ARM-ASM:1+Tri-Blade'))
hub = to_gz(prop['com_cm'])
ccw = [tuple(tuple(p[i] - hub[i] for i in range(3)) for p in (to_gz(t[0:3]), to_gz(t[3:6]), to_gz(t[6:9]))) for t in load(prop)]
# The CAD propeller is a CCW (positive yaw) prop; mirroring y gives the CW prop (swap two vertices to keep winding)
cw = [((a[0], -a[1], a[2]), (c[0], -c[1], c[2]), (b[0], -b[1], b[2])) for a, b, c in ccw]
write_stl(os.path.join(OUT, 'supernova_prop_ccw.stl'), ccw)
write_stl(os.path.join(OUT, 'supernova_prop_cw.stl'), cw)
r_max = max(math.hypot(p[0], p[1]) for t in ccw for p in t)
print('prop radius', round(r_max, 4), 'hub z', round(hub[2], 4))

# ---- poses -----------------------------------------------------------------------------------------------------------
print('origin (fusion cm)', [round(x, 4) for x in O])
rotors = {}
for b in bodies:
    if 'Tri-Blade' in b['path']:
        arm = b['path'].split('+')[0]
        ax = motor_axes[arm]
        rotors[arm] = to_gz((ax[0], b['com_cm'][1], ax[1]))
for arm in sorted(rotors):
    print('rotor', arm, [round(x, 4) for x in rotors[arm]])


def comp_bbox(prefix):
    sel = [b for b in bodies if b['path'].startswith(prefix)]
    lo = [min(bbox_gz(b['bbox_cm'])[0][i] for b in sel) for i in range(3)]
    hi = [max(bbox_gz(b['bbox_cm'])[1][i] for b in sel) for i in range(3)]
    return lo, hi


for name in ('Intel Realsense D435:1', 'Intel Realsense D435:2', 'Payload-ASM:1+dispenser', 'LUCID H7 FC', 'Lipo', 'GPSV5-ZHIJIA_ASM:1+GPS Holybro',
             'BOTTOM-PLATE', 'TOP-PLATE', 'Jetson-ASM'):
    lo, hi = comp_bbox(name)
    print('bbox', name, 'centre', [round((lo[i] + hi[i]) / 2, 4) for i in range(3)], 'size', [round(hi[i] - lo[i], 4) for i in range(3)])
for i in range(1, 5):
    lo, hi = comp_bbox(f'ARM-ASM:{i}+LANDING-GEAR')
    print('gear', i, 'centre', [round((lo[k] + hi[k]) / 2, 4) for k in range(3)], 'size', [round(hi[k] - lo[k], 4) for k in range(3)])
all_lo = [min(bbox_gz(b['bbox_cm'])[0][i] for b in bodies) for i in range(3)]
all_hi = [max(bbox_gz(b['bbox_cm'])[1][i] for b in bodies) for i in range(3)]
print('overall bbox', [round(x, 4) for x in all_lo], [round(x, 4) for x in all_hi])

# ---- mass budget: real component masses (kg) placed at their CAD positions -------------------------------------------
CARBON = 1.55e-3   # kg/cm^3
ALU = 2.70e-3
PRINT = 1.24e-3 * 0.6  # PLA/PETG at ~60% effective fill
fixed = {  # component prefix -> real mass (kg), spread over the component's bodies by volume
    # The flight pack is a 6S 8000 mAh (BATT_CAPACITY 8000, ~1.1 kg); the CAD body is a 4500 mAh pack, used for its position
    'Lipo 4500mah 6S R-Line Battery': 1.100,
    'Jetson-ASM:1+Jetson Orin Nano': 0.176,
    'Intel Realsense D435:2': 0.072,
    'LUCID H7 FC': 0.008,
    'SEQURE Blueson A2': 0.028,
    'GPSV5-ZHIJIA_ASM:1+GPS Holybro M9N': 0.032,
    'Antenna LoRa 32': 0.008,
    'Payload-ASM:1+Tower Pro MG 996R': 0.055,
}
for i in range(1, 5):
    fixed[f'ARM-ASM:{i}+Motor MN3110:1/Corpo1'] = 0.040  # XING2 3110 stator + base (bell + prop are the rotor link)
density = [  # component prefix -> density
    (('BOTTOM-PLATE', 'TOP-PLATE', 'ARM-ASM:1+ARM-PART', 'ARM-ASM:2+ARM-PART', 'ARM-ASM:3+ARM-PART', 'ARM-ASM:4+ARM-PART', 'CAMERA-PLATE', 'standoff-camera'), CARBON),
    (('ARM-ASM:1+MOTOR-HOLDER', 'ARM-ASM:2+MOTOR-HOLDER', 'ARM-ASM:3+MOTOR-HOLDER', 'ARM-ASM:4+MOTOR-HOLDER'), CARBON),
    (('standoff-24mm', 'ARM-ASM:1+standoff', 'ARM-ASM:2+standoff', 'ARM-ASM:3+standoff', 'ARM-ASM:4+standoff', 'GPSV5-ZHIJIA_ASM:1+G'), ALU),
]
items = []  # (label, mass, centre(gz), size(gz))
assigned = set()
for prefix, mass in fixed.items():
    sel = [b for b in bodies if b['path'].startswith(prefix) and b['index'] not in assigned]
    vol = sum(b['volume_cm3'] for b in sel)
    for b in sel:
        assigned.add(b['index'])
        lo, hi = bbox_gz(b['bbox_cm'])
        items.append((prefix, mass * b['volume_cm3'] / vol, to_gz(b['com_cm']), [hi[k] - lo[k] for k in range(3)]))
for b in bodies:
    if b['index'] in assigned or 'Tri-Blade' in b['path'] or 'Motor MN3110' in b['path'] or b['path'].startswith('Intel Realsense D435:1'):
        continue
    rho = PRINT
    for prefixes, d in density:
        if b['path'].startswith(prefixes):
            rho = d
    lo, hi = bbox_gz(b['bbox_cm'])
    items.append((b['path'], rho * b['volume_cm3'], to_gz(b['com_cm']), [hi[k] - lo[k] for k in range(3)]))
# Wiring, screws, XT60, receiver, straps: spread between the plates
items.append(('misc', 0.080, (0.03, 0.0, 0.0), [0.25, 0.10, 0.03]))

by_group = {}
for label, mass, c, s in items:
    key = label.split('/')[0].split('+')[0].split(':')[0]
    by_group[key] = by_group.get(key, 0) + mass
for k, v in sorted(by_group.items(), key=lambda kv: -kv[1]):
    print('  mass %-40s %.4f' % (k, v))
real_D435_1 = next(b for b in bodies if b['path'].startswith('Intel Realsense D435:1'))
ROTOR_MASS = 0.032 + 0.014  # XING2 3110 bell + HQ 10x4.5x3
body_mass = sum(i[1] for i in items)
real_total = body_mass + 0.072 + 4 * ROTOR_MASS
print('real AUW without payload (kg): %.4f' % real_total)

# base_link carries everything except the rotor links, the imu link (0.015) and the d435 include (0.19 in its SDF):
# the bottom D435 is entered as a negative correction so that AUW and CoM match the real drone with the camera on.
IMU_MASS = 0.015
items.append(('d435_include_correction', 0.072 - 0.19, to_gz(real_D435_1['com_cm']), [0.025, 0.09, 0.025]))
items.append(('imu_link (separate link)', -IMU_MASS, (0.0, 0.0, 0.0), [0, 0, 0]))
M = sum(i[1] for i in items)
com = [sum(i[1] * i[2][k] for i in items) / M for k in range(3)]
I = [[0.0] * 3 for _ in range(3)]
for _, mass, c, s in items:
    d = [c[k] - com[k] for k in range(3)]
    box = [mass * (s[1] ** 2 + s[2] ** 2) / 12, mass * (s[0] ** 2 + s[2] ** 2) / 12, mass * (s[0] ** 2 + s[1] ** 2) / 12]
    for a in range(3):
        for b in range(3):
            I[a][b] += mass * ((sum(x * x for x in d) if a == b else 0) - d[a] * d[b])
        I[a][a] += box[a]
print('base_link mass %.4f  com %s' % (M, [round(x, 4) for x in com]))
print('base_link inertia ixx %.6f iyy %.6f izz %.6f ixy %.6f ixz %.6f iyz %.6f' % (I[0][0], I[1][1], I[2][2], I[0][1], I[0][2], I[1][2]))
json.dump({'origin_fusion_cm': O, 'rotors': rotors, 'base_mass': M, 'base_com': com, 'base_inertia': I,
           'real_auw_kg': real_total, 'rotor_mass': ROTOR_MASS}, open(os.path.join(SRC, 'derived.json'), 'w'), indent=1)
