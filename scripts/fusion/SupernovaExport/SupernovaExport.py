"""Fusion script: dump every visible body of the active design as a binary STL (Fusion units: cm, design frame)
plus manifest.json (paths, materials, appearances, masses, centres of mass, bounding boxes) into a chosen folder.
Then run scripts/fusion/supernova_meshes.py and supernova_sdf.py on that folder (see scripts/fusion/README.md)."""
import adsk.core, adsk.fusion, traceback, json, os, struct

OUT = None  # chosen in run()


def color_of(body):
    try:
        ap = body.appearance
        if ap is None:
            return None, None
        for prop in ap.appearanceProperties:
            if prop.objectType == adsk.core.ColorProperty.classType() and prop.value is not None:
                c = prop.value
                return [c.red / 255.0, c.green / 255.0, c.blue / 255.0, c.opacity / 255.0], ap.name
        return None, ap.name
    except Exception:
        return None, None


def write_stl(path, coords, idx):
    n = len(idx) // 3
    with open(path, 'wb') as f:
        f.write(b'\0' * 80)
        f.write(struct.pack('<I', n))
        for t in range(n):
            a, b, c = idx[3 * t], idx[3 * t + 1], idx[3 * t + 2]
            f.write(struct.pack('<12fH', 0, 0, 0,
                                coords[3 * a], coords[3 * a + 1], coords[3 * a + 2],
                                coords[3 * b], coords[3 * b + 1], coords[3 * b + 2],
                                coords[3 * c], coords[3 * c + 1], coords[3 * c + 2], 0))


def bbox(b):
    return [[b.minPoint.x, b.minPoint.y, b.minPoint.z], [b.maxPoint.x, b.maxPoint.y, b.maxPoint.z]] if b else None


def run(context):
    global OUT
    app = adsk.core.Application.get()
    ui = app.userInterface
    log = []
    dialog = ui.createFolderDialog()
    dialog.title = 'Folder for the body dump (bodies/, manifest.json)'
    if dialog.showDialog() != adsk.core.DialogResults.DialogOK:
        return
    OUT = dialog.folder
    try:
        design = adsk.fusion.Design.cast(app.activeProduct)
        root = design.rootComponent
        os.makedirs(os.path.join(OUT, 'bodies'), exist_ok=True)
        manifest = {
            'document': app.activeDocument.name,
            'default_length_units': design.unitsManager.defaultLengthUnits,
            'bodies': [],
            'occurrences': [],
        }
        try:
            pp = root.getPhysicalProperties(adsk.fusion.CalculationAccuracy.HighCalculationAccuracy)
            com = pp.centerOfMass
            _, ixx, iyy, izz, ixy, iyz, ixz = pp.getXYZMomentsOfInertia()
            manifest['root_physical'] = {'mass_kg': pp.mass, 'com_cm': [com.x, com.y, com.z],
                                         'inertia_kgcm2_world': [ixx, iyy, izz, ixy, iyz, ixz]}
        except Exception:
            log.append('root phys failed: ' + traceback.format_exc())

        entries = [(None, b) for b in root.bRepBodies]
        for occ in root.allOccurrences:
            t = occ.transform2
            manifest['occurrences'].append({
                'path': occ.fullPathName, 'component': occ.component.name,
                'visible': occ.isVisible, 'transform': list(t.asArray()),
                'bbox_cm': bbox(occ.boundingBox),
            })
            for b in occ.bRepBodies:
                entries.append((occ, b))

        quality = adsk.fusion.TriangleMeshQualityOptions.NormalQualityTriangleMesh
        for i, (occ, body) in enumerate(entries):
            rec = {'index': i, 'name': body.name,
                   'path': (occ.fullPathName if occ else 'ROOT') + '/' + body.name,
                   'visible': body.isVisible}
            try:
                col, apname = color_of(body)
                rec['color'] = col
                rec['appearance'] = apname
                rec['material'] = body.material.name if body.material else None
                pp = body.physicalProperties
                c = pp.centerOfMass
                rec['mass_kg'] = pp.mass
                rec['volume_cm3'] = pp.volume
                rec['com_cm'] = [c.x, c.y, c.z]
                rec['bbox_cm'] = bbox(body.boundingBox)
                if body.isVisible:
                    mc = body.meshManager.createMeshCalculator()
                    mc.setQuality(quality)
                    mesh = mc.calculate()
                    coords = list(mesh.nodeCoordinatesAsDouble)
                    idx = list(mesh.nodeIndices)
                    fn = 'body_%04d.stl' % i
                    write_stl(os.path.join(OUT, 'bodies', fn), coords, idx)
                    rec['stl'] = fn
                    rec['triangles'] = len(idx) // 3
                    xs = coords[0::3]; ys = coords[1::3]; zs = coords[2::3]
                    rec['mesh_bbox'] = [[min(xs), min(ys), min(zs)], [max(xs), max(ys), max(zs)]] if xs else None
            except Exception:
                rec['error'] = traceback.format_exc()
            manifest['bodies'].append(rec)

        with open(os.path.join(OUT, 'manifest.json'), 'w') as f:
            json.dump(manifest, f, indent=1)
        with open(os.path.join(OUT, 'log.txt'), 'w') as f:
            f.write('\n'.join(log) + '\nDONE %d bodies\n' % len(entries))
        ui.messageBox('SupernovaExport done: %d bodies' % len(entries))
    except Exception:
        with open(os.path.join(OUT, 'log.txt'), 'w') as f:
            f.write(traceback.format_exc())
        ui.messageBox('Failed:\n{}'.format(traceback.format_exc()))
