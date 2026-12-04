"""Static outdoor tomato rows for the harvest environment's RGB-D cameras."""

import math

import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade, Vt


class MeshBatch:
    """Collect small pieces into one USD mesh with per-vertex colors."""

    def __init__(self):
        self.points = []
        self.faces = []
        self.colors = []
        self.normals = []

    def add(self, points, triangles, colors, normals=None):
        offset = len(self.points)
        points = np.asarray(points)
        self.points.extend(points.tolist())
        self.faces.extend((np.asarray(triangles) + offset).flatten().tolist())
        self.colors.extend(np.broadcast_to(colors, points.shape).tolist())
        if normals is not None:
            self.normals.extend(normals.tolist())

    def write(self, stage, path, material, double_sided=False):
        mesh = UsdGeom.Mesh.Define(stage, path)
        points = np.asarray(self.points, dtype=np.float32)
        mesh.CreatePointsAttr().Set(Vt.Vec3fArray.FromNumpy(points))
        mesh.CreateExtentAttr().Set([Gf.Vec3f(*points.min(0).tolist()), Gf.Vec3f(*points.max(0).tolist())])
        mesh.CreateFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(np.asarray(self.faces, dtype=np.int32)))
        mesh.CreateFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(self.faces) // 3, 3, dtype=np.int32)))
        mesh.CreateSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)
        mesh.CreateDoubleSidedAttr().Set(double_sided)
        mesh.CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex).Set(
            Vt.Vec3fArray.FromNumpy(np.asarray(self.colors, dtype=np.float32))
        )
        if self.normals:
            mesh.CreateNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(np.asarray(self.normals, dtype=np.float32)))
            mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)


def _material(stage, path, roughness):
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    reader = UsdShade.Shader.Define(stage, path + "/Color")
    reader.CreateIdAttr("UsdPrimvarReader_float3")
    reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set("displayColor")
    reader.CreateInput("fallback", Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(.2, .2, .2))
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        reader.CreateOutput("result", Sdf.ValueTypeNames.Float3)
    )
    material.CreateSurfaceOutput().ConnectToSource(shader.CreateOutput("surface", Sdf.ValueTypeNames.Token))
    return material


def _tube(batch, start, end, radius, color, sides=5, taper=1.0):
    start, end = np.asarray(start), np.asarray(end)
    axis = end - start
    axis /= np.linalg.norm(axis)
    cross = np.cross(axis, (0, 0, 1) if abs(axis[2]) < .9 else (1, 0, 0))
    cross /= np.linalg.norm(cross)
    other = np.cross(axis, cross)
    angle = np.arange(sides) * (2 * np.pi / sides)
    ring = radius * (np.cos(angle)[:, None] * cross + np.sin(angle)[:, None] * other)
    faces = []
    for index in range(sides):
        next_index = (index + 1) % sides
        faces.extend(((index, next_index, index + sides),
                      (next_index, next_index + sides, index + sides)))
    for index in range(1, sides - 1):
        faces.extend(((0, index + 1, index), (sides, sides + index, sides + index + 1)))
    batch.add(np.r_[start + ring, end + taper * ring], faces, color)


def _leaf(batch, base, direction, length, width, bend, color, rng, steps=8):
    """A curved leaflet with a midrib and a serrated silhouette."""
    direction = np.asarray(direction) / np.linalg.norm(direction)
    lateral = np.cross(direction, (0., 0., 1.))
    lateral /= np.linalg.norm(lateral)
    normal = np.cross(lateral, direction)
    roll = rng.uniform(-.55, .55)
    lateral = lateral * np.cos(roll) + normal * np.sin(roll)
    points, colors, faces = [], [], []
    for index in range(steps + 1):
        t = index / steps
        envelope = max(.008, math.sin(math.pi * t) ** .83)
        serration = 1.0 if index % 2 else .69
        rib = base + direction * (t * length) - np.array([0., 0., bend * t * t])
        edge = width * envelope * serration
        ridge = np.array([0., 0., .21 * width * envelope])
        points.extend((rib - edge * lateral - ridge, rib, rib + edge * lateral - ridge))
        colors.extend((color * rng.uniform(.77, .97), color * 1.10, color * rng.uniform(.83, 1.04)))
        if index:
            for col in range(2):
                a = 3 * (index - 1) + col
                faces.extend(((a, a + 1, a + 3), (a + 1, a + 4, a + 3)))
    batch.add(points, faces, colors)


def _ovoid_template(sides, rings):
    points = [(0., 0., -1.)]
    for j in range(1, rings):
        latitude = -math.pi / 2 + math.pi * j / rings
        for i in range(sides):
            theta = 2 * math.pi * i / sides
            r = math.cos(latitude) * (1 + .045 * math.cos(5 * theta))
            points.append((r * math.cos(theta), r * math.sin(theta), math.sin(latitude)))
    points.append((0., 0., 1.))
    faces = []
    for i in range(sides):
        next_i = (i + 1) % sides
        faces.append((0, 1 + next_i, 1 + i))
        for j in range(rings - 2):
            a = 1 + j * sides
            faces.extend(((a + i, a + next_i, a + i + sides),
                          (a + next_i, a + next_i + sides, a + i + sides)))
        a = 1 + (rings - 2) * sides
        faces.append((a + i, a + next_i, len(points) - 1))
    return np.asarray(points), faces


def _soil_height(x, y, rows):
    distance = np.min(np.abs(np.asarray(x)[..., None] - rows), axis=-1)
    bed = .127 * np.exp(-((distance / .34) ** 4))
    first_bed = np.abs(x) < .62
    bed *= np.where(first_bed, np.clip((y - .66) / .53, 0., 1.), 1.)
    grain = .009 * np.sin(8.1*x + np.sin(6.2*y)) * np.cos(7.3*y - 2.0*x)
    grain += .005 * np.sin(24.3*x + 11.7*y) * np.cos(19.6*y - 8.2*x)
    # A low planting mound preserves the original fruit heights and keeps
    # the adjacent aisle level where the robot and basket sit.
    work_area = np.clip((np.maximum(np.abs(x + .25), np.abs(y)) - .58) / .22, 0, 1)
    mound = .195 * np.exp(-((x / .22) ** 2 + (y / .29) ** 2))
    return .005 + mound + work_area * (bed + grain + .015)


def _terrain(stage, root, rows, rng):
    xs = np.linspace(-3.5, 11.7, 258)
    ys = np.linspace(-4., 13.5, 286)
    x, y = np.meshgrid(xs, ys)
    height = _soil_height(x, y, rows)
    index = np.arange(x.size).reshape(x.shape)
    a, b, c, d = index[:-1, :-1], index[:-1, 1:], index[1:, :-1], index[1:, 1:]
    faces = np.stack((a, b, d, a, d, c), axis=-1).reshape(-1, 3)
    modulation = .80 + .17*np.sin(5*x + 3*y) * np.cos(4*y - 2*x)
    modulation += .07*np.sin(19*x + 11*y) + rng.uniform(-.14, .16, x.shape)
    distance = np.min(np.abs(x[..., None] - rows), axis=-1)
    base = np.where((distance < .40)[..., None], (.22, .105, .048), (.28, .162, .089))
    ground = MeshBatch()
    ground.add(np.column_stack((x.flat, y.flat, height.flat)), faces, (base * modulation[..., None]).reshape(-1, 3))
    soil = _material(stage, root + "/Materials/Earth", .94)
    ground.write(stage, root + "/Soil", soil)

    # Beyond the worked plot, keep a continuous landscape instead of a stage edge.
    land_x, land_y = np.meshgrid(np.linspace(-90., 100., 191), np.linspace(-85., 108., 194))
    from_plot = np.maximum(
        np.maximum(np.abs(land_x - 4.) - 8., np.abs(land_y - 4.75) - 9.), 0.
    )
    blend = np.clip(from_plot / 12., 0., 1.)
    rise = np.clip((from_plot - 5.) / 28., 0., 1.)
    hills = -.025 + rise * (1.1 + 3.*np.sin(.043*land_x + .3)**2 + 2.*np.cos(.069*land_y)**2)
    shade = .83 + .16*np.sin(.57*land_x + .32*land_y) + .13*np.cos(.83*land_y - .63*land_x)
    colors = (.23, .135, .069) + blend[..., None] * np.array((-.10, .01, -.024))
    index = np.arange(land_x.size).reshape(land_x.shape)
    a, b, c, d = index[:-1, :-1], index[:-1, 1:], index[1:, :-1], index[1:, 1:]
    land = MeshBatch()
    land.add(np.column_stack((land_x.flat, land_y.flat, hills.flat)),
             np.stack((a, b, d, a, d, c), axis=-1).reshape(-1, 3), (colors*shade[..., None]).reshape(-1, 3))
    land.write(stage, root + "/SurroundingTerrain", soil)

    clods = MeshBatch()
    rock, rock_faces = _ovoid_template(5, 3)
    for _ in range(3800):
        x, y = rng.uniform(-3.3, 11.5), rng.uniform(-3.8, 13.3)
        z = _soil_height(x, y, rows)
        size = rng.uniform(.006, .033)
        scale = size * np.array([rng.uniform(.7, 1.4), 1., rng.uniform(.22, .52)])
        color = np.array([.29, .16, .081]) * rng.uniform(.45, 1.38)
        if rng.random() < .08:
            color = np.array([.38, .33, .25]) * rng.uniform(.65, 1.2)
        clods.add((x, y, z) + rock * scale * rng.uniform(.8, 1.2, rock.shape), rock_faces, color)
    clods.write(stage, root + "/SoilClodsAndStones", soil)


def _plant(leaves, stems, fruit, origin, rng, fruit_template):
    height = rng.uniform(.82, 1.26)
    foliage = np.array((.065, .19, .028)) * rng.uniform(.65, 1.4)
    sap = foliage * np.array((1.28, .84, .94))
    yaw = rng.uniform(0, 2*np.pi)
    nodes = [origin + np.array((.045*t*math.sin(5*t+yaw), .05*t*math.cos(7*t+yaw), height*t))
             for t in np.linspace(0, 1, 14)]
    for i, (start, end) in enumerate(zip(nodes, nodes[1:])):
        _tube(stems, start, end, .010 - .00055 * i, sap, taper=.94)
    # Alternate compound leaves around a bent main stem.
    for i, node in enumerate(nodes[2:]):
        angle = yaw + i * 2.39996 + rng.uniform(-.35, .35)
        forward = np.array((math.cos(angle), math.sin(angle), 0.))
        lateral = np.array((-forward[1], forward[0], 0.))
        length = rng.uniform(.21, .35) * (1 - .035*i)
        rise = rng.uniform(.02, .12)
        mid = node + .53 * length * forward + np.array((0., 0., rise))
        tip = node + length * forward + np.array((0., 0., rise * .76 - .042))
        _tube(stems, node, mid, .0032, sap)
        _tube(stems, mid, tip, .0022, sap, taper=.48)
        _leaf(leaves, tip, forward + (0., 0., -.10), length*.53, length*.19, .038, foliage, rng)
        for branch_fraction, scale in ((.31, .9), (.58, 1.), (.83, .79)):
            if branch_fraction < .53:
                base = node + (mid - node) * (branch_fraction / .53)
            else:
                base = mid + (tip - mid) * ((branch_fraction - .53) / .47)
            for side in (-1, 1):
                direction = side*lateral + rng.uniform(.25, .70)*forward + (0., 0., rng.uniform(-.19, .23))
                leaf_length = length * scale * rng.uniform(.41, .63)
                color = foliage * rng.uniform(.63, 1.26)
                _leaf(leaves, base, direction, leaf_length, leaf_length*.31, rng.uniform(.018, .05), color, rng)
    # Rachis, drooping pedicels, lobed fruit, and a five-point calyx.
    points, faces = fruit_template
    palette = ((.42, .039, .012), (.57, .072, .015), (.62, .177, .018),
               (.35, .32, .036), (.22, .34, .056))
    for i, index in enumerate(sorted(rng.choice(np.arange(3, 10), size=3, replace=False))):
        node = nodes[index]
        angle = yaw + i*2.39996 + .7
        out = np.array((math.cos(angle), math.sin(angle), 0.))
        across = np.array((-out[1], out[0], 0.))
        elbow = node + out*.078 + (0., 0., .025)
        truss = elbow + out*rng.uniform(.045, .09) + (0., 0., -.055)
        _tube(stems, node, elbow, .0036, sap)
        _tube(stems, elbow, truss, .0027, sap)
        for j in range(rng.integers(3, 6)):
            radius = rng.uniform(.024, .039)
            phase = (j % 3 - 1) * .073
            crown = truss + out*(.025 + .067*(j//3)) + across*phase + (0., 0., -rng.uniform(.033, .078))
            center = crown - (0., 0., radius*.87)
            _tube(stems, truss, crown, .0019, sap, taper=.65)
            color = np.array(palette[rng.integers(len(palette))]) * rng.uniform(.81, 1.14)
            shade = .94 + .12*points[:, 2] + .045*points[:, 0]
            scale = np.array((radius, radius, radius*rng.uniform(.82, 1.10)))
            normals = points / scale
            normals /= np.linalg.norm(normals, axis=1, keepdims=True)
            fruit.add(center + points*scale, faces, shade[:, None]*color, normals=normals)
            for k in range(5):
                a = angle + k*2*math.pi/5
                _leaf(leaves, crown, (math.cos(a), math.sin(a), -.15), radius*.66, radius*.13,
                      .004, sap, rng, steps=3)


def add_tomato_field(stage, seed=27, origin=(0., 0., 0.), separate_fruits=False, target_slot=None):
    """Add visual geometry behind the active harvest plant."""
    root = "/World/TomatoField"
    if stage.GetPrimAtPath(root).IsValid():
        stage.RemovePrim(root)
    field = UsdGeom.Xform.Define(stage, root)
    field.AddTranslateOp().Set(Gf.Vec3d(*map(float, origin)))
    rng = np.random.default_rng(seed)
    target_row, target_column = target_slot if target_slot is not None else (0, 0)
    rows = 1.24*(np.arange(8) - target_row)
    _terrain(stage, root, rows, rng)
    leaves, stems, fruit, wood, line = (MeshBatch() for _ in range(5))
    tomato_shape = _ovoid_template(14, 9)
    for row_index, x in enumerate(rows):
        # The first row starts with the interactive plant at (0, 0).
        # Leave the next meter clear before the first background plant.
        y_positions = .31 + .58*np.arange(20)
        if target_slot is not None:
            y_positions = .58*(np.arange(20) - target_column)
            if row_index == target_row:
                y_positions = y_positions[np.abs(y_positions) >= 1.15]
        elif row_index == 0:
            y_positions = y_positions[2:]
        for y in y_positions:
            px, py = x + rng.uniform(-.052, .052), y + rng.uniform(-.073, .073)
            origin = np.array((px, py, _soil_height(px, py, rows)))
            _plant(leaves, stems, fruit, origin, rng, tomato_shape)
        stake_ys = np.r_[y_positions[0] - .20, y_positions[1::2] + .19, y_positions[-1] + .41]
        if target_slot is not None and row_index == target_row:
            stake_ys = stake_ys[np.abs(stake_ys) > .73]
        for y in stake_ys:
            bx = x + .087 + rng.uniform(-.017, .017)
            foot = np.array((bx, y, _soil_height(bx, y, rows)))
            top = foot + (rng.uniform(-.029, .029), rng.uniform(-.029, .029), rng.uniform(1.24, 1.40))
            _tube(wood, foot, top, .018, np.array((.29, .177, .089))*rng.uniform(.68, 1.28), sides=4)
        for height in (.41, .69, .95):
            for side in (-1, 1):
                for begin, end in zip(stake_ys, stake_ys[1:]):
                    if row_index == target_row and begin < 0. < end:
                        continue
                    side_x = x + .087 + .038*side
                    a, b = (side_x, begin, height), (side_x, end, height)
                    mid = (side_x + .014*side, (begin+end)*.5, height-.016)
                    _tube(line, a, mid, .0019, (.30, .226, .135))
                    _tube(line, mid, b, .0019, (.30, .226, .135))
        for begin, end in zip(stake_ys, stake_ys[1:]):
            if row_index == target_row and begin < 0. < end:
                continue
            sx = x + .22
            _tube(line, (sx, begin, _soil_height(sx, begin, rows)+.014),
                  (sx, end, _soil_height(sx, end, rows)+.014), .008, (.024, .022, .019))
    for _ in range(320):
        x, y = rng.uniform(-3., 11.), rng.uniform(-2.6, 13.2)
        if x < .60 and -.70 < y < .72:
            continue
        base = np.array((x, y, _soil_height(x, y, rows)))
        for angle in rng.uniform(0, 2*np.pi, rng.integers(2, 6)):
            length = rng.uniform(.035, .115)
            _leaf(leaves, base, (math.cos(angle), math.sin(angle), 1.2),
                  length, length*.075, .021, np.array((.116, .157, .045)), rng, steps=4)

    for name, batch, roughness, double_sided in (
        ("Foliage", leaves, .79, True), ("GreenStems", stems, .76, False),
        ("Tomatoes", fruit, .43, False), ("WoodenStakes", wood, .84, False),
        ("TwineAndDripLines", line, .81, False),
    ):
        material = _material(stage, root + "/Materials/" + name, roughness)
        if name == "Tomatoes" and separate_fruits:
            # The same geometry as the combined mesh, with a prim per fruit
            # so Replicator can distinguish it in the instance ID buffer.
            template_points, faces = tomato_shape
            count = len(template_points)
            UsdGeom.Scope.Define(stage, root + "/Tomatoes")
            for offset in range(0, len(batch.points), count):
                end = offset + count
                instance = MeshBatch()
                instance.add(batch.points[offset:end], faces, batch.colors[offset:end],
                             normals=np.asarray(batch.normals[offset:end]))
                instance.write(stage, f"{root}/Tomatoes/Fruit_{offset // count:04d}", material)
        else:
            batch.write(stage, root + "/" + name, material, double_sided)
    UsdGeom.Imageable(stage.GetPrimAtPath("/World/GroundPlane")).MakeInvisible()
    dome = UsdLux.DomeLight.Get(stage, "/World/HarvestDomeLight")
    dome.CreateColorAttr().Set(Gf.Vec3f(.78, .88, 1.0))
    dome.CreateIntensityAttr().Set(570.0)
    sun = UsdLux.DistantLight.Get(stage, "/World/HarvestKeyLight")
    sun.CreateColorAttr().Set(Gf.Vec3f(1.0, .91, .78))
    sun.CreateIntensityAttr().Set(1700.0)
    sun.CreateAngleAttr().Set(1.0)
    return field.GetPrim()
