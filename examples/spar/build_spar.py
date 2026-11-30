# -*- coding: utf-8 -*-
"""Spar model script: run by sparopt/abaqus/run_model.py inside Abaqus (Python 2.7).

Already defined when this runs (see run_model.py):
    t_f, t_w     the design (flange and web thickness, m)
    P            model_params from spar.yaml (geometry, materials, load, supports, element)
    mesh_size    element size for this run (training or verify mesh)

Rebuilds the final model of the team's Opt_Spar.jnl from scratch (the journal itself no longer
replays): filleted solid I-section, 7075-T6 flanges + 2024-T3 web, clamped root, lateral rib
springs, elliptic lift on the top flange, linear buckling step. run_model.py does the meshing
call, job and results. Coordinates: x lateral, y up, z spanwise; root z = 0, tip z = -span.
"""
from abaqus import *
from abaqusConstants import *
from caeModules import *
import mesh

G, MAT, LOAD, SUP = P["geometry"], P["materials"], P["load"], P["supports"]
TOL = 1.0e-6

Mdb()
m = mdb.Model(name="Spar")
del mdb.models["Model-1"]

# 1. Geometry: filleted I-section extruded along the span -----------------------------------
L, h, r = G["span"], G["depth"], G["fillet_radius"]
bf = 2.0 * (G["flange_outstand"] + r) + t_w  # flange width grows with t_w (as in the .jnl sketch)
yo = h / 2.0                                 # outer flange face
yi = h / 2.0 - t_f                           # inner flange face = flange/web material boundary
xw = t_w / 2.0                               # web face

s = m.ConstrainedSketch(name="section", sheetSize=1.0)


def line(p1, p2):
    s.Line(point1=p1, point2=p2)


def fillet(c, p1, p2):
    """Quarter arc from p1 to p2 around centre c (the short way round)."""
    cross = (p1[0] - c[0]) * (p2[1] - c[1]) - (p1[1] - c[1]) * (p2[0] - c[0])
    s.ArcByCenterEnds(center=c, point1=p1, point2=p2,
                      direction=COUNTERCLOCKWISE if cross > 0 else CLOCKWISE)


line((bf / 2, yo), (-bf / 2, yo))                            # top of top flange
line((-bf / 2, yo), (-bf / 2, yi))
line((-bf / 2, yi), (-xw - r, yi))
fillet((-xw - r, yi - r), (-xw - r, yi), (-xw, yi - r))      # top-left fillet
line((-xw, yi - r), (-xw, -yi + r))                          # left web face
fillet((-xw - r, -yi + r), (-xw, -yi + r), (-xw - r, -yi))   # bottom-left fillet
line((-xw - r, -yi), (-bf / 2, -yi))
line((-bf / 2, -yi), (-bf / 2, -yo))
line((-bf / 2, -yo), (bf / 2, -yo))                          # bottom of bottom flange
line((bf / 2, -yo), (bf / 2, -yi))
line((bf / 2, -yi), (xw + r, -yi))
fillet((xw + r, -yi + r), (xw + r, -yi), (xw, -yi + r))      # bottom-right fillet
line((xw, -yi + r), (xw, yi - r))                            # right web face
fillet((xw + r, yi - r), (xw, yi - r), (xw + r, yi))         # top-right fillet
line((xw + r, yi), (bf / 2, yi))
line((bf / 2, yi), (bf / 2, yo))

part = m.Part(name="Spar", dimensionality=THREE_D, type=DEFORMABLE_BODY)
part.BaseSolidExtrude(sketch=s, depth=L)     # z = 0..L here; moved to 0..-L below

# Split into flange and web cells at the inner flange faces (fillets stay with the web).
for y in (yi, -yi):
    d = part.DatumPlaneByPrincipalPlane(principalPlane=XZPLANE, offset=y)
    part.PartitionCellByDatumPlane(cells=part.cells.findAt(((0.0, 0.0, L / 2),)),
                                   datumPlane=part.datums[d.id])

web = part.cells.getByBoundingBox(-bf, -yi - TOL, -TOL, bf, yi + TOL, L + TOL)
flanges = (part.cells.getByBoundingBox(-bf, yi - TOL, -TOL, bf, yo + TOL, L + TOL) +
           part.cells.getByBoundingBox(-bf, -yo - TOL, -TOL, bf, -yi + TOL, L + TOL))
part.Set(cells=web, name="WEB")
part.Set(cells=flanges, name="FLANGES")

# 2. Materials: 7075-T6 flanges, 2024-T3 web -------------------------------------------------
for key, set_name in (("flange", "FLANGES"), ("web", "WEB")):
    mp = MAT[key]
    mat = m.Material(name=str(mp["name"]))
    mat.Elastic(table=((mp["E"], mp["nu"]),))
    mat.Density(table=((mp["rho"],),))
    m.HomogeneousSolidSection(name=key + "_section", material=str(mp["name"]))
    part.SectionAssignment(region=part.sets[set_name], sectionName=key + "_section")

# 3. Mesh setup: swept solid elements, end edges seeded at the same size ---------------------
elem = globals()[str(P["element"])]          # e.g. "C3D8I" -> abaqusConstants.C3D8I
part.setElementType(regions=(part.cells,), elemTypes=(
    mesh.ElemType(elemCode=elem, elemLibrary=STANDARD),
    mesh.ElemType(elemCode=C3D6, elemLibrary=STANDARD),
    mesh.ElemType(elemCode=C3D4, elemLibrary=STANDARD)))
part.setMeshControls(regions=part.cells, technique=SWEEP)
part.seedPart(size=mesh_size, deviationFactor=0.1, minSizeFactor=0.1)
end_edges = (part.edges.getByBoundingBox(-bf, -h, -TOL, bf, h, TOL) +
             part.edges.getByBoundingBox(-bf, -h, L - TOL, bf, h, L + TOL))
part.seedEdgeBySize(edges=end_edges, size=mesh_size, deviationFactor=0.1,
                    minSizeFactor=0.1, constraint=FINER)

# 4. Step: linear buckling, subspace solver (the .jnl's; maxIterations raised from 60 for fine meshes)
m.BuckleStep(name="Buckling", previous="Initial", numEigen=4, vectors=18, maxIterations=300)

# 5. Supports: clamped root + lateral rib springs --------------------------------------------
a = m.rootAssembly
a.DatumCsysByDefault(CARTESIAN)
inst = a.Instance(name="Spar-1", part=part, dependent=ON)
a.translate(instanceList=("Spar-1",), vector=(0.0, 0.0, -L))   # root at z = 0, tip at z = -L

a.Set(faces=inst.faces.getByBoundingBox(-bf, -h, -TOL, bf, h, TOL), name="ROOT")
m.EncastreBC(name="Root", createStepName="Initial", region=a.sets["ROOT"])

# Each rib = a reference point on the spar axis, coupled to the nearby web faces,
# held laterally (x) by a spring to ground.
web_sides = (inst.faces.getByBoundingBox(-xw - TOL, -yi, -L - TOL, -xw + TOL, yi, TOL) +
             inst.faces.getByBoundingBox(xw - TOL, -yi, -L - TOL, xw + TOL, yi, TOL))
a.Surface(side1Faces=web_sides, name="RIB_SURF")
ribs = []
for i, z_rib in enumerate(SUP["rib_positions"]):
    rp = a.referencePoints[a.ReferencePoint(point=(0.0, 0.0, -z_rib)).id]
    name = "RIB%d" % (i + 1)
    a.Set(referencePoints=(rp,), name=name)
    m.Coupling(name=name, controlPoint=a.sets[name], surface=a.surfaces["RIB_SURF"],
               influenceRadius=SUP["rib_coupling_radius"], couplingType=DISTRIBUTING,
               weightingMethod=UNIFORM, localCsys=None,
               u1=ON, u2=ON, u3=ON, ur1=OFF, ur2=OFF, ur3=OFF)
    ribs.append(rp)
a.Set(referencePoints=tuple(ribs), name="RIBS")
a.engineeringFeatures.SpringDashpotToGround(
    name="RibSprings", region=a.sets["RIBS"], dof=1, orientation=None,
    springBehavior=ON, springStiffness=SUP["rib_spring_stiffness"],
    dashpotBehavior=OFF, dashpotCoefficient=0.0)

# 6. Load: elliptic lift on the top flange, total force = total_lift, +y ---------------------
a.Surface(side1Faces=inst.faces.getByBoundingBox(-bf / 2 - TOL, yo - TOL, -L - TOL,
                                                 bf / 2 + TOL, yo + TOL, TOL), name="TOP_FLANGE")
m.ExpressionField(name="Elliptic_Lift", localCsys=None, description="",
                  expression="sqrt(1 - ((%.10g - Z) / %.10g)**2)"
                  % (LOAD["ellipse_center"], LOAD["ellipse_semi_span"]))
m.SurfaceTraction(name="Lift", createStepName="Buckling", region=a.surfaces["TOP_FLANGE"],
                  magnitude=LOAD["total_lift"], directionVector=((0.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
                  distributionType=FIELD, field="Elliptic_Lift", traction=GENERAL,
                  resultant=ON, follower=OFF, localCsys=None)
