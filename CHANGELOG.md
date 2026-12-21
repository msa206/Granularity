# Granularity 0.2.1

Blender fixes

- Large bakes with effects enabled can now record more impacts without hitting the old limit.
- Export baked particles and animated meshes directly to Alembic (`.abc`).
- Fixed missing mud droplets, missing gravel chips and effects falling through floor planes.
- Rebuilding an effect keeps the previous result if no particles are generated.
- Disk space estimates now include recorded impacts.
- Fixed previews with low particle counts, cloth bakes blocked by hidden limits and source objects showing up in renders after changing roles.

# Granularity 0.2.0

First Windows alpha.

- Simulate six interactive scenes or import OBJ and STL meshes as sources, colliders and emitters.
- Save and resume `.gran` projects. Export stills and animations to Blender.
- Simulate and bake in Blender with the optional add-on. The examples ZIP includes eight editable projects and a baked pour.

The add-on supports up to four million particles. Keep exported `.pc2` files beside their `.blend` files.

[Artist guide](docs/START.md)
