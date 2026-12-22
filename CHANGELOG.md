# Granularity 0.2.2

More realistic sand, smooth playback of huge scenes and a new control panel.

**`.gran` projects saved in 0.2.1 or earlier won't open in this version.**

Sand

- Sand no longer gets stickier or changes shape when a scene uses more physics steps.
- Dry sand is stiffer, so piles no longer bounce as they settle. Choose **Faster** next to **Dry sand** for softer sand that computes sooner.
- Grains now spin and roll. The new **Rolling resistance** slider controls how steep piles get.
- Fine sand forms proper piles instead of spreading flat. Small grains also fall and launch at the right speed.
- Fixed wet sand blowing apart, wet clumps gaining speed when they collide and small brick, glass or jelly crumbling under its own weight.

Simulator

- Scenes that are too heavy for real time play in slow motion while the view and controls stay smooth, even with tens of millions of grains.
- Loading a large scene, exporting to Blender and saving show their progress and can be cancelled.
- The memory check includes what other apps use on the graphics card, which prevents long freezes in large scenes.
- New control panel. Type an exact grain count, such as **300k** or **1.5M**.
- Fixed the hard line where shadows stopped around spread out sand.

Blender

- Choose **Realistic** or **Faster** dry sand under **Simulation**.
- Bakes warn when grains are too small to fall at full speed.

Realistic dry sand takes longer to compute than in 0.2.1, and bakes with small grains take more physics steps.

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
