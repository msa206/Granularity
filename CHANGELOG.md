# Granularity 0.3.5

Granularity 0.3.5 introduces full support for AMD graphics cards. It adds this support for the standalone Windows app as well as the Blender add-on.

The AMD version works with a Radeon RX 5000 or newer. If your PC has a Radeon card and a Ryzen processor with graphics, update your AMD driver first. The ones from January to March 2026 can crash.

# Granularity 0.3.1

The Windows app can now start with a smaller scene on PCs that run low on memory. If Granularity ran out of memory as soon as you opened it, try this version.

## Low memory mode

- Granularity turns this on automatically if you have 4 GB or less of graphics memory, 8 GB or less of RAM, or less than 3 GB free in either.
- New projects start with 50,000 grains. If the default Sand drop still runs out of memory at startup, Granularity tries again with 10,000.
- Switch modes under **View → Low memory mode** without restarting the simulation. Granularity remembers your choice on this PC.
- Shadows use less graphics memory, and the timeline uses up to 512 MB of RAM. Older frames may disappear sooner as you simulate.

Both modes start at **1.0× render scale**. Your existing `.gran` projects keep their grain counts and render scale.

If the app still won't open, try running `Granularity.exe --low-memory 1 --grains 10000 --timeline 0` from Command Prompt in the extracted folder.

## Where to find Upres

Select the scene name in the **Scene** panel. **Upres** is now in **Properties**, below **Grains** for built-in scenes or **Particle limit** for custom scenes. **Shown as** tells you how many grains are drawn. The simulation physics are unchanged.

# Granularity 0.3.0

Optional smooth surfaces instead of balls, Upres for millions more grains at little cost, flesh that rips, mud that flows like mud and a new layout for the simulator.

**`.gran` projects from 0.2.2 open in this version. Projects saved in this version won't open in 0.2.2.**

Surfaces

- Set **Show** to **Surfaces** to see mud, jelly, cloth, brick and other solids as smooth meshes, in the simulator and in Blender.
- Brick, concrete and glass break into sharp pieces. Brick and concrete are rough inside.
- In Blender, objects keep their own materials and textures. Those without one get a ready-made material with one color to change.
- **Export to Blender**, Alembic and USD take the surfaces along while they are shown. Animations from the simulator keep them in a `.usdc` file beside the `.blend`.

Flesh

- New **Flesh ripping** scene. Clamps tear a slab of meat apart, one bundle of fibers after the other.
- New **Flesh** material and **Add Grips** button in Blender. Grips are animated meshes that hold, pull or twist any solid or cloth.
- The **Droplets** effect makes blood where flesh tears.

Mud

- New **Mud** scene. Mud now slumps, spreads and comes to rest according to its **Thickness**.

Simulator

- New layout with panels around the 3D view. Pick something in the **Scene** list on the left and its settings show up in **Properties** on the right.
- The mouse tools, **Color by** and **Show** are in a toolbar above the scene, and the timeline is at the bottom.
- New **Timeline**. Granularity keeps the frames it simulates, so you can drag back to an earlier moment, step through it frame by frame, watch it in slow motion or repeat it. **Bake** simulates a whole shot first, so heavy scenes play back smoothly.
- Move, resize or close the panels to suit your screen. Granularity remembers them, and **View → Reset layout** brings them back.
- The status bar shows your graphics card, the grains and any warnings. Click a warning to dismiss it. Timings and memory are under **View → Performance**.
- Opening another project no longer asks to save when you haven't changed anything.
- **File → New** starts over.
- Dry sand runs about 1.4 times as fast in scenes with a million grains.
- Scenes too heavy for real time slow down only as much as your PC needs.
- Double-click a slider to type an exact value.
- New **Upres** slider under **View**. It shows many small grains for each simulated one. The physics don't take longer, so it's a cheap way to get millions more grains on screen. **Export to Blender** takes them along.
- Blocks of sand start with a flat top.
- Fixed grains drifting out of a falling block in scenes with millions of grains.
- Fixed shadows ending in a straight line across sand that spreads far. They now reach every grain, however far it goes.
- New app icon, made of sand simulated in Granularity.

Blender

- New **Upres** slider. It shows, renders and exports many small grains for each baked one, so a quick bake looks like a huge one. Works on finished bakes. Your graphics card makes them for each frame, so the .blend stays small.
- Dry sand bakes about 10% faster.
- Fixed undo dropping a bake that is still running.
- Fixed grains shown as **Points** being white instead of the color of their material, also after **Export to Blender**.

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
