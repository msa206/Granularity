# Get started with Granularity

## Run your first simulation

[Download Granularity for Windows](../README.md#download-the-alpha) for your NVIDIA or AMD graphics card, extract the ZIP and double-click **Granularity.exe**.

- Press **2** and left-drag to push a ball through the sand.
- Press **3** and hold the left mouse button to pour. Scroll to change the height.
- Double-click a slider to type an exact value.
- Press **Space** to pause or resume, **R** to reset. [More controls](../README.md#try-the-standalone-app)

The **Scene** panel on the left lists the scene, its materials, **World** and **View**. Click one to change its settings in **Properties** on the right. The mouse tools are above the 3D view and the **Timeline** is below it.

Drag a panel by its tab to move it, or drag its edge to resize it. **View → Reset layout** puts everything back.

In a built-in scene, click **Grains** in Properties, type a particle count such as **300k** or **1.5M** and press **Enter** to restart. The arrow beside it lists common counts.

Set **Preset** to **Flesh ripping** to watch clamps tear a slab of meat apart. **Pull speed** sets how fast they move.

To see mud, jelly, cloth, brick or flesh as smooth surfaces instead of grains, click **Surfaces** above the 3D view. The physics stay the same.

For millions more grains at little cost, select the scene name in the **Scene** panel and raise **Upres** in **Properties**. It's just below **Grains** in built-in scenes or **Particle limit** in custom scenes.

Upres can draw up to 1,000 small grains per simulated grain, with a limit of 20 million in total. Grains deep inside a pile stay whole. **Shown as** tells you how many grains Granularity draws. The physics stay the same, so raise **Grains** if you need finer detail in how the sand moves.

Scenes too heavy for real time play in slow motion so the sand moves smoothly. Close other graphics apps before loading tens of millions of grains. If a scene doesn't fit in graphics memory, it uses system RAM and plays much slower.

### Run on a computer with less memory

Use **View → Low memory mode** in the top menu to switch it on or off. The checkmark shows when it's on. By default, Granularity turns it on with 4 GB or less of graphics memory, 8 GB or less of RAM, or less than 3 GB free in either. Granularity remembers an override on this PC. Switching back to the detected setting restores automatic selection.

Turning it on reduces shadow resolution right away and limits the timeline to a quarter of available RAM, up to 512 MB. Older frames may disappear sooner as you simulate. Switching modes keeps your current scene, playhead, grain count and render scale.

For the full savings, choose **File → New** after saving your work. New projects in Low memory mode start with 50,000 grains and smaller drawing buffers. If the starting scene still won't fit at launch, Granularity tries 10,000 grains. Both modes start at 1.0× render scale. For smoother playback, try lowering **View → Drawing → Render scale** to 0.75×. To force Low memory mode for one launch, run `Granularity.exe --low-memory 1` from the extracted folder.

### Go back in time

The **Timeline** keeps every frame that has been simulated. Drag along it to see an earlier moment, or press **,** and **.** to go one frame back or forward. **Home** goes to the first frame and **End** to the newest one.

- **Bake** simulates the rest of the shot as fast as your PC can, then you can play it smoothly. Use it for scenes that are too heavy for real time. The number beside the frame sets how long the shot is, 60 frames for each second.
- **Speed** also slows down frames that are already there. The clock button holds playback on a frame.
- Orange bars show when links broke. The gray area shows how many grains were moving.

Earlier frames are for watching. The mouse tools and settings work on the newest frame, and the simulation goes on from there. **Reset** starts over and forgets the frames.

Frames stay in system RAM, about 9 MB for each one with a million moving grains. Grains at rest take almost none. When it gets too much, the oldest frames go. They aren't saved with the project.

### Make a custom particle scene

1. Drag an OBJ or STL into Granularity. Try the [sample fountain](../examples/Fluted.obj) via **Download raw file**.
2. In Properties, set **Use as** to **Collider**. For the fountain, set the middle **Position** value to **0.55**.
3. In the Scene panel, choose **Add → Emitter**. Place it above the mesh and click **Simulate**. Adjust **Grains / sec** and **Spread** as it runs.

Choose **Source** to fill a closed mesh with particles or **Emitter** to release them from its surface.

### Save and resume a simulation

**Ctrl+S** saves the scene, meshes and current simulation state in one `.gran` file. Press **Ctrl+O** to reopen it, then **Space** to resume. **Ctrl+N** starts over with a new project.

### Render a standalone simulation in Blender

1. Frame the shot and choose **File → Export to Blender**.
2. Choose **Current frame** for a still. For an animation, choose where to start and set **Frames** and **Frames per second**.
3. Click **Choose file and export**, name the file, then click **Open in Blender**.
4. Press **F12** for a still or **Ctrl+F12** for the animation.

If you see surfaces in Granularity, they come along as meshes with ready-made materials. To change one's color, edit the **Color** node of its material.

If **Upres** is on, the export has the small grains. The export window shows how big an animation will get, about 25 MB per frame for a million of them.

An animation has a `.pc2` file for its grains, a `.usdc` file for surfaces and upres, or both. Keep them beside the `.blend` with their original names.

## Optional Blender add-on

[Install the add-on](../README.md#optional-blender-add-on) and save a new project.

1. Select the cube in Object Mode. In the 3D View, press **N**, open **Granularity** and click **Source**.
2. Set **Target particles** to **20,000** and choose **Objects → Add Floor Plane**.
3. Click **Simulate** for live playback. Choose **Spheres** to see round grains.
4. Click **Bake** to save the motion from the first frame. Save the project, then press **F12** to render.

Use **Playback → Play Full** to replay all baked particles.

### Get more grains with upres

Raise **Upres** to show and render many small grains in place of each baked one. At 100, a bake of 10,000 grains looks like a million. It works on finished bakes and doesn't change them.

Your graphics card makes the small grains for each frame, which takes a fraction of a second. If it can't, the processor does and the panel tells you why. That looks the same but is slower. It happens without a supported graphics card, or if a collider changes its shape.

The small grains follow the baked ones, so the shape and motion of a pile stay the same. Bake more grains if you need finer detail in how it moves. The most is 1,000 for each grain and 20 million in total.

The viewport shows fewer of them if there are too many to stay smooth, mostly while an animation plays. Renders and exports always contain all of them.

### Surfaces

Set **Show** to **Surfaces** to see solids, cloth and mud as smooth meshes instead of grains. Granularity makes them for the current bake and every new one. You can switch back to **Grains** at any time.

Any material works on these meshes. Objects keep their own, and those without one get a ready-made material whose color you can change under **Surfaces**.

Turn on **Surface** under **Objects** to wrap other sources too. If mud looks too bumpy or too soft, adjust **Smoothness** and **Face size** under **Surfaces** and click **Make Surfaces Again**. The motion stays the same.

### Tear something apart

1. Select a mesh, open the menu beside **Collider** and choose **Linked Solid**. Set **Material** to **Flesh**.
2. Click **Add Grips**. They hold both ends of the mesh and pull them apart during the shot.
3. Set **Show** to **Surfaces** for smooth flesh and click **Bake**.
4. For blood, open **Effects**, choose **Droplets** and click **Rebuild Effects**.

Grips are ordinary meshes. Move, scale and animate them to pull, twist or lift any solid or cloth. For flesh, **Skin** sets where it has skin and fat.

### Export Alembic

Select a baked particle or effect object. Under **Granularity → Export**, choose **Alembic**, click **Export Alembic** and save the `.abc` file. Enable **Use scene frame range** to export a shorter clip. The file includes every particle even if you display fewer in the viewport, and the surfaces while they are shown. With **Upres** on, it has the small ones, so check the size per frame under **Export** first.

### Materials

Expand the source under **Objects** to choose a simulation material. To edit color, select the baked particles and open **Material Properties**.

Dry sand is **Realistic** by default. Choose **Faster** next to **Dry sand** for slightly softer sand with half the physics steps. In Blender it's under **Simulation**.

Grains roll as well as slide. In the simulator's material settings, **Rolling resistance** controls how easily they roll. Higher values make steeper piles, and 0 makes grains roll like smooth beads. Grains inside solids and mud don't roll by themselves.

For mud, choose the **Mud** preset and select **Mud** in the Scene panel. **Thickness** is the stress it takes to make the mud flow. At 100 Pa it runs out into a wide puddle, at 1,000 Pa it slumps into a mound and at 5,000 Pa a block bulges but stays up. Very runny mud doesn't spread as thin as the real thing.

### Examples

Extract the [examples](../README.md#example-gallery). Open **Ready to play → Pour.blend** and press **Space**. Keep the `take` folder beside it. For an editable scene, open a project in **Sand** or **Experimental** and click **Simulate**.

## Move, update or uninstall

- **Moving a project** — Copy `sand_takes` or your custom cache along with the `.blend` file.
- **Windows** — Extract updates into a new folder. To uninstall, move out any saved projects and delete the app folder.
- **Blender** — Stop any bake and disable Granularity in **Preferences → Add-ons**. Use **Install from Disk** to update, then enable Granularity and restart Blender. Choose **Remove** to uninstall.

## Troubleshooting

| Problem | Fix |
| --- | --- |
| No NVIDIA GPU or no AMD GPU found | Get [the version for your graphics card](../README.md#download-the-alpha). NVIDIA and AMD have separate downloads. |
| GPU or Vulkan error | Update your graphics driver and restart Windows. |
| Crashes on an AMD graphics card | Install the latest AMD Software: Adrenalin Edition. The drivers from January to March 2026 can crash if your PC has a Radeon card and a Ryzen processor with graphics. |
| Out of memory on startup | Close other apps and start Granularity by itself. To try a small scene without recording the timeline, run `Granularity.exe --low-memory 1 --grains 10000 --timeline 0` from Command Prompt in the extracted folder. |
| Out of GPU memory | Lower **Grains** in Granularity or **Target particles** in Blender. |
| Worker missing or outdated | Clear **Advanced worker override** in the add-on preferences. Run **Test Installation** from the gear menu. |
| Missing bake | Select the baked particles. In **Cache → Open a saved bake**, choose the matching `manifest.json` and click **Relink Cache**. |
