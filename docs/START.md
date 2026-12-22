# Get started with Granularity

## Run your first simulation

[Download Granularity for Windows](../README.md#download-the-alpha), extract the ZIP and double-click **Granularity.exe**.

- Press **2** and left-drag to push a ball through the sand.
- Press **3** and hold the left mouse button to pour. Scroll to change the height.
- Press **Space** to pause or resume, **R** to reset. [More controls](../README.md#try-the-standalone-app)

In a built-in scene, click **Grains**, type a particle count such as **300k** or **1.5M** and press **Enter** to restart. The arrow beside it lists common counts.

Large scenes play in slow motion so the view stays smooth. Close other graphics apps before loading tens of millions of grains. If a scene doesn't fit in graphics memory, it uses system RAM and plays much slower.

### Make a custom particle scene

1. Drag an OBJ or STL into Granularity. Try the [sample fountain](../examples/Fluted.obj) via **Download raw file**.
2. Select the mesh under **Objects** and set **Use as** to **Collider**. For the fountain, set the middle **Position** value to **0.55**.
3. Click **+ Emitter**, place it above the mesh and click **Simulate**. Adjust **Grains / sec** and **Spread** as it runs.

Choose **Source** to fill a closed mesh with particles or **Emitter** to release them from its surface.

### Save and resume a simulation

**Ctrl+S** saves the scene, meshes and current simulation state in one `.gran` file. Press **Ctrl+O** to reopen it, then **Space** to resume.

### Render a standalone simulation in Blender

1. Frame the shot and click **Export to Blender**.
2. Choose **Current frame** for a still. For an animation, choose where to start and set **Frames** and **FPS**.
3. Click **Export**, choose a filename, then click **Open in Blender**.
4. Press **F12** for a still or **Ctrl+F12** for the animation.

Keep the exported `.blend` and `.pc2` animation files together with their original names.

## Optional Blender add-on

[Install the add-on](../README.md#optional-blender-add-on) and save a new project.

1. Select the cube in Object Mode. In the 3D View, press **N**, open **Granularity** and click **Source**.
2. Set **Target particles** to **20,000** and choose **Objects → Add Floor Plane**.
3. Click **Simulate** for live playback. Choose **Spheres** to see round grains.
4. Click **Bake** to save the motion from the first frame. Save the project, then press **F12** to render.

Use **Playback → Play Full** to replay all baked particles.

### Export Alembic

Select a baked particle or effect object. Under **Granularity → Export**, choose **Alembic**, click **Export Alembic** and save the `.abc` file. Enable **Use scene frame range** to export a shorter clip. The file includes every particle even if you display fewer in the viewport.

### Materials

Expand the source under **Objects** to choose a simulation material. To edit color, select the baked particles and open **Material Properties**.

Dry sand is **Realistic** by default. Choose **Faster** next to **Dry sand** for slightly softer sand with half the physics steps. In Blender it's under **Simulation**.

Grains roll as well as slide. In the simulator's material settings, **Rolling resistance** controls how easily they roll. Higher values make steeper piles, and 0 makes grains roll like smooth beads. Grains inside solids and mud don't roll by themselves.

### Examples

Extract the [examples](../README.md#example-gallery). Open **Ready to play → Pour.blend** and press **Space**. Keep the `take` folder beside it. For an editable scene, open a project in **Sand** or **Experimental** and click **Simulate**.

## Move, update or uninstall

- **Moving a project** — Copy `sand_takes` or your custom cache along with the `.blend` file.
- **Windows** — Extract updates into a new folder. To uninstall, move out any saved projects and delete the app folder.
- **Blender** — Stop any bake and disable Granularity in **Preferences → Add-ons**. Use **Install from Disk** to update, then enable Granularity and restart Blender. Choose **Remove** to uninstall.

## Troubleshooting

| Problem | Fix |
| --- | --- |
| GPU or Vulkan error | Update your NVIDIA driver and restart Windows. |
| Out of GPU memory | Lower **Grains** in Granularity or **Target particles** in Blender. |
| Worker missing or outdated | Clear **Advanced worker override** in the add-on preferences. Run **Test Installation** from the gear menu. |
| Missing bake | Select the baked particles. In **Cache → Open a saved bake**, choose the matching `manifest.json` and click **Relink Cache**. |
