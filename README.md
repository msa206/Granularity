<h1 align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/images/granularity.jpg">
    <img src="docs/images/granularity.gif" width="100%" alt="Granularity — A turquoise ball punches through a wall, sending thousands of golden grains across the floor.">
  </picture>
</h1>

<p align="center">
  <strong>Windows app</strong> &nbsp;
  <a href="https://github.com/msa206/Granularity/releases/download/v0.3.5/Granularity-Windows.zip">NVIDIA GPU</a> &nbsp;·&nbsp;
  <a href="https://github.com/msa206/Granularity/releases/download/v0.3.5/Granularity-Windows-AMD.zip">AMD GPU</a><br>
  <strong>Blender add-on</strong> &nbsp;
  <a href="https://github.com/msa206/Granularity/releases/download/v0.3.5/Granularity-Blender.zip">NVIDIA GPU</a> &nbsp;·&nbsp;
  <a href="https://github.com/msa206/Granularity/releases/download/v0.3.5/Granularity-Blender-AMD.zip">AMD GPU</a><br>
  <a href="https://github.com/msa206/Granularity/releases/download/v0.3.5/Granularity-Examples.zip">Example projects</a> &nbsp;·&nbsp;
  <a href="docs/START.md">Guide</a> &nbsp;·&nbsp;
  <a href="https://discord.gg/QgPYdscAg8"><img src="https://img.shields.io/badge/Discord-Join-5865F2?logo=discord&logoColor=white" alt="Join the Discord" align="absmiddle"></a>
</p>

**Granularity** is a free, open-source particle simulator for Windows that runs on your NVIDIA or AMD graphics card. Pour sand over a model, catch it in cloth or smash through a wall.

## Download the alpha

Granularity 0.3.5 requires 64-bit Windows and a current graphics driver. Choose the version for your graphics card.

| | NVIDIA GPU | AMD GPU |
| --- | --- | --- |
| **Windows app** | [Granularity-Windows.zip](https://github.com/msa206/Granularity/releases/download/v0.3.5/Granularity-Windows.zip) | [Granularity-Windows-AMD.zip](https://github.com/msa206/Granularity/releases/download/v0.3.5/Granularity-Windows-AMD.zip) |
| **Blender add-on** | [Granularity-Blender.zip](https://github.com/msa206/Granularity/releases/download/v0.3.5/Granularity-Blender.zip) | [Granularity-Blender-AMD.zip](https://github.com/msa206/Granularity/releases/download/v0.3.5/Granularity-Blender-AMD.zip) |
| **Works with** | GeForce GTX 16, RTX 20 or newer | Radeon RX 5000 or newer |

If something goes wrong with the AMD version, please [report it](https://github.com/msa206/Granularity/issues/new) with the name of your card.

Extract the ZIP and double-click **Granularity.exe**. Press **2** and left-drag to push a ball through the sand.

## Try the standalone app

To try the banner simulation, set **Preset** to **Wall shatter** and pause with **Space**. Click **Grains**, enter **1.2M** and press **Enter**. Select **World** on the left, set **Gravity** to **4.8** and press **Space** to play.

![Granularity running Cloth catches sand, one of eight built-in scenes, with its Scene and Properties panels](docs/images/windows.png)

| Try this | Controls |
| --- | --- |
| Grab, push a ball or pour | **1**, **2** or **3**, then left-drag |
| Orbit, pan or zoom | Right-drag, middle-drag or scroll |
| Go back to an earlier moment | Drag along the **Timeline**, or press **,** and **.** |
| Adjust the height of the ball or stream | Scroll while holding the left mouse button |
| Choose a particle count | Click **Grains**, type a number such as **300k** or **1.5M** and press **Enter** |

### From your model to a Blender render

| Granularity · live emitter | Blender · finished shot |
| --- | --- |
| ![A stream of sand splits over a fluted mesh in Granularity](docs/images/emitter.png) | ![The same particles rendered in Cycles with a glazed pedestal and studio lights](docs/images/fountain.jpg) |

Drag an OBJ or STL into Granularity and set **Use as** to **Collider**. Choose **Add → Emitter**, position it above the mesh and click **Simulate**. Use **File → Export to Blender** to render the shot.

[Try the fountain mesh](examples/Fluted.obj) · [Build a custom scene](docs/START.md#make-a-custom-particle-scene) · [Render an animation](docs/START.md#render-a-standalone-simulation-in-blender)

## Optional Blender add-on

Download the add-on for your [NVIDIA GPU](https://github.com/msa206/Granularity/releases/download/v0.3.5/Granularity-Blender.zip) or [AMD GPU](https://github.com/msa206/Granularity/releases/download/v0.3.5/Granularity-Blender-AMD.zip). It works with Blender 4.5 LTS or 5.2 on Windows.

### Make your first Blender simulation

1. In **Edit → Preferences → Add-ons**, open the top-right menu and choose **Install from Disk**. Select the downloaded ZIP directly and enable **Granularity**.
2. Select the default cube. In the 3D View, press **N** and choose **Granularity → Source**.
3. Click **Objects → Add Floor Plane**, then **Simulate**.

[Bake and render in Blender](docs/START.md#optional-blender-add-on)

![The Blender sidebar with a cube of sand collapsing onto a plane](docs/images/blender.png)

### Example gallery

Extract [Granularity-Examples.zip](https://github.com/msa206/Granularity/releases/download/v0.3.5/Granularity-Examples.zip). With the add-on enabled, open a project and click **Simulate**. To render, click **Bake** and press **F12**.

| <picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/images/dry-sand-pour.jpg"><img src="docs/images/dry-sand-pour.gif" alt="Golden grains tumble down a teal ramp and pile up on the floor."></picture> | <picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/images/footprint.jpg"><img src="docs/images/footprint.gif" alt="A stamp presses into damp sand and lifts away, leaving a heel, an arch and five toe marks."></picture> |
| --- | --- |
| **Dry sand pour** | **Footprint** |

| <picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/images/column-collapse.jpg"><img src="docs/images/column-collapse.gif" alt="A striped sand tower collapses, spreading its layers into a low mound."></picture> | <picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/images/ball-drop.jpg"><img src="docs/images/ball-drop.gif" alt="A teal ball drops into a bed of sand and bounces back up."></picture> | <picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/images/sticky-sand.jpg"><img src="docs/images/sticky-sand.gif" alt="An amber ball pushes through a mound of damp sand."></picture> |
| --- | --- | --- |
| **Column collapse** | **Ball drop** | **Sticky sand** |

#### Experimental materials

| <picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/images/breaking-wall.jpg"><img src="docs/images/breaking-wall.gif" alt="A ball punches through a red and gold wall, scattering fragments toward the camera."></picture> | <picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/images/jelly-drop.jpg"><img src="docs/images/jelly-drop.gif" alt="A soft pink cube bends around a sphere and tumbles onto the floor."></picture> | <picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/images/fabric-drape.jpg"><img src="docs/images/fabric-drape.gif" alt="A blue sheet of linked beads folds over an orange sphere."></picture> |
| --- | --- | --- |
| **Breaking wall** | **Jelly drop** | **Fabric drape** |

Gallery shots use Blender Cycles, custom lighting and slow motion.

Open **Ready to play → Pour.blend** and press **Space** to play the baked demo. Keep the **take** folder beside it. Press **F12** at [frame 11](docs/images/first-pour.png) to render.

## Help and feedback

[Artist guide](docs/START.md) · [Troubleshooting](docs/START.md#troubleshooting) · [Report a bug](https://github.com/msa206/Granularity/issues/new) · [Discussions](https://github.com/msa206/Granularity/discussions) · [Discord](https://discord.gg/QgPYdscAg8) · [Contribute](CONTRIBUTING.md)

## License

Granularity uses [GPL-3.0-only](LICENSE) with a [limited linking permission](LICENSING.md#additional-permission-under-gnu-gpl-version-3-section-7) for the Windows app and worker. You can use it for paid work and keep your original scenes and renders private. The [example assets](examples/CC0-1.0.txt) are CC0. Use them in your own projects without credit.

[Matching source](https://github.com/msa206/Granularity/releases/download/v0.3.5/Granularity-Source.tar.gz) · [Third-party notices](THIRD_PARTY.txt)
