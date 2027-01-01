# Granularity in a browser

The sand of Granularity on WebGPU: nothing to install, no build step, no libraries. It needs a browser with WebGPU, such as a current Chrome, Edge or Safari.

```bash
python3 -m http.server 8765 --directory webgpu
```

Then open <http://localhost:8765>. Browsers only allow WebGPU on `localhost` and over https, so a phone needs the folder on a web server with https.

| Try this | Controls |
| --- | --- |
| Grab, push a ball or pour | **1**, **2** or **3**, then left-drag, or one finger |
| Orbit, pan or zoom | Right-drag, middle-drag or scroll, or two fingers to orbit and zoom |
| Adjust the height of the ball or stream | Scroll while holding the left mouse button |
| Pause, reset | **Space**, **R** |

## Sand on real surfaces

**AR** appears where the browser offers WebXR's `immersive-ar`, which is Chrome on Android with ARCore, and some headsets. Safari on iPhone and iPad doesn't; the app in `metal/` does this there. Look around until the net covers a table, then tap it. 1 m around that place is used. Keep a finger on it to pour. **Camera off** shows only the shape, without the room.

The shape comes from a mesh of the room, the depth camera, level planes, or a hit test, whichever the device has. Like WebGPU, it needs https or localhost.

The scene **Model** pours sand on a solid. **Open…** takes an OBJ or STL file, or drop one on the page. It stays on your computer. **Grab** moves the solid around. `Fluted.obj` is the one from `examples/`, under the same CC0 license.

`?scene=drop&grains=100000` picks the scene (`drop`, `column`, `wet`, `jelly`, `cloth`, `wall`, `flesh`, `mud`, `slime`, `snow`, `empty`, `model`) and the number of grains.

## What is here

| File | |
| --- | --- |
| `sim.js`, `sim.wgsl` | The solver of `src/sim.cu`: contacts, rolling, sticking, links, laws of materials, colliders, sleeping, neighbor lists |
| `skin.js`, `skin.wgsl`, `passes.js` | Smooth surfaces of solids, in place of their grains |
| `fluid.js`, `fluid.wgsl` | The smooth surface of mud |
| `scan.js`, `ar.js` | The shape of real surroundings, and AR through WebXR |
| `model.js` | Reads OBJ and STL files and measures the distances that keep grains out, in a worker |
| `render.js`, `render.wgsl`, `looks.wgsl` | The picture, from `shaders/` |
| `scenes.js`, `flesh.js` | The scenes, from `src/scene.cpp` and `metal/scenes.cpp` |
| `app.js`, `index.html` | Tools, camera and controls |
| `check.js` | Tests of the solver, which run in [Deno](https://deno.com) |

```bash
deno run -A --unstable-webgpu webgpu/check.js
```

Add the name of a test, such as `ball` or `cloth`, to run only that one, or `bench` to measure the speed.
