# NanoMaps V2

NanoMaps is a local browser simulator for topology-aware nanorobot localization in branching vasculature. It combines an interactive Three.js vascular scene, a particle-filter localization model, nanobot swarm delivery, imaging dropout, and organ clearance outcomes.

## Run locally

```bash
npm install
npm run dev
```

Then open:

```text
http://127.0.0.1:5173/
```

## V2 vascular engines

The `V2` branch adds a clean-room vascular modeling layer inspired by open-source vascular tooling:

- `svVascularize-style hemodynamic tree`: procedural arterial graph with Murray-law radii, terminal demand, pressure drops, wall-shear indices, and flow-derived speeds.
- `VascuSynth-style terminal growth`: dense synthetic terminal growth biased by target/tissue demand.
- `VMTK-style centerline graph`: smoothed centerline-like graph with collateral edges.
- `Curated NanoMaps demo graph`: the original hand-authored challenge maps.

These engines feed the same NanoMaps TAPF localization and 3D rendering stack through a common graph interface: `nodes`, `edges`, `radius`, `flow`, `pressureDrop`, `wallShear`, `target`, and `microVessels`.

## Reference inspirations

The implementation is not copied from these projects; it mirrors concepts relevant to NanoMaps:

- SimVascular/svVascularize for vascular generation and hemodynamic simulation structure.
- vmtk/vmtk for centerline and bifurcation geometry thinking.
- megdec/vascularmd for centerline-to-surface vascular modeling ideas.
- INSIGNEO/openBF for one-dimensional blood-flow variables.
- sfu-mial/VascuSynth for synthetic vascular tree generation and terminal demand maps.

## Main files

- `src/app.js`: simulator, controls, 2D/3D renderers, TAPF logic, swarm transport.
- `src/vascular-models.js`: V2 procedural vascular engines and flow solver.
- `src/sources.js`: source map for local references and public links.
- `styles/main.css`: app layout and responsive UI.
- `server.js`: minimal local static server.
