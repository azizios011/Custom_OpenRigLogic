# MHC Creator / RigLogic DNA Add-on (Blender 5.3 + UE 5.9 + Custom_OpenRigLogic)

Handoff summary for continuing work on the Blender 5.3 RigLogic / DNA / MetaHuman pipeline inside `C:\Repositories\Custom_OpenRigLogic`.

---

## 1. Environment & Paths

- **Fork Repo:** `C:\Repositories\Custom_OpenRigLogic` (branch `DEV-V1.0`, `RL_VERSION 13.5.2`)
- **Out-of-source Build:** `C:\Repositories\Custom_OpenRigLogic\build` (gitignored by `/build*`)
- **Toolchain used:** MSVC `14.44.35207` (VS 2022 BuildTools), Ninja, SWIG `4.5.1` (`C:\Users\azizh\Tools\swigwin-4.5.1\swig.exe`), CPython `3.13.13` (`C:\Users\azizh\AppData\Roaming\uv\python\cpython-3.13.13-windows-x86_64-none`)
- **Blender:** `5.3.0` (`C:\Program Files\Blender Foundation\Blender 5.3\blender.exe`, bundled Python `3.13.13`)
- **Blender Add-on Junction:**
  `%APPDATA%\Blender Foundation\Blender\5.3\scripts\addons\riglogic_dna` → `C:\Repositories\Custom_OpenRigLogic\blender_addon\riglogic_dna`
- **UE 5.9:** `C:\Users\azizh\Epic Games\UE_5.9\Engine\Binaries\Win64\UnrealEditor-Cmd.exe`
  *(Includes `MetaHumanCharacter` `.h`/`.cpp`/34 `.py` scripts, e.g. `test_conform_from_custom_mesh.py`, `examples\example_conform_from_custom_mesh.py`)*
- **UE Worker Project:** `C:\Users\azizh\OneDrive\Belgeler\Unreal Projects\Custom_MHC\Custom_MHC.uproject`
- **Sample UE 5.9 DNA (`MHC_Queen`):** `C:\Users\azizh\OneDrive\Belgeler\Blender Projects\MHC\MHC_Queen\{head.dna, body.dna, ExportManifest.json}`
- **User Blender Project:** `C:\Blender Projects\MHC DNA\MHC_Queen.blend`

---

## 2. Repo & Build Changes Already Completed

1. **`python\riglogic\RigLogic.i`:** Fixed SWIG `4.5.1` build error (`SWIG_EXPAND_AND_QUOTE_STRING` missing) by defining `RL_SWIG_STR_IMPL` / `RL_SWIG_STR` for `PYDNA_SWIG_TYPE_TABLE`.
2. **Built Python 3.13 bindings** (`py3dna` + `py3riglogic`) and copied runtime artifacts into `blender_addon\riglogic_dna\lib\` (gitignored in `.gitignore`):
   - `dna.py`, `_py3dna13_5_2.pyd`
   - `riglogic.py`, `_py3riglogic13_5_2.pyd`
3. **Key recent commits on `DEV-V1.0`:**
   - `f9658f8` — Fix SWIG 4.5 stringify macro in `RigLogic.i` and add Blender 5.3 DNA/RigLogic panel
   - `58fa398` — Stop tracking generated SWIG wrappers in `blender_addon/riglogic_dna/lib`
   - `28da8f3` — Fix anatomical L/R axis mapping and add Head/Body dual-path DNA import
   - `7d65fa1` — Add MHC Creator workspace, Head/Body DNA workflow, and UE 5.9 headless conform bridge
   - `f63ff5e` — Align UE 5.9 portrait camera conversion to `+Y` MetaHuman forward axis

*(Note: later changes in `body_landmarks.py`, `mesh_fitter.py`, `ui_panel.py`, `__init__.py`, `ue_conform_bridge.py`, `ue_conform_worker.py` may still need committing — check `git status -sb`.)*

---

## 3. Add-on Architecture (`blender_addon\riglogic_dna\`)

- **`dna_loader.py`** *(DNA reading only — strictly read-only `AccessMode_Read`)*:
  - Reads DNA descriptor metadata (`2.5` / `2.8`), units, `CoordinateSystem`, `RotationSequence`, `RotationSign` (`.x/.y/.z`), `FaceWindingOrder`, and counts.
  - Explicit Blender conversion: `Direction_left -> (+1,0,0)`, `Direction_right -> (-1,0,0)`, `Direction_up -> (0,0,+1)`, `Direction_front -> (0,-1,0)`, `cm -> 0.01 m`. Gives `det = +1.0` and `flip_winding = False` for MetaHuman `X:left Y:up Z:front`.
- **`mesh_builder.py`**:
  - Imports Head & Body DNA into shared `RL_<CharacterName>` collection using `bpy.data` (`from_pydata`, UVs, custom split normals, skin weights by joint name, NumPy + `foreach_set` shape keys).
  - `attach_head_to_body()` adds `RL_AttachToBody` (`COPY_TRANSFORMS` on matching root bone `spine_04`).
- **`riglogic_runtime.py`** *(RigLogic runtime only)*:
  - Evaluates `RigLogic` + `RigInstance`, combining `rl.getNeutralJointValues() + ri.getJointOutputs()` (`jointDeltas`) relative to neutral pose (`matrix_basis = M_local_rest^-1 @ M_local_eval`).
  - Auto-resolves parent armature when a child mesh is selected (`resolve_rig_armature`), and auto-switches to `RAW` when `gui_control_count == 0` (such as `body.dna`).
- **`workspace_setup.py`**:
  - Pure-Python **`MHC Creator`** workspace (`65 mm` lens, `0.005–100 m` clip, Studio cavity shading, decluttered overlays, `RigLogic` N-panel open).
  - `RIGLOGIC_PT_dna_import` auto-appears when the viewport has no meshes/armatures and hides once loaded (with `Show DNA Importer` toggle).
- **`body_landmarks.py`**:
  - NumPy geometric detector for 22 anatomical body landmarks on standing bipeds (slim or bulky).
  - Creates editable `LM_*` Empty markers in `RL_Landmarks` and draws `gpu` (`UNIFORM_COLOR`) + `blf` X-ray viewport overlay.
  - Maps 13 key surface landmarks to verified non-null UE 5.9 `SKM_Body` preset indices (`< 30,455`) from `get_preset_body_key_points()`.
- **`mesh_fitter.py`**:
  - 3-column non-destructive stage: **Left** (`RL_Fitted_<Name>`) | **Center** (`RL_MHC_Queen`) | **Right** (`RL_CustomMeshes` `CustomMesh_001`..).
  - `Keep DNA Height` normalizes target silhouette/landmarks to `MHC_Queen` height.
  - 21-landmark biharmonic RBF (`reg=2e-4`) + `BVHTree` normal ray-cast/nearest surface fit + Taubin smoothing (`Surface Fit`, `Smooth`, smooth hand protection ramp `0.76..0.94`).
  - Non-destructive neck-plane separation (`neck_base.z`) + `Body Only` uniform `neck_01` head similarity fit + lower chest/shoulder cape drape (`_drape_head_cape_to_body`) across all 9 head meshes & head bones while preserving spherical eyes and shape keys.
- **`ue_conform_bridge.py` + `ue_conform_worker.py`**:
  - Calls `UnrealEditor-Cmd.exe -nullrhi -nosplash -unattended -nop4` on `Custom_MHC.uproject`.
  - Exports FBX centered via `rl_origin_offset` (`axis_forward='X', axis_up='Z'`), renders optional portrait PNG (`COMBINED` mode), runs `conform_to_target_meshes`, exports `*_Posed.dna` + `*_Head.dna` / `*_Body.dna` into a new versioned folder (`<Name>_v001`), cleans `/Game/_RLBridgeTmp/`, and exits so UE frees RAM.

---

## 4. What Is Verified vs. Not Yet Verified

### Verified (Headless Blender 5.3.0 & UE 5.9)
- `py3dna` + `py3riglogic` SWIG capsule bridge (`CAPSULE_BRIDGE_OK`, format `2.8`, `RL 13.5.2`).
- `MHC_Queen` Head (`2.5`, 870 joints, 9 LOD0 meshes, 737 non-Basis shape keys) + Body (`2.8`, 342 joints, 1 LOD0 mesh) import in `4.63 s`, `det=1.0`, `flip_winding=False`, `neutral err = 2e-07`, source `.dna` SHA-256 unchanged.
- `MHC Creator` workspace creation + empty-viewport `poll()` logic.
- Side-by-side custom mesh import (`CustomMesh_001`..), 22-landmark detection (`0` NaNs), and `rl_origin_offset` recentering.
- Pure-Blender `mesh_fitter` on full-head bulky target (`FULL_HEAD_BODY_FIT_PASS`: `7.72 s`, `HEAD_WIDTH_M = 0.281`, `eye ratio ~1.01`, `737` shape keys preserved, body mean error `24.32 mm -> 7.45 mm`).
- Headless UE 5.9 `BODY_ONLY` conform round-trip (`SmokeBody_v001_Body.dna`: `4,640,455` bytes, `exit_code=0`). Peak UE RAM was `~5.9 GB` while running (96% system RAM in Task Manager), released on exit.

### Not Yet Verified / Known Caveats
1. **Latest `mesh_fitter.py` head fix (`_drape_head_cape_to_body`) in live GUI:** Verified headlessly on a synthetic full-head bulky mesh; still needs visual inspection on the user's real Hulk `.glb` in Blender 5.3.
2. **UE 5.9 `COMBINED` mode & `key_point_targets`:** `BODY_ONLY` without pinned keypoints passed end-to-end; `COMBINED` portrait back-projection (`yaw=-90`, `+Y` UE forward) and `key_point_targets` pins have not yet been run live against UE 5.9. *(Note: `SKM_Body` vertex `3847` (`P18`) sits at `[10.56, -7.62, 128.12]` cm off-center vs centered `neck_base` — uncheck `Use in Solve` if a UE solve pulls the neck sideways.)*
3. **Pure-Blender fit does NOT write a new `.dna`:** `Create Adjusted DNA Mesh (Left)` fits Blender meshes/armatures only; writing updated neutral joints/meshes back to `.dna` via `dna.BinaryStreamWriter` (or running `Match Against MetaHuman (UE)`) is needed for a new `.dna` file.
4. **Stride-10 Quaternion RigLogic mode:** Updated to match `examples/Advanced.cpp` (`q_bind * q_delta`), not live-tested (default is stride-9 Euler).
5. **Textures & Materials:** `MHC_Queen/ExportManifest.json` lists `Maps/` and `Masks/`; material/texture loading in Blender is not implemented yet.
6. **`verify_addon_bg.py`:** Contains local `OneDrive` test paths — keep local or parameterize before pushing.

---

## 5. Recommended Next Steps

1. Test the updated `Create Adjusted DNA Mesh (Left)` on the Hulk `.glb` in Blender 5.3 UI and visually verify the head/neck seam and hands.
2. Commit pending add-on updates with DCO sign-off (`git commit -s`).
3. Pick next feature:
   - **DNA Exporter from Fitted Mesh** (write `FitBody` / `FitHead` neutral poses & vertices to a new versioned `.dna` via `py3dna` keeping RigLogic compatibility).
   - **Materials/Textures Auto-Setup** from `ExportManifest.json` (`Maps/`, `Masks/`, animated wrinkle maps).
   - **Leaner UE 5.9 Worker `.uproject`** (strip non-character plugins to cut the `~5.9 GB` UE headless RAM usage) + live `COMBINED` / `key_point_targets` test.