# Fusion to Gazebo: SUPERNOVA model

Regenerates [`aircraft/vehicles/supernova`](/simulation/simulation_resources/aircraft/vehicles/supernova) from the
`SUPERNOVA-FRAME_CBR2026` Fusion design. Fusion's exporters work in the design's units and Y-up frame, so the bodies
are dumped raw and converted here, explicitly: cm to m, Fusion (X forward, Y up, Z right) to Gazebo (X forward,
Y left, Z up), with the origin at the centre of the four motor axes, at the flight controller board height.

The scripts use only the Python standard library, so Fusion's bundled interpreter runs them
(`%LOCALAPPDATA%\Autodesk\webdeploy\production\<build>\Python\python.exe`).

1. Copy `SupernovaExport/` to `%APPDATA%\Autodesk\Autodesk Fusion 360\API\Scripts\`, open the design, press
   `Shift+S` and run `SupernovaExport`. Choose an empty folder: it gets `bodies/*.stl` and `manifest.json`.
2. Meshes and mass properties (`<dump>/derived.json`):

   ```
   python supernova_meshes.py <dump> simulation/simulation_resources/aircraft/vehicles/supernova/meshes
   ```

3. Model (rotor poses, inertia and propulsion model):

   ```
   python supernova_sdf.py <dump>/derived.json simulation/simulation_resources/aircraft/vehicles/supernova/model.sdf
   ```

4. Optional check of scale and orientation (top, side and front views, 10 cm ticks in red):

   ```
   python render_views.py simulation/simulation_resources/aircraft/vehicles/supernova views.png
   ```

Hardware data lives in the scripts: real component masses in `supernova_meshes.py` (the CAD's materials are not
physical), and the propulsion model in `supernova_sdf.py` (full-throttle thrust from the hover throttle learned on the
real vehicle, `MOT_THST_HOVER` 0.207, at the computed all-up weight). Body and component names
(`ARM-ASM:N`, `Motor MN3110`, `Intel Realsense D435:1`, ...) are matched by prefix: rename them in both places.
