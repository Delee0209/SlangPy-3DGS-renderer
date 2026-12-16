# SlangPy-3DGS-renderer

![未命名](https://hackmd.io/_uploads/rk0E-5y-mg.jpg)

- A real-time viewer for 3DGS scene implemented in python with SlangPy and Slang shaders
- shader implementation and pipeline setup heavily inspired by [3D Gaussian Splatting in a Weekend](https://bfeldman.me/3dgs-weekend/?via=dailydev)
### Controls
- `w`,`a`,`s`,`d` for camera movement, `e`,`q` for moving up and down.
- `1` output the current frame to `tev` (do note that `tev` needs to be pre-opened!)
- `2` save current frame to `../captured/screenshot.png`
- `esc` for closing the app

## Dependencies
- Python >= 3.9
- SlangPy `pip install slangpy`
- NumPy `pip install numpy`
- gsply `pip install gsply`
- imgui_bundle `pip install imgui_bundle`

## Run Program
- **Gaussian Splatting Renderer** - rendering the full 3DGS
  - execute `GaussianSplattingRenderer.py` in CMD (`python GaussianSplattingRenderer.py`)
  - then input the path of the `.ply` file
- **Point Cloud Renderer** - debug renderer only draw the centroid of each gaussian and the color from SH coefficient
  - execute `PointCloudRenderer.py` in CMD (`python PointCloudRenderer.py`)
  - then input the path of the `.ply` file
