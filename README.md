# SlangPy-3DGS-renderer

![未命名](https://hackmd.io/_uploads/rk0E-5y-mg.jpg)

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
