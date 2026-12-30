# SlangPy-3DGS-renderer

![未命名](https://hackmd.io/_uploads/rk0E-5y-mg.jpg)

- A real-time viewer for [3DGS](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) scene implemented in python with [SlangPy](https://slangpy.shader-slang.org/en/latest/) and [Slang](https://shader-slang.org/) shaders
- shader implementation and pipeline setup heavily inspired by [3D Gaussian Splatting in a Weekend](https://bfeldman.me/3dgs-weekend/?via=dailydev)
### Controls
- `w`,`a`,`s`,`d` for camera movement, `e`,`q` for moving up and down.
- hold `left-shift` to sprint
- `1` output the current frame to `tev` (do note that `tev` needs to be pre-opened!)
- `2` save current frame to `./captured/screenshot.png`
- `esc` for closing the app

## Dependencies
- Python >= 3.9
- SlangPy `pip install slangpy`
- NumPy `pip install numpy`
- gsply `pip install gsply`
- imgui_bundle `pip install imgui_bundle`

## Run Program
### **3D Gaussian Splatting**
- **Rasterized Splatting Renderer**
  - rendering the full 3DGS with rendering pipeline using back-to-front sorting and alpha-blending
  - execute `RasterizedSplattingRenderer.py` in CMD (`python RasterizedSplattingRenderer.py`)
    - then input the path of the `.ply` file
  - `TODO` - add GPU Frustum Culling and GPU Radix Sorting
- **Stochastic Splatting Renderer**
  - rendering the full 3DGS with stochastic transparency ([StochasticSplat](https://ubc-vision.github.io/stochasticsplats/)) and GPU Frustum Culling
  - execute `StochasticSplattingRenderer.py` in CMD (`python StochasticSplattingRenderer.py`)
    - then input the path of the `.ply` file
- **Compute Splatting Renderer**
  - rendering the full 3DGS with compute pipeline using front-to-back sorting
  - still experimental and really inefficient (not recommend testing it out "yet"), the goal is to create pipeline similar to the original 3DGS CUDA implementation
  - execute `ComputeSplattingRenderer.py` in CMD (`python ComputeSplattingRenderer.py`)
    - then input the path of the `.ply` file
  - `TODO` - add Tiled Binning, GPU Frustum Culling and GPU Radix Sorting
### **Debug View**
- **Point Cloud Renderer**
  - debug renderer only draw the centroid of each gaussian and the color from SH coefficient
  - execute `PointCloudRenderer.py` in CMD (`python PointCloudRenderer.py`)
    - then input the path of the `.ply` file

## TODO
- Priority - **Implement GPU Radix Sorting**, replace CPU preprocess completely
- Implement [Gaussian Point Splatting](https://jorisar.nl/gaussian_point_splatting/)
- Implement both [3D Gaussian Ray Tracing](https://gaussiantracer.github.io/) and [3D Gaussian Unscented Transform](https://research.nvidia.com/labs/toronto-ai/3DGUT/)
  - potential hybrid rendering pipeline ([3DGRUT](https://github.com/nv-tlabs/3DGRUT))
