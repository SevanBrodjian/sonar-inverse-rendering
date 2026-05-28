# Single-View Seafloor Recovery from Imaging Sonar via Differentiable Rendering

Code for our CVPR 2026 workshop paper. We recover bathymetry from a single forward-looking sonar image in under 30 seconds by fitting an explicit height field through a differentiable sonar renderer. Training-free.

<p align="center">
  <big>[<a href="https://arxiv.org/abs/2605.24195"><b> Paper </b></a>]</big> &nbsp;&nbsp;&nbsp;&nbsp; <big>[<a href="https://go.sevanb.net/r/sonar-rendering/"><b> Project page </b></a>]</big>
</p>

<p align="center">
  <img src="demo/sphere_fitting_animation.gif" alt="Differentiable sphere fitting" width="600"/>
</p>

## Project layout

The core of the project is `sonar_rendering/`, a PyTorch implementation of the differentiable forward sonar model. It renders any object that exposes the right intersection logic. We include differentiable spheres, planes, and the polar seafloor used in the paper.

- `sonar_rendering/` core renderer, scene, and object types
- `demo/` notebooks for fitting spheres, ARIS frames, and dataset samples
- `BathCNN/` the U-Net baseline from the paper
- `scripts/` full evaluation, dataset generation, and ablations
- `datasets/`, `example_cnn_checkpoints/`, `example_kenai_lb.aris` data dropped at the repo root after download

## Data

Download `datasets.zip`, `example_cnn_checkpoints.zip`, and `example_kenai_lb.aris` from [this drive folder](https://drive.google.com/drive/folders/1EeHSTYv3FzaKsrL78H0Ne0pKvKDLC0C0?usp=sharing). Extract the two zips at the repo root so you end up with `datasets/`, `example_cnn_checkpoints/`, and `example_kenai_lb.aris` sitting next to this README.

## Setup

```bash
bash setup_env.sh
source .venv/bin/activate
```

The script creates a venv in `.venv/`, installs PyTorch (CUDA 12.8 wheels by default, or pass `--cpu` for CPU-only), and installs `sonar_rendering` in editable mode. Requires Python 3.11 or later.

## Where to start

Open `demo/animate_sphere_fitting.ipynb`. It's the clearest demonstration of gradients flowing through a sonar render, fitting a sphere's position and radius to match a target rendering. It's also where the animation above comes from.

After that:

- `demo/fit_seafloor_from_dataset.ipynb` fits a polar seafloor to a synthetic sample
- `demo/fit_seafloor_from_aris.ipynb` fits the real Kenai River ARIS frame
- `demo/eval_cnn.ipynb` runs the trained U-Net on a test sample
- `demo/runtime_analysis.ipynb` reproduces our timing numbers (reported on a 5090)

## Reproducing the paper

Full evaluation across in-distribution, HoloOcean, and HoloOcean rough terrain test sets,

```bash
python scripts/evaluation.py
```

Train the CNN baseline,

```bash
bash BathCNN/train.sh ./datasets ./checkpoints
```

Generate a fresh synthetic dataset of Perlin seafloors over randomized sonar configs,

```bash
python scripts/generate_dataset.py
```

Ablations live in `scripts/tv_ablation.py` and `scripts/gv_ablation.py`.

## Adding your own objects

`sonar_rendering/render/objects/` holds the templates. Each object subclasses a small base class and implements ray intersection, surface normals, and reflectance. `polar_seafloor.py` is the one used in the paper. `sphere.py` and `plane.py` are simpler examples that aren't in the paper but ride along the same pipeline. Follow either as a starting point for new geometry.

## Method overview

We discretize the seafloor as a height field aligned with the sonar's polar sampling grid. For each azimuth beam we trace a dense vertical fan of rays, compute soft intersections against the height column, weight returns by a diffuse + specular reflectance model with incidence and range corrections, and Gaussian-bin into range cells. Everything is differentiable, so we optimize the height field with AdamW to minimize MSE against a target image. Single-view sonar has an inherent base-plane tilt ambiguity, so we resample a new feasible plane tilt each optimization step under a generic viewpoint prior. Full forward model and loss formulation are in Sections 3 and 4 of the paper.

Per-frame fitting takes 5 to 15 seconds for 150 optimization steps on an RTX 5090.

## Blender visualization (optional)

The 3D scene renders in the paper come from Blender via `sonar_rendering.visualization`. Blender ships its own Python interpreter, so it needs `sonar_rendering` installed into that interpreter as well, not your project venv.

Locate your Blender's bundled Python and install in editable mode,

```bash
/path/to/blender/X.Y/python/bin/python3.X -m pip install -e . --no-deps
```

For example, with Blender 4.5 at `/home/you/apps/blender-4.5.2`,

```bash
/home/you/apps/blender-4.5.2/4.5/python/bin/python3.11 -m pip install -e . --no-deps
```

Then update the `blender` path at the top of [sonar_rendering/visualization/blender_launch_utils.py](sonar_rendering/visualization/blender_launch_utils.py) to point at your Blender binary. After that, `render_with_blender(scene)` and `render_sequence_with_blender(scenes)` work directly from the notebooks.

## Citation
```bibtex
@misc{brodjian2026singleviewseafloorrecovery,
      title={Single View Seafloor Recovery from Imaging Sonar via Differentiable Rendering}, 
      author={Sevan Brodjian and Michael Hobley and Pietro Perona},
      year={2026},
      eprint={2605.24195},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2605.24195}, 
}
```
