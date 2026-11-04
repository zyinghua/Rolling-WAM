# Container environment

Build from the repository root on a Linux host with NVIDIA GPU support:

```bash
docker build -t rolling-wam:local .
docker run --rm -it --gpus all --ipc=host rolling-wam:local
```

The image contains the release checkout at `/workspace/Rolling-WAM`, its Python
dependencies, and the pinned PyTorch3D and CuRobo extensions. Checkpoints,
datasets, generated outputs, and downloaded simulation assets are excluded from
the build. Mount those directories when running training or inference.

For local development, mount the checkout at the same location:

```bash
docker run --rm -it --gpus all --ipc=host \
  -v "$PWD:/workspace/Rolling-WAM" \
  rolling-wam:local
```

To mount it elsewhere, also set `ROLLINGWAM_REPO_DIR` to that container path. The
entrypoint changes to the selected checkout and imports its source. It performs
no package installation at startup.

For Conda setup, see the [installation guide](../README.md#installation).

## Simulation environments

LIBERO and RoboTwin require their own benchmark installations and simulation
assets. Follow their setup instructions separately from the model environment.
In particular, RoboTwin's pinned benchmark requirements differ from the model
dependencies; installing them over this environment changes its dependency
versions. The RoboTwin remote-policy evaluator can connect a benchmark
environment to a model process running in this image. See the repository README
for the training and evaluation commands.
