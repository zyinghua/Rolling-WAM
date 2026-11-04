> Training, evaluation, and deployment code.

<h2 align="center">Rolling-WAM: World Action Models with Rolling Imagination</h2>

<p align="center">
  <a href="https://zyinghua.github.io/">Yinghua Zhou</a><sup>1,2,*</sup> &nbsp;
  <a href="https://junjieye.com/">Junjie Ye</a><sup>1,*</sup> &nbsp;
  <a href="https://zhaoy37.github.io/">Yiqi Zhao</a><sup>1</sup> &nbsp;
  <a href="https://www.linkedin.com/in/hao-dong-711324309/">Hao Dong</a><sup>1</sup> &nbsp;
  <a href="https://scholar.google.com/citations?user=2RCZsUkAAAAJ&amp;hl=en">Celina Shiyu Wang</a><sup>1</sup><br>
  <a href="https://gelev97.github.io/">Ruohai Ge</a><sup>1</sup> &nbsp;
  Tingyi Yang<sup>1,3</sup> &nbsp;
  <a href="https://basile.be/">Basile Van Hoorick</a><sup>4</sup> &nbsp;
  <a href="https://uscresl.org/principal-investigator/">Gaurav Sukhatme</a><sup>1</sup> &nbsp;
  <a href="https://vitorguizilini.github.io/">Vitor Guizilini</a><sup>4,†</sup> &nbsp;
  <a href="https://yuewang.xyz/">Yue Wang</a><sup>1,†</sup>
</p>

<p align="center">
  <sup>1</sup> University of Southern California &nbsp; · &nbsp;
  <sup>2</sup> Brown University<br>
  <sup>3</sup> Fudan University &nbsp; · &nbsp;
  <sup>4</sup> Toyota Research Institute<br>
  <sup>*</sup> Equal contribution &nbsp; · &nbsp; <sup>†</sup> Equal advising
</p>

<p align="center">
  <a href="https://rolling-wam.github.io/"><img src="https://img.shields.io/badge/Project-Page-1769aa?style=for-the-badge&amp;logo=googlechrome&amp;logoColor=white" alt="Project Page"></a>
  <a href="https://arxiv.org/abs/2609.30247"><img src="https://img.shields.io/badge/arXiv-2609.30247-b31b1b?style=for-the-badge&amp;logo=arxiv&amp;logoColor=white" alt="arXiv: 2609.30247"></a>
  <a href="https://huggingface.co/zyinghua/rolling-wam"><img src="https://img.shields.io/badge/Hugging_Face-Models-ffd21e?style=for-the-badge&amp;logo=huggingface&amp;logoColor=black" alt="Hugging Face model checkpoints"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-green?style=for-the-badge" alt="License: Apache 2.0"></a>
</p>

This is the official PyTorch implementation of the paper "Rolling-WAM: World Action Models with Rolling Imagination". Please check out our [project webpage](https://rolling-wam.github.io/) for more details.

## Abstract

World Action Models (WAMs) couple action generation with future visual prediction for robotic manipulation. However, completing the joint video-action denoising process at each replanning cycle incurs substantial latency, delaying action updates and limiting closed-loop responsiveness. We present Rolling-WAM, a formulation that distributes joint denoising across successive replanning cycles. Our method maintains a sliding window of video-action chunks at staggered noise levels. At each step, a rolling noise schedule fully denoises the imminent action chunk for execution, while partially refining farther-future chunks. As the window advances with new camera observations, the retained future chunks continue their denoising process. This distributes the computational cost over time while carrying an evolving visual-action context across chunk boundaries. Evaluations on LIBERO, RoboTwin, and a real-world Unitree G1 humanoid show that Rolling-WAM achieves competitive manipulation performance. By removing the need to denoise the entire prediction horizon from scratch, it delivers a 4.5× steady-state replanning speedup over standard joint WAMs.

![Rolling-WAM framework: joint video–action modeling, rolling inference, and the attention mask](assets/framework.png)

## Code structure

```text
Rolling-WAM/
├── src/rollingwam/
│   ├── models/wan22/                       # Wan2.2 backbone and world-action models
│   │   ├── rollingwam.py                   # Rolling-window training and inference
│   │   ├── mot.py                          # Attention across video and action experts
│   │   └── action_dit.py                   # Action diffusion transformer
│   ├── datasets/                           # LeRobot loaders and observation/action processing
│   ├── serving/                            # Policy inference wrapper and WebSocket server
│   ├── runtime.py                          # Model and dataset construction
│   └── trainer.py                          # Training loop and checkpoint management
├── configs/                                # Model, dataset, training, and evaluation settings
├── experiments/
│   ├── libero/                             # LIBERO evaluation and GPU worker management
│   ├── robotwin/                           # RoboTwin evaluation and local/remote policy adapters
│   └── g1/                                 # G1 state/action layout helpers
├── scripts/
│   ├── preprocess_action_dit_backbone.py   # Action backbone initialization
│   ├── precompute_text_embeds.py           # Instruction embedding preparation
│   ├── train.py                            # Training entry point
│   ├── serve.py                            # Policy server entry point
│   ├── measure_latency.sh                  # Inference latency measurement
│   ├── libero/                             # LIBERO launch scripts
│   ├── robotwin/                           # RoboTwin launch scripts
│   └── g1/                                 # G1 launch scripts and client template
├── third_party/RoboTwin/                   # Bundled RoboTwin simulator
├── Dockerfile                              # Container environment
└── pyproject.toml                          # Package metadata and dependencies
```

## Installation

Please firstly install the environment using the command below:

```bash
conda create -n rollingwam python=3.10 'ffmpeg>=4,<8' -c conda-forge -y
conda activate rollingwam
pip install -e . --extra-index-url https://download.pytorch.org/whl/cu128
```

Alternatively, we provide a [Dockerfile](Dockerfile) for environment setup.

## Preparation

### Model weights

We initialize the action backbone from Wan2.2-TI2V-5B. This step downloads the Wan components into `checkpoints/` and creates the action initialization. Please run this only once:

```bash
python scripts/preprocess_action_dit_backbone.py \
  --model-config configs/model/rollingwam.yaml \
  --output checkpoints/ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt
```

Optionally, use `DIFFSYNTH_MODEL_BASE_PATH=/path/to/checkpoints` to load or download Wan files in another directory (default: `./checkpoints/`). Use `DIFFSYNTH_DOWNLOAD_SOURCE=huggingface` to download from Hugging Face instead of ModelScope.

### Datasets

We use the preprocessed [LIBERO](https://huggingface.co/datasets/yuanty/LIBERO-fastwam) and [RoboTwin](https://huggingface.co/datasets/yuanty/robotwin2.0-fastwam) datasets from [Fast-WAM](https://github.com/yuantianyuan01/FastWAM).

```bash
# LIBERO
huggingface-cli download yuanty/LIBERO-fastwam --repo-type dataset \
  --include '*.tar.gz' --local-dir data/libero
for archive in data/libero/*.tar.gz; do tar -xzf "$archive" -C data/libero; done

# RoboTwin
huggingface-cli download yuanty/robotwin2.0-fastwam --repo-type dataset \
  --include 'robotwin2.0.tar.gz.part-*' 'dataset_stats.json' --local-dir data/robotwin
cat data/robotwin/robotwin2.0.tar.gz.part-* | tar -xz -C data/robotwin
```

The commands above extract datasets into `data/libero/<suite>` and `data/robotwin/robotwin2.0`, inside your repository checkout.

For datasets already stored elsewhere, export their parent directories before preparing text embeddings or training:

```bash
export LIBERO_DATA_ROOT=/path/to/libero      # contains the LIBERO suite folders
export ROBOTWIN_DATA_ROOT=/path/to/robotwin  # contains the robotwin2.0 folder
```

Full RoboTwin training also requires `dataset_stats.json` alongside the `robotwin2.0` folder.

### Text embeddings

Training reads cached instruction embeddings.

```bash
# LIBERO
python scripts/precompute_text_embeds.py task=libero_rolling_2cam224_1e-4

# Full RoboTwin
python scripts/precompute_text_embeds.py task=robotwin_rolling_3cam_384_1e-4
```

## Training

The following commands launch eight-GPU training. Task settings are in [`configs/task/`](configs/task/); the default rolling window contains five chunks of 16 actions.

```bash
# LIBERO
bash scripts/libero/train_libero_rolling.sh

# Full RoboTwin
bash scripts/train_zero2.sh 8 task=robotwin_rolling_3cam_384_1e-4
```

For example, training LIBERO with four GPUs:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 NUM_GPUS=4 bash scripts/libero/train_libero_rolling.sh
```

Runs are saved under `runs/<task>/<run_id>/`. Full-state resume is available through `resume=/path/to/checkpoints/state/step_XXXXXX`; weight files are saved separately under `checkpoints/weights/`.

## Evaluation

### Simulator setup

- **LIBERO:** please follow the [LIBERO installation instructions](https://github.com/Lifelong-Robot-Learning/LIBERO) to prepare the simulator. After setup, install the MuJoCo version matching the provided LIBERO dataset:

```bash
pip install mujoco==3.3.2
```

- **RoboTwin:** please run the bundled scripts to install simulator dependencies and download assets:

```bash
cd third_party/RoboTwin
bash script/_install.sh
bash script/_download_assets.sh
cd ../..
```

### Benchmark evaluation

Please download the weights and matching `*_dataset_stats.json` for your benchmark from [Hugging Face](https://huggingface.co/zyinghua/rolling-wam) into the same directory. Set `CKPT` below to the downloaded weights.

For the released LIBERO checkpoint, append `EVALUATION.dataset_stats_path=/path/to/libero_rolling_2cam224_dataset_stats.json` to the LIBERO command below. For checkpoints from training runs, evaluation finds `dataset_stats.json` in the run directory by default.

```bash
CKPT=/path/to/run/checkpoints/weights/step_XXXXXX.pt

# LIBERO: all four suites
bash scripts/libero/eval_libero_rolling.sh "$CKPT"

# RoboTwin: all 50 tasks, clean and randomized
bash scripts/robotwin/eval_full_tasks_rolling.sh "$CKPT"
```

LIBERO defaults to eight GPU workers and RoboTwin to one. A four-GPU RoboTwin example:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/robotwin/eval_full_tasks_rolling.sh "$CKPT" \
  MULTIRUN.num_gpus=4
```

The same `MULTIRUN.num_gpus` override applies to LIBERO. Results are saved under `evaluate_results/`; Use `EVALUATION.output_dir` to select another location.

Use `EVALUATION.task_name=<task>` to select a specific RoboTwin task; And use `EVALUATION.task_config` to select `demo_clean`, `demo_randomized`, or `both`.

### Latency

We provide a script to measure the reported inference replan latency, tested on an NVIDIA A100 GPU. Measurements use synthetic inputs with CUDA synchronization before and after each call, without optimizations like `torch.compile` or TensorRT. Timing includes observation VAE encoding and joint video–action denoising. Please run:

```bash
bash scripts/measure_latency.sh --checkpoint "$CKPT" --gpu-id 0
```

The script uses our default RoboTwin settings and prints the latency results to the terminal.

### RoboTwin client/server

For the released RoboTwin checkpoint, append `--task-config robotwin_rolling_3cam_384_1e-4 --dataset-stats /path/to/robotwin_rolling_3cam_384_dataset_stats.json` to the model command below. The simulator environment needs RoboTwin plus `msgpack==1.1.2`, `websockets==16.0`, and `PyYAML`.

```bash
# Model machine
bash scripts/robotwin/serve_robotwin_policy.sh "$CKPT"

# Simulator machine
bash scripts/robotwin/eval_robotwin_client.sh \
  --server-uri ws://MODEL_HOST:8000 --all-tasks
```

`MODEL_HOST` refers to the model machine's reachable address. The server stays available between runs.

## Custom datasets and G1

We support LeRobot v2.1 and v3.0. New embodiments can define their observation/action keys, preprocessing, and dimensions in [`configs/data/`](configs/data/), with training settings in [`configs/task/`](configs/task/).

The G1 integration includes a [data configuration](configs/data/g1_lerobot_v3.yaml), [text-cache launcher](scripts/g1/precompute_g1_text_embeds.sh), [training launcher](scripts/g1/train_g1.sh), [model server](scripts/g1/serve_g1_policy.sh), and [non-actuating client template](scripts/g1/client_template.sh). Robot-specific sensing and action execution belong in the client.

## Acknowledgements

Our work is built upon [FastWAM](https://github.com/yuantianyuan01/FastWAM) and [Wan 2.2](https://github.com/Wan-Video/Wan2.2). Our simulation experiments use the [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin) and [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) benchmarks. We greatly appreciate their authors for making their code, pretrained models, and datasets publicly available.

## Citation

```bibtex
@misc{zhou2026rollingwamworldactionmodels,
  title = {Rolling-WAM: World Action Models with Rolling Imagination},
  author = {Yinghua Zhou and Junjie Ye and Yiqi Zhao and Hao Dong
            and Celina Shiyu Wang and Ruohai Ge and Tingyi Yang
            and Basile Van Hoorick and Gaurav Sukhatme
            and Vitor Guizilini and Yue Wang},
  year = {2026},
  eprint = {2609.30247},
  archivePrefix = {arXiv},
  primaryClass = {cs.RO},
  url = {https://arxiv.org/abs/2609.30247}
}
```

## License

This repository is licensed under the [Apache License 2.0](LICENSE). Third-party material retains its original licensing terms.
