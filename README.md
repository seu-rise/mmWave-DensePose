# mmWave-DensePose

**3D human pose estimation from millimeter-wave radar alone.** PAST-Net predicts
19 joint positions from five consecutive radar frames. It achieves **4.08 cm**
mean localization error on the sequence-chunk benchmark.

[![Open the live demo](https://img.shields.io/badge/Live_demo-Open_GUI-12697b?style=flat-square&logo=googlechrome&logoColor=white)](https://mmwave.seu-rise.cn/?view=results)
[![Paper](https://img.shields.io/badge/Paper-Engineering%202026-b31b1b?style=flat-square)](https://doi.org/10.1016/j.eng.2026.10.001)
[![Project page](https://img.shields.io/badge/Project_page-Overview-2563eb?style=flat-square&logo=github)](https://seu-rise.github.io/mmWave-DensePose/)
[![Documentation](https://img.shields.io/badge/Docs-User%20guide-475569?style=flat-square)](docs/guides/README.md)
[![MIT License](https://img.shields.io/badge/License-MIT-3b8c6e?style=flat-square)](LICENSE)

[Run locally](#quick-start) · [Dataset and weights](#dataset-and-pretrained-assets) ·
[Train and test](#train-and-test-from-the-command-line) · [Citation](#citation)

## Explore the live demo

[**Open the dataset viewer ↗**](https://mmwave.seu-rise.cn/?view=dataset)
and choose `sequence_36_4132.pkl`. Set **Frame** to **144** and click **Fit**
to see the observation from Figure 4. Rotate the point cloud and compare it
with the synchronized images. Only radar points enter the model.

[![Dataset viewer showing 249 radar points, a 19-joint skeleton and the corresponding RGB, depth, infrared and body-index images](docs/assets/images/gui-dataset.jpg)](https://mmwave.seu-rise.cn/?view=dataset)

| [Prediction replay ↗](https://mmwave.seu-rise.cn/?view=results) | [Training curves ↗](https://mmwave.seu-rise.cn/?view=logs) | [Paper figures and tables ↗](https://mmwave.seu-rise.cn/?view=official) |
| --- | --- | --- |
| [![PAST-Net prediction, Xbot avatar and per-joint errors](docs/assets/images/gui-results.jpg)](https://mmwave.seu-rise.cn/?view=results) | [![Loss and localization error for two training runs](docs/assets/images/gui-logs.jpg)](https://mmwave.seu-rise.cn/?view=logs) | [![Figure 11 comparing poses from five models](docs/assets/images/gui-official.jpg)](https://mmwave.seu-rise.cn/?view=official) |
| Press **Play** to compare predicted and reference poses. | Select runs to compare loss and validation error. | Choose **Fig. 11** to compare five models on the same motion. |

The read-only demo streams compressed previews of all **141 sequences** and
saved predictions. You can explore them without installing software or
downloading the full dataset. Run new experiments in the local GUI or CLI.

## From radar to pose

![Radar prototype, synchronized human motion dataset and PAST-Net architecture](docs/assets/images/scenario.svg)

The four-chip radar captures a mean of **164 points per valid frame**.
PAST-Net groups point features by body part and tracks how each part moves
over time. [Explore the radar hardware](https://seu-rise.github.io/mmWave-DensePose/#hardware),
[network architecture](https://seu-rise.github.io/mmWave-DensePose/#method)
and [benchmark results](https://seu-rise.github.io/mmWave-DensePose/#result).

Official implementation of [**Human Pose Estimation Using Millimeter-Wave Radar:
Prototype, Dataset, and Method**](https://www.sciencedirect.com/science/article/pii/S2095809926005606),
*Engineering*, 2026.

Jiang Liu, Yan Huang, Yanjun Zhang, Chengchang Tian, Zhen Yang, Kaihang Zheng,
Rui Zhou, Hui Zhang, Jixin Chen and Wei Hong.

## Quick start

Install [uv](https://docs.astral.sh/uv/) and run these commands from the
repository root to open the local GUI with the included logs and figures.

```bash
uv sync --locked
uv run --locked python app.py --data-root data/mmwave_densepose --open-browser
```

Keep the printed URL and its `#token` private. For local sequence or prediction
playback, install the files below and add `--trust-pickle` **only for files you
trust**. To launch model tasks, use the same [compute profile](docs/guides/environment.md)
for both `uv sync` and `uv run`. See the [GUI guide](docs/guides/web-gui.md)
for playback controls, TensorBoard and SSH access.

## Dataset and pretrained assets

Explore the dataset on our [GitHub Pages project site](https://seu-rise.github.io/mmWave-DensePose/)
before downloading. The [dataset charts](https://seu-rise.github.io/mmWave-DensePose/#dataset)
compare radar point density across five datasets. In the
[interactive motion samples](https://seu-rise.github.io/mmWave-DensePose/#samples),
rotate the 3D point cloud and step through synchronized skeletons and images.
To browse all 141 sequences, open the [live GUI](https://mmwave.seu-rise.cn/?view=dataset).

| Dataset property | Value |
| --- | --- |
| Participants / continuous sequences | 101 / 141 |
| Motion coverage | 19 designed motions and free motion |
| Valid synchronized frames | 570,124 |
| Radar attributes | XYZ, Doppler and SNR |
| Pose annotations | 19 Kinect V2 joints |
| Synchronized references | Anonymized color, depth, infrared, body index and timestamps |

**Download mirrors** · [ScienceDB](https://www.scidb.cn/detail?dataSetId=96bb16b514eb4f69b79293d230666c10)
· [Zenodo](https://zenodo.org/records/23727560)

Both mirrors contain the same dataset, model weights and saved predictions.
The original sequences occupy about **161 GiB**. Allow additional space for
archives, extraction and training caches. To download and verify the dataset,
run the installer once.

```bash
uv run --locked python scripts/download_dataset.py
```

The installer writes to `data/mmwave_densepose/`. Training creates caches and
split indexes automatically. See [dataset installation and repair](docs/guides/dataset.md)
and [weights and saved predictions](docs/guides/paper-assets.md).

## Train and test from the command line

These examples use CUDA 11.8 and the full dataset. For CPU execution,
replace `cu118` with `cpu` and add `--device cpu` to the model commands.

### Test an official checkpoint

```bash
uv sync --locked --extra cu118
uv run --locked --extra cu118 python scripts/download_paper_assets.py --asset main-pastnet
uv run --locked --extra cu118 python scripts/evaluate.py --config paper/configs/main-pastnet.json --visual
```

The [PAST-Net configuration](paper/configs/main-pastnet.json) selects the
checkpoint and matching data settings. `--visual` saves `test_results.pkl` for
playback in **Results → My evaluation**.

### Train PAST-Net

```bash
uv run --locked --extra cu118 python scripts/train.py --config paper/configs/main-pastnet.json
```

Training starts from scratch. Validation MLE selects the best checkpoint.
For your own weights, keep the input shape, preprocessing, split and model
variant consistent with training. Explicit CLI arguments override the config.

[Training examples](docs/guides/training.md) · [CLI reference](docs/guides/cli-reference.md)
· [Reproduce official results](docs/guides/official-results.md)

## Repository layout and outputs

Your training and evaluation runs save to:

```text
mmwave_densepose/checkpoints/<Model>/<run-id>/best.ckpt
mmwave_densepose/logs/train/<Model>/<run-id>/
mmwave_densepose/logs/test/<Model>/<training-run-id>/<test-id>/
configs/runs/<Model>/<action>-<config-id>.yaml
```

Each run records its resolved configuration. Official weights are installed
under `paper/experiments/<asset-id>/checkpoints/`; official logs carry an
`_official` directory suffix and remain distinct from your runs in the GUI.
The [training guide](docs/guides/training.md#saved-files) details validation logs,
prediction exports and metric units.

<details>
<summary>Repository directory guide</summary>

| Path | Contents |
| --- | --- |
| `app.py` | Browser workbench entry point |
| `scripts/` | Dataset/asset downloads and train, evaluate, validate and infer entry points |
| `mmwave_densepose/models/` | Model implementations using CamelCase identifiers |
| `mmwave_densepose/data/` | Dataset processing and automatic caches |
| `mmwave_densepose/engine/` | Training, evaluation and run artifacts |
| `mmwave_densepose/web/` | Browser interface and local/demo service |
| `paper/` | Official configurations, asset manifests, reference tables, figures and table runner |
| `dataset/` | Published dataset package manifest and installation metadata |
| `data/mmwave_densepose/` | Installed dataset and generated caches |
| `example/` | Standalone environment and model-interface examples |
| `docs/guides/` | User documentation |

</details>

## Real-time application example

Watch the NVIDIA T400 demonstration with an unseen participant or explore
[all four application videos](https://seu-rise.github.io/mmWave-DensePose/#application).
Acquisition, calibration and live sensor applications are outside this release.

[![Real-time example](docs/assets/images/scene-poster.jpg)](docs/assets/video/scene.mp4)

## License

The code is released under the [MIT License](LICENSE).
For dataset and pretrained-model usage terms, refer to the
[ScienceDB release](https://www.scidb.cn/detail?dataSetId=96bb16b514eb4f69b79293d230666c10).
Third-party components retain their respective licenses and notices.

## Citation

If you use the dataset, code, pretrained models or results, please cite:

Liu J, Huang Y, Zhang Y, Tian C, Yang Z, Zheng K, Zhou R, Zhang H, Chen J, Hong W.
**Human Pose Estimation Using Millimeter-Wave Radar: Prototype, Dataset, and Method.**
*Engineering*. 2026. [doi:10.1016/j.eng.2026.10.001](https://doi.org/10.1016/j.eng.2026.10.001).

```bibtex
@article{liu2026mmwavedensepose,
  author  = {Liu, Jiang and Huang, Yan and Zhang, Yanjun and Tian, Chengchang and
             Yang, Zhen and Zheng, Kaihang and Zhou, Rui and Zhang, Hui and
             Chen, Jixin and Hong, Wei},
  title   = {{Human Pose Estimation Using Millimeter-Wave Radar: Prototype, Dataset, and Method}},
  journal = {Engineering},
  year    = {2026},
  doi     = {10.1016/j.eng.2026.10.001},
  url     = {https://www.sciencedirect.com/science/article/pii/S2095809926005606}
}
```
