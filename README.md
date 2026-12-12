# Vehicle Recognition Under Gaussian Blur

This project evaluates ResNet-50 and EfficientNet-B3 on paired Gaussian-blur versions of the Stanford Cars test images. It scores the manufacturer, the label with the terminal year removed, and the exact vehicle label.

## Environment and inputs

The report was produced with Python 3.13, Pillow 13.0.0, NumPy 2.5.4, pandas 3.1.1, PyArrow 26.0.1, Matplotlib 3.11.2, ONNX Runtime 1.31.1, PyTorch 2.11.0 (CUDA 12.8), torchvision 0.26.0, and timm 1.0.32. ResNet-50 runs on the CPU. EfficientNet-B3 uses CUDA when available. A slow CPU-only run may hit its pilot runtime limit.

From the project directory, create and activate a Python 3.13 virtual environment. The commands below use the CUDA 12.8 build used for the report.

```sh
python -m venv .venv
# Activate the environment for your shell before installing.
python -m pip install pillow==13.0.0 numpy==2.5.4 pandas==3.1.1 pyarrow==26.0.1 matplotlib==3.11.2 onnxruntime==1.31.1
python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0 torchvision==0.26.0
python -m pip install timm==1.0.32
```

Create `work/` and download the four input files below into it.

| Save as | Source |
|---|---|
| `test-0000.parquet` and `test-0001.parquet` | [Stanford Cars test Parquet shards](https://huggingface.co/datasets/tanganke/stanford_cars/tree/refs%2Fconvert%2Fparquet/default/test) |
| `resnet50_cars_enhanced.onnx` | [ZEDEDA checkpoint, pinned revision](https://huggingface.co/zededa/resnet50-cars/resolve/f9c0525ba686311fc344038eece4c65b2069cf21/resnet50_cars_enhanced.onnx) |
| `efficientnet_b3_stanford300_augv2_best.pt` | [TwinCar checkpoint, pinned revision](https://huggingface.co/twincar-group2/twincar-classifier/resolve/e7877a0c51b1f412cb6e7731c215ed24ddcacdfe/efficientnet_b3_stanford300_augv2_best.pt) |

The pilot fetches class labels and pilot images from Hugging Face. The ordered test shards are used to match those pilot IDs and exclude them from the formal evaluation.

## Reproduce the analysis

```sh
python pilot.py
python experiment.py
python compare_architectures.py
python plot_errors.py
python brand_analysis.py
python plot_brand_confusion.py
python compare_model_errors.py
python run_blur_extension.py
python plot_report_panels.py
python plot_brand_accuracy_summary.py
```

The original experiment evaluates Gaussian standard deviations of 0, 2, and 5 pixels. The follow-up evaluates 0.5, 1, and 1.5 pixels on the same 8,017 images and joins results by image ID, source, and ground truth. The paired, image-level bootstrap uses 5,000 resamples and seed 507.

The primary results are in `results/blur_hierarchy.csv`, `results/architecture_error_transitions.csv`, and `results/blur_error_concentration.csv`. Figures referenced by `report.tex` are in `results/`. Compile `report.tex` from the project directory with an IEEEtran-compatible TeX installation. The report loads figures from `results/`.
