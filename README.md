# CameraTrapML
Machine Learning Systems (CSCE 585)

# Quantization in Wildlife Camera Traps

How far can a camera-trap species classifier be compressed before it stops
recognizing animals? We fine-tune MobileNetV2 on ENA24 (22 classes) and build
**real integer, bit-packed models** at fp32, fp16, int8, int4, int3, int2,
1.58-bit (ternary) and 1-bit, using both post-training quantization (PTQ) and
quantization-aware training (QAT). Then we measure accuracy, file size, peak
memory and latency.

**Headline result:** int4 QAT keeps 88.5% accuracy (fp32: 90.2%) in a 1.31 MB
file, 7× smaller. PTQ collapses below 8 bits. Slides: `Final_Slides.pptx`.

## Results

| Where | What |
|---|---|
| `figures/` | The 13 final figures and `summary_table.md` (the full results table) |
| `notebooks/Colab_Pipeline_final_run_outputs.ipynb` | The Colab run behind the slides (Nov 17, 2026), with all outputs saved |
| `Final_Slides.pptx` | Final presentation |

## Setup

```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
python scripts/smoke_test.py   # ~5 min end-to-end check on a fake dataset
```

## Reproduce

The easiest way is to run `notebooks/Colab_Pipeline.ipynb` on Colab with a GPU
runtime. The steps it runs are:

```bash
# 1. ENA24 -> animal crops (+ boxes for the detector demo)
python src/prepare_ena24.py --images_dir <ena24 images> --annotations raw/ena24/ena24.json \
    --mode crops --crops_out data/ena24_crops --boxes_out data/ena24_boxes.json

# 2. fp32 baseline -> models/mobilenet_v2_fp32_res224.pt
python src/train_baseline.py --arch mobilenet_v2 --data_dir data/ena24_crops --resolution 224 \
    --epochs 8 --batch_size 64

# 3. Quantized models, every level (PTQ, then QAT)
python src/qat_train.py --arch mobilenet_v2 --resolution 224 \
    --fp32_checkpoint models/mobilenet_v2_fp32_res224.pt --method ptq
python src/qat_train.py --arch mobilenet_v2 --resolution 224 \
    --fp32_checkpoint models/mobilenet_v2_fp32_res224.pt --method qat --batch_size 64

# 4. Benchmark sweep (fresh process per run), then figures
python src/run_sweep.py --arch mobilenet_v2 --levels fp32 int8 int4 int3 int2 1.58bit 1bit \
    --methods qat --batch_sizes 1 4 8 16 --repeats 3 --max_trials 30 --tag colab_cpu
python src/plot_results.py --arch mobilenet_v2 --results_dir results --out_dir figures --tag colab_cpu
```

To match the slides exactly, use the settings in the final-run notebook:
`MODE = 'FULL'` for QAT, plus the extra sweeps for PTQ, 128/160 px, 1 thread
and fp16 (157 runs in total). The clean `Colab_Pipeline.ipynb` defaults to
a faster, smaller sweep.

## Demo app

```bash
python src/app.py                       # web UI: drop in a photo, get boxes + species
python src/predict.py --images examples # headless batch version with timing/RAM report
```

`notebooks/Live_Demo.ipynb` is the in-class demo. It uses MegaDetector
(`PytorchWildlife`) when it's installed, and otherwise falls back to
whole-frame mode.

## Small-device emulation

`Dockerfile.constrained` runs the sweep with 1 CPU and 1 GB RAM (see the
comments in the file). `src/export_for_backend.py` converts models for ARM
(QNNPACK), e.g. a Raspberry Pi.

## Repo layout

```
src/
  prepare_ena24.py       ENA24 -> crops / boxes
  dataset.py             loading, burst-grouped train/val/test split
  models.py              quantizable MobileNetV2 / ResNet18
  train_baseline.py      fp32 fine-tuning
  quantize.py            real integer quantization + bit packing (int8 ... 1-bit)
  qat_train.py           PTQ and progressive QAT with distillation
  benchmark.py           memory / latency / throughput / accuracy measurement
  run_sweep.py           full sweep -> results/<arch>_<tag>_summary.csv
  plot_results.py        figures + summary table
  pipeline.py, app.py, predict.py   detector + classifier demo
  train_detector.py      optional own detector (no MegaDetector)
  export_for_backend.py  convert models for another CPU backend
scripts/smoke_test.py    install check
notebooks/               Colab pipeline, final run with outputs, live demo
examples/                held-out test photos for the demo
raw/ena24/ena24.json     ENA24 annotations
figures/                 final figures (tracked with git add -f; folder is gitignored)
archive/preliminary/     Sept-Nov 2026 preliminary run, superseded (its test split
                         leaked burst photos, so its 98.7% accuracy is inflated)
proposal.md              original project proposal
```

`data/`, `models/` and `results/` are gitignored. Running the pipeline
recreates them.
