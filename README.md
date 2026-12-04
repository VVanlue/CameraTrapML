# CameraTrapML
## Quantization in Wildlife Camera Traps: How Far Can a Species Classifier Be Compressed?

CSCE 585 — Machine Learning Systems, Fall 2026

| | |
|---|---|
| **Final report** | [`report/final_report.pdf`](report/final_report.pdf) |
| **Slides** | [`Final_Slides.pdf`](Final_Slides.pdf) |
| **Video presentation** | `We were on the zoom and presented in class` |
| **Figures and full results table** | [`figures/`](figures/) · [`figures/summary_table.md`](figures/summary_table.md) |
| **Final Colab run (all outputs saved)** | [`notebooks/Colab_Pipeline_final_run_outputs.ipynb`](notebooks/Colab_Pipeline_final_run_outputs.ipynb) |

## Group Info

- Ben Bush
  - Email: `blb21@email.sc.edu`
- Victoria Vanlue
  - Email: `vvanlue@email.sc.edu`

## Project Summary/Abstract

Camera traps take far more photos than people can label, and the models that label them often have to run on
small, CPU-only devices in the field. We fine-tuned MobileNetV2 on the ENA24 camera-trap dataset (22 classes) and
built real integer, bit-packed versions of it at FP16, INT8, INT4, INT3, INT2, ternary (1.58-bit) and binary
(1-bit), using both post-training quantization (PTQ) and quantization-aware training (QAT). We then measured
accuracy, macro-F1, file size, peak memory and latency for every model. With QAT, INT4 keeps 88.5% accuracy
(FP32: 90.2%) in a 1.31 MB file, 7.1× smaller, while PTQ collapses below 4 bits.

## Problem Description

- **Problem:** A species classifier for camera-trap photos has to fit on cheap field hardware with little memory
  and no GPU. We want to know how far the model can be compressed with quantization before it stops recognizing
  animals, and what each level of compression actually saves in storage, memory and speed.
- **Motivation**
  - Camera traps produce hundreds of thousands of photos, far more than people can label by hand.
  - Field devices are small, battery-powered and often offline, so the model has to run on the device itself.
  - Quantization is the standard way to shrink a model, but its real costs and savings depend on the model, the
    data and the software, and they had not been measured from 32 bits down to 1 bit for camera-trap species.
- **Challenges**
  - Very low-bit models lose accuracy quickly unless they are retrained with the rounding in place.
  - "Fake" quantization (rounded weights stored as 32-bit numbers) can't show real size, memory or speed, so every
    model has to be a real integer model in a real bit-packed file.
  - Camera traps shoot bursts of near-identical frames, which leak between train and test unless the split keeps
    each burst together.

## Contribution

### [`Extension of existing work`]

We build on the 8-bit quantization and QAT method of Jacob et al. (2018), which PyTorch's quantization tools
implement, and on the ternary (TWN) and binary (XNOR-Net) weight quantizers. We extend them as follows:

- **A full sweep from FP32 to 1 bit on camera-trap data**, comparing PTQ against progressive QAT (with the FP32
  model as a teacher) at every level.
- **Real integer models in bit-packed files** (two 4-bit weights per byte, five ternary, eight binary), each checked
  to reload into a model with identical outputs, so storage savings are measured rather than estimated.
- **A benchmarking harness** that runs every configuration in a fresh process, repeats until the timing is stable,
  and reports the spread, plus a **demo app** that finds animals with MegaDetector and names them with our
  quantized classifier.

## Results

| Model | Accuracy | Macro-F1 | File size | ms / image | Peak RAM |
|---|---|---|---|---|---|
| FP32 | 90.2% | 0.885 | 9.26 MB | 50.8 | 38.7 MB |
| INT8 QAT | 87.3% | 0.833 | 2.37 MB (3.9× smaller) | 17.7 | 10.2 MB |
| **INT4 QAT** | **88.5%** | **0.862** | **1.31 MB (7.1× smaller)** | 21.3 | 10.1 MB |
| INT3 QAT | 88.2% | 0.856 | 1.04 MB (8.9× smaller) | 21.5 | 10.2 MB |
| 1.58-bit QAT | 78.4% | 0.732 | 0.67 MB (13.8× smaller) | 21.6 | 10.2 MB |
| 1-bit QAT | 71.7% | 0.628 | 0.51 MB (18.2× smaller) | 21.2 | 10.2 MB |
| INT4 PTQ | 64.9% | 0.598 | 1.31 MB (7.1× smaller) | 21.2 | 10.1 MB |

MobileNetV2 at 224 px, 1,475 test crops, timed at batch size 1 on the Colab CPU (2 threads). The full table with
every model is in [`figures/summary_table.md`](figures/summary_table.md).

- **How you quantize matters more than how many bits you keep.** With QAT, accuracy stays within 3 points of FP32
  down to 3 bits. PTQ loses 11 points at INT8 and is close to random guessing at 3 bits and below.
- **Speed and memory improve up to INT8, then stop.** INT8 is up to 2.9× faster than FP32 and uses 74% less memory.
  Lower bit-widths only save storage, because PyTorch runs all integer models on 8-bit math on a CPU.
- **Smaller images help speed more than fewer bits.** Going from 224 to 128 px makes INT8 another 2.3× faster at
  about the same accuracy.

See the [final report](report/final_report.pdf) for the full analysis, per-species results and limitations.

## References

All references are in [`report/references.bib`](report/references.bib). Also, AI assistance was used but primarily for more trivial/tedious tasks such as copyediting, README drafting, and PDF formatting.

---

## Dependencies

- Python 3.10 or newer
- PyTorch 2.x and torchvision (the final run used PyTorch 2.14 on Google Colab)
- numpy, pandas, scikit-learn, matplotlib, psutil, tqdm, pillow, gradio (all listed in
  [`requirements.txt`](requirements.txt))
- Optional: `PytorchWildlife` for MegaDetector in the demo app
- Training: Google Colab with an NVIDIA T4 GPU. Benchmarks: CPU (Colab, Ubuntu).

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python scripts/smoke_test.py    # ~5 min end-to-end check on a tiny fake dataset
```

## Directory Structure

```
|- src/
|   |- prepare_ena24.py         ENA24 images -> animal crops (+ boxes for the detector demo)
|   |- dataset.py               loading and the burst-grouped train/val/test split
|   |- models.py                quantizable MobileNetV2 / ResNet18
|   |- train_baseline.py        FP32 fine-tuning
|   |- quantize.py              real integer quantization and bit packing (INT8 ... 1-bit)
|   |- qat_train.py             PTQ and progressive QAT with distillation
|   |- benchmark.py             memory / latency / throughput / accuracy measurement
|   |- run_sweep.py             full benchmark sweep, one fresh process per test
|   |- plot_results.py          figures and the summary table
|   |- pipeline.py, app.py, predict.py   detector + classifier demo
|   |- train_detector.py        optional own detector (no MegaDetector)
|   |- export_for_backend.py    convert models for ARM (e.g. Raspberry Pi)
|- scripts/smoke_test.py        install check
|- notebooks/
|   |- Colab_Pipeline.ipynb                     full pipeline on Colab
|   |- Colab_Pipeline_final_run_outputs.ipynb   the run behind the report, with outputs
|   |- Live_Demo.ipynb                          in-class demo
|- figures/                     final figures and summary_table.md
|- report/                      final report (PDF + Markdown source) and references.bib
|- raw/ena24/ena24.json         ENA24 annotations
|- examples/                    held-out test photos for the demo
|- Dockerfile.constrained       1 CPU / 1 GB RAM container for small-device runs
|- Final_Slides.pdf             final presentation
|- proposal.md                  project proposal
|- archive/                     earlier preliminary run and slides
|- requirements.txt
```

## How to Run

The easiest way to reproduce everything is to open
[`notebooks/Colab_Pipeline.ipynb`](notebooks/Colab_Pipeline.ipynb) in Google Colab with a GPU runtime and run
the cells in order. It downloads the data and runs every step below. To match the report exactly, use the
settings in the final-run notebook (`MODE = 'FULL'` for QAT, plus the PTQ, 128/160 px, 1-thread and FP16 sweeps).

To run the steps by hand:

1. **Download the dataset.** [ENA24-detection on LILA BC](https://lila.science/datasets/ena24detection)
   (about 3.6 GB of images). The annotations are already in `raw/ena24/ena24.json`.
   ```bash
   gsutil -m cp gs://public-datasets-lila/ena24/ena24.zip .
   unzip -q ena24.zip -d data/ena24_images
   ```

2. **Make the animal crops.**
   ```bash
   python src/prepare_ena24.py --images_dir data/ena24_images --annotations raw/ena24/ena24.json \
       --mode crops --crops_out data/ena24_crops --boxes_out data/ena24_boxes.json
   ```

3. **Train the FP32 baseline.**
   ```bash
   python src/train_baseline.py --arch mobilenet_v2 --data_dir data/ena24_crops --resolution 224 \
       --epochs 8 --batch_size 64
   ```

4. **Build the quantized models** (PTQ, then QAT, at every level).
   ```bash
   python src/qat_train.py --arch mobilenet_v2 --resolution 224 \
       --fp32_checkpoint models/mobilenet_v2_fp32_res224.pt --method ptq
   python src/qat_train.py --arch mobilenet_v2 --resolution 224 \
       --fp32_checkpoint models/mobilenet_v2_fp32_res224.pt --method qat --batch_size 64
   ```

5. **Run the benchmarks** on CPU.
   ```bash
   python src/run_sweep.py --arch mobilenet_v2 --levels fp32 int8 int4 int3 int2 1.58bit 1bit \
       --methods qat --batch_sizes 1 4 8 16 --repeats 3 --max_trials 30 --tag colab_cpu
   ```

6. **Plot the results.**
   ```bash
   python src/plot_results.py --arch mobilenet_v2 --results_dir results --out_dir figures --tag colab_cpu
   ```

To time the models on a small device, `Dockerfile.constrained` runs the sweep limited to 1 CPU and 1 GB of RAM
(see the comments in the file), and `src/export_for_backend.py` converts models for ARM boards.

## Demo

- **Video presentation:** `We were on the zoom and presented in class`
- **Try it yourself:**
  ```bash
  python src/app.py                        # web app: drop in a photo, get boxes + species + confidence
  python src/predict.py --images examples  # command-line version with a timing and memory report
  ```
  The app uses MegaDetector (`PytorchWildlife`) to find animals when it's installed, and otherwise classifies
  the whole photo. You can pick any quantization level from the dropdown and compare the answers.
  [`notebooks/Live_Demo.ipynb`](notebooks/Live_Demo.ipynb) runs the same demo in Colab.
