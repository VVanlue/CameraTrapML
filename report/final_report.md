---
title: "Quantization in Wildlife Camera Traps: How Far Can a Species Classifier Be Compressed?"
author:
  - Ben Bush
  - Victoria Vanlue
date: "CSCE 585 - Machine Learning Systems, Fall 2026"
bibliography: references.bib
link-citations: true
---

**Links.**
Code, data and results: <https://github.com/VVanlue/CameraTrapML> ·
Slides: `Final_Slides.pptx` in the repository ·
Video: `<add link>` ·
Figures and full results table: `figures/` ·
Final Colab run with all outputs: `notebooks/Colab_Pipeline_final_run_outputs.ipynb`

# Abstract

Camera traps take far more photos than people can label, and the models that label them often have to run on
small, CPU-only devices in the field. We asked how much a wildlife species classifier can be compressed before it
stops being useful. We fine-tuned an ImageNet-pretrained MobileNetV2 on animal crops from the ENA24 camera-trap
dataset (22 classes) and quantized it to FP16, INT8, INT4, INT3, INT2, ternary (1.58-bit) and binary (1-bit)
weights. We built each level two ways: post-training quantization (PTQ), which rounds a finished model, and
quantization-aware training (QAT), which trains with the rounding in place. For every model we measured accuracy
and macro-F1, the size of a real bit-packed file, peak memory, and latency.

With QAT, INT4 keeps 88.5% accuracy (FP32: 90.2%) in a file 7.1× smaller, and INT3 keeps 88.2% at 8.9× smaller.
PTQ falls apart much sooner: it gets 79.1% at INT8, 64.9% at INT4, and close to random guessing below that. On
CPU, INT8 is up to 2.9× faster than FP32 and uses 74% less memory, but going below 8 bits gives no extra speed or memory
savings because PyTorch can only do 8-bit integer math on a CPU. FP16 was 18.5× *slower* than FP32 on CPU. Reducing the
input size from 224 to 128 pixels made INT8 another 2.3× faster for about the same accuracy, so smaller images
helped speed more than fewer bits did.

# 1. Introduction

A single camera-trap deployment can produce hundreds of thousands of photos. Before anyone can use them,
someone has to say which animal is in each one. Doing this by hand is slow and expensive, and it takes real
experience to tell similar species apart. Deep-learning classifiers can do most of this work
[@miao2019insights], but in practice they often need to run where the cameras are: on an old laptop or a small
board with no GPU and sometimes no internet [@hussain2022iot]. A full-precision (FP32) model may simply be too big
or too slow for that hardware.

Quantization stores a model's weights with fewer bits. It is the standard way to make a model smaller and faster
[@jacob2018quantization], but how much it saves and how much accuracy it costs depends on the model, the data and
the software it runs on. We wanted to measure those trade-offs for a realistic camera-trap classifier. Our
research questions were:

- **RQ1.** How much storage and memory does each quantization level save compared to FP32?
- **RQ2.** How does quantization level affect latency and throughput, and does batch size or image size change
  the picture?
- **RQ3.** How much accuracy and macro-F1 do we lose, and how much does quantization-aware training win back?

Going into this, our hypothesis was that each step down in bits would make the model smaller and faster, and that
accuracy would collapse somewhere below 4 bits.

This project makes four primary contributions:

1. A sweep from FP32 down to 1 bit on a real camera-trap dataset, comparing PTQ against QAT at every level.
2. Real integer models stored in a bit-packed file format. Each file is checked to reload into a model that gives
   identical outputs, so the storage savings we report are measured, not estimated.
3. A benchmarking harness that runs every configuration in a fresh process, repeats it, and reports the spread.
4. A working demo app that finds animals with MegaDetector and names them with our quantized classifier.

# 2. Related Work

**Integer quantization.** Jacob et al. [-@jacob2018quantization] introduced the 8-bit integer scheme and the
quantization-aware training method that PyTorch's `torch.ao.quantization` is built on, and tested it on
MobileNet-style networks. We use their scheme for our INT8 models. Their work stops at 8 bits, so we extend it to
4, 3 and 2 bits and below.

**Very low-bit weights.** Ternary Weight Networks [@li2016ternary] limit each weight to −1, 0 or +1, and XNOR-Net's
binary weight networks [@rastegari2016xnor] limit them to −1 or +1, each with a scale factor. We use their
methods for our 1.58-bit and 1-bit models. Both were tested on general image benchmarks such as ImageNet, not on
camera-trap images. A model can't normally learn through a rounding step, so we use a standard trick that lets
training pass through it [@bengio2013estimating]. We also use knowledge distillation
[@hinton2015distilling], where the FP32 model acts as a teacher for the quantized one.

**Camera-trap classification.** Miao et al. [-@miao2019insights] showed that CNNs can classify camera-trap species
accurately, but did not look at compression or speed. Zualkernan et al. [-@hussain2022iot] deployed MobileNetV2
and other small networks on edge devices for camera traps. Their focus was the device and network setup rather
than what quantization does to the model, which is the part we isolate. MegaDetector [@beery2019megadetector],
distributed through Pytorch-Wildlife [@hernandez2024pytorchwildlife], is the standard tool for finding animals in
camera-trap photos. It draws boxes but does not name species, so we use it as the first stage of our demo.

# 3. System Design

**Pipeline.** Our system has two stages. MegaDetector finds each animal in a photo, we crop it with a 10% margin,
and our classifier names the species. Only the classifier is quantized, so any change we measure comes from
quantization alone. All of the numbers in Section 5 use crops cut from the dataset's hand-labeled boxes. The
detector is only used in the demo app.

**Classifier.** We use MobileNetV2 [@sandler2018mobilenetv2], a small image model designed for phones and other
low-power devices, with about 2.3 million weights. We start from a version already trained on the general
ImageNet photo collection [@deng2009imagenet], swap its last layer for one that picks between our 22 classes,
and then train it further on our camera-trap crops. Because some species have far fewer photos than others, we
give rare species more weight during training so the model doesn't just learn to guess the common ones. The exact
training settings are in the code (`src/train_baseline.py` and `src/qat_train.py`).

**Quantization.** Quantizing a layer means replacing each of its weights with the nearest value on a small grid
of allowed values, plus one scale number that stretches the grid to fit. An 8-bit layer has 256 allowed values, a
4-bit layer has 16, a ternary layer has three (−1, 0, +1) and a binary layer has two (−1, +1). Each filter in a
layer gets its own scale, which keeps more accuracy than sharing one scale across the whole layer. For ternary and
binary we use the rules from TWN [@li2016ternary] and XNOR-Net [@rastegari2016xnor].

Following common practice, a few layers stay at 8 bits at every level: the first layer, the last layer, and a
type of small filter in MobileNetV2 (called depthwise filters) that is known to break easily when quantized.
These layers hold only about 4% of the weights. Because of them, our "1-bit" model really averages 1.29 bits per
weight.

We build each level in two ways:

- **PTQ** takes the finished FP32 model and rounds it. The only extra step is showing it 512 validation images so
  it can set the ranges for its 8-bit internal values. There is no retraining.
- **QAT** keeps the rounding in place while training, so the model can adjust to it. The FP32 model acts as a
  teacher: the quantized model is trained both to get the right label and to give answers that look like the
  teacher's. We go one level at a time (8 → 4 → 3 → 2 → 1.58 → 1 bit), and each level starts from the weights of
  the one before it. Lower levels get more training time because they have more to recover.

**Real integer models.** A common shortcut is to "fake" quantization by rounding weights but keeping them stored as
32-bit numbers. That makes the accuracy look right, but you cannot measure real size, memory or speed. We instead
convert every trained model into a true integer model with PyTorch [@paszke2019pytorch], then pack its weights into
a compact file: two 4-bit weights per byte, five ternary weights per byte, eight binary weights per byte. We check
that each packed file reloads into a model that gives identical outputs, and that each layer really holds no more
than the allowed number of values (16 at INT4, 2 at 1-bit). Every model passed both checks.

**Demo.** `src/app.py` is a small web app built with Gradio [@abid2019gradio]. You drop in a trail-camera photo
and it shows a box around each animal, the predicted species, its confidence and the runner-up guesses, using
whichever quantized model you choose.

# 4. Experimental Setup

**Data.** We use ENA24-detection [@yousif2019ena24; @lila_ena24], a set of camera-trap photos from eastern North
America with hand-drawn boxes. We cropped every labeled animal and dropped the *Human* class, leaving 9,772
crops across 22 classes (21 animal species plus *Vehicle*). The classes are very uneven: the training set has 822
crows but only 45 horses (Figure 1).

![**Figure 1.** Number of training crops per class. The data is heavily imbalanced: the largest class
(*American Crow*) has 18× more training crops than the smallest (*Horse*). This is why we report macro-F1, which
weighs every species equally, alongside accuracy.](../figures/00_class_counts.png){width=80%}

Trail cameras shoot bursts of nearly identical frames. In an earlier version of this project, our split did not
keep bursts together. Near-identical frames from the same burst ended up in both training and test, and the model scored an
inflated 98.7%. For the final experiments, we group consecutive images into blocks of 10 and keep each block
entirely inside one split. The split is 70/15/15 for train/validation/test, balanced by class, with a fixed seed.
The test set has 1,475 crops.

**What we compared.** FP32 (the baseline), FP16, and INT8, INT4, INT3, INT2, 1.58-bit and 1-bit, each built with
PTQ and with QAT: 14 models in total at 224 × 224 pixels. We also trained FP32, INT8, INT4 and 1.58-bit QAT models at
128 and 160 pixels to see how input size interacts with quantization.

**Metrics.**

- **Accuracy:** share of test crops labeled correctly. To see how much this depends on which crops happened to
  land in the test set, we re-draw the test set at random 1,000 times and see how much the accuracy moves
  [@efron1993bootstrap]. The ± in Table 1 is that spread (one standard deviation), and the error bars in Figure 2
  are 95% confidence intervals, about twice as wide.
- **Macro-F1:** F1 score averaged across species, so rare species count as much as common ones. We also report
  F1 for each species.
- **File size:** size of the bit-packed model file on disk.
- **Peak memory:** the most memory the model used while running, checked every millisecond.
- **Latency and throughput:** milliseconds per image and images per second. We test with batch sizes of 1, 4, 8
  and 16, where batch size is how many images the model processes at once.

**Keeping the measurements fair.** Every test runs as a separate, freshly started program, so one test can't
slow down or use memory from the next. Each test first does a few warm-up runs, then keeps timing until the
results stop changing much (between 5 and 30 rounds). Each test is then repeated 3 times, and we report the
average and how much it varied. Every model is timed on the same 96 test images. In total we ran 157 tests.

**Hardware.** We trained the models on a Google Colab GPU. All speed and memory measurements were done on the
Colab machine's regular CPU, since a CPU is what field hardware actually has. The main tests used 2 CPU threads.
We repeated them with 1 thread as a rough estimate for a small single-core device. We used PyTorch
2.14.

# 5. Results

Table 1 summarizes every model. The sections below go through the results one question at a time.

| Model | Accuracy (± std) | Macro-F1 | File size (MB) | ms / image (batch 1) | Images/s (batch 16) | Peak RAM (MB, batch 1) |
|---|---|---|---|---|---|---|
| FP32 | 90.2 ± 0.8% | 0.885 | 9.26 | 50.8 ± 3.5 | 22.9 | 38.7 |
| FP16 | 90.2 ± 0.8% | 0.885 | 4.67 | 941.5 | — | 13.8 |
| INT8 QAT | 87.3 ± 0.9% | 0.833 | 2.37 | 17.7 ± 3.3 | 76.6 | 10.2 |
| INT4 QAT | 88.5 ± 0.8% | 0.862 | 1.31 | 21.3 ± 0.2 | 76.7 | 10.1 |
| INT3 QAT | 88.2 ± 0.8% | 0.856 | 1.04 | 21.5 ± 0.2 | 68.9 | 10.2 |
| INT2 QAT | 53.7 ± 1.4% | 0.395 | 0.78 | 19.9 ± 3.5 | 68.6 | 10.3 |
| 1.58-bit QAT | 78.4 ± 1.1% | 0.732 | 0.67 | 21.6 ± 0.2 | 75.9 | 10.2 |
| 1-bit QAT | 71.7 ± 1.2% | 0.628 | 0.51 | 21.2 ± 0.6 | 73.8 | 10.2 |
| INT8 PTQ | 79.1 ± 1.0% | 0.752 | 2.37 | 21.3 | — | 9.9 |
| INT4 PTQ | 64.9 ± 1.2% | 0.598 | 1.31 | 21.2 | — | 10.1 |
| INT3 PTQ | 13.3 ± 0.9% | 0.054 | 1.04 | 21.1 | — | 10.1 |
| INT2 PTQ | 2.0 ± 0.4% | 0.002 | 0.78 | 21.4 | — | 10.2 |
| 1.58-bit PTQ | 3.3 ± 0.5% | 0.004 | 0.67 | 15.7 | — | 9.9 |
| 1-bit PTQ | 7.6 ± 0.7% | 0.006 | 0.51 | 21.1 | — | 10.3 |

: **Table 1.** All 14 models, MobileNetV2 at 224 px on the ENA24 test set (1,475 crops). Timing is on the
Colab CPU with 2 threads; ± for timing shows how much the time varied over 3 separate runs. PTQ and FP16 models
were timed once at batch 1 only, since their accuracy already rules them out (PTQ) or their speed does (FP16).
Random guessing would score 4.5%.

## 5.1 Accuracy (RQ3)

![**Figure 2.** Test accuracy (left) and macro-F1 (right) at each precision, for QAT and PTQ. Error bars are 95%
bootstrap confidence intervals. With QAT, accuracy stays within 3 points of FP32 down to 3 bits. PTQ is already
11 points worse at 8 bits and close to random guessing at 3 bits and below.](../figures/01_accuracy_vs_bits.png)

The most important result is that **how you quantize matters more than how many bits you keep** (Figure 2). With
QAT, INT8, INT4 and INT3 all land between 87.3% and 88.5%, within 3 points of FP32's 90.2%. Their confidence
intervals overlap each other, so we do not rank them against one another. Even the 1-bit model, where every
weight in the quantized layers is just +1 or −1, still gets 71.7%.

PTQ does much worse at every level. It already loses 11 points at INT8 (79.1%) and 25 points at INT4 (64.9%). At
INT3 and below it scores between 2% and 13%, close to random guessing (4.5%). At 3 bits, retraining is the
difference between 88.2% and 13.3% accuracy. The INT8 PTQ loss is larger than is often reported for 8 bits.
Two things may explain this: MobileNetV2 is known to be harder to quantize after training than larger
networks [@nagel2019datafree], and PTQ only had 512 images to set its ranges. We did not test which of these
mattered most.

**The INT2 surprise.** INT2 QAT (53.7%) did worse than both ternary (78.4%) and binary (71.7%), even though it
has more possible values per weight. We have two likely explanations but did not test either one. First, the
2-bit grid {−2, −1, 0, +1} is lopsided, unlike ternary's balanced {−1, 0, +1}. Second, INT2's training started
badly: validation accuracy dropped to 19% after its first pass through the training data (one epoch), and it
only climbed back to 49% by the end of its 6 epochs. Ternary also got 6 epochs, but it started from a much better
point (44% after its first epoch). The 1-bit model got 10 epochs.

**Which species pay the price.** Average accuracy hides which species lose out (Figure 3). At 1 bit, common and
distinctive species barely change: *American Crow* drops from 0.99 to 0.89 F1 and *Virginia Opossum* from 0.96 to
0.91. Rare or easily confused species drop much further: *Woodchuck* falls from 0.86 to 0.29, and *Horse*, with
only 13 test crops, falls from 1.00 to 0.00. At INT2, three species (*Bird*, *Bobcat* and *Horse*) are never
predicted correctly. Anyone using a heavily compressed model should check the species they care about, not just
the overall accuracy.

![**Figure 3.** F1 score for each species (columns) at each precision (rows), QAT models. Darker is better. Rows
down to INT3 stay mostly close to FP32, with a few drops (for example *Woodchuck* at INT8). Below that, the rarest and most easily confused species (*Horse*,
*Woodchuck*, *Bobcat*) lose the most, while common species such as *American Crow* and *Virginia Opossum* hold up.
Horse has only 13 test crops, so its row is noisy.](../figures/08_per_class_f1_heatmap.png)

## 5.2 Storage (RQ1)

![**Figure 4.** Test accuracy against file size (log scale). Circles are QAT and float models, squares are PTQ. Up
and to the left is better. At every file size, the QAT model beats the PTQ model, and INT4/INT3 QAT sit close to
FP32's accuracy at about one-eighth of the size.](../figures/07_accuracy_vs_storage.png){width=70%}

Every step down in bits made the file smaller (Figure 4). The bit-packed files shrink from 9.26 MB for FP32 to
2.37 MB at INT8 (3.9× smaller), 1.31 MB at INT4 (7.1×), 1.04 MB at INT3 (8.9×), 0.67 MB for ternary (13.8×) and
0.51 MB for binary (18.2×). The savings are a bit less than the simple 32 / bits ratio would suggest, because a
few layers stay at 8 bits and each filter also stores its scale. This is likely also why the gains level off at the
lowest bit-widths.

For a device where storage is the main limit, INT4 QAT is the best choice in our results: it is within 2 points
of FP32's accuracy at one-seventh the size. INT3 is slightly smaller with about the same accuracy. Below 3 bits,
each further saving costs a lot of accuracy.

## 5.3 Latency, throughput and memory (RQ1, RQ2)

![**Figure 5.** Peak memory while running, at batch 1 (left) and batch 16 (right). Each bar is split into the
memory needed to load the model (blue) and the working memory used during the run (orange). With 16 images at
once, FP32 needs about 235 MB while every integer model needs about 37 MB.](../figures/03_memory_breakdown.png)

**Speed.** At batch 1, INT8 QAT takes 17.7 ms per image compared to 50.8 ms for FP32, which is 2.9× faster. At
batch 16, integer models process 69–77 images per second compared to 23 for FP32. Going below 8 bits gave **no
extra speed**: every integer model, from INT8 down to 1-bit, runs at about 18–22 ms per image. This is a limit of
the software, not of the models. PyTorch can only do 8-bit integer math on a CPU, so a 4-bit or 1-bit model still
runs its math in 8 bits. Its file is truly smaller, but the CPU does the same amount of work. Getting a speed-up
from fewer bits would need software or hardware that can do 4-bit or 1-bit math directly.

**FP16 is slower, not faster.** FP16 halves the file size with no accuracy loss, but it took 941.5 ms per image,
18.5× slower than FP32. PyTorch has no fast way to run 16-bit float models on most CPUs, so a smaller float
file can actually be a bad trade on field hardware.

**Memory.** At batch 1, INT8 uses 10.2 MB of peak memory compared to 38.7 MB for FP32, a 74% reduction. The gap
gets much bigger when images are processed together (Figure 5): at batch 16, FP32 needs about 235 MB, while every
integer model needs about 37 MB, around 6× less. As with speed, all integer models use about the same memory,
because they all run on the same 8-bit math.

**Batch size.** Processing several images at once helped less than we expected. INT8 went from about 60 to 77
images per second between batch 1 and batch 16 (1.3×), and FP32 stayed between 22 and 30 images per second.
For a camera trap, this means processing one photo at a time as it comes in costs very little speed.

**One thread.** When we limited PyTorch to a single thread, integer models ran at 17.5–19.2 ms per image, about
the same as with 2 threads. FP32 ran at 31.6 ms, which is faster than its 2-thread time of 50.8 ms. A single-thread
model should not normally be faster than a two-thread one, so this most likely points to noise from sharing the Colab machine with
other users. With one thread, INT8 was 1.7× faster than FP32. The FP32 numbers on Colab are the least stable
measurements in this study, so the INT8 speed-up is somewhere between about 1.7× and 2.9× depending on the run.

## 5.4 Image size

![**Figure 6.** Accuracy (left) and time per image (right) at 128, 160 and 224 pixels, for FP32 and three QAT
models. Shrinking the input from 224 to 128 pixels makes INT8 2.3× faster while accuracy stays about the same.
The 1.58-bit model is the exception: it loses much more accuracy at small sizes.](../figures/11_resolution_effect.png)

Because lower bit-widths did not make the model any faster, we also tried shrinking the images instead
(Figure 6). Going from 224 to 128 pixels cut INT8's time from 17.7 to 7.7 ms per image (2.3× faster), and accuracy
stayed at 87.4%. INT4 at 128 pixels ran in 7.5 ms with 86.8% accuracy. FP32 lost only about 1 point at 128 pixels
(88.9%). The ternary model was the exception: it dropped from 78.4% at 224 pixels to 62.8% at 128 pixels, so very
low-bit models seem to need the extra detail.

One caveat: the 128 and 160 pixel QAT models were trained for 4 epochs at every level, which is different from
the 224 pixel models. INT8 at 224 pixels got only 2 epochs, which may be why INT8 at 160 pixels (88.3%) scored
slightly higher than INT8 at 224 pixels (87.3%). Ternary at 224 pixels got 6 epochs, so part of its drop at
smaller sizes may come from shorter training rather than from the smaller images.

Combining INT8 with 128-pixel images gives a model that is 3.9× smaller and about 6.6× faster than the FP32
baseline at 224 pixels, while losing under 3 points of accuracy. For speed on CPU, **shrinking the image helped
more than cutting bits below 8**.

# 6. Discussion and Limitations

**Was our hypothesis right?** Only partly. File size did shrink with every bit, as we expected. But speed and
memory stopped improving at 8 bits, which we did not expect. Accuracy also held up much further than we predicted.
With QAT, the model kept nearly full accuracy down to 3 bits and only lost a lot at 2 bits and below. The full
collapse we predicted only happened with PTQ.

**What this means in practice.** If storage is the problem, for example sending model updates over a slow
connection or fitting many models on a small device, INT4 or INT3 QAT keeps almost all of FP32's accuracy at a
seventh to a ninth of the size. If speed or memory is the problem on today's CPUs, INT8 is the level that helps,
and shrinking the input image helps on top of that. Below 8 bits only saves storage unless the hardware has
low-bit math. In every case, PTQ alone is not enough for MobileNetV2 on this data; the model needs to be retrained
with the rounding in place.

**Limitations.**

1. **One model and one dataset.** We only tested MobileNetV2 on ENA24. We planned to also test ResNet18 but did not. Results may differ for other networks or for camera traps in other regions.
2. **One training run per model.** Our confidence intervals reflect which test images were sampled, not how much
   results vary between training runs. This is why we do not rank INT8, INT4 and INT3 against each other.
3. **No real field hardware.** All timing was done on a shared Colab CPU. One thread is only a rough estimate for
   a small device, and the shared machine added noise, especially to the FP32 timings.
4. **No low-bit math.** Sub-8-bit models run on 8-bit math, so we cannot say how fast they would be on
   hardware that supports 4-bit or 1-bit operations.
5. **Unexplained results.** We did not test why INT2 did worse than 1-bit, or why INT8 PTQ lost as much as it did.
6. **The detector is not compressed.** MegaDetector is a much bigger model than our classifier, and we left it
   at full precision. MegaDetector may also have been trained on ENA24 photos, which is why we measured accuracy on
   hand-labeled crops only.

**Future work.** The next steps are to run the models on a Raspberry Pi or a board with an AI accelerator and
measure energy per photo (the repository already includes a Docker setup limited to 1 CPU and 1 GB of RAM, and an
export path for ARM); compress MegaDetector as well; try a balanced 2-bit grid and longer INT2 training; repeat
training with several seeds; and test on other camera-trap datasets.

# 7. Conclusion

Quantization is worth it for camera-trap classifiers, as long as the model is retrained with QAT. In our
experiments, QAT kept accuracy within 3 points of FP32 down to 3 bits, with a file 8.9× smaller, while PTQ alone lost
accuracy at every level and failed below 4 bits. On a regular CPU, INT8 was up to 2.9× faster and used 74% less memory than FP32, but lower
bit-widths only saved storage, and shrinking the input image was a better way to gain more speed. Our recommended
model is INT4 QAT: 88.5% accuracy in a 1.31 MB file, 7× smaller than the original. Everything needed to reproduce
these results is in the repository, either through `notebooks/Colab_Pipeline.ipynb` or the commands in the README.

# References
