# When does a color patch become a shortcut?

NYU Deep Learning, Fall 2026 · Project 3

Does the order of exposure to a predictive color matter when the total number of patches is fixed? On MNIST the CNN scored 79.20% under conflicting colors when patches were introduced gradually, versus 56.66% when removed gradually. The effect did not generalize consistently to Fashion-MNIST or the MLP. Read ShortcutLearning.pdf for methods, figures, limitations and references.

## Verify the archived results offline

With NumPy and pandas installed, run `python audit.py` from the repository root. It checks the 96 prediction archives against the JSON records and both CSV tables without training or downloading data. The seven measures are percentages of all test images. To rebuild [the paper](ShortcutLearning.pdf) from the saved figures and tables, install ReportLab and Pillow as well and run `python report.py`.

## Reproduce the experiments

Run from this directory in Linux with Python 3.12. The original run used PyTorch 2.15.0+cpu on an AMD EPYC CPU, one PyTorch thread per process. A GPU is optional. For a CPU install:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python analyze.py
python report.py
bash reproduce.sh
python verify.py replication
```

The first two scripts audit the supplied predictions, render plots and build the manuscript. The shell script retrains all 96 configurations in replication/ and reruns analysis there. Training skips existing JSON records, so choose a fresh OUT directory for a new experiment. The script uses about six cumulative minutes of measured training/evaluation time on the reference host, plus imports and data loading. Data downloads require internet. Checksums in checksums.txt cover the compressed IDX files. For a quick look, read results/runs.csv without installing anything.

For Colab, unzip the project in /content and open Review.ipynb. The notebook reads the saved outputs first. Its optional training cell uses the available runtime. DEVICE=cuda bash reproduce.sh also works with a compatible GPU build of PyTorch. GPU execution was not tested. Hardware or library changes can alter predictions. verify.py is a strict equality test intended for matching CPU environments. Compare grouped metrics for other configurations.

## Experiment map

- run.py loads [MNIST](https://storage.googleapis.com/cvdf-datasets/mnist/train-images-idx3-ubyte.gz) and [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist), creates the patch interventions and trains the CNN and MLP. residual.py runs the additional two-block residual CNN. No pretrained weights. All convolutions use stride 1 and padding 1. No dropout or batch normalization. Adam defaults except lr 0.002. Seven epochs, batch 200, cross-entropy. The split uses NumPy seed 2026, 8000 train, 1000 validation and 10000 official test images per dataset.
- Each seed (11, 22, 33) runs 7 CNN schedules per dataset, 5 extra MNIST agreement values, 3 extra MNIST sizes, 5 MLP and 5 residual runs. 32 conditions × 3 seeds. Training uses the same seed-dependent permutations within each paired schedule comparison. At p=100 a cue is always correct when visible. Only agreement sweeps include wrong colors during training.
- JSON names encode dataset, seed, policy, percent agreement, side length and model. always and clean mean always visible and never visible. fixed means half visible. fade means decreasing visibility, reverse increasing. early and late are the exploratory final-epoch controls added after the main results. Epoch curve columns are visible count, average batch loss, absent validation accuracy and cyclic conflict validation accuracy. JSON seconds cover training and evaluation.
- NPZ files contain true labels y, wrong cue IDs wrong, predicted classes for aligned/absent/random/conflict and confidence for conflict. Accuracy, follow (predict the assigned wrong cue), flip (prediction changed relative to absent) and lost (correct absent then followed wrong cue) use all 10000 test images as denominator, in percent. summary.csv has two header rows for mean and sample SD. Plots use archived data. report.py contains the interpretation of the original run and should be revisited if experiments change.
- Use verify.py to compare the predictions and confidence values after a fresh CPU run. The offline audit checks saved outputs only.

## Attribution

OpenAI ChatGPT/Codex assisted with study design, code, running experiments, analysis and writing. Team metadata is stored in team.json. The report embeds Latin Modern fonts from [CTAN](https://ctan.org/pkg/lm) under the included GUST Font License. The original datasets remain with their respective providers. See the report for the papers that motivated this study.
