# Visual Contrastive Decoding on POPE

CSCI 567 · Fall 2026 · Haoran Zhou, Jinhai Yan and Manoj Manivannan

This repository reproduces the LLaVA-1.5-7B POPE comparison in [Leng et al., Visual Contrastive Decoding](https://arxiv.org/abs/2311.16922) and measures false positives and false negatives as image noise varies. It includes the confusion counts from all 270 formal runs. The scripts below reproduce the summaries on a CPU or rerun inference with the original model and images.

## Rebuild the tables and figure on a CPU

Run from the repository root with Python 3.9 or later. The first command uses only the standard library.

```bash
python analyze.py
python -m pip install matplotlib==3.9.4
python analyze.py --plot
```

- `counts.csv` contains one row per method, dataset, setting and seed. Each row covers 1,500 positive and 1,500 negative questions.
- `outputs/summary.csv` reports the mean and sample standard deviation over three seeds. Each seed contributes one average over the nine dataset/setting combinations.
- `outputs/by_setting.csv` reports the same statistics separately for each combination.
- `outputs/noise_trends.pdf` and `.png` show the four noise steps for the two methods that use a noisy image.

All reported metrics are percentages. The plot uses FP and FN divided by **all questions**. The tables also include FPR = FP / (FP + TN) and FNR = FN / (FN + TP). Scoring follows [the upstream POPE evaluator](https://github.com/DAMO-NLP-SG/VCD/blob/d6568ff81b8fd306a49e630df44f2db5c2300191/experiments/eval/eval_pope.py), including its handling of noncanonical answers. The counts come from the run records, so rounding and manual transcription in draft tables can produce differences.

## Protocol

Each condition uses MS COCO, A-OKVQA and GQA with random, popular and adversarial POPE questions. We evaluated 3,000 questions per split for seeds 42, 43 and 44. The 54 reproduction runs and 216 additional runs yield 810,000 responses. The original-image and full VCD T=999 results are reused across comparisons.

| Method | Input and decoding | Noise steps | Runs |
| --- | --- | --- | ---: |
| `baseline` | Original image, regular sampling | — | 27 |
| `matched` | Original image, VCD scaling and candidate filter | — | 27 |
| `noisy_only_T*` | Distorted image, regular sampling | 200, 500, 800, 999 | 108 |
| `vcd_T*` | Original and distorted images, VCD sampling | 200, 500, 800, 999 | 108 |

For clean logits z and distorted logits z′, full VCD samples from (1 + α)z − αz′. The matched control uses (1 + α)z. Both retain tokens with clean logits at least max(z) + log(β). We use α = 1 and β = 0.1.

The [upstream LLaVA evaluator](https://github.com/DAMO-NLP-SG/VCD/blob/d6568ff81b8fd306a49e630df44f2db5c2300191/experiments/eval/object_hallucination_vqa_llava.py) supplies the prompt, preprocessing and generation loop. We use the llava_v1 conversation template, FP16, batch size 1, sampling at temperature 1 and top-p 1, top-k passed as None, and a 1,024-token limit. Noise is drawn on the CPU after image preprocessing. Each formal run starts a new seeded process, restores the random state after one warm-up generation and samples continuously in the original question order. The reproduction used a 20 GB A100 allocation. The additional runs used two processes sharing one 40 GB A100. The commands below run sequentially.

## Rerun inference on Linux

Use one visible CUDA GPU. The recorded environment used Python 3.9.25, PyTorch 2.0.1 with CUDA 11.8 and Transformers 4.31.0. Download the upstream code and install dependencies in a fresh environment.

```bash
python3.9 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
git clone https://github.com/DAMO-NLP-SG/VCD.git VCD
git -C VCD checkout d6568ff81b8fd306a49e630df44f2db5c2300191
python prepare.py --questions-only
python prepare.py
```

`prepare.py` checks the nine POPE files, downloads the required COCO val2014 and Visual Genome images, and verifies their combined checksum. If an image URL is unavailable, place the corresponding original JPEG in `data/images/` under the filename in the POPE record and retry. The script downloads [LLaVA](https://huggingface.co/liuhaotian/llava-v1.5-7b) and [CLIP](https://huggingface.co/openai/clip-vit-large-patch14-336) at the revisions in `sources.json`, verifies each model file and points the local LLaVA configuration at the downloaded vision encoder. Rerun preparation if you move the checkout.

```bash
export CUDA_VISIBLE_DEVICES=0
python run.py --suite all --list
python run.py --method baseline --dataset coco --setting random --seed 42
python run.py --suite reproduction
python run.py --suite extensions
python analyze.py --answers answers --plot
```

The first command after GPU selection lists the 270 jobs. The single-run example evaluates one full split. Completed files are checked for question alignment and skipped on subsequent runs. Each new result is published only after all 3,000 rows pass validation. An interrupted run restarts from its first question. Use distinct runs for concurrent processes.

Predictions are stored as `answers/<method>/<dataset>_<setting>_seed<seed>.jsonl`. The scoring command also accepts this directory from an extracted prediction archive, in which case only the pinned VCD checkout with the question files is needed. It writes freshly scored counts to `outputs/counts.csv`. Compare them with the included counts using `diff -u counts.csv outputs/counts.csv`. Hardware and library changes can affect stochastic outputs.

## Appendix pilot

`python run.py --suite pilot` evaluates four methods on 50 COCO Random images (300 questions, seed 42, T=999 for noisy methods). The pilot uses a fixed image selection, noise keyed by image and sampling keyed by question. Its predictions go to `pilot_answers/`. The formal comparison uses the paper's sequential sampling protocol throughout. Only formal runs enter the summary tables and plot.
