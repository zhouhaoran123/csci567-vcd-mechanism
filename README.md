# VCD / POPE Mechanism Study

CSCI 567 course project: a scoped reproduction of Visual Contrastive Decoding (VCD) and a controlled study of errors caused by its noisy-image branch.

## Current status

**Stage 1: repository scaffold and source/version records.** Experiment runners, dataset preparation, and analysis are not implemented yet. No new inference results are claimed here.

The earlier 60-question RTX 4090 feasibility case is outside this repository. Its dependency and model records are used as historical references only; they are not results of the planned full experiment.

## Research scope

- Model: LLaVA-1.5-7B, FP16, batch size 1; inference only.
- Benchmark: the nine official POPE conditions (COCO / A-OKVQA / GQA × random / popular / adversarial), 27,000 questions total.
- Seeds: 42–46. Noise steps: 200, 500, 800, and 999, plus a genuinely clean input.
- Main question: does image noise primarily increase false object-presence judgments or missed detections, and which error transitions explain VCD's gains?
- Planned controls: regular decoding, noisy-only decoding, full VCD, a matched mask-and-scaling control without noisy-logit subtraction, and greedy decoding.

This is a reproduction of selected LLaVA/POPE results, **not the entire VCD paper**. The alternative explanation is informed by existing research and is not claimed as a new discovery.

## Repository map

| Directory | Purpose |
| --- | --- |
| `configs/` | Pinned sources and the planned experiment matrix |
| `docs/` | Agreed plan, stage status, and contribution records |
| `environment/` | Historical Linux/CUDA dependency lock and provenance |
| `src/`, `scripts/`, `tests/` | Reserved for implementation and correctness checks |
| `third_party/` | Instructions for the pinned upstream source; not downloaded yet |
| `results/` | Future raw experiment outputs; ignored except for its README |
| `analysis/` | Future aggregation, figures, and tables |
| `report/` | Future four-page report, references, and appendix |

## Data and compute policy

Development, documentation, and Git synchronization happen locally. Dataset images, model weights, caches, and inference runs belong on the course server's persistent `/workspace` volume. No server is launched as part of Stage 1.

Do not commit credentials, model weights, datasets, or raw prediction logs. After experiments, back up outputs separately and commit the small aggregate tables, figures, configurations, and provenance needed for review.

There is no working inference command yet. Follow [the execution plan](docs/PROJECT_PLAN.md) and [stage status](docs/STATUS.md); do not treat the planned configuration as implemented behavior.

## Sources

- [Course requirements](https://spkreddy.org/csci567project.html)
- [VCD paper](https://arxiv.org/abs/2311.16922) and [official implementation](https://github.com/DAMO-NLP-SG/VCD)
- [The Mirage of Performance Gains](https://arxiv.org/abs/2504.10020): prior work relevant to the alternative explanation
- [Course Jetstream2 guide](https://github.com/Saipraneet/jetstream2-guide)

The team's report analysis and conclusions must be authored and understood by the team. Record AI assistance and reuse of previous work in the appendix, as required by the course.
