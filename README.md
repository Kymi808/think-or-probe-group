# Think-or-Probe

A recommender chooses whether to use its Fast ranking (**F**), spend extra neural computation (**S**), retrieve collaborative memory (**M**), or explore for useful feedback (**E**). Every served recommendation can receive feedback.

## Setup

Use Python 3.11 or newer. Download the [model/data bundle](https://github.com/Kymi808/think-or-probe-group/releases/tag/v1.0.0) and extract it beside this repository. Keep the `think-or-probe-bundle` folder outside Git. Repository access is required for the download.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
think-or-probe verify --bundle ../think-or-probe-bundle
```

The bundle contains all three component seeds, trained routers, retrieval indexes, development histories, and prepared training/evaluation tables. Memory uses auxiliary Big-Matrix training histories. Final-test responses are excluded, and recommendation accepts only the included development users. Do not commit the bundle to Git.

## Run

```bash
# One recommendation; CPU is the portable default.
think-or-probe recommend --bundle ../think-or-probe-bundle

# Adapted Slow and Explore.
think-or-probe recommend --bundle ../think-or-probe-bundle --system adapt_S_and_E

# Execute a specific resource.
think-or-probe recommend --bundle ../think-or-probe-bundle --action E

# Give actual observed feedback after each recommendation.
think-or-probe recommend --bundle ../think-or-probe-bundle --interactive

# Original components: evaluate router decisions on saved matched outcomes.
think-or-probe evaluate --bundle ../think-or-probe-bundle --actions FSME
think-or-probe evaluate --bundle ../think-or-probe-bundle --actions FS
think-or-probe evaluate --bundle ../think-or-probe-bundle --actions FE
```

Use `--seed 566`, `567`, or `568`; `--horizon 2`, `5`, or `10`; and `--router-seed 566` through `570`. Recommendation also accepts `--device cpu`, `mps`, or `cuda`. No silent device fallback occurs. Interactive feedback is supplied by the operator and is not reported as experimental evidence.

`evaluate` uses the original-component, Fast-occupancy validation tables: one selected resource followed by Fast. These tables are separate from serving inputs. This command does not reproduce repeated-policy evaluation or the entire experimental campaign. Saved compute costs retain their original units and are not a latency benchmark for the machine running this demo.

## Optional training

The pretrained models are sufficient for normal use. Retrain a router from the bundle's meta-training tables:

```bash
think-or-probe train-router --bundle ../think-or-probe-bundle \
  --recipe mlp_gain --output outputs/router.pt
think-or-probe evaluate --bundle ../think-or-probe-bundle \
  --checkpoint outputs/router.pt
```

The six router recipes are in `configs/training.json`. The MLP uses 20 epochs. Fitting uses training users only; preprocessing is fitted on those users. Evaluation users are never used for training or recipe selection.

`train-component` supports Fast, Slow, Memory, response, and continuation heads on separately prepared training tensors. Run `--help` for arguments; the input schema is documented in `training.py`. These compact head-fitting utilities are optional new fits, not bit-for-bit reproductions of historical multi-stage training. The encoder remains frozen. Raw-data preparation, full component cross-fitting, aggregation rounds, and the complete experiment supervisor are outside this distribution.

## Code

- `runtime.py`: pretrained loading and recommendation.
- `backbone.py`, `fast.py`, `slow.py`, `components.py`: neural components.
- `candidates.py`, `retrieval.py`, `memory_*`: candidate and memory retrieval.
- `explore.py`, `adapted_explore.py`: hypothetical response planning.
- `router.py`, `training.py`, `evaluation.py`: fitting and comparison.

```bash
python -m unittest discover -s tests -v
```

The bundled routers are the initial fixed-state fits; later aggregation/refinement and repeated-policy results are outside this package. Development results are not independent confirmation. Backend repeatability and an intermittent forward assertion remain unresolved limitations. Successful demo inference does not establish deterministic historical training or reproduce all recorded experimental results.
