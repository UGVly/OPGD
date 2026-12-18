# OPGD — Step Ahead, Distill Back (ICLR 2027)

[Project page](https://ugvly.github.io/OPGD/) · [Paper (PDF)](src/paper.pdf) · [Citation](#citation)

**On-Policy Gradient Distillation** — veRL-based implementation of the paper
*"Step Ahead, Distill Back: One-Step RL-Guided On-Policy Distillation"*
(Zhou Jiang, Ruotian Peng, Haoquan Zhang, Yandong Wen, Zhen Liu).

On-policy distillation (OPD) gives dense token-level supervision to reasoning
models, but it is usually supplied by a *fully reward-trained* expert in a
train-then-distill workflow. OPGD shows that a teacher only **one reward-gradient
step ahead** of the student is already enough: every iteration rebuilds the
teacher from the current actor, so it inherits accumulated learning while one
SGD step supplies fresh guidance from the latest verified outcomes. This
repository is built on [G-OPD](https://github.com/RUCBM/G-OPD) and
[veRL](https://github.com/volcengine/verl); we are grateful to their authors
for releasing these codebases.

## Method

Each training step reuses a single rollout batch for two jobs — construct the
teacher, then distill it back into the actor:

1. Sample $G$ responses per prompt from $\pi_{\theta_k}$ and evaluate verifier
   rewards.
2. Compute group-normalized (GRPO) advantages and the outcome gradient:

   $$ A_i = \frac{R_i - \bar{R}_{q_i}}{\sigma_{q_i} + \varepsilon}, \qquad g_k = \sum_{i,t} w_{it}\, A_i\, s_{it}, \quad s_{it} = \nabla_\theta \log \pi_{\theta_k}(x_{it}\mid c_{it}) $$

3. Construct a **virtual teacher** with one stateless SGD step
   ($\alpha$ is the lookahead rate, independent of the actor's learning rate):

   $$\theta^E_k = \theta_k + \alpha\, g_k.$$

4. Measure the teacher–student log-ratio on the sampled tokens — this is the
   signed token-level OPD advantage:

   $$d_{it} = \log \pi_{\theta^E_k}(x_{it}\mid c_{it}) - \log \pi_{\theta_k}(x_{it}\mid c_{it}).$$

5. Restore the actor exactly and optimize it with the *detached* advantages:

   $$L_{\mathrm{OPGD}}(\theta) = -\sum_{i,t} v_{it}\,\mathrm{sg}[d_{it}]\,\log \pi_\theta(x_{it}\mid c_{it}).$$

6. Advance the real optimizer and scheduler exactly once.

Linearizing step 4 gives the NTK view of **contextual credit** — a token's
coefficient sums the batch outcome signal over its score similarities with every
other sampled token:

$$d_{it} \approx \alpha\, s_{it}^\top g_k = \alpha \sum_{j,u} w_{ju} A_j\, \underbrace{s_{it}^\top s_{ju}}_{K(it,ju)}.$$

This is why the same token can receive opposite advantages in different contexts,
and why responses with zero group advantage still get a signal from the rest of
the batch. The induced update reweights the outcome gradient through the actor's
local geometry while preserving nonnegative first-order alignment:

$$h_k = -\nabla_\theta L_{\mathrm{OPGD}}(\theta_k) \approx \alpha F_k g_k, \qquad F_k = \sum_{i,t} v_{it}\, s_{it} s_{it}^\top, \qquad g_k^\top h_k \approx \tfrac{1}{\alpha}\, \sum_{i,t} v_{it} d_{it}^2 \ge 0.$$

For a fixed number of equally weighted tokens per response, keeping the
largest $|d_{it}|$ maximizes first-order alignment. OPGD distills all tokens by
default. The top-10% variant sets `advantage_top_fraction = 0.1`.

## Results

**Qwen3-4B** mean Pass@1 across AIME24, AIME25, HMMT-Feb25, and HMMT-Nov25,
with 32 completions per problem. Each budget is measured in training updates.

| Method                | Budget | Mean Pass@1 |
|-----------------------|--------|-------------|
| Base                  | —      | 0.157       |
| GRPO                  | 100    | 0.376       |
| GRPO (entropy 20%)    | 100    | 0.411       |
| DAPO                  | 100    | 0.429       |
| GRPO                  | 200    | 0.435       |
| GRPO (external ref.)  | 500    | 0.462       |
| **OPGD (full)**       | 100    | **0.468**   |
| **OPGD (top 10%)**    | 100    | **0.489**   |

OPGD (full) beats GRPO by 9.2 percentage points at the same 100-update budget,
and both OPGD variants surpass the 500-update external GRPO reference. Separate
training on coding prompts reaches GRPO's update-100 accuracy within 30–40
updates on HumanEval+, MBPP+, and LiveCodeBench v6. A Qwen3-8B run also shows
out-of-domain code gains, indicating the effect transfers beyond the training
task. An OPGD update is ~1.5× a GRPO update; the overhead is the virtual
backward pass and teacher scoring.

## Repository layout

- `verl/recipe/opgd/` — the OPGD recipe (trainer, controller, config,
  launchers, tests). Implementation details live in
  [`verl/recipe/opgd/README.md`](verl/recipe/opgd/README.md).
- `math_eval/` — math evaluation (AIME 2024/2025, HMMT 2025) and curve
  plotting.
- `code_eval/` — code evaluation (HumanEval+, MBPP+, LiveCodeBench).
- `src/paper.pdf` — the paper PDF.

## Environment

The launchers invoke `python` from the active environment and use veRL with
FSDP1, synchronous vLLM, and W&B. DeepMath scoring also requires
`math_verify` from [verl/requirements.txt](verl/requirements.txt). Check that
`python -c "from math_verify import parse, verify"` succeeds before training.

## Data and model download

All datasets and models are public and downloadable from Hugging Face. No
password or API key is stored in this repository.

Expected local layout (paths shown as used on the training host; any directory
works as long as the environment variables below point at it):

```
training-data/
├── Eurus/code_train.parquet            # CODE train
├── Eurus/code_validation.parquet       # CODE validation
├── DeepMath-103K/train_filtered_level6.parquet  # math train
├── AIME2024/test.parquet               # math validation
└── AIME2025/test.parquet               # math validation
```

**CODE (Eurus).** The code train/validation parquets are the code subset of
[`PRIME-RL/Eurus-2-RL-Data`](https://huggingface.co/datasets/PRIME-RL/Eurus-2-RL-Data)
in veRL parquet format (columns `data_source`, `prompt`, `ability`,
`reward_model`, `extra_info`):

```bash
huggingface-cli download PRIME-RL/Eurus-2-RL-Data --repo-type dataset
```

**Math train (DeepMath-103K).** A difficulty-filtered subset of
[`zwhe99/DeepMath-103K`](https://huggingface.co/datasets/zwhe99/DeepMath-103K):

```bash
huggingface-cli download zwhe99/DeepMath-103K --repo-type dataset
```

**Math validation (AIME 2024/2025).** AIME 2024 and
[`math-ai/aime25`](https://huggingface.co/datasets/math-ai/aime25) test sets,
converted to the same veRL parquet format.

**Base model.** The main math and code runs both use Qwen3-4B. The repository
also includes separate Qwen3-1.7B code experiments.

```bash
huggingface-cli download Qwen/Qwen3-4B
huggingface-cli download Qwen/Qwen3-1.7B
```

## Configuration

Host-specific paths and W&B settings are supplied through a `.env` file at the
repository root or through the environment:

```bash
MODEL_PATH=/path/to/Qwen3-4B                       # main math and code runs
TRAIN_FILE=/path/to/train_filtered_level6.parquet   # math train
VAL_FILE_2024=/path/to/AIME2024/test.parquet        # math validation
VAL_FILE_2025=/path/to/AIME2025/test.parquet        # math validation
WANDB_API_KEY=...
WANDB_ENTITY=...
WANDB_PROJECT=OPGD
WANDB_MODE=online
```

Pass the Eurus paths as Hydra overrides as shown below. Use `TAG_OVERRIDE`
to name a run and `OUT_OVERRIDE` to choose its checkpoint directory.

`.env.example` contains placeholders only. Put a rotated W&B key in the
ignored `.env` on the training host; credentials and experiment outputs are
never part of the synchronized source tree.

## Run

Run these examples from `verl/` with `MODEL_PATH` set to Qwen3-4B. They print
the resolved configuration. Replace the example paths and remove
`PRINT_CONFIG=1` to train. The 4B math launchers default to 300 updates, so
the commands below set the paper's 100-update budget explicitly.

```bash
PRINT_CONFIG=1 recipe/opgd/scripts/run_no_tricks_math_qwen3_4b.sh \
  trainer.total_training_steps=100
PRINT_CONFIG=1 recipe/opgd/scripts/run_advantage_top10_math_qwen3_4b.sh \
  trainer.total_training_steps=100
PRINT_CONFIG=1 recipe/opgd/scripts/run_no_tricks_code.sh \
  data.train_files=/path/to/Eurus/code_train.parquet \
  'data.val_files=[/path/to/Eurus/code_validation.parquet]'
```

Each run saves checkpoints under `<OUT>/global_step_*` and logs metrics to
W&B. Keep the resolved configuration alongside `<OUT>/records/launch.txt`.
That file records the command and launcher defaults before Hydra applies
command-line overrides.

The checked-in config is the reproducible no-tricks baseline: raw SGD virtual
step, prompt centering off, OPD/RL length denormalization off, adaptive scale
off, and all token/reward-group masks off. Optional behaviors are controlled
through Hydra overrides under `algorithm.opgd.*`, including normalized SGD
(`virtual_update`), adaptive distance rescale (`adaptive_virtual_scale`),
prompt-wise centering, length denormalization, Scale-OPGD, entropy/delta
selection, uniform-reward masking, advantage-bottom selection, and multiple
cross-fitted experts (`expert_count`; `rollout.n` must be divisible by the
expert count). The `advantage_top_fraction` switch ranks `abs(final_advantage)`
independently in each response; `0.1` is the top-10% launcher setting.

`PRINT_CONFIG=1` resolves a launcher without starting training. The no-tricks
launcher must report every optional fraction as `0` and every optional mask or
rescaling switch as `false`; the top-10% launcher changes only
`algorithm.opgd.advantage_top_fraction` to `0.1`. Entropy selection requests
the actor's `entropys` field explicitly, and `export_batch_dir` can be used for
diagnostic batch snapshots without enabling an entropy trick, for example with
`+algorithm.opgd.export_batch_dir=/tmp/opgd-export`.

## Evaluation

The paper reports scores from the standalone [G-OPD](https://github.com/RUCBM/G-OPD)
evaluation scripts. Training-time validation can give different scores.

- **Math.** For each run, select the checkpoint with the highest mean AIME24
  and AIME25 Pass@1 among the checkpoints evaluated every 10 updates within
  budget. The 500-update GRPO row uses a published checkpoint. For local
  evaluation, [eval_math.py](math_eval/eval_math.py) takes `--model_path`,
  `--input_file`, and `--output_file`. The Qwen3-4B math example uses
  `--n 32 --temperature 1.0 --top_p 1.0 --max_tokens 16384`. The
  [shell script](math_eval/scripts/run_eval_math.sh) hardcodes the base model.
- **Code.** Evaluate each checkpoint from update 10 to 100 in increments of
  10 with four completions per problem on HumanEval+, MBPP+, and LiveCodeBench
  v6. The [example scripts](code_eval/scripts/) need local model and dataset
  paths. The EvalPlus launcher expects a separate EvalPlus checkout and
  defaults to a single greedy completion. The LiveCodeBench launcher also
  runs generated code.

## Citation

```bibtex
@inproceedings{jiang2027opgd,
  title     = {{Step Ahead, Distill Back: One-Step RL-Guided On-Policy Distillation}},
  author    = {Jiang, Zhou and Peng, Ruotian and
               Zhang, Haoquan and Wen, Yandong and Liu, Zhen},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```
