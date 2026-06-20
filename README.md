# AAPA

Official code release for **AAPA: Adversarially Anchored Preference Alignment for Post-Training of Large Language Models**.

AAPA augments GRPO-style post-training with a sentence-level adversarial anchoring signal. This repository focuses on the A-GRPO implementation built on top of `verl`, and supports Qwen3 and Qwen3.5 training. A-SFT and A-CHORD were implemented on different training frameworks; interested users can adapt them by following the AAPA-specific changes released here.

Paper: https://arxiv.org/abs/2509.25148

Hugging Face paper page: https://huggingface.co/papers/2509.25148

Hugging Face collection: https://huggingface.co/collections/Jingleqian/aapa-6a323ffa0f9672d4662e0200

## News

- We migrated the implementation to a recent `verl` codebase, enabling Qwen3.5 training support.
- We provide an example 0.8B length-adversarial GRPO training script.
- Processed data and released checkpoints are provided on Hugging Face.

## Installation

We recommend creating and activating a clean conda environment before installation. The reference setup uses Python 3.11 and CUDA 12.8. Under a CUDA 12.8 environment, the installation script can be used directly:

```bash
conda create -n aapa python=3.11 -y
conda activate aapa
bash scripts/install_aapa_env.sh
```

The script installs the local `./verl` package in editable mode. It also clones NVIDIA Megatron-LM tag `core_v0.16.0` into `third_party/Megatron-LM` and installs it in editable mode. To use an existing Megatron-LM checkout:

```bash
AAPA_MEGATRON_DIR=/path/to/Megatron-LM bash scripts/install_aapa_env.sh
```

## Data

The training data is released on Hugging Face at
[`Jingleqian/AAPA-data`](https://huggingface.co/datasets/Jingleqian/AAPA-data).

This GitHub repository includes small sampled parquet files under `sampledata/` for smoke tests and script validation:

Each training split contains 500 sampled examples, and `test.parquet` contains 100 validation examples. For full training, download the released Hugging Face data and set `AAPA_DATA_DIR` or the explicit file overrides used by the training script.

## Checkpoints

We release two A-GRPO checkpoints on Hugging Face:

- [Jingleqian/AAPA-06B](https://huggingface.co/Jingleqian/AAPA-06B)
- [Jingleqian/AAPA-8B](https://huggingface.co/Jingleqian/AAPA-8B)

These checkpoints are not stored in this GitHub repository. Download them from Hugging Face when running inference or evaluation.

## Training Example

The following command launches a 0.8B IFBench length-adversarial GRPO run:

```bash
conda activate aapa
export WANDB_API_KEY=<your-wandb-key>

bash scripts/train_grpo_08b_ifbench_length.sh
```

Common overrides:

```bash
AAPA_MODEL_PATH=Qwen/Qwen3-0.6B \
AAPA_IFBENCH_FILE=sampledata/ifbench_verl_data_allpass.parquet \
AAPA_NGPUS=2 \
AAPA_EXPERIMENT_NAME=aapa_08b_ifbench_length \
bash scripts/train_grpo_08b_ifbench_length.sh
```

The script enables AAPA's adversarial loss through:

```text
actor_rollout_ref.actor.use_adv_loss=True
actor_rollout_ref.actor.adv_loss_coef=0.001
reward.custom_reward_function.name=aligning_batch_adv_compute_score
```

By default, the example uses a length-based anchoring signal:

```text
reward_kwargs.sim_cal_method=length
```

We also provide a BGE-M3 discriminator example:

```bash
AAPA_BGE_IP=<discriminator-host> \
AAPA_BGE_PORT=<discriminator-port> \
bash scripts/train_grpo_08b_ifbench_bge_m3.sh
```

POLAR or other external discriminators can follow the same pattern as the BGE-M3 script: run the discriminator as a service, set the corresponding `sim_cal_method`, `adv_model_name`, `adv_ip`, and `adv_port`, and keep the AAPA actor-side loss configuration unchanged.

## Acknowledgements

This codebase builds on the excellent open-source `verl` framework. We also thank the authors and maintainers of POLAR, BGE-M3, Qwen, Hugging Face Transformers, vLLM, and related open-source projects that make this research possible.

## Citation

```bibtex
@article{aapa2025,
  title={AAPA: Adversarially Anchored Preference Alignment for Post-Training of Large Language Models},
  author={Faqiang Qian and Kang An and Weikun Zhang and Ziliang Wang and Xuhui Zheng and Liangjian Wen and Yong Dai and Mengya Gao and Yichao Wu},
  journal={arXiv preprint arXiv:2509.25148},
  year={2025}
}
```
