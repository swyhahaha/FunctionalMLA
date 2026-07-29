# FunctionalMLA

This is the official implementation and evaluation artifact for **Beyond KV
Reconstruction: Functional Reconstruction for MLA Draft Models in Speculative
Decoding**, by Weiye Shi, Fanxu Meng, and Muhan Zhang.

The repository studies converted MLA models as speculative-decoding drafts.
It supports two conversion families:

- **TransMLA**, which converts GQA checkpoints to a DeepSeek-style latent-cache
  architecture.
- **MHA2MLA**, which applies S2-norm Partial RoPE and joint low-rank KV
  factorization.

For either family, **Functional Reconstruction** optimizes the converted
attention projections against the output of the original MHA/GQA attention
block. The matched Partial-RoPE baseline instead reconstructs the intermediate
Partial-RoPE function. Neither method uses verifier logits, verifier hidden
states, labels, or target-model training data.

## Artifact contents

```text
transmla/                    Conversion and MLA runtime implementations
scripts/
  initialize_mha2mla.py      S2-norm + joint-SVD MHA2MLA initialization
  reconstruct_mha2mla.py     Matched Partial or functional reconstruction
evaluation/
  benchmark_mha2mla_speculative_hf.py
                              Hugging Face speculative benchmark
  benchmark_speculative.py   vLLM speculative benchmark
  measure_attention_io_fidelity.py
                              Held-out attention-output relative error
configs/paper_matrix.json    Exact model, rank, and decoding configuration
data/benchmarks/             Four frozen 200-prompt workloads
results/full_matrix.csv      All 192 measurements reported in the paper
tests/test_artifact.py       Integrity checks for prompts and results
```

Generated checkpoints and raw runtime logs are intentionally excluded.

## Environment

The paper environment used Python 3.12, PyTorch with CUDA, Transformers 4.52.4,
and vLLM 0.8.4.

```bash
conda create -n functional-mla python=3.12
conda activate functional-mla
pip install -r requirements.txt
```

For the vLLM backend:

```bash
pip install -r requirements-vllm.txt
```

## TransMLA conversion

The following example is the Llama-1B configuration. Omitting `--e2e-recon`
runs the matched Partial-RoPE reconstruction; adding it runs Functional
Reconstruction.

```bash
python -m transmla.converter \
  --model-path meta-llama/Llama-3.2-1B-Instruct \
  --save-path outputs/transmla-llama1b-functional \
  --dtype bf16 \
  --device auto \
  --cal-dataset alpaca \
  --cal-nsamples 16 \
  --cal-batch-size 1 \
  --cal-max-seqlen 512 \
  --seed 42 \
  --ppl-eval-batch-size 0 \
  --freqfold 4 \
  --collapse 1 \
  --qk-mqa-dim 64 \
  --kv-lora-rank 512 \
  --recon-steps 300 \
  --recon-lr 1e-4 \
  --e2e-recon \
  --spec-target-model meta-llama/Llama-3.1-8B-Instruct
```

The remaining model-specific capacities are recorded in
`configs/paper_matrix.json`.

## MHA2MLA conversion

First initialize the Partial-RoPE coordinates and joint low-rank KV map:

```bash
python scripts/initialize_mha2mla.py \
  --kind llama \
  --base-model meta-llama/Llama-3.2-1B-Instruct \
  --target-model meta-llama/Llama-3.1-8B-Instruct \
  --output outputs/mha2mla-llama1b-initial \
  --calibration-samples 16 \
  --sequence-length 512 \
  --rope-dim 64 \
  --low-rank-per-kv-head 56 \
  --seed 42
```

Then run either matched Partial-RoPE reconstruction:

```bash
python scripts/reconstruct_mha2mla.py \
  --checkpoint outputs/mha2mla-llama1b-initial \
  --base-model meta-llama/Llama-3.2-1B-Instruct \
  --output outputs/mha2mla-llama1b-partial \
  --objective partial \
  --steps 300 \
  --calibration-samples 16 \
  --sequence-length 512 \
  --learning-rate 1e-4 \
  --seed 42
```

or Functional Reconstruction:

```bash
python scripts/reconstruct_mha2mla.py \
  --checkpoint outputs/mha2mla-llama1b-initial \
  --base-model meta-llama/Llama-3.2-1B-Instruct \
  --output outputs/mha2mla-llama1b-functional \
  --objective functional \
  --steps 300 \
  --calibration-samples 16 \
  --sequence-length 512 \
  --learning-rate 1e-4 \
  --seed 42
```

## Speculative-decoding evaluation

Hugging Face reference backend:

```bash
python -m evaluation.benchmark_mha2mla_speculative_hf \
  --target meta-llama/Llama-3.1-8B-Instruct \
  --draft outputs/mha2mla-llama1b-functional \
  --draft-loader auto \
  --prompt-data-path data/benchmarks/humaneval.jsonl \
  --num-prompts 200 \
  --max-tokens 128 \
  --gamma 4 \
  --output-json results/example_hf.json
```

vLLM backend:

```bash
VLLM_USE_V1=0 python -m evaluation.benchmark_speculative \
  --target meta-llama/Llama-3.1-8B-Instruct \
  --draft outputs/transmla-llama1b-functional \
  --prompt-data-path data/benchmarks/humaneval.jsonl \
  --num-prompts 200 \
  --max-tokens 128 \
  --gamma 4 \
  --tensor-parallel-size 2 \
  --max-model-len 1024 \
  --gpu-memory-utilization 0.72 \
  --max-num-seqs 1 \
  --max-num-batched-tokens 1024 \
  --output-json results/example_vllm.json
```

## Reported matrix

`results/full_matrix.csv` contains 192 independently validated measurements:

```text
2 converters x 2 backends x 4 draft/verifier pairs
x 3 reconstruction methods x 4 datasets
```

Every row uses 200 prompts, greedy decoding, a 128-token generation cap, and
the lane-specific proposal length in `configs/paper_matrix.json`. The primary
columns are acceptance percentage and generated output tokens per second.

Run the artifact integrity suite with:

```bash
python -m unittest discover -s tests -v
```

## Acknowledgements

This artifact extends the public
[TransMLA](https://github.com/MuLabPKU/TransMLA) and
[MHA2MLA](https://github.com/JT-Ushio/MHA2MLA) implementations. See `NOTICE`
for provenance details.
