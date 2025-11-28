# AccelerateBoilerplate

A boilerplate training script with HuggingFace Accelerate, DeepSpeed, and PEFT support.

## Key Features

- ✅ **Automatic gradient accumulation calculation** from effective batch size and per-device batch size
- ✅ **DeepSpeed integration** with ZeRO optimization (use `--use_deepspeed`)
- ✅ **Flexible multi-GPU support** with automatic device detection through `./launch.py`
- ✅ **PEFT/LoRA support** for parameter-efficient fine-tuning (use `--use_peft`)
- ✅ **LR schedulers(linear, cosine)** with warmup
- ✅ **W&B logging** for training metrics
- ✅ **Periodic checkpointing** (per epoch or per step)
- ✅ **Evaluation loop** with metric tracking


## Customization Guide
 * check `boilerplate/args.py` for default parameters. At the top of the code, you will see several variables. check them whether they fit your need.
 * rename `boilerplate` to your favorite package name.
 * update `pyproject.toml`
 * write your own models in `boilerplate/model/`
 * add your own datasets in `boilerplate/dataset/`
 * implement your own loss / evaluation metric logic in `train.py`


## Installation

```bash
uv sync
```

## Quick Start

### Initialize DeepSpeed config files
```bash
uv run accelerate config --config_file ./configs/accelerate.yaml
```

### Basic Training (Single GPU)

```bash
python train.py \
    --model_name openai-community/gpt2 \
    --effective_batch_size 32 \
    --per_device_batch_size 8 \
    --num_epochs 3 \
    --learning_rate 5e-5 \
    --output_dir ./outputs \
    --wandb_project my-project
```

### Multi-GPU Training with Accelerate

```bash
accelerate launch --num_processes 2 \
    train.py \
    --model_name openai-community/gpt2 \
    --effective_batch_size 64 \
    --per_device_batch_size 8 \
    --num_epochs 3 \
    --output_dir ./outputs
```

### Simpler use of CUDA_VISIBLE_DEVICES
```bash
./launch.py --gpus 0,1,3 -- \
    train.py \
    --model_name openai-community/gpt2 \
    --effective_batch_size 64 \
    --per_device_batch_size 8 \
    --num_epochs 3 \
    --output_dir ./outputs
```


## License

MIT
