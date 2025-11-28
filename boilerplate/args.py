from typing import Literal
import argparse
import json

ARG_PRINT_FORMAT = Literal['simple', 'json']
DEFAULT_PROJECT_NAME = __name__.split('.')[0]
DEFAULT_MODEL = "openai-community/gpt2"


def add_peft_args(parser: argparse.ArgumentParser):
    """Add PEFT-related arguments to the parser."""
    group = parser.add_argument_group("PEFT", "Parameters for PEFT (LoRA)")
    group.add_argument("--use_peft", action="store_true", help="Whether to use PEFT (LoRA)")
    group.add_argument("--lora_r", type=int, default=8, help="LoRA rank")
    group.add_argument("--lora_alpha", type=int, default=16, help="LoRA alpha")
    group.add_argument("--lora_dropout", type=float, default=0.1, help="LoRA dropout")


def add_training_args(parser: argparse.ArgumentParser):
    """Add training-related arguments to the parser."""
    group = parser.add_argument_group("Training", "Parameters for training")
    group.add_argument("--effective_batch_size", type=int, default=64, help="Effective batch size across all GPUs")
    group.add_argument("--per_device_batch_size", type=int, default=8, help="Batch size per device")
    group.add_argument("--num_epochs", type=int, default=3, help="Number of training epochs")
    group.add_argument("--num_steps_per_epoch", type=int, default=1000, help="Number of steps within an epoch")
    group.add_argument("--learning_rate", type=float, default=5e-5, help="Learning rate")
    group.add_argument("--weight_decay", type=float, default=0.01, help="Weight decay")
    group.add_argument("--max_grad_norm", type=float, default=1.0, help="Max gradient norm for clipping")
    group.add_argument('--mixed_precision', type=str, choices=['no', 'fp16', 'bf16'], default='fp16', help="Mixed precision training type")

def add_lr_scheduler_args(parser: argparse.ArgumentParser):
    """Add learning rate scheduler arguments to the parser."""
    group = parser.add_argument_group("LR Scheduler", "Parameters for learning rate scheduler")
    group.add_argument("--lr_scheduler_type", type=str, choices=['linear', 'cosine'], default="linear", help="Type of LR scheduler")
    group.add_argument("--num_warmup_steps", type=int, default=0, help="Number of warmup steps")
    group.add_argument("--num_sched_training_steps", type=int, default=None, help="Number of training steps (used only for scheduler calculation)")


def add_deepspeed_args(parser: argparse.ArgumentParser):
    """Add DeepSpeed-related arguments to the parser."""
    group = parser.add_argument_group("DeepSpeed", "Parameters for DeepSpeed")
    group.add_argument("--use_deepspeed", action="store_true", help="Whether to use DeepSpeed")
    group.add_argument("--deepspeed_config", type=str, default=None, help="Path to DeepSpeed config file")


def add_checkpoint_logging_args(parser: argparse.ArgumentParser):
    """Add checkpointing and logging arguments to the parser."""
    group = parser.add_argument_group("Checkpointing and Logging", "Parameters for checkpointing and logging")
    group.add_argument("--output_dir", type=str, default="./outputs", help="Output directory for checkpoints")
    group.add_argument("--logging_steps", type=int, default=10, help="Log every X steps")
    group.add_argument("--eval_steps", type=int, default=None, help="Evaluate every X steps (None = eval per epoch)")
    group.add_argument("--save_steps", type=int, default=None, help="Save checkpoint every X steps (None = save per epoch)")
    group.add_argument("--wandb_project", type=str, default=DEFAULT_PROJECT_NAME, help="W&B project name")
    group.add_argument("--wandb_run_name", type=str, default=None, help="W&B run name")


def add_data_args(parser: argparse.ArgumentParser):
    """Add data-related arguments to the parser."""
    group = parser.add_argument_group("Data", "Parameters for data loading")
    group.add_argument("--num_workers", type=int, default=4, help="Number of dataloader workers")



def parse_args() -> argparse.Namespace:
    """Get the argument parser with all arguments added."""
    parser = argparse.ArgumentParser(description="Training script with Accelerate")
    
    parser.add_argument("--model_name", type=str, default=DEFAULT_MODEL,
                        help="Pretrained model name or path")
    parser.add_argument('--checkpoint', type=str, default=None, 
                        help="Path to a checkpoint to resume training from")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")

    add_peft_args(parser)
    add_training_args(parser)
    add_lr_scheduler_args(parser)
    add_deepspeed_args(parser)
    add_checkpoint_logging_args(parser) 
    add_data_args(parser)

    args = parser.parse_args()

    if args.num_sched_training_steps is None:
        args.num_sched_training_steps = args.num_epochs * args.num_steps_per_epoch
    
    return args


def args_to_string(args: argparse.Namespace, indent: int=0, format: ARG_PRINT_FORMAT='simple') -> str:
    """Dump arguments to a formatted string."""
    args_dict = vars(args)
    max_key_len = max(len(key) for key in args_dict.keys())
    if format == 'json':
        return json.dumps(args_dict, indent=indent)
    elif format == 'simple':
        lines = []
        for key, value in args_dict.items():
            lines.append(" " * indent + f"{key.ljust(max_key_len)}: {value}")
        return "\n".join(lines)
    else:
        raise ValueError(f"Unsupported format: {format}")


def merge_args_with_dict(args: argparse.Namespace, override_dict: dict) -> argparse.Namespace:
    """Merge arguments from a dictionary into the argparse.Namespace."""
    args_dict = vars(args)
    for key, value in override_dict.items():
        if key in args_dict:
            setattr(args, key, value)
    return args


def print_args(args: argparse.Namespace, format: ARG_PRINT_FORMAT='simple'):
    """Print the arguments in a formatted way."""
    args_str = args_to_string(args, indent=2, format=format)
    print("Arguments:\n" + args_str)