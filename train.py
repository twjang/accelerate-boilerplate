"""
Boilerplate training script with Accelerate, DeepSpeed, and PEFT support.

Usage:
    accelerate launch train.py --config config.yaml
    accelerate launch --num_processes 4 train.py --config config.yaml
"""

import os
import math
import json
import argparse
from pathlib import Path
from typing import Optional, Dict, Any, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torch.optim import AdamW, Optimizer
from torch.optim.lr_scheduler import LRScheduler

from accelerate import Accelerator
from accelerate.utils import set_seed, DeepSpeedPlugin
from transformers import AutoModel, get_scheduler, PreTrainedModel
from transformers.modeling_utils import PreTrainedModel
from peft import get_peft_model, LoraConfig, TaskType, PeftModel
import wandb
from tqdm.auto import tqdm

from boilerplate.args import parse_args
from boilerplate.dataset.dummy import DummyDataset

IS_MAIN_PROCESS: Optional[bool] = None



def create_model(args: argparse.Namespace) -> PreTrainedModel | PeftModel:
    """Create model with optional PEFT configuration."""
    global IS_MAIN_PROCESS

    # Load base model - replace with your model architecture
    model = AutoModel.from_pretrained(args.model_name)
    
    # Add your task-specific head here
    # For example, for classification:
    # model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=2)
    
    if args.use_peft:
        peft_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=[
                'q_proj','k_proj','v_proj','o_proj','gate_proj','down_proj','up_proj','lm_head'
            ]  # Change based on your model architecture
        )
        model = get_peft_model(model, peft_config)
        
        if IS_MAIN_PROCESS:
            model.print_trainable_parameters()
    else:
        if IS_MAIN_PROCESS:
            total_params = sum(p.numel() for p in model.parameters())
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"Total parameters: {total_params}")
            print(f"Trainable parameters: {trainable_params} ({100 * trainable_params / total_params:.2f}%)")
    
    return model



def create_dataloaders(args: argparse.Namespace) -> Tuple[DataLoader, DataLoader]:
    """Create train and eval dataloaders."""
    # Replace with your actual dataset
    train_dataset = DummyDataset(size=10000)
    eval_dataset = DummyDataset(size=1000)
    
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=args.per_device_batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    
    eval_dataloader = DataLoader(
        eval_dataset,
        batch_size=args.per_device_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    
    return train_dataloader, eval_dataloader


def create_optimizer_and_scheduler(
    model: PreTrainedModel | PeftModel, 
    args: argparse.Namespace, 
    num_training_steps: int
) -> Tuple[Optimizer, LRScheduler]:
    """Create optimizer and learning rate scheduler."""
    # Separate parameters with and without weight decay

    no_decay = ["bias", "LayerNorm.weight", "layer_norm.weight"]
    params_with_decay = []
    params_without_decay = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if any(nd in name for nd in no_decay):
            params_without_decay.append(param)
        else:
            params_with_decay.append(param)

    optimizer_grouped_parameters = [
        {
            "params": params_with_decay,
            "weight_decay": args.weight_decay,
        },
        {
            "params": params_without_decay,
            "weight_decay": 0.0,
        },
    ]

    optimizer = AdamW(optimizer_grouped_parameters, lr=args.learning_rate)

    if args.lr_scheduler_type == "linear":
        scheduler = get_scheduler( name="linear",
            optimizer=optimizer,
            num_warmup_steps=args.num_warmup_steps,
            num_training_steps=args.num_sched_training_steps,
        )
    elif args.lr_scheduler_type == "cosine":
        scheduler = get_scheduler(
            name="cosine",
            optimizer=optimizer,
            num_warmup_steps=args.num_warmup_steps,
            num_training_steps=args.num_sched_training_steps,
        )
    
    return optimizer, scheduler



def compute_loss(model: PreTrainedModel | PeftModel, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
    """Compute loss for a batch. Customize this for your task."""
    # Example for classification
    outputs = model(
        input_ids=batch['input_ids'],
        attention_mask=batch['attention_mask'],
    )
    
    # Add your loss computation here
    # For example:
    # logits = outputs.logits
    # loss = F.cross_entropy(logits, batch['labels'])
    
    # Dummy loss for demonstration
    loss = outputs.last_hidden_state.mean()
    
    return loss


def evaluate(
    model: PreTrainedModel | PeftModel, 
    eval_dataloader: DataLoader, 
    accelerator: Accelerator
) -> Dict[str, float]:
    """Evaluation loop."""
    model.eval()
    total_loss = 0
    total_correct = 0
    total_samples = 0
    
    with torch.no_grad():
        for batch in tqdm(eval_dataloader, desc="Evaluating", disable=not accelerator.is_main_process):
            loss = compute_loss(model, batch)
            
            # Gather losses across all processes
            losses = accelerator.gather(loss.repeat(batch['input_ids'].shape[0]))
            total_loss += losses.sum().item()
            total_samples += losses.shape[0]
            
            # Add your metric computation here
            # For example, accuracy:
            # predictions = outputs.logits.argmax(dim=-1)
            # correct = (predictions == batch['labels']).sum()
            # total_correct += accelerator.gather(correct).sum().item()
    
    avg_loss = total_loss / total_samples
    # accuracy = total_correct / total_samples
    
    metrics = {
        "eval/loss": avg_loss,
        # "eval/accuracy": accuracy,
    }
    
    model.train()
    return metrics


def train(args: argparse.Namespace) -> None:
    """Main training function."""
    global IS_MAIN_PROCESS

    # Calculate gradient accumulation steps
    num_processes = int(os.environ.get("WORLD_SIZE", 1))
    gradient_accumulation_steps = args.effective_batch_size // (
        args.per_device_batch_size * num_processes
    )
    
    if gradient_accumulation_steps < 1:
        gradient_accumulation_steps = 1
        actual_batch_size = args.per_device_batch_size * num_processes
        print(f"Warning: Effective batch size {args.effective_batch_size} is smaller than "
              f"per_device_batch_size * num_processes ({actual_batch_size}). "
              f"Using gradient_accumulation_steps=1")
    
    # Initialize accelerator
    deepspeed_plugin = None
    if args.use_deepspeed:
        deepspeed_plugin = DeepSpeedPlugin(
            gradient_accumulation_steps=gradient_accumulation_steps,
            gradient_clipping=args.max_grad_norm,
            zero_stage=2,
        )
        if args.deepspeed_config:
            deepspeed_plugin.deepspeed_config_file = args.deepspeed_config
    
    accelerator = Accelerator(
        mixed_precision=args.mixed_precision if args.mixed_precision != 'no' else None,
        gradient_accumulation_steps=gradient_accumulation_steps,
        log_with="wandb" if args.wandb_project else None,
        deepspeed_plugin=deepspeed_plugin,
    )

    IS_MAIN_PROCESS = accelerator.is_main_process
    
    
    # Set seed for reproducibility
    set_seed(args.seed)
    
    # Print configuration
    if accelerator.is_main_process:
        print(f"Number of processes: {num_processes}")
        print(f"Per-device batch size: {args.per_device_batch_size}")
        print(f"Effective batch size: {args.effective_batch_size}")
        print(f"Gradient accumulation steps: {gradient_accumulation_steps}")
        print(f"Actual effective batch size: {args.per_device_batch_size * num_processes * gradient_accumulation_steps}")
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize W&B
    if accelerator.is_main_process and args.wandb_project:
        wandb.init(
            project=args.wandb_project,
            config=vars(args),
        )
    
    # Create model, dataloaders, optimizer, scheduler
    model = create_model(args)
    train_dataloader, eval_dataloader = create_dataloaders(args)
    
    num_update_steps_per_epoch = math.ceil(
        len(train_dataloader) / gradient_accumulation_steps
    )
    num_training_steps = num_update_steps_per_epoch * args.num_epochs
    
    optimizer, scheduler = create_optimizer_and_scheduler(
        model, args, num_training_steps
    )
    
    # Prepare everything with accelerator
    model, optimizer, train_dataloader, eval_dataloader, scheduler = accelerator.prepare(
        model, optimizer, train_dataloader, eval_dataloader, scheduler
    )

    # called when saving checkpoint
    def _on_save_checkpoint(save_path: Path, etc: Optional[Dict[str, Any]] = None):
        if accelerator.is_main_process:
            print(f" = Saving checkpoint to {save_path}...")

        # save checkpoint including optimizer and scheduler states
        save_ckpt_path = save_path / f"checkpoint"
        accelerator.wait_for_everyone()
        accelerator.save_state(save_ckpt_path)

        # export model
        save_model_path = save_path / f"pretrained"
        accelerator.wait_for_everyone()
        unwrapped_model = accelerator.unwrap_model(model)
        unwrapped_model.save_pretrained(
            save_model_path,
            is_main_process=accelerator.is_main_process,
            state_dict=accelerator.get_state_dict(model),
        )

        # save additional info
        if etc is not None:
            with open(save_path / "etc.json", "w") as f:
                json.dump(etc , f, indent=4)
        if accelerator.is_main_process:
            print(f" + Saved checkpoint to {save_path}")


    # Training loop
    global_step = 0
    epoch = 0
    target_step = None


    if args.checkpoint:
        # Load checkpoint
        checkpoint_path = Path(args.checkpoint)
        if accelerator.is_main_process:
            print(f"Loading checkpoint from {checkpoint_path}...")

        accelerator.load_state(checkpoint_path)

        etc_path = checkpoint_path / "etc.json"
        if etc_path.exists():
            with open(etc_path, "r") as f:
                etc_data = json.load(f)

            global_step = etc_data.get("global_step", 0)
            epoch = etc_data.get("epoch", 0)
            target_step = etc_data.get("step", None)

        if accelerator.is_main_process:
            print(f"Checkpoint loaded from {checkpoint_path}")


    if IS_MAIN_PROCESS:
        print(f"Starting training for {args.num_epochs} epochs...")
        print(f"Total training steps: {num_training_steps}")
    
    while epoch < args.num_epochs:
        model.train()
        loss_accumu = 0
        
        progress_bar = tqdm(
            train_dataloader,
            desc=f"Epoch {epoch + 1}/{args.num_epochs}",
            disable=not accelerator.is_main_process,
        )
        
        for step, batch in enumerate(progress_bar):
            if target_step is not None:
                if step > target_step:
                    continue
                else:
                    target_step = None

            with accelerator.accumulate(model):
                loss = compute_loss(model, batch)
                accelerator.backward(loss)
                
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
            
            # Logging
            if accelerator.sync_gradients:
                global_step += 1
                loss_accumu += loss.detach().item()
                
                if global_step % args.logging_steps == 0:
                    avg_loss = loss_accumu / args.logging_steps
                    lr = optimizer.param_groups[0]['lr']
                    
                    if accelerator.is_main_process:
                        progress_bar.set_postfix({
                            'loss': f'{avg_loss:.4f}',
                            'lr': f'{lr:.2e}'
                        })
                        
                        if args.wandb_project:
                            wandb.log({
                                "train/loss": avg_loss,
                                "train/learning_rate": lr,
                                "train/epoch": epoch + (step / len(train_dataloader)),
                                "train/global_step": global_step,
                            })
                    
                    loss_accumu = 0.0
                
                # Evaluation
                if args.eval_steps and global_step % args.eval_steps == 0:
                    eval_metrics = evaluate(model, eval_dataloader, accelerator)
                    
                    if accelerator.is_main_process:
                        print(f"\nStep {global_step} - Eval metrics: {eval_metrics}")
                        if args.wandb_project:
                            wandb.log({**eval_metrics, "train/global_step": global_step})


                # Save checkpoint by steps
                if args.save_steps and global_step % args.save_steps == 0:
                    save_path = output_dir / f"model-step-{global_step}"
                    _on_save_checkpoint(save_path, etc=dict(global_step=global_step, epoch=epoch, step=step))

        # End of epoch evaluation
        eval_metrics = evaluate(model, eval_dataloader, accelerator)
        
        if accelerator.is_main_process:
            print(f"\nEpoch {epoch + 1} - Eval metrics: {eval_metrics}")
            if args.wandb_project:
                wandb.log({
                    **eval_metrics,
                    "train/epoch": epoch + 1,
                    "train/global_step": global_step,
                })
        
        # Save checkpoint at end of epoch (if not saving by steps)
        if args.save_steps is None:
            save_path = output_dir / f"model-st.{global_step:06d}-ep.{epoch + 1:02d}"
            _on_save_checkpoint(save_path, etc=dict(global_step=global_step, epoch=epoch, step=step))
        
        epoch += 1

    
    # Final save
    if accelerator.is_main_process:
        print("\nTraining completed!")
        final_save_path = output_dir / "final_model"
        _on_save_checkpoint(final_save_path, etc=dict(global_step=global_step, epoch=epoch, step=step))

        if args.wandb_project:
            wandb.finish()


if __name__ == "__main__":
    args = parse_args()
    train(args)
