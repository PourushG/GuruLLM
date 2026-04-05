"""
Training script for fine-tuning Gemma 4 on Gita Guru dataset.
Uses QLoRA for efficient training on H100 or consumer GPUs.

Run on Lightning AI or with your H100:
    python src/training/train_lora.py
"""

import os
import sys
from pathlib import Path
from typing import Optional
import json

# Add project root
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

try:
    import torch
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        TrainingArguments
    )
    from peft import (
        LoraConfig,
        get_peft_model,
        prepare_model_for_kbit_training,
        TaskType
    )
    from trl import SFTTrainer, SFTConfig
    from datasets import load_dataset, Dataset
    import yaml
except ImportError as e:
    print(f"Missing dependency: {e}")
    print("Install with: pip install torch transformers peft trl datasets bitsandbytes")
    sys.exit(1)


# Paths
CONFIGS_DIR = PROJECT_ROOT / "configs"
TRAINING_DATA_DIR = PROJECT_ROOT / "data" / "training"
OUTPUT_DIR = PROJECT_ROOT / "outputs"


def load_config(config_path: Optional[Path] = None) -> dict:
    """Load training configuration."""
    if config_path is None:
        config_path = CONFIGS_DIR / "training_config.yaml"
    
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def load_training_data(data_path: Path) -> Dataset:
    """Load and prepare training data."""
    print(f"Loading training data from: {data_path}")
    
    # Load JSONL file
    with open(data_path, 'r', encoding='utf-8') as f:
        data = [json.loads(line) for line in f]
    
    print(f"Loaded {len(data)} examples")
    return Dataset.from_list(data)


def format_conversation(example: dict) -> str:
    """Format a conversation example for training."""
    # Handle different formats
    if 'conversations' in example:
        # Multi-turn format
        text = ""
        for turn in example['conversations']:
            role = turn.get('role', turn.get('from', ''))
            content = turn.get('content', turn.get('value', ''))
            if role == 'user':
                text += f"<start_of_turn>user\n{content}<end_of_turn>\n"
            elif role == 'assistant':
                text += f"<start_of_turn>model\n{content}<end_of_turn>\n"
        return text
    
    elif 'instruction' in example and 'response' in example:
        # Simple instruction-response format
        instruction = example['instruction']
        response = example['response']
        system = example.get('system', '')
        
        text = ""
        if system:
            text += f"<start_of_turn>system\n{system}<end_of_turn>\n"
        text += f"<start_of_turn>user\n{instruction}<end_of_turn>\n"
        text += f"<start_of_turn>model\n{response}<end_of_turn>\n"
        return text
    
    elif 'user' in example and 'assistant' in example:
        # Simple user-assistant format
        user = example['user']
        assistant = example['assistant']
        system = example.get('system', '')
        
        text = ""
        if system:
            text += f"<start_of_turn>system\n{system}<end_of_turn>\n"
        text += f"<start_of_turn>user\n{user}<end_of_turn>\n"
        text += f"<start_of_turn>model\n{assistant}<end_of_turn>\n"
        return text
    
    else:
        raise ValueError(f"Unknown data format: {list(example.keys())}")


def main():
    """Main training function."""
    print("\n" + "="*60)
    print("🙏 GITA GURU LLM - FINE-TUNING")
    print("="*60)
    
    # Load config
    config = load_config()
    model_config = config.get('model', {})
    lora_config_dict = config.get('lora', {})
    training_config = config.get('training', {})
    
    # Model name
    model_name = model_config.get('base_model', 'google/gemma-4-E4B-it')
    print(f"\nBase model: {model_name}")
    
    # Check for GPU
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        print("⚠️ No GPU detected! Training will be very slow.")
        response = input("Continue anyway? (y/n): ")
        if response.lower() != 'y':
            return
    
    # Quantization config
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=model_config.get('load_in_4bit', True),
        bnb_4bit_use_double_quant=model_config.get('bnb_4bit_use_double_quant', True),
        bnb_4bit_quant_type=model_config.get('bnb_4bit_quant_type', 'nf4'),
        bnb_4bit_compute_dtype=torch.bfloat16
    )
    
    # Load tokenizer
    print("\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    
    # Load model
    print("Loading model with 4-bit quantization...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True
    )
    
    # Prepare for k-bit training
    model = prepare_model_for_kbit_training(model)
    
    # LoRA config
    lora_config = LoraConfig(
        r=lora_config_dict.get('r', 64),
        lora_alpha=lora_config_dict.get('lora_alpha', 128),
        target_modules=lora_config_dict.get('target_modules', [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"
        ]),
        lora_dropout=lora_config_dict.get('lora_dropout', 0.05),
        bias=lora_config_dict.get('bias', 'none'),
        task_type=TaskType.CAUSAL_LM
    )
    
    # Apply LoRA
    print("\nApplying LoRA adapters...")
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    # Load training data
    train_data_path = TRAINING_DATA_DIR / "train.jsonl"
    
    if not train_data_path.exists():
        print(f"\n✗ Training data not found at: {train_data_path}")
        print("Please create training data first.")
        print("Run: python src/data_processing/generate_training_data.py")
        return
    
    dataset = load_training_data(train_data_path)
    
    # Format dataset
    print("\nFormatting dataset...")
    dataset = dataset.map(
        lambda x: {"text": format_conversation(x)},
        remove_columns=dataset.column_names
    )
    
    # Split into train/eval
    split = dataset.train_test_split(test_size=0.05, seed=42)
    train_dataset = split['train']
    eval_dataset = split['test']
    
    print(f"Train samples: {len(train_dataset)}")
    print(f"Eval samples: {len(eval_dataset)}")
    
    # Training arguments
    output_dir = OUTPUT_DIR / "gita-guru-lora"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    training_args = SFTConfig(
        output_dir=str(output_dir),
        num_train_epochs=training_config.get('num_train_epochs', 3),
        per_device_train_batch_size=training_config.get('per_device_train_batch_size', 2),
        per_device_eval_batch_size=training_config.get('per_device_eval_batch_size', 2),
        gradient_accumulation_steps=training_config.get('gradient_accumulation_steps', 8),
        learning_rate=training_config.get('learning_rate', 2e-4),
        lr_scheduler_type=training_config.get('lr_scheduler_type', 'cosine'),
        warmup_ratio=training_config.get('warmup_ratio', 0.03),
        weight_decay=training_config.get('weight_decay', 0.01),
        bf16=training_config.get('bf16', True),
        logging_steps=training_config.get('logging_steps', 10),
        eval_strategy="steps",
        eval_steps=training_config.get('eval_steps', 100),
        save_strategy=training_config.get('save_strategy', 'epoch'),
        save_total_limit=training_config.get('save_total_limit', 3),
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        optim=training_config.get('optim', 'paged_adamw_8bit'),
        max_seq_length=training_config.get('max_seq_length', 4096),
        gradient_checkpointing=training_config.get('gradient_checkpointing', True),
        report_to="none",  # Change to "wandb" if using Weights & Biases
        seed=training_config.get('seed', 42),
    )
    
    # Create trainer
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
    )
    
    # Train!
    print("\n" + "="*60)
    print("STARTING TRAINING")
    print("="*60)
    print(f"\nOutput directory: {output_dir}")
    print(f"Epochs: {training_args.num_train_epochs}")
    print(f"Batch size: {training_args.per_device_train_batch_size}")
    print(f"Gradient accumulation: {training_args.gradient_accumulation_steps}")
    print(f"Effective batch size: {training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps}")
    print()
    
    trainer.train()
    
    # Save the final model
    print("\n" + "="*60)
    print("SAVING MODEL")
    print("="*60)
    
    final_model_path = output_dir / "final"
    trainer.save_model(str(final_model_path))
    tokenizer.save_pretrained(str(final_model_path))
    
    print(f"\n✓ Model saved to: {final_model_path}")
    print("\nTo use the fine-tuned model:")
    print(f'  model = GitaGuruModel(lora_path="{final_model_path}")')
    
    print("\n" + "="*60)
    print("✓ TRAINING COMPLETE!")
    print("="*60)


if __name__ == "__main__":
    main()
