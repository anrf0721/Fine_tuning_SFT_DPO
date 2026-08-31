---
library_name: peft
license: other
base_model: E:/尚硅谷/software/model_qwen3_06B
tags:
- base_model:adapter:E:/尚硅谷/software/model_qwen3_06B
- llama-factory
- lora
- transformers
pipeline_tag: text-generation
model-index:
- name: sft_local_3060
  results: []
---

<!-- This model card has been generated automatically according to the information the Trainer had access to. You
should probably proofread and complete it, then remove this comment. -->

# sft_local_3060

This model is a fine-tuned version of [E:/尚硅谷/software/model_qwen3_06B](https://huggingface.co/E:/尚硅谷/software/model_qwen3_06B) on the car_sft_demo dataset.

## Model description

More information needed

## Intended uses & limitations

More information needed

## Training and evaluation data

More information needed

## Training procedure

### Training hyperparameters

The following hyperparameters were used during training:
- learning_rate: 0.0001
- train_batch_size: 1
- eval_batch_size: 8
- seed: 42
- gradient_accumulation_steps: 8
- total_train_batch_size: 8
- optimizer: Use OptimizerNames.ADAMW_TORCH with betas=(0.9,0.999) and epsilon=1e-08 and optimizer_args=No additional optimizer arguments
- lr_scheduler_type: linear
- training_steps: 30
- mixed_precision_training: Native AMP

### Training results



### Framework versions

- PEFT 0.18.1
- Transformers 5.3.0
- Pytorch 2.5.1+cu121
- Datasets 4.0.0
- Tokenizers 0.22.2