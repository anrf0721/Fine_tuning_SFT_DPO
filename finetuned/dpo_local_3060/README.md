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
- name: dpo_local_3060
  results: []
---

<!-- This model card has been generated automatically according to the information the Trainer had access to. You
should probably proofread and complete it, then remove this comment. -->

# dpo_local_3060

This model is a fine-tuned version of [E:/尚硅谷/software/model_qwen3_06B](https://huggingface.co/E:/尚硅谷/software/model_qwen3_06B) on the car_dpo_train dataset.
It achieves the following results on the evaluation set:
- Loss: 0.7914
- Rewards/chosen: 8.3087
- Rewards/rejected: 8.1381
- Rewards/accuracies: 0.6000
- Rewards/margins: 0.1706
- Logps/chosen: -171.5083
- Logps/rejected: -102.1846
- Logits/chosen: -1.5616
- Logits/rejected: -2.1288

## Model description

More information needed

## Intended uses & limitations

More information needed

## Training and evaluation data

More information needed

## Training procedure

### Training hyperparameters

The following hyperparameters were used during training:
- learning_rate: 5e-06
- train_batch_size: 1
- eval_batch_size: 1
- seed: 42
- gradient_accumulation_steps: 8
- total_train_batch_size: 8
- optimizer: Use OptimizerNames.ADAMW_TORCH with betas=(0.9,0.999) and epsilon=1e-08 and optimizer_args=No additional optimizer arguments
- lr_scheduler_type: linear
- training_steps: 60
- mixed_precision_training: Native AMP

### Training results

| Training Loss | Epoch | Step | Validation Loss | Rewards/chosen | Rewards/rejected | Rewards/accuracies | Rewards/margins | Logps/chosen | Logps/rejected | Logits/chosen | Logits/rejected |
|:-------------:|:-----:|:----:|:---------------:|:--------------:|:----------------:|:------------------:|:---------------:|:------------:|:--------------:|:-------------:|:---------------:|
| 0.2268        | 15.0  | 30   | 0.8441          | 8.3386         | 8.2880           | 0.6000             | 0.0506          | -171.2090    | -100.6850      | -1.5541       | -2.1185         |
| 0.0930        | 30.0  | 60   | 0.7914          | 8.3087         | 8.1381           | 0.6000             | 0.1706          | -171.5083    | -102.1846      | -1.5616       | -2.1288         |


### Framework versions

- PEFT 0.18.1
- Transformers 5.3.0
- Pytorch 2.5.1+cu121
- Datasets 4.0.0
- Tokenizers 0.22.2