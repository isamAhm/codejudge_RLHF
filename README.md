# codejudge_RLHF

A framework for generating preference data and training code generation models using Direct Preference Optimization (DPO) and Supervised Fine-Tuning (SFT). This project enables automated annotation of code responses based on multiple quality dimensions and training of language models to produce better code.

## Overview

codejudge_RLHF provides a complete pipeline for:

1. **Response Generation**: Generate code responses from multiple models with configurable principles
2. **Automated Annotation**: Evaluate and rate code responses using judge models
3. **Preference Learning**: Train models using DPO and SFT with the generated preference data
4. **Evaluation**: Benchmark trained models on code generation tasks

## Project Structure

```
├── src/
│   ├── codeultrafeedback/     # Response and annotation generation
│   │   ├── generate_responses.py
│   │   └── generate_annotations.py
│   ├── dpo/                    # DPO and SFT training
│   │   ├── run_dpo.py
│   │   ├── run_sft.py
│   │   ├── alignment/          # Training utilities and configs
│   │   └── recipes/            # Training configuration files
│   ├── evaluate/               # Model evaluation pipeline
│   │   ├── generate_responses.py
│   │   ├── generate_ratings.py
│   │   ├── show_results.py
│   │   └── recipes/            # Evaluation configs
│   ├── templates/              # Prompt templates and principles
│   │   ├── model_templates.py
│   │   ├── principles.py
│   │   ├── base_judge_templates.py
│   │   └── single_grading_templates.py
│   └── utils/                  # Shared utilities
└── evalplus/                   # EvalPlus benchmark integration
    ├── generate.py
    └── templates.py
```

## Features

### Quality Dimensions

The framework evaluates code based on multiple principles:

- **Instruction Following**: Adherence to user requirements and specifications
- **Readability**: Code clarity, documentation, and maintainability
- **Complexity**: Time and space efficiency of solutions
- **Security**: Safe coding practices and vulnerability avoidance
- **Correctness**: Functional accuracy and edge case handling

### Training Methods

- **Supervised Fine-Tuning (SFT)**: Initial model adaptation using quality examples
- **Direct Preference Optimization (DPO)**: Preference-based alignment without reward models
- **QLoRA Support**: Efficient training with 4-bit quantization and LoRA adapters

### Supported Models

- CodeLlama variants (7B, 13B, 34B)
- GPT-based models via API
- Custom models with Unsloth optimization
- HuggingFace Transformers models

## Installation

```bash
pip install -r requirements.txt
```

**Key dependencies:**
- transformers, datasets, accelerate
- trl (Transformer Reinforcement Learning)
- unsloth (optimized model loading)
- evalplus (code evaluation)
- torch with CUDA support

## Usage

### 1. Generate Responses

Generate code responses from models with specific coding principles:

```bash
python src/codeultrafeedback/generate_responses.py \
  --model_name_or_path <model> \
  --dataset_name_or_path <dataset> \
  --output_dir <output>
```

### 2. Annotate Responses

Use judge models to rate and annotate generated responses:

```bash
python src/codeultrafeedback/generate_annotations.py \
  --model_name <judge_model> \
  --dataset_name_or_path <dataset> \
  --output_dir <output>
```

### 3. Train with DPO

Fine-tune models using preference data:

```bash
python src/dpo/run_dpo.py src/dpo/recipes/config_qlora_dpo_codellama.yaml
```

### 4. Evaluate Models

Benchmark trained models on code generation:

```bash
python src/evaluate/generate_responses.py src/evaluate/recipes/config_gen_codellama.yaml
python src/evaluate/show_results.py --results_dir runs/eval_results/
```

### EvalPlus Integration

Generate responses for HumanEval+ and MBPP+ benchmarks:

```bash
python evalplus/generate.py \
  --model <model_path> \
  --dataset humaneval \
  --output_dir <output>
```

## Configuration

Training and evaluation are configured via YAML files in `src/dpo/recipes/` and `src/evaluate/recipes/`. Key parameters:

- Model selection and quantization settings
- LoRA hyperparameters (rank, alpha, dropout)
- Training parameters (learning rate, batch size, epochs)
- Dataset paths and preprocessing options
- Generation parameters (temperature, max tokens)

## Development Status

**Completed:**
- Response generation pipeline with multi-model support
- Automated annotation system with judge models
- DPO and SFT training implementations
- EvalPlus benchmark integration
- QLoRA optimization support

**In Progress:**
- Rubric v2 implementation
- Enhanced evaluation metrics
- Additional model architectures

## License

MIT License - see [LICENSE](LICENSE) for details.

Copyright (c) 2024 Martin Weyssow

## Citation

If you use this framework in your research, please cite the UltraFeedback paper and this repository.
