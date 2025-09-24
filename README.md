# DL_project (LLM model distillation)


## Overview
This project focuses on the distillation of large language models (LLMs), specifically BERT and Qwen. Model distillation aims to transfer knowledge from a large, complex model (the teacher) to a smaller, more efficient model (the student). This process helps in reducing the model size while maintaining high performance.

### BERT Distillation:

1. Run the "train_teacher.py" to put on the logit

2. Run "distill.py"

3. Evaluate the model with "test.py"



### QWEN Distillation:

1. Fine-Tune Qwen with QLoRA "finetune__qwen.py"

2. Distill the Qwen Model "qwen_classification.py"

3. Evaluate Qwen Model "distrill_qwen.py"
