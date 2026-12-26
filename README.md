# Persian Sentiment Analysis with Qwen2.5-0.5B + QLoRA

A Persian three-class sentiment-classification experiment using QLoRA and `Qwen/Qwen2.5-0.5B-Instruct`.

Labels: `مثبت` (positive), `منفی` (negative), `خنثی` (neutral).

## Model

The trained LoRA adapter is hosted on Hugging Face: [erfan86/persian-sentiment-qwen-lora](https://huggingface.co/erfan86/persian-sentiment-qwen-lora).

- Base model: `Qwen/Qwen2.5-0.5B-Instruct`
- Dataset: `hezarai/sentiment-dksf`
- Method: 4-bit NF4 QLoRA
- LoRA: rank 8, alpha 16, dropout 0.05; target modules `q_proj`, `v_proj`

## Reported evaluation

| Metric | Score |
|---|---:|
| Accuracy | 72.01% |
| Macro F1 | 48.34% |

The neutral class is the weakest (F1 0.37). Results are specific to this dataset split and may not generalize to other domains.

## Quick start

Python 3.10+ is recommended.

```bash
pip install -r requirements.txt
python inference.py
```

Use it from Python:

```python
from inference import PersianSentiment
classifier = PersianSentiment()
print(classifier.predict("این محصول کیفیت خوبی دارد و از خریدم راضی هستم."))
```

## Files

- `notebooks/training.ipynb`: QLoRA training workflow.
- `inference.py`: load the Hugging Face adapter and predict sentiment.
- `evaluate.py`: evaluate predictions from a CSV with `text` and `label` columns.
- `requirements.txt`: dependencies.

The adapter weights are not duplicated in this repository; they are downloaded from Hugging Face. For 4-bit inference, install a PyTorch build compatible with your CUDA version. CPU inference loads the base model in float32 and needs substantially more memory.

## Limitations and licensing

The model may struggle with sarcasm, mixed sentiment, spelling variation, short ambiguous texts, and out-of-domain inputs. It is an experimental project, not a high-stakes classifier. Review the licenses and usage terms of both the base model and dataset before redistribution or commercial use.
