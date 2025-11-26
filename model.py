import torch
import numpy as np
from datasets import load_dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, TrainingArguments, Trainer, pipeline, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from sklearn.metrics import accuracy_score, f1_score

dataset = load_dataset("ag_news")
print(dataset, "\n")
print(f"Labels are: {dataset['train'].features['label']}\n")

print("First 5 Training examples\n")
for i in range(5):
	examples = dataset['train'][i]
	text = examples['text']
	label = examples['label']
	choices = ["World", "Sports", "Business", "Sci/Tech"]
	print(f"{i+1}. {text[:100]}... -> {choices[label]}")
 
quant_config = BitsAndBytesConfig(
		 load_in_4bit=True,
		 bnb_4bit_quant_type='nf4',
		 bnb_4bit_compute_dtype=torch.bfloat16,
		 bnb_4bit_use_double_quant=True
) 

model_name = "mistralai/Mistral-7B-Instruct-v0.2"

print("Loading 7.3B model in 4-bit...\n")
model = AutoModelForSequenceClassification.from_pretrained(
	model_name,
	num_labels=4,
	quantization_config=quant_config,
	device_map="auto",
	torch_dtype=torch.bfloat16
)

tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token

print("Done! Model loaded in 4-bit")
print(f"GPU memory used: {torch.cuda.memory_allocated() / 1024**3:.2f} GB\n")

model = prepare_model_for_kbit_training(model)

lora_config = LoraConfig(
		 r=64,
		 lora_alpha=16,
		 target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
		 lora_dropout=0.1,
		 bias='none',
		 task_type='SEQ_CLS',
		 modules_to_save=["classifier", "score"]
)

model = get_peft_model(model, lora_config)
print("Trainable parameters after QLoRA:")
model.print_trainable_parameters()

def tokenize_function(examples):
	return tokenizer(examples['text'], truncation=True, padding='max_length', max_length=128)
 
tokenized_dataset = dataset.map(tokenize_function, batched=True)
tokenized_dataset = tokenized_dataset.remove_columns(['text'])
tokenized_dataset = tokenized_dataset.rename_column('label', 'labels')
tokenized_dataset.set_format('torch')

small_train_dataset = tokenized_dataset['train'].shuffle(seed=42).select(range(8000))
small_eval_dataset = tokenized_dataset['test'].shuffle(seed=42).select(range(1000))

def compute_metrics(eval_pred):
	logits, labels = eval_pred
	predictions = np.argmax(logits, axis=-1)
	accuracy = accuracy_score(labels, predictions)
	f1 = f1_score(labels, predictions, average='weighted')
	return {"accuracy": accuracy, "f1": f1}

training_args = TrainingArguments(
		 output_dir="./qlora_mistral_agnews",
		 num_train_epochs=3,
		 per_device_train_batch_size=32,
		 per_device_eval_batch_size=32,
		 eval_strategy='epoch',
		 save_strategy='epoch',
		 load_best_model_at_end=True,
		 metric_for_best_model='accuracy',
		 fp16=True,
		 bf16=True,
		 logging_steps=10,
		 learning_rate=2e-4,
		 report_to='none'
)

trainer = Trainer(
		 model=model,
		 args=training_args,
		 train_dataset=small_train_dataset,
		 eval_dataset=small_eval_dataset,
		 compute_metrics=compute_metrics
)

print("Starting QLoRA training of 7.3B model...\n")
trainer.train()

print("Saving the model....\n")
trainer.save_model("./qlora_mistral_agnews")
tokenizer.save_pretrained("./qlora_mistral_agnews")

classifier = pipeline(
		 "text-classification",
		 model="./qlora_mistral_agnews",
		 tokenizer="./qlora_mistral_agnews"
)

tests = [
    "Apple unveils new iPhone with revolutionary battery",
    "Manchester City wins Champions League final in dramatic penalty shootout",
    "Stock market crashes after Federal Reserve announcement",
    "Scientists discover water on Mars"
]

print("\nPredictions:")
for text in tests:
	result = classifier(text)[0]
	score = result['score']
	label_id = int(result["label"].split("_")[1])
	choices = ["World", "Sports", "Business", "Sci/Tech"]
	print(f"Text: {text}")
	print(f"{choices[label_id]} ({score:.4f})\n")
