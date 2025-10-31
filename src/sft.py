from transformers import Trainer, TrainingArguments, DataCollatorWithPadding
from src.model import tokenizer, lora_model
from src.data import train_dataset, eval_dataset

SFT_MODEL = 'Demo'
TRAIN_EPOCHS = 16
TRAIN_BATCH_SIZE = 4
EVAL_BATCH_SIZE = 4
GRADIENT_ACCUMULATION_STEPS = 2
LEARNING_RATE = 2e-5

data_collator = DataCollatorWithPadding(tokenizer=tokenizer, return_tensors="pt")

training_args = TrainingArguments(
    use_cpu=True,
    output_dir="./results",
    num_train_epochs=TRAIN_EPOCHS,
    per_device_train_batch_size=TRAIN_BATCH_SIZE,
    per_device_eval_batch_size=EVAL_BATCH_SIZE,
    gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
    learning_rate=LEARNING_RATE,
    weight_decay=0.01,
    log_level='info',
    logging_dir='./logs',
    logging_strategy='epoch',
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True
)

trainer = Trainer(
    model=lora_model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    tokenizer=tokenizer,
    data_collator=data_collator
).train()

lora_model.save_pretrained(f'./checkpoint/{SFT_MODEL}')
