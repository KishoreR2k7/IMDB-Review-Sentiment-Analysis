import torch
from datasets import load_dataset
from transformers import (
    BertTokenizer,
    BertForSequenceClassification,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding
)
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import numpy as np
import os


def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='binary')
    acc = accuracy_score(labels, preds)
    return {
        'accuracy': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }


def main():
    use_torch_compile = torch.__version__.startswith("2.")
    print(f"Using PyTorch version: {torch.__version__}")
    print(f"torch.compile available: {use_torch_compile}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    try:
        dataset = load_dataset("Keyurjotaniya007/IMDBDataset-sentiment-analysis")
        print("Dataset loaded successfully.")
        print("\nDataset features:")
        print(dataset['train'].features)
    except Exception as e:
        print(f"Failed to load dataset. Error: {e}")
        return

    train_test_split = dataset['train'].train_test_split(test_size=0.1)
    train_dataset = train_test_split['train']
    eval_dataset = train_test_split['test']

    model_name = "bert-base-uncased"
    tokenizer = BertTokenizer.from_pretrained(model_name)
    
    def tokenize_with_scope(examples):
        return tokenizer(examples["review"], truncation=True, max_length=512)
    
    def convert_sentiment_to_int(example):
        return {'sentiment': 1 if example['sentiment'] == 'positive' else 0}

    num_procs = 4
    print(f"\nUsing {num_procs} processes for tokenization...")
    tokenized_train_dataset = train_dataset.map(tokenize_with_scope, batched=True, num_proc=num_procs)
    tokenized_eval_dataset = eval_dataset.map(tokenize_with_scope, batched=True, num_proc=num_procs)

    tokenized_train_dataset = tokenized_train_dataset.map(convert_sentiment_to_int, num_proc=num_procs)
    tokenized_eval_dataset = tokenized_eval_dataset.map(convert_sentiment_to_int, num_proc=num_procs)

    tokenized_train_dataset = tokenized_train_dataset.rename_column("sentiment", "label")
    tokenized_eval_dataset = tokenized_eval_dataset.rename_column("sentiment", "label")
    tokenized_train_dataset = tokenized_train_dataset.remove_columns(['review'])
    tokenized_eval_dataset = tokenized_eval_dataset.remove_columns(['review'])
    tokenized_train_dataset.set_format("torch")
    tokenized_eval_dataset.set_format("torch")

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    model = BertForSequenceClassification.from_pretrained(model_name, num_labels=2)

    training_args = TrainingArguments(
        output_dir='./results',
        num_train_epochs=3,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        fp16=True if device.type == 'cuda' else False,
        torch_compile=False,
        warmup_steps=500,
        weight_decay=0.01,
        logging_dir='./logs',
        logging_steps=50,
        eval_strategy="epoch",
        report_to="none"
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train_dataset,
        eval_dataset=tokenized_eval_dataset,
        compute_metrics=compute_metrics,
        data_collator=data_collator,
    )

    print("\nStarting training...")
    trainer.train()
    print("Training finished.")

    print("\n--- Evaluating Model ---")
    evaluation_results = trainer.evaluate()
    print("\n--- Evaluation Results ---")
    for key, value in evaluation_results.items():
        print(f"{key}: {value}")

    predictions = trainer.predict(tokenized_eval_dataset)
    predicted_labels = np.argmax(predictions.predictions, axis=1)
    true_labels = tokenized_eval_dataset['label']

    print("\n--- Misclassification Analysis ---")
    misclassified_count = 0
    original_eval_reviews = eval_dataset['review']
    for i in range(len(true_labels)):
        true_label_item = true_labels[i].cpu().numpy()
        if predicted_labels[i] != true_label_item:
            misclassified_count += 1
            print(f"Review: {original_eval_reviews[i]}")
            print(f"  - True Label: {'positive' if true_label_item == 1 else 'negative'}")
            print(f"  - Predicted Label: {'positive' if predicted_labels[i] == 1 else 'negative'}\n")
            if misclassified_count >= 10:
                break

    if misclassified_count == 0:
        print("No misclassifications found in the evaluated subset.")

if __name__ == '__main__':
    main()