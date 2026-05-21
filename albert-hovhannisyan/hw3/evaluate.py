import numpy as np
import matplotlib.pyplot as plt
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score, classification_report
from transformers import BertForSequenceClassification, BertTokenizer, Trainer, TrainingArguments
import torch
import json
import os


def load_training_logs(log_dir="./logs"):
    """Load training logs from trainer_state.json."""
    state_path = "./results/trainer_state.json"
    if not os.path.exists(state_path):
        for d in os.listdir("./results"):
            candidate = os.path.join("./results", d, "trainer_state.json")
            if os.path.exists(candidate):
                state_path = candidate
                break

    if not os.path.exists(state_path):
        print("Warning: trainer_state.json not found. Cannot plot loss curves.")
        return None

    with open(state_path) as f:
        state = json.load(f)
    return state["log_history"]


def plot_loss_curves(log_history):
    """Plot training and validation loss curves."""
    train_losses = [(entry["step"], entry["loss"]) for entry in log_history if "loss" in entry]
    eval_losses = [(entry["step"], entry["eval_loss"]) for entry in log_history if "eval_loss" in entry]

    if not train_losses and not eval_losses:
        print("No loss data found in logs.")
        return

    fig, ax = plt.subplots(1, 1, figsize=(10, 6))

    if train_losses:
        steps, losses = zip(*train_losses)
        ax.plot(steps, losses, label="Training Loss", alpha=0.8)

    if eval_losses:
        steps, losses = zip(*eval_losses)
        ax.plot(steps, losses, label="Validation Loss", marker="o", markersize=8)

    ax.set_xlabel("Step")
    ax.set_ylabel("Loss")
    ax.set_title("Training & Validation Loss Curves")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("loss_curves.png", dpi=150)
    print("Loss curves saved to loss_curves.png")
    plt.close()


def show_example_predictions(model, tokenizer, dataset, num_examples=10):
    """Show example predictions from the validation set."""
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    label_map = {0: "negative", 1: "positive"}
    indices = np.random.choice(len(dataset), size=num_examples, replace=False)

    print("\n=== Example Predictions ===")
    print(f"{'Text':<60} {'True':>10} {'Predicted':>10} {'Correct':>8}")
    print("-" * 92)

    correct = 0
    for idx in indices:
        example = dataset[int(idx)]
        text = example["sentence"]
        true_label = example["label"]

        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128, padding=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)
            pred_label = torch.argmax(outputs.logits, dim=-1).item()

        is_correct = pred_label == true_label
        correct += is_correct

        display_text = text[:57] + "..." if len(text) > 60 else text
        print(
            f"{display_text:<60} {label_map[true_label]:>10} {label_map[pred_label]:>10} "
            f"{'✓' if is_correct else '✗':>8}"
        )

    print(f"\nCorrect: {correct}/{num_examples}")


def main():
    model_path = "./best_model"
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}. Run train.py first.")
        return

    tokenizer = BertTokenizer.from_pretrained(model_path)
    model = BertForSequenceClassification.from_pretrained(model_path)

    dataset = load_dataset("sst2")

    log_history = load_training_logs()
    if log_history:
        plot_loss_curves(log_history)

    def tokenize(batch):
        return tokenizer(batch["sentence"], padding=True, truncation=True, max_length=128)

    tokenized_val = dataset["validation"].map(tokenize, batched=True)
    tokenized_val.set_format("torch", columns=["input_ids", "attention_mask", "label"])

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        return {
            "accuracy": accuracy_score(labels, predictions),
            "f1": f1_score(labels, predictions, average="weighted"),
        }

    training_args = TrainingArguments(
        output_dir="./eval_results",
        per_device_eval_batch_size=32,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        compute_metrics=compute_metrics,
    )

    results = trainer.evaluate(eval_dataset=tokenized_val)
    print("\n=== Final Evaluation Results ===")
    print(f"Accuracy:  {results['eval_accuracy']:.4f}")
    print(f"F1 Score:  {results['eval_f1']:.4f}")
    print(f"Eval Loss: {results['eval_loss']:.4f}")

    show_example_predictions(model, tokenizer, dataset["validation"])

    print("\n=== Report Summary ===")
    print(f"Dataset: SST-2 (Stanford Sentiment Treebank)")
    print(f"  Train size:      {len(dataset['train'])} examples")
    print(f"  Validation size: {len(dataset['validation'])} examples")
    print(f"Model: bert-base-uncased (12 layers, 110M parameters)")
    print(f"Hyperparameters:")
    print(f"  Epochs:          3")
    print(f"  Train batch size: 16")
    print(f"  Eval batch size:  32")
    print(f"  Max seq length:   128")
    print(f"  Learning rate:    5e-5 (default)")
    print(f"Results:")
    print(f"  Accuracy:  {results['eval_accuracy']:.4f}")
    print(f"  F1 Score:  {results['eval_f1']:.4f}")


if __name__ == "__main__":
    main()
