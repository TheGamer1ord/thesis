"""
Step 4 of the centralized detector.

Called by:  run_centralized.py
Reads:      predictions from train_models.py, and y_test from prepare_data.py
Writes:     results/centralized_metrics.csv
            results/model_comparison.png
            results/centralized_notes.txt

Both models go through score_one_model(), so the columns in the table
mean the same thing for each row.

The number the thesis should quote is attack F1, plus the false positive
rate. Accuracy is printed too, but a high accuracy can hide a detector
that rarely fires on the attack class, or one that flags everything.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


def score_one_model(model_name, y_true, y_pred):
    """Score one model on the official test file. Positive class = attack = 1."""
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="binary",
        pos_label=1,
        zero_division=0,
    )
    accuracy = float((y_true == y_pred).mean())

    # labels=[0, 1] keeps the order stable even if one class is missing.
    true_negative, false_positive, false_negative, true_positive = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()
    benign_total = true_negative + false_positive
    false_positive_rate = float(false_positive / benign_total) if benign_total else 0.0

    row = {
        "model": model_name,
        "accuracy": accuracy,
        "attack_precision": float(precision),
        "attack_recall": float(recall),
        "attack_f1": float(f1),
        "false_positive_rate": false_positive_rate,
        "true_negative": int(true_negative),
        "false_positive": int(false_positive),
        "false_negative": int(false_negative),
        "true_positive": int(true_positive),
    }
    _print_row(row)
    return row


def attack_category_counts(names):
    """Counts of attack_cat. This column was not given to the model."""
    return pd.Series(names).value_counts().rename_axis("attack_cat").reset_index(name="rows")


def save_results(
    rows,
    train_counts,
    test_counts,
    results_dir,
    feature_count,
    dataset_name="UNSW-NB15",
    split_note="official training file and official testing file",
):
    """Write the table, the chart, and a short note for the thesis draft."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    table = pd.DataFrame(rows)
    metrics_path = results_dir / "centralized_metrics.csv"
    table.to_csv(metrics_path, index=False)

    train_counts.to_csv(results_dir / "attack_cat_counts_train.csv", index=False)
    test_counts.to_csv(results_dir / "attack_cat_counts_test.csv", index=False)

    chart_path = results_dir / "model_comparison.png"
    _plot(table, chart_path, dataset_name)

    notes_path = results_dir / "centralized_notes.txt"
    notes_path.write_text(_notes(table, feature_count, dataset_name, split_note), encoding="utf-8")

    print("Step 4 done. Files written:")
    print(f"  {metrics_path}")
    print(f"  {chart_path}")
    print(f"  {notes_path}")
    print(f"  {results_dir / 'attack_cat_counts_train.csv'}")
    print(f"  {results_dir / 'attack_cat_counts_test.csv'}")
    return metrics_path


def _print_row(row):
    print(f"  {row['model']}")
    print(f"    accuracy             {row['accuracy']:.4f}")
    print(f"    attack precision     {row['attack_precision']:.4f}")
    print(f"    attack recall        {row['attack_recall']:.4f}")
    print(f"    attack F1            {row['attack_f1']:.4f}")
    print(f"    false positive rate  {row['false_positive_rate']:.4f}")
    print(
        "    confusion matrix (rows are the true class, attack is the positive class): "
        f"TN {row['true_negative']}, FP {row['false_positive']}, "
        f"FN {row['false_negative']}, TP {row['true_positive']}"
    )


def _plot(table, chart_path, dataset_name="UNSW-NB15"):
    """Bar chart of the three numbers that go in the thesis table."""
    metrics = ["attack_precision", "attack_recall", "attack_f1"]
    metric_labels = ["Attack precision", "Attack recall", "Attack F1"]
    models = list(table["model"])

    figure, axis = plt.subplots(figsize=(8, 4.5))
    bar_width = 0.35
    positions = list(range(len(metrics)))

    for index, model_name in enumerate(models):
        values = [float(table.loc[table["model"] == model_name, metric].iloc[0]) for metric in metrics]
        offset = (index - (len(models) - 1) / 2) * bar_width
        bars = axis.bar([position + offset for position in positions], values, width=bar_width, label=model_name)
        for bar, value in zip(bars, values):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{value:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    axis.set_xticks(positions)
    axis.set_xticklabels(metric_labels)
    axis.set_ylim(0, 1.08)
    axis.set_ylabel("Score on the held-out test split")
    axis.set_title(f"Centralized detector on {dataset_name}")
    axis.legend()
    figure.tight_layout()
    figure.savefig(chart_path, dpi=150)
    plt.close(figure)


def _notes(table, feature_count, dataset_name="UNSW-NB15", split_note="official training file and official testing file"):
    lines = [
        "Centralized detector, stage 1 of the thesis.",
        f"Dataset: {dataset_name}. {split_note}.",
        "Task: binary. 0 = benign, 1 = attack.",
        f"Encoded feature count: {feature_count}.",
        "",
        "These two rows are the ceiling for the later federated experiment.",
        "The federated model should be compared with the neural net row.",
        "Logistic regression is only the simple baseline.",
        "",
        "Quote attack F1 and the false positive rate. Do not lead with accuracy.",
        "",
    ]
    for _, row in table.iterrows():
        lines.append(
            f"{row['model']}: attack F1 {row['attack_f1']:.4f}, "
            f"precision {row['attack_precision']:.4f}, "
            f"recall {row['attack_recall']:.4f}, "
            f"FPR {row['false_positive_rate']:.4f}, "
            f"accuracy {row['accuracy']:.4f}"
        )
    lines.append("")
    better = table.sort_values("attack_f1", ascending=False).iloc[0]
    lines.append(f"Higher attack F1 on this run: {better['model']}.")
    lines.append("The saved neural net is the last epoch, not the epoch with the best test score.")
    lines.append("")
    return "\n".join(lines)
