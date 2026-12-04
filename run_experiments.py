import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np


RESULTS_DIR = Path(__file__).resolve().parent / "results"
MODELS = {"MLP": "mlp", "GraphSAGE": "graph_sage"}
SPLITS = {"train": "Treino", "validation": "Validação", "test": "Teste"}
COLORS = {"MLP": "#2474a6", "GraphSAGE": "#a84624"}


def save_figure(figure, output_dir, filename):
    figure.savefig(output_dir / filename, dpi=200)
    plt.close(figure)


def plot_accuracy(metrics, output_dir):
    figure, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    positions = np.arange(len(SPLITS))
    width = 0.35
    lower_bound, upper_bound = 1.0, 0.0
    for index, (model, runs) in enumerate(metrics.items()):
        scores = np.array([[run[split]["accuracy"] for split in SPLITS] for run in runs])
        means = scores.mean(axis=0)
        deviations = scores.std(axis=0, ddof=1) if len(runs) > 1 else np.zeros_like(means)
        lower_bound = min(lower_bound, (means - deviations).min())
        upper_bound = max(upper_bound, (means + deviations).max())
        bars = ax.bar(
            positions + (index - 0.5) * width,
            means,
            width,
            yerr=deviations,
            capsize=4,
            label=model,
            color=COLORS[model],
        )
        ax.bar_label(bars, labels=[f"{value:.1%}" for value in means], padding=3)
    ax.set_xticks(positions, SPLITS.values())
    span = max(upper_bound - lower_bound, 0.02)
    ax.set_ylim(max(0, lower_bound - 0.15 * span), upper_bound + 0.20 * span)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=7))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=None))
    ax.set_ylabel("Acurácia")
    ax.set_title("Acurácia média por conjunto (± desvio padrão entre seeds)")
    ax.legend(loc="upper right")
    save_figure(figure, output_dir, "comparacao_acuracia.png")


def plot_confusion_matrices(metrics, output_dir):
    classes = ["Humano", "Artificial"]
    for split, split_name in SPLITS.items():
        matrices = {
            model: np.sum([run[split]["confusion_matrix"] for run in runs], axis=0)
            for model, runs in metrics.items()
        }
        maximum = max(matrix.max() for matrix in matrices.values())
        figure, axes = plt.subplots(1, len(matrices), figsize=(9, 4), layout="constrained")
        for ax, (model, matrix) in zip(axes, matrices.items()):
            image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=maximum)
            for (row, column), count in np.ndenumerate(matrix):
                color = "white" if count > maximum / 2 else "black"
                ax.text(column, row, str(count), color=color, ha="center", va="center")
            ax.set_xticks(range(len(classes)), classes)
            ax.set_yticks(range(len(classes)), classes)
            ax.set(xlabel="Classe prevista", ylabel="Classe real", title=model)
        figure.colorbar(image, ax=axes, label="Contagem")
        figure.suptitle(f"Matrizes de confusão — {split_name} (soma das seeds)")
        save_figure(figure, output_dir, f"matrizes_confusao_{split}.png")


def plot_mean_loss(histories, output_dir):
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, (key, title) in zip(axes, [("train_loss", "Treino"), ("val_loss", "Validação")]):
        for model, runs in histories.items():
            mean = np.mean([run[key] for run in runs], axis=0)
            ax.plot(range(1, len(mean) + 1), mean, label=model, color=COLORS[model])
        ax.set(xlabel="Época", ylabel="Loss média", title=title)
        ax.grid(alpha=0.25)
        ax.legend()
    figure.suptitle("Loss média por época entre as seeds")
    save_figure(figure, output_dir, "loss_media.png")


def generate_plots(results_dir, seeds):
    metrics = {}
    histories = {}
    for model, directory in MODELS.items():
        runs = [results_dir / directory / f"seed_{seed}" for seed in seeds]
        metrics[model] = [json.loads((run / "metrics.json").read_text(encoding="utf-8")) for run in runs]
        histories[model] = [json.loads((run / "history.json").read_text(encoding="utf-8")) for run in runs]

    output_dir = results_dir / "comparacao"
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_accuracy(metrics, output_dir)
    plot_confusion_matrices(metrics, output_dir)
    plot_mean_loss(histories, output_dir)
    return output_dir


def main():
    from main import main as train_graphsage
    from main_mlp import SEEDS, main as train_mlp

    train_mlp()
    train_graphsage()
    output_dir = generate_plots(RESULTS_DIR, SEEDS)
    print(f"Gráficos comparativos salvos em {output_dir}")


if __name__ == "__main__":
    main()
