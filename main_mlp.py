import json
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
import random

from scripts.train_mlp import train_model, evaluate_model


# Caminho raiz do projeto
PROJECT_ROOT = Path(__file__).resolve().parent

SEEDS = [42, 123, 456, 789, 2026]


def load_data(split):

    # Caminho dos embeddings
    embeddings_path = (
        PROJECT_ROOT / "data" / "embeddings"
        / f"{split}_embeddings.npy"
    )

    # Caminho dos rótulos
    labels_path = (
        PROJECT_ROOT / "data" / "inputs"
        / f"{split}.json"
    )

    # Carregando os embeddings
    embeddings = np.load(embeddings_path)

    # Carregando os rótulos
    with open(labels_path, "r", encoding="utf-8") as f:

        data = json.load(f)

    labels = [item["label"] for item in data]

    # Convertendo para tensores
    x = torch.tensor(
        embeddings,
        dtype=torch.float32
    )

    y = torch.tensor(
        labels,
        dtype=torch.long
    )

    # Verificando as dimensões
    assert x.ndim == 2 and x.shape[1] == 384
    assert len(x) == len(y)
    assert torch.all((y == 0) | (y == 1))

    return x, y


def set_seed(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)


def plot_history(history, output_dir, model_name="MLP"):

    epochs = range(
        1, len(history["train_loss"]) + 1
    )

    # Gráfico de loss
    plt.figure(figsize=(8, 5))

    plt.plot(
        epochs,
        history["train_loss"],
        label="Training Loss"
    )

    plt.plot(
        epochs,
        history["val_loss"],
        label="Validation Loss"
    )

    plt.xlabel("Época")
    plt.ylabel("Loss")
    plt.title(f"{model_name} - Evolução da Loss")
    plt.legend()
    plt.grid()
    plt.tight_layout()

    plt.savefig(
        output_dir / "loss.png",
        dpi=300
    )

    plt.close()

    # Gráfico de acurácia
    plt.figure(figsize=(8, 5))

    plt.plot(
        epochs,
        history["val_accuracy"],
        label="Validation Accuracy"
    )

    plt.xlabel("Época")
    plt.ylabel("Accuracy")
    plt.title(f"{model_name} - Acurácia de Validação")
    plt.legend()
    plt.grid()
    plt.tight_layout()

    plt.savefig(
        output_dir / "accuracy.png",
        dpi=300
    )

    plt.close()


def summarize_results(results):

    summary = {}

    for split in ["train", "validation", "test"]:

        summary[split] = {}

        for metric in ["accuracy", "f1_macro"]:

            values = [
                result[split][metric]
                for result in results
            ]

            mean = np.mean(values)

            std = np.std(values, ddof=1)

            summary[split][metric] = {
                "mean": float(mean),
                "std": float(std),
                "values": values
            }

    return summary


def main():

    # Carregando os conjuntos uma única vez
    x_train, y_train = load_data("train")
    x_val, y_val = load_data("validation")
    x_test, y_test = load_data("test")

    print("Treinamento:", x_train.shape, y_train.shape)
    print("Validação:", x_val.shape, y_val.shape)
    print("Teste:", x_test.shape, y_test.shape)

    # Diretório dos resultados
    results_path = PROJECT_ROOT / "results" / "mlp"

    results_path.mkdir(
        parents=True,
        exist_ok=True
    )

    # Armazenando os resultados das execuções
    all_results = []

    for seed in SEEDS:

        print("\n" + "=" * 50)
        print(f"MLP - SEED {seed}")
        print("=" * 50)

        # Configurando a aleatoriedade
        set_seed(seed)

        # Criando diretório da execução
        seed_path = results_path / f"seed_{seed}"

        seed_path.mkdir(exist_ok=True)

        # Treinando uma nova MLP
        model, history = train_model(
            x_train,
            y_train,
            x_val,
            y_val,
            epochs=100,
            lr=0.001
        )

        # Avaliando o treinamento
        print("\n===== TREINAMENTO =====")

        train_metrics = evaluate_model(
            model, x_train, y_train
        )

        # Avaliando a validação
        print("\n===== VALIDAÇÃO =====")

        val_metrics = evaluate_model(
            model, x_val, y_val
        )

        # Avaliando o teste
        print("\n===== TESTE =====")

        test_metrics = evaluate_model(
            model, x_test, y_test
        )

        # Organizando as métricas
        result = {
            "seed": seed,
            "train": train_metrics,
            "validation": val_metrics,
            "test": test_metrics
        }

        all_results.append(result)

        # Salvando os pesos
        torch.save(
            model.state_dict(),
            seed_path / "mlp.pth"
        )

        # Salvando o histórico
        with open(
            seed_path / "history.json",
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(history, f, indent=4)

        # Salvando as métricas
        with open(
            seed_path / "metrics.json",
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(result, f, indent=4)

        # Salvando os gráficos
        plot_history(
            history,
            seed_path,
            model_name="MLP"
        )

    # Calculando as estatísticas finais
    summary = summarize_results(all_results)

    # Salvando o resumo
    with open(
        results_path / "summary.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(summary, f, indent=4)

    # Exibindo os resultados finais
    print("\n" + "=" * 50)
    print("RESULTADOS FINAIS - MLP")
    print("=" * 50)

    for split, metrics in summary.items():

        print(f"\n{split.upper()}")

        for metric, stats in metrics.items():

            mean = stats["mean"]
            std = stats["std"]

            print(
                f"{metric}: "
                f"{mean:.4f} ± {std:.4f}"
            )


if __name__ == "__main__":

    main()