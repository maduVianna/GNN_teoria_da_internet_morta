import json
from pathlib import Path

import torch

from scripts.similaridade_cosseno import build_graph

from scripts.train import train_model, evaluate_model

from main_mlp import (
    set_seed,
    summarize_results,
    plot_history,
    SEEDS
)


PROJECT_ROOT = Path(__file__).resolve().parent


def main():

    # Construindo o grafo uma única vez
    graph = build_graph()

    print("Grafo carregado:")
    print(graph)

    print("Nós de treinamento:",
          graph.train_mask.sum().item())

    print("Nós de validação:",
          graph.val_mask.sum().item())

    print("Nós de teste:",
          graph.test_mask.sum().item())

    # Diretório dos resultados
    results_path = (
        PROJECT_ROOT / "results" / "graph_sage"
    )

    results_path.mkdir(
        parents=True,
        exist_ok=True
    )

    all_results = []

    for seed in SEEDS:

        print("\n" + "=" * 50)
        print(f"GRAPHSAGE - SEED {seed}")
        print("=" * 50)

        # Configurando a seed
        set_seed(seed)

        # Diretório da execução
        seed_path = results_path / f"seed_{seed}"

        seed_path.mkdir(exist_ok=True)

        # Treinando uma nova GraphSAGE
        model, history = train_model(
            graph,
            epochs=100,
            lr=0.001
        )

        # Avaliação no treinamento
        print("\n===== TREINAMENTO =====")

        train_metrics = evaluate_model(
            model,
            graph,
            graph.train_mask
        )

        # Avaliação na validação
        print("\n===== VALIDAÇÃO =====")

        val_metrics = evaluate_model(
            model,
            graph,
            graph.val_mask
        )

        # Avaliação no teste
        print("\n===== TESTE =====")

        test_metrics = evaluate_model(
            model,
            graph,
            graph.test_mask
        )

        # Organizando os resultados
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
            seed_path / "graph_sage.pth"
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
            model_name="GraphSAGE"
        )

    # Calculando média e desvio padrão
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
    print("RESULTADOS FINAIS - GRAPHSAGE")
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