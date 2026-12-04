import torch

from scripts.graph_sage import GraphSAGE

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)


def train_model(graph, epochs=100, lr=0.001):

    # Instanciando o modelo
    model = GraphSAGE()

    # Função de perda
    criterion = torch.nn.CrossEntropyLoss()

    # Otimizador
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr
    )

    # Histórico do treinamento
    history = {
        "train_loss": [],
        "val_loss": [],
        "val_accuracy": []
    }

    for epoch in range(epochs):

        model.train()

        optimizer.zero_grad()

        # Forward pass
        out = model(graph.x, graph.edge_index)

        # Loss somente nos nós de treinamento
        loss = criterion(
            out[graph.train_mask],
            graph.y[graph.train_mask]
        )

        # Backpropagation
        loss.backward()

        # Atualização dos pesos
        optimizer.step()

        # Avaliação na validação
        model.eval()

        with torch.no_grad():

            val_out = model(
                graph.x,
                graph.edge_index
            )

            val_loss = criterion(
                val_out[graph.val_mask],
                graph.y[graph.val_mask]
            )

            val_predictions = (
                val_out[graph.val_mask].argmax(dim=1)
            )

            val_accuracy = (
                val_predictions == graph.y[graph.val_mask]
            ).float().mean()

        # Salvando o histórico
        history["train_loss"].append(loss.item())

        history["val_loss"].append(val_loss.item())

        history["val_accuracy"].append(
            val_accuracy.item()
        )

        if (epoch + 1) % 10 == 0:

            print(
                f"Época [{epoch + 1}/{epochs}] "
                f"- Train Loss: {loss.item():.4f} "
                f"- Val Loss: {val_loss.item():.4f} "
                f"- Val Accuracy: {val_accuracy.item():.4f}"
            )

    return model, history


def evaluate_model(model, graph, mask):

    model.eval()

    with torch.no_grad():

        out = model(
            graph.x,
            graph.edge_index
        )

        predictions = out.argmax(dim=1)

    # Selecionando somente os nós desejados
    y_true = graph.y[mask].cpu().numpy()

    y_pred = predictions[mask].cpu().numpy()

    accuracy = accuracy_score(y_true, y_pred)

    f1 = f1_score(
        y_true,
        y_pred,
        average="macro"
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["Humano", "Artificial"],
        output_dict=True,
        zero_division=0
    )

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    print("\nAcurácia:")
    print(accuracy)

    print("\nMacro F1-score:")
    print(f1)

    print("\nRelatório de classificação:")
    print(classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["Humano", "Artificial"],
        zero_division=0
    ))

    print("\nMatriz de confusão:")
    print(matrix)

    return {
        "accuracy": float(accuracy),
        "f1_macro": float(f1),
        "classification_report": report,
        "confusion_matrix": matrix.tolist()
    }