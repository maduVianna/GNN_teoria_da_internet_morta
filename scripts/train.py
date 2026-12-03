import torch

from scripts.graph_sage import GraphSAGE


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

    # Loop de treinamento
    for epoch in range(epochs):

        model.train()

        # Zerando os gradientes anteriores
        optimizer.zero_grad()

        # Forward pass
        out = model(graph.x, graph.edge_index)

        # Calculando a loss (os rótulos de teste e avaliacão não são usados)
        loss = criterion(
            out[graph.train_mask],
            graph.y[graph.train_mask]
        )

        # Backpropagation
        loss.backward()

        # Atualizando os pesos
        optimizer.step()

        # Exibindo a loss (p/ conferir)
        if (epoch + 1) % 10 == 0:
            print(f"Época [{epoch + 1}/{epochs}] - Loss: {loss.item():.4f}")

        #Avaliacão na validacão
        model.eval()

        with torch.no_grad():

            val_out = model(graph.x, graph.edge_index)
            val_loss = criterion(
                val_out[graph.val_mask],
                graph.y[graph.val_mask]
            )

            val_predictions = val_out[graph.val_mask].argmax(dim=1)

            val_accuracy = (val_predictions == graph.y[graph.val_mask]).float().mean()

        # Exibindo os resultados
        if (epoch + 1) % 10 == 0:

            print(
                f"Época [{epoch + 1}/{epochs}] "
                f"- Train Loss: {loss.item():.4f} "
                f"- Val Loss: {val_loss.item():.4f} "
                f"- Val Accuracy: {val_accuracy.item():.4f}"
            )

    return model