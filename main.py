import torch
from scripts.similaridade_cosseno import build_graph
from scripts.graph_sage import GraphSAGE
from scripts.train import train_model
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def main():

    # Construindo o grafo
    graph = build_graph()

    print("Grafo carregado:")
    print(graph)

    # Instanciando o modelo GraphSAGE
    model = GraphSAGE()

    # Executando o forward pass
    out = model(graph.x, graph.edge_index)

    # Treinando a GraphSAGE
    model = train_model(graph, epochs=100, lr=0.001)


    #Salvando os pesos
    torch.save(
        model.state_dict(),
        "models/graph_sage.pth"
    )

    #Primeiras avaliações do modelo treinado
    # Avaliação na validação
    model.eval()

    with torch.no_grad():
        out = model(graph.x, graph.edge_index)

        predictions = out.argmax(dim=1)

        y_true = graph.y[graph.test_mask].numpy()
        y_pred = predictions[graph.test_mask].numpy()

    print("\nResultados do teste:")

    print("\nAcurácia:", accuracy_score(y_true, y_pred))

    print("\nRelatório de classificação:")
    print(classification_report(
        y_true,
        y_pred,
        target_names=["Humano", "Artificial"]
    ))

    print("\nMatriz de confusão:")
    print(confusion_matrix(y_true, y_pred))

if __name__ == "__main__":
    main()