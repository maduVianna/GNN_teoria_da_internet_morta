import torch
import torch.nn as nn

from scripts.mlp import MLP

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

def train_model(x_train, y_train, x_val, y_val, epochs = 100, lr = 0.001):

    # instanciando o modelo
    model =  MLP()

    # funcao de perda - Cross Entropy Loss
    criterion = nn.CrossEntropyLoss()

    # otimizador - Adam
    optmizer = torch.optim.Adam(
        model.parameters(),
        lr = lr
    )

    # historico de treinamento
    history = {

        "train_loss": [],
        "val_loss": [],
        "val_accuracy": []

    }

    # loop de treinamento
    for epoch in range(epochs):

        model.train

        # zerando os gradientes anteriores
        optmizer.zero_grad()

        # forward pass
        out = model(x_train)

        # calculando a loss
        loss = criterion(out, y_train)

        # backpropagation
        loss.backward()

        # atualizando os pesos
        optmizer.step()

        # avaliacao na validacao
        model.eval()

        # usa no_grad para nao modificar pesos e apenas avaliar o desempenho da rede
        with torch.no_grad():

            val_out = model(x_val)

            val_loss = criterion(val_out, y_val)

            val_predictions = val_out.argmax(dim=1)

            val_accuracy = (
                val_predictions == y_val
            ).float().mean()

            # salvando o historico
            history["train_loss"].append(loss.item())
            history["val_loss"].append(val_loss.item())
            history["val_accuracy"].append(val_accuracy.item())

         # Exibindo os resultados
        if (epoch + 1) % 10 == 0:

            print(
                f"Época [{epoch + 1}/{epochs}] "
                f"- Train Loss: {loss.item():.4f} "
                f"- Val Loss: {val_loss.item():.4f} "
                f"- Val Accuracy: {val_accuracy.item():.4f}"
            )

    return model, history

def evaluate_model(model, x, y):

    model.eval()

    with torch.no_grad():

        out = model(x)

        predictions = out.argmax(dim=1)

    y_true = y.cpu().numpy()
    y_pred = predictions.cpu().numpy()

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
        zero_division=0,
        output_dict=True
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