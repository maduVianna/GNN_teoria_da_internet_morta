# GNN_teoria_da_internet_morta
Arquitetura: GraphSAGE, dimensões 384 → 128 → 64 → 2.
K = 3.
Learning rate: 0.001.
Épocas: 100.
Métricas finais de validação e teste.
Versão do código utilizada.

## Treinamento e gráficos comparativos

Na raiz do projeto, instale as dependências de treinamento no ambiente Python ativo:

```powershell
python -m pip install numpy torch torch-geometric scikit-learn matplotlib
```

Com os embeddings e rótulos em `data/`, treine MLP e GraphSAGE nas cinco seeds e gere todos os gráficos:

```powershell
python run_experiments.py
```

Os gráficos comparativos ficam em `results/comparacao/`:

- `comparacao_acuracia.png` mostra a média e o desvio padrão amostral da acurácia final de treino, validação e teste.
- `matrizes_confusao_*.png` mostra os dois modelos lado a lado em cada conjunto. Cada célula soma as predições das cinco seeds, portanto cada exemplo contribui uma vez por seed.
- `loss_media.png` mostra a média da loss por época entre as seeds, com painéis de treino e validação.
