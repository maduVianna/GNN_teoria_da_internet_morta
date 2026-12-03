import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data


def build_graph(K=3):

    # Caminho raiz do projeto
    project_root = Path(__file__).resolve().parent.parent

    # --------------------------------------------------------------------------------------------------------------
    # Carregando os embeddings e calculando a matriz de similaridade
    # --------------------------------------------------------------------------------------------------------------
    #Vamos criar um grafo com todos os conjuntos (treino, validação e teste) 
    embeddings = []
    embeddings_path = project_root / 'data' / 'embeddings' / 'train_embeddings.npy'

    for split in ['train', 'validation', 'test']:
        embeddings_path = project_root / 'data' / 'embeddings' / f'{split}_embeddings.npy'
        data = np.load(embeddings_path)

        # Converte os embeddings para um tensor PyTorch
        embeddings.append(torch.tensor(data, dtype=torch.float32))


    #Concatenando os embeddings
    embeddings = torch.cat(embeddings, dim=0)

    # Normaliza cada vetor
    embeddings = F.normalize(embeddings, p=2, dim=1)

    # Calcula a matriz de similaridade
    similarities = embeddings @ embeddings.T

    # Impede que um nó seja selecionado como vizinho de si mesmo
    similarities.fill_diagonal_(-1)

    # --------------------------------------------------------------------------------------------------------------
    # Criando o grafo
    # --------------------------------------------------------------------------------------------------------------

    # Selecionando os K vizinhos mais próximos para cada vetor
    _, top_k_indices = torch.topk(similarities, k=K, dim=1)

    # Quantidade de nós no grafo
    num_nodes = embeddings.shape[0]

    # Criando os nós de origem
    source_nodes = torch.arange(num_nodes).repeat_interleave(K)

    # Criando os nós de destino
    target_nodes = top_k_indices.reshape(-1)

    # Juntando os nós de origem e destino em uma matriz de arestas
    edges = torch.stack([source_nodes, target_nodes], dim=0)

    # Adicionando as arestas reversas
    reverse_edges = torch.stack([target_nodes, source_nodes], dim=0)

    # Juntando as arestas originais e reversas
    edge_index = torch.cat([edges, reverse_edges], dim=1)

    # Eliminando arestas duplicadas
    edge_index = torch.unique(edge_index, dim=1)

    # --------------------------------------------------------------------------------------------------------------
    # Carregando os rótulos dos textos
    # --------------------------------------------------------------------------------------------------------------

    labels = []

    for split in ['train', 'validation', 'test']:

        path = project_root / 'data' / 'inputs' / f'{split}.json'

        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        labels.extend([item['label'] for item in data])

    labels = torch.tensor(labels, dtype=torch.long)

#--------------------------------------------------------------------------------------------------------------
# Criando as máscaras
#--------------------------------------------------------------------------------------------------------------
    num_train = len(np.load(
        project_root / 'data' / 'embeddings' / 'train_embeddings.npy'
    ))

    num_val = len(np.load(
        project_root / 'data' / 'embeddings' / 'validation_embeddings.npy'
    ))

    num_test = len(np.load(
        project_root / 'data' / 'embeddings' / 'test_embeddings.npy'
    ))

    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    val_mask = torch.zeros(num_nodes, dtype=torch.bool)
    test_mask = torch.zeros(num_nodes, dtype=torch.bool)

    train_mask[:num_train] = True
    val_mask[num_train:num_train + num_val] = True
    test_mask[num_train + num_val:] = True

    # --------------------------------------------------------------------------------------------------------------
    # Criando o objeto Data do PyTorch Geometric
    # --------------------------------------------------------------------------------------------------------------

    graph = Data(
        x=embeddings,
        edge_index=edge_index,
        y=labels,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask
    )

    return graph

