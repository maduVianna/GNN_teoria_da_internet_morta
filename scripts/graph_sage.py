import torch
import torch.nn.functional as F
from torch.nn import Linear
from torch_geometric.nn import SAGEConv

class GraphSAGE(torch.nn.Module):
    def __init__(self):
        super().__init__()

        self.conv1 = SAGEConv(384, 128, aggr='mean')
        self.conv2 = SAGEConv(128, 64, aggr='mean')

        self.classifier = Linear(64, 2)


    #Vai retornar um logit, onde a primeira posicão é a pontuacão para ser 0 (humano) e a segunda posição é a pontuação para ser 1 (artificial)
   #Só se tornam efetivamente probabilidade quando passamos o logit por uma funcão softmax
    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)

        x = self.conv2(x, edge_index)
        x = F.relu(x)

        x = self.classifier(x)

        return x

    