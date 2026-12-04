import torch.nn as nn
import torch.nn.functional as F

class MLP(nn.Module):

    # mesmas dimensoes da GNN
    def __init__(self):
        super().__init__()

        self.fc1 = nn.Linear(384, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 2)

    # define o caminho que os dados percorrem na rede
    def forward(self, x):

        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)

        return x