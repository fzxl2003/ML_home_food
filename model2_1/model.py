
import torch
import torch.nn as nn
import torch.nn.functional as F

class CuisineClassifier_Linear(nn.Module):
    def __init__(self, input_dim, num_classes):
        super(CuisineClassifier_Linear, self).__init__()

        self.linear = nn.Linear(input_dim, num_classes)

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.linear(x)
        return x


class CuisineClassifier_MLP(nn.Module):
    def __init__(self, vocab_size, num_classes, embedding_dim=300, hidden_dim=128, dropout_rate=0.3):
        super(CuisineClassifier_MLP, self).__init__()
        self.fc1 = nn.Linear(vocab_size, embedding_dim)
        self.fc2 = nn.Linear(embedding_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, num_classes)
        self.dropout = nn.Dropout(dropout_rate)
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        return x
