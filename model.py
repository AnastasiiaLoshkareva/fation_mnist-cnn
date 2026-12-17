from torch import nn

# Модель MLP
class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten=nn.Flatten()
        self.linear_relu_stack=nn.Sequential(
            nn.Linear(28*28,512),
            nn.ReLU(),
            nn.Linear(512,512),
            nn.ReLU(),
            nn.Linear(512,10),
        )

    def forward(self,x):
        x=self.flatten(x)
        logits=self.linear_relu_stack(x)
        return logits

# Сверточная Нейронная сеть CNN
class CNN(nn.Module):
    def __init__(self, dropout=0.0):      # параметр dropout
        super().__init__()
        # Извлечение признаков: два блока Conv - ReLU - MaxPool
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),   # 1×28×28  → 32×28×28
            nn.ReLU(),
            nn.MaxPool2d(2),                               #          → 32×14×14
            nn.Conv2d(32, 64, kernel_size=3, padding=1),   # 32×14×14  → 64×14×14
            nn.ReLU(),
            nn.MaxPool2d(2)                                #          → 64×7×7
        )
        self.dropout = nn.Dropout(dropout)             # отдельно от Sequential чтобы не сдвигать номера слоёв.Тогда старый файл best_cnn.pth перестанет загружаться в новый класс
        # Классификатор: маленький MLP
        self.classifier = nn.Sequential(
            nn.Flatten(),                          # 3136
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10)                    #          → 10 классов
        )

    def forward(self,x):
        x = self.features(x)
        x = self.dropout(x)
        return self.classifier(x)