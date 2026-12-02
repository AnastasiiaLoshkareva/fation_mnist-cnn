import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import ToTensor

torch.manual_seed(42)   # фиксируем случайность, чтобы результаты повторялись

learning_rate = 1e-3      # скорость обучения
batch_size = 64           # размер пакета
epochs = 5                # количество эпох

train_data = datasets.FashionMNIST(
    root="data",
    train=True,
    download=True,
    transform=ToTensor())

test_data = datasets.FashionMNIST(
    root="data",
    train=False,
    download=True,
    transform=ToTensor()
)

train_dataloader = DataLoader(train_data,batch_size=batch_size)
test_dataloader = DataLoader(test_data,batch_size=batch_size)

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

# обучение модели
def train_loop(dataloader,model,loss_fn,optimizer,device):
    size=len(dataloader.dataset)
    
    # устанавливаем модель в режим обучения
    # хотя в данном случае это необязательно, но в целом может быть важно для пакетной нормализации и отсева слоев
    model.train()
    for batch,(X,y) in enumerate(dataloader):

        # перемещаем тензоры на устройство
        X = X.to(device)
        y = y.to(device)

        # вычисляем предсказания (Forward pass)
        pred = model(X)
        # вычисляем ошибку loss
        loss = loss_fn(pred,y)

        # обратное распространение ошибки (Backpropagation)
        loss.backward()      # считаем новые градиенты
        optimizer.step()     # обновляем веса
        optimizer.zero_grad()   # сбрасываем градиенты с прошлого шага

        '''Каждые 100 пакетов строки печатают текущую ошибку и сколько картинок обработано из 60 000. 
        По этому выводу видно, что обучение идёт: loss от строки к строке (и от эпохи к эпохе) 
        должен постепенно уменьшаться.'''
        if batch % 100 == 0:
            current = batch * batch_size + len(X)
            print(f"loss: {loss.item():>7f}  [{current:>5d}/{size:>5d}]")

def test_loop(dataloader,model,loss_fn,device):
    # устанавливаем модель в режим оценки
    # хотя в данном случае это необязательно, но в целом может быть важно для пакетной нормализации и отсева слоев
    model.eval()
    size=len(dataloader.dataset)
    num_batches=len(dataloader)
    test_loss,correct = 0, 0

    # torch.no_grad() отключает вычисление градиентов для экономии памяти
    # так как при тесте мы не обучаем модель
    with torch.no_grad():
        for X,y in dataloader:
            # перемещаем тензоры на устройство
            X = X.to(device)
            y = y.to(device)

            pred = model(X)
            test_loss += loss_fn(pred,y).item()
            # считаем количество верных ответов
            correct += (pred.argmax(1)==y).type(torch.float).sum().item()

    test_loss /= num_batches
    correct /= size
    print(f"Test error: \n Accuracy: {(100*correct):>0.1f}%, Avg Loss: {test_loss:>8f} \n")

# обучаем устройство для обучения модели
device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
print(device)
model = NeuralNetwork().to(device)     # устанавливаем модель и перемещаем ее на устройство

# устанавливаем функцию потерь
# CrossEntropyLoss отлично подходить для классификации
loss_fn = nn.CrossEntropyLoss()

# устанавливаем оптимизатор SGD(стахостический нрадиентный спуск)
# он обновляем веса модели, основываясь на данных
optimizer = torch.optim.SGD(model.parameters(),lr=learning_rate) 

for t in range(epochs):
    print(f"Эпоха {t+1}\n----------------------------")
    train_loop(train_dataloader,model,loss_fn,optimizer,device)
    test_loop(test_dataloader,model,loss_fn,device)
print("Завершено!")