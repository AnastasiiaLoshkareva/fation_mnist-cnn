import os
import matplotlib.pyplot as plt

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import ToTensor

torch.manual_seed(42)   # фиксируем случайность, чтобы результаты повторялись

learning_rate = 1e-3      # скорость обучения
batch_size = 64           # размер пакета
epochs = 20                # количество эпох 5/20
optimizer_name = "Adam"   # "SGD" или "Adam"

train_data = datasets.FashionMNIST(
    root="data",
    train=True,
    download=True,
    transform=ToTensor())
learning_rate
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
    total_loss = 0 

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

        total_loss += loss.item()

        '''Каждые 100 пакетов строки печатают текущую ошибку и сколько картинок обработано из 60 000. 
        По этому выводу видно, что обучение идёт: loss от строки к строке (и от эпохи к эпохе) 
        должен постепенно уменьшаться.'''
        if batch % 100 == 0:
            current = batch * batch_size + len(X)
            print(f"loss: {loss.item():>7f}  [{current:>5d}/{size:>5d}]")

    return total_loss/len(dataloader)  # train_loop возвращает средний loss за эпоху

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

    return test_loss,correct     # test_loop возвращает loss и точность

# обучаем устройство для обучения модели
device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
print(device)
model = NeuralNetwork().to(device)     # устанавливаем модель и перемещаем ее на устройство

# устанавливаем функцию потерь
# CrossEntropyLoss отлично подходить для классификации
loss_fn = nn.CrossEntropyLoss()

# устанавливаем оптимизатор 
# SGD(стахостический градиентный спуск) - он обновляет веса модели, основываясь на данных
# Или  Adam,  
# в отличие от SGD, подстраивает размер шага отдельно для каждого веса, 
# поэтому для него стандартный стартовый lr равен 1e-3.
if optimizer_name == "SGD":
    optimizer = torch.optim.SGD(model.parameters(),lr=learning_rate) 
else:
    optimizer = torch.optim.Adam(model.parameters(),lr=learning_rate)  # для Adam


history = {"train_loss":[],"test_loss":[],"test_acc":[]}

for t in range(epochs):
    print(f"Эпоха {t+1}\n----------------------------")
    train_loss = train_loop(train_dataloader,model,loss_fn,optimizer,device)
    test_loss,test_acc = test_loop(test_dataloader,model,loss_fn,device)

    history["train_loss"].append(train_loss)
    history["test_loss"].append(test_loss)
    history["test_acc"].append(test_acc)
print("Завершено!")

best_acc = max(history["test_acc"])
best_epoch = history["test_acc"].index(best_acc)+1

best_loss = min(history["test_loss"])
best_loss_epoch = history["test_loss"].index(best_loss)+1

print(f"Лучшая точность Accuracy: {100 * best_acc:.1f}% на эпохе {best_epoch}")
print(f"Минимальный test loss: {best_loss:.4f} на эпохе {best_loss_epoch}")


#------График-------
epochs_range = range(1,epochs+1)
fig,(ax1,ax2) = plt.subplots(1,2,figsize=(11,4))

ax1.plot(epochs_range, history["train_loss"],marker="o",label="train")
ax1.plot(epochs_range,history["test_loss"],marker="o",label="test")
ax1.set_title("Loss")
ax1.set_xlabel("Эпоха")
ax1.set_xticks(epochs_range)
ax1.legend()

ax2.plot(epochs_range,[100 * a for a in history["test_acc"]],marker="o",color="green")
ax2.set_title("Точность на тесте, %")
ax2.set_xlabel("Эпоха")
ax2.set_xticks(epochs_range)

plt.suptitle(f"MLP, {optimizer_name}, lr={learning_rate}, ep={epochs}")

plt.tight_layout()
os.makedirs("results",exist_ok=True)             # создаём папку, если её нет
plt.savefig(f"results/mpl_{optimizer_name.lower()}_lr{learning_rate}_ep{epochs}.png",dpi=120)  # сохраняем картинку для README
plt.show()