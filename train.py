import os
import matplotlib.pyplot as plt

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets
from torchvision.transforms import ToTensor

import time    # т.к. CNN обучается медленнее, чем MLP зафиксируем время

torch.manual_seed(42)   # фиксируем случайность, чтобы результаты повторялись

# Гиперпараметры
learning_rate = 1e-3                   # скорость обучения
batch_size = 64                        # размер пакета
epochs = 20                            # количество эпох 5/20
optimizer_name = "Adam"                # "SGD" или "Adam"
patience = 5                           # сколько эпох ждать улучшения val loss
model_name = "mlp"                     # "mlp" или "cnn"
model_path = f"best_{model_name}.pth"  # у каждой модели свой файл весов


# Данные
full_train_data = datasets.FashionMNIST(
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

# делим 60 000 обучающих картинок на train и validation
train_data,val_data = random_split(
    full_train_data,
    [50000, 10000],
    generator=torch.Generator().manual_seed(42)       # разбиение тоже воспроизводимое
    )

train_dataloader = DataLoader(train_data,batch_size=batch_size, shuffle=True)
val_dataloader = DataLoader(val_data,batch_size=batch_size)
test_dataloader = DataLoader(test_data,batch_size=batch_size)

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
    def __init__(self):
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
        # Классификатор: маленький MLP
        self.classifier = nn.Sequential(
            nn.Flatten(),                          # 3136
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10)                    #          → 10 классов
        )

    def forward(self,x):
        x = self.features(x)
        return self.classifier(x)


# Обучение модели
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

# Используется и для validation и для test
def evaluate(dataloader,model,loss_fn,device,name):
    # устанавливаем модель в режим оценки
    # хотя в данном случае это необязательно, но в целом может быть важно для пакетной нормализации и отсева слоев
    model.eval()
    size=len(dataloader.dataset)
    num_batches=len(dataloader)
    total_loss,correct = 0, 0

    # torch.no_grad() отключает вычисление градиентов для экономии памяти
    # так как при тесте мы не обучаем модель
    with torch.no_grad():
        for X,y in dataloader:
            # перемещаем тензоры на устройство
            X = X.to(device)
            y = y.to(device)

            pred = model(X)
            total_loss += loss_fn(pred,y).item()
            # считаем количество верных ответов
            correct += (pred.argmax(1)==y).type(torch.float).sum().item()

    total_loss /= num_batches
    correct /= size
    print(f"{name}: \n Accuracy: {(100*correct):>0.1f}%, Avg Loss: {total_loss:>8f} \n")

    return total_loss,correct     # возвращает loss и точность

# Подготовка
# обучаем устройство для обучения модели
device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
print(device)

# выбираем модель MLP или CNN
if model_name == "cnn":
    model = CNN().to(device)               # cnn устанавливаем модель и перемещаем ее на устройство
else:
    model = NeuralNetwork().to(device)     # mlp устанавливаем модель и перемещаем ее на устройство

'''Строка n_params считает все обучаемые числа модели: model.parameters() перебирает все тензоры весов, 
а .numel() возвращает количество чисел в тензоре.
model.parameters(): все тензоры весов модели
Каждый обучаемый слой хранит свои веса в тензорах. 
У Conv2d и Linear их по два: матрица весов (weight) и сдвиг (bias). 
model.parameters() перебирает их все по очереди.'''
n_params = sum(p.numel() for p in model.parameters())



#  :, в f-строке разделяет тысячи запятыми, чтобы большое число легко читалось
print(f"Модель: {model_name.upper()}, параметров: {n_params:,}")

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


# Цикл обучения с ранней остановкой
history = {"train_loss":[],"val_loss":[],"val_acc":[]}
best_val_loss = float("inf")       # начальное значение задаем бесконечность - так любая первая эпоха будет лучше
best_epoch = 0
epochs_without_improvement = 0

start = time.time()
for t in range(epochs):
    print(f"Эпоха {t+1}\n----------------------------")
    train_loss = train_loop(train_dataloader,model,loss_fn,optimizer,device)
    val_loss,val_acc = evaluate(val_dataloader,model,loss_fn,device, "Validation")

    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)
    history["val_acc"].append(val_acc)

    # Сохраняем веса, если val_loss улучшился
    # После каждой эпохи сравниваем val loss с лучшим. Если стало лучше, сохраняем state_dict в файл
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_epoch = t + 1
        epochs_without_improvement = 0
        
        '''model.state_dict() — словарь со всеми весами модели: ключ — имя слоя, значение — тензор весов. 
        Например, 'linear_relu_stack.0.weight' → матрица 512×784'''
        torch.save(model.state_dict(), model_path)
        print("  -> val loss улучшился, веса сохранены")
    else:
        epochs_without_improvement += 1
        print(f"  -> без улучшения {epochs_without_improvement} эп. подряд")
        # Если val loss не улучшался 5 эпох подряд, дальше учить бессмысленно, переобучение уже идёт. break прерывает цикл.
        if epochs_without_improvement >= patience:
            print(f"\nРанняя остановка: val loss не улучшался {patience} эпох подряд")
            break


# Итоговая проверка на тесте только 1 раз
# Сначала загружаем сохранённые веса лучшей эпохи (а не последней, уже переобученной)
model.load_state_dict(torch.load(model_path, weights_only=True))   # берем лучшие веса
print(f"Лучшая эпоха по val loss: {best_epoch} (val loss {best_val_loss:.4f})")

# выводим время обучения модели
print(f"Время обучения: {time.time() - start:.0f} с")
# один раз считаем точность на тесте
test_loss,test_acc = evaluate(test_dataloader,model,loss_fn,device,"TEST")


#------График-------
# при ранней остановке эпох будет меньше 20, поэтому ось X строим по фактическому числу эпох
epochs_range = range(1, len(history["train_loss"]) + 1)   # ← обучение могло остановиться раньше
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

ax1.plot(epochs_range, history["train_loss"], marker="o", label="train")
ax1.plot(epochs_range, history["val_loss"], marker="o", label="validation")
ax1.axvline(best_epoch, color="gray", linestyle="--", label=f"лучшая эпоха ({best_epoch})")
ax1.set_title("Loss")
ax1.set_xlabel("Эпоха")
ax1.set_xticks(epochs_range)
ax1.legend()

ax2.plot(epochs_range, [100 * a for a in history["val_acc"]], marker="o", color="green")
# axvline рисует вертикальную пунктирную линию на лучшей эпохе, чтобы на графике было видно, какие веса сохранены
ax2.axvline(best_epoch, color="gray", linestyle="--")
ax2.set_title("Точность на validation, %")
ax2.set_xlabel("Эпоха")
ax2.set_xticks(epochs_range)

fig.suptitle(f"{model_name.upper()}, {optimizer_name}, lr={learning_rate} | test acc = {100 * test_acc:.1f}%")
plt.tight_layout()
os.makedirs("results", exist_ok=True)
plt.savefig(f"results/{model_name}_{optimizer_name.lower()}_lr{learning_rate}_val.png", dpi=120)
plt.show()