import os
import torch
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import ToTensor
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

from model import CNN

classes = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]

# Загружаем обученную модель
device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
model = CNN().to(device)                 # каркас
model.load_state_dict(torch.load("best_cnn.pth",weights_only=True,map_location=device))    # веса

# переводим модель в режим evaluation
model.eval()                 # режим оценки


# Тестовые данные
test_data = datasets.FashionMNIST(root="data", train=False, download=True, transform=ToTensor())
test_dataloader = DataLoader(test_data,batch_size=256)

# Собираем предсказания
all_preds,all_labels = [],[]
with torch.no_grad():
    for X,y in test_dataloader:
        X = X.to(device)
        pred = model(X).argmax(1)           # для каждой картинки (logits) берём номер класса с наибольшей оценкой
        all_preds.append(pred.cpu())        # sklearn работает только с данными на процессоре
        all_labels.append(y)

    all_preds = torch.cat(all_preds)        # склеиваем пакеты в один тензор из 10 000 ответов
    all_labels = torch.cat(all_labels)

    acc = (all_preds == all_labels).float().mean().item()
    print(f"Точность на тесте: {100 * acc:.1f}%")   # должно быть 92.0%


    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    disp = ConfusionMatrixDisplay(cm, display_labels=classes)

    fig, ax = plt.subplots(figsize=(9,8))
    disp.plot(ax=ax, cmap="Blues", xticks_rotation=45, colorbar=False)
    ax.set_title("CNN: confusion matrix (test)")
    plt.tight_layout()
    os.makedirs("results", exist_ok=True)
    plt.savefig("results/cnn_confusion_matrix.png", dpi=120)
    plt.show()

    print("\nТочность по классам:")
    per_class = cm.diagonal() / cm.sum(axis=1)       # верные / все картинки этого класса
    for name, a in sorted(zip(classes, per_class), key=lambda t: t[1]):
        print(f"  {name:<12} {100 * a:5.1f}%")