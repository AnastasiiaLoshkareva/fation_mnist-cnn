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

# ---------- Визуализация ошибок ----------
wrong_idx = (all_preds != all_labels).nonzero().flatten()    # номера картинок с ошибками
print(f"\nВсего ошибок: {len(wrong_idx)} из {len(all_labels)}")


def show_errors(indices, title, filename, n=16):
    """Показывает сетку 4×4 из случайных картинок с ошибками."""
    torch.manual_seed(0)                                       # одинаковый выбор при каждом запуске
    chosen = indices[torch.randperm(len(indices))[:n]]        # n случайных номеров из списка

    fig = plt.figure(figsize=(10, 10))
    for i, idx in enumerate(chosen.tolist()):
        img, label = test_data[idx]                            # картинка (1, 28, 28) и правильный ответ

        with torch.no_grad():
            logits = model(img.unsqueeze(0).to(device))        # (1, 28, 28) → пакет (1, 1, 28, 28)
            probs = torch.softmax(logits, dim=1)[0]            # логиты → вероятности 10 классов
        pred = probs.argmax().item()

        ax = fig.add_subplot(4, 4, i + 1)
        ax.imshow(img.squeeze(), cmap="gray")                  # (1, 28, 28) → (28, 28) для matplotlib
        ax.set_title(
            f"Пред: {classes[pred]} ({100 * probs[pred]:.0f}%)\nИстина: {classes[label]}",
            color="red", fontsize=9,
        )
        ax.axis("off")

    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(f"results/{filename}", dpi=120)
    plt.show()


# 1. Случайные ошибки по всем классам
show_errors(wrong_idx, "CNN: случайные ошибки на тесте", "cnn_errors_random.png")

# 2. Только рубашки, принятые за футболки
shirt = classes.index("Shirt")
tshirt = classes.index("T-shirt/top")
shirt_as_tshirt = ((all_labels == shirt) & (all_preds == tshirt)).nonzero().flatten()
show_errors(shirt_as_tshirt, "Рубашки, принятые за футболки", "cnn_errors_shirt_as_tshirt.png")