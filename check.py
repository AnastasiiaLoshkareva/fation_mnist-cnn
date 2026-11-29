import torch, torchvision, pandas, matplotlib, sklearn
from PIL import Image

print("torch: ", torch.__version__)
print("torchvision: ", torchvision.__version__)
print("GPU доступен: ", torch.cuda.is_available())

x = torch.rand(2,3)
print(x @ x.T) # простая операция, чтобы убедиться, что тензоры считаются