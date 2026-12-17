# FashionMNIST: from MLP to CNN

**English** | [Русский](README.ru.md)

Clothing image classification on the **FashionMNIST** dataset with PyTorch. The project goes from a basic fully connected network taken from a tutorial to a convolutional neural network, and shows how each change affects quality: learning rate tuning, optimizer choice, fighting overfitting, switching to a CNN, and analyzing the model's errors.

## Final results

| Model | Parameters | Test accuracy |
|---|---|---|
| MLP, tutorial baseline (SGD, lr=1e-3, 5 epochs) | 669,706 | 64.1% |
| MLP, Adam + validation + early stopping | 669,706 | 88.9% |
| CNN (2 convolutional blocks) | 421,642 | 92.0% |
| **CNN + Dropout 0.5** | **421,642** | **92.3%** |

**Key takeaway:** with 1.6× fewer parameters, the CNN makes about 28% fewer errors than the best MLP.

![CNN + Dropout: training curves](results/cnn_do0.5_adam_lr0.001_val.png)

## Data

[FashionMNIST](https://github.com/zalandoresearch/fashion-mnist): 70,000 grayscale 28×28 images in 10 classes of clothing and footwear (T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot).

Split:

| Subset | Size | Purpose |
|---|---|---|
| train | 50,000 | training |
| validation | 10,000 | choosing the best epoch and hyperparameters, early stopping |
| test | 10,000 | final evaluation, run once on the best weights |

## Project structure

```
fashion-mnist-cnn/
├── model.py           # architectures: MLP (NeuralNetwork) and CNN
├── train.py           # training: validation, early stopping, best checkpoint, plots
├── evaluate.py        # analysis of the trained model: confusion matrix, per-class accuracy, errors
├── check.py           # environment check
├── requirements.txt
└── results/           # plots and figures
```

## How to run

```bash
git clone https://github.com/<username>/fashion-mnist-cnn.git
cd fashion-mnist-cnn

python -m venv .venv
source .venv/Scripts/activate        # Windows (Git Bash); on Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt

python train.py       # training; model and hyperparameters are set at the top of the file
python evaluate.py    # error analysis of the trained CNN
```

Main settings at the top of `train.py`:

```python
model_name = "cnn"     # "mlp" or "cnn"
dropout = 0.5          # 0 means no Dropout
learning_rate = 1e-3
optimizer_name = "Adam"
epochs = 30            # upper limit; early stopping may finish earlier
patience = 5
```

The dataset is downloaded automatically on the first run. All experiments are reproducible thanks to `torch.manual_seed(42)` and a fixed data split.

## Experiments

### Stage 1. MLP: learning rate and optimizer

Architecture: `784 → 512 → 512 → 10` (ReLU), 5 epochs. One parameter is changed at a time.

| Optimizer | lr | Test accuracy |
|---|---|---|
| SGD | 1e-3 | 64.1% |
| SGD | 1e-2 | ≈ 81% |
| SGD | 1e-1 | ≈ 85.5% |
| Adam | 1e-3 | 86.8% |

- With SGD and a small lr the model is **underfitted**: the loss keeps decreasing steadily without reaching a plateau, because the update steps are too small.
- **Adam** with the same lr=1e-3 reached 84.2% after the first epoch, versus 50.9% for SGD. Adam adapts the step size for each weight individually based on the history of its gradients, which makes it much less sensitive to the choice of lr.

### Stage 2. Number of epochs and overfitting

MLP with Adam for 20 epochs:

![MLP: overfitting](results/mlp_adam_lr0.001_ep20.png)

- Train loss keeps decreasing throughout training (0.49 → 0.13), while test loss **rises** after epochs 6–11 (0.36 → 0.47). This is classic overfitting.
- Meanwhile, accuracy stays on a plateau around 88%. The metrics diverge because loss also accounts for the model's **confidence**: an overfitted model becomes overconfident in its mistakes, so the loss starts growing before accuracy drops.

### Stage 3. Proper evaluation: validation and early stopping

In stages 1–2 the model was evaluated on the test set, and the best epoch was chosen on it as well. This gives an optimistic estimate, since we effectively tune to the test set. From here on, a **train / validation / test** scheme is used:

- the training data is split into 50,000 / 10,000 (`random_split` with a fixed seed);
- **val loss** is computed after each epoch; when it improves, the weights are saved (`state_dict`);
- **early stopping**: training stops if val loss has not improved for 5 epochs in a row;
- the test set is evaluated **once**, on the weights of the best epoch.

Final MLP result under this scheme: **88.9%** on test (best epoch 10, val 89.4%).

### Stage 4. CNN

```
Input 1×28×28
→ Conv 3×3 (32) + ReLU → MaxPool 2×2   →  32×14×14
→ Conv 3×3 (64) + ReLU → MaxPool 2×2   →  64×7×7
→ Flatten → Linear(3136, 128) + ReLU → Linear(128, 10)
```

![CNN: training curves](results/cnn_adam_lr0.001_val.png)

| | MLP | CNN |
|---|---|---|
| Parameters | 669,706 | **421,642** |
| Best epoch | 10 | **8** |
| Training time (CPU) | **199 s** (≈13 s/epoch) | 491 s (≈38 s/epoch) |
| Test accuracy | 88.9% | **92.0%** |
| Error rate | 11.1% | **8.0%** |

- After `Flatten`, an MLP loses information about which pixels are neighbors. Convolutions use small filters with shared weights that slide across the image, so the model captures local structure and is robust to small shifts of the object.
- **Fewer parameters, yet slower training.** The number of parameters and the amount of computation are different things: each convolution weight is applied at every position of the image. Per image, the CNN performs roughly 6× more multiplications than the MLP. Shared weights save memory, not computation.
- The CNN overfits faster: after epoch 8, val loss rises from 0.214 to 0.253.

### Stage 5. Dropout

`nn.Dropout(0.5)` before the classifier: on the input of the `Linear(3136, 128)` layer, which holds about 95% of all model parameters.

![CNN + Dropout](results/cnn_do0.5_adam_lr0.001_val.png)

| | CNN | CNN + Dropout |
|---|---|---|
| Best epoch | 8 | 19 |
| Best val loss | 0.214 | **0.199** |
| Val loss at the end of training | 0.253, rising | 0.218, nearly flat |
| Test accuracy | 92.0% | **92.3%** |
| Time | 491 s | 769 s |

- Dropout clearly **reduced overfitting**: val loss no longer rises after reaching its minimum.
- Train loss became higher, and during the first epochs it is even higher than validation loss. This is expected: during training some neurons are switched off, while during evaluation (`model.eval()`) all of them are active.
- The accuracy gain of **+0.3 pp** is within the variance of a single run (about 30 images out of 10,000). To claim a real improvement, results should be averaged over several runs with different seeds.

## CNN error analysis

The analysis was done for the CNN without Dropout (`best_cnn.pth`, 92.0%) using `evaluate.py`.

![Confusion matrix](results/cnn_confusion_matrix.png)

### Per-class accuracy

| Class | Accuracy | | Class | Accuracy |
|---|---|---|---|---|
| Trouser | 98.6% | | Ankle boot | 96.0% |
| Sandal | 98.3% | | Dress | 95.2% |
| Bag | 98.3% | | Coat | 90.1% |
| Sneaker | 98.2% | | T-shirt/top | 87.9% |
| | | | Pullover | 87.0% |
| | | | **Shirt** | **70.9%** |

### Most frequent errors

| True class | Predicted as | Count |
|---|---|---|
| Shirt | T-shirt/top | 103 |
| Shirt | Coat | 84 |
| T-shirt/top | Shirt | 78 |
| Pullover | Coat | 67 |
| Shirt | Pullover | 54 |

### Findings

- **Almost all errors happen within the upper-body clothing group** (T-shirt, pullover, coat, shirt). At 28×28 resolution these classes differ by details only a few pixels in size: buttons, collars, fabric texture.
- **Shirt is the hardest class**: it accounts for more than a third of all the model's errors.
- **Footwear is only confused with other footwear**, and trousers and bags are recognized almost perfectly. The model has reliably learned the broad groups and makes mistakes on details within a group.

![Shirts predicted as T-shirts](results/cnn_errors_shirt_as_tshirt.png)

- Shirts predicted as T-shirts are almost always **short-sleeved with no visible buttons**. The model is often confident in these mistakes (80–94%): it seems to have learned a simplified rule "short sleeves → T-shirt".
- Some errors appear to be caused by **labeling mistakes**: the test set contains "bags" that look like a tank top or a sweatshirt.

![Random errors](results/cnn_errors_random.png)

- On many misclassified examples the model is **uncertain** (40–60% confidence), and these images are ambiguous for a human too.

## Limitations

- Each configuration was trained **once** (single seed), so differences of a few tenths of a percent are not statistically reliable.
- In stages 1–2 the best epoch was chosen on the test set. The final results (stages 3–5) were obtained with a proper train / validation / test scheme.
- Training was done on CPU, so the architectures and the number of experiments were kept small.

## Possible improvements

- **BatchNorm** after convolutional layers for faster and more stable training.
- **Data augmentation** (shifts, flips) against overfitting.
- **Global Average Pooling** instead of `Flatten + Linear(3136, 128)`: hundreds of times fewer parameters in the classifier.
- Several runs with different seeds and averaged results.
- Tuning the number of filters (16/32, 32/64, 64/128).

## Tech stack

Python 3.13, PyTorch, torchvision, scikit-learn, matplotlib.
