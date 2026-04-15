import torch
import torch.nn as nn
import torch.optim as optim
import os
import gzip
import numpy as np
import matplotlib.pyplot as plt

# ======================
# 你的路径（完全正确）
# ======================
data_path = r"D:\DeepLearning\dataset\MNIST\raw"

# ======================
# 直接手动加载本地文件
# ======================
def load_mnist(path, kind='train'):
    labels_path = os.path.join(path, f'{kind}-labels-idx1-ubyte.gz')
    images_path = os.path.join(path, f'{kind}-images-idx3-ubyte.gz')

    with gzip.open(labels_path, 'rb') as lbpath:
        labels = np.frombuffer(lbpath.read(), dtype=np.uint8, offset=8)

    with gzip.open(images_path, 'rb') as imgpath:
        images = np.frombuffer(imgpath.read(), dtype=np.uint8, offset=16).reshape(len(labels), 28, 28)

    return images, labels

# 加载！
train_images, train_labels = load_mnist(data_path, 'train')
test_images, test_labels = load_mnist(data_path, 't10k')

# 转成 PyTorch 张量
train_images = torch.tensor(train_images, dtype=torch.float32) / 255.0
train_labels = torch.tensor(train_labels, dtype=torch.long)

# 构建数据集
dataset = torch.utils.data.TensorDataset(train_images, train_labels)
train_loader = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=True)

# ======================
# 模型 & 训练
# ======================
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(28*28, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = x.view(-1, 28*28)
        x = torch.relu(self.fc1(x))
        return self.fc2(x)

model = Net()
loss_fn = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)

print("开始训练...")
for epoch in range(1):
    for i, (x, y) in enumerate(train_loader):
        pred = model(x)
        loss = loss_fn(pred, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if i % 100 == 0:
            print(f"批次 {i:3d} | 损失 {loss.item():.4f}")

print("🎉 成功！MNIST 训练完成！")
plt.figure(figsize=(6,6))
index = 66  # 改数字可以看不同图片
plt.imshow(train_images[index], cmap="gray")
plt.title(f"标签：{train_labels[index]}")
plt.axis("off")
plt.show()