import matplotlib.pyplot as plt
import numpy as np

# ======================
# 1. 画一张手写数字图
# ======================
plt.figure(figsize=(8, 4))

# 画第 66 张图（你可以随便改数字 0~59999）
index = 66
plt.subplot(1, 2, 1)
plt.imshow(train_images[index], cmap="gray")
plt.title(f"标签：{train_labels[index]}")
plt.axis("off")

# ======================
# 2. 画训练损失下降曲线
# ======================
plt.subplot(1, 2, 2)
loss_history = [2.2783, 2.1005, 1.7956, 1.4702, 1.0659, 1.0679, 0.8157, 0.6387, 0.6481, 0.4724]
plt.plot(loss_history, "r-o", label="训练损失")
plt.xlabel("批次 (x100)")
plt.ylabel("损失值")
plt.title("损失下降曲线")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()