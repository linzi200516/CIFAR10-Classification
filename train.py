
import os
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from models.cnn import CNN
from dataset import train_loader


# =====================================
# 1. 设备配置
# =====================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("当前设备:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# =====================================
# 2. 创建模型
# =====================================

model = CNN(num_classes=10).to(device)

print("\n模型创建成功！")


# =====================================
# 3. 定义损失函数
# =====================================

criterion = nn.CrossEntropyLoss()


# =====================================
# 4. 定义优化器
# =====================================

optimizer = optim.SGD(
    model.parameters(),
    lr=0.01,
    momentum=0.9,
    weight_decay=5e-4
)


# =====================================
# 5. 训练参数
# =====================================

num_epochs = 10

train_losses = []
train_accuracies = []

start_epoch = 0

checkpoint_path = "checkpoints/latest_checkpoint.pth"

if os.path.exists(checkpoint_path):

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    start_epoch = checkpoint["epoch"]

    print(f"恢复训练，将从第 {start_epoch + 1} 轮开始")
# =====================================
# 6. 训练循环
# =====================================

for epoch in range(start_epoch, num_epochs):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(train_loader):

        # 数据放入 GPU
        images = images.to(device)
        labels = labels.to(device)

        # 清空梯度
        optimizer.zero_grad()

        # 前向传播
        outputs = model(images)

        # 计算损失
        loss = criterion(outputs, labels)

        # 反向传播
        loss.backward()

        # 更新参数
        optimizer.step()

        # 累积损失
        running_loss += loss.item() * images.size(0)

        # 计算预测正确数量
        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)

        correct += (predicted == labels).sum().item()

        # 每100个Batch打印一次
        if (batch_idx + 1) % 100 == 0:

            print(
                f"Epoch [{epoch+1}/{num_epochs}] "
                f"Batch [{batch_idx+1}/{len(train_loader)}] "
                f"Loss: {loss.item():.4f}"
            )

    # 当前Epoch的平均损失
    epoch_loss = running_loss / total

    # 当前Epoch的准确率
    epoch_accuracy = 100 * correct / total

    train_losses.append(epoch_loss)
    train_accuracies.append(epoch_accuracy)

    print(
        f"\nEpoch [{epoch+1}/{num_epochs}] "
        f"平均Loss: {epoch_loss:.4f} "
        f"训练准确率: {epoch_accuracy:.2f}%\n"
    )

    checkpoint = {
    "epoch": epoch + 1,
    "model_state_dict": model.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
    "loss": epoch_loss
    }

    torch.save(
    checkpoint,
    "checkpoints/latest_checkpoint.pth"
    )


# =====================================
# 7. 保存模型
# =====================================

os.makedirs("checkpoints", exist_ok=True)

torch.save(
    model.state_dict(),
    "checkpoints/cnn_stage4.pth"
)

print("模型保存成功！")


# =====================================
# 8. 绘制训练曲线
# =====================================

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(range(1, num_epochs+1), train_losses, marker="o")
plt.title("Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid()

plt.subplot(1, 2, 2)
plt.plot(range(1, num_epochs+1), train_accuracies, marker="o")
plt.title("Training Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.grid()

plt.tight_layout()

plt.savefig("training_curve.png")

plt.show()

print("训练完成！")
