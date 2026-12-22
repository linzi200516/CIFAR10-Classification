import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np

from sklearn.metrics import confusion_matrix
from models.cnn import CNN
from dataset import test_loader, classes

from sklearn.metrics import classification_report


# 1. 选择设备
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("当前设备:", device)


# 2. 创建模型
model = CNN(num_classes=10).to(device)


# 3. 加载模型权重
state_dict = torch.load(
    "checkpoints/cnn_stage4.pth",
    map_location=device,
    weights_only=True
)

model.load_state_dict(state_dict)

model.eval()


# 4. 定义损失函数
criterion = nn.CrossEntropyLoss()

total_loss = 0.0
correct = 0
total = 0

all_labels = []
all_predictions = []


# 5. 测试模型
with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        loss = criterion(outputs, labels)

        total_loss += loss.item() * images.size(0)

        _, predicted = torch.max(outputs, dim=1)

        total += labels.size(0)

        correct += (predicted == labels).sum().item()

        # 保存真实标签和预测标签
        all_labels.extend(labels.cpu().numpy())
        all_predictions.extend(predicted.cpu().numpy())


# 6. 计算整体指标
average_loss = total_loss / total
accuracy = 100 * correct / total

print("\n========== 整体评估结果 ==========")
print(f"Test Loss: {average_loss:.4f}")
print(f"Test Accuracy: {accuracy:.2f}%")
print(f"正确预测数量: {correct}/{total}")


# 7. 计算各类别指标
print("\n========== 分类报告 ==========")

report = classification_report(
    all_labels,
    all_predictions,
    target_names=classes,
    digits=4
)

print(report)

# 8. 计算混淆矩阵
cm = confusion_matrix(
    all_labels,
    all_predictions
)

# 9. 绘制混淆矩阵
plt.figure(figsize=(10, 8))

plt.imshow(cm, interpolation="nearest", cmap="Blues")

plt.title("Confusion Matrix")
plt.colorbar()

tick_marks = np.arange(len(classes))

plt.xticks(
    tick_marks,
    classes,
    rotation=45
)

plt.yticks(
    tick_marks,
    classes
)

plt.xlabel("Predicted Label")
plt.ylabel("True Label")

# 在每个格子中显示数量
for i in range(len(classes)):
    for j in range(len(classes)):
        plt.text(
            j,
            i,
            str(cm[i, j]),
            ha="center",
            va="center"
        )

plt.tight_layout()

plt.savefig(
    "confusion_matrix.png",
    dpi=300
)

plt.show()