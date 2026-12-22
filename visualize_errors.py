import torch
import matplotlib.pyplot as plt

from models.cnn import CNN
from dataset import test_dataset, classes


# 1. 选择设备
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# 2. 创建模型
model = CNN(num_classes=10).to(device)


# 3. 加载模型
state_dict = torch.load(
    "checkpoints/cnn_stage4.pth",
    map_location=device,
    weights_only=True
)

model.load_state_dict(state_dict)
model.eval()


# 4. CIFAR-10 的标准化参数
mean = torch.tensor(
    [0.4914, 0.4822, 0.4465]
).view(3, 1, 1)

std = torch.tensor(
    [0.2470, 0.2435, 0.2616]
).view(3, 1, 1)


# 5. 收集预测错误的图片
wrong_images = []

with torch.no_grad():

    for index in range(len(test_dataset)):

        image, label = test_dataset[index]

        # 增加 batch 维度
        input_image = image.unsqueeze(0).to(device)

        # 模型预测
        output = model(input_image)

        probabilities = torch.softmax(output, dim=1)

        confidence, predicted = torch.max(
            probabilities,
            dim=1
        )

        predicted = predicted.item()
        confidence = confidence.item()

        # 如果预测错误
        if predicted != label:

            wrong_images.append(
                (
                    image,
                    label,
                    predicted,
                    confidence
                )
            )

        # 收集够 16 张就停止
        if len(wrong_images) >= 16:
            break


# 6. 可视化错误图片
plt.figure(figsize=(12, 10))

for i, (image, label, predicted, confidence) in enumerate(
    wrong_images
):

    # 反标准化
    image = image * std + mean

    # 限制像素范围
    image = image.clamp(0, 1)

    # 转换成 Matplotlib 需要的格式
    image = image.permute(1, 2, 0).numpy()

    plt.subplot(4, 4, i + 1)

    plt.imshow(image)

    plt.title(
        f"True: {classes[label]}\n"
        f"Pred: {classes[predicted]}\n"
        f"Conf: {confidence:.2f}",
        fontsize=9
    )

    plt.axis("off")


plt.tight_layout()

plt.savefig(
    "wrong_predictions.png",
    dpi=300
)

plt.show()

print("错误图片数量:", len(wrong_images))
print("图片已保存为 wrong_predictions.png")