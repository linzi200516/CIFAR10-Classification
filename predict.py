import torch

from models.cnn import CNN
from dataset import test_dataset, classes


# 1. 选择设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# 2. 创建模型
model = CNN(num_classes=10).to(device)


# 3. 加载权重
state_dict = torch.load(
    "checkpoints/cnn_stage4.pth",
    map_location=device,
    weights_only=True
)

model.load_state_dict(state_dict)
model.eval()


# 4. 从测试集中取一张图片
image, label = test_dataset[0]

# 增加 batch 维度
image = image.unsqueeze(0)

# 放到对应设备
image = image.to(device)


# 5. 模型预测
with torch.no_grad():
    output = model(image)

    probabilities = torch.softmax(output, dim=1)

    predicted_class = torch.argmax(probabilities, dim=1).item()


# 6. 输出结果
print("模型预测:", classes[predicted_class])
print("真实类别:", classes[label])

print("预测概率:", probabilities[0][predicted_class].item())