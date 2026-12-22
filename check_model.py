import torch

from models.cnn import CNN


# 1. 创建模型
model = CNN(num_classes=10)

# 2. 创建随机图片
images = torch.randn(64, 3, 32, 32)

# 3. 前向传播
output = model(images)

# 4. 打印输出
print("输入形状:", images.shape)
print("输出形状:", output.shape)

# 5. 检查预测结果
predictions = torch.argmax(output, dim=1)

print("预测结果:", predictions)

# 6. 统计参数数量
total_params = sum(
    p.numel() for p in model.parameters()
)

print("模型参数数量:", total_params)