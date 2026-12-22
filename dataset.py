
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader


# 1. 类别名称
classes = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
)


# 2. CIFAR-10 数据集统计值
mean = (0.4914, 0.4822, 0.4465)
std = (0.2470, 0.2435, 0.2616)


# 3. 训练集预处理
train_transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ToTensor(),
    transforms.Normalize(mean, std)
])


# 4. 测试集预处理
test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean, std)
])


# 5. 加载训练集
train_dataset = datasets.CIFAR10(
    root="./data",
    train=True,
    download=True,
    transform=train_transform
)


# 6. 加载测试集
test_dataset = datasets.CIFAR10(
    root="./data",
    train=False,
    download=True,
    transform=test_transform
)


# 7. 创建 DataLoader
train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=64,
    shuffle=False,
    num_workers=0
)


# 8. 测试数据加载
if __name__ == "__main__":

    print("训练集大小:", len(train_dataset))
    print("测试集大小:", len(test_dataset))

    images, labels = next(iter(train_loader))

    print("训练图片形状:", images.shape)
    print("训练标签形状:", labels.shape)

    print("训练图片最大值:", images.max().item())
    print("训练图片最小值:", images.min().item())

    print("测试集 Batch:")
    test_images, test_labels = next(iter(test_loader))

    print("测试图片形状:", test_images.shape)

    print("数据加载成功！")
