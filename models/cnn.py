import torch
import torch.nn as nn


class CNN(nn.Module):

    def __init__(self, num_classes=10):

        super().__init__()

        # 第一组卷积
        self.conv1 = nn.Conv2d(
            in_channels=3,
            out_channels=32,
            kernel_size=3,
            stride=1,
            padding=1
        )

        self.relu1 = nn.ReLU()

        self.pool1 = nn.MaxPool2d(
            kernel_size=2,
            stride=2
        )

        # 第二组卷积
        self.conv2 = nn.Conv2d(
            in_channels=32,
            out_channels=64,
            kernel_size=3,
            stride=1,
            padding=1
        )

        self.relu2 = nn.ReLU()

        self.pool2 = nn.MaxPool2d(
            kernel_size=2,
            stride=2
        )

        # 第三组卷积
        self.conv3 = nn.Conv2d(
            in_channels=64,
            out_channels=128,
            kernel_size=3,
            stride=1,
            padding=1
        )

        self.relu3 = nn.ReLU()

        self.pool3 = nn.MaxPool2d(
            kernel_size=2,
            stride=2
        )

        # 全连接层
        self.flatten = nn.Flatten()

        self.fc1 = nn.Linear(128 * 4 * 4, 256)

        self.relu4 = nn.ReLU()

        self.dropout = nn.Dropout(p=0.5)

        self.fc2 = nn.Linear(256, num_classes)


    def forward(self, x):

        # 第一组
        x = self.conv1(x)
        x = self.relu1(x)
        x = self.pool1(x)

        # 第二组
        x = self.conv2(x)
        x = self.relu2(x)
        x = self.pool2(x)

        # 第三组
        x = self.conv3(x)
        x = self.relu3(x)
        x = self.pool3(x)

        # 展平
        x = self.flatten(x)

        # 全连接
        x = self.fc1(x)
        x = self.relu4(x)
        x = self.dropout(x)

        # 输出
        x = self.fc2(x)

        return x