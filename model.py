"""Small CPU-friendly CNN used by the FabricGuard MVP."""

from torch import nn


class FabricCNN(nn.Module):
    def __init__(self, class_count: int = 3):
        super().__init__()

        def block(input_channels: int, output_channels: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(input_channels, output_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(output_channels),
                nn.ReLU(inplace=True),
            )

        self.block1 = block(3, 24)
        self.block2 = block(24, 48)
        self.block3 = block(48, 96)
        self.block4 = block(96, 128)
        self.pool = nn.MaxPool2d(2)
        self.average_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(0.25)
        self.classifier = nn.Linear(128, class_count)

    @property
    def gradcam_layer(self):
        return self.block4[-1]

    def forward(self, images):
        images = self.pool(self.block1(images))
        images = self.pool(self.block2(images))
        images = self.pool(self.block3(images))
        images = self.block4(images)
        images = self.pool(images)
        images = self.average_pool(images).flatten(1)
        return self.classifier(self.dropout(images))
