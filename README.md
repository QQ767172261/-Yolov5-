![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/eda5776feb8c44fcba433d7a981eff44.png)
变电站遥感检测数据集
数据背景
变电站遥感检测的主要目的是监测设备运行状态和周边环境，提高电站运行的安全可靠性。这包括实时监测设备是否异常、发现隐患、减轻人工成本。通过获取设备图像、环境图像等数据进行图像识别和分析。现阶段，一线城市电站监测较为广泛，但二三线城市水平有差异。设备部署和环境影响数据质量，多源融合分析面临挑战，数据处理能力和深度学习算法支持需加强。总体而言，变电站遥感影像为优化变电安全提供有力技术助力，促进技术研发与工业应用深度融合，提升电站数字化服务水平。

应用领域
AI+变电站遥感检测
文件目录
深色版本
substation_remote_sensing_dataset/
├── train/
│   ├── images/
│   │   └── *.jpg
│   ├── annotations/
│   │   └── *.xml
├── test/
│   ├── images/
│   │   └── *.jpg
│   ├── annotations/
│   │   └── *.xml
├── README.txt
├── models/
│   └── yolov5/
│   └── faster_rcnn/
├── src/
│   ├── train.py
│   ├── predict.py
│   ├── utils.py
│   ├── dataset.py
├── weights/
│   └── best_model.pth
├── requirements.txt
└── README.md
数据说明
数据集规模：共包含497张变电站遥感图像样张。
训练集：包含397张遥感图像样张（含XML标注）。
测试集：包含100张遥感图像样张（含XML标注）。
图像格式：JPG
标签格式：XML，标签数据以矩形框和类别名称记录。
目标检测标签：共包含2大类，分别为transformer和wires。
预处理：每个图像统一调整大小为416×416。
1. 安装依赖
首先，确保你已经安装了必要的库。创建一个requirements.txt文件，内容如下：

深色版本
torch
torchvision
numpy
pandas
matplotlib
tqdm
pyyaml
opencv-python
lxml
然后，使用以下命令安装依赖：

bash
深色版本
pip install -r requirements.txt
2. 数据集准备
确保你的数据集已经按照以下结构组织：

深色版本
substation_remote_sensing_dataset/
├── train/
│   ├── images/
│   │   └── *.jpg
│   ├── annotations/
│   │   └── *.xml
├── test/
│   ├── images/
│   │   └── *.jpg
│   ├── annotations/
│   │   └── *.xml
每个文件夹中包含对应的图像文件和标签文件。确保所有图像文件都是.jpg格式，标签文件是XML格式。

3. 数据集类
创建一个数据集类，用于加载和预处理数据。

3.1 src/dataset.py
python
深色版本
import os
import xml.etree.ElementTree as ET
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image

class SubstationRemoteSensingDataset(Dataset):
    def __init__(self, image_dir, label_dir, transform=None):
        self.image_dir = image_dir
        self.label_dir = label_dir
        self.transform = transform
        self.image_files = os.listdir(image_dir)

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, index):
        img_path = os.path.join(self.image_dir, self.image_files[index])
        label_path = os.path.join(self.label_dir, self.image_files[index].replace('.jpg', '.xml'))

        image = Image.open(img_path).convert("RGB")

        tree = ET.parse(label_path)
        root = tree.getroot()

        boxes = []
        labels = []
        for obj in root.findall('object'):
            label = obj.find('name').text
            bbox = obj.find('bndbox')
            xmin = float(bbox.find('xmin').text)
            ymin = float(bbox.find('ymin').text)
            xmax = float(bbox.find('xmax').text)
            ymax = float(bbox.find('ymax').text)
            boxes.append([xmin, ymin, xmax, ymax])
            labels.append(label)

        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.int64)

        target = {}
        target["boxes"] = boxes
        target["labels"] = labels

        if self.transform:
            image = self.transform(image)

        return image, target

def get_data_loaders(train_image_dir, train_label_dir, test_image_dir, test_label_dir, batch_size=16, num_workers=4):
    transform = transforms.Compose([
        transforms.Resize((416, 416)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_dataset = SubstationRemoteSensingDataset(train_image_dir, train_label_dir, transform=transform)
    test_dataset = SubstationRemoteSensingDataset(test_image_dir, test_label_dir, transform=transform)

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, collate_fn=lambda x: tuple(zip(*x)))
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=lambda x: tuple(zip(*x)))

    return train_loader, test_loader
4. 模型定义
这里以YOLOv5为例，定义模型并进行训练。

4.1 src/train.py
python
深色版本
import torch
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from src.dataset import get_data_loaders
import torch.nn as nn
import torch.backends.cudnn as cudnn
from models.yolov5 import YOLOv5

def train_model(train_image_dir, train_label_dir, test_image_dir, test_label_dir, epochs=100, batch_size=16, learning_rate=1e-4):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cudnn.benchmark = True

    model = YOLOv5(num_classes=2)  # 2 classes: transformer and wires
    model = model.to(device)

    train_loader, test_loader = get_data_loaders(train_image_dir, train_label_dir, test_image_dir, test_label_dir, batch_size=batch_size)

    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()

    writer = SummaryWriter()

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for images, targets in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}"):
            images = list(image.to(device) for image in images)
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            optimizer.zero_grad()
            outputs = model(images)
            loss = sum(loss for loss in outputs.values())
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        train_loss = running_loss / len(train_loader)
        writer.add_scalar('Training Loss', train_loss, epoch)

        model.eval()
        running_test_loss = 0.0
        with torch.no_grad():
            for images, targets in test_loader:
                images = list(image.to(device) for image in images)
                targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

                outputs = model(images)
                loss = sum(loss for loss in outputs.values())

                running_test_loss += loss.item()

        test_loss = running_test_loss / len(test_loader)
        writer.add_scalar('Test Loss', test_loss, epoch)

        print(f"Epoch {epoch + 1}/{epochs}, Train Loss: {train_loss:.4f}, Test Loss: {test_loss:.4f}")

    torch.save(model.state_dict(), "weights/best_model.pth")
    writer.close()

if __name__ == "__main__":
    train_image_dir = "substation_remote_sensing_dataset/train/images"
    train_label_dir = "substation_remote_sensing_dataset/train/annotations"
    test_image_dir = "substation_remote_sensing_dataset/test/images"
    test_label_dir = "substation_remote_sensing_dataset/test/annotations"
    train_model(train_image_dir, train_label_dir, test_image_dir, test_label_dir)
5. 模型评估
训练完成后，可以通过测试集来评估模型的性能。示例如下：

5.1 src/predict.py
python
深色版本
import torch
import matplotlib.pyplot as plt
from models.yolov5 import YOLOv5
from src.dataset import get_data_loaders
import numpy as np

def predict_and_plot(train_image_dir, train_label_dir, test_image_dir, test_label_dir, model_path, num_samples=5):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = YOLOv5(num_classes=2)
    model.load_state_dict(torch.load(model_path))
    model = model.to(device)
    model.eval()

    _, test_loader = get_data_loaders(train_image_dir, train_label_dir, test_image_dir, test_label_dir)

    fig, axes = plt.subplots(num_samples, 2, figsize=(10, 5 * num_samples))
    with torch.no_grad():
        for i, (images, targets) in enumerate(test_loader):
            if i >= num_samples:
                break

            images = list(image.to(device) for image in images)
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            outputs = model(images)
            predictions = [output['boxes'].cpu().numpy() for output in outputs]

            images = [image.cpu().numpy().transpose((1, 2, 0)) for image in images]

            for j in range(len(images)):
                ax = axes[j] if num_samples > 1 else axes
                ax[0].imshow(images[j])
                ax[0].set_title("Input Image")
                ax[0].axis('off')

                ax[1].imshow(images[j])
                for box in predictions[j]:
                    ax[1].add_patch(plt.Rectangle((box[0], box[1]), box[2] - box[0], box[3] - box[1], fill=False, edgecolor='red', linewidth=2))
                ax[1].set_title("Predicted Bounding Boxes")
                ax[1].axis('off')

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    train_image_dir = "substation_remote_sensing_dataset/train/images"
    train_label_dir = "substation_remote_sensing_dataset/train/annotations"
    test_image_dir = "substation_remote_sensing_dataset/test/images"
    test_label_dir = "substation_remote_sensing_dataset/test/annotations"
    model_path = "weights/best_model.pth"
    predict_and_plot(train_image_dir, train_label_dir, test_image_dir, test_label_dir, model_path)
6. 模型定义（YOLOv5）
6.1 models/yolov5.py
python
深色版本
import torch
import torch.nn as nn
import torch.nn.functional as F

class YOLOv5(nn.Module):
    def __init__(self, num_classes=2):
        super(YOLOv5, self).__init__()
        self.num_classes = num_classes
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(512, 1024, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(1024),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Conv2d(1024, 512, kernel_size=1, stride=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 256, kernel_size=1, stride=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, num_classes, kernel_size=1, stride=1),
        )

    def forward(self, x):
        x = self.backbone(x)
        x = self.head(x)
        return x
7. 运行项目
确保你的数据集已经放在相应的文件夹中。
在项目根目录下运行以下命令启动训练：
bash
深色版本
python src/train.py
训练完成后，运行以下命令进行评估和可视化：
bash
深色版本
python src/predict.py
8. 功能说明
数据集类：SubstationRemoteSensingDataset类用于加载和预处理数据。
数据加载器：get_data_loaders函数用于创建训练和测试数据加载器。
训练模型：train.py脚本用于训练YOLOv5模型，使用交叉熵损失函数和Adam优化器。
评估模型：predict.py脚本用于评估模型性能，并可视化输入图像、真实标签和预测结果。
模型定义：yolov5.py文件定义了YOLOv5模型的结构。
9. 详细注释
dataset.py
数据集类：定义了一个SubstationRemoteSensingDataset类，用于加载和预处理数据。
数据加载器：定义了一个get_data_loaders函数，用于创建训练和测试数据加载器。
train.py
训练函数：定义了一个train_model函数，用于训练YOLOv5模型。
训练过程：在每个epoch中，模型在训练集上进行前向传播和反向传播，并在测试集上进行评估。
predict.py
预测和可视化：定义了一个predict_and_plot函数，用于在测试集上进行预测，并可视化输入图像、真实标签和预测结果。
yolov5.py
YOLOv5模型：定义了YOLOv5模型的结构，包括骨干网络和头部网络。
