# 交通标志识别系统 - GTSRB数据集
# 适配你的数据集结构: data/Train.csv, data/Test.csv

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import pandas as pd
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import os
# 设置字体为黑体，解决中文显示问题
plt.rcParams['font.sans-serif'] = ['SimHei']
# 解决负号显示为方块的问题
plt.rcParams['axes.unicode_minus'] = False

# ===================== 1. 自定义数据集类 =====================
class GTSRBDataset(Dataset):
    """GTSRB交通标志数据集"""
    def __init__(self, csv_file, root_dir, transform=None):
        """
        参数:
            csv_file: CSV文件路径 (如 'data/Train.csv')
            root_dir: 数据根目录 (如 'data')
            transform: 图像变换
        """
        self.data_frame = pd.read_csv(csv_file)
        self.root_dir = root_dir
        self.transform = transform
        
        print(f"加载数据集: {csv_file}")
        print(f"  样本数量: {len(self.data_frame)}")
        print(f"  类别数量: {self.data_frame['ClassId'].nunique()}")
        
    def __len__(self):
        return len(self.data_frame)
    
    def __getitem__(self, idx):
        # 获取图像路径和标签
        img_path = os.path.join(self.root_dir, self.data_frame.iloc[idx]['Path'])
        label = int(self.data_frame.iloc[idx]['ClassId'])
        
        # 加载图像
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"错误: 无法加载图像 {img_path}: {e}")
            # 返回黑色图像作为备用
            image = Image.new('RGB', (32, 32), color='black')
        
        # 应用变换
        if self.transform:
            image = self.transform(image)
        
        return image, label

# ===================== 2. CNN模型定义 =====================
class TrafficSignCNN(nn.Module):
    def __init__(self, num_classes=43):
        super(TrafficSignCNN, self).__init__()
        
        # 卷积层
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        
        # 池化层
        self.pool = nn.MaxPool2d(2, 2)
        
        # 全连接层
        self.fc1 = nn.Linear(128 * 4 * 4, 512)
        self.fc2 = nn.Linear(512, num_classes)
        
        # Dropout
        self.dropout = nn.Dropout(0.5)
        
        # 激活函数
        self.relu = nn.ReLU()
        
    def forward(self, x):
        # 卷积块1: Conv -> BN -> ReLU -> Pool
        x = self.pool(self.relu(self.bn1(self.conv1(x))))
        
        # 卷积块2
        x = self.pool(self.relu(self.bn2(self.conv2(x))))
        
        # 卷积块3
        x = self.pool(self.relu(self.bn3(self.conv3(x))))
        
        # 展平
        x = x.view(-1, 128 * 4 * 4)
        
        # 全连接层
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x

# ===================== 3. 数据加载器 =====================
def get_data_loaders(data_dir='data', batch_size=64):
    """创建训练和测试数据加载器"""
    
    # 训练数据增强
    train_transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.RandomRotation(15),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize((0.3337, 0.3064, 0.3171), 
                           (0.2672, 0.2564, 0.2629))
    ])
    
    # 测试数据预处理
    test_transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize((0.3337, 0.3064, 0.3171), 
                           (0.2672, 0.2564, 0.2629))
    ])
    
    # 创建数据集
    train_dataset = GTSRBDataset(
        csv_file=os.path.join(data_dir, 'Train.csv'),
        root_dir=data_dir,
        transform=train_transform
    )
    
    test_dataset = GTSRBDataset(
        csv_file=os.path.join(data_dir, 'Test.csv'),
        root_dir=data_dir,
        transform=test_transform
    )
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    return train_loader, test_loader

# ===================== 4. 训练函数 =====================
def train_epoch(model, train_loader, criterion, optimizer, device):
    """训练一个epoch"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for i, (images, labels) in enumerate(train_loader):
        images, labels = images.to(device), labels.to(device)
        
        # 前向传播
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # 统计
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        # 打印进度
        if (i + 1) % 50 == 0:
            print(f'  Batch [{i+1}/{len(train_loader)}], '
                  f'Loss: {running_loss/50:.4f}, '
                  f'Acc: {100.*correct/total:.2f}%')
            running_loss = 0.0
    
    epoch_acc = 100. * correct / total
    return epoch_acc

# ===================== 5. 测试函数 =====================
def test(model, test_loader, criterion, device):
    """评估模型"""
    model.eval()
    test_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            test_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    
    accuracy = 100. * correct / total
    avg_loss = test_loss / len(test_loader)
    
    return accuracy, avg_loss

# ===================== 6. 主训练流程 =====================
def main():
    # 设置随机种子
    torch.manual_seed(42)
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'\n{"="*60}')
    print(f'使用设备: {device}')
    if torch.cuda.is_available():
        print(f'GPU型号: {torch.cuda.get_device_name(0)}')
    print(f'{"="*60}\n')
    
    # 超参数
    num_epochs = 20
    batch_size = 64
    learning_rate = 0.001
    data_dir = 'data'
    
    # 加载数据
    print('正在加载数据集...\n')
    train_loader, test_loader = get_data_loaders(data_dir, batch_size)
    
    # 初始化模型
    print(f'\n初始化模型...')
    model = TrafficSignCNN(num_classes=43).to(device)
    print(f'模型参数量: {sum(p.numel() for p in model.parameters()):,}')
    
    # 损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)
    
    # 训练记录
    train_accs = []
    test_accs = []
    best_acc = 0.0
    
    # 训练循环
    print(f'\n{"="*60}')
    print('开始训练')
    print(f'{"="*60}\n')
    
    for epoch in range(1, num_epochs + 1):
        print(f'Epoch [{epoch}/{num_epochs}]')
        print('-' * 40)
        
        # 训练
        train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        
        # 测试
        test_acc, test_loss = test(model, test_loader, criterion, device)
        
        # 学习率调整
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        
        # 记录
        train_accs.append(train_acc)
        test_accs.append(test_acc)
        
        # 打印结果
        print(f'\n  训练准确率: {train_acc:.2f}%')
        print(f'  测试准确率: {test_acc:.2f}%')
        print(f'  测试损失: {test_loss:.4f}')
        print(f'  学习率: {current_lr:.6f}')
        
        # 保存最佳模型
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'accuracy': test_acc,
            }, 'best_model.pth')
            print(f'  ✓ 保存最佳模型 (准确率: {best_acc:.2f}%)')
        
        print()
    
    # 训练完成
    print(f'{"="*60}')
    print(f'训练完成!')
    print(f'最佳测试准确率: {best_acc:.2f}%')
    print(f'{"="*60}\n')
    
    # 绘制训练曲线
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(range(1, num_epochs + 1), train_accs, 'b-o', label='训练准确率')
    plt.plot(range(1, num_epochs + 1), test_accs, 'r-o', label='测试准确率')
    plt.xlabel('Epoch')
    plt.ylabel('准确率 (%)')
    plt.title('训练过程 - 准确率')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    plt.plot(range(1, num_epochs + 1), train_accs, 'b-o', label='训练')
    plt.plot(range(1, num_epochs + 1), test_accs, 'r-o', label='测试')
    plt.xlabel('Epoch')
    plt.ylabel('准确率 (%)')
    plt.title('准确率对比')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('training_curve.png', dpi=300)
    print('训练曲线已保存到: training_curve.png')
    plt.show()

# ===================== 7. 预测单张图片 =====================
def predict_image(model_path, image_path, device='cpu'):
    """预测单张交通标志图片"""
    
    # 交通标志类别名称（GTSRB 43类）
    class_names = {
        0: '限速20km/h', 1: '限速30km/h', 2: '限速50km/h', 3: '限速60km/h',
        4: '限速70km/h', 5: '限速80km/h', 6: '解除限速80km/h', 7: '限速100km/h',
        8: '限速120km/h', 9: '禁止超车', 10: '禁止3.5吨以上车辆超车',
        11: '优先通行路口', 12: '优先道路', 13: '让行', 14: '停车',
        15: '禁止通行', 16: '禁止3.5吨以上车辆通行', 17: '禁止驶入',
        18: '注意危险', 19: '左急弯', 20: '右急弯', 21: '连续弯路',
        22: '颠簸路面', 23: '路面湿滑', 24: '右侧变窄', 25: '施工',
        26: '信号灯', 27: '行人', 28: '儿童', 29: '自行车',
        30: '注意冰雪', 31: '野生动物', 32: '解除所有限制',
        33: '右转弯', 34: '左转弯', 35: '直行', 36: '直行或右转',
        37: '直行或左转', 38: '靠右行驶', 39: '靠左行驶',
        40: '环岛', 41: '解除禁止超车', 42: '解除禁止3.5吨以上车辆超车'
    }
    
    # 加载模型
    model = TrafficSignCNN(num_classes=43)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    # 图像预处理
    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize((0.3337, 0.3064, 0.3171), 
                           (0.2672, 0.2564, 0.2629))
    ])
    
    # 加载并预测图像
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        output = model(image_tensor)
        probabilities = torch.nn.functional.softmax(output, dim=1)
        top5_prob, top5_indices = probabilities.topk(5)
    
    # 打印结果
    print(f'\n预测结果 (图片: {image_path}):')
    print('-' * 50)
    for i, (prob, idx) in enumerate(zip(top5_prob[0], top5_indices[0])):
        class_id = idx.item()
        confidence = prob.item() * 100
        print(f'{i+1}. {class_names.get(class_id, f"类别{class_id}")}: {confidence:.2f}%')
    
    return top5_indices[0][0].item(), top5_prob[0][0].item()

# ===================== 8. 运行 =====================
if __name__ == '__main__':
    # 训练模型
    main()
    
    #预测示例（训练完成后取消注释使用）
    predict_image('best_model.pth', 'D:/python/traffic/20km_h.jpg')