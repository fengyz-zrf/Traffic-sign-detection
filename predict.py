# predict.py - 改进的预测模块
# 配合改进的GTSRB模型使用

import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import os

# ===================== 模型定义 (必须与训练时一致) =====================
class ImprovedTrafficSignCNN(nn.Module):
    """改进的交通标志CNN模型 - 必须与训练代码完全一致"""
    def __init__(self, num_classes=43):
        super(ImprovedTrafficSignCNN, self).__init__()
        
        # 第一层: 32通道
        self.conv1 = nn.Conv2d(3, 32, kernel_size=5, padding=2)
        self.bn1 = nn.BatchNorm2d(32)
        
        # 第二层: 64通道
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        
        # 第三层: 128通道
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        
        # 第四层: 256通道
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        
        # 池化和激活
        self.pool = nn.MaxPool2d(2, 2)
        self.relu = nn.ReLU(inplace=True)
        self.dropout_conv = nn.Dropout2d(0.2)
        
        # 全连接层
        self.fc1 = nn.Linear(256 * 6 * 6, 1024)
        self.bn_fc1 = nn.BatchNorm1d(1024)
        self.dropout1 = nn.Dropout(0.5)
        
        self.fc2 = nn.Linear(1024, 512)
        self.bn_fc2 = nn.BatchNorm1d(512)
        self.dropout2 = nn.Dropout(0.4)
        
        self.fc3 = nn.Linear(512, num_classes)
        
    def forward(self, x):
        # 卷积块1
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.pool(x)
        
        # 卷积块2
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.pool(x)
        x = self.dropout_conv(x)
        
        # 卷积块3
        x = self.conv3(x)
        x = self.bn3(x)
        x = self.relu(x)
        x = self.pool(x)
        
        # 卷积块4
        x = self.conv4(x)
        x = self.bn4(x)
        x = self.relu(x)
        x = self.dropout_conv(x)
        
        # 展平
        x = x.view(x.size(0), -1)
        
        # 全连接层
        x = self.fc1(x)
        x = self.bn_fc1(x)
        x = self.relu(x)
        x = self.dropout1(x)
        
        x = self.fc2(x)
        x = self.bn_fc2(x)
        x = self.relu(x)
        x = self.dropout2(x)
        
        x = self.fc3(x)
        
        return x

# ===================== 交通标志类别名称 =====================
CLASS_NAMES = {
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

# ===================== 全局模型缓存 =====================
_model_cache = None
_device_cache = None

def load_model(model_path='best_model.pth', device=None):
    """加载模型 - 使用缓存避免重复加载"""
    global _model_cache, _device_cache
    
    # 如果模型已缓存,直接返回
    if _model_cache is not None and _device_cache == device:
        return _model_cache, _device_cache
    
    # 设置设备
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 检查模型文件是否存在
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"❌ 模型文件不存在: {model_path}\n"
            f"请先运行训练代码生成模型文件!"
        )
    
    # 加载模型
    print(f"📦 加载模型: {model_path}")
    print(f"🔧 使用设备: {device}")
    
    model = ImprovedTrafficSignCNN(num_classes=43)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    # 显示模型信息
    if 'accuracy' in checkpoint:
        print(f"✓ 模型准确率: {checkpoint['accuracy']:.2f}%")
    if 'epoch' in checkpoint:
        print(f"✓ 训练轮数: {checkpoint['epoch']}")
    
    # 缓存模型
    _model_cache = model
    _device_cache = device
    
    return model, device

# ===================== 图像预处理 =====================
def get_transform():
    """获取图像预处理变换 - 必须与训练时一致"""
    return transforms.Compose([
        transforms.Resize((48, 48)),  # 注意:使用48x48而不是32x32
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.3403, 0.3121, 0.3214],
            std=[0.2724, 0.2608, 0.2669]
        )
    ])

# ===================== 预测函数 =====================
def predict_image(image_path, model_path='best_model.pth', device=None, top_k=5, verbose=True):
    """
    预测单张交通标志图片
    
    参数:
        image_path: 图片路径
        model_path: 模型文件路径
        device: 计算设备 ('cuda' 或 'cpu')
        top_k: 返回top-k预测结果
        verbose: 是否打印详细信息
    
    返回:
        pred_class: 预测类别ID
        confidence: 置信度
        top_results: top-k结果列表 [(class_id, class_name, confidence), ...]
    """
    
    # 检查图片文件
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"❌ 图片不存在: {image_path}")
    
    # 加载模型
    model, device = load_model(model_path, device)
    
    # 图像预处理
    transform = get_transform()
    
    try:
        # 加载图像
        image = Image.open(image_path).convert('RGB')
        original_size = image.size
        
        # 预处理
        image_tensor = transform(image).unsqueeze(0).to(device)
        
        # 预测
        with torch.no_grad():
            output = model(image_tensor)
            probabilities = torch.nn.functional.softmax(output, dim=1)
            top_probs, top_indices = probabilities.topk(top_k)
        
        # 准备结果
        top_results = []
        for prob, idx in zip(top_probs[0], top_indices[0]):
            class_id = idx.item()
            confidence = prob.item() * 100
            class_name = CLASS_NAMES.get(class_id, f"未知类别{class_id}")
            top_results.append((class_id, class_name, confidence))
        
        # 最佳预测
        pred_class = top_results[0][0]
        pred_name = top_results[0][1]
        pred_confidence = top_results[0][2]
        
        # 打印结果
        if verbose:
            print(f"\n{'='*60}")
            print(f"📸 图片: {os.path.basename(image_path)}")
            print(f"📐 原始尺寸: {original_size[0]}x{original_size[1]}")
            print(f"{'='*60}")
            print(f"\n🎯 预测结果:")
            print(f"  ► {pred_name}")
            print(f"  ► 置信度: {pred_confidence:.2f}%")
            
            if top_k > 1:
                print(f"\n📊 Top-{top_k} 预测:")
                print(f"{'-'*60}")
                for i, (class_id, class_name, confidence) in enumerate(top_results, 1):
                    bar_length = int(confidence / 2)  # 最长50个字符
                    bar = '█' * bar_length
                    print(f"  {i}. {class_name:25s} {confidence:6.2f}% {bar}")
        
        return pred_class, pred_confidence, top_results
    
    except Exception as e:
        print(f"\n❌ 预测失败: {image_path}")
        print(f"   错误信息: {str(e)}")
        raise

# ===================== 批量预测函数 =====================
def predict_batch(image_paths='test_images/微信图片_20251201153137_57_2075.png', model_path='best_model.pth', device=None, top_k=1):
    """
    批量预测多张图片
    
    参数:
        image_paths: 图片路径列表
        model_path: 模型文件路径
        device: 计算设备
        top_k: 返回top-k结果
    
    返回:
        results: [(image_path, pred_class, confidence, top_results), ...]
    """
    
    # 加载模型(只加载一次)
    model, device = load_model(model_path, device)
    
    print(f"\n🚀 开始批量预测 ({len(image_paths)} 张图片)")
    print(f"{'='*60}\n")
    
    results = []
    success_count = 0
    
    for i, img_path in enumerate(image_paths, 1):
        try:
            print(f"[{i}/{len(image_paths)}] 处理: {os.path.basename(img_path)}", end=' ')
            
            pred_class, confidence, top_results = predict_image(
                img_path, 
                model_path, 
                device, 
                top_k=top_k,
                verbose=False
            )
            
            results.append((img_path, pred_class, confidence, top_results))
            success_count += 1
            
            # 简洁输出
            pred_name = CLASS_NAMES.get(pred_class, f"类别{pred_class}")
            print(f"✓ {pred_name} ({confidence:.1f}%)")
            
        except Exception as e:
            print(f"✗ 失败: {str(e)}")
            results.append((img_path, None, 0.0, []))
    
    print(f"\n{'='*60}")
    print(f"✓ 批量预测完成: {success_count}/{len(image_paths)} 成功")
    print(f"{'='*60}\n")
    
    return results

# ===================== 主函数示例 =====================
if __name__ == '__main__':
    import sys
    
    # 使用示例
    print("="*60)
    print("交通标志识别 - 预测模块")
    print("="*60)
    
    # 示例1: 单张图片预测
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
        try:
            pred_class, confidence, top_results = predict_image(
                image_path, 
                top_k=5
            )
        except Exception as e:
            print(f"\n预测失败: {e}")
    else:
        print("\n使用方法:")
        print("  " \
        "")
        print("\n或在其他脚本中导入:")
        print("  from predict import predict_image")
        print("  pred_class, confidence, top_results = predict_image('test.jpg')")