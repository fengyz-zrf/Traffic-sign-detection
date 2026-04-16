# batch_predict.py - 批量预测脚本
# 配合改进的预测模块使用

import os
import glob
from predict import predict_batch, CLASS_NAMES
import pandas as pd
from datetime import datetime

def main():
    """批量预测主函数"""
    
    # ==================== 配置参数 ====================
    image_folder = 'test_images'  # 图片文件夹
    model_path = 'best_model.pth'  # 模型路径
    top_k = 3  # 显示top-k结果
    save_results = True  # 是否保存结果到CSV
    
    print("="*70)
    print("🚗 交通标志识别 - 批量预测工具")
    print("="*70)
    
    # ==================== 检查模型文件 ====================
    if not os.path.exists(model_path):
        print(f"\n❌ 错误: 模型文件不存在!")
        print(f"   路径: {model_path}")
        print(f"\n💡 解决方法:")
        print(f"   1. 请先运行训练代码生成模型")
        print(f"   2. 或修改 model_path 为正确的模型路径")
        return
    
    # ==================== 检查图片文件夹 ====================
    if not os.path.exists(image_folder):
        print(f"\n❌ 错误: 图片文件夹不存在!")
        print(f"   路径: {image_folder}")
        print(f"\n💡 解决方法:")
        print(f"   1. 创建 '{image_folder}' 文件夹")
        print(f"   2. 将测试图片放入该文件夹")
        print(f"   3. 或修改 image_folder 为正确的路径")
        return
    
    # ==================== 查找图片文件 ====================
    print(f"\n📁 扫描文件夹: {image_folder}")
    
    # 支持多种图片格式
    extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.JPG', '*.JPEG', '*.PNG', '*.BMP']
    image_files = []
    
    for ext in extensions:
        found = glob.glob(os.path.join(image_folder, ext))
        image_files.extend(found)
    
    # 去重并排序
    image_files = sorted(list(set(image_files)))
    
    print(f"✓ 找到 {len(image_files)} 张图片")
    
    # ==================== 检查是否有图片 ====================
    if not image_files:
        print(f"\n❌ 错误: 在 '{image_folder}' 中没有找到任何图片!")
        print(f"\n💡 请检查:")
        print(f"   1. 文件夹是否为空")
        print(f"   2. 图片格式是否支持 (jpg, jpeg, png, bmp)")
        print(f"   3. 文件扩展名是否正确")
        
        # 列出文件夹中的所有文件
        all_files = os.listdir(image_folder)
        if all_files:
            print(f"\n📋 文件夹中的文件:")
            for f in all_files[:10]:  # 只显示前10个
                print(f"   - {f}")
            if len(all_files) > 10:
                print(f"   ... 还有 {len(all_files)-10} 个文件")
        return
    
    # ==================== 显示文件列表 ====================
    print(f"\n📋 图片列表:")
    for i, img in enumerate(image_files[:10], 1):  # 只显示前10个
        print(f"   {i:3d}. {os.path.basename(img)}")
    if len(image_files) > 10:
        print(f"   ... 还有 {len(image_files)-10} 张图片")
    
    # ==================== 开始预测 ====================
    print(f"\n{'='*70}")
    
    try:
        results = predict_batch(
            image_files, 
            model_path=model_path,
            top_k=top_k
        )
    except Exception as e:
        print(f"\n❌ 批量预测失败: {e}")
        return
    
    # ==================== 统计结果 ====================
    success_count = sum(1 for _, pred, _, _ in results if pred is not None)
    fail_count = len(results) - success_count
    
    # 统计各类别预测数量
    class_counts = {}
    for _, pred_class, _, _ in results:
        if pred_class is not None:
            class_name = CLASS_NAMES.get(pred_class, f"类别{pred_class}")
            class_counts[class_name] = class_counts.get(class_name, 0) + 1
    
    # ==================== 显示统计信息 ====================
    print("📊 预测统计:")
    print("-"*70)
    print(f"  总图片数: {len(results)}")
    print(f"  成功预测: {success_count} ✓")
    print(f"  失败预测: {fail_count} ✗")
    print(f"  成功率: {success_count/len(results)*100:.1f}%")
    
    if class_counts:
        print(f"\n📈 类别分布 (Top 10):")
        print("-"*70)
        sorted_classes = sorted(class_counts.items(), key=lambda x: x[1], reverse=True)
        for i, (class_name, count) in enumerate(sorted_classes[:10], 1):
            percentage = count / success_count * 100
            bar = '█' * int(percentage / 2)
            print(f"  {i:2d}. {class_name:25s} {count:3d} ({percentage:5.1f}%) {bar}")
    
    # ==================== 保存结果 ====================
    if save_results and results:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_filename = f'prediction_results_{timestamp}.csv'
        
        # 准备数据
        data = []
        for img_path, pred_class, confidence, top_results in results:
            row = {
                '图片路径': img_path,
                '图片名称': os.path.basename(img_path),
                '预测类别ID': pred_class if pred_class is not None else -1,
                '预测类别名称': CLASS_NAMES.get(pred_class, '预测失败') if pred_class is not None else '预测失败',
                '置信度(%)': f"{confidence:.2f}" if pred_class is not None else '0.00'
            }
            
            # 添加top-k结果
            for i in range(top_k):
                if i < len(top_results):
                    class_id, class_name, conf = top_results[i]
                    row[f'Top{i+1}_类别'] = class_name
                    row[f'Top{i+1}_置信度(%)'] = f"{conf:.2f}"
                else:
                    row[f'Top{i+1}_类别'] = ''
                    row[f'Top{i+1}_置信度(%)'] = ''
            
            data.append(row)
        
        # 保存为CSV
        df = pd.DataFrame(data)
        df.to_csv(csv_filename, index=False, encoding='utf-8-sig')
        
        print(f"\n💾 结果已保存到: {csv_filename}")
    
    # ==================== 显示部分预测结果 ====================
    print(f"\n📋 预测结果示例 (前5张):")
    print("-"*70)
    for i, (img_path, pred_class, confidence, top_results) in enumerate(results[:5], 1):
        img_name = os.path.basename(img_path)
        if pred_class is not None:
            pred_name = CLASS_NAMES.get(pred_class, f"类别{pred_class}")
            print(f"\n  {i}. {img_name}")
            print(f"     预测: {pred_name} ({confidence:.2f}%)")
            if len(top_results) > 1:
                print(f"     其他: ", end='')
                others = [f"{name}({conf:.1f}%)" 
                         for _, name, conf in top_results[1:3]]
                print(', '.join(others))
        else:
            print(f"\n  {i}. {img_name}")
            print(f"     预测: ✗ 失败")
    
    if len(results) > 5:
        print(f"\n  ... 还有 {len(results)-5} 张图片的结果")
    
    print(f"\n{'='*70}")
    print("✅ 批量预测完成!")
    print(f"{'='*70}\n")

if __name__ == '__main__':
    main()