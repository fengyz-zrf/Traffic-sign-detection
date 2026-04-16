import os
import glob
import argparse
from datetime import datetime
from predict import predict_batch, CLASS_NAMES
from PIL import Image
import numpy as np
import matplotlib
# 如果外部通过环境变量设置了后端，采用之（便于无界面保存）
if 'MPLBACKEND' in os.environ:
    try:
        matplotlib.use(os.environ['MPLBACKEND'])
    except Exception:
        pass
try:
    import matplotlib.pyplot as plt
except Exception:
    raise RuntimeError("缺少 matplotlib，请先安装: pip install matplotlib")

# 设置字体为黑体，解决中文显示问题（若系统无该字体会回退）
plt.rcParams['font.sans-serif'] = ['SimHei']
# 解决负号显示为方块的问题
plt.rcParams['axes.unicode_minus'] = False


def find_images(image_folder):
    extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.JPG', '*.JPEG', '*.PNG', '*.BMP']
    image_files = []
    for ext in extensions:
        image_files.extend(glob.glob(os.path.join(image_folder, ext)))
    # 去重并排序
    return sorted(list(dict.fromkeys(image_files)))


def plot_results(results, cols=4, thumb_size=(160, 160), title="预测可视化", save_path=None):
    """使用 matplotlib 将预测结果按网格展示并保存/显示

    results: [(img_path, pred_class, confidence, top_results), ...]
    """
    if not results:
        print("没有结果可视化。")
        return

    n = len(results)
    cols = max(1, int(cols))
    rows = (n + cols - 1) // cols

    figsize = (cols * 3, rows * 3)
    fig, axes = plt.subplots(rows, cols, figsize=figsize)
    if rows == 1 and cols == 1:
        axes = np.array([[axes]])
    elif rows == 1:
        axes = np.array([axes])
    elif cols == 1:
        axes = np.array([[ax] for ax in axes])

    axes = axes.reshape(rows, cols)

    import traceback
    for idx, (img_path, pred_class, confidence, top_results) in enumerate(results):
        r = idx // cols
        c = idx % cols
        ax = axes[r, c]

        try:
            # 先尝试用 PIL 打开并缩略
            img = Image.open(img_path).convert('RGB')
            # Pillow >=9.1.0 移除了 ANTIALIAS 名称，使用 LANCZOS 兼容
            try:
                resample = Image.LANCZOS
            except Exception:
                resample = Image.ANTIALIAS
            img.thumbnail(thumb_size, resample)
            ax.imshow(np.array(img))
        except Exception as e:
            # 打印详细错误以便排查
            print(f"错误: 无法在可视化中加载图片: {img_path}")
            print("异常信息:", repr(e))
            traceback.print_exc()
            # 在子图中显示占位文本
            ax.text(0.5, 0.5, '无法加载图片', ha='center', va='center')

        ax.axis('off')

        if pred_class is not None:
            class_name = CLASS_NAMES.get(pred_class, f"类别{pred_class}")
            label = f"{class_name}\n{confidence:.1f}%"
        else:
            label = "预测失败"

        # 在图片下方显示标签
        ax.set_title(label, fontsize=9)

    # 关闭多余子图
    total_plots = rows * cols
    for extra in range(n, total_plots):
        r = extra // cols
        c = extra % cols
        axes[r, c].axis('off')

    plt.suptitle(title)
    plt.tight_layout()

    # if save_path:
    #     fig.savefig(save_path, dpi=150)
    #     # 有些 Windows 控制台无法打印 emoji，兼容处理
    #     try:
    #         print(f"可视化已保存: {save_path}")
    #     except UnicodeEncodeError:
    #         print("可视化已保存:", save_path)

    plt.show()


def main():
    parser = argparse.ArgumentParser(description='批量预测可视化工具')
    parser.add_argument('--image_folder', type=str, default='test_images', help='图片文件夹')
    parser.add_argument('--model_path', type=str, default='best_model.pth', help='模型文件路径')
    parser.add_argument('--top_k', type=int, default=1, help='top-k 返回')
    parser.add_argument('--cols', type=int, default=4, help='每行显示的图片数量')
    parser.add_argument('--save', action='store_true', help='是否保存为图片文件')
    parser.add_argument('--max_images', type=int, default=32, help='最多展示的图片数量')

    args = parser.parse_args()

    if not os.path.exists(args.image_folder):
        print(f"图片文件夹不存在: {args.image_folder}")
        return

    image_files = find_images(args.image_folder)
    if not image_files:
        print(f"在文件夹中未找到任何图片: {args.image_folder}")
        return

    # 限制展示数量
    image_files = image_files[:args.max_images]

    try:
        results = predict_batch(image_files, model_path=args.model_path, top_k=args.top_k)
    except Exception as e:
        print(f"批量预测失败: {e}")
        return

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    save_path = None
    if args.save:
        save_path = f'visualization_{timestamp}.png'

    plot_results(results, cols=args.cols, save_path=save_path,
                 title=f"预测可视化 ({len(results)} 张)")


if __name__ == '__main__':
    main()
