# 绘制数据
import os
import glob
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# ================= 配置区域 =================
# 把你的真实和仿真的 train/val 标签文件夹都放进来
label_dirs = [
    'E:/true_world/yolo_dataset/labels/train',
    'E:/true_world/yolo_dataset/labels/val',
    'E:/simulation_dataset/yolo_dataset/labels/train'
]

# 你的类别名称（顺序必须和 data.yaml 一致）
class_names = ['road_curb', 'inner_curb', 'pedestrian', 'pole', 'motor', 
               'car', 'zebra_crossing', 'bus_station', 'trash_can', 'tree']
# ==========================================

def analyze_dataset():
    class_counts = {i: 0 for i in range(len(class_names))}
    box_widths = []
    box_heights = []

    print("🔍 正在扫描所有标签文件...")
    for d in label_dirs:
        if not os.path.exists(d):
            continue
        txt_files = glob.glob(os.path.join(d, '*.txt'))
        for txt in txt_files:
            with open(txt, 'r') as f:
                lines = f.readlines()
                for line in lines:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        cls_id = int(parts[0])
                        w = float(parts[3])
                        h = float(parts[4])
                        
                        if cls_id in class_counts:
                            class_counts[cls_id] += 1
                            box_widths.append(w)
                            box_heights.append(h)

    # ========== 开始画图 ==========
    sns.set_theme(style="whitegrid", font_scale=1.2)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # 1. 类别分布条形图
    colors = sns.color_palette("husl", len(class_names))
    counts = [class_counts[i] for i in range(len(class_names))]
    
    # 画柱状图
    bars = axes[0].barh(class_names, counts, color=colors, edgecolor='black')
    axes[0].set_title('Class Distribution in Mixed Dataset', fontweight='bold')
    axes[0].set_xlabel('Number of Instances')
    axes[0].invert_yaxis() # 把数量最多的/0号排在上面
    
    # 在柱子旁边写上具体数字
    for bar in bars:
        axes[0].text(bar.get_width() + max(counts)*0.01, bar.get_y() + bar.get_height()/2, 
                     f'{int(bar.get_width())}', va='center', ha='left')

    # 2. 目标大小散点图 (Bbox Size Scatter)
    # 随机抽样 2000 个点画图，避免点太多糊成一团
    sample_size = min(2000, len(box_widths))
    indices = np.random.choice(len(box_widths), sample_size, replace=False)
    sample_w = np.array(box_widths)[indices]
    sample_h = np.array(box_heights)[indices]

    sns.scatterplot(x=sample_w, y=sample_h, ax=axes[1], alpha=0.5, color='#2ecc71', s=15)
    axes[1].set_title('Bounding Box Size Distribution', fontweight='bold')
    axes[1].set_xlabel('Normalized Width')
    axes[1].set_ylabel('Normalized Height')
    axes[1].set_xlim(0, 1)
    axes[1].set_ylim(0, 1)

    plt.tight_layout()
    plt.savefig('dataset_stats.png', dpi=300)
    print("✅ 分析完成！已生成超清论文插图: dataset_stats.png")

if __name__ == '__main__':
    analyze_dataset()