import cv2
import matplotlib.pyplot as plt
import glob
import os
from ultralytics import YOLO, RTDETR

# ================= 1. 配置模型路径 =================
models_config = {
    "YOLOv5n": "E:/true_world/Blind_Nav/FCS_YOLO_28-v5/weights/best.pt",
    "YOLOv8n": "E:/true_world/Blind_Nav/FCS_YOLO_25-v8/weights/best.pt",
    "YOLOv10n": "E:/true_world/Blind_Nav/FCS_YOLO_31-v10/weights/best.pt",
    "YOLOv11n": "E:/true_world/Blind_Nav/FCS_YOLO_15-baseline（mosaic0.5）/weights/best.pt",
    "FCS-YOLO (Ours)": "E:/true_world/Blind_Nav/FCS_YOLO_27-lsk-afpn-inner(50close_mosaic)3/weights/best.pt"
}

# ================= 2. 加载所有模型 =================
print("🌟 正在加载所有模型进入内存...")
loaded_models = {}
for name, path in models_config.items():
    try:
        if "rtdetr" in path.lower():
            loaded_models[name] = RTDETR(path)
        else:
            loaded_models[name] = YOLO(path)
        print(f"✅ {name} 加载成功!")
    except Exception as e:
        print(f"❌ {name} 加载失败, 请检查路径: {path}")

# ================= 3. 读取测试图片 =================
image_folder = "test_images"
img_paths = glob.glob(os.path.join(image_folder, "*.jpg")) + glob.glob(os.path.join(image_folder, "*.png"))

if not img_paths:
    print("⚠️ 没有找到图片！请检查 test_images 文件夹。")
    exit()

# ================= 4. 推理 + 无白边紧凑绘图 =================
output_folder = "paper_visual_results2"
os.makedirs(output_folder, exist_ok=True)

for img_path in img_paths:
    img_name = os.path.basename(img_path)
    print(f"🔍 处理图片: {img_name}")

    num_models = len(loaded_models)
    # ====================== 核心修改：无白边布局 ======================
    fig, axes = plt.subplots(1, num_models, figsize=(5 * num_models, 5))
    if num_models == 1:
        axes = [axes]

    for ax, (model_name, model) in zip(axes, loaded_models.items()):
        results = model.predict(source=img_path, conf=0.45, iou=0.5, device='cpu', verbose=False)
        annotated_frame = results[0].plot(line_width=2, font_size=1)
        annotated_frame_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)

        ax.imshow(annotated_frame_rgb)
        ax.set_title(model_name, fontsize=18, fontweight='bold', pad=8)
        ax.axis('off')

        # ========== 关键：彻底去掉子图间距、无白边 ==========
        ax.set_xlim(0, annotated_frame_rgb.shape[1])
        ax.set_ylim(annotated_frame_rgb.shape[0], 0)
        ax.set_aspect('auto')

    # ========== 最强去白边、去间距 ==========
    plt.subplots_adjust(left=0, right=1, top=0.96, bottom=0, wspace=0, hspace=0)
    save_path = os.path.join(output_folder, f"Compare_{img_name}")
    plt.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0)
    plt.close()

print(f"\n🎉 全部完成！输出目录：{output_folder}")