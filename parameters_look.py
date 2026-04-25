# 终极版：强制输出模型参数，适配8.3.x+YOLOv11
import os
import sys
from ultralytics import YOLO

# 1. 验证模型文件路径
model_path = "E:/true_world/Blind_Nav/FCS_YOLO_27-lsk-afpn-inner(50close_mosaic)3/weights/best.pt"
print(f"检查模型文件路径：{model_path}")
if not os.path.exists(model_path):
    print(f"❌ 错误：模型文件不存在！请检查路径是否正确")
    sys.exit(1)  # 路径错误直接退出

print("✅ 模型文件存在，开始加载...")
model = YOLO(model_path)
print("✅ 模型加载成功！\n")

# 2. 强制打印模型摘要（关键：用verbose=True/手动触发）
print("="*40)
print("📌 模型核心参数（层数/参数量/GFLOPs）：")
print("="*40)
# 方案1：verbose=True 强制输出完整摘要（包含你要的汇总信息）
model.info(verbose=True)  # 改为True，新版中会优先输出汇总信息

# 备用方案（如果上面仍无输出，取消下面注释）
# from ultralytics.utils.torch_utils import model_info
# model_info(model.model, imgsz=640)  # 调用底层函数强制计算并打印

# yolo detect predict model=E:/true_world/runs/detect/Sim_to_Real_Mixed_2/weights/best.pt source='' imgsz=640
# 查看速度，参数量，模型大小