from ultralytics import YOLO

if __name__ == '__main__':
    # 🌟 必须从白板模型重新开始
    model = YOLO('yolov11.pt')

    results = model.train(
        # 🌟 关键：这里精确指向你刚刚新建的、只有真实数据的菜单！
        data='E:/true_world/yolo_dataset/data_real.yaml', 
        epochs=100,      
        imgsz=640,       
        batch=16,        
        device=0,        
        workers=4,
        # 1. 颜色与光照扰动 (增强 Sim-to-Real 泛化)
        hsv_h=0.015,  # 色调扰动
        hsv_s=0.7,    # 饱和度扰动 (设高一点，抵抗 CARLA 过于鲜艳的问题)
        hsv_v=0.4,    # 亮度扰动 (设高一点，模拟黑夜和强光)
        
        # 2. 空间与几何扰动 (严格遵守物理规律)
        fliplr=0.5,   # 50% 概率左右翻转 (强烈推荐)
        flipud=0.0,   # 0% 概率上下翻转 (绝对禁止！！！)
        degrees=0.0,  # 0度旋转 (保持地平线水平)
        scale=0.5,    # 适度缩放 (+/- 50%)
        translate=0.1,# 轻微平移 (模拟相机晃动)
        
        # 3. 混合与拼接
        mosaic=1.0,   # 开启 Mosaic 拼接 (YOLO 涨点神器)
        mixup=0.1     # 10% 概率开启图像混合 (增加背景复杂度)
    )