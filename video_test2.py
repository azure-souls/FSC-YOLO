import cv2
import numpy as np
from ultralytics import YOLO

# ================= 配置区域 =================
# 🌟 填入你真实存在的那条 best.pt 的绝对路径
MODEL_PATH = 'E:/true_world/runs/detect/Sim_to_Real_Mixed_2/weights/best.pt' 
VIDEO_INPUT = '04.mp4'   
VIDEO_OUTPUT = '444444.mp4' 

# 类别映射 (根据你的 data.yaml)
CLS_ROAD_CURB = 0
CLS_INNER_CURB = 1
CLS_PEDESTRIAN = 2
CLS_POLE = 3
CLS_CAR = 5
CLS_ZEBRA_CROSSING = 6  # 🌟 新增：斑马线类别
CLS_TRASH_CAN = 8

# 算法超参数
SAFE_OFFSET = 250  
WARNING_ZONE = 150 
# ==========================================

def get_bottom_center(box):
    """获取边界框的底部中心点"""
    x1, y1, x2, y2 = map(int, box[:4])
    return (int((x1 + x2) / 2), y2)

def process_video():
    print("🚀 正在加载 YOLOv11 混合域先验模型...")
    model = YOLO(MODEL_PATH)
    
    cap = cv2.VideoCapture(VIDEO_INPUT)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(VIDEO_OUTPUT, fourcc, fps, (width, height))
    
    last_curb_layout = "inner_right" 
    
    print("🎥 开始处理视频并提取安全拓扑走廊...")
    frame_count = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        frame_count += 1
        results = model.predict(frame, conf=0.35, verbose=False)[0]
        
        inner_curbs, road_curbs, zebra_crossings = [], [], []
        dynamic_obs, static_obs = [], []
        
        # 1. 解析所有检测框
        for box in results.boxes.data:
            cls_id = int(box[5])
            if cls_id == CLS_INNER_CURB:
                inner_curbs.append(box)
            elif cls_id == CLS_ROAD_CURB:
                road_curbs.append(box)
            elif cls_id == CLS_ZEBRA_CROSSING:
                zebra_crossings.append(box) # 🌟 收集斑马线
            elif cls_id in [CLS_PEDESTRIAN, CLS_CAR]:
                dynamic_obs.append(box)
            elif cls_id in [CLS_POLE, CLS_TRASH_CAN]:
                static_obs.append(box)
                
        # --- 核心算法 1：计算基准引导点 ---
        target_pt = None
        p_inner, p_outer = None, None
        is_zebra_mode = False
        sys_msg = ""
        sys_color = (255, 200, 0)
        
        if inner_curbs:
            p_inner = max([get_bottom_center(b) for b in inner_curbs], key=lambda p: p[1])
        if road_curbs:
            p_outer = max([get_bottom_center(b) for b in road_curbs], key=lambda p: p[1])

        # 🌟 逻辑最高优先级：如果检测到斑马线，无视路沿，直接引导过马路！
        if zebra_crossings:
            # 选取面积最大（最靠近我们）的斑马线
            target_zebra = max(zebra_crossings, key=lambda b: (b[2]-b[0])*(b[3]-b[1]))
            zx1, zy1, zx2, zy2 = map(int, target_zebra[:4])
            
            # 引导点设为斑马线正中心
            target_pt = (int((zx1 + zx2) / 2), int((zy1 + zy2) / 2))
            is_zebra_mode = True
            sys_msg = "SYS: Zebra Crossing Priority"
            sys_color = (255, 255, 0) # 斑马线模式用青黄色UI显示
            
        # 逻辑 A: 两边路沿都检测到了
        elif p_inner and p_outer:
            target_pt = (int((p_inner[0] + p_outer[0]) / 2), int((p_inner[1] + p_outer[1]) / 2))
            last_curb_layout = "inner_right" if p_inner[0] > p_outer[0] else "inner_left"
            
        # 逻辑 B: 只检测到内沿 (单边回退)
        elif p_inner:
            offset = -SAFE_OFFSET if last_curb_layout == "inner_right" else SAFE_OFFSET
            target_pt = (p_inner[0] + offset, p_inner[1])
            sys_msg = "SYS: Single-Boundary Fallback (Inner)"
                        
        # 逻辑 C: 只检测到外沿 (单边回退)
        elif p_outer:
            offset = SAFE_OFFSET if last_curb_layout == "inner_right" else -SAFE_OFFSET
            target_pt = (p_outer[0] + offset, p_outer[1])
            sys_msg = "SYS: Single-Boundary Fallback (Outer)"

        # 保底逻辑
        if not target_pt:
            target_pt = (width // 2, height // 2 + 100)
            
        if sys_msg:
            cv2.putText(frame, sys_msg, (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, sys_color, 2)

        # --- 核心算法 2：静态避障 (对斑马线上乱停的自行车也有效！) ---
        for obs in static_obs:
            p_obs = get_bottom_center(obs)
            if abs(p_obs[0] - target_pt[0]) < WARNING_ZONE and abs(p_obs[1] - target_pt[1]) < WARNING_ZONE:
                shift_dir = 1 if target_pt[0] > p_obs[0] else -1
                target_pt = (target_pt[0] + shift_dir * 100, target_pt[1])
                cv2.putText(frame, "SYS: Static Obstacle Avoidance", (30, 120), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        # --- 核心算法 3：动态时空预警 (红绿线切换) ---
        corridor_color = (0, 255, 0) 
        warning_msg = ""
        start_pt = (width // 2, height)
        
        for obs in dynamic_obs:
            p_obs = get_bottom_center(obs)
            if p_obs[1] > height // 2: 
                ratio = (p_obs[1] - target_pt[1]) / (start_pt[1] - target_pt[1] + 1e-5)
                line_x_at_obs = int(target_pt[0] + ratio * (start_pt[0] - target_pt[0]))
                
                if abs(p_obs[0] - line_x_at_obs) < WARNING_ZONE:
                    corridor_color = (0, 0, 255) # 危险：变红！
                    warning_msg = "[WARNING] MOVING OBSTACLE - STOP!"
                    break

        # ================= 画面可视化绘制 =================
        # 🌟 新增：如果是斑马线模式，框出斑马线的左右物理边缘
        if is_zebra_mode:
            # 用亮黄色高亮斑马线的左右两侧边界
            cv2.line(frame, (zx1, zy1), (zx1, zy2), (0, 255, 255), 4) # 左边缘
            cv2.line(frame, (zx2, zy1), (zx2, zy2), (0, 255, 255), 4) # 右边缘
            # 在顶部画个虚线或横线连接（可选，增加视觉框感）
            cv2.line(frame, (zx1, zy1), (zx2, zy1), (0, 255, 255), 2)
            cv2.line(frame, (zx1, zy2), (zx2, zy2), (0, 255, 255), 2)

        # 1. 绘制暗色的安全走廊区域
        overlay = frame.copy()
        pts = np.array([[start_pt[0]-100, start_pt[1]], 
                        [start_pt[0]+100, start_pt[1]], 
                        [target_pt[0]+50, target_pt[1]], 
                        [target_pt[0]-50, target_pt[1]]], np.int32)
        cv2.fillPoly(overlay, [pts], corridor_color)
        frame = cv2.addWeighted(overlay, 0.3, frame, 0.7, 0)
        
        # 2. 绘制中轴线
        cv2.line(frame, start_pt, target_pt, corridor_color, 8)
        
        # 3. 绘制内外沿基准点
        if p_inner and not is_zebra_mode: cv2.circle(frame, p_inner, 10, (255, 0, 0), -1) 
        if p_outer and not is_zebra_mode: cv2.circle(frame, p_outer, 10, (0, 165, 255), -1) 
        
        # 4. 绘制 HUD 报警信息
        if warning_msg:
            if frame_count % 10 > 3:
                cv2.putText(frame, warning_msg, (width//2 - 300, height//2), 
                            cv2.FONT_HERSHEY_DUPLEX, 1.5, (0, 0, 255), 4)
        else:
            cv2.putText(frame, "STATUS: PATH CLEAR", (30, 40), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        out.write(frame)

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"🎉 处理完成！请查看酷炫结果视频: {VIDEO_OUTPUT}")

if __name__ == '__main__':
    process_video()