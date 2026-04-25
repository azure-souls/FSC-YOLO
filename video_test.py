import cv2
import numpy as np
from ultralytics import YOLO

# ================= 配置区域 =================
MODEL_PATH = 'runs/detect/Sim_to_Real_Mixed_2/weights/best.pt' # 替换为你最强的混合训练模型
VIDEO_INPUT = '03.mp4'   # 你的实拍测试视频
VIDEO_OUTPUT = '333474747474.mp4' # 输出的炫酷效果视频

# 类别映射 (根据你的 data.yaml)
CLS_ROAD_CURB = 0
CLS_INNER_CURB = 1
CLS_PEDESTRIAN = 2
CLS_POLE = 3
CLS_CAR = 5
CLS_TRASH_CAN = 8

# 算法超参数
SAFE_OFFSET = 250  # 单边回退机制的默认走廊宽度（像素）
WARNING_ZONE = 150 # 碰撞预警的横向敏感宽度（像素）
# ==========================================

def get_bottom_center(box):
    """获取边界框的底部中心点 (代表物体与地面的接触点)"""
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
    
    # 记忆变量，用于单边回退时的方向判断
    last_curb_layout = "inner_right" # 默认内沿在右侧
    
    print("🎥 开始处理视频并提取安全拓扑走廊...")
    frame_count = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        frame_count += 1
        results = model.predict(frame, conf=0.35, verbose=False)[0]
        
        inner_curbs, road_curbs = [], []
        dynamic_obs, static_obs = [], []
        
        # 1. 解析所有检测框
        for box in results.boxes.data:
            cls_id = int(box[5])
            if cls_id == CLS_INNER_CURB:
                inner_curbs.append(box)
            elif cls_id == CLS_ROAD_CURB:
                road_curbs.append(box)
            elif cls_id in [CLS_PEDESTRIAN, CLS_CAR]:
                dynamic_obs.append(box)
            elif cls_id in [CLS_POLE, CLS_TRASH_CAN]:
                static_obs.append(box)
                
        # --- 核心算法 1：计算基准引导点 (结合单边回退机制) ---
        target_pt = None
        p_inner, p_outer = None, None
        
        # 获取最靠近下方的路沿点（作为当前最相关的路沿）
        if inner_curbs:
            p_inner = max([get_bottom_center(b) for b in inner_curbs], key=lambda p: p[1])
        if road_curbs:
            p_outer = max([get_bottom_center(b) for b in road_curbs], key=lambda p: p[1])

        # 逻辑 A: 两边都检测到了 (完美情况)
        if p_inner and p_outer:
            target_pt = (int((p_inner[0] + p_outer[0]) / 2), int((p_inner[1] + p_outer[1]) / 2))
            last_curb_layout = "inner_right" if p_inner[0] > p_outer[0] else "inner_left"
            
        # 逻辑 B: 只检测到内沿 (触发单边回退)
        elif p_inner:
            offset = -SAFE_OFFSET if last_curb_layout == "inner_right" else SAFE_OFFSET
            target_pt = (p_inner[0] + offset, p_inner[1])
            cv2.putText(frame, "SYS: Single-Boundary Fallback (Inner)", (30, 80), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 200, 0), 2)
                        
        # 逻辑 C: 只检测到外沿 (触发单边回退)
        elif p_outer:
            offset = SAFE_OFFSET if last_curb_layout == "inner_right" else -SAFE_OFFSET
            target_pt = (p_outer[0] + offset, p_outer[1])
            cv2.putText(frame, "SYS: Single-Boundary Fallback (Outer)", (30, 80), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 200, 0), 2)

        # 如果连单边都没有，保持上一帧的方向（这里简化为直行）
        if not target_pt:
            target_pt = (width // 2, height // 2 + 100)
            
        # --- 核心算法 2：静态避障 (动态锚点偏移) ---
        for obs in static_obs:
            p_obs = get_bottom_center(obs)
            # 如果静态障碍物刚好在我们的目标引导点附近
            if abs(p_obs[0] - target_pt[0]) < WARNING_ZONE and abs(p_obs[1] - target_pt[1]) < WARNING_ZONE:
                # 强制将引导点偏移
                shift_dir = 1 if target_pt[0] > p_obs[0] else -1
                target_pt = (target_pt[0] + shift_dir * 100, target_pt[1])
                cv2.putText(frame, "SYS: Static Obstacle Avoidance", (30, 120), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        # # --- 核心算法 3：动态时空预警 (红绿线切换) ---
        # corridor_color = (0, 255, 0) # 默认安全：绿色
        # warning_msg = ""
        
        # # 提取当前视野的底部正中央作为盲人的起始点
        # start_pt = (width // 2, height)
        
        # for obs in dynamic_obs:
        #     p_obs = get_bottom_center(obs)
        #     # 计算动态物体与我们安全中轴线的横向距离
        #     # 简化版判断：如果行人在画面中下部，且靠近中轴线
        #     if p_obs[1] > height // 2: 
        #         # 简单线性插值估算线上的 X 坐标
        #         ratio = (p_obs[1] - target_pt[1]) / (start_pt[1] - target_pt[1] + 1e-5)
        #         line_x_at_obs = int(target_pt[0] + ratio * (start_pt[0] - target_pt[0]))
                
        #         if abs(p_obs[0] - line_x_at_obs) < WARNING_ZONE:
        #             corridor_color = (0, 0, 255) # 危险：变红！
        #             warning_msg = "[WARNING] MOVING OBSTACLE - STOP!"
        #             break # 只要有一个危险就报警


# --- 核心算法 3：全局碰撞与近场紧急预警 (红绿线切换) ---
        corridor_color = (0, 255, 0) 
        warning_msg = ""
        start_pt = (width // 2, height)
        CRITICAL_Y = int(height * 0.65) # 🌟 新增：近场生死线（画面靠下的 35% 区域）
        
        # 把所有的动态障碍物和静态障碍物都拿来做碰撞测算
        for obs in dynamic_obs + static_obs:
            p_obs = get_bottom_center(obs)
            cls_id = int(obs[5])
            
            # 只要物体进入了画面中下部
            if p_obs[1] > height // 2: 
                # 估算物体所在 y 轴高度对应的“绿线中轴 x 坐标”
                ratio = (p_obs[1] - target_pt[1]) / (start_pt[1] - target_pt[1] + 1e-5)
                line_x_at_obs = int(target_pt[0] + ratio * (start_pt[0] - target_pt[0]))
                
                # 如果这个物体“踩”在了我们的通道上
                if abs(p_obs[0] - line_x_at_obs) < WARNING_ZONE:
                    
                    # 触发红线警报的两个条件：
                    # 1. 是动态物体（人/车），只要在路中间，多远都报警
                    # 2. 是静态物体（柱子/垃圾桶），不仅在路中间，而且已经逼近到“近场生死线（CRITICAL_Y）”
                    if cls_id in [CLS_PEDESTRIAN, CLS_CAR] or p_obs[1] > CRITICAL_Y:
                        corridor_color = (0, 0, 255) # 危险：变红！
                        warning_msg = "[WARNING] COLLISION ALERT - STOP!"
                        break # 一旦发现危险，立刻切红线并跳出检测
        # ================= 画面可视化绘制 =================
        # 1. 绘制暗色的安全走廊区域 (酷炫的半透明遮罩)
        overlay = frame.copy()
        pts = np.array([[start_pt[0]-100, start_pt[1]], 
                        [start_pt[0]+100, start_pt[1]], 
                        [target_pt[0]+50, target_pt[1]], 
                        [target_pt[0]-50, target_pt[1]]], np.int32)
        cv2.fillPoly(overlay, [pts], corridor_color)
        frame = cv2.addWeighted(overlay, 0.3, frame, 0.7, 0)
        
        # 2. 绘制中轴线
        cv2.line(frame, start_pt, target_pt, corridor_color, 8)
        
        # 3. 绘制内外沿基准点 (用于展示检测效果)
        if p_inner: cv2.circle(frame, p_inner, 10, (255, 0, 0), -1) # 内沿蓝点
        if p_outer: cv2.circle(frame, p_outer, 10, (0, 165, 255), -1) # 外沿橙点
        
        # 4. 绘制 HUD 报警信息
        if warning_msg:
            # 闪烁效果
            if frame_count % 10 > 3:
                cv2.putText(frame, warning_msg, (width//2 - 300, height//2), 
                            cv2.FONT_HERSHEY_DUPLEX, 1.5, (0, 0, 255), 4)
        else:
            cv2.putText(frame, "STATUS: PATH CLEAR", (30, 40), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        out.write(frame)
        # 如果你想边跑边看，可以取消下面两行的注释：
        # cv2.imshow('Safe Corridor System', cv2.resize(frame, (1024, 576)))
        # if cv2.waitKey(1) == ord('q'): break

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"🎉 处理完成！请查看酷炫结果视频: {VIDEO_OUTPUT}")

if __name__ == '__main__':
    process_video()