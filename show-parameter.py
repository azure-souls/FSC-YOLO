from ultralytics import YOLO
import warnings
warnings.filterwarnings('ignore')

if __name__ == '__main__':
    # 加载你的模型配置文件（和训练时一样）
    model = YOLO('E:/true_world/Blind_Nav/FCS_YOLO_34-baseline+afpn/weights/best.pt')  
    
    # ===================== 你要的第一行数据：模型摘要 =====================
    model.info()  # 直接打印：层数、参数量、GFLOPs
    
    # ===================== 你要的第二行数据：推理速度 =====================
    # 随机传入一张图片（自动生成，不用真图片），测速
    model('E:/true_world/yolo_dataset/images/train/00001.jpg')  



