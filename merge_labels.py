import os
import glob

# ================= 配置区域 =================
# 把你需要修改的标签文件夹路径都写进来（真实和仿真的 train/val 都要改）
LABEL_DIRS = [

    'E:/simulation_dataset/yolo_dataset/labels/train',
    'E:/simulation_dataset/yolo_dataset/labels/val' # 如果仿真数据里也标了路灯，也要加上这行
]

OLD_ID = '10'  # 原来的 street_lamp 的 ID
NEW_ID = '3'   # 目标 pole 的 ID
# ==========================================

def merge_classes():
    modified_files_count = 0
    total_replaced_lines = 0

    for label_dir in LABEL_DIRS:
        if not os.path.exists(label_dir):
            print(f"⚠️ 找不到文件夹: {label_dir}")
            continue
            
        txt_files = glob.glob(os.path.join(label_dir, '*.txt'))
        
        for txt_file in txt_files:
            with open(txt_file, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            
            new_lines = []
            file_modified = False
            
            for line in lines:
                parts = line.strip().split()
                if not parts:
                    continue
                
                # 如果这一行的开头是 10 (street_lamp)
                if parts[0] == OLD_ID:
                    parts[0] = NEW_ID  # 改成 3 (pole)
                    new_line = ' '.join(parts) + '\n'
                    new_lines.append(new_line)
                    file_modified = True
                    total_replaced_lines += 1
                else:
                    new_lines.append(line)
            
            # 如果文件有改动，就覆写回去
            if file_modified:
                with open(txt_file, 'w', encoding='utf-8') as f:
                    f.writelines(new_lines)
                modified_files_count += 1

    print("-" * 30)
    print(f"✅ 合并完成！")
    print(f"📄 共修改了 {modified_files_count} 个 txt 文件。")
    print(f"🔄 共把 {total_replaced_lines} 个 'street_lamp' 成功转换为了 'pole'！")

if __name__ == '__main__':
    merge_classes()