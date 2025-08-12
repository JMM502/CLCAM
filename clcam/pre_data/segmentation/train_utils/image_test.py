import os
from PIL import Image

def delete_corrupted_images(folder_path):
    """
    检查指定目录及其子目录中的图片文件是否损坏，如果损坏则删除。
    :param folder_path: 需要检查的根文件夹路径
    """
    for root, _, files in os.walk(folder_path):
        for filename in files:
            file_path = os.path.join(root, filename)

            try:
                # 尝试打开图片文件
                with Image.open(file_path) as img:
                    img.verify()  # 验证图片文件的完整性
            except (IOError, SyntaxError):
                print(f"{file_path} is corrupted and will be deleted.")
                # 检查文件是否存在，然后删除
                if os.path.exists(file_path):
                    os.remove(file_path)

# 主程序入口
if __name__ == "__main__":
    # 根文件夹路径
    folder_path = "D:\\day3\\valid\\short\\original"
    delete_corrupted_images(folder_path)
