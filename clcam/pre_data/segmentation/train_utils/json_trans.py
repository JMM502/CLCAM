import os
import json
from PIL import Image, ImageDraw

# 读取 COCO 格式的标注文件
json_path = "D:\\Unetegmentation\\train\\_annotations.coco.json"
image_dir = "D:\\Unetegmentation\\train"  # 原始图像所在文件夹
mask_dir = os.path.join(image_dir, "masks")  # 保存掩码图像的文件夹

# 创建保存掩码图像的文件夹
if not os.path.exists(mask_dir):
    os.makedirs(mask_dir)

# 读取COCO格式标注文件
with open(json_path, 'r') as f:
    coco_data = json.load(f)

# 获取每个图像的详细信息
images_info = {img['id']: img for img in coco_data['images']}

# 遍历标注文件中的每个对象，生成对应的掩码
for image_info in coco_data['images']:
    image_id = image_info['id']
    image_name = image_info['file_name']
    image_path = os.path.join(image_dir, image_name)

    # 打开原始图像以获取其大小
    if not os.path.exists(image_path):
        print(f"Image {image_name} not found, skipping.")
        continue
    with Image.open(image_path) as img:
        image_width, image_height = img.size

    # 创建一个空白的掩码图像，初始为黑色（值为0）
    mask = Image.new('L', (image_width, image_height), 0)
    draw = ImageDraw.Draw(mask)

    # 遍历所有的标注，找到对应 image_id 的标注
    for annotation in coco_data['annotations']:
        if annotation['image_id'] == image_id:
            # 如果标注为多边形格式
            for polygons in annotation['segmentation']:
                # 提取多边形顶点坐标
                polygon_points = [(polygons[i], polygons[i+1]) for i in range(0, len(polygons), 2)]

                # 在掩码图像上绘制对象，使用白色填充（值为255）
                draw.polygon(polygon_points, outline=255, fill=255)

    # 保存生成的掩码图像，以原始图像文件名为基础保存
    mask_name = f"mask_{os.path.splitext(image_name)[0]}.png"
    mask_path = os.path.join(mask_dir, mask_name)
    mask.save(mask_path)

    print(f"Saved mask for {image_name} as {mask_name}")

print(f"所有掩码图像已保存在 {mask_dir}")
