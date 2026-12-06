from ultralytics import YOLO

model = YOLO("/root/autodl-tmp/project/runs/train/AITL-BiFormerBlock-TirPAN/weights/best.pt")
model.predict(source="/root/autodl-tmp/project/datasets/KITTI/valid/images", save=True, save_conf=True, save_txt=True, name='ours')

# source后为要预测的图片数据集的的路径
# save=True为保存预测结果
# save_conf=True为保存坐标信息
# save_txt=True为保存txt结果，但是yolov8本身当图片中预测不到异物时，不产生txt文件
