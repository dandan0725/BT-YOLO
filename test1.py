from ultralytics import YOLO

# Load a model
# model = YOLO('yolov8m.pt')  # load an official model
# model = YOLO(r'/root/autodl-tmp/project/runs/train/PSASELA-AITL/weights/best.pt')
model = YOLO(r'/root/autodl-tmp/project/runs/train/AITL-BiFormerBlock-C3k2CSPHet/weights/best.pt')# load a custom model
data_yaml_path = r'/root/autodl-tmp/project/datasets/KITTI.yaml'

# Validate the model
metrics = model.val(split='test')  # no arguments needed, dataset and settings remembered
metrics.box.map  # map50-95
metrics.box.map50  # map50
metrics.box.map75  # map75
metrics.box.maps  # a list contains map50-95 of each category

# from ultralytics import YOLO
#
# if __name__ == '__main__':
#     # Load a model
#     model = YOLO(r'D:\xiaolunwen\ultralytics-main\yolov11\yolo11s1.yaml')  # 这里放你的模型文件地址
#     model.info()


