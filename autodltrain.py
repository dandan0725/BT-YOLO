import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO

model_yaml_path = '/root/autodl-tmp/project/ultralytics/cfg/models/v5/yolov5s.yaml'
# model_yaml_path = '/root/autodl-tmp/project/ultralytics/cfg/models/v8/yolov8.yaml'
# model_yaml_path = '/root/autodl-tmp/project/ultralytics/cfg/models/v5/yolov5.yaml'

data_yaml_path = '/root/autodl-tmp/project/datasets/KITTI.yaml'

if __name__ == '__main__':
    model = YOLO(model_yaml_path)
    results = model.train(data=data_yaml_path,
                          epochs=200,
                          batch=16,
                          device='0',
                          project='runs/train',
                          name='YOLOv5s-Final',
                          )


