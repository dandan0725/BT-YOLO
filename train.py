import warnings
warnings.filterwarnings('ignore')
from ultralytics import RTDETR

model_yaml_path = r'D:\xiaolunwen\ultralytics-main\yolov11\yolov11sbifpn.yaml'

data_yaml_path = r'D:\xiaolunwen\ultralytics-main\datasets\KITTI.yaml'

if __name__ == '__main__':
    model = RTDETR(model_yaml_path)
    results = model.train(data=data_yaml_path,
                          epochs=1,
                          # batch=16,
                          # seed=42,
                          # workers=0,
                          # device='0',
                          # project='runs/train',
                          # name='yolo11s-C3k2LCAA',
                          )



