from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer
import torch
import torchvision.transforms.functional as F
import yaml
import os
import gc # Garbage Collector for memory cleanup

# ==================================================================================
# 🟢 USER CONFIGURATION
# ==================================================================================
DATASET_PATH = r"C:\Users\kadal\Documents\all_data\Data"

CLASS_NAMES = {
    0: 'bib',
    1: 'person'
}
# ==================================================================================

# ----------------------------------------------------------------------------------
# 🔧 CUSTOM TRAINER CLASS (The Fix)
# ----------------------------------------------------------------------------------
class GrayscaleTrainer(DetectionTrainer):
    """
    A Custom Trainer that overrides the preprocessing step.
    This is safer than callbacks because 'preprocess_batch' guarantees access to the images.
    """
    def preprocess_batch(self, batch):
        # 1. Run standard YOLO preprocessing (normalizes, moves to GPU, etc.)
        batch = super().preprocess_batch(batch)
        
        # 2. Apply Grayscale Conversion Logic
        # batch['img'] is the tensor of images (Batch_Size, 3, Height, Width)
        # We convert to gray (1 channel) and repeat 3 times to simulate RGB
        gray_imgs = F.rgb_to_grayscale(batch['img'], num_output_channels=1)
        batch['img'] = gray_imgs.repeat(1, 3, 1, 1)
        
        return batch

# ----------------------------------------------------------------------------------

def create_dataset_yaml():
    config = {
        'path': DATASET_PATH,
        'train': 'train',
        'val': 'val',
        'test': 'test',
        'names': CLASS_NAMES
    }
    with open('dataset.yaml', 'w') as f:
        yaml.dump(config, f, sort_keys=False)
    print(f"✅ Generated dataset.yaml pointing to: {DATASET_PATH}")

def cleanup_gpu():
    """Forces the GPU to release memory between training sessions"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    gc.collect()
    print("🧹 GPU Memory Cleaned")

def train_specific_model(model_weights, run_name):
    print(f"\n{'='*20} STARTING TRAINING: {model_weights} ({run_name}) {'='*20}\n")
    
    # Define Hyperparameters
    hyperparams = {
        'model': model_weights,
        'data': 'dataset.yaml',
        'epochs': 100,
        'imgsz': 640,
        'batch': 16, # Adjust to 8 or 4 if you run out of GPU memory
        'patience': 20,
        'save': True,
        'device': 0,
        'workers': 4,
        'project': 'yolo_grayscale_project',
        'name': run_name,
        
        # Aggressive Augmentations
        'degrees': 25.0,      'translate': 0.2,     'scale': 0.6,
        'shear': 5.0,         'perspective': 0.0005,'flipud': 0.5,
        'fliplr': 0.5,        'mosaic': 1.0,        'mixup': 0.2,
        'hsv_h': 0.015,       'hsv_s': 0.7,         'hsv_v': 0.4,
        'copy_paste': 0.3,    'auto_augment': 'randaugment', 'erasing': 0.4,
    }

    # Initialize our Custom Grayscale Trainer
    trainer = GrayscaleTrainer(overrides=hyperparams)
    
    # Start Training
    try:
        trainer.train()
    except Exception as e:
        print(f"❌ Error during training {run_name}: {e}")
    finally:
        # Detach trainer to free memory
        del trainer
        cleanup_gpu()
    
    print(f"\n{'='*20} FINISHED: {run_name} {'='*20}\n")

if __name__ == '__main__':
    create_dataset_yaml()

    if torch.cuda.is_available():
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("WARNING: Using CPU. Training will be slow.")

    # Task 1: Train YOLOv8
    train_specific_model('yolov8n.pt', 'robust_gray_v8')
    
    # Clean again just to be safe
    cleanup_gpu()

    # Task 2: Train YOLOv11
    train_specific_model('yolo11n.pt', 'robust_gray_v11')