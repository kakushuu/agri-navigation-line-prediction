
import os
import sys
import cv2
import numpy as np
import torch
import xml.etree.ElementTree as ET
from pathlib import Path
from tqdm import tqdm
import json
import argparse

# Add project root to path
project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

from models.pidnet import get_pred_model

def load_model(model_path):
    class Config:
        def __init__(self):
            self.MODEL = type('MODEL', (), {
                'NAME': 'pidnet_small',
                'NUM_OUTPUTS': 2,
                'EXTRA': {'STEM_CHANNELS': 32}
            })()
            self.DATASET = type('DATASET', (), {'NUM_CLASSES': 8})()
    
    cfg = Config()
    model = get_pred_model(cfg.MODEL.NAME, cfg.DATASET.NUM_CLASSES)
    
    checkpoint = torch.load(model_path, map_location='cpu')
    state_dict = checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint
    new_state_dict = {k.replace('model.', ''): v for k, v in state_dict.items()}
    
    model.load_state_dict(new_state_dict, strict=False)
    model.eval()
    
    if torch.cuda.is_available():
        model = model.cuda()
    
    return model

def get_mask(model, img_path):
    image = cv2.imread(str(img_path))
    if image is None:
        return None
    
    h, w = image.shape[:2]
    
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image_normalized = image_rgb.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    image_normalized = (image_normalized - mean) / std
    
    new_h = (h // 16) * 16 if (h // 16) * 16 > 0 else 16
    new_w = (w // 16) * 16 if (w // 16) * 16 > 0 else 16
    
    image_resized = cv2.resize(image_normalized, (new_w, new_h))
    image_tensor = torch.from_numpy(image_resized.transpose(2, 0, 1)).float().unsqueeze(0)
    
    if torch.cuda.is_available():
        image_tensor = image_tensor.cuda()
    
    with torch.no_grad():
        output = model(image_tensor)
        if isinstance(output, (list, tuple)):
            output = output[0]
        pred = output.argmax(dim=1).squeeze(0).cpu().numpy()
    
    pred_resized = cv2.resize(pred.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    
    # Extract unharvested area (Class 6)
    mask = (pred_resized == 6).astype(np.uint8) * 255
    return mask

def parse_points(points_str):
    points = []
    for p in points_str.split(';'):
        x, y = map(float, p.split(','))
        points.append([x, y])
    return np.array(points)

def line_intersection(p1, p2, y_val):
    # Line passing through p1 and p2, find x at y=y_val
    x1, y1 = p1
    x2, y2 = p2
    
    if abs(y2 - y1) < 1e-6:
        return None
    
    m = (x2 - x1) / (y2 - y1)
    x = x1 + m * (y_val - y1)
    return x

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--xml', type=str, default='data/agriculture/JPEGImages/annotations.xml')
    parser.add_argument('--img_dir', type=str, default='data/agriculture/JPEGImages')
    parser.add_argument('--model', type=str, default='output/agriculture/agriculture/pidnet_small_agriculture/best.pt')
    parser.add_argument('--out_dir', type=str, default='data/navi_line_dataset')
    args = parser.parse_args()
    
    # Setup directories
    out_mask_dir = os.path.join(args.out_dir, 'masks')
    os.makedirs(out_mask_dir, exist_ok=True)
    
    # Load model
    print("Loading PIDNet model...")
    model = load_model(args.model)
    
    # Parse XML
    print("Parsing XML...")
    tree = ET.parse(args.xml)
    root = tree.getroot()
    
    dataset_metadata = []
    
    images = root.findall('image')
    print(f"Found {len(images)} images in XML.")
    
    for img_elem in tqdm(images):
        img_name = img_elem.get('name')
        img_id = img_elem.get('id')
        width = int(img_elem.get('width'))
        height = int(img_elem.get('height'))
        
        # Check if file exists (XML name usually doesn't have extension, but file does)
        img_filename = img_name + ".png" # Assuming png based on previous context
        img_path = os.path.join(args.img_dir, img_filename)
        
        if not os.path.exists(img_path):
            # Try jpg
            img_filename = img_name + ".jpg"
            img_path = os.path.join(args.img_dir, img_filename)
            if not os.path.exists(img_path):
                continue

        # Find crop_row annotations
        polylines = img_elem.findall("polyline[@label='crop_row']")
        if not polylines:
            continue
            
        # Generate Mask
        mask = get_mask(model, img_path)
        if mask is None:
            continue
            
        # Find contours for distance calculation
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        best_line_params = None
        min_dist = float('inf')
        
        # Process polylines to find the one closest to the mask boundary
        for poly in polylines:
            points_str = poly.get('points')
            points = parse_points(points_str)
            
            if len(points) < 2:
                continue
                
            # Calculate distance to contour
            # Sample points along the line
            if contours:
                total_dist = 0
                count = 0
                # Sample 10 points
                for i in range(10):
                    t = i / 9.0
                    p_sample = points[0] * (1-t) + points[-1] * t
                    # Distance to nearest contour point
                    d = cv2.pointPolygonTest(contours[0], (float(p_sample[0]), float(p_sample[1])), True)
                    # pointPolygonTest returns positive inside, negative outside. We want closest to boundary (0).
                    total_dist += abs(d)
                    count += 1
                avg_dist = total_dist / count if count > 0 else float('inf')
            else:
                avg_dist = float('inf')
            
            # We want the line that is CLOSEST to the boundary.
            # Ideally, the navigation line IS the boundary.
            
            if avg_dist < min_dist:
                min_dist = avg_dist
                # Fit line to points to be robust
                # PCA or simple least squares? 
                # Points are [x, y].
                # Fit x = my + c
                vx, vy, x0, y0 = cv2.fitLine(points.astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01)
                
                # We need x at y=0 and y=height
                # Line eq: (x - x0)/vx = (y - y0)/vy
                # x = x0 + vx * (y - y0) / vy
                
                if abs(vy) < 1e-4: # Horizontal line, skip
                    continue
                    
                x_top = x0 + vx * (0 - y0) / vy
                x_bottom = x0 + vx * (height - y0) / vy
                
                best_line_params = {
                    'x_top': float(x_top) / width,
                    'x_bottom': float(x_bottom) / width
                }
        
        if best_line_params:
            # Save mask
            mask_filename = f"{img_name}_mask.png"
            mask_path = os.path.join(out_mask_dir, mask_filename)
            cv2.imwrite(mask_path, mask)
            
            dataset_metadata.append({
                'mask_path': mask_path,
                'label': best_line_params,
                'original_image': img_path
            })
            
    # Save metadata
    with open(os.path.join(args.out_dir, 'dataset.json'), 'w') as f:
        json.dump(dataset_metadata, f, indent=2)
        
    print(f"Dataset generated with {len(dataset_metadata)} samples.")

if __name__ == '__main__':
    main()

