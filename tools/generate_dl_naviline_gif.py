
import os
import sys
import cv2
import numpy as np
import torch
import torch.nn as nn
import argparse
from pathlib import Path
from tqdm import tqdm
import xml.etree.ElementTree as ET
from PIL import Image
from collections import deque

# Add project root to path
project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

from models.pidnet import get_pred_model

# Import 3D CNN model definition directly to avoid import issues
class NaviLineRegressor3D(nn.Module):
    def __init__(self, input_channels=1, seq_len=5):
        super(NaviLineRegressor3D, self).__init__()
        
        self.features = nn.Sequential(
            nn.Conv3d(input_channels, 16, kernel_size=(3, 3, 3), stride=(1, 2, 2), padding=(1, 1, 1)), 
            nn.BatchNorm3d(16),
            nn.ReLU(),
            nn.Conv3d(16, 32, kernel_size=(3, 3, 3), stride=(1, 2, 2), padding=(1, 1, 1)), 
            nn.BatchNorm3d(32),
            nn.ReLU(),
            nn.Conv3d(32, 64, kernel_size=(3, 3, 3), stride=(1, 2, 2), padding=(1, 1, 1)), 
            nn.BatchNorm3d(64),
            nn.ReLU(),
            nn.Conv3d(64, 128, kernel_size=(3, 3, 3), stride=(1, 2, 2), padding=(1, 1, 1)), 
            nn.BatchNorm3d(128),
            nn.ReLU(),
            nn.Conv3d(128, 256, kernel_size=(3, 3, 3), stride=(1, 2, 2), padding=(1, 1, 1)),
            nn.BatchNorm3d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool3d((1, 1, 1)) 
        )
        
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 2),
            nn.Sigmoid()
        )

    def forward(self, x):
        feat = self.features(x)
        coords = self.regressor(feat)
        return coords

# Color map for PIDNet visualization (BGR)
COLOR_MAP = {
    0: (128, 128, 128),    # 0: background - 灰色
    1: (0, 255, 0),        # 1: gross - 绿色
    2: (100, 200, 255),    # 2: harvest_area - 橙黄色
    3: (0, 0, 255),        # 3: obstacle - 红色
    4: (0, 255, 255),      # 4: person - 黄色
    5: (255, 100, 100),    # 5: tail_road - 蓝色
    6: (0, 200, 0),        # 6: unharvested_area - 深绿色
    7: (255, 0, 255),      # 7: vehicle - 品红色
}

def load_pidnet(model_path):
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

def load_naviline_model(model_path, seq_len=5):
    model = NaviLineRegressor3D(seq_len=seq_len)
    model.load_state_dict(torch.load(model_path, map_location='cpu'))
    model.eval()
    if torch.cuda.is_available():
        model = model.cuda()
    return model

def get_mask_and_pred(model, image_path):
    image = cv2.imread(str(image_path))
    if image is None:
        return None, None, None
    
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
    return mask, pred_resized, image

def predict_line_3d(naviline_model, mask_buffer, img_h):
    # mask_buffer is a deque of 5 masks
    # Each mask needs to be resized to 256x512
    input_h, input_w = 256, 512
    
    processed_masks = []
    for mask in mask_buffer:
        m_resized = cv2.resize(mask, (input_w, input_h), interpolation=cv2.INTER_NEAREST)
        processed_masks.append(m_resized)
        
    # Stack: (Seq_Len, H, W)
    masks_np = np.stack(processed_masks, axis=0)
    
    # Add dimensions: (1, 1, Seq_Len, H, W) for (B, C, D, H, W)
    masks_tensor = torch.from_numpy(masks_np).float() / 255.0
    masks_tensor = masks_tensor.unsqueeze(0).unsqueeze(0)
    
    if torch.cuda.is_available():
        masks_tensor = masks_tensor.cuda()
        
    with torch.no_grad():
        coords = naviline_model(masks_tensor)
        coords = coords.cpu().numpy()[0] # [x_top, x_bottom]
        
    # Convert back to original image coordinates (width is typically 1920)
    # We normalized by 512 width, but the output is 0-1 relative to image width
    # so we just multiply by original image width
    
    # But wait, original img width?
    # The mask was resized from original image.
    # So 0-1 coords correspond to original image width.
    
    # We need the width of the original mask/image to scale back
    # The buffer stores masks which are h x w. Let's get w from the last mask.
    orig_h, orig_w = mask_buffer[-1].shape
    
    x_top_norm, x_bottom_norm = coords
    
    x_top = int(x_top_norm * orig_w)
    x_bottom = int(x_bottom_norm * orig_w)
    
    return (x_top, 0), (x_bottom, img_h)

def parse_points(points_str):
    points = []
    for p in points_str.split(';'):
        x, y = map(float, p.split(','))
        points.append([x, y])
    return np.array(points)

def get_gt_line(xml_root, img_filename, height):
    img_name_no_ext = os.path.splitext(img_filename)[0]
    
    if not hasattr(get_gt_line, 'cache'):
         get_gt_line.cache = {}
         for img in xml_root.findall('image'):
             get_gt_line.cache[img.get('name')] = img
             
    img_elem = get_gt_line.cache.get(img_name_no_ext)
    if img_elem is None:
        return None
        
    polylines = img_elem.findall("polyline[@label='crop_row']")
    if not polylines:
        return None
    
    best_line = None
    max_len = 0
    
    for poly in polylines:
        points = parse_points(poly.get('points'))
        if len(points) < 2: continue
        
        length = np.linalg.norm(points[0] - points[-1])
        if length > max_len:
            max_len = length
            vx, vy, x0, y0 = cv2.fitLine(points.astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01)
            
            if abs(vy) < 1e-4: continue
            
            x_top = x0 + vx * (0 - y0) / vy
            x_bottom = x0 + vx * (height - y0) / vy
            best_line = ((int(x_top), 0), (int(x_bottom), height))
            
    return best_line

def draw_dashed_line(img, p1, p2, color, thickness=2, gap=10):
    dist = np.linalg.norm(np.array(p1) - np.array(p2))
    pts = []
    for i in np.arange(0, dist, gap):
        r = i / dist
        x = int((p1[0] * (1 - r) + p2[0] * r) + .5)
        y = int((p1[1] * (1 - r) + p2[1] * r) + .5)
        pts.append((x, y))
        
    for i in range(0, len(pts) - 1, 2):
        cv2.line(img, pts[i], pts[i+1], color, thickness)

def get_split_vis(h, w, line, pred_id, image, line_color=None):
    # Output image
    vis = image.copy()
    
    if line is None:
        # Fallback: Overlay pred_id directly if no line
        overlay = vis.copy()
        overlay[:] = (0, 0, 255) # Red (Others)
        overlay[pred_id == 6] = (0, 255, 0) # Green (Unharvested)
        
        cv2.addWeighted(overlay, 0.4, vis, 0.6, 0, vis)
        return vis
        
    p1, p2 = line
    # Create polygon for Left side
    # p1 is top (x, 0), p2 is bottom (x, h)
    pts = np.array([
        [0, 0],
        [p1[0], 0],
        [p2[0], h],
        [0, h]
    ], np.int32)
    
    mask_left = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask_left, [pts], 255)
    
    # Check which side has more unharvested (class 6) pixels
    unharvested_pixels = (pred_id == 6)
    count_left = np.count_nonzero(unharvested_pixels & (mask_left > 0))
    count_right = np.count_nonzero(unharvested_pixels & (mask_left == 0))
    
    overlay = vis.copy()
    if count_left > count_right:
        # Left is Unharvested (Green), Right is Others (Red)
        overlay[:] = (0, 0, 255) # Default Right Red
        overlay[mask_left > 0] = (0, 255, 0) # Left Green
    else:
        # Right is Unharvested (Green), Left is Others (Red)
        overlay[:] = (0, 255, 0) # Default Right Green
        overlay[mask_left > 0] = (0, 0, 255) # Left Red
        
    # Blend: 40% Overlay, 60% Original
    cv2.addWeighted(overlay, 0.4, vis, 0.6, 0, vis)
        
    # Draw the boundary line on top for clarity (after blending so it's sharp)
    if line_color:
        draw_dashed_line(vis, p1, p2, line_color, 20, 15)
        
    return vis

def generate_gif(args):
    # Load models
    print("Loading PIDNet...")
    pidnet = load_pidnet(args.pidnet_model)
    print("Loading NaviLineNet 3D...")
    navinet = load_naviline_model(args.naviline_model, seq_len=args.seq_len)
    
    # Parse XML
    print("Parsing XML...")
    tree = ET.parse(args.xml)
    xml_root = tree.getroot()
    
    # Get images
    image_files = sorted([f for f in os.listdir(args.img_dir) if f.endswith('.png') or f.endswith('.jpg')])
    
    if args.max_frames > 0:
        image_files = image_files[args.start_frame : args.start_frame + args.max_frames]
    
    frames = []
    mask_buffer = deque(maxlen=args.seq_len)
    
    for img_name in tqdm(image_files):
        img_path = os.path.join(args.img_dir, img_name)
        
        # 1. Inference
        mask, pred_id, image = get_mask_and_pred(pidnet, img_path)
        if mask is None:
            continue
            
        h, w = image.shape[:2]
        
        # Update buffer
        mask_buffer.append(mask)
        
        # If buffer not full, duplicate the first frame
        while len(mask_buffer) < args.seq_len:
            mask_buffer.appendleft(mask)
            
        # 2. Predict Line (3D)
        pred_p1, pred_p2 = predict_line_3d(navinet, mask_buffer, h)
        
        # 3. Get GT Line
        gt_line = get_gt_line(xml_root, img_name, h)
        
        # 4. Construct Visualization
        
        # TL: Original
        tl = image.copy()
        cv2.putText(tl, "Original", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)
        
        # TR: Overlay
        tr = image.copy()
        overlay = tr.copy()
        overlay[pred_id == 6] = [0, 255, 0] # Green
        cv2.addWeighted(overlay, 0.4, tr, 0.6, 0, tr)
        
        # Draw Unharvested Boundary Outline (Red Solid Line)
        # Use the binary mask to find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(tr, contours, -1, (0, 0, 255), 8) # Red, thickness 8
        
        # GT Line (Orange Dashed) - 加粗5倍，颜色更鲜艳
        if gt_line:
            draw_dashed_line(tr, gt_line[0], gt_line[1], (0, 140, 255), 20, 15)
            
        # Pred Line (Magenta Dashed) - 加粗5倍，颜色更鲜艳
        draw_dashed_line(tr, pred_p1, pred_p2, (255, 0, 255), 20, 15)
        
        cv2.putText(tr, "Pred (Magenta) vs GT (Orange)", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)

        # BL: GT Split (Green/Red)
        bl = get_split_vis(h, w, gt_line, pred_id, image, line_color=(0, 140, 255) if gt_line else None)
        cv2.putText(bl, "GT Boundary (Red/Green)", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)

        # BR: Pred Split (Green/Red)
        # Use predicted line to split
        # Reconstruct line tuple from points
        pred_line = (pred_p1, pred_p2)
        br = get_split_vis(h, w, pred_line, pred_id, image, line_color=(255, 0, 255))
        cv2.putText(br, "Pred Boundary (Red/Green)", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)
        
        # Combine
        top = np.hstack((tl, tr))
        bot = np.hstack((bl, br))
        combined = np.vstack((top, bot))
        
        # Resize for GIF
        scale = args.resize_width / combined.shape[1]
        new_w = args.resize_width
        new_h = int(combined.shape[0] * scale)
        combined_resized = cv2.resize(combined, (new_w, new_h))
        
        # Add frame name
        cv2.putText(combined_resized, img_name, (20, combined_resized.shape[0] - 20), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # Save Frame
        frame_out_path = os.path.join(args.out_dir, 'frames', img_name)
        cv2.imwrite(frame_out_path, combined_resized)
        
        frames.append(Image.fromarray(cv2.cvtColor(combined_resized, cv2.COLOR_BGR2RGB)))
        
    # Save GIF
    if frames:
        gif_path = os.path.join(args.out_dir, 'naviline_dl_3d.gif')
        frames[0].save(gif_path, save_all=True, append_images=frames[1:], duration=int(1000/args.fps), loop=0)
        print(f"GIF saved to {gif_path}")
    else:
        print("No frames generated.")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--img_dir', type=str, default='data/agriculture/JPEGImages')
    parser.add_argument('--xml', type=str, default='data/agriculture/JPEGImages/annotations.xml')
    parser.add_argument('--pidnet_model', type=str, default='/home/research/harvest_boundary_detection/PIDNet-main/output/geomamba_v13/best_model.pth')
    parser.add_argument('--naviline_model', type=str, default='output/naviline_model/best_naviline_model_3d.pth')
    parser.add_argument('--out_dir', type=str, default='vis_naviline_dl_gif_3d_long')
    parser.add_argument('--start_frame', type=int, default=0)
    parser.add_argument('--max_frames', type=int, default=100)
    parser.add_argument('--fps', type=int, default=10)
    parser.add_argument('--resize_width', type=int, default=1280)
    parser.add_argument('--seq_len', type=int, default=5)
    args = parser.parse_args()
    
    os.makedirs(os.path.join(args.out_dir, 'frames'), exist_ok=True)
    generate_gif(args)
