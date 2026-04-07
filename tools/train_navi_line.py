
import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import cv2
import numpy as np
from pathlib import Path
import argparse
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import re

# Define the 3D CNN Model
class NaviLineRegressor3D(nn.Module):
    def __init__(self, input_channels=1, seq_len=5):
        super(NaviLineRegressor3D, self).__init__()
        
        # Input is a sequence of binary masks: (Batch, Channels, Depth/Time, Height, Width)
        # e.g., (B, 1, 5, 256, 512)从
        
        self.features = nn.Sequential(
            # Conv 1: Temporal stride 1, Spatial stride 2
            nn.Conv3d(input_channels, 16, kernel_size=(3, 3, 3), stride=(1, 2, 2), padding=(1, 1, 1)), 
            nn.BatchNorm3d(16),
            nn.ReLU(),
            
            # Conv 2
            nn.Conv3d(16, 32, kernel_size=(3, 3, 3), stride=(1, 2, 2), padding=(1, 1, 1)), 
            nn.BatchNorm3d(32),
            nn.ReLU(),
            
            # Conv 3
            nn.Conv3d(32, 64, kernel_size=(3, 3, 3), stride=(1, 2, 2), padding=(1, 1, 1)), 
            nn.BatchNorm3d(64),
            nn.ReLU(),
            
            # Conv 4
            nn.Conv3d(64, 128, kernel_size=(3, 3, 3), stride=(1, 2, 2), padding=(1, 1, 1)), 
            nn.BatchNorm3d(128),
            nn.ReLU(),
            
            # Conv 5
            nn.Conv3d(128, 256, kernel_size=(3, 3, 3), stride=(1, 2, 2), padding=(1, 1, 1)),
            nn.BatchNorm3d(256),
            nn.ReLU(),
            
            # Global Average Pooling (aggregates both spatial and temporal dims)
            nn.AdaptiveAvgPool3d((1, 1, 1)) 
        )
        
        # Regressor Head
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 2), # Output: [x_top, x_bottom]
            nn.Sigmoid()      # Ensure output is in [0, 1]
        )

    def forward(self, x):
        # x shape: (B, C, D, H, W)
        feat = self.features(x)
        coords = self.regressor(feat)
        return coords

# Define Sequence Dataset
class NaviLineDataset(Dataset):
    def __init__(self, json_path, transform=None, img_size=(256, 512), seq_len=5):
        with open(json_path, 'r') as f:
            self.data = json.load(f)
        
        # Sort by original image path to ensure temporal order
        # Assuming filename contains frame number like 'frame_000100.png'
        self.data.sort(key=lambda x: x['original_image'])
        
        self.transform = transform
        self.img_size = img_size # (h, w)
        self.seq_len = seq_len
        
    def __len__(self):
        return len(self.data)
    
    def _get_frame_num(self, path):
        match = re.search(r'frame_(\d+)', path)
        if match:
            return int(match.group(1))
        return -1

    def __getitem__(self, idx):
        # We need to retrieve a sequence of length seq_len ending at idx
        # Sequence: [t-(seq_len-1), ..., t-1, t]
        
        target_item = self.data[idx]
        target_frame_num = self._get_frame_num(target_item['original_image'])
        
        masks = []
        
        # Collect frames backwards
        for i in range(self.seq_len):
            curr_idx = idx - (self.seq_len - 1 - i) # Start from past, move to current
            
            # Handle boundary conditions and continuity
            if curr_idx < 0:
                # If index is negative, pad with the first frame of the sequence (or the current index 0)
                curr_idx = 0
            
            curr_item = self.data[curr_idx]
            curr_frame_num = self._get_frame_num(curr_item['original_image'])
            
            # Check for large frame jumps (scene cuts or discontinuous sampling)
            # If the gap is too large relative to expected step, repeat the target frame or use current valid frame
            # Here we just assume if it's within a reasonable range it's the same video.
            # If we detect a break, we pad with the oldest valid frame in our constructed buffer so far, 
            # or just repeat the target frame if we are at the very beginning.
            
            # Simple approach: Load the mask at curr_idx
            mask = cv2.imread(curr_item['mask_path'], cv2.IMREAD_GRAYSCALE)
            mask_resized = cv2.resize(mask, (self.img_size[1], self.img_size[0]), interpolation=cv2.INTER_NEAREST)
            masks.append(mask_resized)

        # Stack masks along a new depth dimension
        # Result shape: (Seq_Len, H, W)
        masks_np = np.stack(masks, axis=0)
        
        # Add channel dimension and normalize: (1, Seq_Len, H, W)
        # PyTorch Conv3d expects (N, C, D, H, W), so here we produce (C, D, H, W)
        masks_tensor = torch.from_numpy(masks_np).float() / 255.0
        masks_tensor = masks_tensor.unsqueeze(0) 
        
        # Label: [x_top, x_bottom] of the TARGET frame (the last one in sequence)
        label = target_item['label']
        target = torch.tensor([label['x_top'], label['x_bottom']], dtype=torch.float32)
        
        return masks_tensor, target

def train(args):
    # Parameters
    IMG_HEIGHT = 256
    IMG_WIDTH = 512
    BATCH_SIZE = 16 # Reduced batch size for 3D CNN memory
    LEARNING_RATE = 1e-3
    EPOCHS = 100
    SEQ_LEN = 5 # Temporal sequence length
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Model: 3D CNN with Sequence Length {SEQ_LEN}")
    
    # Dataset
    full_dataset = NaviLineDataset(
        os.path.join(args.data_dir, 'dataset.json'), 
        img_size=(IMG_HEIGHT, IMG_WIDTH),
        seq_len=SEQ_LEN
    )
    
    # Split Train/Val
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(full_dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
    
    print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
    
    # Model
    model = NaviLineRegressor3D(seq_len=SEQ_LEN).to(device)
    
    # Loss and Optimizer
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10, verbose=True)
    
    # Training Loop
    best_val_loss = float('inf')
    history = {'train_loss': [], 'val_loss': []}
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0
        
        for masks, targets in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Train]"):
            masks, targets = masks.to(device), targets.to(device)
            
            optimizer.zero_grad()
            outputs = model(masks)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * masks.size(0)
            
        train_loss /= len(train_dataset)
        
        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for masks, targets in val_loader:
                masks, targets = masks.to(device), targets.to(device)
                outputs = model(masks)
                loss = criterion(outputs, targets)
                val_loss += loss.item() * masks.size(0)
        
        val_loss /= len(val_dataset)
        
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        
        print(f"Epoch {epoch+1}: Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")
        
        scheduler.step(val_loss)
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), os.path.join(args.output_dir, 'best_naviline_model_3d.pth'))
            print("Saved best model.")
            
        # Save latest
        torch.save(model.state_dict(), os.path.join(args.output_dir, 'latest_naviline_model_3d.pth'))
        
    # Plot history
    plt.figure()
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    plt.title('3D CNN Training Loss')
    plt.legend()
    plt.savefig(os.path.join(args.output_dir, 'loss_history_3d.png'))
    print("Training finished.")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='data/navi_line_dataset')
    parser.add_argument('--output_dir', type=str, default='output/naviline_model')
    args = parser.parse_args()
    
    train(args)
