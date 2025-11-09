#!/usr/bin/env python3
"""
Quick test to see RAW VLA outputs without Isaac Sim overhead
"""

import torch
import numpy as np
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from PIL import Image
import torchvision.transforms as transforms

def test_vla_raw():
    """Test VLA model with different prompts and see raw outputs"""
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Load model
    try:
        model = SmolVLAPolicy.from_pretrained("./smolvla_model")
        model = model.to(device)
        model.eval()
        print("✅ SmolVLA loaded successfully")
        
        # Initialize normalization stats (same as in main script)
        if hasattr(model, 'normalize_inputs') and hasattr(model.normalize_inputs, 'buffer_observation_state'):
            state_mean = getattr(model.normalize_inputs.buffer_observation_state, 'mean', None)
            if state_mean is not None and torch.isinf(state_mean).any():
                print("🔧 Initializing normalization stats...")
                state_dim = 6
                action_dim = 6
                
                state_mean = torch.zeros(state_dim, device=device, dtype=torch.float32)
                state_std = torch.ones(state_dim, device=device, dtype=torch.float32) * 1.0
                action_mean = torch.zeros(action_dim, device=device, dtype=torch.float32)
                action_std = torch.ones(action_dim, device=device, dtype=torch.float32) * 0.8
                
                model.normalize_inputs.buffer_observation_state.mean.data = state_mean
                model.normalize_inputs.buffer_observation_state.std.data = state_std
                
                if hasattr(model, 'normalize_targets') and hasattr(model.normalize_targets, 'buffer_action'):
                    model.normalize_targets.buffer_action.mean.data = action_mean
                    model.normalize_targets.buffer_action.std.data = action_std
                
                if hasattr(model, 'unnormalize_outputs') and hasattr(model.unnormalize_outputs, 'buffer_action'):
                    model.unnormalize_outputs.buffer_action.mean.data = action_mean
                    model.unnormalize_outputs.buffer_action.std.data = action_std
                
                print("✅ Stats initialized")
        
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        return
    
    # Create dummy image 
    dummy_image = Image.new('RGB', (256, 256), color='white')
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
    ])
    image_tensor = transform(dummy_image).unsqueeze(0).to(device).float()
    
    # Test different prompts
    prompts = [
        "Robot manipulation task: Execute dance choreography with smooth, flowing movements. Generate gentle, continuous trajectories.",
        "Robot manipulation task: Execute dance choreography with explosive, dynamic movements. Generate sharp, angular motions with high energy.",
        "Robot manipulation task: Execute basic movements. Move joints slowly and steadily."
    ]
    
    # Test each prompt
    for i, prompt in enumerate(prompts):
        print(f"\n=== TEST {i+1}: {prompt[:50]}... ===")
        
        # Test 3 actions per prompt
        for step in range(3):
            # Random initial state (like in main script)
            current_state = torch.randn(1, 6, device=device, dtype=torch.float32) * 0.5
            
            observation = {
                'observation.image': image_tensor,
                'observation.image2': image_tensor,
                'observation.image3': image_tensor,
                'observation.state': current_state,
                'task': prompt
            }
            
            # Get RAW action from VLA
            with torch.no_grad():
                try:
                    action = model.select_action(observation)
                    if isinstance(action, torch.Tensor):
                        raw_action = action.cpu().numpy().flatten()
                    else:
                        raw_action = np.array(action).flatten()
                    
                    print(f"  Step {step}: RAW VLA output: {raw_action}")
                    
                except Exception as e:
                    print(f"  Step {step}: ERROR: {e}")

if __name__ == "__main__":
    test_vla_raw()