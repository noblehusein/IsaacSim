#!/usr/bin/env python3
"""
Robot Dance Generation using Vision-Language-Action (VLA) Model
==============================================================

This script demonstrates how to use SmolVLA to generate robot dance movements
based on dance images and lyrics. The VLA model processes multimodal inputs
(vision + language) to generate appropriate robot actions.

Usage:
    python3 robot_dance_vla.py --lyrics "dance to the beat" --image_path "dance_image.jpg"
"""

import os
import sys
import argparse
import numpy as np
import torch
from PIL import Image
from typing import List, Dict, Tuple, Optional
import json

# Try to import lerobot components
try:
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from transformers import AutoProcessor
    LEROBOT_AVAILABLE = True
    print("✅ LeRobot SmolVLA available!")
except ImportError as e:
    print(f"⚠️ LeRobot not properly installed: {e}")
    print("   Using fallback implementation")
    LEROBOT_AVAILABLE = False

# Isaac Sim imports (imported separately when needed)
# from isaacsim import SimulationApp

class RobotDanceVLA:
    """Vision-Language-Action model for robot dance generation"""
    
    def __init__(self, model_name: str = "lerobot/smolvla_base", device: str = "auto"):
        """
        Initialize the VLA model for robot dance generation
        
        Args:
            model_name: HuggingFace model identifier for SmolVLA
            device: Device to run the model on ('auto', 'cuda', 'cpu')
        """
        self.device = self._setup_device(device)
        self.model_name = model_name
        
        print(f"Loading SmolVLA model: {model_name}")
        print(f"Using device: {self.device}")
        
        if LEROBOT_AVAILABLE:
            try:
                # Load the real SmolVLA model using LeRobot's policy framework
                print("🔥 Loading actual SmolVLA model...")
                
                # Load the model using accessible local files
                accessible_paths = [
                    "./smolvla_model",
                    "/tmp/smolvla_model", 
                    "/home/noble/IsaacSim/smolvla_model"
                ]
                
                model_loaded = False
                for path in accessible_paths:
                    if os.path.exists(path):
                        try:
                            print(f"   Using local model from: {path}")
                            self.model = SmolVLAPolicy.from_pretrained(path)
                            model_loaded = True
                            break
                        except Exception as e:
                            print(f"   Failed to load from {path}: {e}")
                            continue
                
                if not model_loaded:
                    print(f"   Downloading from HF Hub: {model_name}")
                    self.model = SmolVLAPolicy.from_pretrained(model_name)
                
                # Move to device (keep in full precision to avoid dtype mismatches)
                self.model = self.model.to(self.device)
                
                # Set to evaluation mode
                self.model.eval()
                
                # Initialize normalization stats if missing
                self._init_normalization_stats()
                
                print("✅ Real SmolVLA model loaded successfully!")
                print(f"   Model type: {type(self.model)}")
                print(f"   Device: {next(self.model.parameters()).device}")
                
                # We'll handle input processing manually since it's a robotics policy
                self.processor = None
                
            except Exception as e:
                print(f"⚠️ Could not load SmolVLA model: {e}")
                print("   Falling back to simulated VLA")
                self.model = None
                self.processor = None
        else:
            print("🔄 Using fallback VLA implementation")
            self.model = None
            self.processor = None
    
    def _setup_device(self, device: str) -> str:
        """Setup the appropriate device for model inference"""
        if device == "auto":
            if torch.cuda.is_available():
                device = "cuda"
                print(f"🚀 CUDA available! Using GPU: {torch.cuda.get_device_name()}")
            else:
                device = "cpu"
                print("💻 Using CPU for inference")
        return device
    
    def _init_normalization_stats(self):
        """Initialize normalization statistics if missing"""
        if not hasattr(self.model, 'normalize_inputs') or not hasattr(self.model, 'normalize_targets'):
            print("⚠️ Model missing normalization modules - skipping stats initialization")
            return
            
        try:
            import torch
            
            # Check if normalization stats are properly initialized
            if hasattr(self.model.normalize_inputs, 'buffer_observation_state'):
                state_mean = getattr(self.model.normalize_inputs.buffer_observation_state, 'mean', None)
                if state_mean is not None and torch.isinf(state_mean).any():
                    print("🔧 Initializing missing normalization stats...")
                    
                    # Initialize reasonable default stats for 6-DOF robot state (joint angles in radians)
                    # Assume joint angles typically range from -π to π
                    state_dim = 6
                    action_dim = 6
                    
                    # State normalization: zero mean, larger variance for more varied movements
                    state_mean = torch.zeros(state_dim, device=self.device, dtype=torch.float32)
                    state_std = torch.ones(state_dim, device=self.device, dtype=torch.float32) * 1.0  # Increased from 0.5
                    
                    # Action normalization: larger std to allow bigger movements
                    action_mean = torch.zeros(action_dim, device=self.device, dtype=torch.float32)
                    action_std = torch.ones(action_dim, device=self.device, dtype=torch.float32) * 0.8  # Increased from 0.3
                    
                    # Set the normalization parameters
                    self.model.normalize_inputs.buffer_observation_state.mean.data = state_mean
                    self.model.normalize_inputs.buffer_observation_state.std.data = state_std
                    
                    if hasattr(self.model, 'normalize_targets') and hasattr(self.model.normalize_targets, 'buffer_action'):
                        self.model.normalize_targets.buffer_action.mean.data = action_mean
                        self.model.normalize_targets.buffer_action.std.data = action_std
                    
                    if hasattr(self.model, 'unnormalize_outputs') and hasattr(self.model.unnormalize_outputs, 'buffer_action'):
                        self.model.unnormalize_outputs.buffer_action.mean.data = action_mean
                        self.model.unnormalize_outputs.buffer_action.std.data = action_std
                    
                    print("✅ Normalization stats initialized with default values")
                else:
                    print("✅ Normalization stats already properly initialized")
        except Exception as e:
            print(f"⚠️ Failed to initialize normalization stats: {e}")
    
    def load_dance_image(self, image_path: str) -> Image.Image:
        """Load and preprocess a dance reference image"""
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Dance image not found: {image_path}")
        
        image = Image.open(image_path).convert("RGB")
        print(f"📸 Loaded dance image: {image_path} ({image.size})")
        return image
    
    def generate_dance_actions(self, 
                             dance_image: Image.Image, 
                             lyrics: str,
                             num_actions: int = 20) -> List[Dict]:
        """
        Generate robot dance actions based on image and lyrics
        
        Args:
            dance_image: PIL Image of a dance pose/movement
            lyrics: Text description of the dance or music
            num_actions: Number of action steps to generate
            
        Returns:
            List of dictionaries containing joint positions and metadata
        """
        print(f"🤖 Generating {num_actions} dance actions...")
        print(f"🎵 Lyrics: '{lyrics}'")
        
        # Create the multimodal prompt for the VLA with more specific robotics language
        # Add variation based on lyrics to encourage different behaviors
        style_mapping = {
            'jump': 'explosive vertical motions with rapid joint extensions',
            'whack': 'sharp angular movements with quick direction changes',
            'insane': 'high-energy chaotic patterns with large joint ranges',
            'smooth': 'flowing continuous trajectories with gentle accelerations',
            'beat': 'rhythmic periodic motions synchronized to tempo',
            'energy': 'dynamic movements with high joint velocities'
        }
        
        # Extract style cues from lyrics
        style_cues = []
        lyrics_lower = lyrics.lower()
        for keyword, description in style_mapping.items():
            if keyword in lyrics_lower:
                style_cues.append(description)
        
        style_description = ', '.join(style_cues) if style_cues else 'varied expressive movements'
        
        prompt_text = f"Robot manipulation task: Execute dance choreography with {style_description}. Lyrics: '{lyrics}'. Generate 6-DOF arm movements that are: dynamic, expressive, and spatially varied. Use full joint range of motion."
        
        try:
            if self.model is not None:
                print("🔥 Using REAL SmolVLA model for inference!")
                
                # SmolVLA expects specific input format for robotics
                # Convert image to the expected format
                import torchvision.transforms as transforms
                
                # Prepare image input (3x256x256)
                transform = transforms.Compose([
                    transforms.Resize((256, 256)),
                    transforms.ToTensor(),
                ])
                
                image_tensor = transform(dance_image).unsqueeze(0)  # Add batch dimension
                
                # Create varied initial robot state based on lyrics for more diversity
                # Use larger random values to encourage different starting poses
                import hashlib
                lyrics_hash = int(hashlib.md5(lyrics.encode()).hexdigest()[:8], 16)
                torch.manual_seed(lyrics_hash)  # Seed based on lyrics for reproducible variety
                
                current_state = torch.randn(1, 6) * 0.5  # Larger initial variation
                
                # Move to device and ensure correct dtype
                image_tensor = image_tensor.to(self.device)
                current_state = current_state.to(self.device)
                
                # Ensure tensors are in full precision (float32)
                image_tensor = image_tensor.float()
                current_state = current_state.float()
                
                # Generate actions using the real VLA model
                dance_actions = []
                
                with torch.no_grad():
                    for step in range(num_actions):
                        # Prepare observation dict for SmolVLA (matching expected format)
                        observation = {
                            'observation.image': image_tensor,
                            'observation.image2': image_tensor,  # Multi-view (using same image)
                            'observation.image3': image_tensor,  # Multi-view (using same image) 
                            'observation.state': current_state,
                            'task': prompt_text
                        }
                        
                        # Get RAW action from VLA (no noise for testing)
                        action = self.model.select_action(observation)
                        
                        print(f"🎯 Step {step}: RAW VLA output (no noise): {action}")
                        
                        # DISABLED: Add controlled noise to the action for more variation
                        # if isinstance(action, torch.Tensor):
                        #     noise_scale = 0.1 * (step / num_actions)
                        #     noise = torch.randn_like(action) * noise_scale  
                        #     action = action + noise
                        #     print(f"🎲 Step {step}: After noise: {action}")
                        
                        # Convert to our format
                        if isinstance(action, torch.Tensor):
                            action = action.cpu().numpy().flatten()
                        
                        # Ensure 6 dimensions for FANUC robot
                        if len(action) < 6:
                            action = np.pad(action, (0, 6 - len(action)))
                        elif len(action) > 6:
                            action = action[:6]
                        
                        dance_action = {
                            'step': step,
                            'joint_positions': action.tolist(),
                            'vla_source': 'real_smolvla',
                            'timestamp': step / num_actions
                        }
                        dance_actions.append(dance_action)
                        
                        # Update state for next step (full precision)
                        current_state = torch.tensor(action, dtype=torch.float32).unsqueeze(0).to(self.device)
                
                print(f"✅ Generated {len(dance_actions)} actions using REAL SmolVLA!")
                print(f"🔍 VLA Model Verification: {type(self.model).__name__}")
                print(f"🔍 First action from VLA: {dance_actions[0]['joint_positions']}")
                print(f"🔍 VLA source confirmed: {dance_actions[0]['vla_source']}")
                return dance_actions
                
            else:
                print("🎭 Using simulated VLA inference...")
                # Simulate VLA output based on inputs
                vla_output = self._simulate_vla_output(dance_image, lyrics)
                print(f"🎭 Simulated VLA Output: {vla_output}")
                
                # Convert simulated VLA output to robot joint commands
                dance_actions = self._parse_vla_output_to_actions(vla_output, num_actions)
                
                return dance_actions
            
        except Exception as e:
            print(f"❌ Error during VLA inference: {e}")
            import traceback
            traceback.print_exc()
            # Fallback to procedural dance generation
            return self._generate_fallback_dance(lyrics, num_actions)
    
    def _parse_vla_output_to_actions(self, vla_output: str, num_actions: int) -> List[Dict]:
        """
        Parse VLA model output into concrete robot joint actions
        
        For now, this implements a simple mapping. In a more advanced version,
        this would parse structured action tokens from the VLA model.
        """
        print("🔧 Parsing VLA output into robot actions...")
        
        actions = []
        
        # Extract dance characteristics from the VLA output
        is_energetic = any(word in vla_output.lower() for word in ['energetic', 'fast', 'upbeat', 'jump', 'quick'])
        is_smooth = any(word in vla_output.lower() for word in ['smooth', 'slow', 'gentle', 'flow', 'graceful'])
        has_arm_movement = any(word in vla_output.lower() for word in ['arm', 'wave', 'reach', 'swing'])
        has_rotation = any(word in vla_output.lower() for word in ['turn', 'spin', 'rotate', 'twist'])
        
        # Generate actions based on VLA interpretation
        for i in range(num_actions):
            t = i / num_actions  # Time progress [0, 1]
            
            # Base movement parameters influenced by VLA output
            speed_multiplier = 2.0 if is_energetic else (0.5 if is_smooth else 1.0)
            amplitude = 1.5 if is_energetic else (0.8 if is_smooth else 1.0)
            
            # Joint angles (6-DOF for FANUC CRX10IAL)
            j1 = amplitude * 0.8 * np.sin(2 * np.pi * t * speed_multiplier) if has_rotation else 0.1 * np.sin(2 * np.pi * t)
            j2 = amplitude * 0.6 * np.sin(2 * np.pi * t * speed_multiplier + np.pi/3) if has_arm_movement else 0.0
            j3 = amplitude * 0.4 * np.cos(2 * np.pi * t * speed_multiplier + np.pi/2) if has_arm_movement else 0.0
            j4 = amplitude * 0.3 * np.sin(2 * np.pi * t * speed_multiplier + np.pi/4)
            j5 = amplitude * 0.5 * np.cos(2 * np.pi * t * speed_multiplier + np.pi/6) if has_arm_movement else 0.0
            j6 = amplitude * 0.2 * np.sin(2 * np.pi * t * speed_multiplier * 2)  # Wrist movement
            
            action = {
                'step': i,
                'joint_positions': [j1, j2, j3, j4, j5, j6],
                'vla_interpretation': {
                    'energetic': is_energetic,
                    'smooth': is_smooth,
                    'arm_movement': has_arm_movement,
                    'rotation': has_rotation
                },
                'timestamp': t
            }
            actions.append(action)
        
        print(f"✅ Generated {len(actions)} dance actions from VLA interpretation")
        return actions
    
    def _generate_fallback_dance(self, lyrics: str, num_actions: int) -> List[Dict]:
        """Fallback dance generation when VLA fails"""
        print("⚠️ Using fallback dance generation...")
        actions = []
        
        for i in range(num_actions):
            t = i / num_actions
            # Simple rhythmic movement
            j1 = 0.5 * np.sin(2 * np.pi * t)
            j2 = 0.3 * np.cos(2 * np.pi * t + np.pi/4)
            j3 = 0.2 * np.sin(2 * np.pi * t + np.pi/2)
            
            action = {
                'step': i,
                'joint_positions': [j1, j2, j3, 0, 0, 0],
                'fallback': True,
                'timestamp': t
            }
            actions.append(action)
        
        return actions
    
    def _simulate_vla_output(self, dance_image: Image.Image, lyrics: str) -> str:
        """
        Simulate VLA output based on image and lyrics analysis
        This mimics what a real VLA would output by analyzing the inputs
        """
        # Analyze lyrics for dance characteristics
        lyrics_lower = lyrics.lower()
        
        # Determine dance style and energy from lyrics
        style_indicators = {
            'energetic': ['energetic', 'fast', 'upbeat', 'hip hop', 'rock', 'electric', 'pump', 'wild'],
            'smooth': ['smooth', 'slow', 'gentle', 'classical', 'waltz', 'soft', 'graceful', 'fluid'],
            'rhythmic': ['beat', 'rhythm', 'tempo', 'pulse', 'groove', 'sync'],
            'arm_movement': ['arm', 'wave', 'reach', 'swing', 'hands', 'gesture'],
            'spinning': ['turn', 'spin', 'rotate', 'twist', 'whirl', 'circle'],
            'jumping': ['jump', 'hop', 'bounce', 'leap', 'spring']
        }
        
        characteristics = []
        for style, keywords in style_indicators.items():
            if any(keyword in lyrics_lower for keyword in keywords):
                characteristics.append(style)
        
        # Generate simulated VLA response
        if 'energetic' in characteristics:
            base_response = "Execute high-energy dance movements with large amplitude motions."
        elif 'smooth' in characteristics:
            base_response = "Perform smooth, flowing dance movements with gentle transitions."
        else:
            base_response = "Execute rhythmic dance movements synchronized to the music."
        
        # Add specific movement descriptions
        movement_details = []
        if 'arm_movement' in characteristics:
            movement_details.append("Include expressive arm gestures and upper body coordination.")
        if 'spinning' in characteristics:
            movement_details.append("Incorporate rotational movements and turns.")
        if 'jumping' in characteristics:
            movement_details.append("Add vertical movements and dynamic transitions.")
        if 'rhythmic' in characteristics:
            movement_details.append("Maintain strong rhythm synchronization throughout.")
        
        # Combine into VLA-style output
        vla_output = base_response
        if movement_details:
            vla_output += " " + " ".join(movement_details)
        
        # Add technical movement parameters (simulating what VLA might output)
        vla_output += f" Detected characteristics: {', '.join(characteristics) if characteristics else 'standard rhythmic'}"
        
        return vla_output
    
    def save_dance_sequence(self, actions: List[Dict], filename: str = "dance_sequence.json"):
        """Save the generated dance sequence to a file"""
        output_path = os.path.join(os.path.dirname(__file__), filename)
        with open(output_path, 'w') as f:
            json.dump(actions, f, indent=2)
        print(f"💾 Saved dance sequence to: {output_path}")
        return output_path


def main():
    """Main function for testing VLA dance generation"""
    parser = argparse.ArgumentParser(description="Generate robot dance using VLA")
    parser.add_argument("--lyrics", type=str, default="Dance to the rhythm, move with the beat", 
                       help="Lyrics or dance description")
    parser.add_argument("--image_path", type=str, default=None,
                       help="Path to dance reference image")
    parser.add_argument("--num_actions", type=int, default=50,
                       help="Number of dance action steps to generate")
    parser.add_argument("--model", type=str, default="lerobot/smolvla_base",
                       help="VLA model to use")
    parser.add_argument("--save_sequence", type=str, default="generated_dance.json",
                       help="File to save the dance sequence")
    
    args = parser.parse_args()
    
    print("🎭 Robot Dance VLA Generator")
    print("=" * 50)
    
    try:
        # Initialize VLA model
        dance_vla = RobotDanceVLA(model_name=args.model)
        
        # Load dance image (create a placeholder if none provided)
        if args.image_path and os.path.exists(args.image_path):
            dance_image = dance_vla.load_dance_image(args.image_path)
        else:
            print("⚠️ No dance image provided, creating placeholder...")
            # Create a simple placeholder image
            dance_image = Image.new('RGB', (224, 224), color='lightblue')
        
        # Generate dance actions
        dance_actions = dance_vla.generate_dance_actions(
            dance_image=dance_image,
            lyrics=args.lyrics,
            num_actions=args.num_actions
        )
        
        # Save the sequence
        if args.save_sequence:
            dance_vla.save_dance_sequence(dance_actions, args.save_sequence)
        
        print(f"✅ Generated {len(dance_actions)} dance actions!")
        print("🚀 Ready to integrate with Isaac Sim robot control!")
        
        # Preview first few actions
        print("\n📋 Preview of generated actions:")
        for i, action in enumerate(dance_actions[:5]):
            joints = [f"{j:.3f}" for j in action['joint_positions']]
            print(f"  Step {i}: [{', '.join(joints)}]")
        
        return dance_actions
        
    except Exception as e:
        print(f"❌ Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()