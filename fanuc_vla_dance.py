#!/usr/bin/env python3
"""
FANUC CRX Robot Dance with VLA Integration
=========================================

This script integrates the Vision-Language-Action (VLA) model with Isaac Sim
to make a FANUC CRX robot dance based on dance images and lyrics.

Usage:
    python3 fanuc_vla_dance.py --lyrics "upbeat electronic dance" --image_path "dance.jpg"
"""

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": False})  # start the simulation app, with GUI open

import sys
import math
import argparse
import json
import time
import os

import carb
import numpy as np
from isaacsim.core.api import World
from isaacsim.core.prims import Articulation
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.utils.viewports import set_camera_view
from isaacsim.storage.native import get_assets_root_path

# Import our VLA dance generator
from robot_dance_vla import RobotDanceVLA


class FANUCVLADance:
    """FANUC Robot Dance Controller with VLA Integration"""
    
    def __init__(self):
        """Initialize the Isaac Sim environment and robot"""
        print("🤖 Initializing FANUC CRX Robot Dance System...")
        
        # Setup Isaac Sim environment
        self.setup_isaac_sim()
        
        # Initialize VLA model
        print("🧠 Loading VLA model...")
        self.vla_model = RobotDanceVLA()
        
        # Dance control parameters
        self.current_action_index = 0
        self.dance_actions = []
        self.action_duration = 30  # steps per action
        self.current_step = 0
        
        print("✅ FANUC VLA Dance System initialized!")
    
    def setup_isaac_sim(self):
        """Setup the Isaac Sim environment with FANUC robot"""
        # Check for Isaac Sim assets
        assets_root_path = get_assets_root_path()
        if assets_root_path is None:
            carb.log_error("Could not find Isaac Sim assets folder")
            simulation_app.close()
            sys.exit()
        
        # Create world
        self.world = World(stage_units_in_meters=1.0)
        self.world.scene.add_default_ground_plane()
        
        # Set camera view for better dance viewing
        set_camera_view(
            eye=[2.5, 2.5, 2.0], 
            target=[0.00, 0.00, 0.75], 
            camera_prim_path="/OmniverseKit_Persp"
        )
        
        # Add FANUC CRX10IAL robot
        asset_path = assets_root_path + "/Isaac/Robots/Fanuc/CRX10IAL/crx10ial.usd"
        add_reference_to_stage(usd_path=asset_path, prim_path="/World/FanucCRX")
        self.fanuc_arm = Articulation(prim_paths_expr="/World/FanucCRX", name="fanuc_crx")
        
        # Initialize the world
        self.world.reset()
        
        print("✅ Isaac Sim environment setup complete!")
    
    def load_dance_sequence(self, lyrics: str, image_path: str = None, num_actions: int = 20):
        """
        Generate and load a dance sequence using VLA
        
        Args:
            lyrics: Dance description or song lyrics
            image_path: Optional path to dance reference image
            num_actions: Number of dance actions to generate
        """
        print(f"🎵 Generating dance for: '{lyrics}'")
        
        # Load dance image if provided
        dance_image = None
        if image_path and os.path.exists(image_path):
            dance_image = self.vla_model.load_dance_image(image_path)
        else:
            # Create placeholder image
            from PIL import Image
            dance_image = Image.new('RGB', (224, 224), color='lightblue')
            print("⚠️ Using placeholder dance image")
        
        # Generate dance actions using VLA
        self.dance_actions = self.vla_model.generate_dance_actions(
            dance_image=dance_image,
            lyrics=lyrics,
            num_actions=num_actions
        )
        
        print(f"✅ Loaded {len(self.dance_actions)} dance actions")
        
        # Save the dance sequence for reference
        dance_filename = f"fanuc_dance_{int(time.time())}.json"
        self.vla_model.save_dance_sequence(self.dance_actions, dance_filename)
        
        return self.dance_actions
    
    def execute_dance_action(self, action_data: dict):
        """
        Execute a single dance action on the robot
        
        Args:
            action_data: Dictionary containing joint positions and metadata
        """
        if 'joint_positions' not in action_data:
            return
        
        # Get joint positions (FANUC CRX10IAL has 6 joints)
        joint_positions = np.array([action_data['joint_positions']])
        
        # Ensure we have 6 joint values
        if joint_positions.shape[1] < 6:
            # Pad with zeros if needed
            padded = np.zeros((1, 6))
            padded[0, :joint_positions.shape[1]] = joint_positions[0]
            joint_positions = padded
        
        # Apply joint limits for safety (approximate FANUC CRX limits)
        joint_limits = np.array([
            [-3.14, 3.14],  # J1 (Base rotation)
            [-2.09, 2.09],  # J2 (Shoulder)
            [-2.09, 2.09],  # J3 (Elbow)
            [-3.14, 3.14],  # J4 (Wrist rotation 1)
            [-2.09, 2.09],  # J5 (Wrist bend)
            [-3.14, 3.14]   # J6 (Wrist rotation 2)
        ])
        
        # Clamp joint positions to limits
        for i in range(6):
            joint_positions[0, i] = np.clip(
                joint_positions[0, i], 
                joint_limits[i, 0], 
                joint_limits[i, 1]
            )
        
        # Set robot joint positions
        self.fanuc_arm.set_joint_positions(joint_positions)
        
        # Print action info periodically
        step_value = action_data.get('step', 0)
        if isinstance(step_value, int) and step_value % 5 == 0:
            joints_str = [f"{j:.2f}" for j in joint_positions[0]]
            print(f"🕺 Step {step_value}: [{', '.join(joints_str)}]")
    
    def interpolate_actions(self, action1: dict, action2: dict, t: float) -> dict:
        """
        Interpolate between two dance actions for smooth movement
        
        Args:
            action1: First action
            action2: Second action  
            t: Interpolation parameter (0.0 to 1.0)
            
        Returns:
            Interpolated action dictionary
        """
        pos1 = np.array(action1['joint_positions'])
        pos2 = np.array(action2['joint_positions'])
        
        # Linear interpolation
        interpolated_pos = pos1 + t * (pos2 - pos1)
        
        return {
            'joint_positions': interpolated_pos.tolist(),
            'step': f"{action1.get('step', 0)}-{action2.get('step', 0)}",
            'interpolated': True,
            'timestamp': action1.get('timestamp', 0) + t * (action2.get('timestamp', 1) - action1.get('timestamp', 0))
        }
    
    def start_dance_performance(self, smooth_interpolation: bool = True):
        """
        Start the dance performance
        
        Args:
            smooth_interpolation: Enable smooth interpolation between actions
        """
        if not self.dance_actions:
            print("❌ No dance sequence loaded!")
            return
        
        print(f"🎭 Starting dance performance with {len(self.dance_actions)} actions...")
        print("🎵 Press Ctrl+C to stop the dance")
        
        try:
            while True:
                if self.current_action_index >= len(self.dance_actions):
                    # Loop the dance
                    print("🔄 Restarting dance sequence...")
                    self.current_action_index = 0
                    self.current_step = 0
                
                current_action = self.dance_actions[self.current_action_index]
                
                if smooth_interpolation and self.current_action_index < len(self.dance_actions) - 1:
                    # Smooth interpolation to next action
                    next_action = self.dance_actions[self.current_action_index + 1]
                    
                    # Calculate interpolation progress within this action duration
                    local_progress = self.current_step / self.action_duration
                    
                    if local_progress < 1.0:
                        # Interpolate between current and next action
                        interpolated_action = self.interpolate_actions(
                            current_action, next_action, local_progress
                        )
                        self.execute_dance_action(interpolated_action)
                    else:
                        # Move to next action
                        self.execute_dance_action(next_action)
                        self.current_action_index += 1
                        self.current_step = 0
                else:
                    # Direct action execution (no interpolation)
                    self.execute_dance_action(current_action)
                    
                    if self.current_step >= self.action_duration:
                        self.current_action_index += 1
                        self.current_step = 0
                
                # Step simulation
                self.world.step(render=True)
                self.current_step += 1
                
                # Small delay for visualization
                time.sleep(0.01)
                
        except KeyboardInterrupt:
            print("🛑 Dance performance stopped by user")


def main():
    """Main function for FANUC VLA Dance demonstration"""
    parser = argparse.ArgumentParser(description="FANUC Robot VLA Dance")
    parser.add_argument("--lyrics", type=str, 
                       default="energetic dance with rhythm and arm movements",
                       help="Dance description or lyrics")
    parser.add_argument("--image_path", type=str, default=None,
                       help="Path to dance reference image")
    parser.add_argument("--num_actions", type=int, default=15,
                       help="Number of dance actions to generate")
    parser.add_argument("--no_interpolation", action="store_true",
                       help="Disable smooth interpolation between actions")
    parser.add_argument("--action_duration", type=int, default=30,
                       help="Duration of each action in simulation steps")
    
    args = parser.parse_args()
    
    print("🎭 FANUC CRX VLA Dance System")
    print("=" * 50)
    
    try:
        # Initialize the dance system
        dance_system = FANUCVLADance()
        dance_system.action_duration = args.action_duration
        
        # Generate and load dance sequence
        dance_system.load_dance_sequence(
            lyrics=args.lyrics,
            image_path=args.image_path,
            num_actions=args.num_actions
        )
        
        # Display dance info
        print("\n🎵 Dance Performance Info:")
        print(f"   Lyrics: {args.lyrics}")
        print(f"   Actions: {len(dance_system.dance_actions)}")
        print(f"   Action Duration: {args.action_duration} steps")
        print(f"   Interpolation: {'Disabled' if args.no_interpolation else 'Enabled'}")
        
        # Start the dance performance
        print("\n🚀 Starting dance performance in 3 seconds...")
        time.sleep(3)
        
        dance_system.start_dance_performance(
            smooth_interpolation=not args.no_interpolation
        )
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        simulation_app.close()


if __name__ == "__main__":
    main()