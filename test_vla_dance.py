#!/usr/bin/env python3
"""
Test VLA Dance Generation (No Isaac Sim Required)
================================================

This script tests the VLA dance generation without Isaac Sim dependency.
"""

import argparse
import json
from robot_dance_vla import RobotDanceVLA
from PIL import Image

def main():
    parser = argparse.ArgumentParser(description="Test VLA Dance Generation")
    parser.add_argument("--lyrics", type=str, default="energetic dance with rhythm",
                       help="Dance description or lyrics")
    parser.add_argument("--image_path", type=str, default=None,
                       help="Path to dance reference image")
    parser.add_argument("--num_actions", type=int, default=20,
                       help="Number of dance actions to generate")
    
    args = parser.parse_args()
    
    print("🎭 VLA Dance Generation Test")
    print("=" * 40)
    
    # Initialize VLA
    vla = RobotDanceVLA()
    
    # Load or create dance image
    if args.image_path:
        dance_image = vla.load_dance_image(args.image_path)
    else:
        dance_image = Image.new('RGB', (224, 224), color='lightblue')
    
    # Generate dance
    actions = vla.generate_dance_actions(
        dance_image=dance_image,
        lyrics=args.lyrics,
        num_actions=args.num_actions
    )
    
    # Save and display results
    vla.save_dance_sequence(actions, "test_dance.json")
    
    print(f"\n🎵 Generated {len(actions)} dance actions for: '{args.lyrics}'")
    print("\n📋 Sample Actions:")
    for i, action in enumerate(actions[:3]):
        joints = [f"{j:.3f}" for j in action['joint_positions']]
        print(f"  Action {i}: [{', '.join(joints)}]")
    
    print(f"\n💾 Full sequence saved to: test_dance.json")
    
    # Show VLA interpretation
    if 'vla_interpretation' in actions[0]:
        interp = actions[0]['vla_interpretation']
        print(f"\n🧠 VLA Interpretation:")
        for key, value in interp.items():
            print(f"  {key}: {value}")

if __name__ == "__main__":
    main()