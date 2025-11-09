#!/usr/bin/env python3
"""
Demo Dance Examples for FANUC VLA Robot
=======================================

This script provides several demo dance examples showcasing different
VLA interpretations and robot dance styles.
"""

import os
import sys
import subprocess
import time

class DanceDemoRunner:
    """Run various dance demos to showcase VLA capabilities"""
    
    def __init__(self):
        self.script_path = os.path.join(os.path.dirname(__file__), "fanuc_vla_dance.py")
        self.demos = self.create_demo_list()
    
    def create_demo_list(self):
        """Create a list of demo dance configurations"""
        demos = [
            {
                'name': 'Hip Hop Energy',
                'lyrics': 'energetic hip hop dance with arm movements and jumping',
                'actions': 20,
                'duration': 25
            },
            {
                'name': 'Classical Grace',
                'lyrics': 'smooth classical waltz with gentle flowing movements',
                'actions': 15,
                'duration': 40
            },
            {
                'name': 'Electronic Beat',
                'lyrics': 'upbeat electronic music with rhythmic beat synchronization',
                'actions': 25,
                'duration': 20
            },
            {
                'name': 'Jazz Swing',
                'lyrics': 'swing dance with arm gestures and smooth turns',
                'actions': 18,
                'duration': 30
            },
            {
                'name': 'Rock Concert',
                'lyrics': 'wild rock concert performance with energetic spinning and jumping',
                'actions': 30,
                'duration': 15
            }
        ]
        return demos
    
    def run_demo(self, demo_config: dict, test_mode: bool = False):
        """
        Run a single dance demo
        
        Args:
            demo_config: Demo configuration dictionary
            test_mode: If True, run VLA generation only (no Isaac Sim)
        """
        print(f"\n🎭 Running Demo: {demo_config['name']}")
        print(f"🎵 Lyrics: {demo_config['lyrics']}")
        print("=" * 60)
        
        if test_mode:
            # Test VLA generation only
            cmd = [
                'python3', 'robot_dance_vla.py',
                '--lyrics', demo_config['lyrics'],
                '--num_actions', str(demo_config['actions']),
                '--save_sequence', f"demo_{demo_config['name'].lower().replace(' ', '_')}.json"
            ]
        else:
            # Run full Isaac Sim demo
            cmd = [
                'python3', self.script_path,
                '--lyrics', demo_config['lyrics'],
                '--num_actions', str(demo_config['actions']),
                '--action_duration', str(demo_config['duration'])
            ]
        
        try:
            print(f"🚀 Executing command: {' '.join(cmd)}")
            if test_mode:
                result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
                print("STDOUT:", result.stdout)
                if result.stderr:
                    print("STDERR:", result.stderr)
                if result.returncode != 0:
                    print(f"❌ Demo failed with return code {result.returncode}")
                else:
                    print("✅ Demo completed successfully!")
            else:
                # For Isaac Sim, run interactively
                print("⚠️ Isaac Sim demo starting - Press Ctrl+C to stop")
                subprocess.run(cmd)
                
        except subprocess.TimeoutExpired:
            print("⏰ Demo timed out")
        except KeyboardInterrupt:
            print("🛑 Demo stopped by user")
        except Exception as e:
            print(f"❌ Error running demo: {e}")
    
    def run_all_demos(self, test_mode: bool = False, interactive: bool = True):
        """Run all dance demos"""
        print("🎭 FANUC VLA Dance Demo Suite")
        print("=" * 50)
        print(f"Available demos: {len(self.demos)}")
        
        for i, demo in enumerate(self.demos, 1):
            print(f"\n{i}. {demo['name']}: {demo['lyrics']}")
        
        if interactive:
            print("\n📋 Demo Options:")
            print("  'all' - Run all demos")
            print("  '1-5' - Run specific demo by number")
            print("  'test' - Test VLA generation only (no Isaac Sim)")
            print("  'q' - Quit")
            
            while True:
                choice = input("\n🎯 Select demo (or 'q' to quit): ").strip().lower()
                
                if choice == 'q':
                    break
                elif choice == 'all':
                    for demo in self.demos:
                        self.run_demo(demo, test_mode=test_mode)
                        if not test_mode:
                            input("\nPress Enter to continue to next demo...")
                elif choice == 'test':
                    print("🧪 Running VLA generation tests...")
                    for demo in self.demos:
                        self.run_demo(demo, test_mode=True)
                        time.sleep(2)
                elif choice.isdigit():
                    demo_idx = int(choice) - 1
                    if 0 <= demo_idx < len(self.demos):
                        self.run_demo(self.demos[demo_idx], test_mode=test_mode)
                    else:
                        print(f"❌ Invalid demo number. Choose 1-{len(self.demos)}")
                else:
                    print("❌ Invalid choice. Try again.")
        else:
            # Non-interactive mode - run all tests
            for demo in self.demos:
                self.run_demo(demo, test_mode=True)
                time.sleep(1)


def main():
    """Main function for dance demo runner"""
    import argparse
    
    parser = argparse.ArgumentParser(description="FANUC VLA Dance Demos")
    parser.add_argument("--test", action="store_true",
                       help="Test VLA generation only (no Isaac Sim)")
    parser.add_argument("--non_interactive", action="store_true",
                       help="Run all demos non-interactively")
    parser.add_argument("--demo", type=str,
                       help="Run specific demo by name")
    
    args = parser.parse_args()
    
    demo_runner = DanceDemoRunner()
    
    if args.demo:
        # Run specific demo
        demo_config = None
        for demo in demo_runner.demos:
            if args.demo.lower() in demo['name'].lower():
                demo_config = demo
                break
        
        if demo_config:
            demo_runner.run_demo(demo_config, test_mode=args.test)
        else:
            print(f"❌ Demo '{args.demo}' not found")
            print("Available demos:")
            for demo in demo_runner.demos:
                print(f"  - {demo['name']}")
    else:
        # Run demo suite
        demo_runner.run_all_demos(
            test_mode=args.test,
            interactive=not args.non_interactive
        )


if __name__ == "__main__":
    main()