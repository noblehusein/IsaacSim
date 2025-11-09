# SPDX-FileCopyrightText: Copyright (c) 2020-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": False})  # start the simulation app, with GUI open

import sys
import math

import carb
import numpy as np
from isaacsim.core.api import World
from isaacsim.core.prims import Articulation
from isaacsim.core.utils.stage import add_reference_to_stage, get_stage_units
from isaacsim.core.utils.viewports import set_camera_view
from isaacsim.storage.native import get_assets_root_path

# preparing the scene
assets_root_path = get_assets_root_path()
if assets_root_path is None:
    carb.log_error("Could not find Isaac Sim assets folder")
    simulation_app.close()
    sys.exit()

my_world = World(stage_units_in_meters=1.0)
my_world.scene.add_default_ground_plane()  # add ground plane
set_camera_view(
    eye=[3.0, 3.0, 2.0], target=[0.00, 0.00, 0.50], camera_prim_path="/OmniverseKit_Persp"
)  # set camera view

# Add FANUC CRX10IAL
asset_path = assets_root_path + "/Isaac/Robots/Fanuc/CRX10IAL/crx10ial.usd"
add_reference_to_stage(usd_path=asset_path, prim_path="/World/FanucCRX")  # add robot to stage
fanuc_arm = Articulation(prim_paths_expr="/World/FanucCRX", name="fanuc_crx")  # create an articulation object

# initialize the world
my_world.reset()

print("Starting FANUC CRX J1 continuous rotation...")

# Rotation parameters
rotation_speed = 0.02  # radians per step
j1_angle = 0.0

try:
    while True:
        # Update J1 angle for continuous rotation
        j1_angle += rotation_speed
        
        # Keep angle within reasonable bounds (-2π to 2π)
        if j1_angle > 2 * math.pi:
            j1_angle -= 2 * math.pi
        
        # Set J1 joint position while keeping other joints at 0
        # FANUC CRX10IAL has 6 joints
        joint_positions = np.array([[j1_angle, 0.0, 0.0, 0.0, 0.0, 0.0]])
        fanuc_arm.set_joint_positions(joint_positions)
        
        # step the simulation
        my_world.step(render=True)
        
        # Print current J1 angle every 100 steps
        if int(j1_angle / rotation_speed) % 100 == 0:
            print(f"J1 angle: {j1_angle:.2f} radians ({math.degrees(j1_angle):.1f} degrees)")

except KeyboardInterrupt:
    print("Stopping rotation...")

simulation_app.close()