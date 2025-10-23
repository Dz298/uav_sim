#!/usr/bin/env python3
"""
Example demonstrating how to use the ResidualControl class with the existing simulation framework.
This shows how to integrate residual control with the adaptive low-level controller.
"""

from __future__ import print_function, division

import numpy as np
import matplotlib.pyplot as plt

from py3dmath import Vec3, Rotation  # get from https://github.com/muellerlab/py3dmath
from vehicle import Vehicle

from positioncontroller import PositionController
from attitudecontroller import QuadcopterAttitudeControllerNested
from mixer import QuadcopterMixer

from adap_drone_lowlevelctrl.utils import QuadState,Model
from adap_drone_lowlevelctrl.controller import AdapLowLevelControl
from pyplot3d.utils import ypr_to_R
from animate import animate_quadcopter_history
from residual_control import ResidualControl
import pandas as pd

np.random.seed(0)

#==============================================================================
# Define the simulation
#==============================================================================
dt = 0.01  # sdifferent
endTime = 5

#==============================================================================
# Define the vehicle
#==============================================================================
mass = 0.985  # kg
Ixx = 4e-3
Iyy = 8e-3
Izz = 12e-3
Ixy = 0
Ixz = 0
Iyz = 0
omegaSqrToDragTorque = np.matrix(np.diag([0, 0, 0.00014]))  # N.m/(rad/s)**2
armLength = 0.177  # m

##MOTORS##
motSpeedSqrToThrust = 7.6e-6  # propeller coefficient
motSpeedSqrToTorque = 1.1e-7  # propeller coefficient
motInertia   = 15e-6  #inertia of all rotating parts (motor + prop) [kg.m**2]

motTimeConst = 0.06  # time constant with which motor's speed responds [s]
motMinSpeed  = 0  #[rad/s]
motMaxSpeed  = 950  #[rad/s]
TILT_ANGLE = np.deg2rad(0)

#==============================================================================
# Define the disturbance
#==============================================================================
stdDevTorqueDisturbance = 0e-3  # [N.m]

#==============================================================================
# Define the attitude controller
#==============================================================================
#time constants for the angle components:
timeConstAngleRP = 0.15  # [s]
timeConstAngleY  = 0.5  # [s]

#gain from angular velocities
timeConstRatesRP = 0.05  # [s]
timeConstRatesY  = 0.25   # [s]

#==============================================================================
# Define the position controller
#==============================================================================
disablePositionControl = False
posCtrlNatFreq = 2  # rad/s
posCtrlDampingRatio = 0.7  # -

#==============================================================================
# Define RL lowlevel controller
#==============================================================================
low_level_controller = AdapLowLevelControl()
# Initialize our quadrotor's state
cur_state = QuadState()
# Set the maximum motor speed for this quadcopter model in RPM
# Note: because the controller can adapt down to motors-level, this highest-rpm 
# can be gained directly from motor datasheet without measurements from the experiments.
low_level_controller.set_max_motor_spd(motMaxSpeed)


#==============================================================================
# Compute all things:
#==============================================================================

inertiaMatrix = np.matrix([[Ixx, Ixy, Ixz], [Ixy, Iyy, Iyz], [Ixz, Iyz, Izz]])
quadrocopter = Vehicle(mass, inertiaMatrix, omegaSqrToDragTorque, stdDevTorqueDisturbance)


# Our quadcopter model as    
#           
#           x
#           ^
#   (-)mot3 | mot0(+)
#           |
#     y<----+-----
#           |
#   (+)mot2 | mot1(-)


motor_pos = armLength*(2**0.5)

quadrocopter.add_motor(Vec3( motor_pos, -motor_pos, 0), Vec3(0,0,1), motMinSpeed, motMaxSpeed, motSpeedSqrToThrust, motSpeedSqrToTorque, motTimeConst, motInertia, tilt_angle=TILT_ANGLE)
quadrocopter.add_motor(Vec3( -motor_pos, -motor_pos, 0), Vec3(0,0,-1), motMinSpeed, motMaxSpeed, motSpeedSqrToThrust, motSpeedSqrToTorque, motTimeConst, motInertia, tilt_angle=TILT_ANGLE)
quadrocopter.add_motor(Vec3(-motor_pos, +motor_pos, 0), Vec3(0,0,1), motMinSpeed, motMaxSpeed, motSpeedSqrToThrust, motSpeedSqrToTorque, motTimeConst, motInertia, tilt_angle=TILT_ANGLE)
quadrocopter.add_motor(Vec3( motor_pos,motor_pos, 0), Vec3(0,0, -1), motMinSpeed, motMaxSpeed, motSpeedSqrToThrust, motSpeedSqrToTorque, motTimeConst, motInertia, tilt_angle=TILT_ANGLE)

posControl = PositionController(posCtrlNatFreq, posCtrlDampingRatio)
attController = QuadcopterAttitudeControllerNested(timeConstAngleRP, timeConstAngleY, timeConstRatesRP, timeConstRatesY)
mixer = QuadcopterMixer(mass, inertiaMatrix, motor_pos, motSpeedSqrToTorque/motSpeedSqrToThrust)

desPos = Vec3(0, 0, 1)

quadrocopter.set_position(Vec3(0, 0, 0))
quadrocopter.set_velocity(Vec3(0, 0, 0))

quadrocopter.set_attitude(Rotation.identity())
    

#start at equilibrium rates:
quadrocopter._omega = Vec3(0,0,0)


def run_nn_only_simulation():
    """
    Run simulation with only neural network controller (no residual control).
    """
    print("Running neural network only simulation...")
    
    # Initialize quadrotor state
    cur_state = QuadState()
    cur_state.pos = np.array([0, 0, 0], dtype=np.float32)
    cur_state.vel = np.array([0, 0, 0], dtype=np.float32)
    cur_state.att = np.array([1, 0, 0, 0], dtype=np.float32)  # [w, x, y, z]
    cur_state.omega = np.array([0, 0, 0], dtype=np.float32)
    cur_state.proper_acc = np.array([0.0, 0.0, 0.0])
    
    # Desired position
    desPos = Vec3(0, 0, 1)
    
    # Simulation parameters
    numSteps = int(endTime / dt)
    
    # Data storage
    posHistory = np.zeros([numSteps, 3])
    velHistory = np.zeros([numSteps, 3])
    angVelHistory = np.zeros([numSteps, 3])
    attHistory = np.zeros([numSteps, 3])
    motForcesHistory = np.zeros([numSteps, quadrocopter.get_num_motors()])
    inputHistory = np.zeros([numSteps, quadrocopter.get_num_motors()])
    times = np.zeros([numSteps, 1])
    
    # Run simulation
    for index in range(numSteps):
        t = index * dt
        
        accDes = posControl.get_acceleration_command(desPos, quadrocopter._pos, quadrocopter._vel)
        if disablePositionControl:
            accDes *= 0 #disable position control
        #mass-normalised thrust:
        thrustNormDes = accDes + Vec3(0, 0, 9.81)
        #desired ang velocity 
        angVelDes = attController.get_angular_velocity(thrustNormDes, quadrocopter._att, quadrocopter._omega)
        cur_state.att = quadrocopter._att.to_array().flatten()
        cur_state.pos = quadrocopter._pos.to_list()
        cur_state.vel = quadrocopter._vel.to_list()
        cur_state.omega = quadrocopter._omega.to_array().flatten()
        cur_state.proper_acc = quadrocopter._accel.to_array().flatten()
        cur_state.cmd_collective_thrust = thrustNormDes.z 
        cur_state.cmd_bodyrates = angVelDes.to_array().flatten()

        
        motCmds = low_level_controller.run(cur_state)
        
        # Get neural network commands only
        motCmds = low_level_controller.run(cur_state)
        
        # Run vehicle dynamics
        quadrocopter.run(dt, motCmds, spdCmd=True)
        
        # Store data
        times[index] = t
        inputHistory[index, :] = motCmds
        posHistory[index, :] = quadrocopter._pos.to_list()
        velHistory[index, :] = quadrocopter._vel.to_list()
        attHistory[index, :] = quadrocopter._att.to_euler_YPR()
        angVelHistory[index, :] = quadrocopter._omega.to_list()
        motForcesHistory[index, :] = quadrocopter.get_motor_forces()
    
    print("Neural network only simulation completed!")
    return times, posHistory, velHistory, attHistory, angVelHistory, inputHistory


def run_residual_control_simulation():
    """
    Run simulation with residual control compensation.
    """
    # Initialize residual control system
    residual_controller = ResidualControl(
        mass=mass,
        inertia_matrix=inertiaMatrix,
        arm_length=armLength,
        mot_speed_sqr_to_thrust=motSpeedSqrToThrust,
        mot_speed_sqr_to_torque=motSpeedSqrToTorque,
        mot_time_const=motTimeConst,
        mot_inertia=motInertia,
        mot_min_speed=motMinSpeed,
        mot_max_speed=motMaxSpeed,
        tilt_angle=TILT_ANGLE,
        omega_sqr_to_drag_torque=omegaSqrToDragTorque,
        disturbance_torque_std=stdDevTorqueDisturbance,
        dt=dt,
        prediction_horizon=1,  # Steps to predict ahead
        residual_gain=50.0  # Full compensation
    )
    
    # Initialize quadrotor state
    cur_state = QuadState()
    cur_state.pos = np.array([0, 0, 0], dtype=np.float32)
    cur_state.vel = np.array([0, 0, 0], dtype=np.float32)
    cur_state.att = np.array([1, 0, 0, 0], dtype=np.float32)  # [w, x, y, z]
    cur_state.omega = np.array([0, 0, 0], dtype=np.float32)
    cur_state.proper_acc = np.array([0.0, 0.0, 0.0])
    
    # Desired position
    desPos = Vec3(0, 0, 1)
    
    # Simulation parameters
    numSteps = int(endTime / dt)
    
    # Data storage
    posHistory = np.zeros([numSteps, 3])
    velHistory = np.zeros([numSteps, 3])
    angVelHistory = np.zeros([numSteps, 3])
    attHistory = np.zeros([numSteps, 3])
    motForcesHistory = np.zeros([numSteps, quadrocopter.get_num_motors()])
    inputHistory = np.zeros([numSteps, quadrocopter.get_num_motors()])
    residualHistory = np.zeros([numSteps, quadrocopter.get_num_motors()])
    times = np.zeros([numSteps, 1])
    
    print("Running residual control simulation...")
    
    # Run simulation
    for index in range(numSteps):
        t = index * dt
        
        accDes = posControl.get_acceleration_command(desPos, quadrocopter._pos, quadrocopter._vel)
        if disablePositionControl:
            accDes *= 0 #disable position control
        #mass-normalised thrust:
        thrustNormDes = accDes + Vec3(0, 0, 9.81)
        #desired ang velocity 
        angVelDes = attController.get_angular_velocity(thrustNormDes, quadrocopter._att, quadrocopter._omega)
        cur_state.att = quadrocopter._att.to_array().flatten()
        cur_state.pos = quadrocopter._pos.to_list()
        cur_state.vel = quadrocopter._vel.to_list()
        cur_state.omega = quadrocopter._omega.to_array().flatten()
        cur_state.proper_acc = quadrocopter._accel.to_array().flatten()
        cur_state.cmd_collective_thrust = thrustNormDes.z 
        cur_state.cmd_bodyrates = angVelDes.to_array().flatten()

        
        # Get residual control compensation
        try:
            # Use residual control with desired position
            compensated_mot_cmds = residual_controller.run_residual_control(
                cur_state, 
                desired_pos=desPos.to_list(),
                desired_vel=[0.0, 0.0, 0.0],  # Hover
                desired_att=[0.0, 0.0, 0.0]   # Level attitude
            )
            
            # Get pure neural network output for comparison
            nn_mot_cmds = low_level_controller.run(cur_state)
            
            # Store residual for analysis
            residual = compensated_mot_cmds - nn_mot_cmds
            residualHistory[index, :] = residual
            
            # Use compensated commands
            motCmds = compensated_mot_cmds
            
        except Exception as e:
            print(f"Residual control failed at step {index}: {e}")
            # Fallback to neural network controller only
            motCmds = low_level_controller.run(cur_state)
            residualHistory[index, :] = 0
        
        # Run vehicle dynamics
        quadrocopter.run(dt, motCmds, spdCmd=True)
        
        # Store data
        times[index] = t
        inputHistory[index, :] = motCmds
        posHistory[index, :] = quadrocopter._pos.to_list()
        velHistory[index, :] = quadrocopter._vel.to_list()
        attHistory[index, :] = quadrocopter._att.to_euler_YPR()
        angVelHistory[index, :] = quadrocopter._omega.to_list()
        motForcesHistory[index, :] = quadrocopter.get_motor_forces()
    
    print("Simulation completed!")
    
    # Plot results (placeholder - will be handled by main comparison)
    # plot_residual_control_results(times, posHistory, velHistory, attHistory, 
    #                             angVelHistory, inputHistory, residualHistory, desPos)
    
    return times, posHistory, velHistory, attHistory, angVelHistory, inputHistory, residualHistory


def plot_comparison_results(nn_times, nn_posHistory, nn_velHistory, nn_attHistory, nn_angVelHistory, nn_inputHistory,
                           rc_times, rc_posHistory, rc_velHistory, rc_attHistory, rc_angVelHistory, rc_inputHistory, rc_residualHistory, desPos):
    """Plot comparison between neural network only and residual control."""
    
    fig, axes = plt.subplots(6, 2, figsize=(15, 12), sharex=True)
    
    # Position tracking comparison
    axes[0, 0].plot(nn_times, nn_posHistory[:, 0], label='x', linewidth=2)
    axes[0, 0].plot(nn_times, nn_posHistory[:, 1], label='y', linewidth=2)
    axes[0, 0].plot(nn_times, nn_posHistory[:, 2], label='z', linewidth=2)
    axes[0, 0].axhline(y=desPos.z, color='r', linestyle='--', label='Desired Z')
    axes[0, 0].set_ylabel('Position [m]')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    axes[0, 0].set_title('Neural Network Only')
    
    axes[0, 1].plot(rc_times, rc_posHistory[:, 0], label='x', linewidth=2)
    axes[0, 1].plot(rc_times, rc_posHistory[:, 1], label='y', linewidth=2)
    axes[0, 1].plot(rc_times, rc_posHistory[:, 2], label='z', linewidth=2)
    axes[0, 1].axhline(y=desPos.z, color='r', linestyle='--', label='Desired Z')
    axes[0, 1].set_ylabel('Position [m]')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    axes[0, 1].set_title('With Residual Control')
    
    # Velocity comparison
    axes[1, 0].plot(nn_times, nn_velHistory[:, 0], label='vx', linewidth=2)
    axes[1, 0].plot(nn_times, nn_velHistory[:, 1], label='vy', linewidth=2)
    axes[1, 0].plot(nn_times, nn_velHistory[:, 2], label='vz', linewidth=2)
    axes[1, 0].set_ylabel('Velocity [m/s]')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    axes[1, 1].plot(rc_times, rc_velHistory[:, 0], label='vx', linewidth=2)
    axes[1, 1].plot(rc_times, rc_velHistory[:, 1], label='vy', linewidth=2)
    axes[1, 1].plot(rc_times, rc_velHistory[:, 2], label='vz', linewidth=2)
    axes[1, 1].set_ylabel('Velocity [m/s]')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    # Attitude comparison
    axes[2, 0].plot(nn_times, nn_attHistory[:, 0] * 180/np.pi, label='Yaw', linewidth=2)
    axes[2, 0].plot(nn_times, nn_attHistory[:, 1] * 180/np.pi, label='Pitch', linewidth=2)
    axes[2, 0].plot(nn_times, nn_attHistory[:, 2] * 180/np.pi, label='Roll', linewidth=2)
    axes[2, 0].set_ylabel('Attitude [deg]')
    axes[2, 0].legend()
    axes[2, 0].grid(True)
    
    axes[2, 1].plot(rc_times, rc_attHistory[:, 0] * 180/np.pi, label='Yaw', linewidth=2)
    axes[2, 1].plot(rc_times, rc_attHistory[:, 1] * 180/np.pi, label='Pitch', linewidth=2)
    axes[2, 1].plot(rc_times, rc_attHistory[:, 2] * 180/np.pi, label='Roll', linewidth=2)
    axes[2, 1].set_ylabel('Attitude [deg]')
    axes[2, 1].legend()
    axes[2, 1].grid(True)
    
    # Angular velocity comparison
    axes[3, 0].plot(nn_times, nn_angVelHistory[:, 0], label='wx', linewidth=2)
    axes[3, 0].plot(nn_times, nn_angVelHistory[:, 1], label='wy', linewidth=2)
    axes[3, 0].plot(nn_times, nn_angVelHistory[:, 2], label='wz', linewidth=2)
    axes[3, 0].set_ylabel('Angular Velocity [rad/s]')
    axes[3, 0].legend()
    axes[3, 0].grid(True)
    
    axes[3, 1].plot(rc_times, rc_angVelHistory[:, 0], label='wx', linewidth=2)
    axes[3, 1].plot(rc_times, rc_angVelHistory[:, 1], label='wy', linewidth=2)
    axes[3, 1].plot(rc_times, rc_angVelHistory[:, 2], label='wz', linewidth=2)
    axes[3, 1].set_ylabel('Angular Velocity [rad/s]')
    axes[3, 1].legend()
    axes[3, 1].grid(True)
    
    # Motor commands comparison
    axes[4, 0].plot(nn_times, nn_inputHistory[:, 0], label='Motor 0', linewidth=2)
    axes[4, 0].plot(nn_times, nn_inputHistory[:, 1], label='Motor 1', linewidth=2)
    axes[4, 0].plot(nn_times, nn_inputHistory[:, 2], label='Motor 2', linewidth=2)
    axes[4, 0].plot(nn_times, nn_inputHistory[:, 3], label='Motor 3', linewidth=2)
    axes[4, 0].set_ylabel('Motor Commands [rad/s]')
    axes[4, 0].legend()
    axes[4, 0].grid(True)
    
    axes[4, 1].plot(rc_times, rc_inputHistory[:, 0], label='Motor 0', linewidth=2)
    axes[4, 1].plot(rc_times, rc_inputHistory[:, 1], label='Motor 1', linewidth=2)
    axes[4, 1].plot(rc_times, rc_inputHistory[:, 2], label='Motor 2', linewidth=2)
    axes[4, 1].plot(rc_times, rc_inputHistory[:, 3], label='Motor 3', linewidth=2)
    axes[4, 1].set_ylabel('Motor Commands [rad/s]')
    axes[4, 1].legend()
    axes[4, 1].grid(True)
    
    # Residual compensation
    axes[5, 0].text(0.5, 0.5, 'No Residual Control', ha='center', va='center', transform=axes[5, 0].transAxes, fontsize=14)
    axes[5, 0].set_ylabel('Residual [rad/s]')
    axes[5, 0].grid(True)
    
    axes[5, 1].plot(rc_times, rc_residualHistory[:, 0], label='Residual 0', linewidth=2)
    axes[5, 1].plot(rc_times, rc_residualHistory[:, 1], label='Residual 1', linewidth=2)
    axes[5, 1].plot(rc_times, rc_residualHistory[:, 2], label='Residual 2', linewidth=2)
    axes[5, 1].plot(rc_times, rc_residualHistory[:, 3], label='Residual 3', linewidth=2)
    axes[5, 1].set_ylabel('Residual [rad/s]')
    axes[5, 1].set_xlabel('Time [s]')
    axes[5, 1].legend()
    axes[5, 1].grid(True)
    
    plt.tight_layout()
    plt.show()
    
    # Print performance comparison
    print("\n=== Performance Comparison ===")
    
    # Neural Network Only metrics
    nn_final_pos_error = np.linalg.norm(nn_posHistory[-1, :] - [desPos.x, desPos.y, desPos.z])
    nn_avg_pos_error = np.mean(np.linalg.norm(nn_posHistory - [desPos.x, desPos.y, desPos.z], axis=1))
    print(f"Neural Network Only:")
    print(f"  Final position error: {nn_final_pos_error:.4f} m")
    print(f"  Average position error: {nn_avg_pos_error:.4f} m")
    
    # Residual Control metrics
    rc_final_pos_error = np.linalg.norm(rc_posHistory[-1, :] - [desPos.x, desPos.y, desPos.z])
    rc_avg_pos_error = np.mean(np.linalg.norm(rc_posHistory - [desPos.x, desPos.y, desPos.z], axis=1))
    rc_avg_residual_magnitude = np.mean(np.linalg.norm(rc_residualHistory, axis=1))
    print(f"\nWith Residual Control:")
    print(f"  Final position error: {rc_final_pos_error:.4f} m")
    print(f"  Average position error: {rc_avg_pos_error:.4f} m")
    print(f"  Average residual magnitude: {rc_avg_residual_magnitude:.4f} rad/s")
    
    # Improvement metrics
    pos_error_improvement = (nn_avg_pos_error - rc_avg_pos_error) / nn_avg_pos_error * 100
    print(f"\nImprovement:")
    print(f"  Position error reduction: {pos_error_improvement:.1f}%")


if __name__ == "__main__":
    print("=" * 60)
    print("Residual Control Performance Test")
    print("=" * 60)
    
    # Reset vehicle to initial state
    quadrocopter.set_position(Vec3(0, 0, 0))
    quadrocopter.set_velocity(Vec3(0, 0, 0))
    quadrocopter.set_attitude(Rotation.identity())
    quadrocopter._omega = Vec3(0, 0, 0)
    
    # Run neural network only simulation
    print("\n1. Running Neural Network Only Simulation...")
    nn_times, nn_posHistory, nn_velHistory, nn_attHistory, nn_angVelHistory, nn_inputHistory = run_nn_only_simulation()
    
    # Reset vehicle to initial state
    quadrocopter.set_position(Vec3(0, 0, 0))
    quadrocopter.set_velocity(Vec3(0, 0, 0))
    quadrocopter.set_attitude(Rotation.identity())
    quadrocopter._omega = Vec3(0, 0, 0)
    
    # Run residual control simulation
    print("\n2. Running Residual Control Simulation...")
    rc_times, rc_posHistory, rc_velHistory, rc_attHistory, rc_angVelHistory, rc_inputHistory, rc_residualHistory = run_residual_control_simulation()
    
    # Plot comparison results
    print("\n3. Generating Comparison Plots...")
    desPos = Vec3(0, 0, 1)  # Desired position
    plot_comparison_results(
        nn_times, nn_posHistory, nn_velHistory, nn_attHistory, nn_angVelHistory, nn_inputHistory,
        rc_times, rc_posHistory, rc_velHistory, rc_attHistory, rc_angVelHistory, rc_inputHistory, rc_residualHistory, desPos
    )
    
    print("\n" + "=" * 60)
    print("Test completed!")
    print("=" * 60)
