#!/usr/bin/env python3
"""
Flow Matching Residual Control Integration Example
Based on residual_control_example.py structure to compare performance with and without flow matching residual control.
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
from residual_control_flow_matching import FlowMatchingResidualControl
import pandas as pd

from diffusys.utils import SYS_PARAMS

np.random.seed(0)

#==============================================================================
# Define the simulation
#==============================================================================
dt = 0.01  # 10ms time step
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
    
    # Mass change event parameters
    mass_change_time = 2.0  # Time when mass change occurs (seconds)
    mass_change_factor = 1.5  # Factor to multiply mass by (1.5 = 50% increase)
    mass_changed = False
    original_mass = mass
  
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
    actualMassHistory = np.zeros([numSteps, 1])  # Store actual mass over time
    inputHistory = np.zeros([numSteps, quadrocopter.get_num_motors()])
    times = np.zeros([numSteps, 1])
    
    # Run simulation
    for index in range(numSteps):
        t = index * dt

        # Mass change event
        if t >= mass_change_time and not mass_changed:
            # Apply mass change to the vehicle
            new_mass = original_mass * mass_change_factor
            quadrocopter._mass = new_mass
            mass_changed = True
            print(f"*** MASS CHANGE EVENT at t={t:.2f}s: Mass changed from {original_mass:.3f} kg to {new_mass:.3f} kg ({mass_change_factor:.1f}x increase) ***")
        
        # Store current actual mass
        actualMassHistory[index, 0] = quadrocopter._mass
        
        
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


def run_flow_matching_residual_simulation():
    """
    Run simulation with flow matching residual control compensation.
    """
    print("Running flow matching residual control simulation...")
    
    # Initialize flow matching residual control system
    residual_controller = FlowMatchingResidualControl(
        model_path='/home/dingqi/Code/uav_sim/adap_drone_lowlevelctrl/best_so_far/1020/cfm_final_model.pth',
        residual_gain=50.0,
        uncertainty_threshold=0.5,
        num_samples=5,  # Reduced for faster execution
        prediction_horizon=1
    )
    
    # Mass change event parameters
    mass_change_time = 2.0  # Time when mass change occurs (seconds)
    mass_change_factor = 1.5  # Factor to multiply mass by (1.5 = 50% increase)
    mass_changed = False
    original_mass = mass
    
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
    predictedParamsHistory = np.zeros([numSteps, 18])  # Store predicted parameters
    uncertaintyHistory = np.zeros([numSteps, 18])  # Store uncertainty estimates
    uncertaintyWeightHistory = np.zeros([numSteps, 1])  # Store uncertainty weights
    actualMassHistory = np.zeros([numSteps, 1])  # Store actual mass over time
    times = np.zeros([numSteps, 1])
    
    print("Running flow matching residual control simulation...")
    
    # Run simulation
    for index in range(numSteps):
        t = index * dt
        
        # Mass change event
        if t >= mass_change_time and not mass_changed:
            # Apply mass change to the vehicle
            new_mass = original_mass * mass_change_factor
            quadrocopter._mass = new_mass
            mass_changed = True
            print(f"*** MASS CHANGE EVENT at t={t:.2f}s: Mass changed from {original_mass:.3f} kg to {new_mass:.3f} kg ({mass_change_factor:.1f}x increase) ***")
        
        # Store current actual mass
        actualMassHistory[index, 0] = quadrocopter._mass
        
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

        
        # Get flow matching residual control compensation
        try:

            nn_commands = low_level_controller.run(cur_state)
            # Use flow matching residual control with desired position
            residual_commands, info = residual_controller.run_residual_control(
                cur_state, 
                nn_commands=nn_commands,
                desired_pos=desPos.to_list(),
                desired_vel=[0.0, 0.0, 0.0],  # Hover
                desired_att=[0.0, 0.0, 0.0]   # Level attitude
            )
            
            # Store residual for analysis
            residualHistory[index, :] = residual_commands
            
            # Store flow matching information
            predictedParamsHistory[index, :] = info['predicted_params']
            uncertaintyHistory[index, :] = info['uncertainty']
            uncertaintyWeightHistory[index, 0] = info['uncertainty_weight']
            
            # Use compensated commands
            motCmds = nn_commands + residual_commands
            
        except Exception as e:
            print(f"Flow matching residual control failed at step {index}: {e}")
            # Fallback to neural network controller only
            motCmds = low_level_controller.run(cur_state)
            residualHistory[index, :] = 0
            predictedParamsHistory[index, :] = 0
            uncertaintyHistory[index, :] = 0
            uncertaintyWeightHistory[index, 0] = 0
        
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
    
    print("Flow matching residual control simulation completed!")
    
    return times, posHistory, velHistory, attHistory, angVelHistory, inputHistory, residualHistory, predictedParamsHistory, uncertaintyHistory, uncertaintyWeightHistory, actualMassHistory


def plot_comparison_results(nn_times, nn_posHistory, nn_velHistory, nn_attHistory, nn_angVelHistory, nn_inputHistory,
                           fm_times, fm_posHistory, fm_velHistory, fm_attHistory, fm_angVelHistory, fm_inputHistory, 
                           fm_residualHistory, fm_predictedParamsHistory, fm_uncertaintyHistory, fm_uncertaintyWeightHistory, fm_actualMassHistory, desPos):
    """Plot comparison between neural network only and flow matching residual control."""
    
    fig, axes = plt.subplots(7, 2, figsize=(18, 16), sharex=True)
    
    # Position tracking comparison
    axes[0, 0].plot(nn_times, nn_posHistory[:, 0], label='x', linewidth=2)
    axes[0, 0].plot(nn_times, nn_posHistory[:, 1], label='y', linewidth=2)
    axes[0, 0].plot(nn_times, nn_posHistory[:, 2], label='z', linewidth=2)
    axes[0, 0].axhline(y=desPos.z, color='r', linestyle='--', label='Desired Z')
    axes[0, 0].set_ylabel('Position [m]')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    axes[0, 0].set_title('Neural Network Only')
    
    axes[0, 1].plot(fm_times, fm_posHistory[:, 0], label='x', linewidth=2)
    axes[0, 1].plot(fm_times, fm_posHistory[:, 1], label='y', linewidth=2)
    axes[0, 1].plot(fm_times, fm_posHistory[:, 2], label='z', linewidth=2)
    axes[0, 1].axhline(y=desPos.z, color='r', linestyle='--', label='Desired Z')
    axes[0, 1].set_ylabel('Position [m]')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    axes[0, 1].set_title('With Flow Matching Residual Control')
    
    # Velocity comparison
    axes[1, 0].plot(nn_times, nn_velHistory[:, 0], label='vx', linewidth=2)
    axes[1, 0].plot(nn_times, nn_velHistory[:, 1], label='vy', linewidth=2)
    axes[1, 0].plot(nn_times, nn_velHistory[:, 2], label='vz', linewidth=2)
    axes[1, 0].set_ylabel('Velocity [m/s]')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    axes[1, 1].plot(fm_times, fm_velHistory[:, 0], label='vx', linewidth=2)
    axes[1, 1].plot(fm_times, fm_velHistory[:, 1], label='vy', linewidth=2)
    axes[1, 1].plot(fm_times, fm_velHistory[:, 2], label='vz', linewidth=2)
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
    
    axes[2, 1].plot(fm_times, fm_attHistory[:, 0] * 180/np.pi, label='Yaw', linewidth=2)
    axes[2, 1].plot(fm_times, fm_attHistory[:, 1] * 180/np.pi, label='Pitch', linewidth=2)
    axes[2, 1].plot(fm_times, fm_attHistory[:, 2] * 180/np.pi, label='Roll', linewidth=2)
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
    
    axes[3, 1].plot(fm_times, fm_angVelHistory[:, 0], label='wx', linewidth=2)
    axes[3, 1].plot(fm_times, fm_angVelHistory[:, 1], label='wy', linewidth=2)
    axes[3, 1].plot(fm_times, fm_angVelHistory[:, 2], label='wz', linewidth=2)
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
    
    axes[4, 1].plot(fm_times, fm_inputHistory[:, 0], label='Motor 0', linewidth=2)
    axes[4, 1].plot(fm_times, fm_inputHistory[:, 1], label='Motor 1', linewidth=2)
    axes[4, 1].plot(fm_times, fm_inputHistory[:, 2], label='Motor 2', linewidth=2)
    axes[4, 1].plot(fm_times, fm_inputHistory[:, 3], label='Motor 3', linewidth=2)
    axes[4, 1].set_ylabel('Motor Commands [rad/s]')
    axes[4, 1].legend()
    axes[4, 1].grid(True)
    
    # Residual compensation
    axes[5, 0].text(0.5, 0.5, 'No Residual Control', ha='center', va='center', transform=axes[5, 0].transAxes, fontsize=14)
    axes[5, 0].set_ylabel('Residual [rad/s]')
    axes[5, 0].grid(True)
    
    axes[5, 1].plot(fm_times, fm_residualHistory[:, 0], label='Residual 0', linewidth=2)
    axes[5, 1].plot(fm_times, fm_residualHistory[:, 1], label='Residual 1', linewidth=2)
    axes[5, 1].plot(fm_times, fm_residualHistory[:, 2], label='Residual 2', linewidth=2)
    axes[5, 1].plot(fm_times, fm_residualHistory[:, 3], label='Residual 3', linewidth=2)
    axes[5, 1].set_ylabel('Residual [rad/s]')
    axes[5, 1].legend()
    axes[5, 1].grid(True)
    
    # Flow matching specific plots
    axes[6, 0].text(0.5, 0.5, 'No Flow Matching', ha='center', va='center', transform=axes[6, 0].transAxes, fontsize=14)
    axes[6, 0].set_ylabel('Flow Matching Info')
    axes[6, 0].grid(True)
    
    # Predicted parameters (key ones: mass, arm length, thrust coefficient)
    axes[6, 1].plot(fm_times, fm_predictedParamsHistory[:, 0], label='Predicted Mass', linewidth=2)
    axes[6, 1].plot(fm_times, fm_predictedParamsHistory[:, 1], label='Predicted Arm Length', linewidth=2)
    axes[6, 1].plot(fm_times, fm_predictedParamsHistory[:, 2], label='Predicted Thrust Coeff', linewidth=2)
    axes[6, 1].set_ylabel('Predicted Parameters')
    axes[6, 1].set_xlabel('Time [s]')
    axes[6, 1].legend()
    axes[6, 1].grid(True)
    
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
    
    # Flow Matching Residual Control metrics
    fm_final_pos_error = np.linalg.norm(fm_posHistory[-1, :] - [desPos.x, desPos.y, desPos.z])
    fm_avg_pos_error = np.mean(np.linalg.norm(fm_posHistory - [desPos.x, desPos.y, desPos.z], axis=1))
    fm_avg_residual_magnitude = np.mean(np.linalg.norm(fm_residualHistory, axis=1))
    fm_avg_uncertainty_weight = np.mean(fm_uncertaintyWeightHistory)
    print(f"\nWith Flow Matching Residual Control:")
    print(f"  Final position error: {fm_final_pos_error:.4f} m")
    print(f"  Average position error: {fm_avg_pos_error:.4f} m")
    print(f"  Average residual magnitude: {fm_avg_residual_magnitude:.4f} rad/s")
    print(f"  Average uncertainty weight: {fm_avg_uncertainty_weight:.4f}")
    
    # Improvement metrics
    pos_error_improvement = (nn_avg_pos_error - fm_avg_pos_error) / nn_avg_pos_error * 100
    print(f"\nImprovement:")
    print(f"  Position error reduction: {pos_error_improvement:.1f}%")
    
    # Flow matching specific metrics
    print(f"\nFlow Matching Analysis:")
    print(f"  Average predicted mass: {np.mean(fm_predictedParamsHistory[:, 0]):.4f} kg (true: {mass:.4f})")
    print(f"  Average predicted arm length: {np.mean(fm_predictedParamsHistory[:, 1]):.4f} m (true: {armLength:.4f})")
    print(f"  Average uncertainty: {np.mean(np.mean(fm_uncertaintyHistory, axis=1)):.4f}")
    
    # Comprehensive parameter analysis
    print(f"\n" + "="*80)
    print(f"COMPREHENSIVE PARAMETER ANALYSIS - ALL 18 SYSTEM PARAMETERS")
    print(f"="*80)
    
    # Parameter names for the 18 system parameters
    param_names = SYS_PARAMS
    
    # True parameter values (for reference)
    true_values = [
        mass, armLength, Ixx, Iyy, Izz,
        0, 0, 0, motSpeedSqrToTorque / motSpeedSqrToThrust, motSpeedSqrToThrust, 
        omegaSqrToDragTorque[0,0], omegaSqrToDragTorque[1,1], omegaSqrToDragTorque[2,2], 
        motMaxSpeed,
        1.0, 1.0, 1.0, 1.0,
    ]
    
    # Calculate overall statistics
    overall_avg = np.mean(fm_predictedParamsHistory, axis=0)
    overall_std = np.std(fm_predictedParamsHistory, axis=0)
    
    print(f"\nOverall Parameter Statistics (entire simulation):")
    print(f"{'Parameter':<20} {'True Value':<12} {'Predicted Avg':<12} {'Std Dev':<12} {'Error':<12} {'Error %':<10}")
    print(f"{'-'*20} {'-'*12} {'-'*12} {'-'*12} {'-'*12} {'-'*10}")
    
    for i, name in enumerate(param_names):
        true_val = true_values[i]
        pred_avg = overall_avg[i]
        pred_std = overall_std[i]
        error = pred_avg - true_val
        error_pct = (error / true_val * 100) if true_val != 0 else 0
        
        print(f"{name:<20} {true_val:<12.6f} {pred_avg:<12.6f} {pred_std:<12.6f} {error:<12.6f} {error_pct:<10.2f}%")
    
    # Mass change event analysis (before vs after mass change)
    mass_change_index = int(2.0 / dt)  # Index when mass change occurs
    if mass_change_index < len(fm_predictedParamsHistory):
        before_change_avg = np.mean(fm_predictedParamsHistory[:mass_change_index, :], axis=0)
        after_change_avg = np.mean(fm_predictedParamsHistory[mass_change_index:, :], axis=0)
        
        print(f"\nMass Change Event Analysis (before vs after t=2.0s):")
        print(f"{'Parameter':<20} {'Before Event':<12} {'After Event':<12} {'Change':<12} {'Change %':<10}")
        print(f"{'-'*20} {'-'*12} {'-'*12} {'-'*12} {'-'*10}")
        
        changes = []

        for i, name in enumerate(param_names):
            before_val = before_change_avg[i]
            after_val = after_change_avg[i]
            change = after_val - before_val
            change_pct = (change / before_val * 100) if before_val != 0 else 0
            changes.append((i, name, before_val, after_val, change, change_pct))
            
            print(f"{name:<20} {before_val:<12.6f} {after_val:<12.6f} {change:<12.6f} {change_pct:<10.2f}%")
        
        # Mass-specific analysis
        print(f"\nMass Change Event Details:")
        print(f"  Mass change occurred at t=2.0s")
        print(f"  Actual mass before: {np.mean(fm_actualMassHistory[:mass_change_index, 0]):.4f} kg")
        print(f"  Actual mass after: {np.mean(fm_actualMassHistory[mass_change_index:, 0]):.4f} kg")
        print(f"  Predicted mass before: {before_change_avg[0]:.4f} kg")
        print(f"  Predicted mass after: {after_change_avg[0]:.4f} kg")
        print(f"  Mass prediction change: {changes[0][4]:.4f} kg ({changes[0][5]:.2f}%)")
        
        # Calculate adaptation time (when predicted mass gets close to actual)
        post_change_pred = fm_predictedParamsHistory[mass_change_index:, 0]
        post_change_actual = fm_actualMassHistory[mass_change_index:, 0]
        mass_error = np.abs(post_change_pred - post_change_actual)
        adaptation_threshold = 0.1  # 0.1 kg tolerance
        adapted_indices = np.where(mass_error < adaptation_threshold)[0]
        if len(adapted_indices) > 0:
            adaptation_time = 2.0 + adapted_indices[0] * dt
            print(f"  Adaptation time: {adaptation_time:.2f}s (mass error < {adaptation_threshold} kg)")
        else:
            print(f"  Adaptation: Not achieved within simulation time")
    else:
        print(f"\nMass Change Event Analysis: Not enough data points for analysis")
        changes = []
    
    # Find the most significant changes
    changes_by_abs_change = sorted(changes, key=lambda x: abs(x[4]), reverse=True)
    changes_by_pct_change = sorted(changes, key=lambda x: abs(x[5]), reverse=True)
    
    print(f"\n" + "="*60)
    print(f"MOST SIGNIFICANT CHANGES")
    print(f"="*60)
    
    print(f"\nTop 5 Changes by Absolute Value:")
    for i, (param_idx, name, first, second, change, change_pct) in enumerate(changes_by_abs_change[:5]):
        print(f"  {i+1}. {name}: {change:.6f} ({change_pct:.2f}%)")
    
    print(f"\nTop 5 Changes by Percentage:")
    for i, (param_idx, name, first, second, change, change_pct) in enumerate(changes_by_pct_change[:5]):
        print(f"  {i+1}. {name}: {change_pct:.2f}% ({change:.6f})")
    
    # Parameter stability analysis
    print(f"\n" + "="*60)
    print(f"PARAMETER STABILITY ANALYSIS")
    print(f"="*60)
    
    # Calculate coefficient of variation (std/mean) for each parameter
    cv_values = []
    for i, name in enumerate(param_names):
        if overall_avg[i] != 0:
            cv = overall_std[i] / abs(overall_avg[i])
            cv_values.append((i, name, cv))
        else:
            cv_values.append((i, name, float('inf')))
    
    # Sort by coefficient of variation (most variable first)
    cv_values.sort(key=lambda x: x[2], reverse=True)
    
    print(f"\nParameter Variability (Coefficient of Variation = std/mean):")
    print(f"{'Parameter':<20} {'Coeff of Variation':<20} {'Interpretation':<20}")
    print(f"{'-'*20} {'-'*20} {'-'*20}")
    
    for i, (param_idx, name, cv) in enumerate(cv_values):
        if cv == float('inf'):
            interpretation = "Infinite (mean=0)"
        elif cv < 0.1:
            interpretation = "Very Stable"
        elif cv < 0.3:
            interpretation = "Stable"
        elif cv < 0.5:
            interpretation = "Moderate"
        elif cv < 1.0:
            interpretation = "Variable"
        else:
            interpretation = "Very Variable"
        
        print(f"{name:<20} {cv:<20.4f} {interpretation:<20}")
    
    print(f"\n" + "="*80)


if __name__ == "__main__":
    print("=" * 60)
    print("Flow Matching Residual Control Performance Test")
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
    
    # Run flow matching residual control simulation
    print("\n2. Running Flow Matching Residual Control Simulation...")
    fm_times, fm_posHistory, fm_velHistory, fm_attHistory, fm_angVelHistory, fm_inputHistory, fm_residualHistory, fm_predictedParamsHistory, fm_uncertaintyHistory, fm_uncertaintyWeightHistory, fm_actualMassHistory = run_flow_matching_residual_simulation()
    
    # Plot comparison results
    print("\n3. Generating Comparison Plots...")
    desPos = Vec3(0, 0, 1)  # Desired position
    plot_comparison_results(
        nn_times, nn_posHistory, nn_velHistory, nn_attHistory, nn_angVelHistory, nn_inputHistory,
        fm_times, fm_posHistory, fm_velHistory, fm_attHistory, fm_angVelHistory, fm_inputHistory, 
        fm_residualHistory, fm_predictedParamsHistory, fm_uncertaintyHistory, fm_uncertaintyWeightHistory, fm_actualMassHistory, desPos
    )
    
    print("\n" + "=" * 60)
    print("Test completed!")
    print("=" * 60)
