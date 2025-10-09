from __future__ import print_function, division

import numpy as np
import matplotlib.pyplot as plt

from py3dmath import Vec3, Rotation  # get from https://github.com/muellerlab/py3dmath
from vehicle import Vehicle

from positioncontroller import PositionController
from attitudecontroller import OctocopterAttitudeControllerNested
from mixer import OctocopterMixer

from adap_drone_lowlevelctrl.utils import QuadState,Model
from adap_drone_lowlevelctrl.controller import AdapLowLevelControl
from pyplot3d.utils import ypr_to_R
from animate import animate_octocopter_history
import pandas as pd

np.random.seed(0)

#==============================================================================
# Define the simulation
#==============================================================================
dt = 0.002  # sdifferent
endTime = 5 

#==============================================================================
# Define the vehicle (Octocopter)
#==============================================================================
mass = 1.5  # kg (increased for 8 motors)
Ixx = 6e-3  # increased for larger vehicle
Iyy = 12e-3  # increased for larger vehicle
Izz = 18e-3  # increased for larger vehicle
Ixy = 0
Ixz = 0
Iyz = 0
omegaSqrToDragTorque = np.matrix(np.diag([0, 0, 0.0002]))  # N.m/(rad/s)**2 (increased drag)
armLength = 0.25  # m (increased arm length for octocopter)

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
#time constants for the angle components (more responsive for trajectory tracking):
timeConstAngleRP = 0.4  # [s] - more responsive
timeConstAngleY  = 0.8  # [s] - more responsive

#gain from angular velocities (more responsive for trajectory tracking):
timeConstRatesRP = 0.15  # [s] - more responsive
timeConstRatesY  = 0.4   # [s] - more responsive

#==============================================================================
# Define the position controller
#==============================================================================
disablePositionControl = False  # Enable position control with more responsive gains
posCtrlNatFreq = 1.2  # rad/s - more responsive for trajectory tracking
posCtrlDampingRatio = 0.8  # - balanced damping for stability and responsiveness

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


# Our octocopter model as PNPNPNPN circular configuration:
#           
#           x
#           ^
#   mot7(P) | mot1(N)
#           |
#     y<----+-----
#           |
#   mot6(N) | mot2(P)
#
# Motors 1,3,5,7 are clockwise (N) - blue
# Motors 2,4,6,8 are counterclockwise (P) - red

motor_pos = armLength

# Add 8 motors in circular PNPNPNPN configuration
# Motor 1 (front-right, clockwise N)
quadrocopter.add_motor(Vec3(motor_pos*np.cos(np.pi/8), motor_pos*np.sin(np.pi/8), 0), Vec3(0,0,-1), motMinSpeed, motMaxSpeed, motSpeedSqrToThrust, motSpeedSqrToTorque, motTimeConst, motInertia, tilt_angle=TILT_ANGLE)
# Motor 2 (right, counterclockwise P)
quadrocopter.add_motor(Vec3(motor_pos*np.cos(3*np.pi/8), motor_pos*np.sin(3*np.pi/8), 0), Vec3(0,0,1), motMinSpeed, motMaxSpeed, motSpeedSqrToThrust, motSpeedSqrToTorque, motTimeConst, motInertia, tilt_angle=TILT_ANGLE)
# Motor 3 (back-right, clockwise N)
quadrocopter.add_motor(Vec3(motor_pos*np.cos(5*np.pi/8), motor_pos*np.sin(5*np.pi/8), 0), Vec3(0,0,-1), motMinSpeed, motMaxSpeed, motSpeedSqrToThrust, motSpeedSqrToTorque, motTimeConst, motInertia, tilt_angle=TILT_ANGLE)
# Motor 4 (back, counterclockwise P)
quadrocopter.add_motor(Vec3(motor_pos*np.cos(7*np.pi/8), motor_pos*np.sin(7*np.pi/8), 0), Vec3(0,0,1), motMinSpeed, motMaxSpeed, motSpeedSqrToThrust, motSpeedSqrToTorque, motTimeConst, motInertia, tilt_angle=TILT_ANGLE)
# Motor 5 (back-left, clockwise N)
quadrocopter.add_motor(Vec3(motor_pos*np.cos(9*np.pi/8), motor_pos*np.sin(9*np.pi/8), 0), Vec3(0,0,-1), motMinSpeed, motMaxSpeed, motSpeedSqrToThrust, motSpeedSqrToTorque, motTimeConst, motInertia, tilt_angle=TILT_ANGLE)
# Motor 6 (left, counterclockwise P)
quadrocopter.add_motor(Vec3(motor_pos*np.cos(11*np.pi/8), motor_pos*np.sin(11*np.pi/8), 0), Vec3(0,0,1), motMinSpeed, motMaxSpeed, motSpeedSqrToThrust, motSpeedSqrToTorque, motTimeConst, motInertia, tilt_angle=TILT_ANGLE)
# Motor 7 (front-left, clockwise N)
quadrocopter.add_motor(Vec3(motor_pos*np.cos(13*np.pi/8), motor_pos*np.sin(13*np.pi/8), 0), Vec3(0,0,-1), motMinSpeed, motMaxSpeed, motSpeedSqrToThrust, motSpeedSqrToTorque, motTimeConst, motInertia, tilt_angle=TILT_ANGLE)
# Motor 8 (front, counterclockwise P)
quadrocopter.add_motor(Vec3(motor_pos*np.cos(15*np.pi/8), motor_pos*np.sin(15*np.pi/8), 0), Vec3(0,0,1), motMinSpeed, motMaxSpeed, motSpeedSqrToThrust, motSpeedSqrToTorque, motTimeConst, motInertia, tilt_angle=TILT_ANGLE)

posControl = PositionController(posCtrlNatFreq, posCtrlDampingRatio)
attController = OctocopterAttitudeControllerNested(timeConstAngleRP, timeConstAngleY, timeConstRatesRP, timeConstRatesY)
mixer = OctocopterMixer(mass, inertiaMatrix, motor_pos, motSpeedSqrToTorque/motSpeedSqrToThrust)

# Set initial position first
quadrocopter.set_position(Vec3(0, 0, 0))
quadrocopter.set_velocity(Vec3(0, 0, 0))
quadrocopter.set_attitude(Rotation.identity())

# Sinusoidal trajectory parameters - start from initial position
trajectory_amplitude = 0.5  # meters (smaller for better tracking)
trajectory_frequency = 0.1  # Hz (slower for better tracking)
initial_pos = quadrocopter._pos  # Start trajectory from current position
    

#start at equilibrium rates:
quadrocopter._omega = Vec3(0,0,0)


#==============================================================================
# Run the simulation
#==============================================================================

numSteps = int((endTime)/dt)
index = 0

t = 0

posHistory       = np.zeros([numSteps,3])
velHistory       = np.zeros([numSteps,3])
angVelHistory    = np.zeros([numSteps,3])
attHistory       = np.zeros([numSteps,3])
motForcesHistory = np.zeros([numSteps,quadrocopter.get_num_motors()])
inputHistory     = np.zeros([numSteps,quadrocopter.get_num_motors()])
times            = np.zeros([numSteps,1])
trajectoryHistory = np.zeros([numSteps,3])  # Store desired trajectory

while index < numSteps:
    # Generate sinusoidal trajectory starting from initial position
    # Create a figure-8 pattern: x = x0 + A*sin(ωt), y = y0 + A*sin(2ωt), z = z0 + A*sin(ωt/2)
    omega = 2 * np.pi * trajectory_frequency
    desPos = Vec3(
        initial_pos.x + trajectory_amplitude * np.sin(omega * t),
        initial_pos.y + trajectory_amplitude * np.sin(2 * omega * t),
        initial_pos.z + 0.3 * trajectory_amplitude * np.sin(omega * t / 2)  # Gentle altitude variation
    )
    
    #define commands:
    accDes = posControl.get_acceleration_command(desPos, quadrocopter._pos, quadrocopter._vel)
    if disablePositionControl:
        accDes *= 0 #disable position control
        
        
    ########################################## Original version  ##########################################################
    #mass-normalised thrust:
    thrustNormDes = accDes + Vec3(0, 0, 9.81)
    angAccDes = attController.get_angular_acceleration(thrustNormDes, quadrocopter._att, quadrocopter._omega)
    motCmds = mixer.get_motor_force_cmd(thrustNormDes, angAccDes)
    
    #run the simulator
    quadrocopter.run(dt, motCmds)
    ########################################## RL Control ##########################################################
    # #mass-normalised thrust:
    # thrustNormDes = accDes + Vec3(0, 0, 9.81)
    # #desired ang velocity 
    # angVelDes = attController.get_angular_velocity(thrustNormDes, quadrocopter._att, quadrocopter._omega)
    # cur_state.att = quadrocopter._att.to_array().flatten()
    # cur_state.omega = quadrocopter._omega.to_array().flatten()
    # cur_state.proper_acc = quadrocopter._accel.to_array().flatten()
    # cur_state.cmd_collective_thrust = thrustNormDes.z 
    # cur_state.cmd_bodyrates = angVelDes.to_array().flatten()
    
    # motCmds = low_level_controller.run(cur_state)
    # #run the simulator 
    # quadrocopter.run(dt, motCmds,spdCmd=True)
    ########################################## RL Control ##########################################################

    #for plotting
    times[index] = t
    inputHistory[index,:]     = motCmds #motForceCmds
    posHistory[index,:]       = quadrocopter._pos.to_list()
    velHistory[index,:]       = quadrocopter._vel.to_list()
    attHistory[index,:]       = quadrocopter._att.to_euler_YPR()
    angVelHistory[index,:]    = quadrocopter._omega.to_list()
    motForcesHistory[index,:] = quadrocopter.get_motor_forces()
    trajectoryHistory[index,:] = desPos.to_list()  # Store desired trajectory

    # Print progress every 0.5 seconds
    if index % 250 == 0:  # Every 0.5 seconds (250 * 0.002)
        print(f"Time: {t:.2f}s, Position: [{quadrocopter._pos.x:.3f}, {quadrocopter._pos.y:.3f}, {quadrocopter._pos.z:.3f}], "
              f"Target: [{desPos.x:.3f}, {desPos.y:.3f}, {desPos.z:.3f}], "
              f"Velocity: [{quadrocopter._vel.x:.3f}, {quadrocopter._vel.y:.3f}, {quadrocopter._vel.z:.3f}], "
              f"Motor speeds: {np.mean(quadrocopter.get_motor_speeds()):.1f} rad/s")

    t += dt
    index += 1

#==============================================================================
# Make the plots
#==============================================================================
   
fig, ax = plt.subplots(5,1, sharex=True)

ax[0].plot(times, posHistory[:,0], label='x (actual)', linewidth=2)
ax[0].plot(times, posHistory[:,1], label='y (actual)', linewidth=2)
ax[0].plot(times, posHistory[:,2], label='z (actual)', linewidth=2)
ax[0].plot(times, trajectoryHistory[:,0], '--', label='x (desired)', alpha=0.7)
ax[0].plot(times, trajectoryHistory[:,1], '--', label='y (desired)', alpha=0.7)
ax[0].plot(times, trajectoryHistory[:,2], '--', label='z (desired)', alpha=0.7)
ax[1].plot(times, velHistory)
ax[2].plot(times, attHistory[:,0]*180/np.pi, label='Y')
ax[2].plot(times, attHistory[:,1]*180/np.pi, label='P')
ax[2].plot(times, attHistory[:,2]*180/np.pi, label='R')
ax[3].plot(times, angVelHistory[:,0], label='p')
ax[3].plot(times, angVelHistory[:,1], label='q')
ax[3].plot(times, angVelHistory[:,2], label='r')
ax[4].plot(times, inputHistory)
ax[4].plot(times, inputHistory)
ax[4].plot(times, motForcesHistory,':')

ax[-1].set_xlabel('Time [s]')

ax[0].set_ylabel('Pos')
ax[1].set_ylabel('Vel')
ax[2].set_ylabel('Att [deg]')
ax[3].set_ylabel('AngVel (in B)')
ax[4].set_ylabel('MotForces')

ax[0].set_xlim([0, endTime])
ax[0].legend()
ax[2].legend()
ax[3].legend()

# Add 3D trajectory plot
fig3d = plt.figure(figsize=(10, 8))
ax3d = fig3d.add_subplot(111, projection='3d')
ax3d.plot(posHistory[:,0], posHistory[:,1], posHistory[:,2], 'b-', linewidth=2, label='Actual trajectory')
ax3d.plot(trajectoryHistory[:,0], trajectoryHistory[:,1], trajectoryHistory[:,2], 'r--', linewidth=1, alpha=0.7, label='Desired trajectory')
ax3d.set_xlabel('X [m]')
ax3d.set_ylabel('Y [m]')
ax3d.set_zlabel('Z [m]')
ax3d.set_title('Octocopter Trajectory Following')
ax3d.legend()
ax3d.grid(True)

print('Ang vel: ',angVelHistory[-1,:])
print('Motor speeds: ',quadrocopter.get_motor_speeds())
plt.show()

data_dict = {
    'Time': times.flatten(),
    'PosX': posHistory[:, 0],
    'PosY': posHistory[:, 1],
    'PosZ': posHistory[:, 2],
    'DesPosX': trajectoryHistory[:, 0],
    'DesPosY': trajectoryHistory[:, 1],
    'DesPosZ': trajectoryHistory[:, 2],
    'VelX': velHistory[:, 0],
    'VelY': velHistory[:, 1],
    'VelZ': velHistory[:, 2],
    'Yaw': attHistory[:, 0],
    'Pitch': attHistory[:, 1],
    'Roll': attHistory[:, 2],
}
# Create a DataFrame from the dictionary
data = pd.DataFrame(data_dict)

# Save the DataFrame to a CSV file
data.to_csv('data/octocopter_data.csv', index=False)


# Load your data 
data = pd.read_csv('data/octocopter_data.csv')
times = data['Time'].values

posHistory = data[['PosX', 'PosY', 'PosZ']].values
attHistory = data[['Yaw','Pitch', 'Roll']].values
desiredHistory = data[['DesPosX', 'DesPosY', 'DesPosZ']].values
x = posHistory.T
desired_trajectory = desiredHistory.T
steps = len(times)

R = np.zeros((3, 3, steps))
for i in range(steps):
    ypr = attHistory[i,:]
    R[:, :, i] = ypr_to_R(ypr, degrees=False)


animate_octocopter_history(times, x, R, arm_length=0.4, tilt_angle=TILT_ANGLE)