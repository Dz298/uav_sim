#!/usr/bin/env python3


import numpy as np
from py3dmath import Vec3, Rotation
import copy
from vehicle import Vehicle
from adap_drone_lowlevelctrl.utils import QuadState
from adap_drone_lowlevelctrl.controller import AdapLowLevelControl


class ResidualControl:
    """
    Residual Control system that adds compensation to neural network controller output.
    
    The system uses ground truth vehicle dynamics to predict the outcome of NN commands
    and computes residual motor commands to improve tracking performance.
    """
    
    def __init__(self, 
                 mass=0.985,
                 inertia_matrix=None,
                 arm_length=0.177,
                 mot_speed_sqr_to_thrust=7.6e-6,
                 mot_speed_sqr_to_torque=1.1e-7,
                 mot_time_const=0.06,
                 mot_inertia=15e-6,
                 mot_min_speed=0,
                 mot_max_speed=950,
                 tilt_angle=np.deg2rad(0),
                 omega_sqr_to_drag_torque=np.diag([0, 0, 0.00014]),
                 disturbance_torque_std=0e-3,
                 dt=0.002,
                 prediction_horizon=5,
                 residual_gain=1.0):
        """
        Initialize the residual control system.
        
        Args:
            mass: Vehicle mass (kg)
            inertia_matrix: Vehicle inertia matrix (3x3)
            arm_length: Motor arm length (m)
            mot_speed_sqr_to_thrust: Motor thrust coefficient
            mot_speed_sqr_to_torque: Motor torque coefficient
            mot_time_const: Motor time constant (s)
            mot_inertia: Motor inertia (kg.m^2)
            mot_min_speed: Minimum motor speed (rad/s)
            mot_max_speed: Maximum motor speed (rad/s)
            tilt_angle: Motor tilt angle (rad)
            omega_sqr_to_drag_torque: Drag torque coefficient matrix
            disturbance_torque_std: Disturbance torque standard deviation
            dt: Time step (s)
            prediction_horizon: Number of steps to predict ahead
            residual_gain: Gain for residual compensation (0.0 = no compensation, 1.0 = full compensation)
        """
        
        # Vehicle parameters
        self.mass = mass
        if inertia_matrix is None:
            self.inertia_matrix = np.matrix([[4e-3, 0, 0], 
                                           [0, 8e-3, 0], 
                                           [0, 0, 12e-3]])
        else:
            self.inertia_matrix = inertia_matrix
            
        self.arm_length = arm_length
        self.mot_speed_sqr_to_thrust = mot_speed_sqr_to_thrust
        self.mot_speed_sqr_to_torque = mot_speed_sqr_to_torque
        self.mot_time_const = mot_time_const
        self.mot_inertia = mot_inertia
        self.mot_min_speed = mot_min_speed
        self.mot_max_speed = mot_max_speed
        self.tilt_angle = tilt_angle
        self.omega_sqr_to_drag_torque = omega_sqr_to_drag_torque
        self.disturbance_torque_std = disturbance_torque_std
        
        # Control parameters
        self.dt = dt
        self.prediction_horizon = prediction_horizon
        self.residual_gain = residual_gain
        
        # Initialize ground truth vehicle model
        self._init_ground_truth_model()
        
        # Initialize neural network controller
        self.nn_controller = AdapLowLevelControl()
        self.nn_controller.set_max_motor_spd(mot_max_speed)
        
        # Residual control gains
        self.kp_pos = np.array([2.0, 2.0, 5.0])  # Position error gains
        self.kp_vel = np.array([1.0, 1.0, 2.0])  # Velocity error gains
        self.kp_att = np.array([3.0, 3.0, 1.0])  # Attitude error gains
        self.kp_omega = np.array([0.5, 0.5, 0.5])  # Angular velocity error gains
        
        # Motor mixing matrix (simplified)
        self._init_motor_mixing()
        
    def _init_ground_truth_model(self):
        """Initialize the ground truth vehicle model."""
        self.gt_vehicle = Vehicle(
            self.mass, 
            self.inertia_matrix, 
            self.omega_sqr_to_drag_torque, 
            self.disturbance_torque_std
        )
        
        # Add motors in quadcopter configuration
        motor_pos = self.arm_length * (2**0.5)
        
        # Motor 0 (front-right)
        self.gt_vehicle.add_motor(
            Vec3(motor_pos, -motor_pos, 0), Vec3(0, 0, 1),
            self.mot_min_speed, self.mot_max_speed,
            self.mot_speed_sqr_to_thrust, self.mot_speed_sqr_to_torque,
            self.mot_time_const, self.mot_inertia, tilt_angle=self.tilt_angle
        )
        # Motor 1 (back-right)
        self.gt_vehicle.add_motor(
            Vec3(-motor_pos, -motor_pos, 0), Vec3(0, 0, -1),
            self.mot_min_speed, self.mot_max_speed,
            self.mot_speed_sqr_to_thrust, self.mot_speed_sqr_to_torque,
            self.mot_time_const, self.mot_inertia, tilt_angle=self.tilt_angle
        )
        # Motor 2 (back-left)
        self.gt_vehicle.add_motor(
            Vec3(-motor_pos, motor_pos, 0), Vec3(0, 0, 1),
            self.mot_min_speed, self.mot_max_speed,
            self.mot_speed_sqr_to_thrust, self.mot_speed_sqr_to_torque,
            self.mot_time_const, self.mot_inertia, tilt_angle=self.tilt_angle
        )
        # Motor 3 (front-left)
        self.gt_vehicle.add_motor(
            Vec3(motor_pos, motor_pos, 0), Vec3(0, 0, -1),
            self.mot_min_speed, self.mot_max_speed,
            self.mot_speed_sqr_to_thrust, self.mot_speed_sqr_to_torque,
            self.mot_time_const, self.mot_inertia, tilt_angle=self.tilt_angle
        )
    
    def _init_motor_mixing(self):
        """Initialize motor mixing matrix for residual control using proper mixer."""
        # Use the same mixer as in mixer.py
        l = self.arm_length
        k = self.mot_speed_sqr_to_torque / self.mot_speed_sqr_to_thrust
        
        # Mixer matrix (same as in mixer.py)
        M = np.array([
            [1,  1,  1,  1],    # Thrust (all motors contribute equally)
            [-l, -l,  l,  l],   # Roll (motors 2,3 vs 0,1)
            [-l,  l,  l, -l],   # Pitch (motors 1,2 vs 0,3)
            [-k,  k, -k,  k]    # Yaw (alternating directions with thrust-to-torque ratio)
        ])
        
        # Inverse mixer matrix for converting desired forces to motor commands
        self.motor_mixing_inv = np.linalg.inv(M)
    
    def _convert_quadstate_to_vehicle(self, quad_state):
        """Convert QuadState to Vehicle state for ground truth prediction."""
        vehicle_state = copy.deepcopy(self.gt_vehicle)
        
        # Set position
        vehicle_state._pos = Vec3(quad_state.pos[0], quad_state.pos[1], quad_state.pos[2])
        
        # Set velocity
        vehicle_state._vel = Vec3(quad_state.vel[0], quad_state.vel[1], quad_state.vel[2])
        
        # Set attitude (convert from quaternion to Rotation)
        quat = quad_state.att  # [w, x, y, z]
        vehicle_state._att = Rotation.from_list([quat[0], quat[1], quat[2], quat[3]])
        
        # Set angular velocity
        vehicle_state._omega = Vec3(quad_state.omega[0], quad_state.omega[1], quad_state.omega[2])
        
        return vehicle_state
    
    def _predict_trajectory(self, initial_state, motor_commands, horizon):
        """
        Predict trajectory using ground truth vehicle dynamics.
        
        Args:
            initial_state: Initial vehicle state
            motor_commands: Motor commands for the horizon (horizon x 4)
            horizon: Prediction horizon
            
        Returns:
            predicted_states: List of predicted states
        """
        predicted_states = []
        
        # Create a copy of the ground truth vehicle for prediction
        pred_vehicle = copy.deepcopy(initial_state)
        
        try:
            for t in range(horizon):
                # Get motor commands for this time step
                if t < len(motor_commands):
                    mot_cmds = motor_commands[t]
                else:
                    mot_cmds = motor_commands[-1]  # Use last command if horizon is longer
                
                # Ensure motor commands are within bounds
                mot_cmds = np.clip(mot_cmds, self.mot_min_speed, self.mot_max_speed)
                
                # Run ground truth vehicle dynamics
                pred_vehicle.run(self.dt, mot_cmds, spdCmd=True)
                
                # Store state
                state = {
                    'pos': pred_vehicle._pos.to_list(),
                    'vel': pred_vehicle._vel.to_list(),
                    'att': pred_vehicle._att.to_euler_YPR(),
                    'omega': pred_vehicle._omega.to_list()
                }
                predicted_states.append(state)
                
        except Exception as e:
            print(f"Warning: Ground truth dynamics error: {e}")
            # Fallback to simple prediction
            current_state = {
                'pos': initial_state._pos.to_list(),
                'vel': initial_state._vel.to_list(),
                'att': initial_state._att.to_euler_YPR(),
                'omega': initial_state._omega.to_list()
            }
            
            for t in range(horizon):
                # Simple linear prediction
                current_state['pos'] = np.array(current_state['pos']) + np.array(current_state['vel']) * self.dt
                current_state['vel'] = np.array(current_state['vel']) + np.array([0, 0, -9.81]) * self.dt
                predicted_states.append(current_state.copy())
        
        return predicted_states
    
    def _compute_residual_compensation(self, current_state, desired_state, nn_commands):
        """
        Compute residual compensation for neural network commands.
        
        Args:
            current_state: Current vehicle state
            desired_state: Desired vehicle state
            nn_commands: Neural network motor commands
            
        Returns:
            residual_commands: Residual motor commands to add to NN output
        """
        # Predict what the NN commands will do
        predicted_states = self._predict_trajectory(current_state, [nn_commands], self.prediction_horizon)
        
        # Get the final predicted state
        predicted_final = predicted_states[-1]
        
        # Compute errors
        pos_error = np.array(desired_state['pos']) - np.array(predicted_final['pos'])
        vel_error = np.array(desired_state['vel']) - np.array(predicted_final['vel'])
        att_error = np.array(desired_state['att']) - np.array(predicted_final['att'])
        omega_error = np.array(desired_state['omega']) - np.array(predicted_final['omega'])
        
        # Compute desired forces and torques for compensation
        # [total_thrust, roll_torque, pitch_torque, yaw_torque]
        desired_forces = np.zeros(4)
        
        # Position compensation (affects total thrust)
        # Convert position/velocity errors to desired acceleration
        pos_acc = np.dot(self.kp_pos, pos_error)
        vel_acc = np.dot(self.kp_vel, vel_error)
        total_acc = pos_acc + vel_acc
        
        # Convert acceleration to thrust (mass-normalized)
        desired_forces[0] = self.mass * (total_acc + 9.81)  # Include gravity compensation
        
        # Attitude compensation (affects torques)
        # Convert attitude errors to desired angular accelerations
        roll_acc = np.dot(self.kp_att[:2], att_error[:2])  # Roll
        pitch_acc = np.dot(self.kp_att[1:], att_error[1:])  # Pitch
        yaw_acc = np.dot(self.kp_omega, omega_error)  # Yaw
        
        # Convert angular accelerations to torques using inertia matrix
        desired_forces[1] = self.inertia_matrix[0, 0] * roll_acc   # Roll torque
        desired_forces[2] = self.inertia_matrix[1, 1] * pitch_acc  # Pitch torque
        desired_forces[3] = self.inertia_matrix[2, 2] * yaw_acc    # Yaw torque
        
        # Convert desired forces to motor commands using motor mixing
        residual_commands = self.motor_mixing_inv @ desired_forces
        
        # Scale by residual gain
        residual_commands *= self.residual_gain
        
        # Ensure residual commands are reasonable
        max_residual = 50.0  # rad/s
        residual_commands = np.clip(residual_commands, -max_residual, max_residual)
        
        return residual_commands
    
    def run_residual_control(self, quad_state, desired_pos, desired_vel=None, desired_att=None):
        """
        Main interface for residual control.
        
        Args:
            quad_state: Current quadrotor state (QuadState)
            desired_pos: Desired position (Vec3 or list)
            desired_vel: Desired velocity (Vec3 or list, optional)
            desired_att: Desired attitude (Rotation or list, optional)
            
        Returns:
            compensated_motor_commands: Final motor commands with residual compensation
        """
        # Convert inputs to consistent format
        if isinstance(desired_pos, Vec3):
            desired_pos = desired_pos.to_list()
        if desired_vel is None:
            desired_vel = [0.0, 0.0, 0.0]
        elif isinstance(desired_vel, Vec3):
            desired_vel = desired_vel.to_list()
        if desired_att is None:
            desired_att = [0.0, 0.0, 0.0]  # [yaw, pitch, roll]
        elif isinstance(desired_att, Rotation):
            desired_att = desired_att.to_euler_YPR().tolist()
        
        # Create desired state
        desired_state = {
            'pos': desired_pos,
            'vel': desired_vel,
            'att': desired_att,
            'omega': [0.0, 0.0, 0.0]  # Assume desired angular velocity is zero
        }
        
        # Get neural network controller output
        nn_commands = self.nn_controller.run(quad_state)
        
        # Convert QuadState to Vehicle state for prediction
        current_vehicle_state = self._convert_quadstate_to_vehicle(quad_state)
        
        # Compute residual compensation
        residual_commands = self._compute_residual_compensation(
            current_vehicle_state, desired_state, nn_commands
        )
        
        # Add residual to neural network output
        compensated_commands = nn_commands + residual_commands
        
        # Ensure final commands are within bounds
        compensated_commands = np.clip(
            compensated_commands, 
            self.mot_min_speed, 
            self.mot_max_speed
        )
        
        return compensated_commands
    
    def update_gains(self, kp_pos=None, kp_vel=None, kp_att=None, kp_omega=None, residual_gain=None):
        """Update control gains."""
        if kp_pos is not None:
            self.kp_pos = np.array(kp_pos)
        if kp_vel is not None:
            self.kp_vel = np.array(kp_vel)
        if kp_att is not None:
            self.kp_att = np.array(kp_att)
        if kp_omega is not None:
            self.kp_omega = np.array(kp_omega)
        if residual_gain is not None:
            self.residual_gain = residual_gain
    
    def get_residual_statistics(self):
        """Get statistics about residual control performance."""
        # This could track performance metrics over time
        return {
            'residual_gain': self.residual_gain,
            'prediction_horizon': self.prediction_horizon,
            'kp_pos': self.kp_pos.tolist(),
            'kp_vel': self.kp_vel.tolist(),
            'kp_att': self.kp_att.tolist(),
            'kp_omega': self.kp_omega.tolist()
        }