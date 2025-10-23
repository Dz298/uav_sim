#!/usr/bin/env python3
"""
Residual Control System using Flow-Matching based System Identification

This module provides residual compensation for a neural network-based quadrotor controller
using flow-matching predictions of system parameters with uncertainty quantification.

The system works by:
1. Using flow-matching model to predict system parameters from observations
2. Quantifying uncertainty through multiple sampling
3. Computing residual compensation based on predicted parameters and uncertainty
4. Adding the residual to the neural network output

Author: AI Assistant
Date: 2024
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from py3dmath import Vec3, Rotation
import copy
from vehicle import Vehicle
from adap_drone_lowlevelctrl.utils import QuadState
from adap_drone_lowlevelctrl.controller import AdapLowLevelControl
import os
import sys

# Add the diffusys directory to path to import utils
sys.path.append(os.path.join(os.path.dirname(__file__), 'diffusys'))
from utils import SYS_PARAMS, unnormalize


class FlowMatchingResidualControl:
    """
    Residual Control system using flow-matching based system identification.
    
    This system uses a flow-matching model to predict UAV system parameters from
    observations and computes residual motor commands to improve tracking performance.
    """
    
    def __init__(self, 
                 # Flow matching model parameters
                 model_path='/home/dingqi/Code/uav_sim/adap_drone_lowlevelctrl/best_so_far/1020/cfm_final_model.pth',
                 mean_path='/home/dingqi/Code/uav_sim/adap_drone_lowlevelctrl/best_so_far/1020/mean_1020.csv',
                 var_path='/home/dingqi/Code/uav_sim/adap_drone_lowlevelctrl/best_so_far/1020/var_1020.csv',
                 # Model architecture parameters
                 latent_size=7,
                 sys_id_size=18,
                 hidden_dim=256,
                 num_layers=4,
                 # Control parameters
                 dt=0.002,
                 prediction_horizon=1,
                 residual_gain=1.0,
                 uncertainty_threshold=0.5,
                 # Sampling parameters for uncertainty quantification
                 num_samples=10,
                 # Device
                 device=None):
        """
        Initialize the flow-matching residual control system.
        
        Args:
            model_path: Path to the trained flow-matching model
            mean_path: Path to the normalization mean file
            var_path: Path to the normalization variance file
            latent_size: Size of the latent state representation
            sys_id_size: Number of system parameters to predict
            hidden_dim: Hidden dimension of the flow-matching network
            num_layers: Number of layers in the flow-matching network
            dt: Time step (s)
            prediction_horizon: Number of steps to predict ahead
            residual_gain: Gain for residual compensation
            uncertainty_threshold: Threshold for uncertainty-based weighting
            num_samples: Number of samples for uncertainty quantification
            device: PyTorch device (auto-detect if None)
        """
        
        # Set device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device
            
        # Model parameters
        self.latent_size = latent_size
        self.sys_id_size = sys_id_size
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # Control parameters
        self.dt = dt
        self.prediction_horizon = prediction_horizon
        self.residual_gain = residual_gain
        self.uncertainty_threshold = uncertainty_threshold
        self.num_samples = num_samples
        
        # System parameters
        self.sys_params = SYS_PARAMS
        
        # Load normalization parameters
        self._load_normalization_params(mean_path, var_path)
        
        # Initialize neural network controller (includes encoder)
        self.nn_controller = AdapLowLevelControl()
        
        # Initialize flow-matching model
        self._init_flow_matching_model(model_path)
        
        # Initialize vehicle model (will be updated with predicted parameters)
        self._init_vehicle_model()
        
        # Residual control gains
        self.kp_pos = np.array([2.0, 2.0, 5.0])  # Position error gains
        self.kp_vel = np.array([1.0, 1.0, 2.0])  # Velocity error gains
        self.kp_att = np.array([3.0, 3.0, 1.0])  # Attitude error gains
        self.kp_omega = np.array([0.5, 0.5, 0.5])  # Angular velocity error gains
        
        # Motor mixing matrix (will be updated with predicted parameters)
        self._init_motor_mixing()
        
        # History for latent state estimation
        self.state_history = []
        self.max_history_length = 100
        
    def _load_normalization_params(self, mean_path, var_path):
        """Load normalization parameters from CSV files."""
        # Load the raw normalization parameters
        self.obs_mean = np.loadtxt(mean_path, delimiter=' ')
        self.obs_var = np.loadtxt(var_path, delimiter=' ')
        
        print(f"Loaded normalization parameters:")
        print(f"  Mean shape: {self.obs_mean.shape}")
        print(f"  Var shape: {self.obs_var.shape}")
        
        # Create a dataset instance to get the proper normalization
        # This ensures we use the same normalization as the training data
        from diffusys.utils import CustomDataset
        import pandas as pd
        
        # Load a small sample of training data to create the dataset
        # This is needed to get the proper normalization parameters
        try:
            # Try to load training data from the same directory as the model
            training_data_path = os.path.join(os.path.dirname(__file__), 'diffusys/PPO1020_00888/collect_sysID_traj20000_1020_00888.csv')
            if os.path.exists(training_data_path):
                training_data = pd.read_csv(training_data_path)
                # Create a minimal dataset to get proper normalization
                self.dataset = CustomDataset(
                    training_data.head(100),  # Use first 100 samples
                    training_data,
                    state_size=17,
                    act_size=4,
                    env_size=18,
                    latent_size=7,
                    short_history_len=100
                )
                print("✓ Created dataset with proper normalization")
            else:
                print("⚠️  Training data not found, using raw normalization parameters")
                self.dataset = None
        except Exception as e:
            print(f"⚠️  Could not create dataset: {e}")
            self.dataset = None
        
    def _init_flow_matching_model(self, model_path):
        """Initialize the flow-matching model."""
        # Define the flow-matching network architecture
        self.flow_net = FlowMatchingNetwork(
            input_dim=self.sys_id_size,
            cond_dim=self.latent_size,
            hidden_dim=self.hidden_dim,
            num_layers=self.num_layers
        ).to(self.device)
        
        # Load trained model
        if os.path.exists(model_path):
            try:
                # Try loading as a complete checkpoint first
                checkpoint = torch.load(model_path, map_location=self.device)
                if 'model_state_dict' in checkpoint:
                    self.flow_net.load_state_dict(checkpoint['model_state_dict'])
                    print(f"Loaded flow-matching model from checkpoint at {model_path}")
                else:
                    # Try loading as direct state dict
                    self.flow_net.load_state_dict(checkpoint)
                    print(f"Loaded flow-matching model from {model_path}")
                self.flow_net.eval()
            except Exception as e:
                print(f"Warning: Could not load model from {model_path}: {e}")
                print("Using randomly initialized model")
        else:
            print(f"Warning: Model file not found at {model_path}")
            print("Using randomly initialized model")
            
    def _init_vehicle_model(self):
        """Initialize the vehicle model with default parameters."""
        # Default parameters (will be updated with predictions)
        self.mass = 0.985
        self.inertia_matrix = np.matrix([[4e-3, 0, 0], 
                                       [0, 8e-3, 0], 
                                       [0, 0, 12e-3]])
        self.arm_length = 0.177
        self.mot_speed_sqr_to_thrust = 7.6e-6
        self.mot_speed_sqr_to_torque = 1.1e-7
        self.mot_time_const = 0.06
        self.mot_inertia = 15e-6
        self.mot_min_speed = 0
        self.mot_max_speed = 950
        self.tilt_angle = np.deg2rad(0)
        self.omega_sqr_to_drag_torque = np.diag([0, 0, 0.00014])
        self.disturbance_torque_std = 0e-3
        
        # Create vehicle model
        self.vehicle = Vehicle(
            self.mass, 
            self.inertia_matrix, 
            self.omega_sqr_to_drag_torque, 
            self.disturbance_torque_std
        )
        
        # Add motors
        self._add_motors()
        
    def _add_motors(self):
        """Add motors to the vehicle model."""
        motor_pos = self.arm_length * (2**0.5)
        
        # Motor 0 (front-right)
        self.vehicle.add_motor(
            Vec3(motor_pos, -motor_pos, 0), Vec3(0, 0, 1),
            self.mot_min_speed, self.mot_max_speed,
            self.mot_speed_sqr_to_thrust, self.mot_speed_sqr_to_torque,
            self.mot_time_const, self.mot_inertia, tilt_angle=self.tilt_angle
        )
        # Motor 1 (back-right)
        self.vehicle.add_motor(
            Vec3(-motor_pos, -motor_pos, 0), Vec3(0, 0, -1),
            self.mot_min_speed, self.mot_max_speed,
            self.mot_speed_sqr_to_thrust, self.mot_speed_sqr_to_torque,
            self.mot_time_const, self.mot_inertia, tilt_angle=self.tilt_angle
        )
        # Motor 2 (back-left)
        self.vehicle.add_motor(
            Vec3(-motor_pos, motor_pos, 0), Vec3(0, 0, 1),
            self.mot_min_speed, self.mot_max_speed,
            self.mot_speed_sqr_to_thrust, self.mot_speed_sqr_to_torque,
            self.mot_time_const, self.mot_inertia, tilt_angle=self.tilt_angle
        )
        # Motor 3 (front-left)
        self.vehicle.add_motor(
            Vec3(motor_pos, motor_pos, 0), Vec3(0, 0, -1),
            self.mot_min_speed, self.mot_max_speed,
            self.mot_speed_sqr_to_thrust, self.mot_speed_sqr_to_torque,
            self.mot_time_const, self.mot_inertia, tilt_angle=self.tilt_angle
        )
        
    def _init_motor_mixing(self):
        """Initialize motor mixing matrix."""
        l = self.arm_length
        k = self.mot_speed_sqr_to_torque / self.mot_speed_sqr_to_thrust
        
        # Mixer matrix
        M = np.array([
            [1,  1,  1,  1],    # Thrust
            [-l, -l,  l,  l],   # Roll
            [-l,  l,  l, -l],   # Pitch
            [-k,  k, -k,  k]    # Yaw
        ])
        
        self.motor_mixing_inv = np.linalg.inv(M)
        
    def _update_vehicle_parameters(self, predicted_params):
        """Update vehicle parameters with predicted values."""
        # Extract parameters from prediction
        param_dict = {}
        for i, param in enumerate(self.sys_params):
            if i < len(predicted_params):
                param_dict[param] = predicted_params[i]
        
        # Update mass
        if 'mass' in param_dict:
            self.mass = param_dict['mass']
            self.vehicle._mass = self.mass
            
        # Update inertia matrix
        if all(p in param_dict for p in ['Jxx', 'Jyy', 'Jzz']):
            self.inertia_matrix = np.matrix([
                [param_dict['Jxx'], 0, 0],
                [0, param_dict['Jyy'], 0],
                [0, 0, param_dict['Jzz']]
            ])
            self.vehicle._inertiaMatrix = self.inertia_matrix
            
        # Update arm length
        if 'arm_length' in param_dict:
            self.arm_length = param_dict['arm_length']
            # Re-add motors with new arm length
            self.vehicle._motors = []
            self._add_motors()
            
        # Update thrust and torque coefficients
        if 'thrust_ratio' in param_dict and 'kappa' in param_dict:
            # Assuming kappa is the thrust coefficient
            self.mot_speed_sqr_to_thrust = param_dict['kappa']
            self.mot_speed_sqr_to_torque = param_dict['thrust_ratio'] * param_dict['kappa']
        
        self.mot_max_speed = param_dict['maxMotorSpd']
            
        # Update motor mixing with new parameters
        self._init_motor_mixing()
        print(f"=========================================")
        print(f"update vehicle parameters")
        print(f"self.mass: {self.mass}")
        print(f"self.inertia_matrix: {self.inertia_matrix}")
        print(f"self.arm_length: {self.arm_length}")
        print(f"self.mot_speed_sqr_to_thrust: {self.mot_speed_sqr_to_thrust}, self.mot_speed_sqr_to_torque: {self.mot_speed_sqr_to_torque}")
        print(f"self.mot_max_speed: {self.mot_max_speed}")
        print(f"=========================================")
        
    def _extract_latent_state(self, quad_state):
        """Extract latent state representation using the adaptive controller's encoder."""
        # Use the adaptive controller's extract_latent_state method
        return self.nn_controller.extract_latent_state(quad_state)
        
    def _quat_to_euler(self, quat):
        """Convert quaternion to euler angles (yaw, pitch, roll)."""
        w, x, y, z = quat
        
        # Roll (x-axis rotation)
        sinr_cosp = 2 * (w * x + y * z)
        cosr_cosp = 1 - 2 * (x * x + y * y)
        roll = np.arctan2(sinr_cosp, cosr_cosp)
        
        # Pitch (y-axis rotation)
        sinp = 2 * (w * y - z * x)
        if abs(sinp) >= 1:
            pitch = np.copysign(np.pi / 2, sinp)  # use 90 degrees if out of range
        else:
            pitch = np.arcsin(sinp)
            
        # Yaw (z-axis rotation)
        siny_cosp = 2 * (w * z + x * y)
        cosy_cosp = 1 - 2 * (y * y + z * z)
        yaw = np.arctan2(siny_cosp, cosy_cosp)
        
        return np.array([yaw, pitch, roll])
        
    def _predict_system_parameters(self, latent_state):
        """Predict system parameters using flow-matching model."""
        with torch.no_grad():
            # Convert to tensor
            latent_tensor = torch.tensor(latent_state, dtype=torch.float32).unsqueeze(0).to(self.device)
            
            # Sample multiple times for uncertainty quantification
            predictions = []
            for _ in range(self.num_samples):
                # Start from noise
                x_init = torch.randn(1, self.sys_id_size, device=self.device)
                
                # Simple Euler integration for flow matching
                x = x_init
                dt = 0.02
                num_steps = 50
                
                for t in range(num_steps):
                    t_val = torch.tensor(t / num_steps, dtype=torch.float32, device=self.device)
                    # Get velocity field from flow matching network
                    velocity = self.flow_net(x, t_val, cond=latent_tensor)
                    x = x + dt * velocity
                
                predictions.append(x.cpu().numpy().flatten())
            
            # Convert to numpy array
            predictions = np.array(predictions)  # [num_samples, sys_id_size]
            
            # Compute mean and uncertainty
            mean_prediction = np.mean(predictions, axis=0)
            uncertainty = np.std(predictions, axis=0)
            
            # Unnormalize predictions
            unnormalized_predictions = self._unnormalize_predictions(mean_prediction)
            
            return unnormalized_predictions, uncertainty
            
    def _unnormalize_predictions(self, predictions):
        """Unnormalize predicted system parameters using dataset normalization."""
        if self.dataset is not None:
            # Use the dataset's unnormalize function (proper normalization)
            # Reshape predictions to match expected format [batch_size, time_steps, features]
            pred_reshaped = predictions.reshape(1, 1, -1)  # [1, 1, sys_id_size]
            unnormalized = unnormalize(pred_reshaped, self.dataset.obs_mean, self.dataset.obs_var)
            return unnormalized[0, 0, :]  # Return as 1D array
        else:
            # Fallback to manual unnormalization
            unnormalized = np.zeros_like(predictions)
            
            for i, param in enumerate(self.sys_params):
                if i < len(predictions):
                    if param == "thrust_ratio":
                        # Log-space unnormalization
                        unnormalized[i] = np.exp(predictions[i] * np.sqrt(self.obs_var[i] + 1e-6) + self.obs_mean[i]) - 1e-6
                    else:
                        # Standard unnormalization
                        unnormalized[i] = predictions[i] * np.sqrt(self.obs_var[i] + 1e-6) + self.obs_mean[i]
            
            return unnormalized
        
    def _compute_residual_compensation(self, current_state, desired_state, nn_commands, predicted_params, uncertainty):
        """Compute residual compensation using predicted system parameters."""
        # Update vehicle model with predicted parameters
        self._update_vehicle_parameters(predicted_params)
        
        # Predict what the NN commands will do with updated parameters
        predicted_states = self._predict_trajectory(current_state, [nn_commands], self.prediction_horizon)
        
        # Get the final predicted state
        predicted_final = predicted_states[-1]
        
        # Compute errors
        pos_error = np.array(desired_state['pos']) - np.array(predicted_final['pos'])
        vel_error = np.array(desired_state['vel']) - np.array(predicted_final['vel'])
        att_error = np.array(desired_state['att']) - np.array(predicted_final['att'])
        omega_error = np.array(desired_state['omega']) - np.array(predicted_final['omega'])
        
        # Compute uncertainty-weighted gains
        uncertainty_weight = self._compute_uncertainty_weight(uncertainty)
        
        # Compute desired forces and torques for compensation
        desired_forces = np.zeros(4)  # [thrust, roll, pitch, yaw]
        
        # Position compensation (affects total thrust)
        pos_acc = np.dot(self.kp_pos, pos_error)
        vel_acc = np.dot(self.kp_vel, vel_error)
        total_acc = pos_acc + vel_acc
        
        desired_forces[0] = self.mass * (total_acc + 9.81)
        
        # Attitude compensation (affects torques)
        roll_acc = np.dot(self.kp_att[:2], att_error[:2])
        pitch_acc = np.dot(self.kp_att[1:], att_error[1:])
        yaw_acc = np.dot(self.kp_omega, omega_error)
        
        desired_forces[1] = float(self.inertia_matrix[0, 0]) * roll_acc
        desired_forces[2] = float(self.inertia_matrix[1, 1]) * pitch_acc
        desired_forces[3] = float(self.inertia_matrix[2, 2]) * yaw_acc
        
        # Convert desired forces to motor commands using motor mixing
        residual_commands = self.motor_mixing_inv @ desired_forces
        # TODO try normalized residual commands
        print(f"residual raw commands: {residual_commands}")
        # Apply uncertainty weighting and residual gain
        residual_commands *= uncertainty_weight * self.residual_gain
    
        # Ensure residual commands are reasonable
        max_residual = 50.0  # rad/s
        # residual_commands = np.clip(residual_commands, -max_residual, max_residual)

        print(f"residual forces: {desired_forces}")
        print(f"resdidual scaled commands: {residual_commands}")
        print(f"max motor speed from prediction: {self.mot_max_speed}")
        print(f"normalized residual commands: {residual_commands / self.mot_max_speed}")
        
        return residual_commands, uncertainty_weight
        
    def _compute_uncertainty_weight(self, uncertainty):
        """Compute uncertainty-based weighting for residual compensation."""
        # Average uncertainty across all parameters
        avg_uncertainty = np.mean(uncertainty)
        
        # Sigmoid weighting function
        weight = 1.0 / (1.0 + np.exp(avg_uncertainty - self.uncertainty_threshold))
        
        return weight
        
    def _predict_trajectory(self, initial_state, motor_commands, horizon):
        """Predict trajectory using updated vehicle model."""
        predicted_states = []
        
        # Create a copy of the vehicle for prediction
        pred_vehicle = copy.deepcopy(self.vehicle)
        
        # Set initial state
        pred_vehicle._pos = Vec3(initial_state['pos'][0], initial_state['pos'][1], initial_state['pos'][2])
        pred_vehicle._vel = Vec3(initial_state['vel'][0], initial_state['vel'][1], initial_state['vel'][2])
        pred_vehicle._att = Rotation.from_euler_YPR(initial_state['att'])
        pred_vehicle._omega = Vec3(initial_state['omega'][0], initial_state['omega'][1], initial_state['omega'][2])
        
        for t in range(horizon):
            if t < len(motor_commands):
                mot_cmds = motor_commands[t]
            else:
                mot_cmds = motor_commands[-1]
            
            # Ensure motor commands are within bounds
            mot_cmds = np.clip(mot_cmds, self.mot_min_speed, self.mot_max_speed)
            
            # Run vehicle dynamics
            pred_vehicle.run(self.dt, mot_cmds, spdCmd=True)
            
            # Store state
            state = {
                'pos': pred_vehicle._pos.to_list(),
                'vel': pred_vehicle._vel.to_list(),
                'att': pred_vehicle._att.to_euler_YPR(),
                'omega': pred_vehicle._omega.to_list()
            }
            predicted_states.append(state)
                
        
        return predicted_states
        
    def run_residual_control(self, quad_state, nn_commands,desired_pos, desired_vel=None, desired_att=None):
        """
        Main interface for flow-matching residual control.
        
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
            'omega': [0.0, 0.0, 0.0]
        }
        
        
        # Extract latent state using the adaptive controller's encoder
        latent_state = self._extract_latent_state(quad_state)
        
        # Update state history
        self.state_history.append(latent_state)
        if len(self.state_history) > self.max_history_length:
            self.state_history.pop(0)
        
        # Predict system parameters using flow-matching
        predicted_params, uncertainty = self._predict_system_parameters(latent_state)
        
        # Convert QuadState to state dict for prediction
        current_state = {
            'pos': quad_state.pos,
            'vel': quad_state.vel,
            'att': self._quat_to_euler(quad_state.att),
            'omega': quad_state.omega
        }
        
        # Compute residual compensation
        residual_commands, uncertainty_weight = self._compute_residual_compensation(
            current_state, desired_state, nn_commands, predicted_params, uncertainty
        )
        
        
        return residual_commands, {
            'predicted_params': predicted_params,
            'uncertainty': uncertainty,
            'uncertainty_weight': uncertainty_weight,
            'residual_commands': residual_commands
        }
        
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
            
    def get_system_info(self):
        """Get current system information."""
        return {
            'mass': self.mass,
            'inertia_matrix': self.inertia_matrix.tolist(),
            'arm_length': self.arm_length,
            'mot_speed_sqr_to_thrust': self.mot_speed_sqr_to_thrust,
            'mot_speed_sqr_to_torque': self.mot_speed_sqr_to_torque,
            'residual_gain': self.residual_gain,
            'uncertainty_threshold': self.uncertainty_threshold,
            'num_samples': self.num_samples
        }


class FlowMatchingNetwork(nn.Module):
    """
    Flow Matching Network for UAV System Identification.
    
    This network predicts the velocity field v_θ(x_t, t, c) where:
    - x_t: noisy system parameters at time t
    - t: continuous time in [0,1]
    - c: conditioning (latent state observations)
    """
    
    def __init__(self, input_dim, cond_dim, hidden_dim=256, num_layers=4):
        super().__init__()
        self.input_dim = input_dim
        self.cond_dim = cond_dim
        
        # Time embedding
        self.time_embed = nn.Sequential(
            nn.Linear(1, hidden_dim // 4),
            nn.SiLU(),
            nn.Linear(hidden_dim // 4, hidden_dim // 4)
        )
        
        # Conditioning embedding
        self.cond_embed = nn.Sequential(
            nn.Linear(cond_dim, hidden_dim // 4),
            nn.SiLU(),
            nn.Linear(hidden_dim // 4, hidden_dim // 4)
        )
        
        # Input embedding
        self.input_embed = nn.Sequential(
            nn.Linear(input_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, hidden_dim // 2)
        )
        
        # Main network
        layers = []
        for i in range(num_layers):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.SiLU())
            if i < num_layers - 1:
                layers.append(nn.Dropout(0.1))
        
        self.network = nn.Sequential(*layers)
        
        # Output layer
        self.output_layer = nn.Linear(hidden_dim, input_dim)
        
    def forward(self, x, t, cond):
        """
        Forward pass of the flow matching network.
        
        Args:
            x: Noisy system parameters [batch_size, input_dim]
            t: Time values [batch_size, 1] or scalar
            cond: Conditioning (latent state) [batch_size, cond_dim]
        
        Returns:
            velocity: Predicted velocity field [batch_size, input_dim]
        """
        # Ensure t is 2D
        if t.dim() == 0:  # Scalar time
            batch_size = x.shape[0]
            t = t.expand(batch_size).unsqueeze(-1)
        elif t.dim() == 1:  # 1D time
            t = t.unsqueeze(-1)
        
        # Embeddings
        t_emb = self.time_embed(t)
        c_emb = self.cond_embed(cond)
        x_emb = self.input_embed(x)
        
        # Concatenate all embeddings
        combined = torch.cat([x_emb, t_emb, c_emb], dim=-1)
        
        # Main network
        hidden = self.network(combined)
        
        # Output velocity field
        velocity = self.output_layer(hidden)
        
        return velocity
