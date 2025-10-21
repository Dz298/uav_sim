#!/usr/bin/python3

import numpy as np
import onnxruntime    # to inference ONNX models, we use the ONNX Runtime
import onnx
from onnx import numpy_helper
from enum import Enum

import os


class ModelType(Enum):
    BASE_MODEL = 1
    ADAP_MODULE = 2

# TODO: ONNX model conversion, check validity
# TODO: Unit Test


class Model:
    def __init__(self, encoder_model_path='/best_so_far/1020/encoder_1020.onnx', mlp_model_path='/best_so_far/1020/mlp_1020.onnx', mean_path='/best_so_far/1020/mean_1020.csv', var_path='/best_so_far/1020/var_1020.csv'):
        current_path = os.path.dirname(os.path.abspath(__file__))
        self.encoder_model_path = current_path+encoder_model_path
        self.mlp_model_path = current_path+mlp_model_path
        self.mean_path = current_path+mean_path
        self.var_path = current_path+var_path

        # Load normalization parameters from CSV files
        self.obs_mean = np.loadtxt(self.mean_path, delimiter=' ')
        self.obs_var = np.loadtxt(self.var_path, delimiter=' ')

        self.act_mean = np.array([1.0 / 2, 1.0 / 2,
                                  1.0 / 2, 1.0 / 2])[np.newaxis, :]
        self.act_std = np.array([1.0 / 2, 1.0 / 2,
                                 1.0 / 2, 1.0 / 2])[np.newaxis, :]
        
        # Updated sizing parameters
        self.latent_size = 7
        self.state_size = 17
        self.act_size = 4
        self.env_size = 18
        self.sys_id_size = 18
        self.short_history_len = 100
        
        # Legacy compatibility
        self.state_obs_size = self.state_size
        self.history_len = self.short_history_len

        self.encoder_session = None
        self.mlp_session = None
        self.encoder_input_name = None
        self.mlp_input_name = None

    def set_act_size(self, act_size):
        self.act_size = act_size

    def set_state_obs_size(self, state_obs_size):
        self.state_obs_size = state_obs_size

    def set_history_len(self, history_len):
        self.history_len = history_len
        
    def set_const_sizes(self,state_obs_size,act_size,history_len):
        self.set_act_size(act_size)
        self.set_state_obs_size(state_obs_size)
        self.set_history_len(history_len)
        
    def set_new_sizes(self, latent_size, state_size, act_size, env_size, sys_id_size, short_history_len):
        self.latent_size = latent_size
        self.state_size = state_size
        self.act_size = act_size
        self.env_size = env_size
        self.sys_id_size = sys_id_size
        self.short_history_len = short_history_len
        
        # Update legacy compatibility
        self.state_obs_size = self.state_size
        self.history_len = self.short_history_len

    def activate(self):
        self.encoder_session = onnxruntime.InferenceSession(
            self.encoder_model_path, None)
        self.encoder_input_name = self.encoder_session.get_inputs()[0].name
        self.mlp_session = onnxruntime.InferenceSession(
            self.mlp_model_path, None)
        self.mlp_input_name = self.mlp_session.get_inputs()[0].name

    def normalize_obs(self, obs, model_type):
        if model_type is ModelType.BASE_MODEL:
            return (obs - self.obs_mean[:self.state_size+self.act_size]) / np.sqrt(self.obs_var[:self.state_size+self.act_size] + 1e-8)
        else:
            # Normalize for Encoder module observations
            obs_n_norm = obs.reshape([1, -1])

            obs_state_history_n_normalized = obs_n_norm[:, -self.short_history_len*(
                self.act_size+self.state_size):-self.short_history_len*self.act_size]

            obs_state_mean = np.tile(self.obs_mean[:self.state_size], [
                                     1, self.short_history_len])
            obs_state_var = np.tile(self.obs_var[:self.state_size], [
                                    1, self.short_history_len])

            obs_state_history_normalized = (
                obs_state_history_n_normalized - obs_state_mean) / np.sqrt(obs_state_var + 1e-8)

            obs_n_norm[:, -self.short_history_len*(self.act_size+self.state_size):-self.short_history_len*self.act_size] = obs_state_history_normalized

            obs_norm = obs_n_norm

            return obs_norm

    def run(self, cur_obs, last_act, obs_history, act_history):
        norm_cur_obs = self.normalize_obs(np.concatenate(
            (cur_obs, last_act)), model_type=ModelType.BASE_MODEL)
        norm_history = self.normalize_obs(np.concatenate(
            (obs_history, act_history)), model_type=ModelType.ADAP_MODULE)
        
        # Use encoder to get latent representation
        latent = self.encoder_session.run(
            None, {self.encoder_input_name: norm_history})
        
        # Concatenate normalized current observation with latent representation
        obs = np.concatenate((norm_cur_obs.reshape(1,-1), np.asarray(latent).reshape((1,-1))),axis=1).astype(np.float32)
        
        # Use MLP to get raw action
        raw_act = np.asarray(self.mlp_session.run(None, {self.mlp_input_name: obs})).squeeze()
        norm_action = (raw_act * self.act_std + self.act_mean)[0, :]
        return norm_action, raw_act


class QuadState:
    def __init__(self):

        # time
        self.t = 0

        # position
        self.pos = np.array([0, 0, 0], dtype=np.float32)

        # quaternion [w,x,y,z]
        self.att = np.array([1, 0, 0, 0], dtype=np.float32)

        # velocity
        self.vel = np.array([0, 0, 0], dtype=np.float32)

        # angular velocity i.e. body rates
        self.omega = np.array([0, 0, 0], dtype=np.float32)

        # proper acceleration i.e. acceleration - G_vec
        self.proper_acc = np.array([0.0, 0.0, 0.0])

        # commanded mass-normalized thrust, from a high-level controller
        self.cmd_collective_thrust = np.array([0.0])

        # commanded angular velocity i.e. body rates, from a high-level controller
        self.cmd_bodyrates = np.array([0.0, 0.0, 0.0])

    def __repr__(self):
        repr_str = "QuadState:\n" \
                   + " t:     [%.2f]\n" % self.t \
                   + " pos:   [%.2f, %.2f, %.2f]\n" % (self.pos[0], self.pos[1], self.pos[2]) \
                   + " att:   [%.2f, %.2f, %.2f, %.2f]\n" % (self.att[0], self.att[1], self.att[2], self.att[3]) \
                   + " vel:   [%.2f, %.2f, %.2f]\n" % (self.vel[0], self.vel[1], self.vel[2]) \
                   + " omega: [%.2f, %.2f, %.2f]\n" % (self.omega[0], self.omega[1], self.omega[2])\
                   + " proper_acc: [%.2f, %.2f, %.2f]\n" % (self.proper_acc[0], self.proper_acc[1], self.proper_acc[2])\
                   + " cmd_collective_thrust: [%.2f]\n" % (self.cmd_collective_thrust[0])\
                   + " cmd_bodyrates: [%.2f, %.2f, %.2f]\n" % (self.cmd_bodyrates[0], self.cmd_bodyrates[1], self.cmd_bodyrates[2])
        return repr_str

    