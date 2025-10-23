import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import pandas as pd
import torch
import torch.utils.data
from utils import *
import os
"""
 Visualize the predicted data in Real Quadrotor Space
"""
# load the predicted data

trial = 1020
iter = 888
# get current folder path
folder_path = os.path.dirname(os.path.abspath(__file__))
folder_path = os.path.join(folder_path, 'PPO{0}_{1:05}'.format(trial, iter))

ros_pred_df = pd.read_csv(folder_path+'/sysid_ros_pred_iter1.csv')
# mq_pred_df = pd.read_csv(folder_path+'/sysid_ros_mq_pred_iter1.csv')
training_data = pd.read_csv(folder_path+'/collect_sysID_traj20000_{0}_{1:05d}.csv'.format(trial, iter))
data = pd.read_csv(folder_path+'/collect_sysID_traj200_{0}_{1:05d}.csv'.format(trial, iter))
dataset = CustomDataset(data, training_data)
sysid_df = pd.DataFrame()
random_idx = np.arange(len(data))
random_idx = np.random.choice(random_idx, 200, replace=False)

for i,param in enumerate(SYS_PARAMS):
    sysid_df[param] = (training_data[param][random_idx] )
# print in scientific notation

# Define the real quadrotor data points
real_quads_l = np.array([0.166, 0.058, 0.125, 0.043, 0.17])  # length values
real_quads_m = np.array([1.070, 0.266, 0.752, 0.03, 0.5])  # mass values
real_quads_a = np.array([7.64e-6, 1.145e-7, 1.562522e-6, 2.3e-8, 5.57e-6])  # torque coefficient values



fig, ax = plt.subplots(subplot_kw={"projection": "3d"},figsize=(8,8),)
print('pred_thrust_ratio mean:',ros_pred_df['pred_thrust_ratio'].mean())
# Plot the pred points
ax.scatter(ros_pred_df['pred_arm_length'], ros_pred_df['pred_mass'], ros_pred_df['pred_thrust_ratio'], 
           alpha=0.1, color='orange', label='Predicted')
# ax.scatter(mq_pred_df['pred_arm_length'], mq_pred_df['pred_mass'], mq_pred_df['pred_thrust_ratio'], 
#            alpha=0.1, color='blue', label='Predicted MQ')

# Plot the real data 
ax.scatter(real_quads_l, real_quads_m, real_quads_a, c='red', 
           marker='*', label='Real quadrotors')
ax.scatter(real_quads_l[0], real_quads_m[0], real_quads_a[0], 
           marker='o', label='Largequad')
# Plot the training set data
ax.scatter(sysid_df['arm_length'], sysid_df['mass'], sysid_df['thrust_ratio'], 
           alpha=0.1, color='gray', label='Training set')

ax.set_xlabel('$l$ [m]')
ax.set_ylabel('$m$ [kg]')
ax.set_zlabel('Thrust-to-motorspeed-squared ratio')
ax.legend()
ax.grid(True)
ax.view_init(20, -150)
plt.show()