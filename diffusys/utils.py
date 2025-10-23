import torch
import torch.utils.data
import numpy as np

SYS_PARAMS = ['mass', 'arm_length', 'Jxx', 'Jyy', 'Jzz',
              'ext_tau_x', 'ext_tau_y', 'ext_tau_z',
              'kappa', 'thrust_ratio', 'body_drag_x',
              'body_drag_y', 'body_drag_z', 'maxMotorSpd'] + \
              ['corr_fac1', 'corr_fac2', 'corr_fac3', 'corr_fac4']

def unnormalize(npred, obs_mean, obs_var):
    unnorm_npred = np.zeros_like(npred)
    for i,param in enumerate(SYS_PARAMS):
        if param == "thrust_ratio":
            unnorm_npred[:,:,i] = np.exp(npred[:,:,i] * np.sqrt(obs_var[i]+1e-6) + obs_mean[i]) - 1e-6
        else:
            unnorm_npred[:,:,i] = npred[:,:,i] * np.sqrt(obs_var[i]+1e-6) + obs_mean[i]
    return unnorm_npred

class CustomDataset(torch.utils.data.Dataset):
    def __init__(self, data, training_data, state_size=17, act_size=4, env_size=34, latent_size=8, short_history_len=50):
        self.data = data
        self.obs_mean = np.zeros(len(SYS_PARAMS))
        self.obs_var = np.zeros(len(SYS_PARAMS))
        # calculate the mean and var of the sysid_dict for each param
        for i,param in enumerate(SYS_PARAMS):
            if param == "thrust_ratio":
                # Store log-transformed mean & variance
                log_values = np.log(training_data[param] + 1e-6)  # Prevent log(0)
                self.obs_mean[i] = np.mean(log_values)
                self.obs_var[i] = np.var(log_values)
            else:
                self.obs_mean[i] = np.mean(training_data[param])
                self.obs_var[i] = np.var(training_data[param])
            print(f"{param} - mean: {self.obs_mean[i]}, var: {self.obs_var[i]}")
        self.state_size = state_size
        self.act_size = act_size
        self.env_size = env_size
        self.latent_size = latent_size
        self.short_history_len = short_history_len

    def __len__(self):
        return len(self.data)

    # !!!!!
    # TODO MAKE SURE to unnormalize the data when predicting & logging using Training data mean and var
    # !!!!!
    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        sysid_dict = {}
        raw_sysid_dict = {}
        for i,param in enumerate(SYS_PARAMS):
            if param in row:
              
                raw_value = torch.tensor(row[param], dtype=torch.float32)
                raw_sysid_dict[f'raw_{param}'] = raw_value  # Store raw value

                if param == "thrust_ratio":
                    # Transform to log-space before normalization
                    log_value = torch.log(raw_value + 1e-6)  # Prevent log(0)
                    norm_value = (log_value - self.obs_mean[i]) / np.sqrt(self.obs_var[i] + 1e-6)
                    sysid_dict[param] = norm_value
                else:
                    # Standard normalization
                    norm_value = (raw_value - self.obs_mean[i]) / np.sqrt(self.obs_var[i] + 1e-6)
                    sysid_dict[param] = norm_value

                # Verification: Check if normalization and unnormalization are consistent
                unnormalized = sysid_dict[param] * np.sqrt(self.obs_var[i] + 1e-6) + self.obs_mean[i]
                if param == "thrust_ratio":
                    unnormalized = torch.exp(unnormalized)  # Convert back to original scale

                if not np.allclose(unnormalized, raw_value, atol=1e-5):
                    print(f"\nMismatch for parameter {param}:")
                    print(f"Unnormalized value: {unnormalized}")
                    print(f"Raw value: {raw_value}")
                    print(f"Difference: {abs(unnormalized - raw_value)}")
                    raise AssertionError(f"Values don't match for parameter {param}")

        return {
            'episode_id': torch.tensor(row['episode_id'], dtype=torch.int32),
            'done': torch.tensor(row['done'], dtype=torch.float32),
            'reward': torch.tensor(row['reward'], dtype=torch.float32),
            't': torch.tensor(row['t'], dtype=torch.int32),
            'true_z': torch.tensor(row[['true_z{}'.format(i) for i in range(self.latent_size)]], dtype=torch.float32),
            'est_z': torch.tensor(row[['est_z{}'.format(i) for i in range(self.latent_size)]], dtype=torch.float32),
        } | sysid_dict | raw_sysid_dict
    
