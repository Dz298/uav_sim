from __future__ import division, print_function

from py3dmath import Vec3, Rotation  # get from https://github.com/muellerlab/py3dmath
import numpy as np

class BaseMixer:
    """
    Base class for UAV mixers. Provides common functionality for different UAV configurations.
    """
    def __init__(self, mass, inertiaMatrix, armLength, thrustToTorque):
        self._mass = mass
        self._inertiaMatrix = inertiaMatrix
        self._armLength = armLength
        self._thrustToTorque = thrustToTorque
        
    def get_motor_force_cmd(self, desNormThrust, desAngAcc):
        """
        Base method to be overridden by specific mixer implementations.
        """
        raise NotImplementedError("Subclasses must implement get_motor_force_cmd")
        
    def _compute_mixer_matrix(self):
        """
        Compute the mixer matrix. To be implemented by subclasses.
        """
        raise NotImplementedError("Subclasses must implement _compute_mixer_matrix")

class QuadcopterMixer(BaseMixer):
    def __init__(self, mass, inertiaMatrix, armLength, thrustToTorque):
        super().__init__(mass, inertiaMatrix, armLength, thrustToTorque)
        self._mixerMat = self._compute_mixer_matrix()
        return
        
    def _compute_mixer_matrix(self):
        #compute mixer matrix for quadcopter:
        l = self._armLength
        k = self._thrustToTorque
        M = np.array([[ 1,  1,  1,  1],
                      [ -l,  -l,  l, l],
                      [-l,  l,  l,  -l],
                      [ -k, k,  -k, k],
                      ])
        return np.linalg.inv(M)

        
    def get_motor_force_cmd(self, desNormThrust, desAngAcc):
        ftot = self._mass*desNormThrust.norm2()
        moments = self._inertiaMatrix*desAngAcc
        return self._mixerMat.dot(np.array([ftot, moments.x, moments.y, moments.z]))

class OctocopterMixer(BaseMixer):
    """
    Mixer for X8 octocopter configuration.
    Maps 4 control inputs (thrust, roll, pitch, yaw) to 8 motor commands.
    Motors are arranged in X8 configuration with coaxial pairs.
    """
    def __init__(self, mass, inertiaMatrix, armLength, thrustToTorque):
        super().__init__(mass, inertiaMatrix, armLength, thrustToTorque)
        self._mixerMat = self._compute_mixer_matrix()
        return
        
    def _compute_mixer_matrix(self):
        """
        Compute mixer matrix for PNPNPNPN circular octocopter configuration.
        Motor arrangement (top view):
        
        Motor 8 (P)  Motor 1 (N)
            \     /
             \   /
              \ /
        Motor 7/|\Motor 2
              / | \
             /   \
            /     \
        Motor 6   Motor 3
        (N)       (P)
        
        Motor 5 (N) Motor 4 (P)
            \     /
             \   /
              \ /
        Motor 6/|\Motor 3
              / | \
             /   \
            /     \
        Motor 7   Motor 4
        (P)       (N)
        
        Motors 1,3,5,7 are clockwise (N) - blue
        Motors 2,4,6,8 are counterclockwise (P) - red
        """
        l = self._armLength
        k = self._thrustToTorque
        
        # Circular PNPNPNPN configuration
        # Motor positions (normalized by arm length)
        # Motors are arranged in a circle at 45-degree intervals
        motor_positions = np.array([
            [np.cos(np.pi/8), np.sin(np.pi/8), 0],      # Motor 1 (front-right, N)
            [np.cos(3*np.pi/8), np.sin(3*np.pi/8), 0],  # Motor 2 (right, P)
            [np.cos(5*np.pi/8), np.sin(5*np.pi/8), 0],  # Motor 3 (back-right, N)
            [np.cos(7*np.pi/8), np.sin(7*np.pi/8), 0],  # Motor 4 (back, P)
            [np.cos(9*np.pi/8), np.sin(9*np.pi/8), 0],  # Motor 5 (back-left, N)
            [np.cos(11*np.pi/8), np.sin(11*np.pi/8), 0], # Motor 6 (left, P)
            [np.cos(13*np.pi/8), np.sin(13*np.pi/8), 0], # Motor 7 (front-left, N)
            [np.cos(15*np.pi/8), np.sin(15*np.pi/8), 0], # Motor 8 (front, P)
        ])
        
        # Mixer matrix: [thrust, roll, pitch, yaw] -> [motor1, motor2, ..., motor8]
        M = np.zeros((4, 8))
        
        # Thrust: all motors contribute equally
        M[0, :] = 1.0
        
        # Roll: motors on right side (positive y) increase, left side decrease
        M[1, :] = motor_positions[:, 1]  # y-component
        
        # Pitch: motors on front (positive x) decrease, back increase  
        M[2, :] = -motor_positions[:, 0]  # x-component (negated for correct pitch direction)
        
        # Yaw: N motors (1,3,5,7) increase, P motors (2,4,6,8) decrease
        yaw_signs = np.array([1, -1, 1, -1, 1, -1, 1, -1])  # N/P pattern
        M[3, :] = yaw_signs * k / l  # Scale yaw by arm length like the original
        
        # Scale by arm length for roll and pitch
        M[1, :] *= l
        M[2, :] *= l
        
        # Use pseudo-inverse for non-square matrix (4x8 -> 8x4)
        return np.linalg.pinv(M)
        
    def get_motor_force_cmd(self, desNormThrust, desAngAcc):
        ftot = self._mass*desNormThrust.norm2()
        moments = self._inertiaMatrix*desAngAcc
        return self._mixerMat.dot(np.array([ftot, moments.x, moments.y, moments.z]))
        
        
