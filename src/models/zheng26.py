import numpy as np
import pdb
from .base import HMFModel

class Zheng26(HMFModel):
    def __init__(self, cosmo, powerspec, **kwargs):
        super().__init__(cosmo, powerspec, **kwargs)
        self.A_st = kwargs.get("A_st", 0.3222)
        self.a_st = kwargs.get("a_st", 0.707)
        
    def f_nu(self, nu, **kwargs):
        z = kwargs.get("z", 0.0)
        self.c_Zheng26 = 1.04
        self.p_Zheng26 = 0.33
        self.theta_Zheng26 = np.exp(-(1 + z) / 10.)

        self.alpha_Zheng26 = np.poly1d([1.382, -2.028, 1.53, 0.252])(self.theta_Zheng26)
        self.beta_Zheng26 = 4.10 - 2.10 * self.theta_Zheng26
        self.Gamma_Zheng26 = 0.5 * self.alpha_Zheng26 * (1 - np.tanh(self.beta_Zheng26 * (np.log(nu) - 1.78)))

        self.f_G1 = np.min([2.70, 2.35 - 0.36 * z + 0.07 * z * z])
        self.x_G1 = np.min([0.50 + 0.05 * z, 0.60])

        anu2 = self.a_st * nu * nu
        G1 = np.exp(-np.power(np.log(nu / self.delta_c) - self.x_G1, 2) / (2 * 0.55 * 0.55))

        f = self.A_st * np.sqrt(2.0 * self.a_st / np.pi) * \
            (1 + np.power(anu2, -self.p_Zheng26) + 0.2 * self.f_G1 * G1) * \
            self.Gamma_Zheng26 * nu * np.exp(-self.c_Zheng26 * anu2 / 2.0)

        return f
