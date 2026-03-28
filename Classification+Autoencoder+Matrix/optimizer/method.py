import jax.numpy as jnp
import jax
from . import internal

import numpy.linalg as la
import numpy as np



class Base:
    def __init__(self):
        self.iter = 0

    @property
    def recorded_params(self):
        return {}

    @property
    def solutions(self):
        return {}

    def update(self, oracle: internal.Oracle):
        pass


class GradientDescent(Base):
    default_params = {
        "L_init": 1e0,
        "L_inc": 2,
        "L_dec": 0.9,
    }

    def __init__(self, params, x0, oracle: internal.Oracle):
        super().__init__()
        self.params = dict(self.default_params)
        self.params.update(params)
        self.x = x0
        self.func_x, self.grad_x = oracle.func_grad(x0)
        self.L = self.params["L_init"]

    @property
    def recorded_params(self):
        return {
            "L": self.L,
        }

    @property
    def solutions(self):
        return [
            {"sol": self.x, "obj": self.func_x, "grad": self.grad_x},
        ]

    def update(self, oracle: internal.Oracle):
        while True:
            y = self.x - self.grad_x / self.L
            func_y, grad_y = oracle.func_grad(y)
            u = y - self.x
            if func_y <= self.func_x + jnp.vdot(self.grad_x, u) + self.L / 2 * jnp.linalg.norm(u) ** 2:
                break
            else:
                self.L *= self.params["L_inc"]
        self.x = y
        self.func_x = func_y
        self.grad_x = grad_y
        self.L *= self.params["L_dec"]
        self.iter += 1


# https://epubs.siam.org/doi/10.1137/22M1540934
class AGDR(Base):
    default_params = {
        "L_init": 1e0,
        "L_inc": 2,
        "L_dec": 0.9,
        "M_init": 1e-16,
    }

    def __init__(self, params, x0, oracle: internal.Oracle):
        super().__init__()
        self.params = dict(self.default_params)
        self.params.update(params)
        self.L = self.params["L_init"]
        self.init_epoch(x0, *oracle.func_grad(x0))

    def init_epoch(self, x, func, grad):
        self.x = self.y = self.y_bar = x
        self.func_x = self.func_innerinit = func
        self.grad_x = self.grad_y = self.grad_innerinit = grad
        self.S = 0
        self.Z = 1
        self.iter_inner = 0
        self.M = self.params["M_init"]

    @property
    def recorded_params(self):
        return {
            "L": self.L,
            "M": self.M,
            "iter_inner": self.iter_inner,
        }

    @property
    def solutions(self):
        return [
            {"sol": self.x, "obj": self.func_x, "grad": self.grad_x},
            {"sol": self.y_bar, "obj": None, "grad": None},
        ]

    def theta(self, k):
        return k / (k + 1)

    def safe_div(self, a, b):
        if a > 0 and b > 0:
            return a / b
        else:
            return 0

    def update(self, oracle: internal.Oracle):
        self.iter += 1
        self.iter_inner += 1
        k = self.iter_inner
        theta_k = self.theta(k)

        # keep old information
        x_old = self.x
        func_x_old = self.func_x
        grad_x_old = self.grad_x

        # update x, y, S
        self.x = self.y - self.grad_y / self.L
        self.y = self.x + theta_k * (self.x - x_old)
        self.S += jnp.linalg.norm(self.x - x_old) ** 2

        # evaluate func and grad at x
        self.func_x, self.grad_x = oracle.func_grad(self.x)

        # check if L is large enough
        if self.func_x - self.func_innerinit > -(1 - theta_k) / 2 * self.L * self.S:
            self.init_epoch(x_old, func_x_old, grad_x_old)
            self.L *= self.params["L_inc"]
            return

        # evaluate func and grad at y
        func_y, self.grad_y = oracle.func_grad(self.y)

        # update M
        u = self.y - self.x
        norm_v = jnp.linalg.norm(self.x - x_old)
        self.M = max(
            self.M,
            self.safe_div(
                12 * (func_y - self.func_x - (jnp.vdot((self.grad_y + self.grad_x) / 2, u))),
                jnp.linalg.norm(u) ** 3,
            ),
            self.safe_div(
                jnp.linalg.norm(self.grad_y + theta_k * grad_x_old - (1 + theta_k) * self.grad_x),
                theta_k * norm_v**2,
            ),
        )

        # check restart condition
        if (self.M / self.L) ** 2 * self.S > (1 - theta_k) ** 5:
            self.init_epoch(self.x, self.func_x, self.grad_x)
            self.L *= self.params["L_dec"]
            return

        # update Z, y_bar
        self.y_bar = (self.y + theta_k * self.Z * self.y_bar) / (1 + theta_k * self.Z)
        self.Z = 1 + theta_k * self.Z


# https://arxiv.org/pdf/2509.14670
# In AC-PGM, we use self.L to record the step size and use self.M to record the Lipschitz estimation
class ACPGM(Base):
    default_params = {
        "L_init": 1,
        "alpha_init": 1,
    }

    def __init__(self, params, x0, oracle: internal.Oracle):
        super().__init__()
        self.params = dict(self.default_params)
        self.params.update(params)
        self.init_point = x0
        self.init_epoch(x0, *oracle.func_grad(x0))
        self.x_old_old = self.init_point.copy()
        self.grad_x_old_old = oracle.func_grad(self.init_point)
        self.alpha = self.params["alpha_init"]
        self.L = self.params["L_init"]
        self.lr = 1 / self.params["L_init"]



    def init_epoch(self, x, func, grad):
        self.x = x
        self.func_x = self.func_innerinit = func
        self.grad_x = self.grad_innerinit = grad


    @property
    def recorded_params(self):
        return {
            "Step": self.lr,
            "Lip": self.L,
        }

    @property
    def solutions(self):
        return [
            {"sol": self.x, "obj": self.func_x, "grad": self.grad_x},
        ]


    def update(self, oracle: internal.Oracle):
        self.iter += 1

        # Save old information
        x_old = self.x.copy()
        func_x_old = self.func_x
        grad_x_old = self.grad_x
        self.x_old = x_old.copy()
        self.grad_x_old = grad_x_old.copy()

        # Update iteration
        if np.isnan(self.lr):
            self.x = x_old - grad_x_old * self.lr
        elif self.iter == 1:
            self.x = x_old -grad_x_old * self.lr
            self.init_point = self.x.copy() #Mark new
        else:
            self.x = x_old - grad_x_old * self.lr

        # Evaluate func and grad at x
        self.func_x, self.grad_x = oracle.func_grad(self.x)

        # Compute Lk
        Lk = 2*(self.func_x - func_x_old - grad_x_old @ (self.x - x_old)) / la.norm(self.x - x_old)**2

        # Record the Lipschitz estimation
        self.L = max(self.L, Lk)

        # Compute the step size
        self.lr = 1 / (self.alpha*self.L)



# In AdaPGNC, we use self.lr to record the step size and use self.L to record the Lipschitz estimation
class AdaPGNC1(Base):
    default_params = {
        "Step_init": 1,
        "rho": 1,
    }

    def __init__(self, params, x0, oracle: internal.Oracle):
        super().__init__()
        self.params = dict(self.default_params)
        self.params.update(params)
        self.init_point = x0
        self.init_epoch(x0, *oracle.func_grad(x0))
        self.lr = self.params["Step_init"]
        self.L = 0
        self.x_old = 0
        self.grad_x_old = 0
        self.x_old_old = self.init_point.copy()
        self.grad_x_old_old = oracle.func_grad(self.init_point)
        self.theta = 1e10

    def init_epoch(self, x, func, grad):
        self.x = x
        self.func_x = self.func_innerinit = func
        self.grad_x = self.grad_innerinit = grad


    @property
    def recorded_params(self):
        return {
            "Step": self.lr,
            "Lip": self.L,
        }

    @property
    def solutions(self):
        return [
            {"sol": self.x, "obj": self.func_x, "grad": self.grad_x},
        ]

    def update(self, oracle: internal.Oracle):
        self.iter += 1

        # Save old information
        x_old = self.x.copy()
        func_x_old = self.func_x
        grad_x_old = self.grad_x
        self.x_old = x_old.copy()
        self.grad_x_old = grad_x_old.copy()

        # Update iteration
        if np.isnan(self.lr):
            self.x = x_old - grad_x_old * self.lr
        elif self.iter == 1:
            self.x = x_old -grad_x_old * self.lr
            self.init_point = self.x.copy() #Mark new
        else:
            self.x = x_old - grad_x_old * self.lr

        # Evaluate func and grad at x
        self.func_x, self.grad_x = oracle.func_grad(self.x)

        # Compute the next step size

        # Save judgement
        if la.norm(self.grad_x - grad_x_old) == 0:
            Lk = 1e16
        else:
            Lk = la.norm(self.grad_x - grad_x_old) / la.norm(self.x - x_old)

        # Compute lk
        lk = 2 * abs(func_x_old - self.func_x - self.grad_x @ (x_old - self.x)) / la.norm(self.x - x_old) ** 2
        # sign
        lk = 2 * (self.func_x + self.grad_x @ (x_old - self.x) - func_x_old) / la.norm(self.x - x_old) ** 2

        sqrt2 = np.sqrt(2)
        lr_old = self.lr + 0
        if self.iter == 1:
            self.lr = min(np.sqrt(1+self.theta)*lr_old, 1 / (sqrt2 * Lk))
        else:
            if lk <= 0:
                self.lr = self.lr = min(np.sqrt(1+self.theta)*lr_old, 1 / (1 * Lk))
            else:
                self.lr = min(np.sqrt(1+self.theta)*lr_old, 1 / (sqrt2 * Lk), np.sqrt(lr_old / (2*lk)))
        
        # First choice of \rho_k
        self.theta = min(100*np.log(self.iter+1)**4 / (self.iter**1.1), self.lr/lr_old)

        # Record Lipschitz estimation
        self.L= max(self.L, lk, Lk)


class AdaPGNC2(Base):
    default_params = {
        "Step_init": 1,
        "rho": 2,
    }

    def __init__(self, params, x0, oracle: internal.Oracle):
        super().__init__()
        self.params = dict(self.default_params)
        self.params.update(params)
        self.init_point = x0
        self.init_epoch(x0, *oracle.func_grad(x0))
        self.lr = self.params["Step_init"]
        self.L = 0
        self.x_old = 0
        self.grad_x_old = 0
        self.x_old_old = self.init_point.copy()
        self.grad_x_old_old = oracle.func_grad(self.init_point)
        self.theta = 1e10

    def init_epoch(self, x, func, grad):
        self.x = x
        self.func_x = self.func_innerinit = func
        self.grad_x = self.grad_innerinit = grad


    @property
    def recorded_params(self):
        return {
            "Step": self.lr,
            "Lip": self.L,
        }

    @property
    def solutions(self):
        return [
            {"sol": self.x, "obj": self.func_x, "grad": self.grad_x},
        ]

    def update(self, oracle: internal.Oracle):
        self.iter += 1

        # Save old information
        x_old = self.x.copy()
        func_x_old = self.func_x
        grad_x_old = self.grad_x
        self.x_old = x_old.copy()
        self.grad_x_old = grad_x_old.copy()

        # Update iteration
        if np.isnan(self.lr):
            self.x = x_old - grad_x_old * self.lr
        elif self.iter == 1:
            self.x = x_old -grad_x_old * self.lr
            self.init_point = self.x.copy() #Mark new
        else:
            self.x = x_old - grad_x_old * self.lr

        # Evaluate func and grad at x
        self.func_x, self.grad_x = oracle.func_grad(self.x)

        # Compute the next step size

        # Save judgement
        if la.norm(self.grad_x - grad_x_old) == 0:
            Lk = 1e16
        else:
            Lk = la.norm(self.grad_x - grad_x_old) / la.norm(self.x - x_old)

        # Compute lk
        lk = 2 * abs(func_x_old - self.func_x - self.grad_x @ (x_old - self.x)) / la.norm(self.x - x_old) ** 2
        # sign
        lk = 2 * (self.func_x + self.grad_x @ (x_old - self.x) - func_x_old) / la.norm(self.x - x_old) ** 2

        sqrt2 = np.sqrt(2)
        lr_old = self.lr + 0
        if self.iter == 1:
            self.lr = min(np.sqrt(1+self.theta)*lr_old, 1 / (sqrt2 * Lk))
        else:
            if lk <= 0:
                self.lr = self.lr = min(np.sqrt(1+self.theta)*lr_old, 1 / (1 * Lk))
            else:
                self.lr = min(np.sqrt(1+self.theta)*lr_old, 1 / (sqrt2 * Lk), np.sqrt(lr_old / (2*lk)))
        
        # Second choice of \rho_k
        self.theta = 100*np.log(self.iter+1)**4 / (self.iter**1.1)

        # Record Lipschitz estimation
        self.L= max(self.L, lk, Lk)