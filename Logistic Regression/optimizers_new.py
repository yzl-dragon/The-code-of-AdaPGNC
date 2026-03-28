"""
Use codes from https://github.com/ymalitsky/adaptive_gd.

The differences between optimizers and optimizers_new is
the choice of \alpha_0 / \theta_0 in AdGD, AdaPGM. And 
we add two algorithms: AdaBB and AdaPGNC
"""

import numpy as np
import numpy.linalg as la
from trainer import Trainer


class Gd(Trainer):
    """
    Gradient descent with constant learning rate.
    
    Arguments:
        lr (float): an estimate of the inverse smoothness constant
    """
    def __init__(self, lr, *args, **kwargs):
        super(Gd, self).__init__(*args, **kwargs)
        self.lr = lr
        
    def step(self):
        return self.w - self.lr * self.grad
    
    def init_run(self, *args, **kwargs):
        super(Gd, self).init_run(*args, **kwargs)
    
    
class Nesterov(Trainer):
    """
    Nesterov's accelerated gradient descent with constant learning rate.
    
    Arguments:
        lr (float): an estimate of the inverse smoothness constant
        strongly_convex (boolean, optional): if true, uses the variant
            for strongly convex functions, which requires mu>0 (default: False)
    """
    def __init__(self, lr, strongly_convex=False, mu=0, *args, **kwargs):
        super(Nesterov, self).__init__(*args, **kwargs)
        self.lr = lr
        if mu < 0:
            raise ValueError("Invalid mu: {}".format(mu))
        if strongly_convex and mu == 0:
            raise ValueError("""Mu must be larger than 0 for strongly_convex=True,
                             invalid value: {}""".format(mu))
        if strongly_convex:
            self.mu = mu
            kappa = (1/self.lr)/self.mu
            self.momentum = (np.sqrt(kappa)-1) / (np.sqrt(kappa)+1)
        self.strongly_convex = strongly_convex
        
    def step(self):
        if not self.strongly_convex:
            alpha_new = 0.5 * (1 + np.sqrt(1 + 4 * self.alpha ** 2))
            self.momentum = (self.alpha - 1) / alpha_new
            self.alpha = alpha_new
        self.w_nesterov_old = self.w_nesterov.copy()
        self.w_nesterov = self.w - self.lr * self.grad
        return self.w_nesterov + self.momentum * (self.w_nesterov - self.w_nesterov_old)
    
    def init_run(self, *args, **kwargs):
        super(Nesterov, self).init_run(*args, **kwargs)
        self.w_nesterov = self.w.copy()
        self.alpha = 1.
    
    
class Adgd(Trainer):
    """
    Adaptive gradient descent based on the local smoothness constant
    
    Arguments:
        eps (float, optional): an estimate of 1 / L^2, where L is the global smoothness constant (default: 0)
    """
    def __init__(self, eps=0.0, lr0=None, *args, **kwargs):
        if not 0.0 <= eps:
            raise ValueError("Invalid eps: {}".format(eps))
        super(Adgd, self).__init__(*args, **kwargs)
        self.eps = eps
        self.lr0 = lr0
        
    def estimate_stepsize(self):
        L = la.norm(self.grad - self.grad_old) / la.norm(self.w - self.w_old)
        lr_new = min(np.sqrt(1 + self.theta) * self.lr, self.eps / self.lr + 1 /(np.sqrt(2)*L))
        self.theta = lr_new / self.lr
        self.lr = lr_new
        
    def step(self):
        self.w_old = self.w.copy()
        self.grad_old = self.grad.copy()
        return self.w - self.lr * self.grad
    
    def init_run(self, *args, **kwargs):
        super(Adgd, self).init_run(*args, **kwargs)
        self.theta = 0
        grad = self.grad_func(self.w)
        if self.lr0 is None:
            self.lr0 = 1e-10
        self.lr = self.lr0
        self.lrs = [self.lr]
        self.w_old = self.w.copy()
        self.grad_old = grad
        self.w -= self.lr * grad
        self.save_checkpoint()
        
    def update_logs(self):
        super(Adgd, self).update_logs()
        self.lrs.append(self.lr)


###############################################################################
"""
Novel adaptive gradient descent with BB stepsizes
"""        

class Adbb(Trainer):
    """
    AdaBB with op22
    """
    def __init__(self, lr0=None, *args, **kwargs):
        # if not 0.0 < lr0:
        #     raise ValueError("Invalid lr0: {}".format(lr0))
        super(Adbb, self).__init__(*args, **kwargs)
        self.lr0 = lr0
        
    def estimate_stepsize(self):
        L =  ((self.grad-self.grad_old) @ (self.w-self.w_old) )/ la.norm(self.grad-self.grad_old)**2
        """
        since alpha_0 is extremely small, we choose approximate theta_0 to make alpha_1 = L/sqrt(2)
        and we set theta = 1 to avoid excessively large theta
        """
        if np.isinf(self.theta):
            lr_new =  L / np.sqrt(2)
            self.theta = 1
        elif L >= self.lr:
            lr_new = np.sqrt(1 + self.theta) * self.lr
            self.theta = lr_new / self.lr
        elif L < self.lr and L > self.lr / 2:
            lr_new = L
            self.theta = ((2*lr_new) / self.lr )- lr_new / L
        else:
            lr_new = L / np.sqrt(2)
            self.theta = lr_new / self.lr
        self.lr = lr_new
        
    def step(self):
        self.w_old = self.w.copy()
        self.grad_old = self.grad.copy()
        return self.w - self.lr*self.grad
        
    def init_run(self, *args, **kwargs):
        super(Adbb, self).init_run(*args, **kwargs)
        self.theta = np.inf
        grad = self.grad_func(self.w)
        if self.lr0 is None:
            self.lr0 = 1e-10
        self.lr = self.lr0
        self.lrs = [self.lr]
        self.w_old = self.w.copy()
        self.grad_old = grad
        self.w -= self.lr * grad
        self.save_checkpoint()
        
    def update_logs(self):
        super(Adbb, self).update_logs()
        self.lrs.append(self.lr)

class Adbbop1(Trainer):
    """
    AdaBB with op11
    """
    def __init__(self, lr0=None, *args, **kwargs):
        # if not 0.0 < lr0:
        #     raise ValueError("Invalid lr0: {}".format(lr0))
        super(Adbbop1, self).__init__(*args, **kwargs)
        self.lr0 = lr0
        
    def estimate_stepsize(self):
        L =  ((self.grad-self.grad_old) @ (self.w-self.w_old) )/ la.norm(self.grad-self.grad_old)**2
        if np.isinf(self.theta):
            lr_new =  L / np.sqrt(2)
            self.theta = 1
        elif L >= self.lr:
            lr_new = np.sqrt(1 + self.theta) * self.lr
            self.theta = lr_new / self.lr
        elif L < self.lr and L > self.lr / 2:
            lr_new = min(np.sqrt(L / (2*(self.lr-L))) * self.lr, np.sqrt((1 + self.theta)*L / (2*L-self.lr)) * self.lr)
            self.theta = ((2*lr_new) / self.lr )- lr_new / L
        else:
            lr_new = np.sqrt(self.lr/(2*(self.lr-L))) * L 
            self.theta = lr_new / self.lr
        self.lr = lr_new
        
    def step(self):
        self.w_old = self.w.copy()
        self.grad_old = self.grad.copy()
        return self.w - self.lr*self.grad
        
    def init_run(self, *args, **kwargs):
        super(Adbbop1, self).init_run(*args, **kwargs)
        self.theta = np.inf
        grad = self.grad_func(self.w)
        if self.lr0 is None:
            self.lr0 = 1e-10
        self.lr = self.lr0
        self.lrs = [self.lr]
        self.w_old = self.w.copy()
        self.grad_old = grad
        self.w -= self.lr * grad
        self.save_checkpoint()
        
    def update_logs(self):
        super(Adbbop1, self).update_logs()
        self.lrs.append(self.lr)

class Adbbop12(Trainer):
    """
    AdaBB with op12
    """
    def __init__(self, lr0=None, *args, **kwargs):
        # if not 0.0 < lr0:
        #     raise ValueError("Invalid lr0: {}".format(lr0))
        super(Adbbop12, self).__init__(*args, **kwargs)
        self.lr0 = lr0
        
    def estimate_stepsize(self):
        L =  ((self.grad-self.grad_old) @ (self.w-self.w_old) )/ la.norm(self.grad-self.grad_old)**2
        if np.isinf(self.theta):
            lr_new =  L / np.sqrt(2)
            self.theta = 1
        elif L >= self.lr:
            lr_new = np.sqrt(1 + self.theta) * self.lr
            self.theta = lr_new / self.lr
        elif L < self.lr and L > self.lr / 2:
            lr_new = min(np.sqrt(L / (2*(self.lr-L))) * self.lr, np.sqrt((1 + self.theta)*L / (2*L-self.lr)) * self.lr)
            self.theta = ((2*lr_new) / self.lr )- lr_new / L
        else:
            lr_new = L / 2
            self.theta = lr_new / self.lr
        self.lr = lr_new
        
    def step(self):
        self.w_old = self.w.copy()
        self.grad_old = self.grad.copy()
        return self.w - self.lr*self.grad
        
    def init_run(self, *args, **kwargs):
        super(Adbbop12, self).init_run(*args, **kwargs)
        self.theta = np.inf
        grad = self.grad_func(self.w)
        if self.lr0 is None:
            self.lr0 = 1e-10
        self.lr = self.lr0
        self.lrs = [self.lr]
        self.w_old = self.w.copy()
        self.grad_old = grad
        self.w -= self.lr * grad
        self.save_checkpoint()
        
    def update_logs(self):
        super(Adbbop12, self).update_logs()
        self.lrs.append(self.lr)

class Adbbop21(Trainer):
    """
    AdaBB with op21
    """
    def __init__(self, lr0=None, *args, **kwargs):
        # if not 0.0 < lr0:
        #     raise ValueError("Invalid lr0: {}".format(lr0))
        super(Adbbop21, self).__init__(*args, **kwargs)
        self.lr0 = lr0
        
    def estimate_stepsize(self):
        L =  ((self.grad-self.grad_old) @ (self.w-self.w_old) )/ la.norm(self.grad-self.grad_old)**2
        if np.isinf(self.theta):
            lr_new =  L / np.sqrt(2)
            self.theta = 1
        elif L >= self.lr:
            lr_new = np.sqrt(1 + self.theta) * self.lr
            self.theta = lr_new / self.lr
        elif L < self.lr and L > self.lr / 2:
            lr_new = L
            self.theta = ((2*lr_new) / self.lr )- lr_new / L
        else:
            lr_new = np.sqrt(self.lr/(2*(self.lr-L))) * L 
            self.theta = lr_new / self.lr
        self.lr = lr_new
        
    def step(self):
        self.w_old = self.w.copy()
        self.grad_old = self.grad.copy()
        return self.w - self.lr*self.grad
        
    def init_run(self, *args, **kwargs):
        super(Adbbop21, self).init_run(*args, **kwargs)
        self.theta = np.inf
        grad = self.grad_func(self.w)
        if self.lr0 is None:
            self.lr0 = 1e-10
        self.lr = self.lr0
        self.lrs = [self.lr]
        self.w_old = self.w.copy()
        self.grad_old = grad
        self.w -= self.lr * grad
        self.save_checkpoint()
        
    def update_logs(self):
        super(Adbbop21, self).update_logs()
        self.lrs.append(self.lr)

###############################################################################
class Adapgm(Trainer):
    """
    From Latafta's adapgm
    """
    def __init__(self, lr0=None, *args, **kwargs):
        # if not 0.0 < lr0:
        #     raise ValueError("Invalid lr0: {}".format(lr0))
        super(Adapgm, self).__init__(*args, **kwargs)
        self.lr0 = lr0
        
    def estimate_stepsize(self):
        L =  ((self.grad-self.grad_old) @ (self.w-self.w_old) )/ la.norm(self.grad-self.grad_old)**2
        M = la.norm(self.w-self.w_old)**2/ ((self.w-self.w_old) @ (self.grad-self.grad_old))
        if self.lr > L:
            lr_new =  min(np.sqrt(1 + self.theta) * self.lr, np.sqrt((self.lr*L*M)/(self.lr-L)) / 2)
            self.theta = lr_new / self.lr
        else:
            lr_new = np.sqrt(1 + self.theta) * self.lr
            self.theta = lr_new / self.lr
        self.lr = lr_new
        
    def step(self):
        self.w_old = self.w.copy()
        self.grad_old = self.grad.copy()
        return self.w - self.lr*self.grad
        
    def init_run(self, *args, **kwargs):
        super(Adapgm, self).init_run(*args, **kwargs)
        self.theta = 1
        grad = self.grad_func(self.w)
        if self.lr0 is None:
            self.lr0 = 1e-10
        self.lr = self.lr0
        self.lrs = [self.lr]
        self.w_old = self.w.copy()
        self.grad_old = grad
        self.w -= self.lr * grad
        self.save_checkpoint()
        
    def update_logs(self):
        super(Adapgm, self).update_logs()
        self.lrs.append(self.lr)

        
###############################################################################
        
class AdgdAccel(Trainer):
    """
    Adaptive gradient descent with heuristic Nesterov's acceleration
    Targeted at locally strongly convex functions, so by default uses
    estimation with min(sqrt(1 + theta_{k-1} / 2) * la_{k-1}, 0.5 / L_k)
    
    Arguments:
        a_lr (float, optional): increase parameter for learning rate (default: 0.5)
        a_mu (float, optional): increase parameter for strong convexity (default: 0.5)
        b_lr (float, optional): local smoothness scaling (default: 0.5)
        b_mu (float, optional): local strong convexity scaling (default: 0.5)
    """
    def __init__(self, a_lr=0.5, a_mu=0.5, b_lr=0.5, b_mu=0.5, *args, **kwargs):
        super(AdgdAccel, self).__init__(*args, **kwargs)
        self.a_lr = a_lr
        self.a_mu = a_mu
        self.b_lr = b_lr
        self.b_mu = b_mu
        
    def estimate_stepsize(self):
        L = la.norm(self.grad - self.grad_old) / la.norm(self.w - self.w_old)
        lr_new = min(np.sqrt(1 + self.a_lr * self.theta_lr) * self.lr, self.b_lr / L)
        self.theta_lr = lr_new / self.lr
        self.lr = lr_new
        mu_new = min(np.sqrt(1 + self.a_mu * self.theta_mu) * self.mu, self.b_lr * L)
        self.theta_mu = mu_new / self.mu
        self.mu = mu_new
        
    def step(self):
        self.w_old = self.w.copy()
        self.grad_old = self.grad.copy()
        momentum = (np.sqrt(1 / self.lr) - np.sqrt(self.mu)) / (np.sqrt(1 / self.lr) + np.sqrt(self.mu))
        self.w_nesterov_old = self.w_nesterov.copy()
        self.w_nesterov = self.w - self.lr * self.grad
        return self.w_nesterov + momentum * (self.w_nesterov - self.w_nesterov_old)
        
    def init_run(self, *args, **kwargs):
        super(AdgdAccel, self).init_run(*args, **kwargs)
        self.theta_lr = np.inf
        self.theta_mu = np.inf
        grad = self.grad_func(self.w)
        # The first estimate is normalized gradient with a small coefficient
        self.lr = 1e-5 / la.norm(grad)
        self.lrs = [self.lr]
        self.mu = 1 / self.lr
        self.w_old = self.w.copy()
        self.w_nesterov = self.w.copy()
        self.grad_old = grad
        self.w -= self.lr * grad
        self.save_checkpoint()
        
    def update_logs(self):
        super(AdgdAccel, self).update_logs()
        self.lrs.append(self.lr)

        
class Adagrad(Trainer):
    """
    Implement Adagrad from Duchi et. al, 2011
    "Adaptive Subgradient Methods for Online Learning and Stochastic Optimization"
    http://www.jmlr.org/papers/volume12/duchi11a/duchi11a.pdf
    
    Arguments:
        primal_dual (boolean, optional): if true, uses the dual averaging method of Nesterov, 
            otherwise uses gradient descent update (default: False)
        eta (float, optional): learning rate scaling, but needs to be tuned to
            get better performance (default: 1)
        delta (float, optional): another learning rate parameter, slows down performance if
            chosen too large, otherwise requires tuning (default: 0)
    """
    def __init__(self, primal_dual=False, eta=1, delta=0, *args, **kwargs):
        super(Adagrad, self).__init__(*args, **kwargs)
        self.primal_dual = primal_dual
        self.eta = eta
        self.delta = delta
        
    def estimate_stepsize(self):
        self.s = np.sqrt(self.s ** 2 + self.grad ** 2)
        self.inv_lr = self.delta + self.s
        assert len(self.inv_lr) == len(self.w)
        
    def step(self):
        if self.primal_dual:
            self.sum_grad += self.grad
            return self.w0 - self.eta * np.divide(self.sum_grad, self.inv_lr, out=np.zeros_like(self.inv_lr), where=self.inv_lr != 0)
        else:
            return self.w - self.eta * np.divide(self.grad, self.inv_lr, out=np.zeros_like(self.inv_lr), where=self.inv_lr != 0)
        
    def init_run(self, *args, **kwargs):
        super(Adagrad, self).init_run(*args, **kwargs)
        self.w0 = self.w.copy()
        self.s = np.zeros(len(self.w))
        self.sum_grad = np.zeros(self.d)
        
        
class MirrorDescent(Trainer):
    """
    Gradient descent with constant learning rate.
    
    Arguments:
        lr (float, optional): an estimate of the inverse smoothness constant
    """
    def __init__(self, lr, mirror_step, *args, **kwargs):
        super(MirrorDescent, self).__init__(*args, **kwargs)
        self.lr = lr
        self.mirror_step = mirror_step
        
    def step(self):
        return self.mirror_step(self.w, self.lr, self.grad)
    
    def init_run(self, *args, **kwargs):
        super(MirrorDescent, self).init_run(*args, **kwargs)
        
        
class Bb(Trainer):
    """
    Barzilai-Borwein Adaptive gradient descent based on the local smoothness constant
    """
    def __init__(self, lr0=1, option='1', *args, **kwargs):
        if not 0.0 < lr0:
            raise ValueError("Invalid lr0: {}".format(lr0))
        super(Bb, self).__init__(*args, **kwargs)
        self.lr0 = lr0
        self.option = option
        
    def estimate_stepsize(self):
        if self.option is '1':
            L = (self.w-self.w_old) @ (self.grad-self.grad_old) / la.norm(self.w-self.w_old)**2
        else:
            L = la.norm(self.grad-self.grad_old)**2 / ((self.grad-self.grad_old) @ (self.w-self.w_old))
        self.lr = self.lr0/L
        
    def step(self):
        self.grad = self.grad_func(self.w)
        self.estimate_stepsize()
        self.w_old = self.w.copy()
        self.grad_old = self.grad.copy()
        return self.w - self.lr*self.grad
        
    def init_run(self, *args, **kwargs):
        super(Bb, self).init_run(*args, **kwargs)
        self.lrs = []
        grad = self.grad_func(self.w)
        # The first estimate is normalized gradient with a small coefficient
        self.lr = 1 / la.norm(grad)
        self.w_old = self.w.copy()
        self.grad_old = grad
        self.w -= self.lr * grad
        self.save_checkpoint()
        
    def update_logs(self):
        super(Bb, self).update_logs()
        self.lrs.append(self.lr)
        
        
class Polyak(Trainer):
    """
    Adaptive gradient descent based on the local smoothness constant
    
    Arguments:
        eps (float): an estimate of 1 / L^2, where L is the global smoothness constant
    """
    def __init__(self, f_opt=0, lr_min=0.0, *args, **kwargs):
        if lr_min < 0:
            raise ValueError("Invalid lr_min: {}".format(lr_min))
        super(Polyak, self).__init__(*args, **kwargs)
        self.lr_min = lr_min
        self.f_opt = f_opt
        
    def estimate_stepsize(self):
        f = self.loss_func(self.w)
        self.lr = max(self.lr_min, (f-self.f_opt) / la.norm(self.grad)**2)
        
    def step(self):
        self.grad = self.grad_func(self.w)
        self.estimate_stepsize()
        return self.w - self.lr * self.grad
        
    def init_run(self, *args, **kwargs):
        super(Polyak, self).init_run(*args, **kwargs)
        self.w_ave = self.w.copy()
        self.ws_ave = [self.w_ave.copy()]
        self.lr_sum = 0
        self.lrs = []
        
    def update_logs(self):
        super(Polyak, self).update_logs()
        self.lrs.append(self.lr)
        self.ws_ave.append(self.w_ave.copy())
        
        
class Armijo(Trainer):
    """
    Adaptive gradient descent based on the local smoothness constant
    
    Arguments:
        eps (float): an estimate of 1 / L^2, where L is the global smoothness constant
    """
    def __init__(self, backtracking=0.5, armijo_const=0.5, lr0=None, *args, **kwargs):
        if lr0 < 0:
            raise ValueError("Invalid lr0: {}".format(lr0))
        super(Armijo, self).__init__(*args, **kwargs)
        self.lr = lr0
        self.backtracking = backtracking
        self.armijo_const = armijo_const
        
    def estimate_stepsize(self):
        f = self.loss_func(self.w)
        lr = self.lr / self.backtracking
        w_new = self.w - lr * self.grad
        f_new = self.loss_func(w_new)
        armijo_condition = f_new <= f - self.lr * self.armijo_const * la.norm(self.grad)**2
        while not armijo_condition:
            lr *= self.backtracking
            w_new = self.w - lr * self.grad
            f_new = self.loss_func(w_new)
            armijo_condition = f_new <= f - lr * self.armijo_const * la.norm(self.grad)**2
            self.it += 1
            
        self.lr = lr
        
    def step(self):
        self.grad = self.grad_func(self.w)
        self.estimate_stepsize()
        return self.w - self.lr * self.grad
        
    def init_run(self, *args, **kwargs):
        super(Armijo, self).init_run(*args, **kwargs)
        self.w_ave = self.w.copy()
        self.ws_ave = [self.w_ave.copy()]
        self.lr_sum = 0
        self.lrs = []
        
    def update_logs(self):
        super(Armijo, self).update_logs()
        self.lrs.append(self.lr)
        self.ws_ave.append(self.w_ave.copy())
        

class NestLine(Trainer):
    """
    Nesterov's accelerated gradient descent with line search.
    
    Arguments:
        lr0 (float, optional): an estimate of the inverse smoothness constant
            to initialize the stepsize
        strongly_convex (boolean, optional): if true, uses the variant
            for strongly convex functions, which requires mu>0 (default: False)
        lr (float, optional): an estimate of the inverse smoothness constant
    """
    def __init__(self, lr0=1, mu=0, backtracking=0.5, tolerance=0., *args, **kwargs):
        super(NestLine, self).__init__(*args, **kwargs)
        self.lr = lr0
        if mu < 0:
            raise ValueError("Invalid mu: {}".format(mu))
        self.mu = mu
        self.backtracking = backtracking
        self.tolerance = tolerance
        
    def condition(self, y, w_new):
        grad_new = self.grad_func(w_new)
        return grad_new @ (y-w_new) >= self.lr * la.norm(grad_new)**2 - self.tolerance
        
    def step(self):
        self.lr = self.lr / self.backtracking
        # Find a from quadratic equation a^2/(A+a) = 2*lr*(1 + mu*A)
        discriminant = (self.lr * (1+self.mu*self.A))**2 + self.A * self.lr * (1+self.mu*self.A)
        a = self.lr * (1+self.mu*self.A) + np.sqrt(discriminant)
        y = (self.A*self.w + a*self.v) / (self.A+a)
        gradient = self.grad_func(y)
        w_new = y - self.lr * gradient
        nest_condition_met = self.condition(y, w_new)
        self.it += 1
        
        it_extra = 0
        while not nest_condition_met and it_extra < 2 * self.it_max:
            self.lr *= self.backtracking
            discriminant = (self.lr * (1+self.mu*self.A))**2 + self.A * self.lr * (1+self.mu*self.A)
            a = self.lr * (1+self.mu*self.A) + np.sqrt(discriminant)
            y = self.A / (self.A+a) * self.w + a / (self.A+a) * self.v
            gradient = self.grad_func(y)
            w_new = y - self.lr * gradient
            nest_condition_met = self.condition(y, w_new)
            it_extra += 2
            if self.lr * self.backtracking == 0:
                break
        
        self.it += it_extra
        self.w = w_new
        self.A += a
        self.grad = self.grad_func(self.w)
        self.v -= a * self.grad
        
        return self.w
    
    def init_run(self, *args, **kwargs):
        super(NestLine, self).init_run(*args, **kwargs)
        self.A = 0
        self.v = self.w.copy()

class Bbline(Trainer):
    """
    BB method with line search.
    """
    
    def __init__(self,  lr0=1, backtracking=0.5, bb_const=1e-4, *args, **kwargs):
        super(Bbline, self).__init__(*args, **kwargs)
        self.lr0 = lr0
        self.backtracking = backtracking
        self.bb_const = bb_const
        
    def estimate_stepsize(self):
        if len(self.fs) <= 10:
            f = max(self.fs)
        else:
            f = max(self.fs[-10:])
        # f = self.loss_func(self.w)
        lr = self.lr
        w_new = self.w - lr * self.grad
        f_new = self.loss_func(w_new)
        bbline_condition = f_new <= f - self.lr * self.bb_const * la.norm(self.grad)**2
        while not bbline_condition:
            lr *= self.backtracking
            w_new = self.w - lr * self.grad
            f_new = self.loss_func(w_new)
            bbline_condition = f_new <= f - lr * self.bb_const * la.norm(self.grad)**2
            self.it += 1

        grad_new = self.grad_func(w_new)    
        lr = -(lr * la.norm(self.grad)**2) / ((self.grad) @ (grad_new - self.grad))
        if 1 / lr <= 1e-10 or 1 / lr >= 1e10:
            if la.norm(grad_new) > 1:
                lr = 1
            elif la.norm(grad_new) < 1e-5:
                lr = 1e-5
            else:
                lr = la.norm(grad_new) 
        self.lr = lr
        self.f = self.loss_func(w_new)

    def step(self):
        self.grad_old = self.grad.copy()
        return self.w - self.lr * self.grad
    

    def init_run(self, *args, **kwargs):
        super(Bbline, self).init_run(*args, **kwargs)
        grad = self.grad_func(self.w)
        # The first estimate is normalized gradient with a small coefficient
        self.lr = self.lr0
        self.grad_old = grad
        self.w -= self.lr * grad
        self.lrs = [self.lr]
        self.fs = [self.loss_func(self.w)]
        
    def update_logs(self):
        super(Bbline, self).update_logs()
        self.lrs.append(self.lr)
        self.fs.append(self.f)


class AdaPGNC(Trainer):
    """
    AdaPGNC algorithm with BB step size
    """
    def __init__(self, eps=0.0, lr0=None, policy = 'original', *args, **kwargs):
        if not 0.0 <= eps:
            raise ValueError("Invalid eps: {}".format(eps))
        super(AdaPGNC, self).__init__(*args, **kwargs)
        self.eps = eps
        self.lr0 = lr0
        self.theta = 1e10
        self.policy = policy
        
    def estimate_stepsize(self):
        L =  abs(((self.grad-self.grad_old) @ (self.w-self.w_old) )/ la.norm(self.grad-self.grad_old)**2)
        iter = self.it
        
        lr_new = min(np.sqrt(1+self.theta)*self.lr, L)
        self.theta = lr_new / self.lr
        self.lr = lr_new
        if self.policy == 'original':
            self.theta = min((100*np.log(iter+1)**4) / (iter**1.1), self.theta)
        elif self.policy == 'log decay':
            self.theta = (100*np.log(iter+1)**4) / (iter**1.1)
        self.grad_store = 2
        
    def step(self):
        self.w_old = self.w.copy()
        self.grad_old = self.grad.copy()
        return self.w - self.lr * self.grad
    
    
        
    def init_run(self, *args, **kwargs):
        super(AdaPGNC, self).init_run(*args, **kwargs)
        self.theta = np.inf
        grad = self.grad_func(self.w)
        if self.lr0 is None:
            self.lr0 = 1e-10
        self.lr = self.lr0
        self.lrs = [self.lr]
        self.w_old = self.w.copy()
        self.grad_old = grad
        self.w -= self.lr * grad
        self.grad_store = 1
        self.save_checkpoint()
        
    def update_logs(self):
        super(AdaPGNC, self).update_logs()
        self.lrs.append(self.lr)
        self.grad_count.append(self.grad_count[-1]+self.grad_store)
        self.grad_store = 0