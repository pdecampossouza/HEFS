"""Gaussian specificity for EFNN-Act, Neurocomputing 512 (2022), Eq. 27-37."""
import numpy as np


def gaussian_specificity(sigma, domain_width, alpha=0.5, method='alpha'):
    """Eq. (36) at a fixed alpha, or analytic integral of unclipped Eq. (34).

    This is the raw normalized-width expression; it can be negative for broad
    Gaussians. No clipping is performed, because clipping changes Eq. (37).
    Alpha is an explicit reconstruction choice, not a recovered paper default.
    """
    s=np.asarray(sigma,float); d=np.asarray(domain_width,float)
    if s.ndim!=1 or s.shape!=d.shape or s.size==0 or not np.all(np.isfinite(s)) or not np.all(np.isfinite(d)) or np.any(s<0) or np.any(d<=0):
        raise ValueError('sigma and domain widths must be finite aligned vectors, sigma >= 0, width > 0')
    if method=='alpha':
        if not 0<alpha<1: raise ValueError('alpha must be strictly between 0 and 1')
        factor=2*np.sqrt(-2*np.log(alpha))
    elif method=='integral':
        factor=np.sqrt(2*np.pi)
    else: raise ValueError('unknown specificity convention')
    return float(1-factor*np.mean(s/d))


def assess(before, after, widths, theta, *, birth=False, alpha=.5, method='alpha'):
    """Eq. (37): compare hypothetical widths without looking at the label."""
    if not np.isfinite(theta) or theta<0: raise ValueError('theta must be finite and nonnegative')
    if birth: return {'query':True,'reason':'novel_cloud','before':None,'after':None,'delta':None}
    a=gaussian_specificity(before,widths,alpha,method); b=gaussian_specificity(after,widths,alpha,method); delta=abs(a-b)
    return {'query':delta>=theta,'reason':'specificity_change' if delta>=theta else 'redundant','before':a,'after':b,'delta':delta}
