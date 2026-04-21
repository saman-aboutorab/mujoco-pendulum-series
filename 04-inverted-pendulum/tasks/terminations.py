import numpy as np

def termination_on_fall(theta, thresh=np.deg2rad(60)):
    """
    Episode ends if the pole tilts beyond +/- thresh.
    """
    return abs(float(theta)) > float(thresh)
