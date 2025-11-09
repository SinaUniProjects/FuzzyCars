import numpy as np
import matplotlib.pyplot as plt

def trimf(x, a, b, c):
    y = np.zeros_like(x, dtype=float)
    left = (x >= a) & (x <= b)
    y[left] = (x[left] - a) / (b - a + 1e-9)
    right = (x >= b) & (x <= c)
    y[right] = (c - x[right]) / (c - b + 1e-9)
    y[x == b] = 1.0
    return np.clip(y, 0, 1)

def trapmf(x, a, b, c, d):
    y = np.zeros_like(x, dtype=float)
    y[(x >= a) & (x <= b)] = (x[(x >= a) & (x <= b)] - a) / (b - a + 1e-9)
    mid = (x >= b) & (x <= c)
    y[mid] = 1.0
    y[(x >= c) & (x <= d)] = (d - x[(x >= c) & (x <= d)]) / (d - c + 1e-9)
    return np.clip(y, 0, 1)

# -- Universe of discourse --
speed_x = np.linspace(0, 120, 601)        # km/h
dist_x = np.linspace(0, 100, 501)         # meters
acc_x = np.linspace(-10, 10, 801)         # m/s^2 (output)

# -- speed -- (low, medium, high)
speed_low = trapmf(speed_x, 0, 0, 20, 50)
speed_med = trimf(speed_x, 30, 60, 90)
speed_high = trapmf(speed_x, 60, 90, 120, 120)

# -- distance -- (low, medium, high)
dist_low = trapmf(dist_x, 0, 0, 8, 30)
dist_med = trimf(dist_x, 20, 40, 60)
dist_high = trapmf(dist_x, 50, 80, 100, 100)

# -- acceleration -- (very negative, negative, zero, positive, very positive)
acc_vneg = trapmf(acc_x, -10, -10, -8, -4)
acc_neg  = trimf(acc_x, -7, -4, -1)
acc_zero = trimf(acc_x, -2, 0, 2)
acc_pos  = trimf(acc_x, 1, 4, 7)
acc_vpos = trapmf(acc_x, 4, 8, 10, 10)

# collect for convenience
speed_mfs = {'low': (speed_low, 'low'), 'medium': (speed_med, 'medium'), 'high': (speed_high, 'high')}
dist_mfs = {'low': (dist_low, 'low'), 'medium': (dist_med, 'medium'), 'high': (dist_high, 'high')}
acc_mfs = {'vneg': (acc_vneg, 'very negative'), 'neg': (acc_neg, 'negative'),
           'zero': (acc_zero, 'zero'), 'pos': (acc_pos, 'positive'), 'vpos': (acc_vpos, 'very positive')}

# -- Rule base --
# Format: (distance_term, speed_term) -> accel_term
rules = [
    ('low', 'high', 'vneg'),
    ('low', 'medium', 'neg'),
    ('low', 'low', 'neg'),
    ('medium', 'high', 'neg'),
    ('medium', 'medium', 'zero'),
    ('medium', 'low', 'pos'),
    ('high', 'high', 'zero'),
    ('high', 'medium', 'pos'),
    ('high', 'low', 'vpos'),
]

def fuzzify_input(speed_val, dist_val):
    s_degs = {name: float(np.interp(speed_val, speed_x, mf)) for name, (mf, _) in speed_mfs.items()}
    d_degs = {name: float(np.interp(dist_val, dist_x, mf)) for name, (mf, _) in dist_mfs.items()}
    return s_degs, d_degs

def infer_and_defuzz(speed_val, dist_val, implication='min'):
    s_degs, d_degs = fuzzify_input(speed_val, dist_val)
    aggregated = np.zeros_like(acc_x)
    rule_details = []
    for (dterm, sterm, aterm) in rules:
        strength = min(d_degs[dterm], s_degs[sterm])  # AND = min
        out_mf = acc_mfs[aterm][0]
        if implication == 'min':
            # Mamdani min
            contrib = np.minimum(out_mf, strength)
        elif implication == 'prod':
            # Mamdani Prod
            contrib = out_mf * strength
        else:
            raise ValueError("implication must be 'min' or 'prod'")
        aggregated = np.maximum(aggregated, contrib)  # aggregation by max
        rule_details.append({'rule': f"IF dist is {dterm} AND speed is {sterm} THEN acc is {aterm}",
                             'strength': strength, 'contrib_peak': float(np.max(contrib))})
    # defuzzify by centroid
    if aggregated.sum() == 0:
        centroid = 0.0
    else:
        centroid = float(np.sum(aggregated * acc_x) / np.sum(aggregated))
    return aggregated, centroid, rule_details, s_degs, d_degs

# -- Example input
# interpret as: speed = 40 km/h, distance = 10 m (back car following front car)
speed_input = 40.0
dist_input = 10.0

agg_min, acc_min_crisp, rules_min, s_degs, d_degs = infer_and_defuzz(speed_input, dist_input, implication='min')
agg_prod, acc_prod_crisp, rules_prod, _, _ = infer_and_defuzz(speed_input, dist_input, implication='prod')

# Print outputs
print("Inputs: speed = {:.1f} km/h, distance = {:.1f} m".format(speed_input, dist_input))
print("\nFuzzified memberships (speed):", s_degs)
print("Fuzzified memberships (distance):", d_degs)
print("\nResult (Mamdani MIN):\n  acceleration = {:.4f} m/s^2".format(acc_min_crisp))
print("\nResult (Mamdani PROD):\n  acceleration = {:.4f} m/s^2".format(acc_prod_crisp))

# show top contributing rules (for min method)
print("\nTop rule contributions (min implication):")
for r in sorted(rules_min, key=lambda x: -x['strength'])[:6]:
    print(" -", r['rule'], "strength={:.3f}, contribution peak={:.3f}".format(r['strength'], r['contrib_peak']))

# -- Plotting --
# 1) Speed membership functions
plt.figure(figsize=(8, 3.5))
plt.plot(speed_x, speed_low)
plt.plot(speed_x, speed_med)
plt.plot(speed_x, speed_high)
plt.title("Speed membership functions")
plt.xlabel("Speed (km/h)")
plt.ylabel("Membership degree")
plt.grid(True)
plt.show()

# 2) Distance membership functions
plt.figure(figsize=(8, 3.5))
plt.plot(dist_x, dist_low)
plt.plot(dist_x, dist_med)
plt.plot(dist_x, dist_high)
plt.title("Distance membership functions")
plt.xlabel("Distance (m)")
plt.ylabel("Membership degree")
plt.grid(True)
plt.show()

# 3) Acceleration membership functions
plt.figure(figsize=(8, 3.5))
plt.plot(acc_x, acc_vneg)
plt.plot(acc_x, acc_neg)
plt.plot(acc_x, acc_zero)
plt.plot(acc_x, acc_pos)
plt.plot(acc_x, acc_vpos)
plt.title("Acceleration membership functions")
plt.xlabel("Acceleration (m/s^2)")
plt.ylabel("Membership degree")
plt.grid(True)
plt.show()

# 4) Aggregated output for Mamdani MIN + defuzzified centroid point
plt.figure(figsize=(8, 3.5))
plt.plot(acc_x, agg_min)
plt.plot(acc_x, acc_vneg, linestyle='--', linewidth=0.6)
plt.plot(acc_x, acc_neg, linestyle='--', linewidth=0.6)
plt.plot(acc_x, acc_zero, linestyle='--', linewidth=0.6)
plt.plot(acc_x, acc_pos, linestyle='--', linewidth=0.6)
plt.plot(acc_x, acc_vpos, linestyle='--', linewidth=0.6)
plt.title("Aggregated output MF (Mamdani MIN)\noutput (centroid) = {:.4f} m/s^2".format(acc_min_crisp))
plt.xlabel("Acceleration (m/s^2)")
plt.ylabel("Membership degree")
plt.grid(True)
plt.axvline(acc_min_crisp, linestyle=':', linewidth=1)
plt.show()

# 5) Aggregated output for Mamdani PROD + defuzzified centroid point
plt.figure(figsize=(8, 3.5))
plt.plot(acc_x, agg_prod)
plt.plot(acc_x, acc_vneg, linestyle='--', linewidth=0.6)
plt.plot(acc_x, acc_neg, linestyle='--', linewidth=0.6)
plt.plot(acc_x, acc_zero, linestyle='--', linewidth=0.6)
plt.plot(acc_x, acc_pos, linestyle='--', linewidth=0.6)
plt.plot(acc_x, acc_vpos, linestyle='--', linewidth=0.6)
plt.title("Aggregated output MF (Mamdani PROD)\noutput (centroid) = {:.4f} m/s^2".format(acc_prod_crisp))
plt.xlabel("Acceleration (m/s^2)")
plt.ylabel("Membership degree")
plt.grid(True)
plt.axvline(acc_prod_crisp, linestyle=':', linewidth=1)
plt.show()
