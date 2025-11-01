import numpy as np
import sympy as smp
from scipy.integrate import odeint
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.widgets import Slider


#https://www.youtube.com/watch?v=8ZZDNd4eyVI
#https://github.com/lukepolson/youtube_channel/blob/main/Python%20Metaphysics%20Series/vid23.ipynb

t, g = smp.symbols('t g') #time, gravity
m1, m2 = smp.symbols('m1 m2') #mass1, mass2
L1, L2 = smp.symbols('L1, L2') #length1,length2

the1, the2 = smp.symbols(r'\theta_1, \theta_2', cls=smp.Function) #theta1, theta2
the1 = the1(t) #theta1 is a function of t
the2 = the2(t) #theta2 is a function of t

the1_d = smp.diff(the1, t) #1st derivative of theta1 with respect to t
the2_d = smp.diff(the2, t) #1st derivative of theta2 with respect to t
the1_dd = smp.diff(the1_d, t) #2nd derivative of theta1 with respect to t
the2_dd = smp.diff(the2_d, t) #2nd derivative of theta2 with respect to t


#convert angular to cartesian coordinates
x1 = L1*smp.sin(the1) #m1 x-pos is length1 * sin(theta1)
y1 = -L1*smp.cos(the1) #m1 y-pos is -length1 * cos(theta1)
x2 = L1*smp.sin(the1)+L2*smp.sin(the2) #m2 x-pos is length2 * sin(theta2)
y2 = -L1*smp.cos(the1)-L2*smp.cos(the2) #m2 y-pos is -length2 * cos(theta2)

# Kinetic
T1 = 1/2 * m1 * (smp.diff(x1, t)**2 + smp.diff(y1, t)**2) #Ke = 1/2mv**2 = 1/2(m1)(sqrt(vx1**2+vy1**2)**2) = 1/2(m1)(vx1**2+vy1**2)
T2 = 1/2 * m2 * (smp.diff(x2, t)**2 + smp.diff(y2, t)**2) #Ke = 1/2mv**2 = 1/2(m2)(sqrt(vx2**2+vy2**2)**2) = 1/2(m2)(vx2**2+vy2**2)
T = T1+T2 #Total Kinetic energy
# Potential
V1 = m1*g*y1 #Pe = mgh = m1*g*y1
V2 = m2*g*y2 #Pe = mgh = m2*g*y2
V = V1 + V2 #Total Potential energy
# Lagrangian
L = T-V

#Euler-Lagrange Equations 
LE1 = smp.diff(L, the1) - smp.diff(smp.diff(L, the1_d), t).simplify() # Angular acceleration theta1
print(LE1)
print("\n")
LE2 = smp.diff(L, the2) - smp.diff(smp.diff(L, the2_d), t).simplify() # Angular accleration theta2
print(LE2)
print("\n")
sols = smp.solve([LE1, LE2], (the1_dd, the2_dd),
                simplify=False, rational=False) #solve equation symbolically
print(sols[the1_dd])
print("\n")
print(sols[the2_dd])

dz1dt_f = smp.lambdify((t,g,m1,m2,L1,L2,the1,the2,the1_d,the2_d), sols[the1_dd]) #convert symbols into functions, given parameters, solve for Euler-Lagrange angular acceleration for theta1
dz2dt_f = smp.lambdify((t,g,m1,m2,L1,L2,the1,the2,the1_d,the2_d), sols[the2_dd]) #convert symbols into functions, given parameters, solve for Euler-Lagrange angular acceleration for theta2
dthe1dt_f = smp.lambdify(the1_d, the1_d) #convert symbols to functions, given theta1 velocity return theta1 velocity
dthe2dt_f = smp.lambdify(the2_d, the2_d)

def dSdt(S, t, g, m1, m2, L1, L2, b1=0.1, b2=0.1):
    """
    Computes the derivatives of the state vector for the double pendulum.
    Includes quadratic damping and threshold-based stopping for small velocities.
    """
    the1, z1, the2, z2 = S

    # Threshold for stopping small motions
    epsilon = 1e-3

    # Combined damping forces: linear + quadratic
    linear_damping1 = b1 * z1
    quadratic_damping1 = b1 * z1 * abs(z1)
    damping1 = linear_damping1 + quadratic_damping1

    linear_damping2 = b2 * z2
    quadratic_damping2 = b2 * z2 * abs(z2)
    damping2 = linear_damping2 + quadratic_damping2

    # Compute angular accelerations with damping
    dz1dt = dz1dt_f(t, g, m1, m2, L1, L2, the1, the2, z1, z2) - damping1
    dz2dt = dz2dt_f(t, g, m1, m2, L1, L2, the1, the2, z1, z2) - damping2

    # Apply stopping condition only when velocity is small *and* decelerating
    if abs(z1) < epsilon and abs(dz1dt) < epsilon:
        z1 = 0
        dz1dt = 0

    if abs(z2) < epsilon and abs(dz2dt) < epsilon:
        z2 = 0
        dz2dt = 0

    # Return angular velocities and accelerations
    return [
        dthe1dt_f(z1),  # Angular velocity of pendulum 1
        dz1dt,          # Angular acceleration of pendulum 1
        dthe2dt_f(z2),  # Angular velocity of pendulum 2
        dz2dt           # Angular acceleration of pendulum 2
    ]

    


# Constants
g = 9.81
m1 = 1
m2 = 1
L1 = 1
L2 = 1
b1 = .1
b2 = .1

# Initial state [theta1, omega1, theta2, omega2]
S = [np.pi/2, 0, np.pi/2, 0]

# Time variables
t = 0 #init time
stopping_time=None
dt = 1/60 #time scale
steps_per_frame = 10

def get_x1y1x2y2(the1, the2, L1, L2):
    return (L1 * np.sin(the1),
            -L1 * np.cos(the1),
            L1 * np.sin(the1) + L2 * np.sin(the2),
            -L1 * np.cos(the1) - L2 * np.cos(the2))

def move_pendulum(event):
    if event.inaxes:  # If the click is inside the plot
        global S, t, stopping_time
        x, y = event.xdata, event.ydata
        # Convert the clicked position to angular coordinates
        theta1_new = np.arctan2(x, -y)
        theta2_new = np.pi / 4  # Default for second angle
        # Update the state vector
        S = [theta1_new, 0, theta2_new, 0]  # Reset with zero initial velocities
        
        t=0
        stopping_time=None

def reset(event):
    if event.key=="r":
        global S, t, stopping_time
        S = [np.pi/2, 0, np.pi/2, 0]  # Reset with zero initial velocities
        t=0
        stopping_time=None

def rk4_step(S, t, dt, g, m1, m2, L1, L2):
    k1 = dSdt(S, t, g, m1, m2, L1, L2)
    k2 = dSdt([s + 0.5 * dt * k for s, k in zip(S, k1)], t + 0.5 * dt, g, m1, m2, L1, L2)
    k3 = dSdt([s + 0.5 * dt * k for s, k in zip(S, k2)], t + 0.5 * dt, g, m1, m2, L1, L2)
    k4 = dSdt([s + dt * k for s, k in zip(S, k3)], t + dt, g, m1, m2, L1, L2)
    return [s + (dt / 6) * (k1i + 2 * k2i + 2 * k3i + k4i) for s, k1i, k2i, k3i, k4i in zip(S, k1, k2, k3, k4)]


# Plot setup
fig, ax = plt.subplots()
plt.subplots_adjust(left=0.25, bottom=0.25)  # Adjust plot to fit sliders
ax.set_xlim(-3, 3)
ax.set_ylim(-3, 3)
ax.set_aspect('equal', adjustable='box')  # Set aspect ratio to equal
line, = ax.plot([], [], 'ro-', lw=2, markersize=5, antialiased=True)
text_box = ax.text(-2.5, 2, '', fontsize=10, color='black', bbox=dict(facecolor='white', alpha=0.7))

ax_dt = plt.axes([0.25, 0.15, 0.65, 0.03])
ax_steps = plt.axes([0.25, 0.10, 0.65, 0.03])
ax_m1 = plt.axes([0.25, 0.05, 0.65, 0.03])
ax_m2 = plt.axes([0.25, 0.00, 0.65, 0.03])

slider_dt = Slider(ax_dt, 'dt', 0.01, 0.03, valinit=dt, valstep=0.001)
slider_steps = Slider(ax_steps, 'Steps/Frame', 1, 50, valinit=steps_per_frame, valstep=1)
slider_m1 = Slider(ax_m1, 'Mass 1', 1.0, 100, valinit=m1, valstep=1.0)
slider_m2 = Slider(ax_m2, 'Mass 2', 0, 100, valinit=m2, valstep=1.0)

def update_sliders(val):
    global dt, steps_per_frame, m1, m2
    dt = slider_dt.val
    steps_per_frame = int(slider_steps.val)
    m1 = slider_m1.val
    m2 = slider_m2.val

slider_dt.on_changed(update_sliders)
slider_steps.on_changed(update_sliders)
slider_m1.on_changed(update_sliders)
slider_m2.on_changed(update_sliders)

# Connect click event
fig.canvas.mpl_connect('button_press_event', move_pendulum)
fig.canvas.mpl_connect("key_press_event",reset)
def update(frame):
    global S, t, stopping_time
    for _ in range(steps_per_frame):
        S = rk4_step(S, t, dt, g, m1, m2, L1, L2)
        t += dt

    theta1, omega1, theta2, omega2 = S
    _, theta1_acc, _, theta2_acc = dSdt(S, t, g, m1, m2, L1, L2, b1, b2)
    
    epsilon = 1e-3
    if (abs(omega1) < epsilon and abs(theta1_acc) < epsilon and
        abs(omega2) < epsilon and abs(theta2_acc) < epsilon):
        if stopping_time is None:  # Only set stopping time once
            stopping_time = t
            print(f"Double pendulum stopped completely at t = {stopping_time:.2f} seconds")
            
    
    
    x1, y1, x2, y2 = get_x1y1x2y2(theta1, theta2, L1, L2)
    line.set_data([0, x1, x2], [0, y1, y2])
    
    text_box.set_text(
        f"theta1 velocity: {omega1:.2f} rad/s\n"
        f"theta1 acceleration: {theta1_acc:.2f} rad/s²\n"
        f"theta2 velocity: {omega2:.2f} rad/s\n"
        f"theta2 acceleration: {theta2_acc:.2f} rad/s²"
    )
    return line,text_box

ani = animation.FuncAnimation(fig, update, frames=200, interval=33, blit=True)
plt.show()